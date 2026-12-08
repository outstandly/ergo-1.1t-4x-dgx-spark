#pragma once

#include "spark/comm.h"
#include "spark/config.h"
#include "spark/dspark.h"
#include "spark/kernels.h"
#include "spark/kv_cache.h"
#include "spark/safetensors.h"
#include "spark/types.h"

#include <cublasLt.h>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace spark {

struct SamplingParams {
    float temperature = 0.0f;  // 0.0 = greedy argmax
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
};

struct StepStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
};

// Base interface for all models in SparkEngine (Ergo today, DeepSeek/Qwen/GLM/Llama in the future)
class Model {
public:
    virtual ~Model() = default;
    virtual void load(const RuntimeConfig& rt, const ModelConfig& cfg, CommBackend& comm) = 0;
    virtual void reset_cache() = 0;
    virtual int32_t prefill(const std::vector<int32_t>& prompt_tokens, const SamplingParams& sp) = 0;
    virtual int32_t decode_step(int32_t token_id, const SamplingParams& sp) = 0;
    virtual int seq_len() const = 0;
    virtual const ModelConfig& config() const = 0;
};

// Complete Amazon Ergo 1.1T EXL3 (2.50 bpw, mcg) TP4 + EP4 Model Implementation
class ErgoModel final : public Model {
public:
    ErgoModel();
    ~ErgoModel() override;

    void load(const RuntimeConfig& rt, const ModelConfig& cfg, CommBackend& comm) override;
    void reset_cache() override;
    int32_t prefill(const std::vector<int32_t>& prompt_tokens, const SamplingParams& sp) override;
    int32_t decode_step(int32_t token_id, const SamplingParams& sp) override;
    int decode_batch(int32_t token_id, const SamplingParams& sp, int32_t* out_tokens, int max_out);
    int seq_len() const override { return kv_.seq_len(); }
    const ModelConfig& config() const override { return cfg_; }
    double avg_spec_accept() const {
        return spec_blocks_ > 0 ? static_cast<double>(spec_accepted_total_) / spec_blocks_ : 1.0;
    }
    void set_dspark_conf(float thr) { dspark_.set_conf_threshold(thr); }
    void set_profile(bool en) { profile_enabled_ = en; dspark_.set_profile(en); }
    void set_tree_nodes(int n) { max_tree_nodes_ = std::clamp(n, 0, ErgoDSpark::MAX_TREE_NODES); }
    void set_down_splitk_max_t(int t) { decode_down_splitk_max_t_ = std::max(0, t); }

private:
    struct EXL3Proj {
        DeviceBuffer trellis;  // I16 [K/16, N/16, bpw*16]
        DeviceBuffer suh;      // F16 [K]
        DeviceBuffer svh;      // F16 [N]
        int K = 0, N = 0, bpw = 2;
    };

    struct LayerWeights {
        bool is_moe = false;

        // Norms & spherical residual gates (all F32, replicated)
        DeviceBuffer attention_norm;
        DeviceBuffer q_norm;
        DeviceBuffer k_norm;
        DeviceBuffer post_attention_norm;
        DeviceBuffer post_attention_residual_scale;
        DeviceBuffer post_attention_alpha;  // precomputed sigmoid(scale)
        DeviceBuffer post_attention_beta;   // precomputed sqrt(1 - alpha^2)
        DeviceBuffer ffn_norm;
        DeviceBuffer post_ffn_norm;
        DeviceBuffer post_ffn_residual_scale;
        DeviceBuffer post_ffn_alpha;        // precomputed sigmoid(scale)
        DeviceBuffer post_ffn_beta;         // precomputed sqrt(1 - alpha^2)

        // Attention (TP-sharded: wqkv rows split across heads, wo cols split across heads)
        DeviceBuffer wqkv;  // BF16 [local_qkv_dim, hidden] (freed if use_fp8_)
        DeviceBuffer wo;    // BF16 [hidden, local_q_dim]
        FP8Weight wqkv_fp8;
        FP8Weight wo_fp8;

        // Layer 0 dense MLP (TP-sharded across intermediate dim 32768 / W)
        DeviceBuffer dense_up;    // BF16 [local_inter, hidden]
        DeviceBuffer dense_down;  // BF16 [hidden, local_inter]
        FP8Weight dense_up_fp8;
        FP8Weight dense_down_fp8;

        // MoE Layers 1..63:
        // Router (replicated, kept exact BF16 -> FP32!)
        DeviceBuffer gate_kernel;  // BF16 [hidden, num_experts] (row-major [K, N]!)
        DeviceBuffer router_bias;  // F32  [num_experts]

        // Shared expert (TP-sharded across shared_intermediate_size / W)
        DeviceBuffer shared_up;           // BF16 [hidden, local_shared_inter] (freed if use_fp8_)
        DeviceBuffer shared_down;         // BF16 [local_shared_inter, hidden]
        FP8Weight shared_up_fp8;          // FP8  [local_shared_inter, hidden] (transposed once at load!)
        FP8Weight shared_down_fp8;        // FP8  [hidden, local_shared_inter] (transposed once at load!)
        DeviceBuffer shared_output_norm;  // F32  [hidden] (replicated)

        // Routed experts (EP-sharded: local_experts = num_experts / W)
        DeviceBuffer local_expert_output_norm;  // F32 [local_experts, hidden]
        DeviceBuffer d_base_tasks;              // Exl3ExpertTask [local_experts] pre-populated on GPU for zero-sync routing!
        std::vector<EXL3Proj> up_projs;         // size = local_experts
        std::vector<EXL3Proj> down_projs;       // size = local_experts
    };

    void forward_chunk(const int32_t* h_tokens, int num_tokens, int logits_rows,
                       const int32_t* h_tree_depths = nullptr,
                       const uint32_t* h_tree_masks = nullptr);
    int32_t sample_from_logits(int row_idx, const SamplingParams& sp);
    void sample_rows_distributed(int num_rows, const SamplingParams& sp, int32_t* out_tokens);

    // cuBLASLt BF16 GEMM wrapper: C[M, N] = A[M, K] @ B_op
    // trans_b=true  => B is row-major [N, K] (standard nn.Linear)
    // trans_b=false => B is row-major [K, N] (Ergo gate_kernel, shared_up, shared_down!)
    void gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, void* C,
                   int M, int N, int K, bool trans_b, DType c_dtype = DType::BF16,
                   cudaStream_t st = nullptr, DeviceBuffer* ws = nullptr);
    void gemm_fp8(const __nv_bfloat16* A, const FP8Weight& W, void* C,
                  int M, int N, int K, DType c_dtype = DType::BF16,
                  bool on_shared_stream = false, cudaStream_t custom_sh_stream = nullptr,
                  bool apply_relu2 = false, bool pre_quantized = false,
                  bool out_quant_fp8 = false);
    // Direct pre-quantized FP8 x FP8 -> BF16 cuBLASLt GEMM (0-workspace L2-hot, supports ldc striding for N-sliced EXL3-FP8!)
    void gemm_fp8_raw_bf16(const void* A_fp8, const void* B_fp8, __nv_bfloat16* C_bf16,
                           int M_pad, int N, int K, int ldc = 0);

    RuntimeConfig rt_;
    ModelConfig cfg_;
    bool use_fp8_ = true;
    bool use_lm_head_fp8_ = false;
    bool enable_overlap_shared_roce_ = false;
    CommBackend* comm_ = nullptr;
    std::unique_ptr<CommBackend> comm_shared_;  // Dedicated 2nd RoCE channel to overlap shared-expert prefill AllReduce!
    std::thread shared_thread_;
    std::mutex shared_mu_;
    std::condition_variable shared_cv_;
    bool shared_stop_ = false;
    bool shared_busy_ = false;
    int shared_job_T_ = 0;
    __nv_bfloat16* shared_job_ptr_ = nullptr;
    std::vector<int32_t> cached_top_ids_;       // L1-cached CPU copy (avoids uncached mapped-pinned reads!)

    cudaStream_t stream_ = nullptr;
    cudaStream_t stream_shared_ = nullptr;         // High-priority stream for prefill shared_down + RoCE overlap!
    cudaStream_t stream_shared_decode_ = nullptr;  // Normal-priority stream for decode shared expert (never preempts router!)
    cudaEvent_t ev_norm_ready_ = nullptr;
    cudaEvent_t ev_shared_done_ = nullptr;
    cublasLtHandle_t lt_handle_ = nullptr;
    cublasLtHandle_t lt_handle_shared_ = nullptr;
    DeviceBuffer lt_workspace_;
    DeviceBuffer lt_workspace_shared_;

    // Sharding bounds for this rank
    int local_q_heads_ = 0;
    int local_kv_heads_ = 0;
    int local_q_dim_ = 0;
    int local_kv_dim_ = 0;
    int local_qkv_dim_ = 0;
    int local_dense_inter_ = 0;
    int local_shared_inter_ = 0;
    int expert_start_ = 0;
    int num_local_experts_ = 0;
    int vocab_start_ = 0;
    int vocab_count_ = 0;

    // Embeddings & head (vocab-parallel TP-sharded)
    DeviceBuffer tok_embeddings_;
    DType embed_dtype_ = DType::FP32;
    DeviceBuffer final_norm_;
    DeviceBuffer lm_head_;  // BF16 [vocab_count, hidden] (freed if use_fp8_)
    FP8Weight lm_head_fp8_;

    std::vector<LayerWeights> layers_;
    HybridKVCache kv_;

    // Optional lossless block-8 speculative drafter (Amazon-FMR/Ergo-dspark)
    ErgoDSpark dspark_;
    DeviceBuffer d_taps_;             // BF16 [max_chunk, 5 * hidden]
    std::deque<int32_t> spec_queue_;
    std::vector<int32_t> cached_tokens_;  // Exact token IDs currently materialized in KV & DSpark cache

    // Protected Conversation KV Snapshot (prevents short background title/side requests from wiping 20K+ chat cache!)
    static constexpr int MAX_SPEC_VERIFY = 64;
    static constexpr int MAX_PLD_PROPOSAL = 16;          // Standard Direct PLD stays inside fast M_pad=16!
    static constexpr int MAX_PLD_STREAK_PROPOSAL = 32;   // Tier 1 streak (after 16/16 full hit -> 32 tokens/pass!)
    static constexpr int MAX_PLD_STREAK2_PROPOSAL = 48;  // Tier 2 streak (after 32/32 full hit -> 48 tokens/pass!)
    static constexpr int MAX_PLD_STREAK3_PROPOSAL = 64;  // Tier 3 streak (after 48/48 full hit -> 64 tokens/pass, ~200 tok/s!)
    static constexpr size_t SNAPSHOT_MIN_TOKENS = 1024;
    static constexpr size_t SNAPSHOT_MAX_TOKENS = 131072;
    std::vector<int32_t> saved_tokens_;
    HybridKVCache::Snapshot saved_kv_snap_;
    ErgoDSpark::Snapshot saved_dspark_snap_;
    int64_t spec_blocks_ = 0;
    int64_t spec_accepted_total_ = 0;
    float ema_spec_accept_ = 5.0f;
    int adaptive_max_draft_ = ErgoDSpark::BLOCK_SIZE;
    int pld_cooldown_ = 0;
    bool pld_streak_ = false;
    int pld_streak_level_ = 0;
    int last_pld_mismatch_pos_ = -1;
    int tokens_since_pld_hit_ = 9999;
    bool use_decode_splitk_ = true;
    int decode_up_splitk_max_t_ = 32;
    int decode_down_splitk_max_t_ = 0;
    bool use_gpu_prefill_moe_ = true;
    bool use_exl3_prefill_fp8_ = true;
    int max_tree_nodes_ = 16;
    bool chain2_enabled_ = true;
    float chain2_ema_extra_ = 3.0f;
    int chain2_trials_ = 0;
    int chain2_pause_ = 0;

    // Cached cuBLASLt GEMM plans (zero per-call descriptor/heuristic overhead!)
    struct GemmKey {
        int M, N, K;
        bool trans_b;
        DType c_dtype;
        int ldc = 0;
        bool operator==(const GemmKey& o) const {
            return M == o.M && N == o.N && K == o.K && trans_b == o.trans_b &&
                   c_dtype == o.c_dtype && ldc == o.ldc;
        }
    };
    struct GemmKeyHash {
        size_t operator()(const GemmKey& k) const {
            size_t h = static_cast<size_t>(k.M) * 1000003ull ^ (static_cast<size_t>(k.N) << 11) ^
                       (static_cast<size_t>(k.K) << 23) ^ (static_cast<size_t>(k.trans_b) << 1) ^
                       static_cast<size_t>(k.c_dtype) ^ (static_cast<size_t>(k.ldc) << 33);
            return h;
        }
    };
    struct GemmPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t algo {};
    };
    std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> gemm_cache_;
    std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> gemm_cache_shared_;

    // Dynamic W8A8 FP8 scratch buffers (isolated per stream so stream_ and stream_shared_ never race!)
    DeviceBuffer d_one_;
    DeviceBuffer d_fp8_a_;
    DeviceBuffer d_fp8_a_scale_;
    DeviceBuffer d_fp8_c_f32_;
    DeviceBuffer d_fp8_a_sh_;
    DeviceBuffer d_fp8_a_scale_sh_;
    DeviceBuffer d_fp8_c_f32_sh_;
    // L2-resident EXL3-FP8 prefill scratch (16 MiB W_fp8 + 16 MiB C_bf16 + 2 MiB mid_fp8 -> fits in 24 MiB GB10 L2!)
    static constexpr int EXL3_FP8_SUB_M = 1024;
    DeviceBuffer d_exl3_w_fp8_;
    DeviceBuffer d_exl3_c_bf16_;
    DeviceBuffer d_exl3_in_scales_;
    DeviceBuffer d_exl3_mid_fp8_;
    DeviceBuffer d_exl3_mid_scales_;

    // Reusable activation buffers sized for max_chunk = rt_.prefill_chunk_size
    DeviceBuffer d_token_ids_;
    DeviceBuffer d_positions_;
    DeviceBuffer d_tree_masks_;       // Mapped pinned U32 [MAX_SPEC_VERIFY] ancestor masks for tree verify
    DeviceBuffer d_win_nodes_;        // Mapped pinned I32 [MAX_SPEC_VERIFY] winning tree path indices
    DeviceBuffer d_kv_compact_descs_; // Device KvLayerCompactDesc [64] pre-populated at load()
    DeviceBuffer d_residual_;         // F32  [max_chunk, hidden]
    DeviceBuffer d_normed_;           // BF16 [max_chunk, hidden]
    DeviceBuffer d_qkv_;              // BF16 [max_chunk, local_qkv_dim]
    DeviceBuffer d_q_;                // BF16 [max_chunk, local_q_dim]
    DeviceBuffer d_attn_out_;         // BF16 [max_chunk, local_q_dim]
    // Contiguous [2, max_chunk, hidden] so MoE routed + shared outputs fuse into ONE RoCE AllReduce!
    DeviceBuffer d_moe_pair_;         // BF16 [2, max_chunk, hidden]
    DeviceBuffer d_shared_hidden_;    // BF16 [max_chunk, local_shared_inter]
    DeviceBuffer d_dense_hidden_;     // BF16 [max_chunk, local_dense_inter]
    DeviceBuffer d_router_logits_;    // F32  [max_chunk, num_experts]
    DeviceBuffer d_top_ids_;          // I32  [max_chunk, top_k]
    DeviceBuffer d_top_weights_;      // F32  [max_chunk, top_k]
    DeviceBuffer d_expert_in_rot_;    // F16  [max_chunk, hidden]
    DeviceBuffer d_expert_mid_rot_;   // F16  [max_chunk, moe_inter]
    DeviceBuffer d_expert_slots_;     // BF16 [max_chunk, top_k, hidden]
    DeviceBuffer d_exl3_scratch_;     // F32  scratch for atomic L2-resident Split-K=4 EXL3
    DeviceBuffer d_splitk_counters_;  // U32  self-resetting atomic counters for Split-K=4 EXL3 up_proj
    DeviceBuffer d_attn_scratch_;     // F32  scratch for Multi-Token Split-KV FlashDecoding
    DeviceBuffer d_logits_;           // F32  [BLOCK_SIZE+1, vocab_count]
    DeviceBuffer d_argmax_send_;      // Mapped pinned F32 [2 * (BLOCK_SIZE+1)]
    DeviceBuffer d_argmax_recv_;      // Mapped pinned F32 [world * 2 * (BLOCK_SIZE+1)]
    DeviceBuffer d_sample_send_;      // Mapped pinned F32 [SAMPLE_SUMMARY_FLOATS * (BLOCK_SIZE+1)]
    DeviceBuffer d_sample_recv_;      // Mapped pinned F32 [world * SAMPLE_SUMMARY_FLOATS * (BLOCK_SIZE+1)]
    uint64_t sample_step_counter_ = 0; // Lockstep deterministic RNG counter across all ranks (zero TCP broadcast!)
    DeviceBuffer d_full_logits_;      // F32  [vocab_size] (legacy fallback)
    DeviceBuffer d_router_split_;     // F32  [12 * 16 * num_experts] L2-resident zero-atomic router scratch

    // Zero-sync pure-GPU device buffers for T <= 32 AND prefill grouped expert routing (zero host sync!)
    DeviceBuffer d_gpu_tasks_;        // Exl3ExpertTask [num_local_experts]
    DeviceBuffer d_gpu_gtoks_;        // I32 [max_grouped_pairs_]
    DeviceBuffer d_gpu_gslots_;       // I32 [max_grouped_pairs_]
    DeviceBuffer d_gpu_ptask_;        // I32 [max_grouped_pairs_]
    DeviceBuffer d_gpu_prefill_tiles_; // Exl3PrefillTile [max_prefill_tiles_]
    int max_prefill_tiles_ = 2048;

    // Pre-allocated PINNED staging for grouped expert routing (zero unpinned H2D stalls!)
    int max_grouped_pairs_ = 6144;
    bool profile_enabled_ = false;
    DeviceBuffer pinned_top_ids_;        // mapped pinned I32 [max_chunk, top_k]
    DeviceBuffer pinned_grouped_toks_;   // mapped pinned I32 [max_chunk * top_k]
    DeviceBuffer pinned_grouped_slots_;  // mapped pinned I32 [max_chunk * top_k]
    DeviceBuffer pinned_pair_task_idx_;  // mapped pinned I32 [max_chunk * top_k]
    DeviceBuffer pinned_expert_tasks_;   // mapped pinned Exl3ExpertTask [num_local_experts]
    DeviceBuffer pinned_prefill_tiles_;  // mapped pinned Exl3PrefillTile [max_grouped_pairs]
    std::vector<std::vector<int32_t>> expert_toks_;
    std::vector<std::vector<int32_t>> expert_slots_;
};

}  // namespace spark
