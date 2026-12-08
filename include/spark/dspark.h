#pragma once

#include "spark/comm.h"
#include "spark/config.h"
#include "spark/types.h"

#include <cublasLt.h>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace spark {

// Lossless Block-8 Speculative Drafter for Amazon-FMR/Ergo-dspark (3.24B BF16 -> 1.62 GB/Spark TP4!)
// Taps target hidden states at layers {1, 16, 31, 46, 61}, projects into a 32K sliding context KV cache,
// and proposes 8 draft tokens in ONE ~5-6 ms parallel pass (verified losslessly by Ergo 1.1T in 1 pass!).
class ErgoDSpark {
public:
    static constexpr int NUM_TAPS = 5;
    static constexpr int BLOCK_SIZE = 8;
    static constexpr int MAX_CHAIN_SIZE = 16;
    static constexpr int MAX_TREE_NODES = 64;
    static constexpr int MAX_TREE_BEAMS = 4;
    static constexpr int MASK_TOKEN_ID = 4;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int TAP_LAYERS[NUM_TAPS] = {1, 16, 31, 46, 61};

    struct DraftTree {
        int num_nodes = 0;                 // 1 <= num_nodes <= MAX_TREE_NODES (<=32 when has_branches)
        int32_t tokens[MAX_TREE_NODES];    // tokens[0] = anchor_token
        int32_t parents[MAX_TREE_NODES];   // parents[0] = -1, 0 <= parents[u] < u
        int32_t depths[MAX_TREE_NODES];    // depths[0] = 0, depths[u] = depths[parents[u]] + 1
        uint32_t attn_masks[MAX_TREE_NODES]; // bit v == 1 iff v is ancestor-or-self of u (used when has_branches && num_nodes<=32)
        bool has_branches = false;
        bool spine_survived_8 = false;
        int last_spine_node = 0;
        float last_spine_cp = 1.0f;
        float last_spine_step_p = 1.0f;
    };

    ErgoDSpark() = default;
    ~ErgoDSpark();

    void load(const std::string& dspark_dir, const ModelConfig& target_cfg,
              CommBackend& comm, cublasLtHandle_t lt_handle, DeviceBuffer& lt_workspace,
              cudaStream_t stream, int max_chunk_size = 2048);

    void reset();
    void truncate(int new_len);

    struct Snapshot {
        int ctx_begin = 0;
        int ctx_end = 0;
        int saved_slots = 0;
        std::vector<DeviceBuffer> k_rings;
        std::vector<DeviceBuffer> v_rings;
        bool valid = false;
    };
    void save_snapshot(Snapshot& snap, cudaStream_t st) const;
    void restore_snapshot(const Snapshot& snap, cudaStream_t st);

    // Commit `num_tokens` target tap features (`[num_tokens, 5 * 8192]` BF16) into the 5-layer context KV ring
    void ingest_taps(const __nv_bfloat16* d_taps, int num_tokens);

    // Propose BLOCK_SIZE (8) draft tokens starting from `anchor_token`.
    // Reuses target `tok_embeddings` and vocab-parallel `lm_head` (FP8 or BF16)!
    // Returns up to 9 tokens: [anchor_token, draft_1, ..., draft_k].
    std::vector<int32_t> propose_block(
        int32_t anchor_token,
        const void* target_embed_table, DType target_embed_dtype,
        const __nv_bfloat16* target_lm_head,
        const FP8Weight* target_lm_head_fp8,
        int vocab_start, int vocab_count,
        int max_draft_tokens = BLOCK_SIZE,
        bool allow_chain2 = false);

    // Single-pass L2-resident Batched Multi-Beam Top-3 Markov Tree Drafter (~8.2 ms for 16-node tree!):
    // Runs ONE 5-layer M=8 pass on [anchor, MASK x 7] and dynamically expands uncertain steps into a
    // confidence-calibrated 16-node tree while preserving full 8-step depth on the primary spine!
    DraftTree propose_tree(
        int32_t anchor_token,
        const void* target_embed_table, DType target_embed_dtype,
        const __nv_bfloat16* target_lm_head,
        const FP8Weight* target_lm_head_fp8,
        int vocab_start, int vocab_count,
        int max_tree_nodes = 16,
        int max_draft_depth = BLOCK_SIZE,
        float temperature = 0.0f);

    // Selective High-Confidence Block-2 Neural Self-Chaining (extends an unbranched 9-node confident spine up to 16 nodes
    // inside the SAME M_pad=16 Ergo 1.1T verify pass when last_spine_cp >= 0.34!):
    int extend_tree_chain2(
        DraftTree& tree,
        const void* target_embed_table, DType target_embed_dtype,
        const __nv_bfloat16* target_lm_head,
        const FP8Weight* target_lm_head_fp8,
        int vocab_start, int vocab_count);

    bool is_loaded() const { return loaded_; }
    int ctx_len() const { return ctx_end_; }
    void set_conf_threshold(float thr) { conf_threshold_ = thr; }
    float conf_threshold() const { return conf_threshold_; }
    void set_profile(bool en) { profile_enabled_ = en; }

private:
    struct DraftLayer {
        DeviceBuffer input_norm;      // BF16 [8192]
        DeviceBuffer post_norm;       // BF16 [8192]
        DeviceBuffer q_norm;          // BF16 [128]
        DeviceBuffer k_norm;          // BF16 [128]
        DeviceBuffer qkv_proj;        // Fused BF16 [local_q + 2*local_kv, 8192] (freed if use_fp8_)
        DeviceBuffer o_proj;          // BF16 [8192, local_q]
        DeviceBuffer gate_up_proj;    // Fused BF16 [2*local_inter, 8192]
        DeviceBuffer down_proj;       // BF16 [8192, local_inter]
        FP8Weight qkv_fp8;
        FP8Weight o_fp8;
        FP8Weight gate_up_fp8;
        FP8Weight down_fp8;
        DeviceBuffer k_ctx_ring;      // BF16 [local_kv_heads, ring_cap, 128]
        DeviceBuffer v_ctx_ring;      // BF16 [local_kv_heads, ring_cap, 128]
    };

    struct PlanKey {
        int M, N, K;
        DType c_dtype;
        bool is_fp8 = false;
        bool operator==(const PlanKey& o) const {
            return M == o.M && N == o.N && K == o.K && c_dtype == o.c_dtype && is_fp8 == o.is_fp8;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const {
            return (size_t)k.M * 1000003ull ^ ((size_t)k.N << 11) ^ ((size_t)k.K << 23) ^
                   ((size_t)k.c_dtype << 1) ^ (size_t)k.is_fp8;
        }
    };
    struct GemmPlan {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr, a_desc = nullptr, c_desc = nullptr;
        cublasLtMatmulAlgo_t algo {};
    };
    std::unordered_map<PlanKey, GemmPlan, PlanHash> plan_cache_;

    void gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, void* C,
                   int M, int N, int K, DType c_dtype = DType::BF16);
    void gemm_fp8(const __nv_bfloat16* A, const FP8Weight& W, void* C,
                  int M, int N, int K, DType c_dtype = DType::BF16, bool pre_quantized = false);

    bool loaded_ = false;
    bool use_fp8_ = true;
    CommBackend* comm_ = nullptr;
    cublasLtHandle_t lt_handle_ = nullptr;
    DeviceBuffer* lt_workspace_ = nullptr;
    cudaStream_t stream_ = nullptr;

    int hidden_ = 8192;
    int inter_ = 16384;
    int num_layers_ = 5;
    int head_dim_ = 128;
    int local_q_heads_ = 16;
    int local_kv_heads_ = 2;
    int local_q_dim_ = 2048;
    int local_kv_dim_ = 256;
    int local_inter_ = 4096;
    int local_tap_dim_ = 10240;  // 40960 / 4
    int ring_cap_ = 131072;      // 128K exact context (640 MiB across 5 layers) + 4K pinned BOS/system-prompt sink up to 1M!
    int vocab_size_ = 262144;
    int vocab_start_ = 0;
    int vocab_count_ = 65536;
    float eps_ = 1e-12f;
    float rope_theta_ = 1000000.0f;

    int ctx_begin_ = 0;
    int ctx_end_ = 0;

    // Weights
    DeviceBuffer fc_weight_;         // BF16 [8192, local_tap_dim] (freed if use_fp8_)
    FP8Weight fc_weight_fp8_;
    DeviceBuffer hidden_norm_;       // BF16 [8192]
    DeviceBuffer final_norm_;        // BF16 [8192]
    DeviceBuffer markov_w1_;         // BF16 [vocab_size, 256] (replicated, 128 MB)
    DeviceBuffer markov_w2_local_;   // BF16 [vocab_count, 256] (vocab-parallel, freed if use_fp8_)
    FP8Weight markov_w2_fp8_;        // FP8  [vocab_count, 256] + F32 scale (17 MB L2-resident!)
    DeviceBuffer conf_weight_;       // BF16 [8448] (optional confidence head)
    DeviceBuffer fused_ctx_kv_proj_; // BF16 [5 * 2 * local_kv_dim, 8192] (freed if use_fp8_)
    FP8Weight fused_ctx_kv_fp8_;
    DeviceBuffer d_ctx_kv_all_;      // BF16 [max_ingest, 5 * 2 * local_kv_dim]
    float conf_bias_ = 0.0f;
    float conf_threshold_ = 0.16f;   // Optimal cumulative early-exit threshold (0.0 = full 8-draft block, tunable via /debug/config)
    bool profile_enabled_ = false;
    std::vector<DraftLayer> layers_;

    // FP8 dynamic activation & output scratch
    DeviceBuffer d_one_;             // F32 [1] = 1.0f
    DeviceBuffer d_fp8_a_;           // FP8 [m_pad_max, max_K]
    DeviceBuffer d_fp8_a_scale_;     // F32 [m_pad_max]
    DeviceBuffer d_fp8_c_f32_;       // F32 [max_c_elems]

    // Reusable scratch buffers
    int max_ingest_ = 2048;
    DeviceBuffer d_ctx_taps_local_;  // BF16 [max_ingest, local_tap_dim]
    DeviceBuffer d_ctx_h_;           // BF16 [max_ingest, 8192]
    DeviceBuffer d_ctx_kv_;          // Fused BF16 [max_ingest, 2 * local_kv_dim]
    DeviceBuffer d_prev_toks_;       // Mapped pinned I32 [8]
    DeviceBuffer d_conf_out_;        // Mapped pinned F32 [8]
    DeviceBuffer d_base_conf_;       // Device F32 [8]

    DeviceBuffer d_block_toks_;      // Mapped pinned I32 [8]
    DeviceBuffer d_h_f32_;           // F32  [8, 8192]
    DeviceBuffer d_h_;               // BF16 [8, 8192]
    DeviceBuffer d_normed_;          // BF16 [8, 8192]
    DeviceBuffer d_qkv_;             // Fused BF16 [8, local_q_dim + 2*local_kv_dim]
    DeviceBuffer d_q_;               // BF16 [8, local_q_dim]
    DeviceBuffer d_k_block_;         // BF16 [local_kv_heads, 8, 128]
    DeviceBuffer d_v_block_;         // BF16 [local_kv_heads, 8, 128]
    DeviceBuffer d_attn_out_;        // BF16 [8, local_q_dim]
    DeviceBuffer d_delta_;           // BF16 [8, 8192]
    DeviceBuffer d_gate_up_;         // Fused BF16 [8, 2 * local_inter]
    DeviceBuffer d_gate_;            // BF16 [8, local_inter]
    DeviceBuffer d_logits_;          // F32  [8, vocab_count]
    DeviceBuffer d_argmax_send_;     // Mapped pinned F32 [2] (val, idx-as-float)
    DeviceBuffer d_argmax_recv_;     // Mapped pinned F32 [world * 2]
    DeviceBuffer d_beam_prev_;       // Mapped pinned I32 [MAX_TREE_BEAMS]
    DeviceBuffer d_beam_send_;       // Mapped pinned F32 [MAX_TREE_BEAMS * 7]
    DeviceBuffer d_beam_recv_;       // Mapped pinned F32 [world * MAX_TREE_BEAMS * 7]
};

namespace kernels {

// Capture target FP32 residual [T, H] into BF16 tap buffer [T, 5 * H] at slot tap_idx (0..4)
void dspark_capture_tap(const float* residual_f32, __nv_bfloat16* taps_bf16,
                        int num_tokens, int hidden, int tap_idx, int num_taps, cudaStream_t stream);

// Slice columns [col_start, col_start + col_count) from [T, total_cols] -> [T, col_count]
void dspark_slice_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                            int num_tokens, int total_cols, int col_start, int col_count,
                            cudaStream_t stream);

// BF16 RMSNorm (optional residual add: if delta != nullptr, h += delta in-place first!; optional fused FP8 quant!)
void dspark_rmsnorm_bf16(__nv_bfloat16* h, const __nv_bfloat16* delta,
                         const __nv_bfloat16* weight_bf16, __nv_bfloat16* out,
                         int rows, int hidden, float eps, cudaStream_t stream,
                         void* out_fp8 = nullptr, float* out_fp8_scale = nullptr,
                         int fp8_padded_rows = 0);

// F32 -> BF16 cast
void dspark_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t count, cudaStream_t stream);

// BF16 residual add: h += delta
void dspark_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* delta, size_t count, cudaStream_t stream);

// SwiGLU from packed [rows, 2 * inter] ([gate, up]) -> [rows, inter]
void dspark_swiglu_packed_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                               int rows, int inter, cudaStream_t stream);

// Qwen3-style QK-RMSNorm + split-half RoPE (i, i+64) + KV store from packed QKV/KV buffer:
//   is_ctx=true : packed_in is [rows, 2*Hkv*128] ([K, V]) -> k_ring, v_ring
//   is_ctx=false: packed_in is [rows, (Hq + 2*Hkv)*128] ([Q, K, V]) -> q_out, k_block, v_block
void dspark_qk_rope_store(
    const __nv_bfloat16* packed_in,
    __nv_bfloat16* q_out,
    const __nv_bfloat16* q_norm_bf16,
    const __nv_bfloat16* k_norm_bf16,
    __nv_bfloat16* k_dst,
    __nv_bfloat16* v_dst,
    int rows, int num_q_heads, int num_kv_heads, int head_dim,
    int base_pos, int ring_cap, bool is_ctx, float eps, float rope_theta, cudaStream_t stream,
    int custom_row_stride = 0);

// DSpark bidirectional block attention + sliding-window context attention (exact BF16!)
void dspark_block_attention_bf16(
    const __nv_bfloat16* q_block,   // [B, Hq, 128]
    const __nv_bfloat16* k_ctx,     // [Hkv, ring_cap, 128]
    const __nv_bfloat16* v_ctx,     // [Hkv, ring_cap, 128]
    const __nv_bfloat16* k_block,   // [Hkv, B, 128]
    const __nv_bfloat16* v_block,   // [Hkv, B, 128]
    __nv_bfloat16* out,             // [B, Hq, 128]
    int B, int num_q_heads, int num_kv_heads,
    int ctx_begin, int ctx_end, int ring_cap, float scale, cudaStream_t stream);

// VanillaMarkov step: local argmax over v in [0, vocab_count) of
//   base_logits[v] + dot(markov_w2_local[v, :], markov_w1[prev_token, :])
// Optionally computes fused step confidence = sigmoid(base_conf[step] + dot(markov_w1[prev_token], conf_w_markov))!
void dspark_markov_argmax(
    const float* base_logits,         // [vocab_count]
    const __nv_bfloat16* markov_w1,   // [vocab_size, 256]
    const __nv_bfloat16* markov_w2,   // [vocab_count, 256]
    int32_t prev_token,
    int vocab_count, int vocab_offset, int markov_rank,
    float* out_val, int32_t* out_idx, cudaStream_t stream,
    const float* base_conf_ptr = nullptr,
    const __nv_bfloat16* conf_w_markov = nullptr,
    float* out_step_conf = nullptr);

void dspark_markov_argmax_fp8(
    const float* base_logits,         // [vocab_count]
    const __nv_bfloat16* markov_w1,   // [vocab_size, 256]
    const void* markov_w2_fp8,        // [vocab_count, 256] E4M3
    const float* markov_w2_scale,     // [vocab_count] F32
    int32_t prev_token,
    int vocab_count, int vocab_offset, int markov_rank,
    float* out_val, int32_t* out_idx, cudaStream_t stream,
    const float* base_conf_ptr = nullptr,
    const __nv_bfloat16* conf_w_markov = nullptr,
    float* out_step_conf = nullptr);

// Single-pass L2-resident Multi-Beam Top-3 VanillaMarkov + Confidence kernel (1 <= num_beams <= 4):
// Reads markov_w2 ONCE across all active beams and writes 7 floats per beam:
//   [score0, idx0_bits, score1, idx1_bits, score2, idx2_bits, step_conf]
constexpr int MARKOV_BEAM_SUMMARY_FLOATS = 7;

void dspark_markov_top3_batch(
    const float* base_logits,         // [vocab_count]
    const __nv_bfloat16* markov_w1,   // [vocab_size, 256]
    const __nv_bfloat16* markov_w2,   // [vocab_count, 256] (if !use_fp8)
    const void* markov_w2_fp8,        // [vocab_count, 256] E4M3 (if use_fp8)
    const float* markov_w2_scale,     // [vocab_count] F32
    const int32_t* prev_tokens,       // [num_beams] device/mapped
    int num_beams,
    int vocab_count, int vocab_offset, int markov_rank,
    float* out_beam_summaries,        // [num_beams * MARKOV_BEAM_SUMMARY_FLOATS]
    cudaStream_t stream,
    const float* base_conf_ptr = nullptr,
    const __nv_bfloat16* conf_w_markov = nullptr);

void dspark_conf_base(
    const __nv_bfloat16* normed_h,
    const __nv_bfloat16* conf_w,
    float* out_base_conf,
    int rows, int hidden, float bias, cudaStream_t stream);

void dspark_confidence_head(
    const __nv_bfloat16* normed_h,
    const __nv_bfloat16* conf_w,
    const __nv_bfloat16* markov_w1,
    const int32_t* prev_toks,
    float* out_conf,
    int rows, int hidden, int markov_rank, float bias, cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
