#pragma once

#include "spark/types.h"
#include <cstdint>

namespace spark {
namespace kernels {

// ===================== Ergo Core Operators =====================

// Lookup token embeddings into FP32 residual buffer [num_tokens, hidden_size]
// Supports both F32 and BF16 embedding tables (and TP vocab-parallel sharding via vocab_start/vocab_count)
void ergo_embedding_lookup(
    const int32_t* token_ids,
    const void* embed_table,
    DType embed_dtype,
    float* residual_out,
    int num_tokens,
    int hidden_size,
    int vocab_start,
    int vocab_count,
    cudaStream_t stream);

// RMSNorm: float32 input -> bf16 output (or bf16 -> bf16), F32 weight [hidden_size]
void ergo_rmsnorm_f32_to_bf16(
    const float* x_f32,
    const float* weight_f32,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Fused Ergo spherical residual boundary:
//   If shared_bf16 != nullptr:
//     s_norm = bf16(RMSNorm(shared_bf16, shared_scale))
//     branch = bf16(branch_bf16 + s_norm)
//   b_norm = RMSNorm(branch, post_w)    [in fp32]
//   alpha = sigmoid(res_scale), beta = sqrt(1 - alpha^2)
//   residual_out = alpha * b_norm + beta * residual_in   [in fp32]
//   If next_w != nullptr && next_out != nullptr:
//     next_out = bf16(RMSNorm(residual_out, next_w))
void ergo_spherical_residual_norm(
    const __nv_bfloat16* branch_bf16,
    const float* residual_in,
    const float* post_w,
    const float* res_scale,
    const float* next_w,              // optional
    const __nv_bfloat16* shared_bf16, // optional (for MoE layer)
    const float* shared_scale,        // optional
    float* residual_out,
    __nv_bfloat16* next_out_bf16,     // optional
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Fused QKV unpack (from [T, (Hq + 2*Hkv)*D] contiguous [Q, K, V]) +
// Per-head QK RMSNorm (eps=1e-12, BF16 rounded) +
// Interleaved RoPE (local layers) OR NoPE + qk_scale (global layers) +
// Direct scatter into HybridKVCache!
void ergo_qkv_norm_rope_cache(
    const __nv_bfloat16* qkv_packed,  // [T, (Hq + 2*Hkv)*D]
    const float* q_norm_w,            // [D]
    const float* k_norm_w,            // [D]
    const int32_t* positions,         // [T] (RoPE sequence positions; for draft tree = past_len + depth[tok])
    __nv_bfloat16* q_out,             // [T, Hq, D]
    __nv_bfloat16* k_cache,           // [Hkv, cache_cap, D] (or nullptr if FP8)
    __nv_bfloat16* v_cache,           // [Hkv, cache_cap, D] (or nullptr if FP8)
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int cache_cap,
    bool is_local_ring,               // true: ring index = slot % cache_cap + interleaved RoPE; false: direct slot + NoPE
    float eps,
    float rope_theta,
    float global_qk_scale,
    cudaStream_t stream,
    uint8_t* k_cache_fp8 = nullptr,
    half* k_scale = nullptr,
    uint8_t* v_cache_fp8 = nullptr,
    half* v_scale = nullptr,
    int tree_past_len = -1);          // >= 0: write KV to unique slot (tree_past_len + tok) while RoPE uses positions[tok]!

// Descriptor for 64-layer single-launch in-place winning-branch KV + Tap compaction (~5 us total!)
struct KvLayerCompactDesc {
    __nv_bfloat16* k_bf16;
    __nv_bfloat16* v_bf16;
    uint8_t* k_fp8;
    half* k_scale;
    uint8_t* v_fp8;
    half* v_scale;
    int32_t cache_cap;
    int32_t is_local_ring;
};

void ergo_compact_tree_kv_and_taps(
    const KvLayerCompactDesc* layers,  // [num_layers] device/mapped
    int num_layers,
    int num_kv_heads,
    int past_len,
    const int32_t* win_nodes,          // [accepted] device/mapped (strictly increasing, win_nodes[0] == 0)
    int accepted,
    __nv_bfloat16* d_taps,             // [max_T, total_tap_dim] (optional, nullptr if no drafter)
    int total_tap_dim,
    cudaStream_t stream);

// Precompute exact spherical residual coefficients alpha = sigmoid(s), beta = sqrt(1 - alpha^2) once at load!
void ergo_precompute_spherical_ab(
    const float* res_scale,
    float* alpha_out,
    float* beta_out,
    int hidden_size,
    cudaStream_t stream);

// Vectorized fast path using precomputed alpha/beta (zero expf/sqrtf during inference!)
// Optional fused per-row FP8 E4M3 quantization of next_out_bf16 eliminates 128 quant launches + 16 GB DRAM reads!
void ergo_spherical_residual_norm_ab(
    const __nv_bfloat16* branch_bf16,
    const float* residual_in,
    const float* post_w,
    const float* alpha_w,
    const float* beta_w,
    const float* next_w,              // optional
    const __nv_bfloat16* shared_bf16, // optional
    const float* shared_scale,        // optional
    float* residual_out,
    __nv_bfloat16* next_out_bf16,     // optional
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream,
    void* next_out_fp8 = nullptr,
    float* next_out_fp8_scale = nullptr,
    int fp8_padded_rows = 0);

// High-occupancy custom BF16->FP32 Router GEMM for small-M decode (T <= 16, N % 8 == 0, gate_kernel [K, N])
void ergo_router_gemm_smallm(
    const __nv_bfloat16* x,            // [T, K]
    const __nv_bfloat16* gate_kernel,  // [K, N] row-major!
    float* router_logits,              // [T, N] FP32
    int T, int N, int K,
    cudaStream_t stream);

// Zero-memset, zero-atomic Split-K=12 (48-CTA exact 1-wave on GB10!) Router GEMM + Sigmoid Top-K for T <= 16:
// split_scratch must hold at least 12 * 16 * N floats (192 KiB, L2-resident).
void ergo_router_smallm_split_topk(
    const __nv_bfloat16* x,            // [T, K]
    const __nv_bfloat16* gate_kernel,  // [K, N] row-major!
    const float* router_bias,          // [N]
    float* split_scratch,              // [12, T, N] FP32
    int32_t* top_ids,                  // [T, top_k]
    float* top_weights,                // [T, top_k]
    int T, int N, int K, int top_k,
    float routed_scaling_factor,
    cudaStream_t stream);

// Sigmoid + router_bias Top-K router (top_k = 8, exact reference rounding)
void ergo_sigmoid_topk_router(
    const float* router_logits,       // [T, E]
    const float* router_bias,         // [E]
    int32_t* top_ids,                 // [T, K]
    float* top_weights,               // [T, K]
    int num_tokens,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    cudaStream_t stream);

// Exact BF16 ReLU^2: y = bf16(max(f32(x), 0)^2)
void ergo_relu2_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int64_t count,
    cudaStream_t stream);

// Per-expert output RMSNorm + weighted sum across local rank's owned experts.
// ey has shape [T, top_k, hidden_size] (only slots where expert_id in [expert_start, expert_end) are populated).
// Outputs [T, hidden_size] in BF16 (partial sum for this EP rank — ready for single AllReduce!).
void ergo_expert_rmsnorm_weighted_sum(
    const __nv_bfloat16* ey,          // [T, top_k, hidden_size]
    const float* local_expert_norm_w, // [num_local_experts, hidden_size]
    const int32_t* top_ids,           // [T, top_k]
    const float* top_weights,         // [T, top_k]
    __nv_bfloat16* out_bf16,          // [T, hidden_size]
    int num_tokens,
    int hidden_size,
    int expert_start,
    int num_local_experts,
    int top_k,
    float eps,
    cudaStream_t stream);

// ===================== EXL3 (MCG Codebook) Kernels =====================

// Descriptor for one active local routed expert in grouped small-M MoE execution (T <= 16)
struct Exl3ExpertTask {
    const uint16_t* up_trellis;
    const half* up_suh;
    const half* up_svh;
    const uint16_t* dn_trellis;
    const half* dn_suh;
    const half* dn_svh;
    int32_t offset;  // starting row in packed [total_pairs] buffers
    int32_t m;       // number of tokens routed to this expert (0 = inactive)
    const float* expert_norm_w = nullptr;  // optional [hidden] F32 per-expert output RMSNorm weight
};

// Zero-sync 100% GPU-driven MoE task builder for decode / speculative verify (T <= 16, num_local_experts <= 64):
// Eliminates all 63 per-layer cudaStreamSynchronize host stalls!
void ergo_build_moe_tasks_gpu(
    const int32_t* top_ids,                // [T * top_k] device
    const Exl3ExpertTask* base_tasks,      // [num_local_experts] device (pre-populated weight pointers)
    Exl3ExpertTask* out_tasks,             // [num_local_experts] device (populated with offset & m; m=0 if inactive)
    int32_t* out_pair_tok_ids,             // [T * top_k] device
    int32_t* out_pair_slot_ids,            // [T * top_k] device
    int32_t* out_pair_task_idx,            // [T * top_k] device (-1 for unused tail slots >= total_pairs)
    int T, int top_k, int expert_start, int num_local_experts,
    cudaStream_t stream);

// Zero-sync 100% GPU-driven Prefill MoE task + tile builder for ANY chunk T (eliminates all 63 host syncs in prefill!):
void ergo_build_prefill_moe_tiles_gpu(
    const int32_t* top_ids,                // [T * top_k] device
    const Exl3ExpertTask* base_tasks,      // [num_local_experts] device
    Exl3ExpertTask* out_tasks,             // [num_local_experts] device
    struct Exl3PrefillTile* out_tiles,     // [max_tiles_cap] device (padded with task_idx = -1 for unused slots!)
    int32_t* out_pair_tok_ids,             // [max_pairs_cap] device
    int32_t* out_pair_slot_ids,            // [max_pairs_cap] device
    int32_t* out_pair_task_idx,            // [max_pairs_cap] device (padded with -1 for unused slots!)
    int T, int top_k, int expert_start, int num_local_experts,
    int tile_bm, int max_pairs_cap, int max_tiles_cap,
    cudaStream_t stream);

// Input Hadamard rotation: xh = fp16(FWHT_128(x * suh) / sqrt(128))
void exl3_rot_in_bf16(
    const __nv_bfloat16* x,   // [M, K]
    const half* suh,          // [K]
    half* xh,                 // [M, K]
    int M, int K,
    cudaStream_t stream);

// Fused row-gather + input Hadamard rotation for prefill MoE:
//   xh[r, :] = fp16(FWHT_128(x[row_ids[r], :] * suh) / sqrt(128))
void exl3_gather_rot_in_bf16(
    const __nv_bfloat16* x,      // [T, K]
    const int32_t* row_ids,      // [M]
    const half* suh,             // [K]
    half* xh,                    // [M, K]
    int M, int K,
    cudaStream_t stream);

// High-speed EXL3 MCG GEMM: y[M, N] = (FWHT_128((xh @ dequant(trellis))) / sqrt(128)) * svh
// Supports bpw = 2 (up_proj) and bpw = 3 (down_proj) using mma.sync.aligned.m16n8k16!
// Automatically dispatches split-K decode path (small M), Shared-A BM=32 prefill (M>=20), or BM=64 prefill (M>=128).
void exl3_mcg_gemm(
    const half* xh,           // [M, K] rotated FP16 input
    const uint16_t* trellis,  // [K/16, N/16, bpw*16] packed EXL3 tiles
    const half* svh,          // [N]
    __nv_bfloat16* y,         // [M, N]
    float* scratch_z,         // scratch buffer for split-K accumulation
    int M, int K, int N,
    int bpw,                  // 2 or 3
    cudaStream_t stream);

// Fused up_proj EXL3 GEMM + exact BF16 ReLU^2 + down_proj input Hadamard rotation (zero intermediate DRAM!):
//   mid_rot = fp16(FWHT_128(bf16(ReLU^2(bf16(up_gemm(xh)))) * dn_suh) / sqrt(128))
void exl3_mcg_gemm_up_relu2_rot(
    const half* xh,
    const uint16_t* up_trellis,
    const half* up_svh,
    const half* dn_suh,
    half* mid_rot_out,
    float* scratch_z,
    int M, int K, int N,
    int bpw,
    cudaStream_t stream);

// Fused down_proj EXL3 GEMM + direct scatter into d_expert_slots[tok_ids[r], slot_ids[r], :]
void exl3_mcg_gemm_down_scatter(
    const half* mid_rot,
    const uint16_t* dn_trellis,
    const half* dn_svh,
    __nv_bfloat16* expert_slots,  // [T, top_k, N]
    const int32_t* tok_ids,       // [M]
    const int32_t* slot_ids,      // [M]
    float* scratch_z,
    int M, int K, int N, int top_k,
    int bpw,
    cudaStream_t stream);

// Grouped 3-kernel small-M MoE execution across ALL active local experts in a layer (T <= 16):
//   1) exl3_grouped_gather_rot_in_bf16: gathers & rotates inputs for all active (expert, tok) pairs
//   2) exl3_grouped_up_relu2_rot:       runs all active up_projs + ReLU^2 + down_rot_in in 1 launch!
//   3) exl3_grouped_down_scatter:       runs all active down_projs + scatter into expert_slots in 1 launch!
void exl3_grouped_gather_rot_in_bf16(
    const __nv_bfloat16* x,          // [T, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    const int32_t* pair_task_idx,    // [total_pairs]
    const int32_t* pair_tok_ids,     // [total_pairs]
    half* xh_packed,                 // [total_pairs, K]
    int total_pairs, int K,
    cudaStream_t stream,
    int grid_pairs = 0);

// Descriptor for one 32-row tile in grouped prefill MoE (all active local experts in 1 launch!)
struct Exl3PrefillTile {
    int32_t task_idx;  // index into Exl3ExpertTask array
    int32_t m0;        // local row offset inside this expert (0, 32, 64, ...)
};

void exl3_grouped_up_relu2_rot(
    const half* xh_packed,           // [total_pairs, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    half* mid_rot_packed,            // [total_pairs, N]
    int num_active, int K, int N, int bpw,
    cudaStream_t stream,
    float* split_scratch = nullptr,
    const int32_t* pair_task_idx = nullptr,
    int max_pairs = 0,
    int grid_active = 0,
    uint32_t* splitk_counters = nullptr);

void exl3_grouped_down_scatter(
    const half* mid_rot_packed,      // [total_pairs, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    const int32_t* pair_tok_ids,     // [total_pairs]
    const int32_t* pair_slot_ids,    // [total_pairs]
    __nv_bfloat16* expert_slots,     // [T, top_k, N]
    int num_active, int K, int N, int top_k, int bpw,
    cudaStream_t stream,
    float* split_scratch = nullptr,
    const int32_t* pair_task_idx = nullptr,
    int max_pairs = 0,
    int grid_active = 0,
    uint32_t* splitk_counters = nullptr);

// Grouped BM=32 KT=32 Prefill MoE across ALL active local experts in ONE launch (zero tail-wave waste!)
void exl3_grouped_prefill_up_relu2_rot(
    const half* xh_packed,           // [total_pairs, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    const Exl3PrefillTile* tiles,    // [num_tiles]
    half* mid_rot_packed,            // [total_pairs, N]
    int num_tiles, int K, int N, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0);

void exl3_grouped_prefill_down_scatter(
    const half* mid_rot_packed,      // [total_pairs, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    const Exl3PrefillTile* tiles,    // [num_tiles]
    const int32_t* pair_tok_ids,     // [total_pairs]
    const int32_t* pair_slot_ids,    // [total_pairs]
    __nv_bfloat16* expert_slots,     // [T, top_k, N]
    int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0);

// Grouped BM=64 Prefill MoE across ALL active local experts (2x fewer trellis weight reads & MCG ALU at T >= 1024!)
void exl3_grouped_prefill64_up_relu2_rot(
    const half* xh_packed,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    half* mid_rot_packed,
    int num_tiles, int K, int N, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0);

void exl3_grouped_prefill64_down_scatter(
    const half* mid_rot_packed,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids,
    const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots,
    int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0);

// Grouped BM=128 (2x4 warps = 256 threads) Prefill MoE for large chunks (T >= 4096 -> halves EXL3 weight reads vs BM=64!)
void exl3_grouped_prefill128_up_relu2_rot(
    const half* xh_packed,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    half* mid_rot_packed,
    int num_tiles, int K, int N, int bpw,
    cudaStream_t stream);

void exl3_grouped_prefill128_down_scatter(
    const half* mid_rot_packed,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids,
    const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots,
    int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream);

// ===================== Dynamic Per-Token x Per-Channel FP8 (E4M3) Blackwell Tensor Core Helpers =====================

void ergo_transpose_bf16(
    const __nv_bfloat16* src,  // [rows, cols]
    __nv_bfloat16* dst,        // [cols, rows]
    int rows, int cols,
    cudaStream_t stream);

void ergo_quant_bf16_to_fp8_per_row(
    const __nv_bfloat16* src,  // [real_rows, cols]
    void* dst_fp8,             // [padded_rows, cols] __nv_fp8_e4m3 (rows >= real_rows zeroed!)
    float* row_scales,         // [padded_rows] (rows >= real_rows set to 0.0f!)
    int real_rows, int padded_rows, int cols,
    cudaStream_t stream);

void ergo_dequant_f32_rowcol(
    const float* c_f32,        // [padded_rows, cols]
    const float* row_scales,   // [padded_rows]
    const float* col_scales,   // [cols]
    void* out,                 // [real_rows, cols] BF16 or FP32
    int real_rows, int cols,
    DType out_dtype,
    cudaStream_t stream);

// 2x lower DRAM bandwidth BF16-intermediate FP8 dequant (exact same exponent range as FP32) + optional fused ReLU^2!
void ergo_dequant_bf16_rowcol(
    const __nv_bfloat16* c_bf16, // [padded_rows, cols]
    const float* row_scales,     // [padded_rows]
    const float* col_scales,     // [cols]
    __nv_bfloat16* out_bf16,     // [real_rows, cols]
    int real_rows, int cols,
    bool apply_relu2,
    cudaStream_t stream);

// Fused BF16-intermediate FP8 dequant + exact BF16 ReLU^2 + per-row FP8 E4M3 quant (eliminates intermediate BF16 DRAM!)
void ergo_dequant_bf16_relu2_quant_fp8(
    const __nv_bfloat16* c_bf16, // [padded_rows, cols]
    const float* in_row_scales,  // [padded_rows] (may alias out_row_scales!)
    const float* col_scales,     // [cols]
    void* out_fp8,               // [padded_rows, cols] __nv_fp8_e4m3 (rows >= real_rows zeroed)
    float* out_row_scales,       // [padded_rows] (rows >= real_rows set to 0.0f)
    int real_rows, int padded_rows, int cols,
    cudaStream_t stream);

void ergo_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    size_t count,
    cudaStream_t stream);

// ===================== Fused FP8 m16n8k32 (Blackwell sm_121) Zero-Sync Prefill EXL3 Kernels =====================
// Fused gather + input Hadamard rotation + per-row FP8 E4M3 quantization (zero host sync via grid_pairs!)
void exl3_grouped_gather_rot_in_fp8(
    const __nv_bfloat16* x,          // [T, K]
    const Exl3ExpertTask* tasks,     // [num_active]
    const int32_t* pair_task_idx,    // [max_pairs] (-1 sentinel terminates)
    const int32_t* pair_tok_ids,     // [max_pairs]
    void* xh_fp8_packed,             // [max_pairs, K] __nv_fp8_e4m3
    float* xh_scales,                // [max_pairs] F32
    int max_pairs, int K,
    cudaStream_t stream,
    int grid_pairs = 0);

// Zero-sync per-row FP16 -> FP8 quantization for packed mid_rot buffers (pair_task_idx < 0 terminates!)
void exl3_grouped_quant_f16_to_fp8(
    const half* src_f16,             // [max_pairs, K]
    const int32_t* pair_task_idx,    // [max_pairs] (-1 sentinel terminates)
    void* dst_fp8,                   // [max_pairs, K] __nv_fp8_e4m3
    float* dst_scales,               // [max_pairs] F32
    int max_pairs, int K,
    cudaStream_t stream,
    int grid_pairs = 0);

// Zero-sync 1-launch Fused EXL3->FP8 m16n8k32 (BM=128 & BM=64, BN=128, KT=64) Prefill Up+ReLU^2+Rot & Down+Scatter!
void exl3_grouped_prefill128_fp8_up_relu2_rot(
    const void* xh_fp8_packed,
    const float* in_scales,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    half* mid_rot_packed,
    int num_tiles, int K, int N, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0,
    int min_m = 1);

void exl3_grouped_prefill128_fp8_down_scatter(
    const void* mid_fp8_packed,
    const float* mid_scales,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids,
    const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots,
    int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0,
    int min_m = 1);

void exl3_grouped_prefill64_fp8_up_relu2_rot(
    const void* xh_fp8_packed,
    const float* in_scales,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    half* mid_rot_packed,
    int num_tiles, int K, int N, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0,
    int tile_bm_arg = 64);

void exl3_grouped_prefill64_fp8_down_scatter(
    const void* mid_fp8_packed,
    const float* mid_scales,
    const Exl3ExpertTask* tasks,
    const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids,
    const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots,
    int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream,
    int grid_tiles = 0,
    int tile_bm_arg = 64);

// Unpack EXL3 MCG trellis [K/16, N/16, bpw*16] directly to row-major W_fp8[N_slice, K] (4-8 MiB L2-hot, scaled x32.0f!)
void exl3_unpack_to_fp8_nk(
    const uint16_t* trellis,
    void* w_fp8_nk,
    int K, int N, int bpw,
    cudaStream_t stream,
    int n_off = 0, int N_slice = 0);

// Fused up_proj epilogue: FWHT_128 * (in_scale * HAD_SCALE / 32 * up_svh) -> BF16 -> ReLU^2 -> BF16 -> * dn_suh -> FWHT_128 -> FP8!
void exl3_epilogue_up_relu2_rot_fp8(
    const __nv_bfloat16* c_bf16,     // [m, N] (N = 4096)
    const float* in_scales,          // [m]
    const half* up_svh,              // [N]
    const half* dn_suh,              // [N]
    void* mid_fp8_out,               // [m, N] __nv_fp8_e4m3
    float* mid_scales_out,           // [m] F32
    int m, int N,
    cudaStream_t stream);

// Fused down_proj epilogue: FWHT_128 * (mid_scale * HAD_SCALE / 32 * dn_svh) -> BF16 -> per-expert RMSNorm -> * top_w -> direct BF16 accum into branch_bf16[tok]!
// 100% race-free without atomics because every token routed to a single expert is unique!
void exl3_epilogue_down_rmsnorm_accum(
    const __nv_bfloat16* c_bf16,     // [m, H] (H = 8192)
    const float* mid_scales,         // [m]
    const half* dn_svh,              // [H]
    const float* expert_norm_w,      // [H] F32
    const int32_t* tok_ids,          // [m]
    const int32_t* slot_ids,         // [m]
    const float* top_weights,        // [T, top_k]
    __nv_bfloat16* branch_bf16,      // [T, H] BF16 accumulator (d_branch_ptr directly!)
    int m, int H, int top_k, float eps,
    cudaStream_t stream);

// Exact reference dequantization of an EXL3 MCG matrix [K, N] to FP32 (for unit tests)
void exl3_mcg_dequant_to_f32(
    const uint16_t* trellis,  // [K/16, N/16, bpw*16]
    const half* suh,          // [K]
    const half* svh,          // [N]
    float* W_out,             // [K, N] row-major
    int K, int N, int bpw,
    cudaStream_t stream);

// ===================== Hybrid Exact-BF16 FlashAttention =====================

// Supports BOTH:
//   - Prefill (num_tokens >= 1, with causal mask + optional sliding window 512)
//   - Long-context Decode (num_tokens == 1, Split-KV FlashDecoding across up to 1M tokens!)
// Q: [T, Hq, D] BF16
// K_cache, V_cache: [Hkv, cache_cap, D] BF16
// Out: [T, Hq, D] BF16
// split_scratch: scratch buffer for Split-KV partial outputs & lse (size >= max_splits * Hq * (D + 2) floats)
void hybrid_flash_attention_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    float* split_scratch,
    int num_tokens,
    int past_len,             // number of tokens already in cache BEFORE this chunk
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int cache_cap,
    int window_size,          // sliding window size (512) when is_local_ring == true (cache_cap >= window_size)
    bool is_local_ring,       // true: sliding window of size window_size in ring buffer of size cache_cap
    float attn_scale,
    cudaStream_t stream,
    const uint8_t* k_cache_fp8 = nullptr,
    const half* k_scale = nullptr,
    const uint8_t* v_cache_fp8 = nullptr,
    const half* v_scale = nullptr,
    const uint32_t* tree_masks = nullptr,        // optional [num_tokens] ancestor bitmasks for speculative tree verify!
    const int32_t* query_positions = nullptr);   // optional [num_tokens] true sequence positions (past_len + depth[tok])

// ===================== Sampling / Utilities =====================

// Local argmax over [vocab_chunk] float logits -> writes (max_val, local_idx + vocab_offset)
void argmax_f32(
    const float* logits,
    int count,
    int vocab_offset,
    float* out_val,
    int32_t* out_idx,
    cudaStream_t stream);

// High-occupancy batched multi-row argmax over [num_rows, count] float logits -> writes packed [num_rows * 2]
// (val_f32, idx_as_f32_bits) pairs ready for a SINGLE AllGather across all verify rows!
void argmax_multirow_f32(
    const float* logits,      // [num_rows, count]
    int num_rows,
    int count,
    int vocab_offset,
    float* out_pairs,         // [num_rows * 2]
    cudaStream_t stream);

// Batched multi-row distributed Top-K / Top-P / Gumbel-Max summary over [num_rows, count] float logits!
// For each row, writes SAMPLE_SUMMARY_FLOATS (132) floats:
//   [0] = shard_max_logit, [1] = shard_sum_exp((l - shard_max)*inv_temp),
//   [2] = shard_best_gumbel, [3] = shard_best_gumbel_global_idx_bits,
//   [4 .. 131] = sorted descending Top-64 (logit_f32, global_idx_bits) pairs!
constexpr int SAMPLE_TOP_K_LOCAL = 64;
constexpr int SAMPLE_SUMMARY_FLOATS = 4 + 2 * SAMPLE_TOP_K_LOCAL;  // 132 floats = 528 B/row

void sample_multirow_summary_f32(
    const float* logits,      // [num_rows, count]
    int num_rows,
    int count,
    int vocab_offset,
    float inv_temp,
    uint64_t rng_seed,
    float* out_summaries,     // [num_rows * SAMPLE_SUMMARY_FLOATS]
    cudaStream_t stream);

// Fixed-order rank reduction on GPU: dst[i] = sum_{r=0..W-1} partials[r * count + i]
void reduce_rank_order_bf16(
    const __nv_bfloat16* partials,  // [W, count]
    __nv_bfloat16* dst,             // [count]
    int world_size,
    size_t count,
    cudaStream_t stream);

void reduce_rank_order_f32(
    const float* partials,          // [W, count]
    float* dst,                     // [count]
    int world_size,
    size_t count,
    cudaStream_t stream);

}  // namespace kernels
}  // namespace spark
