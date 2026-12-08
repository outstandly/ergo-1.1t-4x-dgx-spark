// Exact BF16 Hybrid FlashAttention for Ergo (and future GQA / sliding-window models):
//   - Prefill (num_tokens >= 1): warp-per-(token, q_head) online-softmax FlashAttention with vectorized
//     128-bit loads, causal masking, and native 512-token ring-buffer sliding window on local layers!
//   - Long-context Decode (num_tokens == 1): Split-KV FlashDecoding across up to 64 splits per head
//     so 100K-1M global contexts saturate full GB10 LPDDR5X bandwidth!

#include "spark/kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <algorithm>

namespace spark {
namespace kernels {
namespace {

// Exact zero-multiply E4M3 -> unscaled BF16 unpack (every E4M3 float is 100% bit-exact in BF16;
// per-token K/V scales are folded algebraically into S[nb] * s_ks[c] and P * s_vs[c] with 0 extra ops!):
__device__ __forceinline__ uint2 load_kv_vec4_bf16_unscaled(
    const __nv_bfloat16* bf16_head,
    const uint8_t* fp8_head,
    int slot, int lane) {
    const size_t off = static_cast<size_t>(slot) * 128 + lane * 4;
    if (fp8_head != nullptr) {
        const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(fp8_head + off));
        const __half2_raw hr0 = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(q & 0xffffu), __NV_E4M3);
        const __half2_raw hr1 = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(q >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hr0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hr1));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x, f1.y);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                          *reinterpret_cast<const uint32_t*>(&b1));
    }
    return *reinterpret_cast<const uint2*>(bf16_head + off);
}

__device__ __forceinline__ uint2 load_kv_vec4_bf16(
    const __nv_bfloat16* bf16_head,
    const uint8_t* fp8_head,
    const half* scale_head,
    int slot, int lane) {
    const size_t off = static_cast<size_t>(slot) * 128 + lane * 4;
    if (fp8_head != nullptr) {
        const float sc = __half2float(__ldg(scale_head + slot));
        const uint32_t q = __ldg(reinterpret_cast<const uint32_t*>(fp8_head + off));
        const float4 f = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(&q));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(f.z * sc, f.w * sc);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                          *reinterpret_cast<const uint32_t*>(&b1));
    }
    return *reinterpret_cast<const uint2*>(bf16_head + off);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Tensor Core BF16 MMA FlashAttention-2 Prefill Kernel (head_dim == 128, exact BF16)!
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 on GB10 Blackwell Tensor Cores:
//   - Block covers BR = 64 query tokens (4 warps x 16 query rows each) of one q_head!
//   - Tiles K/V in BC = 32 columns in shared memory (16 KiB total) — 16x less DRAM traffic than warp-per-token!
//   - Computes S[16, 32] = Q[16, 128] @ K[32, 128]^T via 4x8 Tensor Core MMAs,
//     exact online softmax in FP32 with causal + 512-window ring-buffer masking,
//     and O[16, 128] += P[16, 32] @ V[32, 128] via 16x2 Tensor Core MMAs!
constexpr int FA_BR = 64;
constexpr int FA_BC = 32;

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float warp_max_4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float warp_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__global__ __launch_bounds__(128) void flash_attn_prefill_tc_d128_k(
    const __nv_bfloat16* __restrict__ q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ k_cache,  // [Hkv, cache_cap, 128]
    const __nv_bfloat16* __restrict__ v_cache,  // [Hkv, cache_cap, 128]
    __nv_bfloat16* __restrict__ out,            // [T, Hq, 128]
    int num_tokens, int past_len,
    int num_q_heads, int num_kv_heads, int cache_cap, int window_size,
    bool is_local_ring, float attn_scale,
    const uint8_t* __restrict__ k_cache_fp8,
    const half* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8,
    const half* __restrict__ v_scale,
    const uint32_t* __restrict__ tree_masks,
    const int32_t* __restrict__ query_positions) {
    const int warp = threadIdx.x >> 5;  // 0..3 -> 16 query rows per warp
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;            // 0..7
    const int t = lane & 3;             // 0..3

    const int blk_tok0 = blockIdx.x * FA_BR;
    const int qh = blockIdx.y;
    const int warp_tok0 = blk_tok0 + warp * 16;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;

    const int blk_first_pos = tree_masks ? past_len : (past_len + blk_tok0);
    const int blk_last_pos = tree_masks ? (past_len + num_tokens - 1)
                                        : (past_len + min(num_tokens - 1, blk_tok0 + FA_BR - 1));
    const int blk_kv_start = is_local_ring ? max(0, blk_first_pos - window_size + 1) : 0;
    const int blk_kv_end = blk_last_pos + 1;

    // Load this warp's 16x128 Q tile directly into registers (8 k16 slices x 4 uint32 = 32 regs!)
    uint32_t q_frag[8][4];
    const int r0_tok = warp_tok0 + g;
    const int r1_tok = warp_tok0 + g + 8;
    const bool r0_ok = (r0_tok < num_tokens);
    const bool r1_ok = (r1_tok < num_tokens);
    const uint32_t* q_row0 = r0_ok ? reinterpret_cast<const uint32_t*>(q + (static_cast<size_t>(r0_tok) * num_q_heads + qh) * 128) : nullptr;
    const uint32_t* q_row1 = r1_ok ? reinterpret_cast<const uint32_t*>(q + (static_cast<size_t>(r1_tok) * num_q_heads + qh) * 128) : nullptr;

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k_u32 = ks * 8 + t;
        q_frag[ks][0] = r0_ok ? __ldg(q_row0 + k_u32) : 0u;
        q_frag[ks][1] = r1_ok ? __ldg(q_row1 + k_u32) : 0u;
        q_frag[ks][2] = r0_ok ? __ldg(q_row0 + k_u32 + 4) : 0u;
        q_frag[ks][3] = r1_ok ? __ldg(q_row1 + k_u32 + 4) : 0u;
    }

    // Output accumulator O[16, 128] = 16 n8 halves x 4 floats = 64 regs/lane
    float acc_o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc_o[j][0] = 0.0f; acc_o[j][1] = 0.0f;
        acc_o[j][2] = 0.0f; acc_o[j][3] = 0.0f;
    }

    float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
    float l0 = 0.0f, l1 = 0.0f;

    const int pos0 = (query_positions && r0_ok) ? query_positions[r0_tok] : (past_len + r0_tok);
    const int pos1 = (query_positions && r1_ok) ? query_positions[r1_tok] : (past_len + r1_tok);
    const uint32_t tmask0 = (tree_masks && r0_ok) ? tree_masks[r0_tok] : 0u;
    const uint32_t tmask1 = (tree_masks && r1_ok) ? tree_masks[r1_tok] : 0u;
    const int kv_s0 = is_local_ring ? max(0, pos0 - window_size + 1) : 0;
    const int kv_s1 = is_local_ring ? max(0, pos1 - window_size + 1) : 0;

    const __nv_bfloat16* k_head = k_cache ? (k_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const __nv_bfloat16* v_head = v_cache ? (v_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* k_head_fp8 = k_cache_fp8 ? (k_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* v_head_fp8 = v_cache_fp8 ? (v_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const half* ks_head = k_scale ? (k_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;
    const half* vs_head = v_scale ? (v_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;

    // 16 KiB shared memory for K[32][128] + V[32][128] (padded stride 136) + 256 B per-token scales!
    __shared__ __nv_bfloat16 s_k[FA_BC][136];
    __shared__ __nv_bfloat16 s_v[FA_BC][136];
    __shared__ float s_ks[FA_BC];
    __shared__ float s_vs[FA_BC];

    for (int tile_p = blk_kv_start; tile_p < blk_kv_end; tile_p += FA_BC) {
        const int tile_len = min(FA_BC, blk_kv_end - tile_p);

        if (warp == 0) {
            if (lane < tile_len) {
                const int slot = is_local_ring ? ((tile_p + lane) % cache_cap) : (tile_p + lane);
                s_ks[lane] = ks_head ? (attn_scale * __half2float(__ldg(ks_head + slot))) : attn_scale;
                s_vs[lane] = vs_head ? __half2float(__ldg(vs_head + slot)) : 1.0f;
            } else {
                s_ks[lane] = 0.0f;
                s_vs[lane] = 0.0f;
            }
        }

        // Cooperative coalesced load of K and V into shared memory (zero per-element scale multiplies!)
        for (int r = warp; r < FA_BC; r += 4) {
            if (r < tile_len) {
                const int p = tile_p + r;
                const int slot = is_local_ring ? (p % cache_cap) : p;
                *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = load_kv_vec4_bf16_unscaled(k_head, k_head_fp8, slot, lane);
                *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = load_kv_vec4_bf16_unscaled(v_head, v_head_fp8, slot, lane);
            } else {
                *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via mma.m16n8k16 (4 n8 tiles of 8 cols each)
        float S[4][4];
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            S[nb][0] = 0.0f; S[nb][1] = 0.0f; S[nb][2] = 0.0f; S[nb][3] = 0.0f;
            const int k_row = nb * 8 + g;  // B col index = K row index!
            const uint32_t* k_ptr = reinterpret_cast<const uint32_t*>(&s_k[k_row][0]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b[2];
                int k_u32 = ks * 8 + t;
                b[0] = k_ptr[k_u32];
                b[1] = k_ptr[k_u32 + 4];
                mma_bf16_m16n8k16(S[nb], q_frag[ks], b);
            }
        }

        // 2. Apply fused (attn_scale * k_scale) + causal/sliding-window/tree mask + online softmax in FP32
        float row_m0 = -3.402823466e+38f;
        float row_m1 = -3.402823466e+38f;
#pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            const int c0 = nb * 8 + 2 * t;
            const int c1 = c0 + 1;
            const int p_c0 = tile_p + c0;
            const int p_c1 = p_c0 + 1;
            bool ok00, ok01, ok10, ok11;
            if (tree_masks != nullptr) {
                ok00 = (c0 < tile_len) && ((p_c0 < past_len) ? (p_c0 >= kv_s0) : (((tmask0 >> (p_c0 - past_len)) & 1u) != 0u));
                ok01 = (c1 < tile_len) && ((p_c1 < past_len) ? (p_c1 >= kv_s0) : (((tmask0 >> (p_c1 - past_len)) & 1u) != 0u));
                ok10 = r1_ok && (c0 < tile_len) && ((p_c0 < past_len) ? (p_c0 >= kv_s1) : (((tmask1 >> (p_c0 - past_len)) & 1u) != 0u));
                ok11 = r1_ok && (c1 < tile_len) && ((p_c1 < past_len) ? (p_c1 >= kv_s1) : (((tmask1 >> (p_c1 - past_len)) & 1u) != 0u));
            } else {
                ok00 = (c0 < tile_len) && (p_c0 >= kv_s0) && (p_c0 <= pos0);
                ok01 = (c1 < tile_len) && (p_c1 >= kv_s0) && (p_c1 <= pos0);
                ok10 = r1_ok && (c0 < tile_len) && (p_c0 >= kv_s1) && (p_c0 <= pos1);
                ok11 = r1_ok && (c1 < tile_len) && (p_c1 >= kv_s1) && (p_c1 <= pos1);
            }
            const float ks0 = s_ks[c0];
            const float ks1 = s_ks[c1];

            S[nb][0] = ok00 ? (S[nb][0] * ks0) : -3.402823466e+38f;
            S[nb][1] = ok01 ? (S[nb][1] * ks1) : -3.402823466e+38f;
            S[nb][2] = ok10 ? (S[nb][2] * ks0) : -3.402823466e+38f;
            S[nb][3] = ok11 ? (S[nb][3] * ks1) : -3.402823466e+38f;

            row_m0 = fmaxf(row_m0, fmaxf(S[nb][0], S[nb][1]));
            row_m1 = fmaxf(row_m1, fmaxf(S[nb][2], S[nb][3]));
        }
        row_m0 = warp_max_4(row_m0);
        row_m1 = warp_max_4(row_m1);

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        float alpha0 = (m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

        // Rescale previous O accumulators
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc_o[j][0] *= alpha0;
            acc_o[j][1] *= alpha0;
            acc_o[j][2] *= alpha1;
            acc_o[j][3] *= alpha1;
        }
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = m0_new;
        m1 = m1_new;

        // Exponentiate P = exp(S - m_new), keep l0/l1 unscaled, and fold s_vs[c] into BF16 p_frag!
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_frag[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            float e00 = (S[2 * ks + 0][0] > -1e30f) ? expf(S[2 * ks + 0][0] - m0) : 0.0f;
            float e01 = (S[2 * ks + 0][1] > -1e30f) ? expf(S[2 * ks + 0][1] - m0) : 0.0f;
            float e10 = (S[2 * ks + 0][2] > -1e30f) ? expf(S[2 * ks + 0][2] - m1) : 0.0f;
            float e11 = (S[2 * ks + 0][3] > -1e30f) ? expf(S[2 * ks + 0][3] - m1) : 0.0f;

            float e02 = (S[2 * ks + 1][0] > -1e30f) ? expf(S[2 * ks + 1][0] - m0) : 0.0f;
            float e03 = (S[2 * ks + 1][1] > -1e30f) ? expf(S[2 * ks + 1][1] - m0) : 0.0f;
            float e12 = (S[2 * ks + 1][2] > -1e30f) ? expf(S[2 * ks + 1][2] - m1) : 0.0f;
            float e13 = (S[2 * ks + 1][3] > -1e30f) ? expf(S[2 * ks + 1][3] - m1) : 0.0f;

            sum0 += e00 + e01 + e02 + e03;
            sum1 += e10 + e11 + e12 + e13;

            const int k0 = ks * 16 + 2 * t;
            const float vs0 = s_vs[k0 + 0];
            const float vs1 = s_vs[k0 + 1];
            const float vs2 = s_vs[k0 + 8];
            const float vs3 = s_vs[k0 + 9];

            __nv_bfloat162 b00 = __floats2bfloat162_rn(e00 * vs0, e01 * vs1);
            __nv_bfloat162 b10 = __floats2bfloat162_rn(e10 * vs0, e11 * vs1);
            __nv_bfloat162 b01 = __floats2bfloat162_rn(e02 * vs2, e03 * vs3);
            __nv_bfloat162 b11 = __floats2bfloat162_rn(e12 * vs2, e13 * vs3);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&b00);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&b10);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&b01);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&b11);
        }
        l0 += warp_sum_4(sum0);
        l1 += warp_sum_4(sum1);

        // 3. O[16, 128] += P[16, 32] @ V[32, 128] via mma.m16n8k16 (16 n8 cols x 2 k16 steps)
        // B fragment for col-major V (16 rows x 8 cols):
        //   b[0] = (V[k0, col],     V[k0+1, col])   where k0 = 2*t, col = j*8 + g
        //   b[1] = (V[k0+8, col],   V[k0+9, col])
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + 2 * t;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = j * 8 + g;
                __nv_bfloat162 vb0 = __halves2bfloat162(s_v[k0][col], s_v[k0 + 1][col]);
                __nv_bfloat162 vb1 = __halves2bfloat162(s_v[k0 + 8][col], s_v[k0 + 9][col]);
                uint32_t b[2] = {
                    *reinterpret_cast<const uint32_t*>(&vb0),
                    *reinterpret_cast<const uint32_t*>(&vb1)
                };
                mma_bf16_m16n8k16(acc_o[j], p_frag[ks], b);
            }
        }
        __syncthreads();
    }

    // Write normalized BF16 output directly to out[tok, qh, 128]
    const float inv_l0 = (l0 > 0.0f) ? __fdiv_rn(1.0f, l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __fdiv_rn(1.0f, l1) : 0.0f;
    if (r0_ok) {
        __nv_bfloat16* o0 = out + (static_cast<size_t>(r0_tok) * num_q_heads + qh) * 128;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc_o[j][0] * inv_l0, acc_o[j][1] * inv_l0);
            *reinterpret_cast<uint32_t*>(o0 + j * 8 + 2 * t) = *reinterpret_cast<const uint32_t*>(&v);
        }
    }
    if (r1_ok) {
        __nv_bfloat16* o1 = out + (static_cast<size_t>(r1_tok) * num_q_heads + qh) * 128;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            __nv_bfloat162 v = __floats2bfloat162_rn(acc_o[j][2] * inv_l1, acc_o[j][3] * inv_l1);
            *reinterpret_cast<uint32_t*>(o1 + j * 8 + 2 * t) = *reinterpret_cast<const uint32_t*>(&v);
        }
    }
}

// Shared-memory K/V tiled FlashAttention prefill (head_dim == 128, exact BF16) for small T (< 16, e.g. DSpark verify T=9!)
constexpr int PREFILL_BC = 32;

__global__ __launch_bounds__(128) void flash_attn_prefill_d128_k(
    const __nv_bfloat16* __restrict__ q,        // [T, Hq, 128]
    const __nv_bfloat16* __restrict__ k_cache,  // [Hkv, cache_cap, 128]
    const __nv_bfloat16* __restrict__ v_cache,  // [Hkv, cache_cap, 128]
    __nv_bfloat16* __restrict__ out,            // [T, Hq, 128]
    int num_tokens, int past_len,
    int num_q_heads, int num_kv_heads, int cache_cap, int window_size,
    bool is_local_ring, float attn_scale,
    const uint8_t* __restrict__ k_cache_fp8,
    const half* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8,
    const half* __restrict__ v_scale,
    const uint32_t* __restrict__ tree_masks,
    const int32_t* __restrict__ query_positions) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok_base = blockIdx.x * 4;
    const int qh = blockIdx.y;
    const int tok = tok_base + warp;
    const bool tok_valid = (tok < num_tokens);

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;

    const int q_pos = (query_positions && tok_valid) ? query_positions[tok] : (past_len + tok);
    const uint32_t tmask = (tree_masks && tok_valid) ? tree_masks[tok] : 0u;
    const int kv_start = is_local_ring ? max(0, q_pos - window_size + 1) : 0;
    const int kv_end = tree_masks ? (past_len + num_tokens) : (q_pos + 1);

    // Block-wide KV range across all 4 tokens in this block
    const int blk_first_pos = tree_masks ? past_len : (past_len + tok_base);
    const int blk_last_pos = tree_masks ? (past_len + num_tokens - 1)
                                        : (past_len + min(num_tokens - 1, tok_base + 3));
    const int blk_kv_start = is_local_ring ? max(0, blk_first_pos - window_size + 1) : 0;
    const int blk_kv_end = blk_last_pos + 1;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    size_t q_off = 0;
    if (tok_valid) {
        q_off = (static_cast<size_t>(tok) * num_q_heads + qh) * 128 + lane * 4;
        const uint2 qu = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
        const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
        q0 = qa.x * attn_scale;
        q1 = qa.y * attn_scale;
        q2 = qb.x * attn_scale;
        q3 = qb.y * attn_scale;
    }

    const __nv_bfloat16* k_head = k_cache ? (k_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const __nv_bfloat16* v_head = v_cache ? (v_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* k_head_fp8 = k_cache_fp8 ? (k_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* v_head_fp8 = v_cache_fp8 ? (v_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const half* ks_head = k_scale ? (k_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;
    const half* vs_head = v_scale ? (v_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;

    // 16 KiB shared memory for K[32][128] + V[32][128] in BF16
    __shared__ __nv_bfloat16 s_k[PREFILL_BC][128];
    __shared__ __nv_bfloat16 s_v[PREFILL_BC][128];

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int tile_p = blk_kv_start; tile_p < blk_kv_end; tile_p += PREFILL_BC) {
        const int tile_len = min(PREFILL_BC, blk_kv_end - tile_p);

        // Cooperative coalesced load of tile_len rows of K and V into shared memory
        for (int r = warp; r < tile_len; r += 4) {
            const int p = tile_p + r;
            const int slot = is_local_ring ? (p % cache_cap) : p;
            *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = load_kv_vec4_bf16(k_head, k_head_fp8, ks_head, slot, lane);
            *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = load_kv_vec4_bf16(v_head, v_head_fp8, vs_head, slot, lane);
        }
        __syncthreads();

        if (tok_valid) {
            for (int r = 0; r < tile_len; ++r) {
                const int p = tile_p + r;
                if (tree_masks != nullptr) {
                    if (p < past_len) {
                        if (p < kv_start) continue;
                    } else if (((tmask >> (p - past_len)) & 1u) == 0u) {
                        continue;
                    }
                } else if (p < kv_start || p >= kv_end) {
                    continue;
                }

                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));

                float score = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y);
                float m_new = fmaxf(m_max, score);
                float alpha = expf(m_max - m_new);
                float beta = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                m_max = m_new;

                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                o0 = o0 * alpha + beta * va.x;
                o1 = o1 * alpha + beta * va.y;
                o2 = o2 * alpha + beta * vb.x;
                o3 = o3 * alpha + beta * vb.y;
            }
        }
        __syncthreads();
    }

    if (tok_valid) {
        float inv_l = (l_sum > 0.0f) ? __fdiv_rn(1.0f, l_sum) : 0.0f;
        __nv_bfloat162 oa = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
        __nv_bfloat162 ob = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&oa);
        ou.y = *reinterpret_cast<const uint32_t*>(&ob);
        *reinterpret_cast<uint2*>(out + q_off) = ou;
    }
}

// ===================== Split-KV FlashDecoding (Decode Phase) =====================
// Phase 1: Grid = (num_splits, num_q_heads), Block = 128 threads (4 warps per split!)
// Each block processes a slice of KV tokens for one q_head, storing partial (o[128], m, l) into split_scratch.
__global__ __launch_bounds__(128) void flash_decode_split_d128_k(
    const __nv_bfloat16* __restrict__ q,        // [1, Hq, 128]
    const __nv_bfloat16* __restrict__ k_cache,  // [Hkv, cache_cap, 128]
    const __nv_bfloat16* __restrict__ v_cache,  // [Hkv, cache_cap, 128]
    float* __restrict__ split_scratch,          // [Hq, num_splits, 130] (o[0..127], m, l)
    int kv_start, int kv_end, int num_splits,
    int num_q_heads, int num_kv_heads, int cache_cap,
    bool is_local_ring, float attn_scale,
    const uint8_t* __restrict__ k_cache_fp8,
    const half* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8,
    const half* __restrict__ v_scale) {
    const int sp = blockIdx.x;
    const int qh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;

    const int total_kv = kv_end - kv_start;
    const int per_split = (total_kv + num_splits - 1) / num_splits;
    const int p_begin = kv_start + sp * per_split;
    const int p_end = min(kv_end, p_begin + per_split);

    const size_t q_off = static_cast<size_t>(qh) * 128 + lane * 4;
    const uint2 qu = *reinterpret_cast<const uint2*>(q + q_off);
    const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
    const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
    const float q0 = qa.x * attn_scale;
    const float q1 = qa.y * attn_scale;
    const float q2 = qb.x * attn_scale;
    const float q3 = qb.y * attn_scale;

    const __nv_bfloat16* k_head = k_cache ? (k_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const __nv_bfloat16* v_head = v_cache ? (v_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* k_head_fp8 = k_cache_fp8 ? (k_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* v_head_fp8 = v_cache_fp8 ? (v_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const half* ks_head = k_scale ? (k_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;
    const half* vs_head = v_scale ? (v_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // 4 warps stride across [p_begin, p_end) for 4x parallel memory-level parallelism
    for (int p = p_begin + warp; p < p_end; p += 4) {
        const int slot = is_local_ring ? (p % cache_cap) : p;
        const uint2 ku = load_kv_vec4_bf16(k_head, k_head_fp8, ks_head, slot, lane);
        const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
        const float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));

        float score = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y);
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        const uint2 vu = load_kv_vec4_bf16(v_head, v_head_fp8, vs_head, slot, lane);
        const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
        const float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
        o0 = o0 * alpha + beta * va.x;
        o1 = o1 * alpha + beta * va.y;
        o2 = o2 * alpha + beta * vb.x;
        o3 = o3 * alpha + beta * vb.y;
    }

    // Merge 4 warps inside block via shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_o[warp][lane * 4 + 0] = o0;
    s_o[warp][lane * 4 + 1] = o1;
    s_o[warp][lane * 4 + 2] = o2;
    s_o[warp][lane * 4 + 3] = o3;
    __syncthreads();

    if (warp == 0) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float gl = 0.0f;
        float go[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - gm);
                gl += s_l[w] * sc;
                go[0] += s_o[w][lane * 4 + 0] * sc;
                go[1] += s_o[w][lane * 4 + 1] * sc;
                go[2] += s_o[w][lane * 4 + 2] * sc;
                go[3] += s_o[w][lane * 4 + 3] * sc;
            }
        }
        float* dst = split_scratch + (static_cast<size_t>(qh) * num_splits + sp) * 130;
        dst[lane * 4 + 0] = go[0];
        dst[lane * 4 + 1] = go[1];
        dst[lane * 4 + 2] = go[2];
        dst[lane * 4 + 3] = go[3];
        if (lane == 0) {
            dst[128] = gm;
            dst[129] = gl;
        }
    }
}

// Phase 2: Combine split_scratch[qh, 0..num_splits-1, 130] -> out[0, qh, 128]
__global__ __launch_bounds__(32) void flash_decode_combine_d128_k(
    const float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int num_q_heads) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x;
    if (qh >= num_q_heads) return;

    const float* head_base = split_scratch + static_cast<size_t>(qh) * num_splits * 130;

    float gm = -3.402823466e+38f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = head_base[sp * 130 + 129];
        if (l > 0.0f) {
            gm = fmaxf(gm, head_base[sp * 130 + 128]);
        }
    }

    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = head_base[sp * 130 + 129];
        if (l <= 0.0f) continue;
        float sc = expf(head_base[sp * 130 + 128] - gm);
        gl += l * sc;
        o0 += head_base[sp * 130 + lane * 4 + 0] * sc;
        o1 += head_base[sp * 130 + lane * 4 + 1] * sc;
        o2 += head_base[sp * 130 + lane * 4 + 2] * sc;
        o3 += head_base[sp * 130 + lane * 4 + 3] * sc;
    }

    float inv_l = (gl > 0.0f) ? __fdiv_rn(1.0f, gl) : 0.0f;
    __nv_bfloat162 oa = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    __nv_bfloat162 ob = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    uint2 ou;
    ou.x = *reinterpret_cast<const uint32_t*>(&oa);
    ou.y = *reinterpret_cast<const uint32_t*>(&ob);
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(qh) * 128 + lane * 4) = ou;
}

// Multi-token Split-KV FlashDecoding for speculative verify (2 <= T <= 15) at long contexts (>= 512)!
// Grid: (num_splits, num_q_heads, ceil(T/4)), Block: 128 threads (4 warps = 4 query tokens sharing K/V SMEM!)
__global__ __launch_bounds__(128) void flash_decode_split_multi_d128_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ split_scratch,  // [T, Hq, num_splits, 130]
    int num_tokens, int past_len, int num_splits,
    int num_q_heads, int num_kv_heads, int cache_cap, int window_size,
    bool is_local_ring, float attn_scale,
    const uint8_t* __restrict__ k_cache_fp8,
    const half* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8,
    const half* __restrict__ v_scale,
    const uint32_t* __restrict__ tree_masks,
    const int32_t* __restrict__ query_positions) {
    const int sp = blockIdx.x;
    const int qh = blockIdx.y;
    const int tok_base = blockIdx.z * 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = tok_base + warp;
    const bool tok_valid = (tok < num_tokens);

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;

    const int q_pos = (query_positions && tok_valid) ? query_positions[tok] : (past_len + tok);
    const uint32_t tmask = (tree_masks && tok_valid) ? tree_masks[tok] : 0u;
    const int kv_start = is_local_ring ? max(0, q_pos - window_size + 1) : 0;
    const int kv_end = tree_masks ? (past_len + num_tokens) : (q_pos + 1);

    const int blk_first_pos = tree_masks ? past_len : (past_len + tok_base);
    const int blk_last_pos = tree_masks ? (past_len + num_tokens - 1)
                                        : (past_len + min(num_tokens - 1, tok_base + 3));
    const int blk_kv_start = is_local_ring ? max(0, blk_first_pos - window_size + 1) : 0;
    const int blk_kv_end = blk_last_pos + 1;

    const int total_kv = blk_kv_end - blk_kv_start;
    const int per_split = (total_kv + num_splits - 1) / num_splits;
    const int p_begin = blk_kv_start + sp * per_split;
    const int p_end = min(blk_kv_end, p_begin + per_split);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (tok_valid) {
        const size_t q_off = (static_cast<size_t>(tok) * num_q_heads + qh) * 128 + lane * 4;
        const uint2 qu = *reinterpret_cast<const uint2*>(q + q_off);
        const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
        const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
        q0 = qa.x * attn_scale; q1 = qa.y * attn_scale; q2 = qb.x * attn_scale; q3 = qb.y * attn_scale;
    }

    const __nv_bfloat16* k_head = k_cache ? (k_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const __nv_bfloat16* v_head = v_cache ? (v_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* k_head_fp8 = k_cache_fp8 ? (k_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* v_head_fp8 = v_cache_fp8 ? (v_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const half* ks_head = k_scale ? (k_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;
    const half* vs_head = v_scale ? (v_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;

    __shared__ __nv_bfloat16 s_k[PREFILL_BC][128];
    __shared__ __nv_bfloat16 s_v[PREFILL_BC][128];

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int tile_p = p_begin; tile_p < p_end; tile_p += PREFILL_BC) {
        const int tile_len = min(PREFILL_BC, p_end - tile_p);
        for (int r = warp; r < tile_len; r += 4) {
            const int p = tile_p + r;
            const int slot = is_local_ring ? (p % cache_cap) : p;
            *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = load_kv_vec4_bf16(k_head, k_head_fp8, ks_head, slot, lane);
            *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = load_kv_vec4_bf16(v_head, v_head_fp8, vs_head, slot, lane);
        }
        __syncthreads();

        if (tok_valid) {
            for (int r = 0; r < tile_len; ++r) {
                const int p = tile_p + r;
                if (tree_masks != nullptr) {
                    if (p < past_len) {
                        if (p < kv_start) continue;
                    } else if (((tmask >> (p - past_len)) & 1u) == 0u) {
                        continue;
                    }
                } else if (p < kv_start || p >= kv_end) {
                    continue;
                }
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                float score = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y);
                float m_new = fmaxf(m_max, score);
                float alpha = expf(m_max - m_new);
                float beta = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                m_max = m_new;

                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                o0 = o0 * alpha + beta * va.x;
                o1 = o1 * alpha + beta * va.y;
                o2 = o2 * alpha + beta * vb.x;
                o3 = o3 * alpha + beta * vb.y;
            }
        }
        __syncthreads();
    }

    if (tok_valid) {
        float* dst = split_scratch + ((static_cast<size_t>(tok) * num_q_heads + qh) * num_splits + sp) * 130;
        dst[lane * 4 + 0] = o0;
        dst[lane * 4 + 1] = o1;
        dst[lane * 4 + 2] = o2;
        dst[lane * 4 + 3] = o3;
        if (lane == 0) {
            dst[128] = m_max;
            dst[129] = l_sum;
        }
    }
}

__global__ __launch_bounds__(32) void flash_decode_combine_multi_d128_k(
    const float* __restrict__ split_scratch,
    __nv_bfloat16* __restrict__ out,
    int num_splits, int num_q_heads) {
    const int qh = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const float* head_base = split_scratch + (static_cast<size_t>(tok) * num_q_heads + qh) * num_splits * 130;

    float gm = -3.402823466e+38f;
    for (int sp = 0; sp < num_splits; ++sp) {
        if (head_base[sp * 130 + 129] > 0.0f) gm = fmaxf(gm, head_base[sp * 130 + 128]);
    }
    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = head_base[sp * 130 + 129];
        if (l <= 0.0f) continue;
        float sc = expf(head_base[sp * 130 + 128] - gm);
        gl += l * sc;
        o0 += head_base[sp * 130 + lane * 4 + 0] * sc;
        o1 += head_base[sp * 130 + lane * 4 + 1] * sc;
        o2 += head_base[sp * 130 + lane * 4 + 2] * sc;
        o3 += head_base[sp * 130 + lane * 4 + 3] * sc;
    }
    float inv_l = (gl > 0.0f) ? __fdiv_rn(1.0f, gl) : 0.0f;
    __nv_bfloat162 oa = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    __nv_bfloat162 ob = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    uint2 ou;
    ou.x = *reinterpret_cast<const uint32_t*>(&oa);
    ou.y = *reinterpret_cast<const uint32_t*>(&ob);
    *reinterpret_cast<uint2*>(out + (static_cast<size_t>(tok) * num_q_heads + qh) * 128 + lane * 4) = ou;
}

// Tensor Core m16n8k16 GQA 8:1 Shared-KV Multi-Token Split-KV FlashDecoding!
// Grid: (num_splits, num_kv_heads, ceil(T / (2 * NW))), Block: NW * 32 threads.
// Each warp packs (2 query tokens x ALL 8 GQA query heads = 16 rows) into ONE m16n8k16 Tensor Core tile!
// For T <= 9 (NW=5, 160 threads), ONE single K/V DRAM scan feeds ALL 9 tokens x 8 GQA heads on Tensor Cores!
template <int NW>
__global__ __launch_bounds__(NW * 32) void flash_decode_gqa8_tc_split_d128_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ split_scratch,  // [T, Hq, num_splits, 130]
    int num_tokens, int past_len, int num_splits,
    int num_q_heads, int cache_cap, int window_size,
    bool is_local_ring, float attn_scale,
    const uint8_t* __restrict__ k_cache_fp8,
    const half* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache_fp8,
    const half* __restrict__ v_scale,
    const uint32_t* __restrict__ tree_masks,
    const int32_t* __restrict__ query_positions) {
    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;
    const int blk_tok0 = blockIdx.z * (2 * NW);
    const int warp = threadIdx.x >> 5;   // 0..NW-1
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;             // 0..7 -> GQA query head offset inside kvh!
    const int t = lane & 3;              // 0..3
    const int qh = kvh * 8 + g;

    const int last_tok = min(num_tokens - 1, blk_tok0 + 2 * NW - 1);
    const int blk_min_pos = tree_masks ? past_len : (past_len + blk_tok0);
    const int blk_kv_start = is_local_ring ? max(0, blk_min_pos - window_size + 1) : 0;
    const int blk_kv_end = tree_masks ? (past_len + num_tokens) : (past_len + last_tok + 1);
    const int total_kv = blk_kv_end - blk_kv_start;
    const int per_split = (total_kv + num_splits - 1) / num_splits;
    const int p_begin = blk_kv_start + sp * per_split;
    const int p_end = min(blk_kv_end, p_begin + per_split);

    const int r0_tok = blk_tok0 + warp * 2;
    const int r1_tok = r0_tok + 1;
    const bool r0_ok = (r0_tok < num_tokens);
    const bool r1_ok = (r1_tok < num_tokens);

    uint32_t q_frag[8][4];
    const uint32_t* q_row0 = r0_ok ? reinterpret_cast<const uint32_t*>(q + (static_cast<size_t>(r0_tok) * num_q_heads + qh) * 128) : nullptr;
    const uint32_t* q_row1 = r1_ok ? reinterpret_cast<const uint32_t*>(q + (static_cast<size_t>(r1_tok) * num_q_heads + qh) * 128) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        int k_u32 = ks * 8 + t;
        q_frag[ks][0] = r0_ok ? __ldg(q_row0 + k_u32) : 0u;
        q_frag[ks][1] = r1_ok ? __ldg(q_row1 + k_u32) : 0u;
        q_frag[ks][2] = r0_ok ? __ldg(q_row0 + k_u32 + 4) : 0u;
        q_frag[ks][3] = r1_ok ? __ldg(q_row1 + k_u32 + 4) : 0u;
    }

    float acc_o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc_o[j][0] = 0.0f; acc_o[j][1] = 0.0f;
        acc_o[j][2] = 0.0f; acc_o[j][3] = 0.0f;
    }
    float m0 = -3.402823466e+38f, m1 = -3.402823466e+38f;
    float l0 = 0.0f, l1 = 0.0f;

    const int pos0 = (query_positions && r0_ok) ? query_positions[r0_tok] : (past_len + r0_tok);
    const int pos1 = (query_positions && r1_ok) ? query_positions[r1_tok] : (past_len + r1_tok);
    const uint32_t tmask0 = (tree_masks && r0_ok) ? tree_masks[r0_tok] : 0u;
    const uint32_t tmask1 = (tree_masks && r1_ok) ? tree_masks[r1_tok] : 0u;
    const int kv_s0 = is_local_ring ? max(0, pos0 - window_size + 1) : 0;
    const int kv_s1 = is_local_ring ? max(0, pos1 - window_size + 1) : 0;

    const __nv_bfloat16* k_head = k_cache ? (k_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const __nv_bfloat16* v_head = v_cache ? (v_cache + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* k_head_fp8 = k_cache_fp8 ? (k_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const uint8_t* v_head_fp8 = v_cache_fp8 ? (v_cache_fp8 + static_cast<size_t>(kvh) * cache_cap * 128) : nullptr;
    const half* ks_head = k_scale ? (k_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;
    const half* vs_head = v_scale ? (v_scale + static_cast<size_t>(kvh) * cache_cap) : nullptr;

    __shared__ __nv_bfloat16 s_k[FA_BC][136];
    __shared__ __nv_bfloat16 s_v[FA_BC][136];
    __shared__ float s_ks[FA_BC];
    __shared__ float s_vs[FA_BC];

    for (int tile_p = p_begin; tile_p < p_end; tile_p += FA_BC) {
        const int tile_len = min(FA_BC, p_end - tile_p);
        if (warp == 0) {
            if (lane < tile_len) {
                const int slot = is_local_ring ? ((tile_p + lane) % cache_cap) : (tile_p + lane);
                s_ks[lane] = ks_head ? (attn_scale * __half2float(__ldg(ks_head + slot))) : attn_scale;
                s_vs[lane] = vs_head ? __half2float(__ldg(vs_head + slot)) : 1.0f;
            } else {
                s_ks[lane] = 0.0f;
                s_vs[lane] = 0.0f;
            }
        }
        for (int r = warp; r < FA_BC; r += NW) {
            if (r < tile_len) {
                const int p = tile_p + r;
                const int slot = is_local_ring ? (p % cache_cap) : p;
                *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = load_kv_vec4_bf16_unscaled(k_head, k_head_fp8, slot, lane);
                *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = load_kv_vec4_bf16_unscaled(v_head, v_head_fp8, slot, lane);
            } else {
                *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (r0_ok) {
            float S[4][4];
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                S[nb][0] = 0.0f; S[nb][1] = 0.0f; S[nb][2] = 0.0f; S[nb][3] = 0.0f;
                const int k_row = nb * 8 + g;
                const uint32_t* k_ptr = reinterpret_cast<const uint32_t*>(&s_k[k_row][0]);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int k_u32 = ks * 8 + t;
                    uint32_t b[2] = {k_ptr[k_u32], k_ptr[k_u32 + 4]};
                    mma_bf16_m16n8k16(S[nb], q_frag[ks], b);
                }
            }

            float row_m0 = -3.402823466e+38f;
            float row_m1 = -3.402823466e+38f;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + 2 * t;
                int c1 = c0 + 1;
                int p_c0 = tile_p + c0;
                int p_c1 = tile_p + c1;
                bool ok00, ok01, ok10, ok11;
                if (tree_masks != nullptr) {
                    ok00 = (c0 < tile_len) && ((p_c0 < past_len) ? (p_c0 >= kv_s0) : (((tmask0 >> (p_c0 - past_len)) & 1u) != 0u));
                    ok01 = (c1 < tile_len) && ((p_c1 < past_len) ? (p_c1 >= kv_s0) : (((tmask0 >> (p_c1 - past_len)) & 1u) != 0u));
                    ok10 = r1_ok && (c0 < tile_len) && ((p_c0 < past_len) ? (p_c0 >= kv_s1) : (((tmask1 >> (p_c0 - past_len)) & 1u) != 0u));
                    ok11 = r1_ok && (c1 < tile_len) && ((p_c1 < past_len) ? (p_c1 >= kv_s1) : (((tmask1 >> (p_c1 - past_len)) & 1u) != 0u));
                } else {
                    ok00 = (c0 < tile_len) && (p_c0 >= kv_s0) && (p_c0 <= pos0);
                    ok01 = (c1 < tile_len) && (p_c1 >= kv_s0) && (p_c1 <= pos0);
                    ok10 = r1_ok && (c0 < tile_len) && (p_c0 >= kv_s1) && (p_c0 <= pos1);
                    ok11 = r1_ok && (c1 < tile_len) && (p_c1 >= kv_s1) && (p_c1 <= pos1);
                }
                const float ks0 = s_ks[c0];
                const float ks1 = s_ks[c1];

                S[nb][0] = ok00 ? (S[nb][0] * ks0) : -3.402823466e+38f;
                S[nb][1] = ok01 ? (S[nb][1] * ks1) : -3.402823466e+38f;
                S[nb][2] = ok10 ? (S[nb][2] * ks0) : -3.402823466e+38f;
                S[nb][3] = ok11 ? (S[nb][3] * ks1) : -3.402823466e+38f;

                row_m0 = fmaxf(row_m0, fmaxf(S[nb][0], S[nb][1]));
                row_m1 = fmaxf(row_m1, fmaxf(S[nb][2], S[nb][3]));
            }
            row_m0 = warp_max_4(row_m0);
            row_m1 = warp_max_4(row_m1);

            float m0_new = fmaxf(m0, row_m0);
            float m1_new = fmaxf(m1, row_m1);
            float alpha0 = (m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc_o[j][0] *= alpha0;
                acc_o[j][1] *= alpha0;
                acc_o[j][2] *= alpha1;
                acc_o[j][3] *= alpha1;
            }
            l0 *= alpha0;
            l1 *= alpha1;
            m0 = m0_new;
            m1 = m1_new;

            float sum0 = 0.0f, sum1 = 0.0f;
            uint32_t p_frag[2][4];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                float e00 = (S[2 * ks + 0][0] > -1e30f) ? expf(S[2 * ks + 0][0] - m0) : 0.0f;
                float e01 = (S[2 * ks + 0][1] > -1e30f) ? expf(S[2 * ks + 0][1] - m0) : 0.0f;
                float e10 = (S[2 * ks + 0][2] > -1e30f) ? expf(S[2 * ks + 0][2] - m1) : 0.0f;
                float e11 = (S[2 * ks + 0][3] > -1e30f) ? expf(S[2 * ks + 0][3] - m1) : 0.0f;

                float e02 = (S[2 * ks + 1][0] > -1e30f) ? expf(S[2 * ks + 1][0] - m0) : 0.0f;
                float e03 = (S[2 * ks + 1][1] > -1e30f) ? expf(S[2 * ks + 1][1] - m0) : 0.0f;
                float e12 = (S[2 * ks + 1][2] > -1e30f) ? expf(S[2 * ks + 1][2] - m1) : 0.0f;
                float e13 = (S[2 * ks + 1][3] > -1e30f) ? expf(S[2 * ks + 1][3] - m1) : 0.0f;

                sum0 += e00 + e01 + e02 + e03;
                sum1 += e10 + e11 + e12 + e13;

                const int k0 = ks * 16 + 2 * t;
                const float vs0 = s_vs[k0 + 0];
                const float vs1 = s_vs[k0 + 1];
                const float vs2 = s_vs[k0 + 8];
                const float vs3 = s_vs[k0 + 9];

                __nv_bfloat162 b00 = __floats2bfloat162_rn(e00 * vs0, e01 * vs1);
                __nv_bfloat162 b10 = __floats2bfloat162_rn(e10 * vs0, e11 * vs1);
                __nv_bfloat162 b01 = __floats2bfloat162_rn(e02 * vs2, e03 * vs3);
                __nv_bfloat162 b11 = __floats2bfloat162_rn(e12 * vs2, e13 * vs3);
                p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&b00);
                p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&b10);
                p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&b01);
                p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&b11);
            }
            l0 += warp_sum_4(sum0);
            l1 += warp_sum_4(sum1);

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + 2 * t;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int col = j * 8 + g;
                    __nv_bfloat162 vb0 = __halves2bfloat162(s_v[k0][col], s_v[k0 + 1][col]);
                    __nv_bfloat162 vb1 = __halves2bfloat162(s_v[k0 + 8][col], s_v[k0 + 9][col]);
                    uint32_t b[2] = {
                        *reinterpret_cast<const uint32_t*>(&vb0),
                        *reinterpret_cast<const uint32_t*>(&vb1)
                    };
                    mma_bf16_m16n8k16(acc_o[j], p_frag[ks], b);
                }
            }
        }
        __syncthreads();
    }

    if (r0_ok) {
        float* dst0 = split_scratch + ((static_cast<size_t>(r0_tok) * num_q_heads + qh) * num_splits + sp) * 130;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst0 + j * 8 + 2 * t) = make_float2(acc_o[j][0], acc_o[j][1]);
        }
        if (t == 0) { dst0[128] = m0; dst0[129] = l0; }
    }
    if (r1_ok) {
        float* dst1 = split_scratch + ((static_cast<size_t>(r1_tok) * num_q_heads + qh) * num_splits + sp) * 130;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst1 + j * 8 + 2 * t) = make_float2(acc_o[j][2], acc_o[j][3]);
        }
        if (t == 0) { dst1[128] = m1; dst1[129] = l1; }
    }
}

}  // namespace

void hybrid_flash_attention_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    __nv_bfloat16* out, float* split_scratch,
    int num_tokens, int past_len,
    int num_q_heads, int num_kv_heads, int head_dim,
    int cache_cap, int window_size, bool is_local_ring, float attn_scale, cudaStream_t stream,
    const uint8_t* k_cache_fp8, const half* k_scale,
    const uint8_t* v_cache_fp8, const half* v_scale,
    const uint32_t* tree_masks, const int32_t* query_positions) {
    if (head_dim != 128) {
        throw std::runtime_error("hybrid_flash_attention_bf16 currently specialized for head_dim == 128");
    }

    // Fast Tensor Core m16n8k16 GQA 8:1 Shared-KV Split-KV FlashDecoding for T=1 AND spec-verify (2 <= T <= 32)
    // across BOTH 16 global layers (FP8 or BF16!) AND 48 local 512-window layers!
    const int eff_kv_all = is_local_ring ? std::min(past_len + num_tokens, window_size) : (past_len + num_tokens);
    if (num_tokens <= 32 && split_scratch != nullptr && (num_q_heads == num_kv_heads * 8) && eff_kv_all >= 1) {
        int num_splits = std::max(1, is_local_ring ? std::min(4, (eff_kv_all + 63) / 64)
                                                   : std::min(64, (eff_kv_all + 191) / 192));
        if (num_tokens <= 8) {
            // Minimum 4 warps (128 threads) ensures full 4-warp coalesced KV SMEM loading bandwidth even at T=1..6!
            dim3 sgrid(num_splits, num_kv_heads, 1);
            flash_decode_gqa8_tc_split_d128_k<4><<<sgrid, 128, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, num_tokens, past_len, num_splits,
                num_q_heads, cache_cap, window_size, is_local_ring, attn_scale,
                k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        } else if (num_tokens <= 10) {
            dim3 sgrid(num_splits, num_kv_heads, 1);
            flash_decode_gqa8_tc_split_d128_k<5><<<sgrid, 160, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, num_tokens, past_len, num_splits,
                num_q_heads, cache_cap, window_size, is_local_ring, attn_scale,
                k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        } else if (num_tokens <= 16) {
            dim3 sgrid(num_splits, num_kv_heads, 1);
            flash_decode_gqa8_tc_split_d128_k<8><<<sgrid, 256, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, num_tokens, past_len, num_splits,
                num_q_heads, cache_cap, window_size, is_local_ring, attn_scale,
                k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        } else {
            dim3 sgrid(num_splits, num_kv_heads, (num_tokens + 15) / 16);
            flash_decode_gqa8_tc_split_d128_k<8><<<sgrid, 256, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, num_tokens, past_len, num_splits,
                num_q_heads, cache_cap, window_size, is_local_ring, attn_scale,
                k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        }
        SPARK_CUDA_CHECK(cudaGetLastError());

        dim3 cgrid(num_q_heads, num_tokens);
        flash_decode_combine_multi_d128_k<<<cgrid, 32, 0, stream>>>(
            split_scratch, out, num_splits, num_q_heads);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens == 1 && split_scratch != nullptr && tree_masks == nullptr) {
        const int q_pos = past_len;
        const int kv_start = is_local_ring ? std::max(0, q_pos - window_size + 1) : 0;
        const int kv_end = q_pos + 1;
        const int kv_len = kv_end - kv_start;

        int num_splits = 1;
        if (kv_len >= 256) num_splits = std::min(64, (kv_len + 127) / 128);
        else if (kv_len >= 64) num_splits = 4;

        dim3 grid(num_splits, num_q_heads);
        flash_decode_split_d128_k<<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, split_scratch,
            kv_start, kv_end, num_splits,
            num_q_heads, num_kv_heads, cache_cap, is_local_ring, attn_scale,
            k_cache_fp8, k_scale, v_cache_fp8, v_scale);
        SPARK_CUDA_CHECK(cudaGetLastError());

        flash_decode_combine_d128_k<<<num_q_heads, 32, 0, stream>>>(
            split_scratch, out, num_splits, num_q_heads);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (num_tokens >= 16) {
        dim3 grid((num_tokens + FA_BR - 1) / FA_BR, num_q_heads);
        flash_attn_prefill_tc_d128_k<<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, out,
            num_tokens, past_len, num_q_heads, num_kv_heads, cache_cap, window_size, is_local_ring, attn_scale,
            k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int eff_kv = is_local_ring ? std::min(past_len + num_tokens, window_size) : (past_len + num_tokens);
    if (split_scratch != nullptr && eff_kv >= 1024) {
        int num_splits = std::min(32, (eff_kv + 255) / 256);
        dim3 sgrid(num_splits, num_q_heads, (num_tokens + 3) / 4);
        flash_decode_split_multi_d128_k<<<sgrid, 128, 0, stream>>>(
            q, k_cache, v_cache, split_scratch,
            num_tokens, past_len, num_splits,
            num_q_heads, num_kv_heads, cache_cap, window_size, is_local_ring, attn_scale,
            k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
        SPARK_CUDA_CHECK(cudaGetLastError());

        dim3 cgrid(num_q_heads, num_tokens);
        flash_decode_combine_multi_d128_k<<<cgrid, 32, 0, stream>>>(
            split_scratch, out, num_splits, num_q_heads);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    dim3 grid((num_tokens + 3) / 4, num_q_heads);
    flash_attn_prefill_d128_k<<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, out,
        num_tokens, past_len, num_q_heads, num_kv_heads, cache_cap, window_size, is_local_ring, attn_scale,
        k_cache_fp8, k_scale, v_cache_fp8, v_scale, tree_masks, query_positions);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

}  // namespace kernels
}  // namespace spark
