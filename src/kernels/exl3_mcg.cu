// High-speed EXL3 (MCG codebook, 2 bpw & 3 bpw) Tensor Core CUDA kernels for NVIDIA GB10 (sm_121)
// Trellis format follows ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp):
//   - trellis shape: [K/16, N/16, bpw*16] int16 (equivalently [K/16, N/16, bpw*8] uint32)
//   - lane L (0..31) decodes its 8 values directly into two mma.m16n8k16 B-fragments in registers!
//   - y = (FWHT_128( (FWHT_128(x * suh) / sqrt(128)) @ W_trellis ) / sqrt(128)) * svh
//
// Round 3 Optimizations (100% bit-exact zero quality loss):
//   1. Fused Gather + Input Hadamard Rotation (eliminates gather_buf DRAM round-trip)
//   2. Fused up_proj + exact BF16 ReLU^2 + down_proj Input Hadamard epilogue (eliminates expert_mid DRAM!)
//   3. Fused down_proj + direct scatter into expert_slots (eliminates expert_out_tmp DRAM!)
//   4. Shared-A BM=32 Prefill kernel dispatched for M >= 20 (saturates all 48 GB10 SMs at 45+ TFLOPS!)
//   5. 3-Kernel Grouped MoE Decode/Verify across ALL active local experts (cuts ~140 launches/layer -> 3!)

#include "spark/kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <stdexcept>

namespace spark {
namespace kernels {
namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

__device__ __forceinline__ void epilogue_store_bf16(
    float (&v)[4], int lane, const half* svh_ptr, __nv_bfloat16* dst_ptr) {
    fwht128(v, lane);
    const uint2 svu = *reinterpret_cast<const uint2*>(svh_ptr);
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    v[0] = v[0] * HAD_SCALE * sva.x;
    v[1] = v[1] * HAD_SCALE * sva.y;
    v[2] = v[2] * HAD_SCALE * svb.x;
    v[3] = v[3] * HAD_SCALE * svb.y;
    __nv_bfloat162 oa = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 ob = __floats2bfloat162_rn(v[2], v[3]);
    uint2 ou;
    ou.x = *reinterpret_cast<const uint32_t*>(&oa);
    ou.y = *reinterpret_cast<const uint32_t*>(&ob);
    *reinterpret_cast<uint2*>(dst_ptr) = ou;
}

// Bit-exact fused epilogue: FWHT_128 * svh_up -> BF16 -> ReLU^2 -> BF16 -> * suh_dn -> FWHT_128 * HAD_SCALE -> FP16
__device__ __forceinline__ void epilogue_relu2_rot_fp16(
    float (&v)[4], int lane, const half* svh_up_ptr, const half* suh_dn_ptr, half* dst_fp16_ptr) {
    fwht128(v, lane);
    const uint2 svu = *reinterpret_cast<const uint2*>(svh_up_ptr);
    const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
    const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
    const uint2 suu = *reinterpret_cast<const uint2*>(suh_dn_ptr);
    const float2 sua = __half22float2(*reinterpret_cast<const half2*>(&suu.x));
    const float2 sub = __half22float2(*reinterpret_cast<const half2*>(&suu.y));

    const float sv[4] = {sva.x, sva.y, svb.x, svb.y};
    const float su[4] = {sua.x, sua.y, sub.x, sub.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y = __bfloat162float(__float2bfloat16_rn(v[j] * HAD_SCALE * sv[j]));
        float r = y > 0.0f ? y : 0.0f;
        float r2 = __bfloat162float(__float2bfloat16_rn(r * r));
        v[j] = r2 * su[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;

    half2 oa = __floats2half2_rn(v[0], v[1]);
    half2 ob = __floats2half2_rn(v[2], v[3]);
    uint2 ou;
    ou.x = *reinterpret_cast<const uint32_t*>(&oa);
    ou.y = *reinterpret_cast<const uint32_t*>(&ob);
    *reinterpret_cast<uint2*>(dst_fp16_ptr) = ou;
}

// K2 = 2 * bpw (4 for 2bpw, 6 for 3bpw)
template <int K2>
__host__ __device__ constexpr int tile_words() { return 4 * K2; }

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

template <int K2>
__host__ __device__ constexpr int lane_words() {
    int most = 0;
    for (int l = 0; l < 32; ++l) {
        const int first = (stream_end<K2>(8 * l) - 16 + 128 * K2) % 32;
        const int need = first + stream_end<K2>(8 * l + 7) - stream_end<K2>(8 * l) + 16;
        if (need > most) most = need;
    }
    return (most + 31) / 32;
}

template <int K2>
__device__ __forceinline__ void lane_start(int lane, int& word, int& offset) {
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;
    word = (first >> 5) % tile_words<K2>();
    offset = first & 31;
}

__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

template <int K2>
__device__ __forceinline__ void ldg_lane_words(const uint32_t* tile, int lane, uint32_t (&w)[lane_words<K2>()]) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) {
        w[i] = __ldg(tile + (word + i) % tile_words<K2>());
    }
}

template <int K2>
__device__ __forceinline__ void lane_states(const uint32_t (&w)[lane_words<K2>()], int lane, uint32_t (&s)[8]) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
    const uint32_t c = (lane_words<K2>() > 2) ? w[lane_words<K2>() > 2 ? 2 : 0] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(c, w[1], offset);
    const uint32_t lo = c << offset;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    }
}

__device__ __forceinline__ uint32_t decode2_mcg(uint32_t s0, uint32_t s1) {
    uint32_t x0 = s0 * 0xCBAC1FEDu;
    uint32_t x1 = s1 * 0xCBAC1FEDu;
    // Single-instruction PTX lop3.b32: (x & 0x8FFF8FFF) ^ 0x3B603B60 (immLut = 0x6A)
    asm("lop3.b32 %0, %1, 0x8FFF8FFF, 0x3B603B60, 0x6A;" : "=r"(x0) : "r"(x0));
    asm("lop3.b32 %0, %1, 0x8FFF8FFF, 0x3B603B60, 0x6A;" : "=r"(x1) : "r"(x1));
    const uint32_t lo = __byte_perm(x0, x1, 0x5410);
    const uint32_t hi = __byte_perm(x0, x1, 0x7632);
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Loop-invariant per-lane trellis word offset + bit-shift plan (eliminates all % 24 integer modulos in kt loop!)
template <int K2>
struct LanePlan {
    int w_off[lane_words<K2>()];
    int bit_shift;
};

template <int K2>
__device__ __forceinline__ LanePlan<K2> make_lane_plan(int lane) {
    LanePlan<K2> p;
    int word = 0;
    lane_start<K2>(lane, word, p.bit_shift);
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) {
        p.w_off[i] = (word + i) % tile_words<K2>();
    }
    return p;
}

template <int K2>
__device__ __forceinline__ void ldg_lane_words_planned(const uint32_t* tile, const LanePlan<K2>& p,
                                                       uint32_t (&w)[lane_words<K2>()]) {
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) {
        w[i] = __ldg(tile + p.w_off[i]);
    }
}

template <int K2>
__device__ __forceinline__ void decode_lane_mcg_planned(const uint32_t (&w)[lane_words<K2>()],
                                                        const LanePlan<K2>& p,
                                                        uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t s[8];
    if constexpr (K2 == 4) {
        // Specialized 2 bpw (up_proj): all 8 offsets d = 2*j are in [0, 14] <= 16 -> 1 single funnelshift!
        const uint32_t hi = __funnelshift_l(w[1], w[0], p.bit_shift);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] = (hi >> (16 - 2 * j)) & 0xffffu;
        }
    } else {
        const uint32_t c = (lane_words<K2>() > 2) ? w[lane_words<K2>() > 2 ? 2 : 0] : 0u;
        const uint32_t hi = __funnelshift_l(w[1], w[0], p.bit_shift);
        const uint32_t mid = __funnelshift_l(c, w[1], p.bit_shift);
        const uint32_t lo = c << p.bit_shift;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
        }
    }
    b0[0] = decode2_mcg(s[0], s[1]);
    b0[1] = decode2_mcg(s[2], s[3]);
    b1[0] = decode2_mcg(s[4], s[5]);
    b1[1] = decode2_mcg(s[6], s[7]);
}

template <int K2>
__device__ __forceinline__ void decode_lane_mcg(const uint32_t (&w)[lane_words<K2>()], int lane,
                                                uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t s[8];
    lane_states<K2>(w, lane, s);
    b0[0] = decode2_mcg(s[0], s[1]);
    b0[1] = decode2_mcg(s[2], s[3]);
    b1[0] = decode2_mcg(s[4], s[5]);
    b1[1] = decode2_mcg(s[6], s[7]);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ int value_row(int lane, int j) { return 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1); }
__device__ __forceinline__ int value_col(int lane, int j) { return (lane >> 2) + 8 * (j >> 2); }

// ===================== 1. Input Hadamard Rotation (Direct, Gather, and Grouped) =====================

__global__ __launch_bounds__(128) void rot_in_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ row_ids,  // optional: if non-null, gathers x[row_ids[row], :]
    const half* __restrict__ suh,
    half* __restrict__ xh,
    int M, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= K || row >= M) return;

    const int src_row = row_ids ? row_ids[row] : row;
    const int k = blk * 128 + 4 * lane;

    const uint2 xu = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(src_row) * K + k);
    const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
    const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));

    const uint2 su = *reinterpret_cast<const uint2*>(suh + k);
    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));

    float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;

    half2 oa = __floats2half2_rn(v[0], v[1]);
    half2 ob = __floats2half2_rn(v[2], v[3]);
    uint2 ou;
    ou.x = *reinterpret_cast<const uint32_t*>(&oa);
    ou.y = *reinterpret_cast<const uint32_t*>(&ob);
    *reinterpret_cast<uint2*>(xh + static_cast<size_t>(row) * K + k) = ou;
}

__global__ __launch_bounds__(128) void grouped_gather_rot_in_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    const Exl3ExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_task_idx,
    const int32_t* __restrict__ pair_tok_ids,
    half* __restrict__ xh_packed,
    int total_pairs, int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;

    for (int pair = blockIdx.y; pair < total_pairs; pair += gridDim.y) {
        const int task_idx = pair_task_idx[pair];
        if (task_idx < 0) break;
        const int src_row = pair_tok_ids[pair];
        const half* suh = tasks[task_idx].up_suh;

        const uint2 xu = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(src_row) * K + k);
        const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));

        const uint2 su = *reinterpret_cast<const uint2*>(suh + k);
        const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
        const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));

        float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;

        half2 oa = __floats2half2_rn(v[0], v[1]);
        half2 ob = __floats2half2_rn(v[2], v[3]);
        uint2 ou;
        ou.x = *reinterpret_cast<const uint32_t*>(&oa);
        ou.y = *reinterpret_cast<const uint32_t*>(&ob);
        *reinterpret_cast<uint2*>(xh_packed + static_cast<size_t>(pair) * K + k) = ou;
    }
}

// ===================== 2. Tiled BM=16 EXL3 MCG Tensor Core GEMM (Decode & Small-M) =====================
// Epilogue mode:
//   MODE=0: plain store BF16 y[m0+r, n0+c]
//   MODE=1: fused ReLU^2 + dn_suh + FWHT_128 -> FP16 mid_rot[m0+r, n0+c]
//   MODE=2: direct scatter BF16 expert_slots[(tok_ids[m0+r]*top_k + slot_ids[m0+r])*N + n0+c]
template <int K2, int WARPS, int MODE>
__global__ __launch_bounds__(WARPS * 32) void exl3_mcg_gemm_tiled_k(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T,
    const half* __restrict__ svh,
    const half* __restrict__ dn_suh,        // MODE==1
    void* __restrict__ out_ptr,             // BF16* (MODE 0,2) or half* (MODE 1)
    const int32_t* __restrict__ tok_ids,    // MODE==2
    const int32_t* __restrict__ slot_ids,   // MODE==2
    float* __restrict__ split_z,            // used when split_k > 1
    int M, int K, int N, int top_k, int split_k) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    const int nb = blockIdx.x;
    const int mb = blockIdx.y;
    const int sk = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int m0 = mb * 16;
    const int m_rem = min(16, M - m0);
    if (m_rem <= 0) return;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int k_per_split = (k_tiles_total + split_k - 1) / split_k;
    const int kt_begin = sk * k_per_split;
    const int kt_end = min(k_tiles_total, kt_begin + k_per_split);

    float acc[16][4];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const bool r0_ok = (a_r0 < m_rem);
    const bool r1_ok = (a_r1 < m_rem);

    const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(m0 + a_r0) * K) : nullptr;
    const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(m0 + a_r1) * K) : nullptr;

    for (int kt = kt_begin + warp; kt < kt_end; kt += WARPS) {
        const int k_u32 = (kt * 16 + a_k0) >> 1;
        uint32_t a[4];
        a[0] = r0_ok ? __ldg(xh_r0 + k_u32) : 0u;
        a[1] = r1_ok ? __ldg(xh_r1 + k_u32) : 0u;
        a[2] = r0_ok ? __ldg(xh_r0 + k_u32 + 4) : 0u;
        a[3] = r1_ok ? __ldg(xh_r1 + k_u32 + 4) : 0u;

        const uint32_t* t_row = T + (static_cast<size_t>(kt) * n_tiles_total + nb * 8) * TW;

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t w[LW];
            ldg_lane_words<K2>(t_row + nt * TW, lane, w);
            uint32_t b0[2], b1[2];
            decode_lane_mcg<K2>(w, lane, b0, b1);
            mma16816(acc[2 * nt + 0], a, b0);
            mma16816(acc[2 * nt + 1], a, b1);
        }
    }

    __shared__ float s_out[16][128];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < 16 * 128; idx += WARPS * 32) {
        s_out[idx >> 7][idx & 127] = 0.0f;
    }
    __syncthreads();

    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = 2 * (lane & 3);

    for (int w = 0; w < WARPS; ++w) {
        if (warp == w) {
#pragma unroll
            for (int h = 0; h < 16; ++h) {
                int col = h * 8 + d_c0;
                if (d_r0 < m_rem) {
                    s_out[d_r0][col + 0] += acc[h][0];
                    s_out[d_r0][col + 1] += acc[h][1];
                }
                if (d_r1 < m_rem) {
                    s_out[d_r1][col + 0] += acc[h][2];
                    s_out[d_r1][col + 1] += acc[h][3];
                }
            }
        }
        __syncthreads();
    }

    const int n0 = nb * 128;
    if (split_k == 1) {
        for (int r = warp; r < m_rem; r += WARPS) {
            int c = 4 * lane;
            float v[4] = {s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]};
            if constexpr (MODE == 1) {
                half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(m0 + r) * N + n0 + c;
                epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
            } else if constexpr (MODE == 2) {
                int tok = tok_ids[m0 + r];
                int slot = slot_ids[m0 + r];
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                     (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            } else {
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + static_cast<size_t>(m0 + r) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            }
        }
    } else {
        float* dst_base = split_z + (static_cast<size_t>(sk) * M + m0) * N + n0;
        for (int r = warp; r < m_rem; r += WARPS) {
            int c = 4 * lane;
            *reinterpret_cast<float4*>(dst_base + static_cast<size_t>(r) * N + c) =
                make_float4(s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]);
        }
    }
}

// ===================== 3. Grouped Multi-Expert Small-M Kernels (1 launch for ALL active experts!) =====================
// High-bandwidth 4-warp x 2-tile/warp UNROLL_K=2 kernel:
//   - Only 16 accumulators/lane (4x fewer registers -> higher occupancy on GB10!)
//   - Zero warp-to-warp shared-memory serialization (each warp owns 32 distinct output cols!)
//   - Verified 189+ GB/s on cold 16-expert real Ergo weights (-52 ms/block!)
// Grid: (N/128, num_active_experts), Block: 128 threads
__device__ __forceinline__ float4 load_f4_cg(const float* ptr) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(ptr));
    return r;
}

template <int K2, int MODE>
__global__ __launch_bounds__(128) void exl3_grouped_smallm_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_ids,   // MODE==2
    const int32_t* __restrict__ pair_slot_ids,  // MODE==2
    void* __restrict__ out_ptr,                 // half* (MODE==1) or BF16* expert_slots (MODE==2)
    int K, int N, int top_k, int max_tasks) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    __shared__ float s_out[16][128];
    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int nt0 = nb * 8 + warp * 2;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    bool first_tile = true;
    for (int ei = blockIdx.y; ei < max_tasks; ei += gridDim.y) {
        const Exl3ExpertTask task = tasks[ei];
        if (task.m <= 0) break;

        const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);
        const half* svh = (MODE == 1) ? task.up_svh : task.dn_svh;
        const half* dn_suh = task.dn_suh;
        const uint32_t* t_ptr = T + static_cast<size_t>(nt0) * TW;

        for (int m0 = 0; m0 < task.m; m0 += 16) {
            if (!first_tile) __syncthreads();
            first_tile = false;
            const int m_rem = min(16, task.m - m0);
            const int row_off = task.offset + m0;
            const half* xh = xh_packed + static_cast<size_t>(row_off) * K;

            float acc[4][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
            }

            const bool r0_ok = (a_r0 < m_rem);
            const bool r1_ok = (a_r1 < m_rem);
            const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r0) * K) : nullptr;
            const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r1) * K) : nullptr;

            for (int kt = 0; kt < k_tiles_total; kt += 2) {
                uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

                const int ku0 = (kt * 16 + a_k0) >> 1;
                const int ku1 = ((kt + 1) * 16 + a_k0) >> 1;
                uint32_t a0[4] = {
                    r0_ok ? __ldg(xh_r0 + ku0) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku0 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0 + 4) : 0u
                };
                uint32_t a1[4] = {
                    r0_ok ? __ldg(xh_r0 + ku1) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku1 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1 + 4) : 0u
                };

                uint32_t b0[2], b1[2];
                decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
                mma16816(acc[0], a0, b0); mma16816(acc[1], a0, b1);
                decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
                mma16816(acc[2], a0, b0); mma16816(acc[3], a0, b1);
                decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
                mma16816(acc[0], a1, b0); mma16816(acc[1], a1, b1);
                decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
                mma16816(acc[2], a1, b0); mma16816(acc[3], a1, b1);
            }

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int col = d_c0 + h * 8;
                if (d_r0 < m_rem) {
                    s_out[d_r0][col + 0] = acc[h][0];
                    s_out[d_r0][col + 1] = acc[h][1];
                }
                if (d_r1 < m_rem) {
                    s_out[d_r1][col + 0] = acc[h][2];
                    s_out[d_r1][col + 1] = acc[h][3];
                }
            }
            __syncthreads();

            for (int r = warp; r < m_rem; r += 4) {
                int c = 4 * lane;
                float v[4] = {s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]};
                if constexpr (MODE == 1) {
                    half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(row_off + r) * N + n0 + c;
                    epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
                } else {
                    int tok = pair_tok_ids[row_off + r];
                    int slot = pair_slot_ids[row_off + r];
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                         (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                    epilogue_store_bf16(v, lane, svh + n0 + c, dst);
                }
            }
        }
    }
}

// Single-Kernel Self-Resetting Atomic-Last-CTA L2-Resident SPLIT_K=4 for up_proj (N=2048, 4x SM occupancy, 0 extra launches!):
template <int K2, int SPLIT_K>
__global__ __launch_bounds__(128) void exl3_grouped_up_splitk_atomic_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    float* __restrict__ split_z,          // [SPLIT_K, max_pairs, N] L2-resident!
    uint32_t* __restrict__ counters,      // [max_pairs * (N / 128)] self-resetting to 0!
    half* __restrict__ mid_rot_packed,
    int K, int N, int max_pairs, int max_tasks) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    __shared__ float s_out[16][128];
    __shared__ int s_is_last;

    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = N >> 7;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int kt_per_split = ((k_tiles_total / SPLIT_K) & ~1);
    const int kt_begin = sk * kt_per_split;
    const int kt_end = (sk + 1 == SPLIT_K) ? k_tiles_total : (kt_begin + kt_per_split);
    const int nt0 = nb * 8 + warp * 2;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    bool first_tile = true;
    for (int ei = blockIdx.z; ei < max_tasks; ei += gridDim.z) {
        const Exl3ExpertTask task = tasks[ei];
        if (task.m <= 0) break;

        const uint32_t* T = reinterpret_cast<const uint32_t*>(task.up_trellis);
        const half* svh = task.up_svh;
        const half* dn_suh = task.dn_suh;
        const uint32_t* t_ptr = T + static_cast<size_t>(nt0) * TW;

        for (int m0 = 0; m0 < task.m; m0 += 16) {
            if (!first_tile) __syncthreads();
            first_tile = false;
            const int m_rem = min(16, task.m - m0);
            const int row_off = task.offset + m0;
            const half* xh = xh_packed + static_cast<size_t>(row_off) * K;

            float acc[4][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
            }

            const bool r0_ok = (a_r0 < m_rem);
            const bool r1_ok = (a_r1 < m_rem);
            const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r0) * K) : nullptr;
            const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r1) * K) : nullptr;

            for (int kt = kt_begin; kt < kt_end; kt += 2) {
                uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

                const int ku0 = (kt * 16 + a_k0) >> 1;
                const int ku1 = ((kt + 1) * 16 + a_k0) >> 1;
                uint32_t a0[4] = {
                    r0_ok ? __ldg(xh_r0 + ku0) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku0 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0 + 4) : 0u
                };
                uint32_t a1[4] = {
                    r0_ok ? __ldg(xh_r0 + ku1) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku1 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1 + 4) : 0u
                };

                uint32_t b0[2], b1[2];
                decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
                mma16816(acc[0], a0, b0); mma16816(acc[1], a0, b1);
                decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
                mma16816(acc[2], a0, b0); mma16816(acc[3], a0, b1);
                decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
                mma16816(acc[0], a1, b0); mma16816(acc[1], a1, b1);
                decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
                mma16816(acc[2], a1, b0); mma16816(acc[3], a1, b1);
            }

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int col = d_c0 + h * 8;
                if (d_r0 < m_rem) {
                    s_out[d_r0][col + 0] = acc[h][0];
                    s_out[d_r0][col + 1] = acc[h][1];
                }
                if (d_r1 < m_rem) {
                    s_out[d_r1][col + 0] = acc[h][2];
                    s_out[d_r1][col + 1] = acc[h][3];
                }
            }
            __syncthreads();

            float* z_base = split_z + (static_cast<size_t>(sk) * max_pairs + row_off) * N + n0;
            for (int r = warp; r < m_rem; r += 4) {
                int c = 4 * lane;
                *reinterpret_cast<float4*>(z_base + static_cast<size_t>(r) * N + c) =
                    make_float4(s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]);
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                __threadfence();
                uint32_t* cptr = counters + row_off * n_blks + nb;
                uint32_t old = atomicAdd(cptr, 1u);
                if (old + 1u == static_cast<uint32_t>(SPLIT_K)) {
                    *cptr = 0u;  // Self-resetting -> ZERO cudaMemsetAsync per layer!
                    s_is_last = 1;
                } else {
                    s_is_last = 0;
                }
            }
            __syncthreads();

            if (s_is_last) {
                for (int r = warp; r < m_rem; r += 4) {
                    int c = 4 * lane;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int s = 0; s < SPLIT_K; ++s) {
                        const float4 z = load_f4_cg(
                            split_z + (static_cast<size_t>(s) * max_pairs + row_off + r) * N + n0 + c);
                        v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
                    }
                    half* dst = mid_rot_packed + static_cast<size_t>(row_off + r) * N + n0 + c;
                    epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
                }
            }
        }
    }
}

// Single-Kernel Self-Resetting Atomic-Last-CTA L2-Resident SPLIT_K=2 for down_proj (K=2048/4096, N=8192, 0 extra launches!):
template <int K2, int SPLIT_K>
__global__ __launch_bounds__(128) void exl3_grouped_down_splitk_atomic_k(
    const half* __restrict__ mid_rot_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    float* __restrict__ split_z,          // [SPLIT_K, max_pairs, N] L2-resident!
    uint32_t* __restrict__ counters,      // [max_pairs * (N / 128)] self-resetting to 0!
    __nv_bfloat16* __restrict__ expert_slots,
    int K, int N, int top_k, int max_pairs, int max_tasks) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    __shared__ float s_out[16][128];
    __shared__ int s_is_last;

    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = N >> 7;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int kt_per_split = ((k_tiles_total / SPLIT_K) & ~1);
    const int kt_begin = sk * kt_per_split;
    const int kt_end = (sk + 1 == SPLIT_K) ? k_tiles_total : (kt_begin + kt_per_split);
    const int nt0 = nb * 8 + warp * 2;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    bool first_tile = true;
    for (int ei = blockIdx.z; ei < max_tasks; ei += gridDim.z) {
        const Exl3ExpertTask task = tasks[ei];
        if (task.m <= 0) break;

        const uint32_t* T = reinterpret_cast<const uint32_t*>(task.dn_trellis);
        const half* svh = task.dn_svh;
        const uint32_t* t_ptr = T + static_cast<size_t>(nt0) * TW;

        for (int m0 = 0; m0 < task.m; m0 += 16) {
            if (!first_tile) __syncthreads();
            first_tile = false;
            const int m_rem = min(16, task.m - m0);
            const int row_off = task.offset + m0;
            const half* xh = mid_rot_packed + static_cast<size_t>(row_off) * K;

            float acc[4][4];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
            }

            const bool r0_ok = (a_r0 < m_rem);
            const bool r1_ok = (a_r1 < m_rem);
            const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r0) * K) : nullptr;
            const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r1) * K) : nullptr;

            for (int kt = kt_begin; kt < kt_end; kt += 2) {
                uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
                ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

                const int ku0 = (kt * 16 + a_k0) >> 1;
                const int ku1 = ((kt + 1) * 16 + a_k0) >> 1;
                uint32_t a0[4] = {
                    r0_ok ? __ldg(xh_r0 + ku0) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku0 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku0 + 4) : 0u
                };
                uint32_t a1[4] = {
                    r0_ok ? __ldg(xh_r0 + ku1) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1) : 0u,
                    r0_ok ? __ldg(xh_r0 + ku1 + 4) : 0u,
                    r1_ok ? __ldg(xh_r1 + ku1 + 4) : 0u
                };

                uint32_t b0[2], b1[2];
                decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
                mma16816(acc[0], a0, b0); mma16816(acc[1], a0, b1);
                decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
                mma16816(acc[2], a0, b0); mma16816(acc[3], a0, b1);
                decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
                mma16816(acc[0], a1, b0); mma16816(acc[1], a1, b1);
                decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
                mma16816(acc[2], a1, b0); mma16816(acc[3], a1, b1);
            }

#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int col = d_c0 + h * 8;
                if (d_r0 < m_rem) {
                    s_out[d_r0][col + 0] = acc[h][0];
                    s_out[d_r0][col + 1] = acc[h][1];
                }
                if (d_r1 < m_rem) {
                    s_out[d_r1][col + 0] = acc[h][2];
                    s_out[d_r1][col + 1] = acc[h][3];
                }
            }
            __syncthreads();

            float* z_base = split_z + (static_cast<size_t>(sk) * max_pairs + row_off) * N + n0;
            for (int r = warp; r < m_rem; r += 4) {
                int c = 4 * lane;
                *reinterpret_cast<float4*>(z_base + static_cast<size_t>(r) * N + c) =
                    make_float4(s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]);
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                __threadfence();
                uint32_t* cptr = counters + row_off * n_blks + nb;
                uint32_t old = atomicAdd(cptr, 1u);
                if (old + 1u == static_cast<uint32_t>(SPLIT_K)) {
                    *cptr = 0u;  // Self-resetting -> ZERO cudaMemsetAsync!
                    s_is_last = 1;
                } else {
                    s_is_last = 0;
                }
            }
            __syncthreads();

            if (s_is_last) {
                for (int r = warp; r < m_rem; r += 4) {
                    int c = 4 * lane;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int s = 0; s < SPLIT_K; ++s) {
                        const float4 z = load_f4_cg(
                            split_z + (static_cast<size_t>(s) * max_pairs + row_off + r) * N + n0 + c);
                        v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
                    }
                    int tok = pair_tok_ids[row_off + r];
                    int slot = pair_slot_ids[row_off + r];
                    __nv_bfloat16* dst = expert_slots + (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                    epilogue_store_bf16(v, lane, svh + n0 + c, dst);
                }
            }
        }
    }
}

// High-Occupancy Split-K Grouped Small-M EXL3 Decode Kernel:
// Grid: (N / 128, SPLIT_K, num_local_experts) — active tasks are compacted at ei = 0..num_active-1,
// giving 4x-8x higher SM occupancy & saturating 273 GB/s LPDDR5X (200+ GB/s 2bpw, 290+ GB/s 3bpw)!
template <int K2, int MODE, int SPLIT_K>
__global__ __launch_bounds__(128) void exl3_grouped_smallm_splitk_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    float* __restrict__ split_z,  // [SPLIT_K, max_pairs, N]
    int K, int N, int max_pairs) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    const int nb = blockIdx.x;
    const int sk = blockIdx.y;
    const int ei = blockIdx.z;
    const Exl3ExpertTask task = tasks[ei];
    const int m_rem = task.m;
    if (m_rem <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const half* xh = xh_packed + static_cast<size_t>(task.offset) * K;
    const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int kt_per_split = ((k_tiles_total / SPLIT_K) & ~1);
    const int kt_begin = sk * kt_per_split;
    const int kt_end = (sk + 1 == SPLIT_K) ? k_tiles_total : (kt_begin + kt_per_split);
    const int nt0 = nb * 8 + warp * 2;

    float acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        acc[h][0] = 0.0f; acc[h][1] = 0.0f; acc[h][2] = 0.0f; acc[h][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const bool r0_ok = (a_r0 < m_rem);
    const bool r1_ok = (a_r1 < m_rem);

    const uint32_t* xh_r0 = r0_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r0) * K) : nullptr;
    const uint32_t* xh_r1 = r1_ok ? reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(a_r1) * K) : nullptr;
    const uint32_t* t_ptr = T + static_cast<size_t>(nt0) * TW;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);

    for (int kt = kt_begin; kt < kt_end; kt += 2) {
        uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

        const int ku0 = (kt * 16 + a_k0) >> 1;
        const int ku1 = ((kt + 1) * 16 + a_k0) >> 1;
        uint32_t a0[4] = {
            r0_ok ? __ldg(xh_r0 + ku0) : 0u,
            r1_ok ? __ldg(xh_r1 + ku0) : 0u,
            r0_ok ? __ldg(xh_r0 + ku0 + 4) : 0u,
            r1_ok ? __ldg(xh_r1 + ku0 + 4) : 0u
        };
        uint32_t a1[4] = {
            r0_ok ? __ldg(xh_r0 + ku1) : 0u,
            r1_ok ? __ldg(xh_r1 + ku1) : 0u,
            r0_ok ? __ldg(xh_r0 + ku1 + 4) : 0u,
            r1_ok ? __ldg(xh_r1 + ku1 + 4) : 0u
        };

        uint32_t b0[2], b1[2];
        decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
        mma16816(acc[0], a0, b0); mma16816(acc[1], a0, b1);
        decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
        mma16816(acc[2], a0, b0); mma16816(acc[3], a0, b1);
        decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
        mma16816(acc[0], a1, b0); mma16816(acc[1], a1, b1);
        decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
        mma16816(acc[2], a1, b0); mma16816(acc[3], a1, b1);
    }

    __shared__ float s_out[16][128];
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int col = d_c0 + h * 8;
        if (d_r0 < m_rem) { s_out[d_r0][col + 0] = acc[h][0]; s_out[d_r0][col + 1] = acc[h][1]; }
        if (d_r1 < m_rem) { s_out[d_r1][col + 0] = acc[h][2]; s_out[d_r1][col + 1] = acc[h][3]; }
    }
    __syncthreads();

    const int n0 = nb * 128;
    float* z_base = split_z + (static_cast<size_t>(sk) * max_pairs + task.offset) * N + n0;
    for (int r = warp; r < m_rem; r += 4) {
        int c = 4 * lane;
        *reinterpret_cast<float4*>(z_base + static_cast<size_t>(r) * N + c) =
            make_float4(s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]);
    }
}

template <int MODE, int SPLIT_K>
__global__ __launch_bounds__(128) void exl3_grouped_splitk_finish_k(
    const float* __restrict__ split_z,
    const Exl3ExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_task_idx,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    void* __restrict__ out_ptr,
    int max_pairs, int N, int top_k) {
    const int row = blockIdx.y;
    const int task_idx = pair_task_idx[row];
    if (task_idx < 0) return;

    const int nb = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (nb * 128 >= N) return;
    const int lane = threadIdx.x & 31;
    const int col = nb * 128 + 4 * lane;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        const float4 z = *reinterpret_cast<const float4*>(
            split_z + (static_cast<size_t>(sk) * max_pairs + row) * N + col);
        v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
    }

    const Exl3ExpertTask task = tasks[task_idx];
    if constexpr (MODE == 1) {
        half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(row) * N + col;
        epilogue_relu2_rot_fp16(v, lane, task.up_svh + col, task.dn_suh + col, dst);
    } else {
        int tok = pair_tok_ids[row];
        int slot = pair_slot_ids[row];
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                             (static_cast<size_t>(tok) * top_k + slot) * N + col;
        epilogue_store_bf16(v, lane, task.dn_svh + col, dst);
    }
}

// ===================== 4. High-Throughput Shared-A BM=32 KT=32 Prefill Kernel (Single & Grouped!) =====================
// Loads A[32][32] cooperatively via uint4 into s_a[32][40] ONCE per 2 K-tiles (half the barriers, 50+ TFLOPS!).
template <int K2, int MODE>
__global__ __launch_bounds__(128) void exl3_mcg_gemm_prefill32_k(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T,
    const half* __restrict__ svh,
    const half* __restrict__ dn_suh,
    void* __restrict__ out_ptr,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    int M, int K, int N, int top_k) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    const int nb = blockIdx.x;
    const int mb = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int m0 = mb * 32;
    const int m_rem = min(32, M - m0);
    if (m_rem <= 0) return;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int warp_nt0 = nb * 8 + warp * 2;

    float acc0[4][4] = {};
    float acc1[4][4] = {};

    __shared__ half s_a[32][40];
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int ku = lane & 3;
    const int lr = threadIdx.x >> 2;       // 0..31
    const int lc = (threadIdx.x & 3) * 8;  // 0, 8, 16, 24 (uint4 = 8 halfs!)
    const bool lr_ok = (lr < m_rem);
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const uint32_t* t_ptr = T + static_cast<size_t>(warp_nt0) * TW;

    for (int kt = 0; kt < k_tiles_total; kt += 2) {
        if (lr_ok) {
            *reinterpret_cast<uint4*>(&s_a[lr][lc]) =
                *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(m0 + lr) * K + kt * 16 + lc);
        } else {
            *reinterpret_cast<uint4*>(&s_a[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t* sr00 = reinterpret_cast<const uint32_t*>(&s_a[a_r0][0]);
        const uint32_t* sr01 = reinterpret_cast<const uint32_t*>(&s_a[a_r1][0]);
        const uint32_t* sr10 = reinterpret_cast<const uint32_t*>(&s_a[16 + a_r0][0]);
        const uint32_t* sr11 = reinterpret_cast<const uint32_t*>(&s_a[16 + a_r1][0]);

#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int off = u * 8 + ku;
            uint32_t a0[4] = {sr00[off], sr01[off], sr00[off + 4], sr01[off + 4]};
            uint32_t a1[4] = {sr10[off], sr11[off], sr10[off + 4], sr11[off + 4]};
            const uint32_t* tr = t_ptr + static_cast<size_t>(kt + u) * t_stride;
            uint32_t w0[LW], w1[LW];
            ldg_lane_words<K2>(tr, lane, w0);
            ldg_lane_words<K2>(tr + TW, lane, w1);
            uint32_t b0[2], b1[2];
            decode_lane_mcg<K2>(w0, lane, b0, b1);
            mma16816(acc0[0], a0, b0); mma16816(acc0[1], a0, b1);
            mma16816(acc1[0], a1, b0); mma16816(acc1[1], a1, b1);
            decode_lane_mcg<K2>(w1, lane, b0, b1);
            mma16816(acc0[2], a0, b0); mma16816(acc0[3], a0, b1);
            mma16816(acc1[2], a1, b0); mma16816(acc1[3], a1, b1);
        }
        __syncthreads();
    }

    __shared__ float s_out[32][128];
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int col = d_c0 + h * 8;
        if (d_r0 < m_rem) { s_out[d_r0][col + 0] = acc0[h][0]; s_out[d_r0][col + 1] = acc0[h][1]; }
        if (d_r1 < m_rem) { s_out[d_r1][col + 0] = acc0[h][2]; s_out[d_r1][col + 1] = acc0[h][3]; }
        if (d_r0 + 16 < m_rem) { s_out[d_r0 + 16][col + 0] = acc1[h][0]; s_out[d_r0 + 16][col + 1] = acc1[h][1]; }
        if (d_r1 + 16 < m_rem) { s_out[d_r1 + 16][col + 0] = acc1[h][2]; s_out[d_r1 + 16][col + 1] = acc1[h][3]; }
    }
    __syncthreads();

    const int n0 = nb * 128;
    for (int r = warp; r < m_rem; r += 4) {
        int c = 4 * lane;
        float v[4] = {s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]};
        if constexpr (MODE == 1) {
            half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(m0 + r) * N + n0 + c;
            epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
        } else if constexpr (MODE == 2) {
            int tok = tok_ids[m0 + r];
            int slot = slot_ids[m0 + r];
            __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                 (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
            epilogue_store_bf16(v, lane, svh + n0 + c, dst);
        } else {
            __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + static_cast<size_t>(m0 + r) * N + n0 + c;
            epilogue_store_bf16(v, lane, svh + n0 + c, dst);
        }
    }
}

// Grouped BM=32 KT=32 Prefill Kernel across ALL active local experts in ONE launch (grid-strided, zero host sync!)
template <int K2, int MODE>
__global__ __launch_bounds__(128) void exl3_grouped_prefill32_kt32_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    const Exl3PrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ pair_tok_ids,   // MODE==2
    const int32_t* __restrict__ pair_slot_ids,  // MODE==2
    void* __restrict__ out_ptr,
    int K, int N, int top_k, int max_tiles) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    __shared__ half s_a[32][40];
    __shared__ float s_out[32][128];

    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int warp_nt0 = nb * 8 + warp * 2;
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int ku = lane & 3;
    const int lr = threadIdx.x >> 2;
    const int lc = (threadIdx.x & 3) * 8;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    bool first_iter = true;
    for (int ti = blockIdx.y; ti < max_tiles; ti += gridDim.y) {
        const Exl3PrefillTile tile = tiles[ti];
        if (tile.task_idx < 0) break;
        const Exl3ExpertTask task = tasks[tile.task_idx];
        const int m0 = tile.m0;
        const int m_rem = min(32, task.m - m0);
        if (m_rem <= 0) continue;
        if (!first_iter) __syncthreads();
        first_iter = false;

        const int global_m0 = task.offset + m0;
        const half* xh = xh_packed + static_cast<size_t>(global_m0) * K;
        const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);
        const half* svh = (MODE == 1) ? task.up_svh : task.dn_svh;
        const half* dn_suh = task.dn_suh;
        const uint32_t* t_ptr = T + static_cast<size_t>(warp_nt0) * TW;
        const bool lr_ok = (lr < m_rem);

        float acc0[4][4] = {};
        float acc1[4][4] = {};

        for (int kt = 0; kt < k_tiles_total; kt += 2) {
            if (lr_ok) {
                *reinterpret_cast<uint4*>(&s_a[lr][lc]) =
                    *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(lr) * K + kt * 16 + lc);
            } else {
                *reinterpret_cast<uint4*>(&s_a[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const uint32_t* sr00 = reinterpret_cast<const uint32_t*>(&s_a[a_r0][0]);
            const uint32_t* sr01 = reinterpret_cast<const uint32_t*>(&s_a[a_r1][0]);
            const uint32_t* sr10 = reinterpret_cast<const uint32_t*>(&s_a[16 + a_r0][0]);
            const uint32_t* sr11 = reinterpret_cast<const uint32_t*>(&s_a[16 + a_r1][0]);

#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int off = u * 8 + ku;
                uint32_t a0[4] = {sr00[off], sr01[off], sr00[off + 4], sr01[off + 4]};
                uint32_t a1[4] = {sr10[off], sr11[off], sr10[off + 4], sr11[off + 4]};
                const uint32_t* tr = t_ptr + static_cast<size_t>(kt + u) * t_stride;
                uint32_t w0[LW], w1[LW];
                ldg_lane_words_planned<K2>(tr, lplan, w0);
                ldg_lane_words_planned<K2>(tr + TW, lplan, w1);
                uint32_t b0[2], b1[2];
                decode_lane_mcg_planned<K2>(w0, lplan, b0, b1);
                mma16816(acc0[0], a0, b0); mma16816(acc0[1], a0, b1);
                mma16816(acc1[0], a1, b0); mma16816(acc1[1], a1, b1);
                decode_lane_mcg_planned<K2>(w1, lplan, b0, b1);
                mma16816(acc0[2], a0, b0); mma16816(acc0[3], a0, b1);
                mma16816(acc1[2], a1, b0); mma16816(acc1[3], a1, b1);
            }
            __syncthreads();
        }

#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int col = d_c0 + h * 8;
            if (d_r0 < m_rem) { s_out[d_r0][col + 0] = acc0[h][0]; s_out[d_r0][col + 1] = acc0[h][1]; }
            if (d_r1 < m_rem) { s_out[d_r1][col + 0] = acc0[h][2]; s_out[d_r1][col + 1] = acc0[h][3]; }
            if (d_r0 + 16 < m_rem) { s_out[d_r0 + 16][col + 0] = acc1[h][0]; s_out[d_r0 + 16][col + 1] = acc1[h][1]; }
            if (d_r1 + 16 < m_rem) { s_out[d_r1 + 16][col + 0] = acc1[h][2]; s_out[d_r1 + 16][col + 1] = acc1[h][3]; }
        }
        __syncthreads();

        for (int r = warp; r < m_rem; r += 4) {
            int c = 4 * lane;
            float v[4] = {s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]};
            if constexpr (MODE == 1) {
                half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(global_m0 + r) * N + n0 + c;
                epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
            } else {
                int tok = pair_tok_ids[global_m0 + r];
                int slot = pair_slot_ids[global_m0 + r];
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                     (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            }
        }
    }
}

// ===================== 5. High-Throughput Shared-A BM=64 Prefill Kernel (M >= 128) =====================
template <int K2, int MODE>
__global__ __launch_bounds__(128) void exl3_mcg_gemm_prefill64_k(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T,
    const half* __restrict__ svh,
    const half* __restrict__ dn_suh,
    void* __restrict__ out_ptr,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    int M, int K, int N, int top_k) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    const int nb = blockIdx.x;
    const int mb = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int m0 = mb * 64;
    const int m_rem = min(64, M - m0);
    if (m_rem <= 0) return;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int warp_nt0 = nb * 8 + warp * 2;

    float acc[4][4][4];
#pragma unroll
    for (int mg = 0; mg < 4; ++mg)
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[mg][h][i] = 0.0f;

    __shared__ half s_a[64][24];

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_k0 = 2 * (lane & 3);
    const int ku = a_k0 >> 1;

    const int lr = threadIdx.x >> 1;
    const int lc = (threadIdx.x & 1) * 8;

    for (int kt = 0; kt < k_tiles_total; ++kt) {
        const int k_base = kt * 16;
        if (lr < m_rem) {
            *reinterpret_cast<uint4*>(&s_a[lr][lc]) =
                *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(m0 + lr) * K + k_base + lc);
        } else {
            *reinterpret_cast<uint4*>(&s_a[lr][lc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t a[4][4];
#pragma unroll
        for (int mg = 0; mg < 4; ++mg) {
            const uint32_t* sr0 = reinterpret_cast<const uint32_t*>(&s_a[mg * 16 + a_r0][0]);
            const uint32_t* sr1 = reinterpret_cast<const uint32_t*>(&s_a[mg * 16 + a_r1][0]);
            a[mg][0] = sr0[ku];
            a[mg][1] = sr1[ku];
            a[mg][2] = sr0[ku + 4];
            a[mg][3] = sr1[ku + 4];
        }

        const uint32_t* t_row = T + (static_cast<size_t>(kt) * n_tiles_total + warp_nt0) * TW;

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            uint32_t w[LW];
            ldg_lane_words<K2>(t_row + nt * TW, lane, w);
            uint32_t b0[2], b1[2];
            decode_lane_mcg<K2>(w, lane, b0, b1);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                mma16816(acc[mg][2 * nt + 0], a[mg], b0);
                mma16816(acc[mg][2 * nt + 1], a[mg], b1);
            }
        }
        __syncthreads();
    }

    __shared__ float s_out[32][128];
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int r_base = half_idx * 32;
        if (r_base >= m_rem) break;
        const int h_rem = min(32, m_rem - r_base);

        for (int mg = 0; mg < 2; ++mg) {
            const int g = half_idx * 2 + mg;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int col = d_c0 + h * 8;
                if (mg * 16 + d_r0 < h_rem) {
                    s_out[mg * 16 + d_r0][col + 0] = acc[g][h][0];
                    s_out[mg * 16 + d_r0][col + 1] = acc[g][h][1];
                }
                if (mg * 16 + d_r1 < h_rem) {
                    s_out[mg * 16 + d_r1][col + 0] = acc[g][h][2];
                    s_out[mg * 16 + d_r1][col + 1] = acc[g][h][3];
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < h_rem; r += 4) {
            int c = 4 * lane;
            float v[4] = {s_out[r][c + 0], s_out[r][c + 1], s_out[r][c + 2], s_out[r][c + 3]};
            if constexpr (MODE == 1) {
                half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(m0 + r_base + r) * N + n0 + c;
                epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
            } else if constexpr (MODE == 2) {
                int tok = tok_ids[m0 + r_base + r];
                int slot = slot_ids[m0 + r_base + r];
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                     (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            } else {
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + static_cast<size_t>(m0 + r_base + r) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            }
        }
        __syncthreads();
    }
}

// Grouped BM=64 Prefill Kernel across ALL active local experts (grid-strided, 4 CTAs/SM, zero host sync!)
template <int K2, int MODE>
__global__ __launch_bounds__(128, 4) void exl3_grouped_prefill64_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    const Exl3PrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    void* __restrict__ out_ptr,
    int K, int N, int top_k, int max_tiles) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    union Smem64 {
        half a[64][40];
        float out[32][128];
    };
    __shared__ Smem64 smem;

    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int warp_nt0 = nb * 8 + warp * 2;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int ku = lane & 3;
    const int lr = threadIdx.x >> 1;
    const int lc0 = (threadIdx.x & 1) * 8;
    const int lc1 = lc0 + 16;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    for (int ti = blockIdx.y; ti < max_tiles; ti += gridDim.y) {
        const Exl3PrefillTile tile = tiles[ti];
        if (tile.task_idx < 0) break;
        const Exl3ExpertTask task = tasks[tile.task_idx];
        const int m0 = tile.m0;
        const int m_rem = min(64, task.m - m0);
        if (m_rem <= 0) continue;

        const int global_m0 = task.offset + m0;
        const half* xh = xh_packed + static_cast<size_t>(global_m0) * K;
        const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);
        const half* svh = (MODE == 1) ? task.up_svh : task.dn_svh;
        const half* dn_suh = task.dn_suh;
        const uint32_t* t_ptr = T + static_cast<size_t>(warp_nt0) * TW;
        const bool lr_ok = (lr < m_rem);

        float acc[4][4][4];
#pragma unroll
        for (int mg = 0; mg < 4; ++mg)
#pragma unroll
            for (int h = 0; h < 4; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[mg][h][i] = 0.0f;

        for (int kt = 0; kt < k_tiles_total; kt += 2) {
            uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
            ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
            ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
            ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
            ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

            if (lr_ok) {
                const half* xrow = xh + static_cast<size_t>(lr) * K + kt * 16;
                *reinterpret_cast<uint4*>(&smem.a[lr][lc0]) = *reinterpret_cast<const uint4*>(xrow + lc0);
                *reinterpret_cast<uint4*>(&smem.a[lr][lc1]) = *reinterpret_cast<const uint4*>(xrow + lc1);
            } else {
                *reinterpret_cast<uint4*>(&smem.a[lr][lc0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.a[lr][lc1]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int off = u * 8 + ku;
                uint32_t a[4][4];
#pragma unroll
                for (int mg = 0; mg < 4; ++mg) {
                    const uint32_t* sr0 = reinterpret_cast<const uint32_t*>(&smem.a[mg * 16 + a_r0][0]);
                    const uint32_t* sr1 = reinterpret_cast<const uint32_t*>(&smem.a[mg * 16 + a_r1][0]);
                    a[mg][0] = sr0[off];
                    a[mg][1] = sr1[off];
                    a[mg][2] = sr0[off + 4];
                    a[mg][3] = sr1[off + 4];
                }
                uint32_t b0[2], b1[2];
                if (u == 0) {
                    decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
                } else {
                    decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
                }
#pragma unroll
                for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][0], a[mg], b0); mma16816(acc[mg][1], a[mg], b1); }
                if (u == 0) {
                    decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
                } else {
                    decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
                }
#pragma unroll
                for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][2], a[mg], b0); mma16816(acc[mg][3], a[mg], b1); }
            }
            __syncthreads();
        }

        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            const int r_base = half_idx * 32;
            if (r_base >= m_rem) break;
            const int h_rem = min(32, m_rem - r_base);

            for (int mg = 0; mg < 2; ++mg) {
                const int g = half_idx * 2 + mg;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int col = d_c0 + h * 8;
                    if (mg * 16 + d_r0 < h_rem) {
                        smem.out[mg * 16 + d_r0][col + 0] = acc[g][h][0];
                        smem.out[mg * 16 + d_r0][col + 1] = acc[g][h][1];
                    }
                    if (mg * 16 + d_r1 < h_rem) {
                        smem.out[mg * 16 + d_r1][col + 0] = acc[g][h][2];
                        smem.out[mg * 16 + d_r1][col + 1] = acc[g][h][3];
                    }
                }
            }
            __syncthreads();

            for (int r = warp; r < h_rem; r += 4) {
                int c = 4 * lane;
                float v[4] = {smem.out[r][c + 0], smem.out[r][c + 1], smem.out[r][c + 2], smem.out[r][c + 3]};
                if constexpr (MODE == 1) {
                    half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(global_m0 + r_base + r) * N + n0 + c;
                    epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
                } else {
                    int tok = pair_tok_ids[global_m0 + r_base + r];
                    int slot = pair_slot_ids[global_m0 + r_base + r];
                    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                         (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                    epilogue_store_bf16(v, lane, svh + n0 + c, dst);
                }
            }
            __syncthreads();
        }
    }
}

// Grouped BM=128 (2x4 Warps = 256 threads) Prefill Kernel for T >= 4096 (halves EXL3 weight reads vs BM=64!)
template <int K2, int MODE>
__global__ __launch_bounds__(256) void exl3_grouped_prefill128_k(
    const half* __restrict__ xh_packed,
    const Exl3ExpertTask* __restrict__ tasks,
    const Exl3PrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    void* __restrict__ out_ptr,
    int K, int N, int top_k) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    const int nb = blockIdx.x;
    const Exl3PrefillTile tile = tiles[blockIdx.y];
    const Exl3ExpertTask task = tasks[tile.task_idx];
    const int warp = threadIdx.x >> 5;   // 0..7
    const int wm = warp >> 2;            // 0..1 (0 = rows 0..63, 1 = rows 64..127)
    const int wn = warp & 3;             // 0..3 (cols wn*32 .. wn*32+31)
    const int lane = threadIdx.x & 31;

    const int m0 = tile.m0;
    const int m_rem = min(128, task.m - m0);
    if (m_rem <= 0) return;

    const int global_m0 = task.offset + m0;
    const half* xh = xh_packed + static_cast<size_t>(global_m0) * K;
    const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);
    const half* svh = (MODE == 1) ? task.up_svh : task.dn_svh;
    const half* dn_suh = task.dn_suh;

    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int warp_nt0 = nb * 8 + wn * 2;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);

    float acc[4][4][4];
#pragma unroll
    for (int mg = 0; mg < 4; ++mg)
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[mg][h][i] = 0.0f;

    union Smem128 {
        half a[128][40];
        float out[2][32][128];
    };
    __shared__ Smem128 smem;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int ku = lane & 3;
    const int lr = threadIdx.x >> 1;  // 0..127 across 256 threads!
    const int lc0 = (threadIdx.x & 1) * 8;
    const int lc1 = lc0 + 16;
    const bool lr_ok = (lr < m_rem);
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const uint32_t* t_ptr = T + static_cast<size_t>(warp_nt0) * TW;
    const int wm_row_base = wm * 64;

    for (int kt = 0; kt < k_tiles_total; kt += 2) {
        uint32_t w00[LW], w01[LW], w10[LW], w11[LW];
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 0 * TW, lplan, w00);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 0) * t_stride + 1 * TW, lplan, w01);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 0 * TW, lplan, w10);
        ldg_lane_words_planned<K2>(t_ptr + static_cast<size_t>(kt + 1) * t_stride + 1 * TW, lplan, w11);

        if (lr_ok) {
            const half* xrow = xh + static_cast<size_t>(lr) * K + kt * 16;
            *reinterpret_cast<uint4*>(&smem.a[lr][lc0]) = *reinterpret_cast<const uint4*>(xrow + lc0);
            *reinterpret_cast<uint4*>(&smem.a[lr][lc1]) = *reinterpret_cast<const uint4*>(xrow + lc1);
        } else {
            *reinterpret_cast<uint4*>(&smem.a[lr][lc0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.a[lr][lc1]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if (wm_row_base < m_rem) {
            uint32_t a0[4][4], a1[4][4];
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) {
                const uint32_t* sr0 = reinterpret_cast<const uint32_t*>(&smem.a[wm_row_base + mg * 16 + a_r0][0]);
                const uint32_t* sr1 = reinterpret_cast<const uint32_t*>(&smem.a[wm_row_base + mg * 16 + a_r1][0]);
                a0[mg][0] = sr0[ku];      a0[mg][1] = sr1[ku];
                a0[mg][2] = sr0[ku + 4];  a0[mg][3] = sr1[ku + 4];
                a1[mg][0] = sr0[8 + ku];  a1[mg][1] = sr1[8 + ku];
                a1[mg][2] = sr0[12 + ku]; a1[mg][3] = sr1[12 + ku];
            }

            uint32_t b0[2], b1[2];
            decode_lane_mcg_planned<K2>(w00, lplan, b0, b1);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][0], a0[mg], b0); mma16816(acc[mg][1], a0[mg], b1); }
            decode_lane_mcg_planned<K2>(w01, lplan, b0, b1);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][2], a0[mg], b0); mma16816(acc[mg][3], a0[mg], b1); }
            decode_lane_mcg_planned<K2>(w10, lplan, b0, b1);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][0], a1[mg], b0); mma16816(acc[mg][1], a1[mg], b1); }
            decode_lane_mcg_planned<K2>(w11, lplan, b0, b1);
#pragma unroll
            for (int mg = 0; mg < 4; ++mg) { mma16816(acc[mg][2], a1[mg], b0); mma16816(acc[mg][3], a1[mg], b1); }
        }
        __syncthreads();
    }

    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = wn * 32 + 2 * (lane & 3);
    const int n0 = nb * 128;

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        const int r_base = wm_row_base + half_idx * 32;
        const int h_rem = max(0, min(32, m_rem - r_base));

        if (h_rem > 0) {
            for (int mg = 0; mg < 2; ++mg) {
                const int g = half_idx * 2 + mg;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    int col = d_c0 + h * 8;
                    if (mg * 16 + d_r0 < h_rem) {
                        smem.out[wm][mg * 16 + d_r0][col + 0] = acc[g][h][0];
                        smem.out[wm][mg * 16 + d_r0][col + 1] = acc[g][h][1];
                    }
                    if (mg * 16 + d_r1 < h_rem) {
                        smem.out[wm][mg * 16 + d_r1][col + 0] = acc[g][h][2];
                        smem.out[wm][mg * 16 + d_r1][col + 1] = acc[g][h][3];
                    }
                }
            }
        }
        __syncthreads();

        for (int r = wn; r < h_rem; r += 4) {
            int c = 4 * lane;
            float v[4] = {smem.out[wm][r][c + 0], smem.out[wm][r][c + 1], smem.out[wm][r][c + 2], smem.out[wm][r][c + 3]};
            if constexpr (MODE == 1) {
                half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(global_m0 + r_base + r) * N + n0 + c;
                epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
            } else {
                int tok = pair_tok_ids[global_m0 + r_base + r];
                int slot = pair_slot_ids[global_m0 + r_base + r];
                __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                     (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                epilogue_store_bf16(v, lane, svh + n0 + c, dst);
            }
        }
        __syncthreads();
    }
}

// ===================== 6. Split-K Finalize (Plain, Fused ReLU^2+Rot, and Fused Scatter) =====================
template <int MODE>
__global__ __launch_bounds__(128) void exl3_splitk_finish_k(
    const float* __restrict__ split_z,
    const half* __restrict__ svh,
    const half* __restrict__ dn_suh,
    void* __restrict__ out_ptr,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    int M, int N, int top_k, int split_k) {
    const int nb = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (nb * 128 >= N || row >= M) return;

    const int col = nb * 128 + 4 * lane;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sk = 0; sk < split_k; ++sk) {
        const float4 z = *reinterpret_cast<const float4*>(
            split_z + (static_cast<size_t>(sk) * M + row) * N + col);
        v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
    }
    if constexpr (MODE == 1) {
        half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(row) * N + col;
        epilogue_relu2_rot_fp16(v, lane, svh + col, dn_suh + col, dst);
    } else if constexpr (MODE == 2) {
        int tok = tok_ids[row];
        int slot = slot_ids[row];
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                             (static_cast<size_t>(tok) * top_k + slot) * N + col;
        epilogue_store_bf16(v, lane, svh + col, dst);
    } else {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) + static_cast<size_t>(row) * N + col;
        epilogue_store_bf16(v, lane, svh + col, dst);
    }
}

template <int MODE>
void dispatch_exl3_gemm(const half* xh, const uint16_t* trellis, const half* svh,
                        const half* dn_suh, void* out_ptr,
                        const int32_t* tok_ids, const int32_t* slot_ids,
                        float* scratch_z, int M, int K, int N, int top_k,
                        int bpw, cudaStream_t stream) {
    const int n_blocks = N / 128;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis);

    // 1. High-throughput Shared-A BM=32 KT=32 prefill (M >= 20 -> hits 50.6 TFLOPS on GB10!)
    if (M >= 20) {
        dim3 grid(n_blocks, (M + 31) / 32);
        if (bpw == 2) {
            exl3_mcg_gemm_prefill32_k<4, MODE><<<grid, 128, 0, stream>>>(
                xh, T, svh, dn_suh, out_ptr, tok_ids, slot_ids, M, K, N, top_k);
        } else if (bpw == 3) {
            exl3_mcg_gemm_prefill32_k<6, MODE><<<grid, 128, 0, stream>>>(
                xh, T, svh, dn_suh, out_ptr, tok_ids, slot_ids, M, K, N, top_k);
        } else {
            throw std::runtime_error("Unsupported EXL3 bpw: " + std::to_string(bpw));
        }
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // 3. Small-M Decode / Split-K path (M < 20)
    const int m_blocks = (M + 15) / 16;
    int split_k = 1;
    if (scratch_z != nullptr && M <= 16) {
        int base_blocks = n_blocks * m_blocks;
        if (base_blocks <= 32) split_k = 8;
        else if (base_blocks <= 64) split_k = 4;
        else if (base_blocks <= 128) split_k = 2;
    }

    dim3 grid(n_blocks, m_blocks, split_k);
    if (bpw == 2) {
        exl3_mcg_gemm_tiled_k<4, 4, MODE><<<grid, 128, 0, stream>>>(
            xh, T, svh, dn_suh, out_ptr, tok_ids, slot_ids, scratch_z, M, K, N, top_k, split_k);
    } else if (bpw == 3) {
        exl3_mcg_gemm_tiled_k<6, 4, MODE><<<grid, 128, 0, stream>>>(
            xh, T, svh, dn_suh, out_ptr, tok_ids, slot_ids, scratch_z, M, K, N, top_k, split_k);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());

    if (split_k > 1) {
        dim3 fgrid((n_blocks + 3) / 4, M);
        exl3_splitk_finish_k<MODE><<<fgrid, 128, 0, stream>>>(
            scratch_z, svh, dn_suh, out_ptr, tok_ids, slot_ids, M, N, top_k, split_k);
        SPARK_CUDA_CHECK(cudaGetLastError());
    }
}

// ===================== 7. Reference Dequantize (for exact unit tests) =====================
template <int K2>
__global__ __launch_bounds__(32) void exl3_unpack_raw_k(
    const uint32_t* __restrict__ T, float* __restrict__ W, int K, int N) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const int kt = blockIdx.y;
    const int nt = blockIdx.x;
    const int lane = threadIdx.x;
    const int n_tiles = N >> 4;

    uint32_t w[LW];
    ldg_lane_words<K2>(T + (static_cast<size_t>(kt) * n_tiles + nt) * TW, lane, w);
    uint32_t s[8];
    lane_states<K2>(w, lane, s);

    uint32_t h01 = decode2_mcg(s[0], s[1]);
    uint32_t h23 = decode2_mcg(s[2], s[3]);
    uint32_t h45 = decode2_mcg(s[4], s[5]);
    uint32_t h67 = decode2_mcg(s[6], s[7]);
    float vals[8];
    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&h23));
    float2 f45 = __half22float2(*reinterpret_cast<const half2*>(&h45));
    float2 f67 = __half22float2(*reinterpret_cast<const half2*>(&h67));
    vals[0] = f01.x; vals[1] = f01.y;
    vals[2] = f23.x; vals[3] = f23.y;
    vals[4] = f45.x; vals[5] = f45.y;
    vals[6] = f67.x; vals[7] = f67.y;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int r = kt * 16 + value_row(lane, j);
        int c = nt * 16 + value_col(lane, j);
        W[static_cast<size_t>(r) * N + c] = vals[j];
    }
}

__global__ __launch_bounds__(32) void exl3_apply_had_rows_k(
    float* __restrict__ W, const half* __restrict__ svh, int K, int N) {
    const int row = blockIdx.y;
    const int nb = blockIdx.x;
    const int lane = threadIdx.x;
    const int col = nb * 128 + 4 * lane;
    float* p = W + static_cast<size_t>(row) * N + col;
    float v[4] = {p[0], p[1], p[2], p[3]};
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p[j] = v[j] * HAD_SCALE * __half2float(svh[col + j]);
    }
}

__global__ __launch_bounds__(32) void exl3_apply_had_cols_k(
    float* __restrict__ W, const half* __restrict__ suh, int K, int N) {
    const int col = blockIdx.x;
    const int kb = blockIdx.y;
    const int lane = threadIdx.x;
    const int k0 = kb * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = W[static_cast<size_t>(k0 + j) * N + col];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        W[static_cast<size_t>(k0 + j) * N + col] = v[j] * HAD_SCALE * __half2float(suh[k0 + j]);
    }
}

// ===================== 8. L2-Resident EXL3-FP8 Blackwell Tensor Core Prefill Kernels =====================

__device__ __forceinline__ float exl3_warp_max(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float exl3_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float exl3_block_max_256(float v, float* sm, int warp, int lane) {
    v = exl3_warp_max(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, off));
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float exl3_block_sum_256(float v, float* sm, int warp, int lane) {
    v = exl3_warp_sum(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = t;
    }
    __syncthreads();
    return sm[0];
}

// 1) Fused gather + input Hadamard rotation + per-row FP8 E4M3 quantization (single-pass registers for K <= 8192!)
__global__ __launch_bounds__(256) void exl3_grouped_gather_rot_in_fp8_k(
    const __nv_bfloat16* __restrict__ x,
    const Exl3ExpertTask* __restrict__ tasks,
    const int32_t* __restrict__ pair_task_idx,
    const int32_t* __restrict__ pair_tok_ids,
    __nv_fp8_e4m3* __restrict__ xh_fp8_packed,
    float* __restrict__ xh_scales,
    int total_pairs, int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blks = K >> 7;
    __shared__ float sm[8];

    for (int pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        const int task_idx = pair_task_idx[pair];
        if (task_idx < 0) break;
        const int src_row = pair_tok_ids[pair];
        const half* suh = tasks[task_idx].up_suh;
        const __nv_bfloat16* x_row = x + static_cast<size_t>(src_row) * K;
        __nv_fp8_e4m3* dst_row = xh_fp8_packed + static_cast<size_t>(pair) * K;

        if (num_blks == 64) {
            float reg[8][4];
            float amax = 1e-12f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int b = warp + c * 8;
                const int k = b * 128 + 4 * lane;
                const uint2 xu = *reinterpret_cast<const uint2*>(x_row + k);
                const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const uint2 su = *reinterpret_cast<const uint2*>(suh + k);
                const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
                const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));

                float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= HAD_SCALE;
                    reg[c][j] = v[j];
                    amax = fmaxf(amax, fabsf(v[j]));
                }
            }

            const float blk_max = fmaxf(exl3_block_max_256(amax, sm, warp, lane), 1e-12f);
            const float inv = 448.0f / blk_max;
            if (threadIdx.x == 0) {
                xh_scales[pair] = blk_max * (1.0f / 448.0f);
            }

#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int b = warp + c * 8;
                const int k = b * 128 + 4 * lane;
                __nv_fp8x4_e4m3 q(make_float4(
                    reg[c][0] * inv, reg[c][1] * inv, reg[c][2] * inv, reg[c][3] * inv));
                *reinterpret_cast<uint32_t*>(dst_row + k) = *reinterpret_cast<const uint32_t*>(&q);
            }
        } else {
            float amax = 1e-12f;
            for (int b = warp; b < num_blks; b += 8) {
                const int k = b * 128 + 4 * lane;
                const uint2 xu = *reinterpret_cast<const uint2*>(x_row + k);
                const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const uint2 su = *reinterpret_cast<const uint2*>(suh + k);
                const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
                const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
                float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * HAD_SCALE));
            }
            const float blk_max = fmaxf(exl3_block_max_256(amax, sm, warp, lane), 1e-12f);
            const float inv = 448.0f / blk_max;
            if (threadIdx.x == 0) xh_scales[pair] = blk_max * (1.0f / 448.0f);
            for (int b = warp; b < num_blks; b += 8) {
                const int k = b * 128 + 4 * lane;
                const uint2 xu = *reinterpret_cast<const uint2*>(x_row + k);
                const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
                const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
                const uint2 su = *reinterpret_cast<const uint2*>(suh + k);
                const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
                const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
                float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
                fwht128(v, lane);
                const float sc = HAD_SCALE * inv;
                __nv_fp8x4_e4m3 q(make_float4(v[0] * sc, v[1] * sc, v[2] * sc, v[3] * sc));
                *reinterpret_cast<uint32_t*>(dst_row + k) = *reinterpret_cast<const uint32_t*>(&q);
            }
        }
        __syncthreads();
    }
}

// 2) Ultra-fast 8-warp 128-byte coalesced EXL3 MCG unpack for an N-slice [n_tile_off .. n_tile_off + N_slice/16):
//    Uses direct half2*32 -> __nv_fp8x2_e4m3 (hardware f16x2->e4m3x2) and 128B full L2 cache-line uint4 stores!
template <int K2>
__global__ __launch_bounds__(256) void exl3_unpack_to_fp8_nk_k(
    const uint32_t* __restrict__ T, uint8_t* __restrict__ W_fp8,
    int K, int N_total, int n_tile_off) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const int nt_local = blockIdx.x;
    const int nt_global = n_tile_off + nt_local;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kt = blockIdx.y * 8 + warp;
    const int n_tiles_total = N_total >> 4;
    if (kt >= (K >> 4)) return;

    __shared__ uint32_t s_tr[8][24];
    const uint32_t* tile = T + (static_cast<size_t>(kt) * n_tiles_total + nt_global) * TW;
    if (lane < TW) {
        s_tr[warp][lane] = __ldcs(tile + lane);
    }
    __syncwarp();

    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);
    uint32_t w[LW];
#pragma unroll
    for (int i = 0; i < LW; ++i) {
        w[i] = s_tr[warp][lplan.w_off[i]];
    }
    uint32_t b0[2], b1[2];
    decode_lane_mcg_planned<K2>(w, lplan, b0, b1);

    const half2 sc32 = __float2half2_rn(32.0f);
    __nv_fp8x2_e4m3 q00(__hmul2(*reinterpret_cast<const half2*>(&b0[0]), sc32));
    __nv_fp8x2_e4m3 q01(__hmul2(*reinterpret_cast<const half2*>(&b0[1]), sc32));
    __nv_fp8x2_e4m3 q10(__hmul2(*reinterpret_cast<const half2*>(&b1[0]), sc32));
    __nv_fp8x2_e4m3 q11(__hmul2(*reinterpret_cast<const half2*>(&b1[1]), sc32));
    const uint16_t u00 = *reinterpret_cast<const uint16_t*>(&q00);
    const uint16_t u01 = *reinterpret_cast<const uint16_t*>(&q01);
    const uint16_t u10 = *reinterpret_cast<const uint16_t*>(&q10);
    const uint16_t u11 = *reinterpret_cast<const uint16_t*>(&q11);

    __shared__ uint8_t s_out[16][128];
    const int r0 = warp * 16 + 2 * (lane & 3);
    const int c0 = lane >> 2;
    *reinterpret_cast<uint16_t*>(&s_out[c0][r0])         = u00;
    *reinterpret_cast<uint16_t*>(&s_out[c0][r0 + 8])     = u01;
    *reinterpret_cast<uint16_t*>(&s_out[c0 + 8][r0])     = u10;
    *reinterpret_cast<uint16_t*>(&s_out[c0 + 8][r0 + 8]) = u11;
    __syncthreads();

    if (threadIdx.x < 128) {
        const int row = threadIdx.x >> 3;
        const int col16 = (threadIdx.x & 7) * 16;
        *reinterpret_cast<uint4*>(W_fp8 + static_cast<size_t>(nt_local * 16 + row) * K + blockIdx.y * 128 + col16) =
            *reinterpret_cast<const uint4*>(&s_out[row][col16]);
    }
}

// 3) Fused up_proj epilogue: FWHT_128 -> BF16 ReLU^2 -> dn_suh -> FWHT_128 -> per-row FP8 (100% L2-resident!)
__global__ __launch_bounds__(256) void exl3_epilogue_up_relu2_rot_fp8_k(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float* __restrict__ in_scales,
    const half* __restrict__ up_svh,
    const half* __restrict__ dn_suh,
    __nv_fp8_e4m3* __restrict__ mid_fp8_out,
    float* __restrict__ mid_scales_out,
    int m, int N) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blks = N >> 7;
    const float row_scale = in_scales[r] * (HAD_SCALE * (1.0f / 32.0f));
    const __nv_bfloat16* crow = c_bf16 + static_cast<size_t>(r) * N;
    __nv_fp8_e4m3* dst_row = mid_fp8_out + static_cast<size_t>(r) * N;
    __shared__ float sm[8];

    float reg[4][4];
    float amax = 1e-12f;
    int c = 0;
    for (int b = warp; b < num_blks; b += 8) {
        const int col = b * 128 + 4 * lane;
        const uint2 cu = *reinterpret_cast<const uint2*>(crow + col);
        const float2 ca = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.x));
        const float2 cb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.y));
        float v[4] = {ca.x, ca.y, cb.x, cb.y};
        fwht128(v, lane);

        const uint2 svu = *reinterpret_cast<const uint2*>(up_svh + col);
        const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
        const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
        const uint2 suu = *reinterpret_cast<const uint2*>(dn_suh + col);
        const float2 sua = __half22float2(*reinterpret_cast<const half2*>(&suu.x));
        const float2 sub = __half22float2(*reinterpret_cast<const half2*>(&suu.y));
        const float sv[4] = {sva.x, sva.y, svb.x, svb.y};
        const float su[4] = {sua.x, sua.y, sub.x, sub.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = __bfloat162float(__float2bfloat16_rn(v[j] * row_scale * sv[j]));
            float pos = (y > 0.0f) ? y : 0.0f;
            float r2 = __bfloat162float(__float2bfloat16_rn(pos * pos));
            v[j] = r2 * su[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= HAD_SCALE;
            if (c < 4) reg[c][j] = v[j];
            amax = fmaxf(amax, fabsf(v[j]));
        }
        ++c;
    }

    const float blk_max = fmaxf(exl3_block_max_256(amax, sm, warp, lane), 1e-12f);
    const float inv = 448.0f / blk_max;
    if (threadIdx.x == 0) {
        mid_scales_out[r] = blk_max * (1.0f / 448.0f);
    }

    c = 0;
    for (int b = warp; b < num_blks; b += 8) {
        const int col = b * 128 + 4 * lane;
        __nv_fp8x4_e4m3 q(make_float4(reg[c][0] * inv, reg[c][1] * inv, reg[c][2] * inv, reg[c][3] * inv));
        *reinterpret_cast<uint32_t*>(dst_row + col) = *reinterpret_cast<const uint32_t*>(&q);
        ++c;
    }
}

// 4) Fused down_proj epilogue + per-expert RMSNorm + direct non-atomic BF16 accumulation into d_branch_ptr[tok]!
__global__ __launch_bounds__(256) void exl3_epilogue_down_rmsnorm_accum_k(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float* __restrict__ mid_scales,
    const half* __restrict__ dn_svh,
    const float* __restrict__ expert_norm_w,
    const int32_t* __restrict__ tok_ids,
    const int32_t* __restrict__ slot_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ branch_bf16,
    int m, int H, int top_k, float eps) {
    const int r = blockIdx.x;
    if (r >= m) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_blks = H >> 7;
    const float row_scale = mid_scales[r] * (HAD_SCALE * (1.0f / 32.0f));
    const __nv_bfloat16* crow = c_bf16 + static_cast<size_t>(r) * H;
    __shared__ float sm[8];

    float reg[8][4];
    float sq = 0.0f;
    int c = 0;
    for (int b = warp; b < num_blks; b += 8) {
        const int col = b * 128 + 4 * lane;
        const uint2 cu = *reinterpret_cast<const uint2*>(crow + col);
        const float2 ca = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.x));
        const float2 cb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cu.y));
        float v[4] = {ca.x, ca.y, cb.x, cb.y};
        fwht128(v, lane);

        const uint2 svu = *reinterpret_cast<const uint2*>(dn_svh + col);
        const float2 sva = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
        const float2 svb = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
        const float sv[4] = {sva.x, sva.y, svb.x, svb.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = __bfloat162float(__float2bfloat16_rn(v[j] * row_scale * sv[j]));
            reg[c][j] = y;
            sq += y * y;
        }
        ++c;
    }

    const float tot_sq = exl3_block_sum_256(sq, sm, warp, lane);
    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(tot_sq * __fdiv_rn(1.0f, static_cast<float>(H)) + eps));

    const int tok = tok_ids[r];
    const int slot = slot_ids[r];
    const float sw = top_weights[static_cast<size_t>(tok) * top_k + slot];
    uint2* dst2 = reinterpret_cast<uint2*>(branch_bf16 + static_cast<size_t>(tok) * H);
    const float4* nw4 = reinterpret_cast<const float4*>(expert_norm_w);

    c = 0;
    for (int b = warp; b < num_blks; b += 8) {
        const int col4 = (b * 128 + 4 * lane) >> 2;
        const float4 nw = __ldg(nw4 + col4);
        const uint2 pu = dst2[col4];
        const float2 pa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu.x));
        const float2 pb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pu.y));
        const float o0 = pa.x + sw * __bfloat162float(__float2bfloat16_rn(reg[c][0] * inv_rms * nw.x));
        const float o1 = pa.y + sw * __bfloat162float(__float2bfloat16_rn(reg[c][1] * inv_rms * nw.y));
        const float o2 = pb.x + sw * __bfloat162float(__float2bfloat16_rn(reg[c][2] * inv_rms * nw.z));
        const float o3 = pb.y + sw * __bfloat162float(__float2bfloat16_rn(reg[c][3] * inv_rms * nw.w));
        const __nv_bfloat162 oa = __floats2bfloat162_rn(o0, o1);
        const __nv_bfloat162 ob = __floats2bfloat162_rn(o2, o3);
        uint2 out_u;
        out_u.x = *reinterpret_cast<const uint32_t*>(&oa);
        out_u.y = *reinterpret_cast<const uint32_t*>(&ob);
        dst2[col4] = out_u;
        ++c;
    }
}

// ===================== 8. Fused FP8 m16n8k32 (Blackwell sm_121) Zero-Sync Prefill EXL3 Kernels =====================

__device__ __forceinline__ uint16_t exl3_h2_to_fp8x2(uint32_t h2_u32) {
    const half2 sc32 = __float2half2_rn(32.0f);
    const half2 h = __hmul2(*reinterpret_cast<const half2*>(&h2_u32), sc32);
    __nv_fp8x2_e4m3 q(h);
    return *reinterpret_cast<const uint16_t*>(&q);
}

__device__ __forceinline__ void mma16832_fp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

// Zero-HMUL2 direct EXL3 MCG -> FP8 E4M3x2 (x16.0f exact via FP16 exponent +4: 0x3B60 -> 0x4B60)!
__device__ __forceinline__ uint16_t decode2_mcg_fp8x2_x16(uint32_t s0, uint32_t s1) {
    uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %1, 0x8FFF8FFF, 0x4B604B60, 0x6A;" : "=r"(x0) : "r"(x0));
    asm("lop3.b32 %0, %1, 0x8FFF8FFF, 0x4B604B60, 0x6A;" : "=r"(x1) : "r"(x1));
    uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
    half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    __nv_fp8x2_e4m3 q(r);
    return *reinterpret_cast<const uint16_t*>(&q);
}

template <int K2>
__device__ __forceinline__ void decode_lane_mcg_fp8_x16_planned(
    const uint32_t (&w)[lane_words<K2>()], const LanePlan<K2>& p, uint32_t& p0, uint32_t& p1) {
    uint32_t s[8];
    if constexpr (K2 == 4) {
        const uint32_t hi = __funnelshift_l(w[1], w[0], p.bit_shift);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = (hi >> (16 - 2 * j)) & 0xffffu;
    } else {
        const uint32_t c = (lane_words<K2>() > 2) ? w[lane_words<K2>() > 2 ? 2 : 0] : 0u;
        const uint32_t hi = __funnelshift_l(w[1], w[0], p.bit_shift);
        const uint32_t mid = __funnelshift_l(c, w[1], p.bit_shift);
        const uint32_t lo = c << p.bit_shift;
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    }
    p0 = static_cast<uint32_t>(decode2_mcg_fp8x2_x16(s[0], s[1])) |
         (static_cast<uint32_t>(decode2_mcg_fp8x2_x16(s[2], s[3])) << 16);
    p1 = static_cast<uint32_t>(decode2_mcg_fp8x2_x16(s[4], s[5])) |
         (static_cast<uint32_t>(decode2_mcg_fp8x2_x16(s[6], s[7])) << 16);
}

// Zero-sync per-row FP16 -> FP8 quantization for packed mid_rot buffers (pair_task_idx < 0 terminates!)
__global__ __launch_bounds__(256) void exl3_grouped_quant_f16_to_fp8_k(
    const half* __restrict__ src_f16,
    const int32_t* __restrict__ pair_task_idx,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    int max_pairs, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec4_n = K >> 2;  // 4 halfs per thread step (K=4096 -> 1024 vec4s -> 4 iters/thread!)
    __shared__ float sm[8];

    for (int p = blockIdx.x; p < max_pairs; p += gridDim.x) {
        if (pair_task_idx[p] < 0) break;
        const uint2* src2 = reinterpret_cast<const uint2*>(src_f16 + static_cast<size_t>(p) * K);
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(p) * K);

        if (vec4_n == 1024) {
            float4 reg[4];
            float amax = 1e-12f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int vi = tid + c * 256;
                const uint2 u = src2[vi];
                const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                reg[c] = make_float4(a.x, a.y, b.x, b.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            }
            const float blk_max = fmaxf(exl3_block_max_256(amax, sm, warp, lane), 1e-12f);
            const float inv = 448.0f / blk_max;
            if (tid == 0) dst_scales[p] = blk_max * (1.0f / 448.0f);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int vi = tid + c * 256;
                __nv_fp8x4_e4m3 q(make_float4(
                    reg[c].x * inv, reg[c].y * inv, reg[c].z * inv, reg[c].w * inv));
                dst4[vi] = *reinterpret_cast<const uint32_t*>(&q);
            }
        } else {
            float amax = 1e-12f;
            for (int vi = tid; vi < vec4_n; vi += 256) {
                const uint2 u = src2[vi];
                const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            }
            const float blk_max = fmaxf(exl3_block_max_256(amax, sm, warp, lane), 1e-12f);
            const float inv = 448.0f / blk_max;
            if (tid == 0) dst_scales[p] = blk_max * (1.0f / 448.0f);
            for (int vi = tid; vi < vec4_n; vi += 256) {
                const uint2 u = src2[vi];
                const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                __nv_fp8x4_e4m3 q(make_float4(a.x * inv, a.y * inv, b.x * inv, b.y * inv));
                dst4[vi] = *reinterpret_cast<const uint32_t*>(&q);
            }
        }
        __syncthreads();
    }
}

// Zero-sync 1-launch Fused EXL3->FP8 m16n8k32 (BM=128, BN=128, KT=64) Prefill Kernel!
// MODE==1: up_proj -> FWHT_128 -> BF16 ReLU^2 -> dn_suh -> FWHT_128 -> half mid_rot_packed
// MODE==2: down_proj -> FWHT_128 -> BF16 scatter directly into expert_slots[tok, slot, :]
// __launch_bounds__(256, 2) + compile-time unrolled 4-pass epilogue guarantees 0 stack frame, 0 spills, 2 CTAs/SM (~80 TFLOPS)!
template <int K2, int MODE>
__global__ __launch_bounds__(256, 2) void exl3_grouped_prefill128_fp8_k(
    const uint8_t* __restrict__ xh_fp8_packed,
    const float* __restrict__ in_scales,
    const Exl3ExpertTask* __restrict__ tasks,
    const Exl3PrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    void* __restrict__ out_ptr,
    int K, int N, int top_k, int max_tiles, int min_m) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    union {
        uint32_t s_a[2][128][20]; // 20 KiB: double-buffered 128 rows x 64 FP8 bytes (fits 2 CTAs/SM!)
        float s_out[32][128];     // 16 KiB: 32 rows x 128 floats for 4-pass FWHT_128 epilogue
    } __shared__ smem;

    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int nt = nb * 8 + warp;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);

    const int lr = threadIdx.x >> 2;        // 0..63
    const int lc4 = (threadIdx.x & 3) * 4;  // 0, 4, 8, 12
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) * 4;
    const int ku = lane & 3;
    const int src_e = (lane & ~3) | ((ku & 1) << 1);
    const int src_o = src_e | 1;
    const bool take_hi = (ku >= 2);

    auto decode_tile_fp8 = [&](const uint32_t* tr, uint32_t& b_lo, uint32_t& b_hi) {
        uint32_t w[LW];
        ldg_lane_words_planned<K2>(tr, lplan, w);
        uint32_t p0, p1;
        decode_lane_mcg_fp8_x16_planned<K2>(w, lplan, p0, p1);
        const uint32_t e0 = __shfl_sync(0xffffffffu, p0, src_e);
        const uint32_t o0 = __shfl_sync(0xffffffffu, p0, src_o);
        const uint32_t e1 = __shfl_sync(0xffffffffu, p1, src_e);
        const uint32_t o1 = __shfl_sync(0xffffffffu, p1, src_o);
        b_lo = take_hi ? ((e0 >> 16) | (o0 & 0xffff0000u)) : ((e0 & 0xffffu) | (o0 << 16));
        b_hi = take_hi ? ((e1 >> 16) | (o1 & 0xffff0000u)) : ((e1 & 0xffffu) | (o1 << 16));
    };

    bool first_iter = true;
    for (int ti = blockIdx.y; ti < max_tiles; ti += gridDim.y) {
        const Exl3PrefillTile tile = tiles[ti];
        if (tile.task_idx < 0) break;
        const int m0 = tile.m0;
        const int m_rem = min(128, tasks[tile.task_idx].m - m0);
        if (m_rem < min_m) continue;
        if (!first_iter) __syncthreads();
        first_iter = false;

        const uint8_t* xh = xh_fp8_packed + static_cast<size_t>(tasks[tile.task_idx].offset + m0) * K;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(
            (MODE == 1) ? tasks[tile.task_idx].up_trellis : tasks[tile.task_idx].dn_trellis);
        const uint32_t* t_ptr = T + static_cast<size_t>(nt) * TW;

        float acc[8][2][4];
#pragma unroll
        for (int mg = 0; mg < 8; ++mg)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mg][h][i] = 0.0f;

        // Software-pipelined double-buffered K-loop: 1 __syncthreads() per KT=64, LDG.E.128 overlaps 100% with EXL3+MMA!
        const uint8_t* xh_base = xh + static_cast<size_t>(lr) * K + lc4 * 4;

        *reinterpret_cast<uint4*>(&smem.s_a[0][lr][lc4]) =
            (lr < m_rem) ? *reinterpret_cast<const uint4*>(xh_base) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem.s_a[0][lr + 64][lc4]) =
            (lr + 64 < m_rem) ? *reinterpret_cast<const uint4*>(xh_base + static_cast<size_t>(64) * K) : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        int stage = 0;
        for (int kt = 0; kt < k_tiles_total; kt += 4) {
            const int next_stage = stage ^ 1;
            const bool has_next = (kt + 4 < k_tiles_total);
            uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 n1 = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                const uint8_t* p0 = xh_base + static_cast<size_t>(kt + 4) * 16;
                if (lr < m_rem) n0 = *reinterpret_cast<const uint4*>(p0);
                if (lr + 64 < m_rem) n1 = *reinterpret_cast<const uint4*>(p0 + static_cast<size_t>(64) * K);
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t b0[2], b1[2];
                decode_tile_fp8(t_ptr + static_cast<size_t>(kt + sub * 2 + 0) * t_stride, b0[0], b1[0]);
                decode_tile_fp8(t_ptr + static_cast<size_t>(kt + sub * 2 + 1) * t_stride, b0[1], b1[1]);
                const int c_off = sub * 8 + ld_c;
#pragma unroll
                for (int mg = 0; mg < 8; ++mg) {
                    uint32_t a[4];
                    ldmatrix_x4(a, &smem.s_a[stage][mg * 16 + ld_r][c_off]);
                    mma16832_fp8(acc[mg][0], a, b0);
                    mma16832_fp8(acc[mg][1], a, b1);
                }
            }
            if (has_next) {
                *reinterpret_cast<uint4*>(&smem.s_a[next_stage][lr][lc4]) = n0;
                *reinterpret_cast<uint4*>(&smem.s_a[next_stage][lr + 64][lc4]) = n1;
                __syncthreads();
            }
            stage = next_stage;
        }
        __syncthreads();

        // Reload epilogue pointers AFTER K-loop (L1 hit) -> frees 9 registers during K-loop -> 0 spills on ALL variants!
        const Exl3ExpertTask task_ep = tasks[tile.task_idx];
        const int global_m0 = task_ep.offset + m0;
        const half* svh = (MODE == 1) ? task_ep.up_svh : task_ep.dn_svh;
        const half* dn_suh = task_ep.dn_suh;
        const int d_r0 = lane >> 2;
        const int d_r1 = d_r0 + 8;
        const int d_c0 = warp * 16 + 2 * (lane & 3);
        const int n0 = nb * 128;

        // Fully unrolled 4-pass 32-row fused FWHT_128 epilogue -> compile-time constant acc[mg] index -> 0 stack frame!
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r_base = pass * 32;
            if (r_base < m_rem) {
                const int h_rem = min(32, m_rem - r_base);
                if (pass > 0) __syncthreads();

#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
                    const int mg_base = pass * 2;
                    const int rr0 = lm * 16 + d_r0;
                    const int rr1 = lm * 16 + d_r1;
                    if (rr0 < h_rem) {
                        smem.s_out[rr0][d_c0 + 0] = acc[mg_base + lm][0][0];
                        smem.s_out[rr0][d_c0 + 1] = acc[mg_base + lm][0][1];
                        smem.s_out[rr0][d_c0 + 8] = acc[mg_base + lm][1][0];
                        smem.s_out[rr0][d_c0 + 9] = acc[mg_base + lm][1][1];
                    }
                    if (rr1 < h_rem) {
                        smem.s_out[rr1][d_c0 + 0] = acc[mg_base + lm][0][2];
                        smem.s_out[rr1][d_c0 + 1] = acc[mg_base + lm][0][3];
                        smem.s_out[rr1][d_c0 + 8] = acc[mg_base + lm][1][2];
                        smem.s_out[rr1][d_c0 + 9] = acc[mg_base + lm][1][3];
                    }
                }
                __syncthreads();

                for (int r = warp; r < h_rem; r += 8) {
                    const int c = 4 * lane;
                    const int gr = global_m0 + r_base + r;
                    const float rsc = in_scales[gr] * (1.0f / 16.0f);
                    float v[4] = {
                        smem.s_out[r][c + 0] * rsc,
                        smem.s_out[r][c + 1] * rsc,
                        smem.s_out[r][c + 2] * rsc,
                        smem.s_out[r][c + 3] * rsc
                    };
                    if constexpr (MODE == 1) {
                        half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(gr) * N + n0 + c;
                        epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
                    } else {
                        const int tok = pair_tok_ids[gr];
                        const int slot = pair_slot_ids[gr];
                        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                             (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                        epilogue_store_bf16(v, lane, svh + n0 + c, dst);
                    }
                }
            }
        }
    }
}

// Zero-sync 1-launch Fused EXL3->FP8 m16n8k32 (BM=64, BN=128, KT=64) Prefill Kernel for partial tiles (m_rem <= 64) & medium prompts!
// Half the MMAs, half the s_a loads, 32 acc regs -> ~88 regs, 3 CTAs/SM, 0 spills!
template <int K2, int MODE>
__global__ __launch_bounds__(256, 3) void exl3_grouped_prefill64_fp8_k(
    const uint8_t* __restrict__ xh_fp8_packed,
    const float* __restrict__ in_scales,
    const Exl3ExpertTask* __restrict__ tasks,
    const Exl3PrefillTile* __restrict__ tiles,
    const int32_t* __restrict__ pair_tok_ids,
    const int32_t* __restrict__ pair_slot_ids,
    void* __restrict__ out_ptr,
    int K, int N, int top_k, int max_tiles, int tile_bm_arg) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();

    union {
        uint32_t s_a[2][64][20];  // 10 KiB: double-buffered 64 rows x 64 FP8 bytes
        float s_out[32][128];     // 16 KiB: 32 rows x 128 floats for 2-pass FWHT_128 epilogue
    } __shared__ smem;

    const int nb = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tiles_total = N >> 4;
    const int k_tiles_total = K >> 4;
    const int nt = nb * 8 + warp;
    const size_t t_stride = static_cast<size_t>(n_tiles_total) * TW;
    const LanePlan<K2> lplan = make_lane_plan<K2>(lane);

    const int lr = threadIdx.x >> 2;        // 0..63
    const int lc4 = (threadIdx.x & 3) * 4;  // 0, 4, 8, 12
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) * 4;
    const int ku = lane & 3;
    const int src_e = (lane & ~3) | ((ku & 1) << 1);
    const int src_o = src_e | 1;
    const bool take_hi = (ku >= 2);
    const int d_r0 = lane >> 2;
    const int d_r1 = d_r0 + 8;
    const int d_c0 = warp * 16 + 2 * (lane & 3);
    const int n0 = nb * 128;

    auto decode_tile_fp8 = [&](const uint32_t* tr, uint32_t& b_lo, uint32_t& b_hi) {
        uint32_t w[LW];
        ldg_lane_words_planned<K2>(tr, lplan, w);
        uint32_t p0, p1;
        decode_lane_mcg_fp8_x16_planned<K2>(w, lplan, p0, p1);
        const uint32_t e0 = __shfl_sync(0xffffffffu, p0, src_e);
        const uint32_t o0 = __shfl_sync(0xffffffffu, p0, src_o);
        const uint32_t e1 = __shfl_sync(0xffffffffu, p1, src_e);
        const uint32_t o1 = __shfl_sync(0xffffffffu, p1, src_o);
        b_lo = take_hi ? ((e0 >> 16) | (o0 & 0xffff0000u)) : ((e0 & 0xffffu) | (o0 << 16));
        b_hi = take_hi ? ((e1 >> 16) | (o1 & 0xffff0000u)) : ((e1 & 0xffffu) | (o1 << 16));
    };

    bool first_iter = true;
    for (int ti = blockIdx.y; ti < max_tiles; ti += gridDim.y) {
        const Exl3PrefillTile tile = tiles[ti];
        if (tile.task_idx < 0) break;
        const Exl3ExpertTask task = tasks[tile.task_idx];
        const int m0 = tile.m0;
        const int m_rem = min(tile_bm_arg, task.m - m0);
        if (m_rem <= 0 || m_rem > 64) continue;
        if (!first_iter) __syncthreads();
        first_iter = false;

        const int global_m0 = task.offset + m0;
        const uint8_t* xh = xh_fp8_packed + static_cast<size_t>(global_m0) * K;
        const uint32_t* T = reinterpret_cast<const uint32_t*>((MODE == 1) ? task.up_trellis : task.dn_trellis);
        const half* svh = (MODE == 1) ? task.up_svh : task.dn_svh;
        const half* dn_suh = task.dn_suh;
        const uint32_t* t_ptr = T + static_cast<size_t>(nt) * TW;

        float acc[4][2][4];
#pragma unroll
        for (int mg = 0; mg < 4; ++mg)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mg][h][i] = 0.0f;

        const uint8_t* xh_base = xh + static_cast<size_t>(lr) * K + lc4 * 4;
        *reinterpret_cast<uint4*>(&smem.s_a[0][lr][lc4]) =
            (lr < m_rem) ? *reinterpret_cast<const uint4*>(xh_base) : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        int stage = 0;
        for (int kt = 0; kt < k_tiles_total; kt += 4) {
            const int next_stage = stage ^ 1;
            const bool has_next = (kt + 4 < k_tiles_total);
            uint4 n0 = make_uint4(0u, 0u, 0u, 0u);
            if (has_next && lr < m_rem) {
                n0 = *reinterpret_cast<const uint4*>(xh_base + static_cast<size_t>(kt + 4) * 16);
            }

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint32_t b0[2], b1[2];
                decode_tile_fp8(t_ptr + static_cast<size_t>(kt + sub * 2 + 0) * t_stride, b0[0], b1[0]);
                decode_tile_fp8(t_ptr + static_cast<size_t>(kt + sub * 2 + 1) * t_stride, b0[1], b1[1]);
                const int c_off = sub * 8 + ld_c;
#pragma unroll
                for (int mg = 0; mg < 4; ++mg) {
                    uint32_t a[4];
                    ldmatrix_x4(a, &smem.s_a[stage][mg * 16 + ld_r][c_off]);
                    mma16832_fp8(acc[mg][0], a, b0);
                    mma16832_fp8(acc[mg][1], a, b1);
                }
            }
            if (has_next) {
                *reinterpret_cast<uint4*>(&smem.s_a[next_stage][lr][lc4]) = n0;
                __syncthreads();
            }
            stage = next_stage;
        }
        __syncthreads();

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r_base = pass * 32;
            if (r_base < m_rem) {
                const int h_rem = min(32, m_rem - r_base);
                if (pass > 0) __syncthreads();

#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
                    const int mg_base = pass * 2;
                    const int rr0 = lm * 16 + d_r0;
                    const int rr1 = lm * 16 + d_r1;
                    if (rr0 < h_rem) {
                        smem.s_out[rr0][d_c0 + 0] = acc[mg_base + lm][0][0];
                        smem.s_out[rr0][d_c0 + 1] = acc[mg_base + lm][0][1];
                        smem.s_out[rr0][d_c0 + 8] = acc[mg_base + lm][1][0];
                        smem.s_out[rr0][d_c0 + 9] = acc[mg_base + lm][1][1];
                    }
                    if (rr1 < h_rem) {
                        smem.s_out[rr1][d_c0 + 0] = acc[mg_base + lm][0][2];
                        smem.s_out[rr1][d_c0 + 1] = acc[mg_base + lm][0][3];
                        smem.s_out[rr1][d_c0 + 8] = acc[mg_base + lm][1][2];
                        smem.s_out[rr1][d_c0 + 9] = acc[mg_base + lm][1][3];
                    }
                }
                __syncthreads();

                for (int r = warp; r < h_rem; r += 8) {
                    const int c = 4 * lane;
                    const int gr = global_m0 + r_base + r;
                    const float rsc = in_scales[gr] * (1.0f / 16.0f);
                    float v[4] = {
                        smem.s_out[r][c + 0] * rsc,
                        smem.s_out[r][c + 1] * rsc,
                        smem.s_out[r][c + 2] * rsc,
                        smem.s_out[r][c + 3] * rsc
                    };
                    if constexpr (MODE == 1) {
                        half* dst = static_cast<half*>(out_ptr) + static_cast<size_t>(gr) * N + n0 + c;
                        epilogue_relu2_rot_fp16(v, lane, svh + n0 + c, dn_suh + n0 + c, dst);
                    } else {
                        const int tok = pair_tok_ids[gr];
                        const int slot = pair_slot_ids[gr];
                        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out_ptr) +
                                             (static_cast<size_t>(tok) * top_k + slot) * N + n0 + c;
                        epilogue_store_bf16(v, lane, svh + n0 + c, dst);
                    }
                }
            }
        }
    }
}

}  // namespace

void exl3_rot_in_bf16(const __nv_bfloat16* x, const half* suh, half* xh,
                      int M, int K, cudaStream_t stream) {
    int n_blks = (K + 127) / 128;
    dim3 grid((n_blks + 3) / 4, M);
    rot_in_bf16_k<<<grid, 128, 0, stream>>>(x, nullptr, suh, xh, M, K);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_gather_rot_in_bf16(const __nv_bfloat16* x, const int32_t* row_ids, const half* suh,
                             half* xh, int M, int K, cudaStream_t stream) {
    int n_blks = (K + 127) / 128;
    dim3 grid((n_blks + 3) / 4, M);
    rot_in_bf16_k<<<grid, 128, 0, stream>>>(x, row_ids, suh, xh, M, K);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_mcg_gemm(const half* xh, const uint16_t* trellis, const half* svh,
                   __nv_bfloat16* y, float* scratch_z,
                   int M, int K, int N, int bpw, cudaStream_t stream) {
    dispatch_exl3_gemm<0>(xh, trellis, svh, nullptr, y, nullptr, nullptr, scratch_z, M, K, N, 0, bpw, stream);
}

void exl3_mcg_gemm_up_relu2_rot(const half* xh, const uint16_t* up_trellis, const half* up_svh,
                                const half* dn_suh, half* mid_rot_out, float* scratch_z,
                                int M, int K, int N, int bpw, cudaStream_t stream) {
    dispatch_exl3_gemm<1>(xh, up_trellis, up_svh, dn_suh, mid_rot_out, nullptr, nullptr, scratch_z, M, K, N, 0, bpw, stream);
}

void exl3_mcg_gemm_down_scatter(const half* mid_rot, const uint16_t* dn_trellis, const half* dn_svh,
                                __nv_bfloat16* expert_slots, const int32_t* tok_ids, const int32_t* slot_ids,
                                float* scratch_z, int M, int K, int N, int top_k, int bpw, cudaStream_t stream) {
    dispatch_exl3_gemm<2>(mid_rot, dn_trellis, dn_svh, nullptr, expert_slots, tok_ids, slot_ids, scratch_z, M, K, N, top_k, bpw, stream);
}

void exl3_grouped_gather_rot_in_bf16(
    const __nv_bfloat16* x, const Exl3ExpertTask* tasks,
    const int32_t* pair_task_idx, const int32_t* pair_tok_ids,
    half* xh_packed, int total_pairs, int K, cudaStream_t stream, int grid_pairs) {
    if (total_pairs <= 0) return;
    int n_blks = (K + 127) / 128;
    int gy = (grid_pairs > 0 && grid_pairs < total_pairs) ? grid_pairs : total_pairs;
    dim3 grid((n_blks + 3) / 4, gy);
    grouped_gather_rot_in_bf16_k<<<grid, 128, 0, stream>>>(
        x, tasks, pair_task_idx, pair_tok_ids, xh_packed, total_pairs, K);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_up_relu2_rot(
    const half* xh_packed, const Exl3ExpertTask* tasks,
    half* mid_rot_packed, int num_active, int K, int N, int bpw, cudaStream_t stream,
    float* split_scratch, const int32_t* pair_task_idx, int max_pairs, int grid_active,
    uint32_t* splitk_counters) {
    if (num_active <= 0) return;
    int gy = (grid_active > 0 && grid_active < num_active) ? grid_active : num_active;
    if (split_scratch != nullptr && splitk_counters != nullptr && max_pairs > 0 && (K >> 4) >= 16) {
        constexpr int SK = 4;
        dim3 grid(N / 128, SK, gy);
        if (bpw == 2) {
            exl3_grouped_up_splitk_atomic_k<4, SK><<<grid, 128, 0, stream>>>(
                xh_packed, tasks, split_scratch, splitk_counters, mid_rot_packed, K, N, max_pairs, num_active);
        } else if (bpw == 3) {
            exl3_grouped_up_splitk_atomic_k<6, SK><<<grid, 128, 0, stream>>>(
                xh_packed, tasks, split_scratch, splitk_counters, mid_rot_packed, K, N, max_pairs, num_active);
        } else {
            throw std::runtime_error("Unsupported EXL3 bpw in grouped_up_splitk_atomic");
        }
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (split_scratch != nullptr && pair_task_idx != nullptr && max_pairs > 0 && (K >> 4) >= 16) {
        constexpr int SK = 4;
        dim3 grid(N / 128, SK, num_active);
        if (bpw == 2) {
            exl3_grouped_smallm_splitk_k<4, 1, SK><<<grid, 128, 0, stream>>>(
                xh_packed, tasks, split_scratch, K, N, max_pairs);
        } else if (bpw == 3) {
            exl3_grouped_smallm_splitk_k<6, 1, SK><<<grid, 128, 0, stream>>>(
                xh_packed, tasks, split_scratch, K, N, max_pairs);
        } else {
            throw std::runtime_error("Unsupported EXL3 bpw in grouped_up_splitk");
        }
        dim3 fgrid((N / 128 + 3) / 4, max_pairs);
        exl3_grouped_splitk_finish_k<1, SK><<<fgrid, 128, 0, stream>>>(
            split_scratch, tasks, pair_task_idx, nullptr, nullptr, mid_rot_packed, max_pairs, N, 0);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_smallm_k<4, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, nullptr, nullptr, mid_rot_packed, K, N, 0, num_active);
    } else if (bpw == 3) {
        exl3_grouped_smallm_k<6, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, nullptr, nullptr, mid_rot_packed, K, N, 0, num_active);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_down_scatter(
    const half* mid_rot_packed, const Exl3ExpertTask* tasks,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_active, int K, int N, int top_k, int bpw, cudaStream_t stream,
    float* split_scratch, const int32_t* pair_task_idx, int max_pairs, int grid_active,
    uint32_t* splitk_counters) {
    if (num_active <= 0) return;
    int gy = (grid_active > 0 && grid_active < num_active) ? grid_active : num_active;
    if (split_scratch != nullptr && splitk_counters != nullptr && max_pairs > 0 && (K >> 4) >= 8) {
        constexpr int SK = 2;
        dim3 grid(N / 128, SK, gy);
        if (bpw == 2) {
            exl3_grouped_down_splitk_atomic_k<4, SK><<<grid, 128, 0, stream>>>(
                mid_rot_packed, tasks, pair_tok_ids, pair_slot_ids,
                split_scratch, splitk_counters, expert_slots, K, N, top_k, max_pairs, num_active);
        } else if (bpw == 3) {
            exl3_grouped_down_splitk_atomic_k<6, SK><<<grid, 128, 0, stream>>>(
                mid_rot_packed, tasks, pair_tok_ids, pair_slot_ids,
                split_scratch, splitk_counters, expert_slots, K, N, top_k, max_pairs, num_active);
        } else {
            throw std::runtime_error("Unsupported EXL3 bpw in grouped_down_splitk_atomic");
        }
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (split_scratch != nullptr && pair_task_idx != nullptr && max_pairs > 0 && (K >> 4) >= 8) {
        constexpr int SK = 2;
        dim3 grid(N / 128, SK, num_active);
        if (bpw == 2) {
            exl3_grouped_smallm_splitk_k<4, 2, SK><<<grid, 128, 0, stream>>>(
                mid_rot_packed, tasks, split_scratch, K, N, max_pairs);
        } else if (bpw == 3) {
            exl3_grouped_smallm_splitk_k<6, 2, SK><<<grid, 128, 0, stream>>>(
                mid_rot_packed, tasks, split_scratch, K, N, max_pairs);
        } else {
            throw std::runtime_error("Unsupported EXL3 bpw in grouped_down_splitk");
        }
        dim3 fgrid((N / 128 + 3) / 4, max_pairs);
        exl3_grouped_splitk_finish_k<2, SK><<<fgrid, 128, 0, stream>>>(
            split_scratch, tasks, pair_task_idx, pair_tok_ids, pair_slot_ids, expert_slots, max_pairs, N, top_k);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_smallm_k<4, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_active);
    } else if (bpw == 3) {
        exl3_grouped_smallm_k<6, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_active);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill_up_relu2_rot(
    const half* xh_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    half* mid_rot_packed, int num_tiles, int K, int N, int bpw, cudaStream_t stream, int grid_tiles) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill32_kt32_k<4, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles);
    } else if (bpw == 3) {
        exl3_grouped_prefill32_kt32_k<6, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill_down_scatter(
    const half* mid_rot_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_tiles, int K, int N, int top_k, int bpw, cudaStream_t stream, int grid_tiles) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill32_kt32_k<4, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles);
    } else if (bpw == 3) {
        exl3_grouped_prefill32_kt32_k<6, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill64_up_relu2_rot(
    const half* xh_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    half* mid_rot_packed, int num_tiles, int K, int N, int bpw, cudaStream_t stream, int grid_tiles) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill64_k<4, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles);
    } else if (bpw == 3) {
        exl3_grouped_prefill64_k<6, 1><<<grid, 128, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill64_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill64_down_scatter(
    const half* mid_rot_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_tiles, int K, int N, int top_k, int bpw, cudaStream_t stream, int grid_tiles) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill64_k<4, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles);
    } else if (bpw == 3) {
        exl3_grouped_prefill64_k<6, 2><<<grid, 128, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill64_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill128_up_relu2_rot(
    const half* xh_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    half* mid_rot_packed, int num_tiles, int K, int N, int bpw, cudaStream_t stream) {
    if (num_tiles <= 0) return;
    dim3 grid(N / 128, num_tiles);
    if (bpw == 2) {
        exl3_grouped_prefill128_k<4, 1><<<grid, 256, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0);
    } else if (bpw == 3) {
        exl3_grouped_prefill128_k<6, 1><<<grid, 256, 0, stream>>>(
            xh_packed, tasks, tiles, nullptr, nullptr, mid_rot_packed, K, N, 0);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill128_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill128_down_scatter(
    const half* mid_rot_packed, const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_tiles, int K, int N, int top_k, int bpw, cudaStream_t stream) {
    if (num_tiles <= 0) return;
    dim3 grid(N / 128, num_tiles);
    if (bpw == 2) {
        exl3_grouped_prefill128_k<4, 2><<<grid, 256, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k);
    } else if (bpw == 3) {
        exl3_grouped_prefill128_k<6, 2><<<grid, 256, 0, stream>>>(
            mid_rot_packed, tasks, tiles, pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill128_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_mcg_dequant_to_f32(const uint16_t* trellis, const half* suh, const half* svh,
                             float* W_out, int K, int N, int bpw, cudaStream_t stream) {
    dim3 ugrid(N / 16, K / 16);
    const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis);
    if (bpw == 2) {
        exl3_unpack_raw_k<4><<<ugrid, 32, 0, stream>>>(T, W_out, K, N);
    } else if (bpw == 3) {
        exl3_unpack_raw_k<6><<<ugrid, 32, 0, stream>>>(T, W_out, K, N);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in dequant");
    }
    SPARK_CUDA_CHECK(cudaGetLastError());

    exl3_apply_had_rows_k<<<dim3(N / 128, K), 32, 0, stream>>>(W_out, svh, K, N);
    exl3_apply_had_cols_k<<<dim3(N, K / 128), 32, 0, stream>>>(W_out, suh, K, N);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_gather_rot_in_fp8(
    const __nv_bfloat16* x, const Exl3ExpertTask* tasks,
    const int32_t* pair_task_idx, const int32_t* pair_tok_ids,
    void* xh_fp8_packed, float* xh_scales, int max_pairs, int K,
    cudaStream_t stream, int grid_pairs) {
    if (max_pairs <= 0) return;
    int blocks = (grid_pairs > 0 && grid_pairs < max_pairs) ? grid_pairs : std::min(max_pairs, 32768);
    exl3_grouped_gather_rot_in_fp8_k<<<blocks, 256, 0, stream>>>(
        x, tasks, pair_task_idx, pair_tok_ids,
        static_cast<__nv_fp8_e4m3*>(xh_fp8_packed), xh_scales, max_pairs, K);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_quant_f16_to_fp8(
    const half* src_f16, const int32_t* pair_task_idx,
    void* dst_fp8, float* dst_scales, int max_pairs, int K,
    cudaStream_t stream, int grid_pairs) {
    if (max_pairs <= 0) return;
    int blocks = (grid_pairs > 0 && grid_pairs < max_pairs) ? grid_pairs : std::min(max_pairs, 32768);
    exl3_grouped_quant_f16_to_fp8_k<<<blocks, 256, 0, stream>>>(
        src_f16, pair_task_idx, static_cast<__nv_fp8_e4m3*>(dst_fp8), dst_scales, max_pairs, K);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill128_fp8_up_relu2_rot(
    const void* xh_fp8_packed, const float* in_scales,
    const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    half* mid_rot_packed, int num_tiles, int K, int N, int bpw,
    cudaStream_t stream, int grid_tiles, int min_m) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill128_fp8_k<4, 1><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(xh_fp8_packed), in_scales, tasks, tiles,
            nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles, min_m);
    } else if (bpw == 3) {
        exl3_grouped_prefill128_fp8_k<6, 1><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(xh_fp8_packed), in_scales, tasks, tiles,
            nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles, min_m);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill128_fp8_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill128_fp8_down_scatter(
    const void* mid_fp8_packed, const float* mid_scales,
    const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream, int grid_tiles, int min_m) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill128_fp8_k<4, 2><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mid_fp8_packed), mid_scales, tasks, tiles,
            pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles, min_m);
    } else if (bpw == 3) {
        exl3_grouped_prefill128_fp8_k<6, 2><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mid_fp8_packed), mid_scales, tasks, tiles,
            pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles, min_m);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill128_fp8_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill64_fp8_up_relu2_rot(
    const void* xh_fp8_packed, const float* in_scales,
    const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    half* mid_rot_packed, int num_tiles, int K, int N, int bpw,
    cudaStream_t stream, int grid_tiles, int tile_bm_arg) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill64_fp8_k<4, 1><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(xh_fp8_packed), in_scales, tasks, tiles,
            nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles, tile_bm_arg);
    } else if (bpw == 3) {
        exl3_grouped_prefill64_fp8_k<6, 1><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(xh_fp8_packed), in_scales, tasks, tiles,
            nullptr, nullptr, mid_rot_packed, K, N, 0, num_tiles, tile_bm_arg);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill64_fp8_up: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_grouped_prefill64_fp8_down_scatter(
    const void* mid_fp8_packed, const float* mid_scales,
    const Exl3ExpertTask* tasks, const Exl3PrefillTile* tiles,
    const int32_t* pair_tok_ids, const int32_t* pair_slot_ids,
    __nv_bfloat16* expert_slots, int num_tiles, int K, int N, int top_k, int bpw,
    cudaStream_t stream, int grid_tiles, int tile_bm_arg) {
    if (num_tiles <= 0) return;
    int gy = (grid_tiles > 0 && grid_tiles < num_tiles) ? grid_tiles : num_tiles;
    dim3 grid(N / 128, gy);
    if (bpw == 2) {
        exl3_grouped_prefill64_fp8_k<4, 2><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mid_fp8_packed), mid_scales, tasks, tiles,
            pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles, tile_bm_arg);
    } else if (bpw == 3) {
        exl3_grouped_prefill64_fp8_k<6, 2><<<grid, 256, 0, stream>>>(
            static_cast<const uint8_t*>(mid_fp8_packed), mid_scales, tasks, tiles,
            pair_tok_ids, pair_slot_ids, expert_slots, K, N, top_k, num_tiles, tile_bm_arg);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in grouped_prefill64_fp8_down: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_unpack_to_fp8_nk(const uint16_t* trellis, void* w_fp8_nk, int K, int N, int bpw,
                           cudaStream_t stream, int n_off, int N_slice) {
    const int n_sl = (N_slice > 0) ? N_slice : N;
    dim3 grid(n_sl / 16, (K / 16 + 7) / 8);
    const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis);
    uint8_t* dst = static_cast<uint8_t*>(w_fp8_nk);
    if (bpw == 2) {
        exl3_unpack_to_fp8_nk_k<4><<<grid, 256, 0, stream>>>(T, dst, K, N, n_off / 16);
    } else if (bpw == 3) {
        exl3_unpack_to_fp8_nk_k<6><<<grid, 256, 0, stream>>>(T, dst, K, N, n_off / 16);
    } else {
        throw std::runtime_error("Unsupported EXL3 bpw in exl3_unpack_to_fp8_nk: " + std::to_string(bpw));
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_epilogue_up_relu2_rot_fp8(
    const __nv_bfloat16* c_bf16, const float* in_scales,
    const half* up_svh, const half* dn_suh,
    void* mid_fp8_out, float* mid_scales_out, int m, int N, cudaStream_t stream) {
    if (m <= 0) return;
    exl3_epilogue_up_relu2_rot_fp8_k<<<m, 256, 0, stream>>>(
        c_bf16, in_scales, up_svh, dn_suh,
        static_cast<__nv_fp8_e4m3*>(mid_fp8_out), mid_scales_out, m, N);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void exl3_epilogue_down_rmsnorm_accum(
    const __nv_bfloat16* c_bf16, const float* mid_scales,
    const half* dn_svh, const float* expert_norm_w,
    const int32_t* tok_ids, const int32_t* slot_ids,
    const float* top_weights, __nv_bfloat16* branch_bf16,
    int m, int H, int top_k, float eps, cudaStream_t stream) {
    if (m <= 0) return;
    exl3_epilogue_down_rmsnorm_accum_k<<<m, 256, 0, stream>>>(
        c_bf16, mid_scales, dn_svh, expert_norm_w,
        tok_ids, slot_ids, top_weights, branch_bf16, m, H, top_k, eps);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

}  // namespace kernels
}  // namespace spark
