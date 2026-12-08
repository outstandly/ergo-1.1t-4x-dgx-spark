#include "spark/dspark.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <algorithm>

namespace spark {
namespace kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void capture_tap_k(const float* __restrict__ res, __nv_bfloat16* __restrict__ taps,
                              int num_tokens, int hidden, int tap_idx, int num_taps) {
    int tok = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (tok >= num_tokens || col >= hidden) return;
    taps[(static_cast<size_t>(tok) * num_taps + tap_idx) * hidden + col] =
        __float2bfloat16_rn(res[static_cast<size_t>(tok) * hidden + col]);
}

__global__ void slice_cols_bf16_k(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                  int num_tokens, int total_cols, int col_start, int col_count) {
    int tok = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    if (tok >= num_tokens || col >= col_count) return;
    dst[static_cast<size_t>(tok) * col_count + col] =
        src[static_cast<size_t>(tok) * total_cols + col_start + col];
}

__device__ __forceinline__ float dspark_block_max_256(float v, float* s_red, int warp, int lane) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float m = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    __syncthreads();
    return m;
}

__global__ __launch_bounds__(256) void dspark_rmsnorm_k(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int hidden, float eps,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_fp8_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) {
        if (out_fp8 != nullptr) {
            uint32_t* fdst = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * hidden);
            const int vec4_n = hidden >> 2;
            for (int vi = tid; vi < vec4_n; vi += 256) fdst[vi] = 0u;
            if (tid == 0) out_fp8_scale[row] = 0.0f;
        }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    __nv_bfloat16* hr = h + static_cast<size_t>(row) * hidden;
    const __nv_bfloat16* dr = delta ? (delta + static_cast<size_t>(row) * hidden) : nullptr;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * hidden;

    // Fast register-resident path for hidden == 8192 (4 uint4s = 32 floats/thread -> 1 DRAM pass + fused FP8!)
    if (hidden == 8192) {
        uint4* hvec = reinterpret_cast<uint4*>(hr);
        const uint4* dvec = dr ? reinterpret_cast<const uint4*>(dr) : nullptr;
        const uint4* wvec = reinterpret_cast<const uint4*>(w);
        uint4* ovec = reinterpret_cast<uint4*>(orow);
        float4 r_lo[4], r_hi[4];
        float sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int vi = tid + c * 256;
            uint4 hu = hvec[vi];
            float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
            float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
            float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
            float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
            if (dvec) {
                uint4 du = dvec[vi];
                float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
                float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.z));
                float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.w));
                __nv_bfloat162 b0 = __floats2bfloat162_rn(h0.x + d0.x, h0.y + d0.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(h1.x + d1.x, h1.y + d1.y);
                __nv_bfloat162 b2 = __floats2bfloat162_rn(h2.x + d2.x, h2.y + d2.y);
                __nv_bfloat162 b3 = __floats2bfloat162_rn(h3.x + d3.x, h3.y + d3.y);
                hvec[vi] = {*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                            *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3)};
                h0 = __bfloat1622float2(b0); h1 = __bfloat1622float2(b1);
                h2 = __bfloat1622float2(b2); h3 = __bfloat1622float2(b3);
            }
            r_lo[c] = make_float4(h0.x, h0.y, h1.x, h1.y);
            r_hi[c] = make_float4(h2.x, h2.y, h3.x, h3.y);
            sq += h0.x * h0.x + h0.y * h0.y + h1.x * h1.x + h1.y * h1.y +
                  h2.x * h2.x + h2.y * h2.y + h3.x * h3.x + h3.y * h3.y;
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum(t);
            if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 8192.0f) + eps);
        }
        __syncthreads();
        const float inv = s_red[0];

        float amax = 1e-12f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int vi = tid + c * 256;
            uint4 wu = __ldg(wvec + vi);
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(r_lo[c].x * inv * w0.x, r_lo[c].y * inv * w0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(r_lo[c].z * inv * w1.x, r_lo[c].w * inv * w1.y);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(r_hi[c].x * inv * w2.x, r_hi[c].y * inv * w2.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(r_hi[c].z * inv * w3.x, r_hi[c].w * inv * w3.y);
            ovec[vi] = {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
                        *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
            if (out_fp8 != nullptr) {
                float2 f0 = __bfloat1622float2(o0), f1 = __bfloat1622float2(o1);
                float2 f2 = __bfloat1622float2(o2), f3 = __bfloat1622float2(o3);
                r_lo[c] = make_float4(f0.x, f0.y, f1.x, f1.y);
                r_hi[c] = make_float4(f2.x, f2.y, f3.x, f3.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
        }
        if (out_fp8 != nullptr) {
            const float blk_max = fmaxf(dspark_block_max_256(amax, s_red, warp, lane), 1e-12f);
            const float inv_q = 448.0f / blk_max;
            if (tid == 0) out_fp8_scale[row] = blk_max * (1.0f / 448.0f);
            uint2* fdst2 = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * 8192);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int vi = tid + c * 256;
                __nv_fp8x4_e4m3 q0(make_float4(r_lo[c].x * inv_q, r_lo[c].y * inv_q, r_lo[c].z * inv_q, r_lo[c].w * inv_q));
                __nv_fp8x4_e4m3 q1(make_float4(r_hi[c].x * inv_q, r_hi[c].y * inv_q, r_hi[c].z * inv_q, r_hi[c].w * inv_q));
                fdst2[vi] = {*reinterpret_cast<const uint32_t*>(&q0), *reinterpret_cast<const uint32_t*>(&q1)};
            }
        }
        return;
    }

    float sq = 0.0f;
    if ((hidden & 7) == 0) {
        const int vec_n = hidden >> 3;
        uint4* hvec = reinterpret_cast<uint4*>(hr);
        const uint4* dvec = dr ? reinterpret_cast<const uint4*>(dr) : nullptr;
        for (int vi = tid; vi < vec_n; vi += 256) {
            uint4 hu = hvec[vi];
            float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
            float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
            float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
            float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
            if (dvec) {
                uint4 du = dvec[vi];
                float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
                float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
                float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.z));
                float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.w));
                h0.x += d0.x; h0.y += d0.y; h1.x += d1.x; h1.y += d1.y;
                h2.x += d2.x; h2.y += d2.y; h3.x += d3.x; h3.y += d3.y;
                __nv_bfloat162 b0 = __floats2bfloat162_rn(h0.x, h0.y);
                __nv_bfloat162 b1 = __floats2bfloat162_rn(h1.x, h1.y);
                __nv_bfloat162 b2 = __floats2bfloat162_rn(h2.x, h2.y);
                __nv_bfloat162 b3 = __floats2bfloat162_rn(h3.x, h3.y);
                hu = {*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
                      *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3)};
                hvec[vi] = hu;
                h0 = __bfloat1622float2(b0); h1 = __bfloat1622float2(b1);
                h2 = __bfloat1622float2(b2); h3 = __bfloat1622float2(b3);
            }
            sq += h0.x * h0.x + h0.y * h0.y + h1.x * h1.x + h1.y * h1.y +
                  h2.x * h2.x + h2.y * h2.y + h3.x * h3.x + h3.y * h3.y;
        }
    } else {
        for (int i = tid; i < hidden; i += 256) {
            float v = __bfloat162float(hr[i]);
            if (dr) {
                v += __bfloat162float(dr[i]);
                hr[i] = __float2bfloat16_rn(v);
            }
            sq += v * v;
        }
    }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    float inv = s_red[0];

    if ((hidden & 7) == 0) {
        const int vec_n = hidden >> 3;
        const uint4* hvec = reinterpret_cast<const uint4*>(hr);
        const uint4* wvec = reinterpret_cast<const uint4*>(w);
        uint4* ovec = reinterpret_cast<uint4*>(orow);
        for (int vi = tid; vi < vec_n; vi += 256) {
            uint4 hu = hvec[vi];
            uint4 wu = __ldg(wvec + vi);
            float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
            float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
            float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
            float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
            float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(h0.x * inv * w0.x, h0.y * inv * w0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(h1.x * inv * w1.x, h1.y * inv * w1.y);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(h2.x * inv * w2.x, h2.y * inv * w2.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(h3.x * inv * w3.x, h3.y * inv * w3.y);
            ovec[vi] = {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
                        *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        }
    } else {
        for (int i = tid; i < hidden; i += 256) {
            float v = __bfloat162float(hr[i]) * inv * __bfloat162float(__ldg(w + i));
            orow[i] = __float2bfloat16_rn(v);
        }
    }
}

__global__ void f32_to_bf16_k(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * 256;
    for (; i < count; i += step) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void add_bf16_k(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ d, size_t count) {
    if ((count & 7ull) == 0) {
        const size_t vec_n = count >> 3;
        uint4* hv = reinterpret_cast<uint4*>(h);
        const uint4* dv = reinterpret_cast<const uint4*>(d);
        size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
        size_t step = static_cast<size_t>(gridDim.x) * 256;
        for (; i < vec_n; i += step) {
            uint4 hu = hv[i], du = dv[i];
            float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.x));
            float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.y));
            float2 h2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.z));
            float2 h3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hu.w));
            float2 d0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.x));
            float2 d1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.y));
            float2 d2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.z));
            float2 d3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&du.w));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(h0.x + d0.x, h0.y + d0.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(h1.x + d1.x, h1.y + d1.y);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(h2.x + d2.x, h2.y + d2.y);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(h3.x + d3.x, h3.y + d3.y);
            hv[i] = {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
                     *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        }
        return;
    }
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * 256;
    for (; i < count; i += step) {
        h[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + __bfloat162float(d[i]));
    }
}

__global__ void swiglu_packed_bf16_k(const __nv_bfloat16* __restrict__ gate_up,
                                     __nv_bfloat16* __restrict__ out,
                                     int rows, int inter) {
    int r = blockIdx.y;
    if (r >= rows) return;
    if ((inter & 7) == 0) {
        int vi = blockIdx.x * 256 + threadIdx.x;
        if (vi >= (inter >> 3)) return;
        const __nv_bfloat16* row = gate_up + static_cast<size_t>(r) * (2 * inter);
        uint4 gu = *reinterpret_cast<const uint4*>(row + (vi << 3));
        uint4 uu = *reinterpret_cast<const uint4*>(row + inter + (vi << 3));
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.z));
        float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.w));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
        float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.z));
        float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.w));
        auto s = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
        __nv_bfloat162 o0 = __floats2bfloat162_rn(s(g0.x, u0.x), s(g0.y, u0.y));
        __nv_bfloat162 o1 = __floats2bfloat162_rn(s(g1.x, u1.x), s(g1.y, u1.y));
        __nv_bfloat162 o2 = __floats2bfloat162_rn(s(g2.x, u2.x), s(g2.y, u2.y));
        __nv_bfloat162 o3 = __floats2bfloat162_rn(s(g3.x, u3.x), s(g3.y, u3.y));
        *reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * inter + (vi << 3)) = {
            *reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
            *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        return;
    }
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= inter) return;
    const __nv_bfloat16* row = gate_up + static_cast<size_t>(r) * (2 * inter);
    float gv = __bfloat162float(row[i]);
    float uv = __bfloat162float(row[inter + i]);
    float silu = gv / (1.0f + expf(-gv));
    out[static_cast<size_t>(r) * inter + i] = __float2bfloat16_rn(silu * uv);
}

// Pinned 4,096-token BOS attention-sink + system-prompt + tool-schema prefix inside 128K DSpark KV ring:
// Positions [0 .. 4095] live permanently in slots [0 .. 4095]; positions >= 4096 wrap inside [4096 .. ring_cap-1]!
constexpr int DSPARK_SINK_CAP = 4096;

__device__ __forceinline__ int dspark_ring_slot(int pos, int ring_cap) {
    if (ring_cap <= DSPARK_SINK_CAP * 2 || pos < DSPARK_SINK_CAP) return pos % ring_cap;
    return DSPARK_SINK_CAP + ((pos - DSPARK_SINK_CAP) % (ring_cap - DSPARK_SINK_CAP));
}

__device__ __forceinline__ void dspark_rope_sincos(int pos, int pair_idx, float rope_theta, float& s_out, float& c_out) {
    const float inv_f = __expf(-__logf(rope_theta) * (static_cast<float>(2 * pair_idx) * (1.0f / 128.0f)));
    const double turns = static_cast<double>(pos) * static_cast<double>(inv_f) * 0.15915494309189533577;
    const float angle = static_cast<float>((turns - floor(turns)) * 6.2831853071795864769);
    __sincosf(angle, &s_out, &c_out);
}

// Qwen3-style QK RMSNorm + split-half FP64-reduced RoPE (i, i+64) + KV store from fused packed QKV or KV buffer!
//   is_ctx=true : packed_in is [rows, 2*Hkv*128] ([K, V])
//   is_ctx=false: packed_in is [rows, (Hq + 2*Hkv)*128] ([Q, K, V])
// Grid: (is_ctx ? 2*Hkv : Hq + 2*Hkv, rows), Block: 32 threads
__global__ __launch_bounds__(32) void dspark_qk_rope_store_k(
    const __nv_bfloat16* __restrict__ packed_in,
    __nv_bfloat16* __restrict__ q_out,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int num_q_heads, int num_kv_heads, int head_dim,
    int base_pos, int ring_cap, bool is_ctx, float eps, float rope_theta,
    int custom_row_stride) {
    const int idx = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = base_pos + row;

    const int q_dim = num_q_heads * 128;
    const int kv_dim = num_kv_heads * 128;
    const int row_stride = (custom_row_stride > 0) ? custom_row_stride : (is_ctx ? (2 * kv_dim) : (q_dim + 2 * kv_dim));
    const __nv_bfloat16* rptr = packed_in + static_cast<size_t>(row) * row_stride;

    if (!is_ctx && idx < num_q_heads) {
        const __nv_bfloat16* qin = rptr + idx * 128;
        __nv_bfloat16* qv = q_out + (static_cast<size_t>(row) * num_q_heads + idx) * 128;
        float x0 = __bfloat162float(qin[lane]);
        float x1 = __bfloat162float(qin[lane + 32]);
        float x2 = __bfloat162float(qin[lane + 64]);
        float x3 = __bfloat162float(qin[lane + 96]);
        float sq = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        float inv = rsqrtf(sq / 128.0f + eps);
        x0 *= inv * __bfloat162float(q_norm[lane]);
        x1 *= inv * __bfloat162float(q_norm[lane + 32]);
        x2 *= inv * __bfloat162float(q_norm[lane + 64]);
        x3 *= inv * __bfloat162float(q_norm[lane + 96]);

        float s0, c0, s1, c1;
        dspark_rope_sincos(pos, lane, rope_theta, s0, c0);
        dspark_rope_sincos(pos, lane + 32, rope_theta, s1, c1);
        qv[lane]      = __float2bfloat16_rn(x0 * c0 - x2 * s0);
        qv[lane + 32] = __float2bfloat16_rn(x1 * c1 - x3 * s1);
        qv[lane + 64] = __float2bfloat16_rn(x2 * c0 + x0 * s0);
        qv[lane + 96] = __float2bfloat16_rn(x3 * c1 + x1 * s1);
        return;
    }

    const int kv_idx = is_ctx ? idx : (idx - num_q_heads);
    const int dst_slot = is_ctx ? dspark_ring_slot(pos, ring_cap) : row;
    const int dst_cap = is_ctx ? ring_cap : gridDim.y;
    const __nv_bfloat16* kv_base = is_ctx ? rptr : (rptr + q_dim);

    if (kv_idx < num_kv_heads) {
        const __nv_bfloat16* src = kv_base + kv_idx * 128;
        __nv_bfloat16* dst = k_dst + (static_cast<size_t>(kv_idx) * dst_cap + dst_slot) * 128;
        float x0 = __bfloat162float(src[lane]);
        float x1 = __bfloat162float(src[lane + 32]);
        float x2 = __bfloat162float(src[lane + 64]);
        float x3 = __bfloat162float(src[lane + 96]);
        float sq = warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        float inv = rsqrtf(sq / 128.0f + eps);
        x0 *= inv * __bfloat162float(k_norm[lane]);
        x1 *= inv * __bfloat162float(k_norm[lane + 32]);
        x2 *= inv * __bfloat162float(k_norm[lane + 64]);
        x3 *= inv * __bfloat162float(k_norm[lane + 96]);

        float s0, c0, s1, c1;
        dspark_rope_sincos(pos, lane, rope_theta, s0, c0);
        dspark_rope_sincos(pos, lane + 32, rope_theta, s1, c1);
        dst[lane]      = __float2bfloat16_rn(x0 * c0 - x2 * s0);
        dst[lane + 32] = __float2bfloat16_rn(x1 * c1 - x3 * s1);
        dst[lane + 64] = __float2bfloat16_rn(x2 * c0 + x0 * s0);
        dst[lane + 96] = __float2bfloat16_rn(x3 * c1 + x1 * s1);
    } else {
        const int vh = kv_idx - num_kv_heads;
        const __nv_bfloat16* src = kv_base + kv_dim + vh * 128;
        __nv_bfloat16* dst = v_dst + (static_cast<size_t>(vh) * dst_cap + dst_slot) * 128;
        *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<const uint2*>(src + lane * 4);
    }
}

// Shared-KV 8-row Causal DSpark Block + Context Attention (8x less KV DRAM traffic!):
// Grid: (num_q_heads), Block: 256 threads (8 warps = ALL B=8 block rows sharing ONE K/V SMEM load!)
// For long contexts (>= 1024), splits context across num_splits blocks -> saturates all 48 SMs!
constexpr int DSPARK_BC = 32;

__global__ __launch_bounds__(256) void dspark_block_attn_shared_k(
    const __nv_bfloat16* __restrict__ q_block,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_block,
    const __nv_bfloat16* __restrict__ v_block,
    __nv_bfloat16* __restrict__ out,
    int B, int num_q_heads, int num_kv_heads,
    int ctx_begin, int ctx_end, int ring_cap, float scale) {
    const int qh = blockIdx.x;
    const int warp = threadIdx.x >> 5;  // 0..7
    const int row = blockIdx.y * 8 + warp;
    const int lane = threadIdx.x & 31;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const bool row_ok = (row < B);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    size_t q_off = 0;
    if (row_ok) {
        q_off = (static_cast<size_t>(row) * num_q_heads + qh) * 128 + lane * 4;
        const uint2 qu = *reinterpret_cast<const uint2*>(q_block + q_off);
        const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
        const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
        q0 = qa.x * scale; q1 = qa.y * scale; q2 = qb.x * scale; q3 = qb.y * scale;
    }

    const __nv_bfloat16* kc = k_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    const __nv_bfloat16* vc = v_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    const __nv_bfloat16* kb = k_block + static_cast<size_t>(kvh) * B * 128;
    const __nv_bfloat16* vb = v_block + static_cast<size_t>(kvh) * B * 128;

    __shared__ __nv_bfloat16 s_k[DSPARK_BC][128];
    __shared__ __nv_bfloat16 s_v[DSPARK_BC][128];

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // 1. Context KV tokens tiled in shared memory (loaded ONCE for ALL 8 block rows -> 8x less DRAM!)
    for (int tile_p = ctx_begin; tile_p < ctx_end; tile_p += DSPARK_BC) {
        const int tlen = min(DSPARK_BC, ctx_end - tile_p);
        for (int r = warp; r < tlen; r += 8) {
            int slot = (tile_p + r) % ring_cap;
            const size_t kv_off = static_cast<size_t>(slot) * 128 + lane * 4;
            *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = *reinterpret_cast<const uint2*>(kc + kv_off);
            *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = *reinterpret_cast<const uint2*>(vc + kv_off);
        }
        __syncthreads();
        if (row_ok) {
            for (int r = 0; r < tlen; ++r) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                float sc = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y);
                float m_new = fmaxf(m, sc);
                float alpha = expf(m - m_new);
                float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                o0 = o0 * alpha + beta * va.x;
                o1 = o1 * alpha + beta * va.y;
                o2 = o2 * alpha + beta * vb2.x;
                o3 = o3 * alpha + beta * vb2.y;
            }
        }
        __syncthreads();
    }

    // 2. Causal block KV tokens (b <= row, B <= DSPARK_BC == 32)
    for (int r = warp; r < B; r += 8) {
        *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = *reinterpret_cast<const uint2*>(kb + static_cast<size_t>(r) * 128 + lane * 4);
        *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = *reinterpret_cast<const uint2*>(vb + static_cast<size_t>(r) * 128 + lane * 4);
    }
    __syncthreads();

    if (row_ok) {
        for (int b = 0; b <= row; ++b) {
            const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[b][lane * 4]);
            const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
            const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
            float sc = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y);
            float m_new = fmaxf(m, sc);
            float alpha = expf(m - m_new);
            float beta = expf(sc - m_new);
            l = l * alpha + beta;
            m = m_new;
            const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[b][lane * 4]);
            const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
            const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
            o0 = o0 * alpha + beta * va.x;
            o1 = o1 * alpha + beta * va.y;
            o2 = o2 * alpha + beta * vb2.x;
            o3 = o3 * alpha + beta * vb2.y;
        }
        float inv_l = (l > 0.0f) ? __fdiv_rn(1.0f, l) : 0.0f;
        __nv_bfloat162 oa = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
        __nv_bfloat162 ob = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
        uint2 ou{*reinterpret_cast<const uint32_t*>(&oa), *reinterpret_cast<const uint32_t*>(&ob)};
        *reinterpret_cast<uint2*>(out + q_off) = ou;
    }
}

// Split-KV Shared-KV DSpark Attention for long contexts (>= 1024):
// Grid: (num_splits, num_q_heads), Block: 256 threads (8 warps = ALL 8 block rows!)
__global__ __launch_bounds__(256) void dspark_block_attn_split_k(
    const __nv_bfloat16* __restrict__ q_block,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_block,
    const __nv_bfloat16* __restrict__ v_block,
    float* __restrict__ scratch,  // [num_q_heads, B, num_splits, 130]
    int B, int num_q_heads, int num_kv_heads,
    int ctx_begin, int ctx_end, int ring_cap, int num_splits, float scale) {
    const int sp = blockIdx.x;
    const int qh = blockIdx.y;
    const int row = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kvh = qh / (num_q_heads / num_kv_heads);
    const bool row_ok = (row < B);

    const int ctx_len = ctx_end - ctx_begin;
    const int per_sp = (ctx_len + num_splits - 1) / num_splits;
    const int p_begin = ctx_begin + sp * per_sp;
    const int p_end = min(ctx_end, p_begin + per_sp);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (row_ok) {
        const size_t q_off = (static_cast<size_t>(row) * num_q_heads + qh) * 128 + lane * 4;
        const uint2 qu = *reinterpret_cast<const uint2*>(q_block + q_off);
        const float2 qa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.x));
        const float2 qb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qu.y));
        q0 = qa.x * scale; q1 = qa.y * scale; q2 = qb.x * scale; q3 = qb.y * scale;
    }

    const __nv_bfloat16* kc = k_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    const __nv_bfloat16* vc = v_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    __shared__ __nv_bfloat16 s_k[DSPARK_BC][128];
    __shared__ __nv_bfloat16 s_v[DSPARK_BC][128];

    float m = -3.402823466e+38f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int tile_p = p_begin; tile_p < p_end; tile_p += DSPARK_BC) {
        const int tlen = min(DSPARK_BC, p_end - tile_p);
        for (int r = row; r < tlen; r += 8) {
            int slot = (tile_p + r) % ring_cap;
            const size_t kv_off = static_cast<size_t>(slot) * 128 + lane * 4;
            *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = *reinterpret_cast<const uint2*>(kc + kv_off);
            *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = *reinterpret_cast<const uint2*>(vc + kv_off);
        }
        __syncthreads();
        if (row_ok) {
            for (int r = 0; r < tlen; ++r) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[r][lane * 4]);
                const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                float sc = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y);
                float m_new = fmaxf(m, sc);
                float alpha = expf(m - m_new);
                float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[r][lane * 4]);
                const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                o0 = o0 * alpha + beta * va.x;
                o1 = o1 * alpha + beta * va.y;
                o2 = o2 * alpha + beta * vb2.x;
                o3 = o3 * alpha + beta * vb2.y;
            }
        }
        __syncthreads();
    }

    // Last split also folds in the causal block tokens (b <= row)!
    if (sp == num_splits - 1) {
        const __nv_bfloat16* kb = k_block + static_cast<size_t>(kvh) * B * 128;
        const __nv_bfloat16* vb = v_block + static_cast<size_t>(kvh) * B * 128;
        if (row_ok) {
            *reinterpret_cast<uint2*>(&s_k[row][lane * 4]) = *reinterpret_cast<const uint2*>(kb + static_cast<size_t>(row) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&s_v[row][lane * 4]) = *reinterpret_cast<const uint2*>(vb + static_cast<size_t>(row) * 128 + lane * 4);
        }
        __syncthreads();
        if (row_ok) {
            for (int b = 0; b <= row; ++b) {
                const uint2 ku = *reinterpret_cast<const uint2*>(&s_k[b][lane * 4]);
                const float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.x));
                const float2 kb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ku.y));
                float sc = warp_sum(q0 * ka.x + q1 * ka.y + q2 * kb2.x + q3 * kb2.y);
                float m_new = fmaxf(m, sc);
                float alpha = expf(m - m_new);
                float beta = expf(sc - m_new);
                l = l * alpha + beta;
                m = m_new;
                const uint2 vu = *reinterpret_cast<const uint2*>(&s_v[b][lane * 4]);
                const float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.x));
                const float2 vb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vu.y));
                o0 = o0 * alpha + beta * va.x;
                o1 = o1 * alpha + beta * va.y;
                o2 = o2 * alpha + beta * vb2.x;
                o3 = o3 * alpha + beta * vb2.y;
            }
        }
    }

    if (row_ok) {
        float* dst = scratch + ((static_cast<size_t>(qh) * B + row) * num_splits + sp) * 130;
        dst[lane * 4 + 0] = o0; dst[lane * 4 + 1] = o1;
        dst[lane * 4 + 2] = o2; dst[lane * 4 + 3] = o3;
        if (lane == 0) { dst[128] = m; dst[129] = l; }
    }
}

__device__ __forceinline__ void dspark_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float dspark_warp_max_4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float dspark_warp_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// Tensor Core m16n8k16 GQA 8:1 + 8-row Shared-KV Split DSpark Attention (ctx >= 512, B <= 8):
// Grid: (num_splits, num_kv_heads), Block: 128 threads (4 warps x 2 block rows x 8 GQA heads = 64 queries!)
template <int NW>
__global__ __launch_bounds__(NW * 32) void dspark_block_attn_gqa8_split_k(
    const __nv_bfloat16* __restrict__ q_block,
    const __nv_bfloat16* __restrict__ k_ctx,
    const __nv_bfloat16* __restrict__ v_ctx,
    const __nv_bfloat16* __restrict__ k_block,
    const __nv_bfloat16* __restrict__ v_block,
    float* __restrict__ scratch,  // [num_q_heads, B, num_splits, 130]
    int B, int num_q_heads,
    int ctx_begin, int ctx_end, int ring_cap, int num_splits, float scale) {
    const int sp = blockIdx.x;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..NW-1 -> block row pair (2*warp, 2*warp+1)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;            // 0..7 -> GQA head offset!
    const int t = lane & 3;             // 0..3
    const int qh = kvh * 8 + g;

    const int sink_len = (ring_cap > DSPARK_SINK_CAP * 2 && ctx_begin > DSPARK_SINK_CAP) ? DSPARK_SINK_CAP : 0;
    const int ctx_len = sink_len + (ctx_end - ctx_begin);
    const int per_sp = (ctx_len + num_splits - 1) / num_splits;
    const int idx_begin = sp * per_sp;
    const int idx_end = min(ctx_len, idx_begin + per_sp);
    const int num_ctx_tiles = (idx_end > idx_begin) ? ((idx_end - idx_begin + DSPARK_BC - 1) / DSPARK_BC) : 0;
    const int total_tiles = num_ctx_tiles + ((sp == num_splits - 1) ? 1 : 0);

    const int r0_row = warp * 2;
    const int r1_row = r0_row + 1;
    const bool r0_ok = (r0_row < B);
    const bool r1_ok = (r1_row < B);

    uint32_t q_frag[8][4];
    const uint32_t* q_row0 = r0_ok ? reinterpret_cast<const uint32_t*>(q_block + (static_cast<size_t>(r0_row) * num_q_heads + qh) * 128) : nullptr;
    const uint32_t* q_row1 = r1_ok ? reinterpret_cast<const uint32_t*>(q_block + (static_cast<size_t>(r1_row) * num_q_heads + qh) * 128) : nullptr;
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

    const __nv_bfloat16* kc = k_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    const __nv_bfloat16* vc = v_ctx + static_cast<size_t>(kvh) * ring_cap * 128;
    const __nv_bfloat16* kb = k_block + static_cast<size_t>(kvh) * B * 128;
    const __nv_bfloat16* vb = v_block + static_cast<size_t>(kvh) * B * 128;
    __shared__ __nv_bfloat16 s_k[DSPARK_BC][136];
    __shared__ __nv_bfloat16 s_v[DSPARK_BC][136];

    for (int ti = 0; ti < total_tiles; ++ti) {
        const bool is_blk = (ti == num_ctx_tiles);
        const int tile_idx = idx_begin + ti * DSPARK_BC;
        const int tlen = is_blk ? B : min(DSPARK_BC, idx_end - tile_idx);

        for (int r = warp; r < DSPARK_BC; r += NW) {
            if (r < tlen) {
                if (is_blk) {
                    const size_t kv_off = static_cast<size_t>(r) * 128 + lane * 4;
                    *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = *reinterpret_cast<const uint2*>(kb + kv_off);
                    *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = *reinterpret_cast<const uint2*>(vb + kv_off);
                } else {
                    const int logical_idx = tile_idx + r;
                    const int pos = (logical_idx < sink_len) ? logical_idx : (ctx_begin + (logical_idx - sink_len));
                    const int slot = dspark_ring_slot(pos, ring_cap);
                    const size_t kv_off = static_cast<size_t>(slot) * 128 + lane * 4;
                    *reinterpret_cast<uint2*>(&s_k[r][lane * 4]) = *reinterpret_cast<const uint2*>(kc + kv_off);
                    *reinterpret_cast<uint2*>(&s_v[r][lane * 4]) = *reinterpret_cast<const uint2*>(vc + kv_off);
                }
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
                    dspark_mma_bf16_m16n8k16(S[nb], q_frag[ks], b);
                }
            }

            float row_m0 = -3.402823466e+38f;
            float row_m1 = -3.402823466e+38f;
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + 2 * t;
                int c1 = c0 + 1;
                bool ok00 = (c0 < tlen) && (!is_blk || c0 <= r0_row);
                bool ok01 = (c1 < tlen) && (!is_blk || c1 <= r0_row);
                bool ok10 = r1_ok && (c0 < tlen) && (!is_blk || c0 <= r1_row);
                bool ok11 = r1_ok && (c1 < tlen) && (!is_blk || c1 <= r1_row);

                S[nb][0] = ok00 ? (S[nb][0] * scale) : -3.402823466e+38f;
                S[nb][1] = ok01 ? (S[nb][1] * scale) : -3.402823466e+38f;
                S[nb][2] = ok10 ? (S[nb][2] * scale) : -3.402823466e+38f;
                S[nb][3] = ok11 ? (S[nb][3] * scale) : -3.402823466e+38f;

                row_m0 = fmaxf(row_m0, fmaxf(S[nb][0], S[nb][1]));
                row_m1 = fmaxf(row_m1, fmaxf(S[nb][2], S[nb][3]));
            }
            row_m0 = dspark_warp_max_4(row_m0);
            row_m1 = dspark_warp_max_4(row_m1);

            float m0_new = fmaxf(m0, row_m0);
            float m1_new = fmaxf(m1, row_m1);
            float alpha0 = (m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc_o[j][0] *= alpha0; acc_o[j][1] *= alpha0;
                acc_o[j][2] *= alpha1; acc_o[j][3] *= alpha1;
            }
            l0 *= alpha0; l1 *= alpha1;
            m0 = m0_new;  m1 = m1_new;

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

                __nv_bfloat162 b00 = __floats2bfloat162_rn(e00, e01);
                __nv_bfloat162 b10 = __floats2bfloat162_rn(e10, e11);
                __nv_bfloat162 b01 = __floats2bfloat162_rn(e02, e03);
                __nv_bfloat162 b11 = __floats2bfloat162_rn(e12, e13);
                p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&b00);
                p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&b10);
                p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&b01);
                p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&b11);
            }
            l0 += dspark_warp_sum_4(sum0);
            l1 += dspark_warp_sum_4(sum1);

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
                    dspark_mma_bf16_m16n8k16(acc_o[j], p_frag[ks], b);
                }
            }
        }
        __syncthreads();
    }

    if (r0_ok) {
        float* dst0 = scratch + ((static_cast<size_t>(qh) * B + r0_row) * num_splits + sp) * 130;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst0 + j * 8 + 2 * t) = make_float2(acc_o[j][0], acc_o[j][1]);
        }
        if (t == 0) { dst0[128] = m0; dst0[129] = l0; }
    }
    if (r1_ok) {
        float* dst1 = scratch + ((static_cast<size_t>(qh) * B + r1_row) * num_splits + sp) * 130;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float2*>(dst1 + j * 8 + 2 * t) = make_float2(acc_o[j][2], acc_o[j][3]);
        }
        if (t == 0) { dst1[128] = m1; dst1[129] = l1; }
    }
}

__global__ __launch_bounds__(32) void dspark_block_attn_combine_k(
    const float* __restrict__ scratch, __nv_bfloat16* __restrict__ out,
    int B, int num_q_heads, int num_splits) {
    const int qh = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    const float* base = scratch + (static_cast<size_t>(qh) * B + row) * num_splits * 130;
    float gm = -3.402823466e+38f;
    for (int sp = 0; sp < num_splits; ++sp) {
        if (base[sp * 130 + 129] > 0.0f) gm = fmaxf(gm, base[sp * 130 + 128]);
    }
    float gl = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = base[sp * 130 + 129];
        if (l <= 0.0f) continue;
        float sc = expf(base[sp * 130 + 128] - gm);
        gl += l * sc;
        o0 += base[sp * 130 + lane * 4 + 0] * sc;
        o1 += base[sp * 130 + lane * 4 + 1] * sc;
        o2 += base[sp * 130 + lane * 4 + 2] * sc;
        o3 += base[sp * 130 + lane * 4 + 3] * sc;
    }
    float inv_l = (gl > 0.0f) ? __fdiv_rn(1.0f, gl) : 0.0f;
    __nv_bfloat162 oa = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    __nv_bfloat162 ob = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    uint2 ou{*reinterpret_cast<const uint32_t*>(&oa), *reinterpret_cast<const uint32_t*>(&ob)};
    *reinterpret_cast<uint2*>(out + (static_cast<size_t>(row) * num_q_heads + qh) * 128 + lane * 4) = ou;
}

// VanillaMarkov step argmax over local vocab shard:
//   score[v] = base_logits[v] + dot(markov_w2[v, 0..R-1], markov_w1[prev_token, 0..R-1])
__global__ __launch_bounds__(256) void markov_argmax_stage1_k(
    const float* __restrict__ base_logits,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2,
    int32_t prev_token, int vocab_count, int markov_rank,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_w1[256];
    const int tid = threadIdx.x;
    if (tid < markov_rank) {
        s_w1[tid] = __bfloat162float(markov_w1[static_cast<size_t>(prev_token) * markov_rank + tid]);
    }
    __syncthreads();

    // Vectorized 128-bit (uint4 = 8 BF16) warp dot over markov_rank == 256 (full 273 GB/s bandwidth!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_start = blockIdx.x * 64 + warp;
    const int v_end = min(vocab_count, (static_cast<int>(blockIdx.x) + 1) * 64);

    // Preload this lane's 8 w1 floats into registers once for all 8 vocab rows!
    const int r0 = lane * 8;
    float rw1[8];
    if (markov_rank == 256) {
#pragma unroll
        for (int j = 0; j < 8; ++j) rw1[j] = s_w1[r0 + j];
    }

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int v = v_start; v < v_end; v += 8) {
        const __nv_bfloat16* w2 = markov_w2 + static_cast<size_t>(v) * markov_rank;
        float dot = 0.0f;
        if (markov_rank == 256) {
            const uint4 u = *reinterpret_cast<const uint4*>(w2 + r0);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            dot = f0.x * rw1[0] + f0.y * rw1[1] + f1.x * rw1[2] + f1.y * rw1[3] +
                  f2.x * rw1[4] + f2.y * rw1[5] + f3.x * rw1[6] + f3.y * rw1[7];
        } else {
            for (int r = lane; r < markov_rank; r += 32) {
                dot += __bfloat162float(w2[r]) * s_w1[r];
            }
        }
        dot = warp_sum(dot);
        float sc = base_logits[v] + dot;
        if (sc > best_v) {
            best_v = sc;
            best_i = v;
        }
    }

    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? s_bi[lane] : 0;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            blk_val[blockIdx.x] = v;
            blk_idx[blockIdx.x] = idx;
        }
    }
}

// L2-resident FP8 (E4M3 + per-row F32 scale, 16.8 MB vs 33.6 MB BF16!) VanillaMarkov step argmax:
__global__ __launch_bounds__(256) void markov_argmax_stage1_fp8_k(
    const float* __restrict__ base_logits,
    const __nv_bfloat16* __restrict__ markov_w1,
    const uint8_t* __restrict__ markov_w2_fp8,
    const float* __restrict__ markov_w2_scale,
    int32_t prev_token, int vocab_count, int markov_rank,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_w1[256];
    const int tid = threadIdx.x;
    if (tid < markov_rank) {
        s_w1[tid] = __bfloat162float(markov_w1[static_cast<size_t>(prev_token) * markov_rank + tid]);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_start = blockIdx.x * 64 + warp;
    const int v_end = min(vocab_count, (static_cast<int>(blockIdx.x) + 1) * 64);

    const int r0 = lane * 8;
    float rw1[8];
    if (markov_rank == 256) {
#pragma unroll
        for (int j = 0; j < 8; ++j) rw1[j] = s_w1[r0 + j];
    }

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int v = v_start; v < v_end; v += 8) {
        const uint8_t* w2 = markov_w2_fp8 + static_cast<size_t>(v) * markov_rank;
        float dot = 0.0f;
        if (markov_rank == 256) {
            const uint2 u = *reinterpret_cast<const uint2*>(w2 + r0);
            const float4 f0 = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(&u.x));
            const float4 f1 = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(&u.y));
            dot = f0.x * rw1[0] + f0.y * rw1[1] + f0.z * rw1[2] + f0.w * rw1[3] +
                  f1.x * rw1[4] + f1.y * rw1[5] + f1.z * rw1[6] + f1.w * rw1[7];
        } else {
            for (int r = lane; r < markov_rank; r += 32) {
                __nv_fp8_e4m3 q;
                *reinterpret_cast<uint8_t*>(&q) = w2[r];
                dot += static_cast<float>(q) * s_w1[r];
            }
        }
        dot = warp_sum(dot) * __ldg(markov_w2_scale + v);
        float sc = base_logits[v] + dot;
        if (sc > best_v) {
            best_v = sc;
            best_i = v;
        }
    }

    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? s_bi[lane] : 0;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            blk_val[blockIdx.x] = v;
            blk_idx[blockIdx.x] = idx;
        }
    }
}

__global__ __launch_bounds__(256) void markov_argmax_stage2_k(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int num_blks, int vocab_offset, float* __restrict__ out_val, int32_t* __restrict__ out_idx,
    const __nv_bfloat16* __restrict__ markov_w1, int32_t prev_token, int markov_rank,
    const float* __restrict__ base_conf_ptr, const __nv_bfloat16* __restrict__ conf_w_markov,
    float* __restrict__ out_step_conf) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < num_blks; i += 256) {
        float v = blk_val[i];
        int32_t idx = blk_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    float c_acc = 0.0f;
    if (out_step_conf && base_conf_ptr && conf_w_markov && markov_w1) {
        const __nv_bfloat16* w1 = markov_w1 + static_cast<size_t>(prev_token) * markov_rank;
        for (int r = tid; r < markov_rank; r += 256) {
            c_acc += __bfloat162float(w1[r]) * __bfloat162float(conf_w_markov[r]);
        }
        c_acc = warp_sum(c_acc);
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ float sc[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; sc[warp] = c_acc; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            out_val[0] = v;
            out_idx[0] = idx + vocab_offset;
        }
    } else if (warp == 1 && out_step_conf && base_conf_ptr) {
        float t = (lane < 8) ? sc[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) {
            out_step_conf[0] = 1.0f / (1.0f + expf(-(base_conf_ptr[0] + t)));
        }
    }
}

__device__ __forceinline__ void insert_top3_desc(float (&tv)[3], int32_t (&ti)[3], float v, int32_t idx) {
    if (v <= tv[2]) return;
    if (v > tv[0]) {
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = tv[0]; ti[1] = ti[0];
        tv[0] = v;     ti[0] = idx;
    } else if (v > tv[1]) {
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = v;     ti[1] = idx;
    } else {
        tv[2] = v;     ti[2] = idx;
    }
}

// Single-pass Multi-Beam (1..4 beams) Top-3 VanillaMarkov Stage 1:
// Reads 16.8 MB L2-resident markov_w2_fp8 ONCE per depth across ALL active beams simultaneously!
template <bool USE_FP8>
__global__ __launch_bounds__(256) void markov_top3_batch_stage1_k(
    const float* __restrict__ base_logits,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ markov_w2_bf16,
    const uint8_t* __restrict__ markov_w2_fp8,
    const float* __restrict__ markov_w2_scale,
    const int32_t* __restrict__ prev_tokens,
    int num_beams, int vocab_count, int markov_rank, int num_blks,
    float* __restrict__ blk_tv, int32_t* __restrict__ blk_ti) {
    __shared__ float s_w1[4][256];
    const int tid = threadIdx.x;
    if (tid < markov_rank) {
        for (int b = 0; b < num_beams; ++b) {
            s_w1[b][tid] = __bfloat162float(markov_w1[static_cast<size_t>(prev_tokens[b]) * markov_rank + tid]);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_start = blockIdx.x * 64 + warp;
    const int v_end = min(vocab_count, (static_cast<int>(blockIdx.x) + 1) * 64);
    const int r0 = lane * 8;

    float tv[4][3];
    int32_t ti[4][3];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            tv[b][k] = -3.402823466e+38f;
            ti[b][k] = -1;
        }
    }

    for (int v = v_start; v < v_end; v += 8) {
        const float base = base_logits[v];
        float fw[8];
        float w_scale = 1.0f;
        if constexpr (USE_FP8) {
            const uint8_t* w2 = markov_w2_fp8 + static_cast<size_t>(v) * markov_rank;
            const uint2 u = *reinterpret_cast<const uint2*>(w2 + r0);
            const float4 f0 = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(&u.x));
            const float4 f1 = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(&u.y));
            fw[0] = f0.x; fw[1] = f0.y; fw[2] = f0.z; fw[3] = f0.w;
            fw[4] = f1.x; fw[5] = f1.y; fw[6] = f1.z; fw[7] = f1.w;
            w_scale = __ldg(markov_w2_scale + v);
        } else {
            const __nv_bfloat16* w2 = markov_w2_bf16 + static_cast<size_t>(v) * markov_rank;
            const uint4 u = *reinterpret_cast<const uint4*>(w2 + r0);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            fw[0] = f0.x; fw[1] = f0.y; fw[2] = f1.x; fw[3] = f1.y;
            fw[4] = f2.x; fw[5] = f2.y; fw[6] = f3.x; fw[7] = f3.y;
        }

        for (int b = 0; b < num_beams; ++b) {
            const float* w1p = &s_w1[b][r0];
            float dot = fw[0] * w1p[0] + fw[1] * w1p[1] + fw[2] * w1p[2] + fw[3] * w1p[3] +
                        fw[4] * w1p[4] + fw[5] * w1p[5] + fw[6] * w1p[6] + fw[7] * w1p[7];
            float sc = base + warp_sum(dot) * w_scale;
            if (lane == 0) {
                insert_top3_desc(tv[b], ti[b], sc, v);
            }
        }
    }

    __shared__ float s_tv[4][24];
    __shared__ int32_t s_ti[4][24];
    if (lane == 0) {
        for (int b = 0; b < num_beams; ++b) {
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                s_tv[b][warp * 3 + k] = tv[b][k];
                s_ti[b][warp * 3 + k] = ti[b][k];
            }
        }
    }
    __syncthreads();

    if (warp < num_beams) {
        const int b = warp;
        float v = (lane < 24) ? s_tv[b][lane] : -3.402823466e+38f;
        int32_t idx = (lane < 24) ? s_ti[b][lane] : -1;
        const size_t out_off = (static_cast<size_t>(b) * num_blks + blockIdx.x) * 3;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float wv = v;
            int32_t wi = idx;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                blk_tv[out_off + k] = wv;
                blk_ti[out_off + k] = wi;
            }
            if (wi >= 0 && idx == wi) {
                v = -3.402823466e+38f;
                idx = -1;
            }
        }
    }
}

__global__ __launch_bounds__(256) void markov_top3_batch_stage2_k(
    const float* __restrict__ blk_tv, const int32_t* __restrict__ blk_ti,
    int num_blks, int vocab_offset,
    const __nv_bfloat16* __restrict__ markov_w1, const int32_t* __restrict__ prev_tokens, int markov_rank,
    const float* __restrict__ base_conf_ptr, const __nv_bfloat16* __restrict__ conf_w_markov,
    float* __restrict__ out_summaries) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int total_items = num_blks * 3;
    const float* src_v = blk_tv + static_cast<size_t>(b) * total_items;
    const int32_t* src_i = blk_ti + static_cast<size_t>(b) * total_items;

    float tv[3] = {-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f};
    int32_t ti[3] = {-1, -1, -1};
    for (int i = tid; i < total_items; i += 256) {
        int32_t idx = src_i[i];
        if (idx >= 0) {
            insert_top3_desc(tv, ti, src_v[i], idx);
        }
    }

    __shared__ float s_wv[24];
    __shared__ int32_t s_wi[24];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        float wv = tv[0];
        int32_t wi = ti[0];
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            s_wv[warp * 3 + k] = wv;
            s_wi[warp * 3 + k] = wi;
        }
        if (wi >= 0 && ti[0] == wi) {
            tv[0] = tv[1]; ti[0] = ti[1];
            tv[1] = tv[2]; ti[1] = ti[2];
            tv[2] = -3.402823466e+38f; ti[2] = -1;
        }
    }

    float c_acc = 0.0f;
    if (base_conf_ptr && conf_w_markov && markov_w1) {
        const __nv_bfloat16* w1 = markov_w1 + static_cast<size_t>(prev_tokens[b]) * markov_rank;
        for (int r = tid; r < markov_rank; r += 256) {
            c_acc += __bfloat162float(w1[r]) * __bfloat162float(conf_w_markov[r]);
        }
        c_acc = warp_sum(c_acc);
    }
    __shared__ float s_c[8];
    if (lane == 0) s_c[warp] = c_acc;
    __syncthreads();

    float* dst = out_summaries + b * MARKOV_BEAM_SUMMARY_FLOATS;
    if (warp == 0) {
        float v = (lane < 24) ? s_wv[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 24) ? s_wi[lane] : -1;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float wv = v;
            int32_t wi = idx;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                if (ov > wv || (ov == wv && oi >= 0 && (wi < 0 || oi < wi))) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0) {
                dst[2 * k + 0] = wv;
                int32_t gidx = (wi >= 0) ? (wi + vocab_offset) : -1;
                *reinterpret_cast<int32_t*>(&dst[2 * k + 1]) = gidx;
            }
            if (wi >= 0 && idx == wi) {
                v = -3.402823466e+38f;
                idx = -1;
            }
        }
    } else if (warp == 1) {
        float step_p = 1.0f;
        if (base_conf_ptr && conf_w_markov && markov_w1) {
            float t = (lane < 8) ? s_c[lane] : 0.0f;
            t = warp_sum(t);
            step_p = 1.0f / (1.0f + expf(-(base_conf_ptr[0] + t)));
        }
        if (lane == 0) dst[6] = step_p;
    }
}

__global__ __launch_bounds__(256) void dspark_conf_base_k(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ conf_w,
    float* __restrict__ out_base,
    int hidden, float bias) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];
    const __nv_bfloat16* hr = h + static_cast<size_t>(row) * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        acc += __bfloat162float(hr[i]) * __bfloat162float(conf_w[i]);
    }
    acc = warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) out_base[row] = t + bias;
    }
}

// DSpark confidence head: sigmoid(dot(w[:H], h[row]) + dot(w[H:], markov_w1[prev_toks[row]]) + bias)
__global__ __launch_bounds__(256) void dspark_confidence_k(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ conf_w,
    const __nv_bfloat16* __restrict__ markov_w1,
    const int32_t* __restrict__ prev_toks,
    float* __restrict__ out_conf,
    int hidden, int markov_rank, float bias) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const __nv_bfloat16* hr = h + static_cast<size_t>(row) * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += 256) {
        acc += __bfloat162float(hr[i]) * __bfloat162float(conf_w[i]);
    }
    if (markov_w1 && markov_rank > 0) {
        const __nv_bfloat16* w1 = markov_w1 + static_cast<size_t>(prev_toks[row]) * markov_rank;
        for (int r = tid; r < markov_rank; r += 256) {
            acc += __bfloat162float(w1[r]) * __bfloat162float(conf_w[hidden + r]);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) {
            out_conf[row] = 1.0f / (1.0f + expf(-(t + bias)));
        }
    }
}

}  // namespace

void dspark_capture_tap(const float* residual_f32, __nv_bfloat16* taps_bf16,
                        int num_tokens, int hidden, int tap_idx, int num_taps, cudaStream_t stream) {
    dim3 grid((hidden + 255) / 256, num_tokens);
    capture_tap_k<<<grid, 256, 0, stream>>>(residual_f32, taps_bf16, num_tokens, hidden, tap_idx, num_taps);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_slice_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                            int num_tokens, int total_cols, int col_start, int col_count,
                            cudaStream_t stream) {
    dim3 grid((col_count + 255) / 256, num_tokens);
    slice_cols_bf16_k<<<grid, 256, 0, stream>>>(src, dst, num_tokens, total_cols, col_start, col_count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_rmsnorm_bf16(__nv_bfloat16* h, const __nv_bfloat16* delta,
                         const __nv_bfloat16* weight_bf16, __nv_bfloat16* out,
                         int rows, int hidden, float eps, cudaStream_t stream,
                         void* out_fp8, float* out_fp8_scale, int fp8_padded_rows) {
    const int grid = (out_fp8 != nullptr && fp8_padded_rows > rows) ? fp8_padded_rows : rows;
    dspark_rmsnorm_k<<<grid, 256, 0, stream>>>(
        h, delta, weight_bf16, out, rows, hidden, eps,
        static_cast<__nv_fp8_e4m3*>(out_fp8), out_fp8_scale);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t count, cudaStream_t stream) {
    int blocks = static_cast<int>(std::min<size_t>((count + 255) / 256, 4096));
    f32_to_bf16_k<<<blocks, 256, 0, stream>>>(src, dst, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* delta, size_t count, cudaStream_t stream) {
    size_t items = ((count & 7ull) == 0) ? (count >> 3) : count;
    int blocks = static_cast<int>(std::max<size_t>(1, std::min<size_t>((items + 255) / 256, 4096)));
    add_bf16_k<<<blocks, 256, 0, stream>>>(h, delta, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_swiglu_packed_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                               int rows, int inter, cudaStream_t stream) {
    int items = ((inter & 7) == 0) ? (inter >> 3) : inter;
    dim3 grid((items + 255) / 256, rows);
    swiglu_packed_bf16_k<<<grid, 256, 0, stream>>>(gate_up, out, rows, inter);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_qk_rope_store(const __nv_bfloat16* packed_in, __nv_bfloat16* q_out,
                          const __nv_bfloat16* q_norm_bf16, const __nv_bfloat16* k_norm_bf16,
                          __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                          int rows, int num_q_heads, int num_kv_heads, int head_dim,
                          int base_pos, int ring_cap, bool is_ctx, float eps, float rope_theta,
                          cudaStream_t stream, int custom_row_stride) {
    int gx = is_ctx ? (2 * num_kv_heads) : (num_q_heads + 2 * num_kv_heads);
    dim3 grid(gx, rows);
    dspark_qk_rope_store_k<<<grid, 32, 0, stream>>>(
        packed_in, q_out, q_norm_bf16, k_norm_bf16, k_dst, v_dst,
        num_q_heads, num_kv_heads, head_dim, base_pos, ring_cap, is_ctx, eps, rope_theta,
        custom_row_stride);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_block_attention_bf16(const __nv_bfloat16* q_block, const __nv_bfloat16* k_ctx,
                                 const __nv_bfloat16* v_ctx, const __nv_bfloat16* k_block,
                                 const __nv_bfloat16* v_block, __nv_bfloat16* out,
                                 int B, int num_q_heads, int num_kv_heads,
                                 int ctx_begin, int ctx_end, int ring_cap, float scale,
                                 cudaStream_t stream) {
    const int ctx_len = ctx_end - ctx_begin;
    if (ctx_len >= 512) {
        static DeviceBuffer s_scratch;
        if (B <= 16 && num_q_heads == num_kv_heads * 8) {
            int num_splits = std::min(64, (ctx_len + 255) / 256);
            size_t need = static_cast<size_t>(num_q_heads) * B * num_splits * 130 * sizeof(float);
            if (s_scratch.bytes() < need) s_scratch.alloc(need);
            dim3 sgrid(num_splits, num_kv_heads);
            if (B <= 8) {
                dspark_block_attn_gqa8_split_k<4><<<sgrid, 128, 0, stream>>>(
                    q_block, k_ctx, v_ctx, k_block, v_block, s_scratch.as<float>(),
                    B, num_q_heads, ctx_begin, ctx_end, ring_cap, num_splits, scale);
            } else {
                dspark_block_attn_gqa8_split_k<8><<<sgrid, 256, 0, stream>>>(
                    q_block, k_ctx, v_ctx, k_block, v_block, s_scratch.as<float>(),
                    B, num_q_heads, ctx_begin, ctx_end, ring_cap, num_splits, scale);
            }
            SPARK_CUDA_CHECK(cudaGetLastError());
            dim3 cgrid(num_q_heads, B);
            dspark_block_attn_combine_k<<<cgrid, 32, 0, stream>>>(
                s_scratch.as<float>(), out, B, num_q_heads, num_splits);
            SPARK_CUDA_CHECK(cudaGetLastError());
            return;
        }
        int num_splits = std::min(16, (ctx_len + 255) / 256);
        size_t need = static_cast<size_t>(num_q_heads) * B * num_splits * 130 * sizeof(float);
        if (s_scratch.bytes() < need) s_scratch.alloc(need);
        dim3 sgrid(num_splits, num_q_heads);
        dspark_block_attn_split_k<<<sgrid, 256, 0, stream>>>(
            q_block, k_ctx, v_ctx, k_block, v_block, s_scratch.as<float>(),
            B, num_q_heads, num_kv_heads, ctx_begin, ctx_end, ring_cap, num_splits, scale);
        SPARK_CUDA_CHECK(cudaGetLastError());
        dim3 cgrid(num_q_heads, B);
        dspark_block_attn_combine_k<<<cgrid, 32, 0, stream>>>(
            s_scratch.as<float>(), out, B, num_q_heads, num_splits);
        SPARK_CUDA_CHECK(cudaGetLastError());
        return;
    }
    dim3 sh_grid(num_q_heads, (B + 7) / 8);
    dspark_block_attn_shared_k<<<sh_grid, 256, 0, stream>>>(
        q_block, k_ctx, v_ctx, k_block, v_block, out,
        B, num_q_heads, num_kv_heads, ctx_begin, ctx_end, ring_cap, scale);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_markov_argmax(const float* base_logits, const __nv_bfloat16* markov_w1,
                          const __nv_bfloat16* markov_w2, int32_t prev_token,
                          int vocab_count, int vocab_offset, int markov_rank,
                          float* out_val, int32_t* out_idx, cudaStream_t stream,
                          const float* base_conf_ptr,
                          const __nv_bfloat16* conf_w_markov,
                          float* out_step_conf) {
    static DeviceBuffer s_bv, s_bi;
    int num_blks = (vocab_count + 63) / 64;
    if (s_bv.bytes() < static_cast<size_t>(num_blks) * sizeof(float)) {
        s_bv.alloc(static_cast<size_t>(num_blks) * sizeof(float));
        s_bi.alloc(static_cast<size_t>(num_blks) * sizeof(int32_t));
    }
    markov_argmax_stage1_k<<<num_blks, 256, 0, stream>>>(
        base_logits, markov_w1, markov_w2, prev_token, vocab_count, markov_rank,
        s_bv.as<float>(), s_bi.as<int32_t>());
    markov_argmax_stage2_k<<<1, 256, 0, stream>>>(
        s_bv.as<float>(), s_bi.as<int32_t>(), num_blks, vocab_offset, out_val, out_idx,
        markov_w1, prev_token, markov_rank, base_conf_ptr, conf_w_markov, out_step_conf);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_markov_argmax_fp8(const float* base_logits, const __nv_bfloat16* markov_w1,
                              const void* markov_w2_fp8, const float* markov_w2_scale,
                              int32_t prev_token, int vocab_count, int vocab_offset, int markov_rank,
                              float* out_val, int32_t* out_idx, cudaStream_t stream,
                              const float* base_conf_ptr,
                              const __nv_bfloat16* conf_w_markov,
                              float* out_step_conf) {
    static DeviceBuffer s_bv, s_bi;
    int num_blks = (vocab_count + 63) / 64;
    if (s_bv.bytes() < static_cast<size_t>(num_blks) * sizeof(float)) {
        s_bv.alloc(static_cast<size_t>(num_blks) * sizeof(float));
        s_bi.alloc(static_cast<size_t>(num_blks) * sizeof(int32_t));
    }
    markov_argmax_stage1_fp8_k<<<num_blks, 256, 0, stream>>>(
        base_logits, markov_w1, static_cast<const uint8_t*>(markov_w2_fp8), markov_w2_scale,
        prev_token, vocab_count, markov_rank, s_bv.as<float>(), s_bi.as<int32_t>());
    markov_argmax_stage2_k<<<1, 256, 0, stream>>>(
        s_bv.as<float>(), s_bi.as<int32_t>(), num_blks, vocab_offset, out_val, out_idx,
        markov_w1, prev_token, markov_rank, base_conf_ptr, conf_w_markov, out_step_conf);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_markov_top3_batch(
    const float* base_logits, const __nv_bfloat16* markov_w1,
    const __nv_bfloat16* markov_w2, const void* markov_w2_fp8, const float* markov_w2_scale,
    const int32_t* prev_tokens, int num_beams,
    int vocab_count, int vocab_offset, int markov_rank,
    float* out_beam_summaries, cudaStream_t stream,
    const float* base_conf_ptr, const __nv_bfloat16* conf_w_markov) {
    if (num_beams <= 0) return;
    static DeviceBuffer s_tv, s_ti;
    const int num_blks = (vocab_count + 63) / 64;
    const size_t need = static_cast<size_t>(4) * num_blks * 3;
    if (s_tv.bytes() < need * sizeof(float)) {
        s_tv.alloc(need * sizeof(float));
        s_ti.alloc(need * sizeof(int32_t));
    }
    if (markov_w2_fp8 != nullptr) {
        markov_top3_batch_stage1_k<true><<<num_blks, 256, 0, stream>>>(
            base_logits, markov_w1, nullptr, static_cast<const uint8_t*>(markov_w2_fp8), markov_w2_scale,
            prev_tokens, num_beams, vocab_count, markov_rank, num_blks,
            s_tv.as<float>(), s_ti.as<int32_t>());
    } else {
        markov_top3_batch_stage1_k<false><<<num_blks, 256, 0, stream>>>(
            base_logits, markov_w1, markov_w2, nullptr, nullptr,
            prev_tokens, num_beams, vocab_count, markov_rank, num_blks,
            s_tv.as<float>(), s_ti.as<int32_t>());
    }
    markov_top3_batch_stage2_k<<<num_beams, 256, 0, stream>>>(
        s_tv.as<float>(), s_ti.as<int32_t>(), num_blks, vocab_offset,
        markov_w1, prev_tokens, markov_rank, base_conf_ptr, conf_w_markov,
        out_beam_summaries);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_conf_base(const __nv_bfloat16* normed_h, const __nv_bfloat16* conf_w,
                      float* out_base_conf, int rows, int hidden, float bias, cudaStream_t stream) {
    dspark_conf_base_k<<<rows, 256, 0, stream>>>(normed_h, conf_w, out_base_conf, hidden, bias);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void dspark_confidence_head(const __nv_bfloat16* normed_h, const __nv_bfloat16* conf_w,
                            const __nv_bfloat16* markov_w1, const int32_t* prev_toks,
                            float* out_conf, int rows, int hidden, int markov_rank,
                            float bias, cudaStream_t stream) {
    dspark_confidence_k<<<rows, 256, 0, stream>>>(
        normed_h, conf_w, markov_w1, prev_toks, out_conf, hidden, markov_rank, bias);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

}  // namespace kernels
}  // namespace spark
