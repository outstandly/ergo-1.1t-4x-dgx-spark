#include "spark/kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <algorithm>

namespace spark {
namespace kernels {
namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 b) {
    return __bfloat162float(b);
}

__device__ __forceinline__ float round_bf16_f32(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* s_red, int warp, int lane) {
    v = warp_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_max_256(float v, float* s_red, int warp, int lane) {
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

// Numerically stable Ergo spherical residual gate:
//   alpha = sigmoid(s) = 1 / (1 + exp(-s))
//   beta  = sqrt(1 - alpha^2)  [computed stably for large s via exp(-s)]
__device__ __forceinline__ void spherical_coeffs(float s, float& alpha, float& beta) {
    float ems = expf(-s);
    alpha = __fdiv_rn(1.0f, 1.0f + ems);
    if (s < 1.0f) {
        float rem = 1.0f - alpha * alpha;
        beta = __fsqrt_rn(rem > 0.0f ? rem : 0.0f);
    } else {
        beta = alpha * __fsqrt_rn(2.0f * ems + ems * ems);
    }
}

__global__ void embedding_lookup_k(const int32_t* __restrict__ token_ids,
                                   const void* __restrict__ table,
                                   bool is_f32,
                                   float* __restrict__ out,
                                   int num_tokens, int hidden_size,
                                   int vocab_start, int vocab_count) {
    int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int tid = token_ids[tok];
    int local_id = tid - vocab_start;
    bool owned = (local_id >= 0 && local_id < vocab_count);
    float* dst = out + static_cast<size_t>(tok) * hidden_size;

    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        if (!owned) {
            dst[i] = 0.0f;
        } else if (is_f32) {
            dst[i] = reinterpret_cast<const float*>(table)[static_cast<size_t>(local_id) * hidden_size + i];
        } else {
            dst[i] = bf16_to_f32(
                reinterpret_cast<const __nv_bfloat16*>(table)[static_cast<size_t>(local_id) * hidden_size + i]);
        }
    }
}

__global__ __launch_bounds__(256) void rmsnorm_f32_to_bf16_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int hidden_size, float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const float* x_row = x + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* y_row = y + static_cast<size_t>(tok) * hidden_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += 256) {
        float v = x_row[i];
        sum_sq += v * v;
    }
    float tot = block_sum_256(sum_sq, s_red, warp, lane);
    float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(tot * __fdiv_rn(1.0f, static_cast<float>(hidden_size)) + eps));

    for (int i = tid; i < hidden_size; i += 256) {
        y_row[i] = __float2bfloat16_rn(x_row[i] * inv_rms * __ldg(w + i));
    }
}

__global__ void precompute_spherical_ab_k(const float* __restrict__ res_scale,
                                          float* __restrict__ alpha_out,
                                          float* __restrict__ beta_out,
                                          int hidden_size) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= hidden_size) return;
    float a, b;
    spherical_coeffs(res_scale[i], a, b);
    alpha_out[i] = a;
    beta_out[i] = b;
}

// Ultra-fast 128-bit vectorized spherical residual + norms using precomputed alpha/beta (ZERO expf/sqrtf!)
// Specialized for hidden_size % 1024 == 0 (8192 -> 8 float4s per thread = 32 floats in registers!)
__global__ __launch_bounds__(256) void spherical_residual_norm_ab_k(
    const __nv_bfloat16* __restrict__ branch_bf16,
    const float* __restrict__ res_in,
    const float* __restrict__ post_w,
    const float* __restrict__ alpha_w,
    const float* __restrict__ beta_w,
    const float* __restrict__ next_w,
    const __nv_bfloat16* __restrict__ shared_bf16,
    const float* __restrict__ shared_scale,
    float* __restrict__ res_out,
    __nv_bfloat16* __restrict__ next_out,
    int num_tokens, int hidden_size, float eps,
    __nv_fp8_e4m3* __restrict__ next_fp8,
    float* __restrict__ next_fp8_scale) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    if (tok >= num_tokens) {
        if (next_fp8 != nullptr) {
            uint32_t* fdst = reinterpret_cast<uint32_t*>(next_fp8 + static_cast<size_t>(tok) * hidden_size);
            const int vec_n = hidden_size >> 2;
            for (int vi = tid; vi < vec_n; vi += 256) fdst[vi] = 0u;
            if (tid == 0) next_fp8_scale[tok] = 0.0f;
        }
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const bool has_shared = (shared_bf16 != nullptr);
    const bool do_next = (next_w != nullptr && (next_out != nullptr || next_fp8 != nullptr));
    const bool write_bf16 = (next_out != nullptr);
    const float inv_h = __fdiv_rn(1.0f, static_cast<float>(hidden_size));
    const int vec_n = hidden_size >> 2;  // number of float4 / uint2 (4 elems each!)

    const uint2* b_v = reinterpret_cast<const uint2*>(branch_bf16 + static_cast<size_t>(tok) * hidden_size);
    const float4* ri_v = reinterpret_cast<const float4*>(res_in + static_cast<size_t>(tok) * hidden_size);
    float4* ro_v = reinterpret_cast<float4*>(res_out + static_cast<size_t>(tok) * hidden_size);
    const uint2* sh_v = has_shared ? reinterpret_cast<const uint2*>(shared_bf16 + static_cast<size_t>(tok) * hidden_size) : nullptr;
    uint2* nxt_v = write_bf16 ? reinterpret_cast<uint2*>(next_out + static_cast<size_t>(tok) * hidden_size) : nullptr;

    const float4* pw_v = reinterpret_cast<const float4*>(post_w);
    const float4* aw_v = reinterpret_cast<const float4*>(alpha_w);
    const float4* bw_v = reinterpret_cast<const float4*>(beta_w);
    const float4* sw_v = has_shared ? reinterpret_cast<const float4*>(shared_scale) : nullptr;
    const float4* nw_v = do_next ? reinterpret_cast<const float4*>(next_w) : nullptr;

    // 8192 / 4 = 2048 vecs -> 2048 / 256 = 8 float4s per thread (compile-time unrolled -> ZERO local-mem spill!)
    if (hidden_size == 8192) {
        float4 reg[8];
        float inv_rms_s = 0.0f;
        if (has_shared) {
            float sum_s = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int vi = tid + c * 256;
                uint2 u = sh_v[vi];
                float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                reg[c] = make_float4(a.x, a.y, b.x, b.y);
                sum_s += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
            }
            float tot_s = block_sum_256(sum_s, s_red, warp, lane);
            inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
        }

        float sum_b = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int vi = tid + c * 256;
            uint2 u = b_v[vi];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 bv = make_float4(a.x, a.y, b.x, b.y);
            if (has_shared) {
                float4 sw = __ldg(sw_v + vi);
                float4 sv = reg[c];
                bv.x = round_bf16_f32(bv.x + round_bf16_f32(sv.x * inv_rms_s * sw.x));
                bv.y = round_bf16_f32(bv.y + round_bf16_f32(sv.y * inv_rms_s * sw.y));
                bv.z = round_bf16_f32(bv.z + round_bf16_f32(sv.z * inv_rms_s * sw.z));
                bv.w = round_bf16_f32(bv.w + round_bf16_f32(sv.w * inv_rms_s * sw.w));
            }
            reg[c] = bv;
            sum_b += bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
        }
        float tot_b = block_sum_256(sum_b, s_red, warp, lane);
        float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));

        float sum_r = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int vi = tid + c * 256;
            float4 pw = __ldg(pw_v + vi);
            float4 al = __ldg(aw_v + vi);
            float4 be = __ldg(bw_v + vi);
            float4 ri = ri_v[vi];
            float4 bv = reg[c];
            float4 res;
            res.x = al.x * (bv.x * inv_rms_b * pw.x) + be.x * ri.x;
            res.y = al.y * (bv.y * inv_rms_b * pw.y) + be.y * ri.y;
            res.z = al.z * (bv.z * inv_rms_b * pw.z) + be.z * ri.z;
            res.w = al.w * (bv.w * inv_rms_b * pw.w) + be.w * ri.w;
            ro_v[vi] = res;
            reg[c] = res;
            sum_r += res.x * res.x + res.y * res.y + res.z * res.z + res.w * res.w;
        }

        if (do_next) {
            float tot_r = block_sum_256(sum_r, s_red, warp, lane);
            float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
            float amax = 1e-12f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int vi = tid + c * 256;
                float4 nw = __ldg(nw_v + vi);
                float4 r = reg[c];
                __nv_bfloat162 o0 = __floats2bfloat162_rn(r.x * inv_rms_r * nw.x, r.y * inv_rms_r * nw.y);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(r.z * inv_rms_r * nw.z, r.w * inv_rms_r * nw.w);
                if (write_bf16) {
                    uint2 ou{*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1)};
                    nxt_v[vi] = ou;
                }
                if (next_fp8 != nullptr) {
                    float2 f0 = __bfloat1622float2(o0);
                    float2 f1 = __bfloat1622float2(o1);
                    reg[c] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                }
            }
            if (next_fp8 != nullptr) {
                float blk_max = fmaxf(block_max_256(amax, s_red, warp, lane), 1e-12f);
                float inv = 448.0f / blk_max;
                if (tid == 0) next_fp8_scale[tok] = blk_max * (1.0f / 448.0f);
                uint32_t* fdst = reinterpret_cast<uint32_t*>(next_fp8 + static_cast<size_t>(tok) * 8192);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int vi = tid + c * 256;
                    float4 fv = reg[c];
                    __nv_fp8x4_e4m3 q(make_float4(fv.x * inv, fv.y * inv, fv.z * inv, fv.w * inv));
                    fdst[vi] = *reinterpret_cast<const uint32_t*>(&q);
                }
            }
        }
        return;
    }

    // General hidden_size fallback (streaming 2-pass -> ZERO local-memory stack frame!)
    float inv_rms_s = 0.0f;
    if (has_shared) {
        float sum_s = 0.0f;
        for (int vi = tid; vi < vec_n; vi += 256) {
            uint2 u = sh_v[vi];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            sum_s += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
        }
        float tot_s = block_sum_256(sum_s, s_red, warp, lane);
        inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    }

    float sum_b = 0.0f;
    for (int vi = tid; vi < vec_n; vi += 256) {
        uint2 u = b_v[vi];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float4 bv = make_float4(a.x, a.y, b.x, b.y);
        if (has_shared) {
            uint2 su = sh_v[vi];
            float2 sa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
            float2 sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));
            float4 sw = __ldg(sw_v + vi);
            bv.x = round_bf16_f32(bv.x + round_bf16_f32(sa.x * inv_rms_s * sw.x));
            bv.y = round_bf16_f32(bv.y + round_bf16_f32(sa.y * inv_rms_s * sw.y));
            bv.z = round_bf16_f32(bv.z + round_bf16_f32(sb.x * inv_rms_s * sw.z));
            bv.w = round_bf16_f32(bv.w + round_bf16_f32(sb.y * inv_rms_s * sw.w));
        }
        sum_b += bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
    }
    float tot_b = block_sum_256(sum_b, s_red, warp, lane);
    float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));

    float sum_r = 0.0f;
    for (int vi = tid; vi < vec_n; vi += 256) {
        uint2 u = b_v[vi];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float4 bv = make_float4(a.x, a.y, b.x, b.y);
        if (has_shared) {
            uint2 su = sh_v[vi];
            float2 sa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.x));
            float2 sb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&su.y));
            float4 sw = __ldg(sw_v + vi);
            bv.x = round_bf16_f32(bv.x + round_bf16_f32(sa.x * inv_rms_s * sw.x));
            bv.y = round_bf16_f32(bv.y + round_bf16_f32(sa.y * inv_rms_s * sw.y));
            bv.z = round_bf16_f32(bv.z + round_bf16_f32(sb.x * inv_rms_s * sw.z));
            bv.w = round_bf16_f32(bv.w + round_bf16_f32(sb.y * inv_rms_s * sw.w));
        }
        float4 pw = __ldg(pw_v + vi);
        float4 al = __ldg(aw_v + vi);
        float4 be = __ldg(bw_v + vi);
        float4 ri = ri_v[vi];
        float4 res;
        res.x = al.x * (bv.x * inv_rms_b * pw.x) + be.x * ri.x;
        res.y = al.y * (bv.y * inv_rms_b * pw.y) + be.y * ri.y;
        res.z = al.z * (bv.z * inv_rms_b * pw.z) + be.z * ri.z;
        res.w = al.w * (bv.w * inv_rms_b * pw.w) + be.w * ri.w;
        ro_v[vi] = res;
        sum_r += res.x * res.x + res.y * res.y + res.z * res.z + res.w * res.w;
    }

    if (do_next) {
        float tot_r = block_sum_256(sum_r, s_red, warp, lane);
        float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
        float amax = 1e-12f;
        for (int vi = tid; vi < vec_n; vi += 256) {
            float4 nw = __ldg(nw_v + vi);
            float4 r = ro_v[vi];
            __nv_bfloat162 o0 = __floats2bfloat162_rn(r.x * inv_rms_r * nw.x, r.y * inv_rms_r * nw.y);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(r.z * inv_rms_r * nw.z, r.w * inv_rms_r * nw.w);
            if (write_bf16) {
                uint2 ou{*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1)};
                nxt_v[vi] = ou;
            }
            if (next_fp8 != nullptr) {
                float2 f0 = __bfloat1622float2(o0);
                float2 f1 = __bfloat1622float2(o1);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
        }
        if (next_fp8 != nullptr) {
            float blk_max = fmaxf(block_max_256(amax, s_red, warp, lane), 1e-12f);
            float inv = 448.0f / blk_max;
            if (tid == 0) next_fp8_scale[tok] = blk_max * (1.0f / 448.0f);
            uint32_t* fdst = reinterpret_cast<uint32_t*>(next_fp8 + static_cast<size_t>(tok) * hidden_size);
            for (int vi = tid; vi < vec_n; vi += 256) {
                float4 nw = __ldg(nw_v + vi);
                float4 r = ro_v[vi];
                __nv_bfloat162 o0 = __floats2bfloat162_rn(r.x * inv_rms_r * nw.x, r.y * inv_rms_r * nw.y);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(r.z * inv_rms_r * nw.z, r.w * inv_rms_r * nw.w);
                float2 f0 = __bfloat1622float2(o0);
                float2 f1 = __bfloat1622float2(o1);
                __nv_fp8x4_e4m3 q(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv));
                fdst[vi] = *reinterpret_cast<const uint32_t*>(&q);
            }
        }
    }
}

__global__ __launch_bounds__(256) void spherical_residual_norm_k(
    const __nv_bfloat16* __restrict__ branch_bf16,
    const float* __restrict__ res_in,
    const float* __restrict__ post_w,
    const float* __restrict__ res_scale,
    const float* __restrict__ next_w,
    const __nv_bfloat16* __restrict__ shared_bf16,
    const float* __restrict__ shared_scale,
    float* __restrict__ res_out,
    __nv_bfloat16* __restrict__ next_out,
    int hidden_size, float eps) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const bool has_shared = (shared_bf16 != nullptr);
    const bool write_next = (next_w != nullptr && next_out != nullptr);
    const float inv_h = __fdiv_rn(1.0f, static_cast<float>(hidden_size));

    const __nv_bfloat16* b_row = branch_bf16 + static_cast<size_t>(tok) * hidden_size;
    const float* r_in = res_in + static_cast<size_t>(tok) * hidden_size;
    float* r_out = res_out + static_cast<size_t>(tok) * hidden_size;
    const __nv_bfloat16* sh_row = has_shared ? (shared_bf16 + static_cast<size_t>(tok) * hidden_size) : nullptr;
    __nv_bfloat16* nxt_row = write_next ? (next_out + static_cast<size_t>(tok) * hidden_size) : nullptr;

    // Register-resident fast path for hidden <= 8192 (32 regs/thread)
    float reg[32];
    int c = 0;
    float inv_rms_s = 0.0f;

    if (has_shared) {
        float sum_s = 0.0f;
        for (int i = tid; i < hidden_size; i += 256) {
            float sv = bf16_to_f32(sh_row[i]);
            reg[c++] = sv;
            sum_s += sv * sv;
        }
        float tot_s = block_sum_256(sum_s, s_red, warp, lane);
        inv_rms_s = __fdiv_rn(1.0f, __fsqrt_rn(tot_s * inv_h + eps));
    }

    float sum_b = 0.0f;
    c = 0;
    for (int i = tid; i < hidden_size; i += 256) {
        float bv = bf16_to_f32(b_row[i]);
        if (has_shared) {
            float sw = __ldg(shared_scale + i);
            float s_norm = round_bf16_f32(reg[c] * inv_rms_s * sw);
            bv = round_bf16_f32(bv + s_norm);
        }
        reg[c++] = bv;
        sum_b += bv * bv;
    }
    float tot_b = block_sum_256(sum_b, s_red, warp, lane);
    float inv_rms_b = __fdiv_rn(1.0f, __fsqrt_rn(tot_b * inv_h + eps));

    float sum_r = 0.0f;
    c = 0;
    for (int i = tid; i < hidden_size; i += 256) {
        float pw = __ldg(post_w + i);
        float b_norm = reg[c] * inv_rms_b * pw;
        float alpha, beta;
        spherical_coeffs(__ldg(res_scale + i), alpha, beta);
        float res = alpha * b_norm + beta * r_in[i];
        r_out[i] = res;
        reg[c++] = res;
        sum_r += res * res;
    }

    if (write_next) {
        float tot_r = block_sum_256(sum_r, s_red, warp, lane);
        float inv_rms_r = __fdiv_rn(1.0f, __fsqrt_rn(tot_r * inv_h + eps));
        c = 0;
        for (int i = tid; i < hidden_size; i += 256) {
            nxt_row[i] = __float2bfloat16_rn(reg[c++] * inv_rms_r * __ldg(next_w + i));
        }
    }
}

// Fused QKV split + QK RMSNorm + Interleaved RoPE (local) or NoPE+qk_scale (global) + KV cache scatter
// Grid: (num_q_heads + 2 * num_kv_heads, num_tokens), Block: 32 threads (1 warp per head)
__global__ __launch_bounds__(32) void qkv_norm_rope_cache_k(
    const __nv_bfloat16* __restrict__ qkv_packed,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_q_heads, int num_kv_heads, int head_dim,
    int cache_cap, bool is_local_ring,
    float eps, float rope_theta, float global_qk_scale,
    uint8_t* __restrict__ k_cache_fp8,
    half* __restrict__ k_scale,
    uint8_t* __restrict__ v_cache_fp8,
    half* __restrict__ v_scale,
    int tree_past_len) {
    const int h_idx = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;

    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv_packed + static_cast<size_t>(tok) * qkv_stride;

    const int pos = positions[tok];
    const int raw_slot = (tree_past_len >= 0) ? (tree_past_len + tok) : pos;
    const int cache_pos = is_local_ring ? (raw_slot % cache_cap) : raw_slot;

    // V heads: direct vectorized copy (or dynamic per-head-token FP8 on global layers!)
    if (h_idx >= num_q_heads + num_kv_heads) {
        const int vh = h_idx - num_q_heads - num_kv_heads;
        const __nv_bfloat16* src = row + q_dim + kv_dim + vh * head_dim;
        const size_t slot_idx = static_cast<size_t>(vh) * cache_cap + cache_pos;
        if (v_cache_fp8 != nullptr && head_dim == 128) {
            const uint2 u = *reinterpret_cast<const uint2*>(src + lane * 4);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            amax = fmaxf(amax, 1e-12f);
            const float inv = 448.0f / amax;
            __nv_fp8x4_e4m3 q(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv));
            *reinterpret_cast<uint32_t*>(v_cache_fp8 + slot_idx * 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(&q);
            if (lane == 0) v_scale[slot_idx] = __float2half(amax * (1.0f / 448.0f));
            return;
        }
        __nv_bfloat16* dst = v_cache + slot_idx * head_dim;
        if (head_dim == 128) {
            *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<const uint2*>(src + lane * 4);
        } else {
            for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        }
        return;
    }

    const bool is_q = (h_idx < num_q_heads);
    const int lh = is_q ? h_idx : (h_idx - num_q_heads);
    const __nv_bfloat16* src = is_q ? (row + lh * head_dim) : (row + q_dim + lh * head_dim);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    const size_t k_slot_idx = static_cast<size_t>(lh) * cache_cap + cache_pos;
    __nv_bfloat16* dst = is_q
        ? (q_out + static_cast<size_t>(tok) * q_dim + lh * head_dim)
        : (k_cache ? (k_cache + k_slot_idx * head_dim) : nullptr);

    // Per-head RMSNorm
    float sum_sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = bf16_to_f32(src[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_sum(sum_sq);
    const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum_sq, static_cast<float>(head_dim)) + eps));

    if (is_local_ring) {
        // Local layer: interleaved RoPE pairs (2p, 2p+1) with exact FP64 turn reduction + 1-cycle hardware __sincosf!
        const int half_d = head_dim >> 1;
        const double dpos = static_cast<double>(pos);
        const float neg_log_theta = -__logf(rope_theta);
        const float inv_hd = 1.0f / static_cast<float>(head_dim);
        for (int p = lane; p < half_d; p += 32) {
            int i0 = 2 * p;
            int i1 = i0 + 1;
            float x0 = round_bf16_f32(bf16_to_f32(src[i0]) * inv_rms * __ldg(norm_w + i0));
            float x1 = round_bf16_f32(bf16_to_f32(src[i1]) * inv_rms * __ldg(norm_w + i1));
            float inv_freq = __expf(neg_log_theta * (static_cast<float>(i0) * inv_hd));
            double turns = dpos * static_cast<double>(inv_freq) * 0.15915494309189533577;
            float angle = static_cast<float>((turns - floor(turns)) * 6.2831853071795864769);
            float s, c;
            __sincosf(angle, &s, &c);
            dst[i0] = __float2bfloat16_rn(x0 * c - x1 * s);
            dst[i1] = __float2bfloat16_rn(x0 * s + x1 * c);
        }
    } else {
        // Global layer: NoPE + optional bf16-rounded qk_scale (with dynamic per-head-token FP8 cache support!)
        if (!is_q && k_cache_fp8 != nullptr && head_dim == 128) {
            float yv[4];
            float amax = 1e-12f;
            const int base = lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float y = round_bf16_f32(bf16_to_f32(src[base + j]) * inv_rms * __ldg(norm_w + base + j));
                if (global_qk_scale != 0.0f) y = round_bf16_f32(__fmul_rn(y, global_qk_scale));
                yv[j] = y;
                amax = fmaxf(amax, fabsf(y));
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float inv = 448.0f / amax;
            __nv_fp8x4_e4m3 q(make_float4(yv[0] * inv, yv[1] * inv, yv[2] * inv, yv[3] * inv));
            *reinterpret_cast<uint32_t*>(k_cache_fp8 + k_slot_idx * 128 + base) = *reinterpret_cast<const uint32_t*>(&q);
            if (lane == 0) k_scale[k_slot_idx] = __float2half(amax * (1.0f / 448.0f));
        } else {
            for (int i = lane; i < head_dim; i += 32) {
                float y = round_bf16_f32(bf16_to_f32(src[i]) * inv_rms * __ldg(norm_w + i));
                if (global_qk_scale != 0.0f) y = __fmul_rn(y, global_qk_scale);
                dst[i] = __float2bfloat16_rn(y);
            }
        }
    }
}

// 100% COALESCED W-Once Split-K BF16->FP32 Router GEMM for small-M decode (T <= 16, N == 256):
// Reads gate_kernel [K, 256] (4.2 MB) ONLY ONCE for ALL T tokens using 100% coalesced 32-lane row loads!
// Grid: (N / 64, K_splits = 16) = 64 blocks (saturates all 48 GB10 SMs!), Block: 256 threads (8 warps)
// Each warp processes k-rows cooperatively: 32 lanes x 2 BF16 (uint32) = 64 contiguous cols = 128-byte cache line!
__global__ __launch_bounds__(256) void router_gemm_smallm_k(
    const __nv_bfloat16* __restrict__ x,  // [T, K]
    const __nv_bfloat16* __restrict__ w,  // [K, N] row-major!
    float* __restrict__ out,              // [T, N] zeroed FP32
    int T, int N, int K, int k_splits) {
    const int col0 = blockIdx.x * 64;
    const int sk = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int k_per_split = (K + k_splits - 1) / k_splits;
    const int k_begin = sk * k_per_split;
    const int k_end = min(K, k_begin + k_per_split);

    // 16 tokens x 2 cols = 32 float accumulators/lane (zero spills!)
    float acc0[16], acc1[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w + col0 + lane * 2);
    const size_t w_row_u32 = static_cast<size_t>(N) >> 1;

    for (int k = k_begin + warp; k < k_end; k += 8) {
        uint32_t wu = __ldg(w_u32 + static_cast<size_t>(k) * w_row_u32);
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu));
        for (int t = 0; t < T; ++t) {
            float xv = __bfloat162float(__ldg(x + static_cast<size_t>(t) * K + k));
            acc0[t] += xv * wf.x;
            acc1[t] += xv * wf.y;
        }
    }

    // Reduce across 8 warps in shared memory: s_red[8][64] = 2 KiB per token (done token-by-token!)
    __shared__ float s_red[8][64];
    for (int t = 0; t < T; ++t) {
        s_red[warp][lane * 2 + 0] = acc0[t];
        s_red[warp][lane * 2 + 1] = acc1[t];
        __syncthreads();
        if (warp < 2) {
            int c = warp * 32 + lane;
            float sum = s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c] +
                        s_red[4][c] + s_red[5][c] + s_red[6][c] + s_red[7][c];
            atomicAdd(&out[static_cast<size_t>(t) * N + col0 + c], sum);
        }
        __syncthreads();
    }
}

// Zero-memset, zero-atomic Split-K=12 Router GEMM (grid = (N/64, 12) = 48 CTAs = exact 1 wave on GB10 48 SMs!):
// Writes partial sums directly to L2-resident split_out[sk, T, N] (192 KiB max).
__global__ __launch_bounds__(256) void router_gemm_split12_k(
    const __nv_bfloat16* __restrict__ x,  // [T, K]
    const __nv_bfloat16* __restrict__ w,  // [K, N] row-major!
    float* __restrict__ split_out,        // [12, T, N] FP32
    int T, int N, int K) {
    constexpr int KSPLITS = 12;
    const int col0 = blockIdx.x * 64;
    const int sk = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int k_per_split = (K + KSPLITS - 1) / KSPLITS;
    const int k_begin = sk * k_per_split;
    const int k_end = min(K, k_begin + k_per_split);

    float acc0[16], acc1[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w + col0 + lane * 2);
    const size_t w_row_u32 = static_cast<size_t>(N) >> 1;

    for (int k = k_begin + warp; k < k_end; k += 8) {
        uint32_t wu = __ldg(w_u32 + static_cast<size_t>(k) * w_row_u32);
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu));
        for (int t = 0; t < T; ++t) {
            float xv = __bfloat162float(__ldg(x + static_cast<size_t>(t) * K + k));
            acc0[t] += xv * wf.x;
            acc1[t] += xv * wf.y;
        }
    }

    __shared__ float s_red[8][64];
    float* dst_split = split_out + static_cast<size_t>(sk) * T * N;
    for (int t = 0; t < T; ++t) {
        s_red[warp][lane * 2 + 0] = acc0[t];
        s_red[warp][lane * 2 + 1] = acc1[t];
        __syncthreads();
        if (warp < 2) {
            int c = warp * 32 + lane;
            dst_split[static_cast<size_t>(t) * N + col0 + c] =
                s_red[0][c] + s_red[1][c] + s_red[2][c] + s_red[3][c] +
                s_red[4][c] + s_red[5][c] + s_red[6][c] + s_red[7][c];
        }
        __syncthreads();
    }
}

// Fused Split-12 reduction + 1-pass register Sigmoid + router_bias Top-K router:
__global__ __launch_bounds__(32) void sigmoid_topk_router_split12_k(
    const float* __restrict__ split_logits,  // [12, T, E]
    const float* __restrict__ router_bias,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int num_tokens, int num_experts, int top_k,
    float routed_scaling_factor) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (tok >= num_tokens) return;

    const size_t stride_sk = static_cast<size_t>(num_tokens) * num_experts;
    const float* row0 = split_logits + static_cast<size_t>(tok) * num_experts;

    float lp[16];
    float lsc[16];
    int32_t lid[16];
    int n_local = 0;
    for (int e = lane; e < num_experts; e += 32) {
        float val = 0.0f;
#pragma unroll
        for (int sk = 0; sk < 12; ++sk) {
            val += row0[sk * stride_sk + e];
        }
        float p = __fdiv_rn(1.0f, 1.0f + expf(-val));
        lp[n_local] = p;
        lsc[n_local] = p + (router_bias ? __ldg(router_bias + e) : 0.0f);
        lid[n_local] = e;
        ++n_local;
    }

    __shared__ int32_t s_ids[32];
    __shared__ float s_probs[32];

    for (int r = 0; r < top_k; ++r) {
        float best_sc = -3.402823466e+38f;
        float best_p = 0.0f;
        int32_t best_id = -1;
        int best_j = -1;

        for (int j = 0; j < n_local; ++j) {
            if (lid[j] < 0) continue;
            float sc = lsc[j];
            if (best_id < 0 || sc > best_sc || (sc == best_sc && lid[j] < best_id)) {
                best_sc = sc;
                best_p = lp[j];
                best_id = lid[j];
                best_j = j;
            }
        }

#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            float o_p = __shfl_xor_sync(0xffffffffu, best_p, off);
            int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
                best_sc = o_sc;
                best_p = o_p;
                best_id = o_id;
            }
        }

        if (best_j >= 0 && lid[best_j] == best_id) {
            lid[best_j] = -1;
        }
        if (lane == 0) {
            s_ids[r] = best_id;
            s_probs[r] = best_p;
        }
        __syncwarp();
    }

    float p_lane = (lane < top_k) ? s_probs[lane] : 0.0f;
    float p_sum = warp_sum(p_lane);
    float denom = __fadd_rn(p_sum, 1e-20f);
    if (lane < top_k) {
        top_ids[static_cast<size_t>(tok) * top_k + lane] = s_ids[lane];
        top_weights[static_cast<size_t>(tok) * top_k + lane] =
            round_bf16_f32(__fmul_rn(__fdiv_rn(p_lane, denom), routed_scaling_factor));
    }
}

// Zero-sync 100% GPU-driven MoE task builder for decode / spec-verify (T <= 64, num_local_experts <= 64):
// Deterministic (t, s) ordering identical to host counting sort, ~1.5 us, ZERO atomics, ZERO host sync!
__global__ __launch_bounds__(256) void build_moe_tasks_gpu_k(
    const int32_t* __restrict__ top_ids,
    const Exl3ExpertTask* __restrict__ base_tasks,
    Exl3ExpertTask* __restrict__ out_tasks,
    int32_t* __restrict__ out_gtoks,
    int32_t* __restrict__ out_gslots,
    int32_t* __restrict__ out_ptask,
    int T, int top_k, int expert_start, int num_local_experts) {
    const int tid = threadIdx.x;
    const int total_routes = T * top_k;

    __shared__ int32_t s_le[512];
    __shared__ int32_t s_counts[64];
    __shared__ int32_t s_offsets[64];
    __shared__ int32_t s_compact_idx[64];
    __shared__ int32_t s_total_pairs;
    __shared__ int32_t s_num_active;
    __shared__ int32_t s_gtoks[512];
    __shared__ int32_t s_gslots[512];
    __shared__ int32_t s_ptask[512];

    for (int i = tid; i < total_routes; i += 256) {
        int le = top_ids[i] - expert_start;
        s_le[i] = (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts)) ? le : -1;
    }
    __syncthreads();

    // Parallel broadcast-SMEM count per local expert (zero bank conflicts!)
    int my_count = 0;
    if (tid < num_local_experts) {
        for (int i = 0; i < total_routes; ++i) {
            if (s_le[i] == tid) ++my_count;
        }
        s_counts[tid] = my_count;
    } else if (tid < 64) {
        s_counts[tid] = 0;
    }
    __syncthreads();

    // Exclusive prefix sum + active compaction over 64 local experts in thread 0 (~80 ns)
    // Packs all active experts into out_tasks[0 .. num_active-1] so active CTAs launch first with zero holes!
    if (tid == 0) {
        int run = 0;
        int n_act = 0;
        for (int le = 0; le < num_local_experts; ++le) {
            s_offsets[le] = run;
            int c = s_counts[le];
            if (c > 0) {
                s_compact_idx[le] = n_act++;
                run += c;
            } else {
                s_compact_idx[le] = -1;
            }
        }
        s_total_pairs = run;
        s_num_active = n_act;
    }
    __syncthreads();

    if (tid < num_local_experts) {
        if (tid >= s_num_active) {
            Exl3ExpertTask empty_tk {};
            empty_tk.m = 0;
            out_tasks[tid] = empty_tk;
        }
        if (my_count > 0) {
            const int ci = s_compact_idx[tid];
            Exl3ExpertTask tk = base_tasks[tid];
            const int off = s_offsets[tid];
            tk.offset = off;
            tk.m = my_count;
            out_tasks[ci] = tk;

            int cur = off;
            for (int i = 0; i < total_routes; ++i) {
                if (s_le[i] == tid) {
                    s_gtoks[cur] = i / top_k;
                    s_gslots[cur] = i % top_k;
                    s_ptask[cur] = ci;
                    ++cur;
                }
            }
        }
    }
    __syncthreads();

    const int total_pairs = s_total_pairs;
    for (int i = tid; i < total_routes; i += 256) {
        if (i < total_pairs) {
            out_gtoks[i] = s_gtoks[i];
            out_gslots[i] = s_gslots[i];
            out_ptask[i] = s_ptask[i];
        } else {
            out_gtoks[i] = 0;
            out_gslots[i] = 0;
            out_ptask[i] = -1;  // Inactive route -> 1-cycle exit in grouped_gather_rot_in_bf16_k!
        }
    }
}

// Zero-sync 100% GPU-driven Prefill MoE counting sort + Exl3PrefillTile builder (~5 us, 0 host syncs across 63 layers!):
__global__ __launch_bounds__(256) void build_prefill_moe_tiles_gpu_k(
    const int32_t* __restrict__ top_ids,
    const Exl3ExpertTask* __restrict__ base_tasks,
    Exl3ExpertTask* __restrict__ out_tasks,
    Exl3PrefillTile* __restrict__ out_tiles,
    int32_t* __restrict__ out_gtoks,
    int32_t* __restrict__ out_gslots,
    int32_t* __restrict__ out_ptask,
    int T, int top_k, int expert_start, int num_local_experts,
    int tile_bm, int max_pairs_cap, int max_tiles_cap) {
    const int tid = threadIdx.x;
    const int total_routes = T * top_k;

    __shared__ int32_t s_counts[64];
    __shared__ int32_t s_offsets[64];
    __shared__ int32_t s_cursors[64];
    __shared__ int32_t s_compact_idx[64];
    __shared__ int32_t s_tile_offs[64];
    __shared__ int32_t s_total_pairs;
    __shared__ int32_t s_num_active;
    __shared__ int32_t s_total_tiles;

    if (tid < 64) s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_routes; i += 256) {
        int le = top_ids[i] - expert_start;
        if (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts)) {
            atomicAdd(&s_counts[le], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int run = 0;
        int n_act = 0;
        int t_off = 0;
        for (int le = 0; le < num_local_experts; ++le) {
            int c = s_counts[le];
            s_offsets[le] = run;
            s_cursors[le] = run;
            if (c > 0) {
                s_compact_idx[le] = n_act;
                s_tile_offs[n_act] = t_off;
                t_off += (c + tile_bm - 1) / tile_bm;
                run += c;
                ++n_act;
            } else {
                s_compact_idx[le] = -1;
            }
        }
        s_total_pairs = run;
        s_num_active = n_act;
        s_total_tiles = t_off;
    }
    __syncthreads();

    if (tid < num_local_experts) {
        if (tid >= s_num_active) {
            Exl3ExpertTask empty_tk{};
            empty_tk.m = 0;
            out_tasks[tid] = empty_tk;
        }
        const int c = s_counts[tid];
        if (c > 0) {
            const int ci = s_compact_idx[tid];
            Exl3ExpertTask tk = base_tasks[tid];
            tk.offset = s_offsets[tid];
            tk.m = c;
            out_tasks[ci] = tk;

            const int to = s_tile_offs[ci];
            const int nt = (c + tile_bm - 1) / tile_bm;
            for (int ti = 0; ti < nt; ++ti) {
                if (to + ti < max_tiles_cap) {
                    out_tiles[to + ti] = {ci, ti * tile_bm};
                }
            }
        }
    }

    for (int i = tid; i < total_routes; i += 256) {
        int le = top_ids[i] - expert_start;
        if (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts)) {
            int pos = atomicAdd(&s_cursors[le], 1);
            if (pos < max_pairs_cap) {
                out_gtoks[pos] = i / top_k;
                out_gslots[pos] = i % top_k;
                out_ptask[pos] = s_compact_idx[le];
            }
        }
    }
    __syncthreads();

    const int tp = s_total_pairs;
    for (int p = tp + tid; p < max_pairs_cap; p += 256) {
        out_ptask[p] = -1;
    }
    const int tt = s_total_tiles;
    for (int ti = tt + tid; ti < max_tiles_cap; ti += 256) {
        out_tiles[ti] = {-1, 0};
    }
}

// 1-pass register-resident Sigmoid + router_bias Top-K router (8x fewer expf() & DRAM reads!)
__global__ __launch_bounds__(32) void sigmoid_topk_router_k(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int num_tokens, int num_experts, int top_k,
    float routed_scaling_factor) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x;
    if (tok >= num_tokens) return;

    const float* row = logits + static_cast<size_t>(tok) * num_experts;
    // Register cache for up to 512 experts (16 per lane; Ergo = 256 -> 8 per lane!)
    float lp[16];
    float lsc[16];
    int32_t lid[16];
    int n_local = 0;
    for (int e = lane; e < num_experts; e += 32) {
        float p = __fdiv_rn(1.0f, 1.0f + expf(-row[e]));
        lp[n_local] = p;
        lsc[n_local] = p + (router_bias ? __ldg(router_bias + e) : 0.0f);
        lid[n_local] = e;
        ++n_local;
    }

    __shared__ int32_t s_ids[32];
    __shared__ float s_probs[32];

    for (int r = 0; r < top_k; ++r) {
        float best_sc = -3.402823466e+38f;
        float best_p = 0.0f;
        int32_t best_id = -1;
        int best_j = -1;

        for (int j = 0; j < n_local; ++j) {
            if (lid[j] < 0) continue;
            float sc = lsc[j];
            if (best_id < 0 || sc > best_sc || (sc == best_sc && lid[j] < best_id)) {
                best_sc = sc;
                best_p = lp[j];
                best_id = lid[j];
                best_j = j;
            }
        }

#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            float o_p = __shfl_xor_sync(0xffffffffu, best_p, off);
            int32_t o_id = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (o_id >= 0 && (best_id < 0 || o_sc > best_sc || (o_sc == best_sc && o_id < best_id))) {
                best_sc = o_sc;
                best_p = o_p;
                best_id = o_id;
            }
        }

        if (best_j >= 0 && lid[best_j] == best_id) {
            lid[best_j] = -1;
        }
        if (lane == 0) {
            s_ids[r] = best_id;
            s_probs[r] = best_p;
        }
        __syncwarp();
    }

    float p_lane = (lane < top_k) ? s_probs[lane] : 0.0f;
    float p_sum = warp_sum(p_lane);
    float denom = __fadd_rn(p_sum, 1e-20f);
    if (lane < top_k) {
        top_ids[static_cast<size_t>(tok) * top_k + lane] = s_ids[lane];
        top_weights[static_cast<size_t>(tok) * top_k + lane] =
            round_bf16_f32(__fmul_rn(__fdiv_rn(p_lane, denom), routed_scaling_factor));
    }
}

__global__ __launch_bounds__(256) void relu2_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int64_t count) {
    if ((count & 7ll) == 0) {
        const int64_t vec_n = count >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        uint4* yv = reinterpret_cast<uint4*>(y);
        int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
        int64_t step = static_cast<int64_t>(gridDim.x) * 256;
        auto r2 = [](float v) { float r = v > 0.0f ? v : 0.0f; return r * r; };
        for (; i < vec_n; i += step) {
            uint4 u = xv[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            __nv_bfloat162 o0 = __floats2bfloat162_rn(r2(f0.x), r2(f0.y));
            __nv_bfloat162 o1 = __floats2bfloat162_rn(r2(f1.x), r2(f1.y));
            __nv_bfloat162 o2 = __floats2bfloat162_rn(r2(f2.x), r2(f2.y));
            __nv_bfloat162 o3 = __floats2bfloat162_rn(r2(f3.x), r2(f3.y));
            yv[i] = {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
                     *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        }
        return;
    }
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t step = static_cast<int64_t>(gridDim.x) * 256;
    for (; i < count; i += step) {
        float v = bf16_to_f32(x[i]);
        float r = v > 0.0f ? v : 0.0f;
        y[i] = __float2bfloat16_rn(r * r);
    }
}

__global__ __launch_bounds__(256) void expert_rmsnorm_weighted_sum_k(
    const __nv_bfloat16* __restrict__ ey,
    const float* __restrict__ local_expert_norm_w,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out_bf16,
    int hidden_size, int expert_start, int num_local_experts, int top_k, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_slot[32];
    __shared__ int32_t s_le[32];
    __shared__ float s_w[32];
    __shared__ float s_inv_rms[32];
    __shared__ float s_sq[8][4];
    __shared__ int s_nloc;

    if (tid == 0) {
        int nl = 0;
        for (int s = 0; s < top_k; ++s) {
            int32_t le = top_ids[static_cast<size_t>(row) * top_k + s] - expert_start;
            if (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts)) {
                s_slot[nl] = s;
                s_le[nl] = le;
                s_w[nl] = top_weights[static_cast<size_t>(row) * top_k + s];
                ++nl;
            }
        }
        s_nloc = nl;
    }
    __syncthreads();

    const int n_loc = s_nloc;
    if (n_loc == 0) {
        if ((hidden_size & 7) == 0) {
            uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * hidden_size);
            const int vec4_n = hidden_size >> 3;
            for (int i = tid; i < vec4_n; i += 256) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(row) * hidden_size;
            for (int i = tid; i < hidden_size; i += 256) dst[i] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const float inv_d = __fdiv_rn(1.0f, static_cast<float>(hidden_size));

    // Single-pass 128-bit uint4 compile-time-unrolled register-resident fast path (0 bytes stack frame, 0 local mem!):
    if (hidden_size == 8192 && n_loc <= 4) {
        uint4 reg_u[4][4];
        float sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < n_loc) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    ey + (static_cast<size_t>(row) * top_k + s_slot[k]) * 8192);
                float lsq = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 u = src4[tid + c * 256];
                    reg_u[k][c] = u;
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                    lsq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y +
                           f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
                }
                sq[k] = warp_sum(lsq);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) s_sq[warp][k] = sq[k];
        }
        __syncthreads();
        if (warp == 0 && lane < n_loc) {
            float tot = s_sq[0][lane] + s_sq[1][lane] + s_sq[2][lane] + s_sq[3][lane] +
                        s_sq[4][lane] + s_sq[5][lane] + s_sq[6][lane] + s_sq[7][lane];
            s_inv_rms[lane] = __fdiv_rn(1.0f, __fsqrt_rn(tot * inv_d + eps));
        }
        __syncthreads();

        uint4* dst4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(row) * 8192);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int vi4 = tid + c * 256;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (k < n_loc) {
                    const float4* nw4 = reinterpret_cast<const float4*>(
                        local_expert_norm_w + static_cast<size_t>(s_le[k]) * 8192);
                    const float4 nw0 = __ldg(nw4 + vi4 * 2 + 0);
                    const float4 nw1 = __ldg(nw4 + vi4 * 2 + 1);
                    const uint4 u = reg_u[k][c];
                    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                    const float ir = s_inv_rms[k];
                    const float sw = s_w[k];
                    acc[0] += sw * round_bf16_f32(f0.x * ir * nw0.x);
                    acc[1] += sw * round_bf16_f32(f0.y * ir * nw0.y);
                    acc[2] += sw * round_bf16_f32(f1.x * ir * nw0.z);
                    acc[3] += sw * round_bf16_f32(f1.y * ir * nw0.w);
                    acc[4] += sw * round_bf16_f32(f2.x * ir * nw1.x);
                    acc[5] += sw * round_bf16_f32(f2.y * ir * nw1.y);
                    acc[6] += sw * round_bf16_f32(f3.x * ir * nw1.z);
                    acc[7] += sw * round_bf16_f32(f3.y * ir * nw1.w);
                }
            }
            __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
            __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
            __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
            dst4[vi4] = {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
                         *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3)};
        }
        return;
    }

    // Fallback for n_loc > 4 or general hidden_size (still iterates only over compacted active n_loc slots!)
    const int vec_n = hidden_size >> 2;
    for (int k = warp; k < n_loc; k += 8) {
        const uint2* src_v = reinterpret_cast<const uint2*>(
            ey + (static_cast<size_t>(row) * top_k + s_slot[k]) * hidden_size);
        float sum_sq = 0.0f;
        for (int vi = lane; vi < vec_n; vi += 32) {
            uint2 u = src_v[vi];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            sum_sq += a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
        }
        sum_sq = warp_sum(sum_sq);
        if (lane == 0) {
            s_inv_rms[k] = __fdiv_rn(1.0f, __fsqrt_rn(sum_sq * inv_d + eps));
        }
    }
    __syncthreads();

    uint2* dst_v = reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(row) * hidden_size);
    for (int vi = tid; vi < vec_n; vi += 256) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int k = 0; k < n_loc; ++k) {
            const int32_t le = s_le[k];
            const uint2* src_v = reinterpret_cast<const uint2*>(
                ey + (static_cast<size_t>(row) * top_k + s_slot[k]) * hidden_size);
            const float4* nw_v = reinterpret_cast<const float4*>(
                local_expert_norm_w + static_cast<size_t>(le) * hidden_size);
            uint2 u = src_v[vi];
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 nw = __ldg(nw_v + vi);
            float ir = s_inv_rms[k];
            float sw = s_w[k];
            acc0 += sw * round_bf16_f32(a.x * ir * nw.x);
            acc1 += sw * round_bf16_f32(a.y * ir * nw.y);
            acc2 += sw * round_bf16_f32(b.x * ir * nw.z);
            acc3 += sw * round_bf16_f32(b.y * ir * nw.w);
        }
        __nv_bfloat162 o0 = __floats2bfloat162_rn(acc0, acc1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(acc2, acc3);
        uint2 ou{*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1)};
        dst_v[vi] = ou;
    }
}

__global__ __launch_bounds__(256) void argmax_f32_k(
    const float* __restrict__ logits, int count, int vocab_offset,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < count; i += 256) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_val[0] = v;
            out_idx[0] = idx + vocab_offset;
        }
    }
}

// High-occupancy 32-CTA-per-row vectorized multi-row argmax (saturates all 48 GB10 SMs!):
constexpr int ARGMAX_BLKS = 32;

__global__ __launch_bounds__(256) void argmax_multirow_stage1_k(
    const float* __restrict__ logits, int count,
    float* __restrict__ part_v, int32_t* __restrict__ part_i) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* rptr = logits + static_cast<size_t>(row) * count;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;

    const int vec_n = count >> 2;
    const float4* rvec = reinterpret_cast<const float4*>(rptr);
    for (int vi = blk * 256 + tid; vi < vec_n; vi += ARGMAX_BLKS * 256) {
        float4 u = rvec[vi];
        int base = vi << 2;
        if (u.x > best_v) { best_v = u.x; best_i = base + 0; }
        if (u.y > best_v) { best_v = u.y; best_i = base + 1; }
        if (u.z > best_v) { best_v = u.z; best_i = base + 2; }
        if (u.w > best_v) { best_v = u.w; best_i = base + 3; }
    }
    for (int i = (vec_n << 2) + blk * 256 + tid; i < count; i += ARGMAX_BLKS * 256) {
        float v = rptr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            part_v[row * ARGMAX_BLKS + blk] = v;
            part_i[row * ARGMAX_BLKS + blk] = idx;
        }
    }
}

__global__ __launch_bounds__(32) void argmax_multirow_stage2_k(
    const float* __restrict__ part_v, const int32_t* __restrict__ part_i,
    int vocab_offset, float* __restrict__ out_pairs) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    float v = part_v[row * ARGMAX_BLKS + lane];
    int32_t idx = part_i[row * ARGMAX_BLKS + lane];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) {
        out_pairs[row * 2 + 0] = v;
        *reinterpret_cast<int32_t*>(&out_pairs[row * 2 + 1]) = idx + vocab_offset;
    }
}

constexpr int SAMP_BLKS = 32;
constexpr int SAMP_TOP_PER_BLK = 16;  // 32 * 16 = 512 candidates -> 2 regs/thread in stage 2!

__device__ __forceinline__ float philox_gumbel(uint64_t seed, int row, int global_idx) {
    uint64_t z = seed + static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ull +
                 static_cast<uint64_t>(global_idx + 1) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    // Use 23-bit integer [0 .. 8,388,607] so (n + 0.5f) is 100% exact in IEEE-754 FP32 24-bit significand
    // and u <= 0.99999994f strictly < 1.0f (prevents round-to-even u == 1.0f -> -log(-log(1)) == +inf!).
    float u = fminf((static_cast<float>(z >> 41) + 0.5f) * (1.0f / 8388608.0f), 0.99999994f);
    return -logf(-logf(u));
}

__global__ __launch_bounds__(256) void sample_multirow_stage1_k(
    const float* __restrict__ logits,
    int count, int vocab_offset, float inv_temp, uint64_t rng_seed,
    float* __restrict__ part_meta,     // [num_rows, SAMP_BLKS, 4]
    float* __restrict__ part_topv,     // [num_rows, SAMP_BLKS * SAMP_TOP_PER_BLK]
    int32_t* __restrict__ part_topi) { // [num_rows, SAMP_BLKS * SAMP_TOP_PER_BLK]
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row_ptr = logits + static_cast<size_t>(row) * count;

    float lv[32];
    int32_t li[32];
    int n_loc = 0;
    float my_max = -3.402823466e+38f;
    float best_g = -3.402823466e+38f;
    int32_t best_gi = vocab_offset;

    // Interleaved block stride distributes adjacent vocab tokens evenly across all 32 blocks!
    for (int i = blk * 256 + tid; i < count; i += SAMP_BLKS * 256) {
        float v = row_ptr[i];
        int32_t gid = vocab_offset + i;
        if (n_loc < 32) {
            lv[n_loc] = v;
            li[n_loc] = gid;
            ++n_loc;
        }
        if (v > my_max) my_max = v;
        float g = v * inv_temp + philox_gumbel(rng_seed, row, gid);
        if (g > best_g || (g == best_g && gid < best_gi)) {
            best_g = g;
            best_gi = gid;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ float s_bmax;
    __shared__ int32_t s_win_i;

    float wm = my_max;
    float wg = best_g;
    int32_t wgi = best_gi;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
        float og = __shfl_xor_sync(0xffffffffu, wg, off);
        int32_t ogi = __shfl_xor_sync(0xffffffffu, wgi, off);
        if (og > wg || (og == wg && ogi < wgi)) { wg = og; wgi = ogi; }
    }
    if (lane == 0) s_v[warp] = wm;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) s_bmax = v;
    }
    __syncthreads();
    const float blk_max = s_bmax;

    if (lane == 0) { s_v[warp] = wg; s_i[warp] = wgi; }
    __syncthreads();
    float blk_best_g = -3.402823466e+38f;
    int32_t blk_best_gi = vocab_offset;
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        int32_t idx = (lane < 8) ? s_i[lane] : vocab_offset;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        blk_best_g = v;
        blk_best_gi = idx;
    }

    float my_sum = 0.0f;
    for (int c = 0; c < n_loc; ++c) {
        my_sum += expf((lv[c] - blk_max) * inv_temp);
    }
    float blk_sum = block_sum_256(my_sum, s_v, warp, lane);
    if (tid == 0) {
        float* mdst = part_meta + (row * SAMP_BLKS + blk) * 4;
        mdst[0] = blk_max;
        mdst[1] = blk_sum;
        mdst[2] = blk_best_g;
        *reinterpret_cast<int32_t*>(&mdst[3]) = blk_best_gi;
    }

    // Extract block's Top-16 exact (logit, global_id) pairs from registers!
    const int base_out = (row * SAMP_BLKS + blk) * SAMP_TOP_PER_BLK;
    for (int k = 0; k < SAMP_TOP_PER_BLK; ++k) {
        float bv = -3.402823466e+38f;
        int32_t bi = -1;
        int bc = -1;
        for (int c = 0; c < n_loc; ++c) {
            if (li[c] >= 0 && (bi < 0 || lv[c] > bv || (lv[c] == bv && li[c] < bi))) {
                bv = lv[c];
                bi = li[c];
                bc = c;
            }
        }
        float wv = bv;
        int32_t wi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
            int32_t idx = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (oi >= 0 && (idx < 0 || ov > v || (ov == v && oi < idx))) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                part_topv[base_out + k] = v;
                part_topi[base_out + k] = idx;
                s_win_i = idx;
            }
        }
        __syncthreads();
        if (bc >= 0 && li[bc] == s_win_i) li[bc] = -1;
    }
}

__global__ __launch_bounds__(256) void sample_multirow_stage2_k(
    const float* __restrict__ part_meta,
    const float* __restrict__ part_topv,
    const int32_t* __restrict__ part_topi,
    float inv_temp,
    float* __restrict__ out_summaries) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* out_pkt = out_summaries + row * SAMPLE_SUMMARY_FLOATS;

    // 1. Warp 0 reduces the 32 block meta summaries (max, sum_exp, best_gumbel)
    if (warp == 0) {
        const float* m = part_meta + (row * SAMP_BLKS + lane) * 4;
        float bm = m[0];
        float bs = m[1];
        float bg = m[2];
        int32_t bgi = *reinterpret_cast<const int32_t*>(&m[3]);

        float rmax = bm;
        float rg = bg;
        int32_t rgi = bgi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
            float og = __shfl_xor_sync(0xffffffffu, rg, off);
            int32_t ogi = __shfl_xor_sync(0xffffffffu, rgi, off);
            if (og > rg || (og == rg && ogi < rgi)) { rg = og; rgi = ogi; }
        }
        float rsum = bs * expf((bm - rmax) * inv_temp);
        rsum = warp_sum(rsum);
        if (lane == 0) {
            out_pkt[0] = rmax;
            out_pkt[1] = rsum;
            out_pkt[2] = rg;
            *reinterpret_cast<int32_t*>(&out_pkt[3]) = rgi;
        }
    }

    // 2. All 256 threads hold 2 candidates each (512 total) and extract sorted Top-64!
    const int base_in = row * (SAMP_BLKS * SAMP_TOP_PER_BLK);
    float cv0 = part_topv[base_in + tid];
    int32_t ci0 = part_topi[base_in + tid];
    float cv1 = part_topv[base_in + 256 + tid];
    int32_t ci1 = part_topi[base_in + 256 + tid];

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    __shared__ int32_t s_win_i;

    for (int k = 0; k < SAMPLE_TOP_K_LOCAL; ++k) {
        float bv = -3.402823466e+38f;
        int32_t bi = -1;
        int pick = -1;
        if (ci0 >= 0) { bv = cv0; bi = ci0; pick = 0; }
        if (ci1 >= 0 && (bi < 0 || cv1 > bv || (cv1 == bv && ci1 < bi))) {
            bv = cv1; bi = ci1; pick = 1;
        }
        float wv = bv;
        int32_t wi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            if (oi >= 0 && (wi < 0 || ov > wv || (ov == wv && oi < wi))) { wv = ov; wi = oi; }
        }
        if (lane == 0) { s_v[warp] = wv; s_i[warp] = wi; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
            int32_t idx = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (oi >= 0 && (idx < 0 || ov > v || (ov == v && oi < idx))) { v = ov; idx = oi; }
            }
            if (lane == 0) {
                out_pkt[4 + 2 * k + 0] = v;
                *reinterpret_cast<int32_t*>(&out_pkt[4 + 2 * k + 1]) = idx;
                s_win_i = idx;
            }
        }
        __syncthreads();
        if (pick == 0 && ci0 == s_win_i) ci0 = -1;
        else if (pick == 1 && ci1 == s_win_i) ci1 = -1;
    }
}

__global__ void reduce_rank_order_bf16_k(const __nv_bfloat16* __restrict__ partials,
                                         __nv_bfloat16* __restrict__ dst,
                                         int world, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < count; i += step) {
        float acc = 0.0f;
        for (int r = 0; r < world; ++r) {
            acc += bf16_to_f32(partials[static_cast<size_t>(r) * count + i]);
        }
        dst[i] = __float2bfloat16_rn(acc);
    }
}

__global__ void reduce_rank_order_f32_k(const float* __restrict__ partials,
                                        float* __restrict__ dst,
                                        int world, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < count; i += step) {
        float acc = 0.0f;
        for (int r = 0; r < world; ++r) {
            acc += partials[static_cast<size_t>(r) * count + i];
        }
        dst[i] = acc;
    }
}

__global__ void transpose_bf16_k(const __nv_bfloat16* __restrict__ src,
                                 __nv_bfloat16* __restrict__ dst,
                                 int rows, int cols) {
    __shared__ __nv_bfloat16 tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < cols && (y + j) < rows) {
            tile[threadIdx.y + j][threadIdx.x] = src[static_cast<size_t>(y + j) * cols + x];
        }
    }
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < rows && (y + j) < cols) {
            dst[static_cast<size_t>(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

__global__ __launch_bounds__(256) void quant_bf16_to_fp8_per_row_k(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    float* __restrict__ scales,
    int real_rows, int cols) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vec_n = cols >> 3;

    if (row >= real_rows) {
        uint2* yv = reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * cols);
        for (int i = tid; i < vec_n; i += 256) yv[i] = make_uint2(0u, 0u);
        if (tid == 0) scales[row] = 0.0f;
        return;
    }

    const uint4* xv = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * cols);
    uint2* yv = reinterpret_cast<uint2*>(dst + static_cast<size_t>(row) * cols);
    __shared__ float sm[8];

    // Single-pass register-resident path for cols <= 10240 (100% of Ergo & DSpark GEMMs -> halves DRAM reads!)
    if (vec_n <= 1280) {
        uint4 reg_u[5];
        float amax = 1e-12f;
        int n_it = 0;
        for (int i = tid; i < vec_n; i += 256) {
            uint4 u = xv[i];
            reg_u[n_it++] = u;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm[lane] : 1e-12f;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) {
                sm[0] = 448.0f / v;
                scales[row] = v / 448.0f;
            }
        }
        __syncthreads();
        const float inv = sm[0];
        for (int c = 0, i = tid; c < n_it; ++c, i += 256) {
            uint4 u = reg_u[c];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            __nv_fp8x4_e4m3 q0(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv));
            __nv_fp8x4_e4m3 q1(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
            yv[i] = {*reinterpret_cast<uint32_t*>(&q0), *reinterpret_cast<uint32_t*>(&q1)};
        }
        return;
    }

    float amax = 1e-12f;
    for (int i = tid; i < vec_n; i += 256) {
        uint4 u = xv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 1e-12f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) {
            sm[0] = 448.0f / v;
            scales[row] = v / 448.0f;
        }
    }
    __syncthreads();
    const float inv = sm[0];
    for (int i = tid; i < vec_n; i += 256) {
        uint4 u = xv[i];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        __nv_fp8x4_e4m3 q0(make_float4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv));
        __nv_fp8x4_e4m3 q1(make_float4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv));
        yv[i] = {*reinterpret_cast<uint32_t*>(&q0), *reinterpret_cast<uint32_t*>(&q1)};
    }
}

template <bool APPLY_RELU2>
__global__ __launch_bounds__(256) void dequant_bf16_rowcol_k(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    __nv_bfloat16* __restrict__ out,
    int real_rows, int cols) {
    const int m = blockIdx.y;
    const int col8 = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (m >= real_rows || col8 >= cols) return;
    const float sm = row_scales[m];
    const uint4 u = *reinterpret_cast<const uint4*>(c_bf16 + static_cast<size_t>(m) * cols + col8);
    const float4 sw0 = *reinterpret_cast<const float4*>(col_scales + col8 + 0);
    const float4 sw1 = *reinterpret_cast<const float4*>(col_scales + col8 + 4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    auto act = [](float v) {
        if constexpr (APPLY_RELU2) {
            float r = __bfloat162float(__float2bfloat16_rn(v));
            r = (r > 0.0f) ? r : 0.0f;
            return r * r;
        } else {
            return v;
        }
    };
    __nv_bfloat162 o0 = __floats2bfloat162_rn(act(f0.x * sm * sw0.x), act(f0.y * sm * sw0.y));
    __nv_bfloat162 o1 = __floats2bfloat162_rn(act(f1.x * sm * sw0.z), act(f1.y * sm * sw0.w));
    __nv_bfloat162 o2 = __floats2bfloat162_rn(act(f2.x * sm * sw1.x), act(f2.y * sm * sw1.y));
    __nv_bfloat162 o3 = __floats2bfloat162_rn(act(f3.x * sm * sw1.z), act(f3.y * sm * sw1.w));
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * cols + col8) = {
        *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
        *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3)};
}

// Fused BF16-intermediate FP8 dequant + exact BF16 ReLU^2 + per-row FP8 E4M3 quant (0 stack frame, 0 intermediate DRAM!)
__global__ __launch_bounds__(256) void dequant_bf16_relu2_quant_fp8_k(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float* __restrict__ in_row_scales,
    const float* __restrict__ col_scales,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    float* __restrict__ out_row_scales,
    int real_rows, int cols) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int vec_n = cols >> 2;  // 4 elems/step
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(m) * cols);

    if (m >= real_rows) {
        for (int vi = tid; vi < vec_n; vi += 256) dst4[vi] = 0u;
        if (tid == 0) out_row_scales[m] = 0.0f;
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];
    const float sm = in_row_scales[m];
    const uint2* src2 = reinterpret_cast<const uint2*>(c_bf16 + static_cast<size_t>(m) * cols);
    const float4* cw4 = reinterpret_cast<const float4*>(col_scales);

    auto act_bf16 = [](float v) -> float {
        float r = __bfloat162float(__float2bfloat16_rn(v));
        r = (r > 0.0f) ? r : 0.0f;
        return __bfloat162float(__float2bfloat16_rn(r * r));
    };

    if (cols == 2048) {
        float4 reg[2];
        float amax = 1e-12f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int vi = tid + c * 256;
            const uint2 u = src2[vi];
            const float4 cw = __ldg(cw4 + vi);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float r0 = act_bf16(f0.x * sm * cw.x);
            const float r1 = act_bf16(f0.y * sm * cw.y);
            const float r2 = act_bf16(f1.x * sm * cw.z);
            const float r3 = act_bf16(f1.y * sm * cw.w);
            reg[c] = make_float4(r0, r1, r2, r3);
            amax = fmaxf(amax, fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        }
        const float blk_max = fmaxf(block_max_256(amax, s_red, warp, lane), 1e-12f);
        const float inv = 448.0f / blk_max;
        if (tid == 0) out_row_scales[m] = blk_max * (1.0f / 448.0f);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int vi = tid + c * 256;
            __nv_fp8x4_e4m3 q(make_float4(reg[c].x * inv, reg[c].y * inv, reg[c].z * inv, reg[c].w * inv));
            dst4[vi] = *reinterpret_cast<const uint32_t*>(&q);
        }
        return;
    }

    if (cols == 8192) {
        float4 reg[8];
        float amax = 1e-12f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int vi = tid + c * 256;
            const uint2 u = src2[vi];
            const float4 cw = __ldg(cw4 + vi);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            const float r0 = act_bf16(f0.x * sm * cw.x);
            const float r1 = act_bf16(f0.y * sm * cw.y);
            const float r2 = act_bf16(f1.x * sm * cw.z);
            const float r3 = act_bf16(f1.y * sm * cw.w);
            reg[c] = make_float4(r0, r1, r2, r3);
            amax = fmaxf(amax, fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        }
        const float blk_max = fmaxf(block_max_256(amax, s_red, warp, lane), 1e-12f);
        const float inv = 448.0f / blk_max;
        if (tid == 0) out_row_scales[m] = blk_max * (1.0f / 448.0f);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int vi = tid + c * 256;
            __nv_fp8x4_e4m3 q(make_float4(reg[c].x * inv, reg[c].y * inv, reg[c].z * inv, reg[c].w * inv));
            dst4[vi] = *reinterpret_cast<const uint32_t*>(&q);
        }
        return;
    }

    float amax = 1e-12f;
    for (int vi = tid; vi < vec_n; vi += 256) {
        const uint2 u = src2[vi];
        const float4 cw = __ldg(cw4 + vi);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        const float r0 = act_bf16(f0.x * sm * cw.x);
        const float r1 = act_bf16(f0.y * sm * cw.y);
        const float r2 = act_bf16(f1.x * sm * cw.z);
        const float r3 = act_bf16(f1.y * sm * cw.w);
        amax = fmaxf(amax, fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
    }
    const float blk_max = fmaxf(block_max_256(amax, s_red, warp, lane), 1e-12f);
    const float inv = 448.0f / blk_max;
    if (tid == 0) out_row_scales[m] = blk_max * (1.0f / 448.0f);
    for (int vi = tid; vi < vec_n; vi += 256) {
        const uint2 u = src2[vi];
        const float4 cw = __ldg(cw4 + vi);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        __nv_fp8x4_e4m3 q(make_float4(
            act_bf16(f0.x * sm * cw.x) * inv,
            act_bf16(f0.y * sm * cw.y) * inv,
            act_bf16(f1.x * sm * cw.z) * inv,
            act_bf16(f1.y * sm * cw.w) * inv));
        dst4[vi] = *reinterpret_cast<const uint32_t*>(&q);
    }
}

__global__ __launch_bounds__(256) void f32_to_bf16_vec_k(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t count) {
    const size_t vec_n = count >> 2;
    const float4* sv = reinterpret_cast<const float4*>(src);
    uint2* dv = reinterpret_cast<uint2*>(dst);
    const size_t step = static_cast<size_t>(gridDim.x) * 256;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < vec_n; i += step) {
        float4 f = sv[i];
        __nv_bfloat162 o0 = __floats2bfloat162_rn(f.x, f.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(f.z, f.w);
        dv[i] = {*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1)};
    }
    for (size_t i = (vec_n << 2) + static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < count; i += step) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

template <bool OUT_FP32>
__global__ __launch_bounds__(256) void dequant_f32_rowcol_k(
    const float* __restrict__ c_f32,
    const float* __restrict__ row_scales,
    const float* __restrict__ col_scales,
    void* __restrict__ out,
    int real_rows, int cols) {
    const int m = blockIdx.y;
    const int col4 = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (m >= real_rows || col4 >= cols) return;
    const float sm = row_scales[m];
    const float4 c = *reinterpret_cast<const float4*>(c_f32 + static_cast<size_t>(m) * cols + col4);
    const float4 sw = *reinterpret_cast<const float4*>(col_scales + col4);
    const float v0 = c.x * sm * sw.x;
    const float v1 = c.y * sm * sw.y;
    const float v2 = c.z * sm * sw.z;
    const float v3 = c.w * sm * sw.w;
    if constexpr (OUT_FP32) {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(m) * cols + col4) =
            make_float4(v0, v1, v2, v3);
    } else {
        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(m) * cols + col4) =
            {*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1)};
    }
}

// Single-launch 64-layer in-place winning-branch KV + DSpark Tap compaction (~5 us total!):
// Since win_nodes is strictly increasing (0 = win_nodes[0] < win_nodes[1] < ...), win_nodes[d] >= d for all d.
// Each warp owns a disjoint (layer, kv_head) or tap-column slice and iterates forward d = 1 .. accepted - 1,
// guaranteeing 100% race-free in-place compaction with zero temporary buffers!
__global__ __launch_bounds__(128) void compact_tree_kv_and_taps_k(
    const KvLayerCompactDesc* __restrict__ layers,
    int num_layers, int num_kv_heads, int past_len,
    const int32_t* __restrict__ win_nodes, int accepted,
    __nv_bfloat16* __restrict__ d_taps, int total_tap_dim) {
    const int global_warp = (blockIdx.x * 4) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int kv_warps = num_layers * num_kv_heads;

    if (global_warp < kv_warps) {
        const int l = global_warp / num_kv_heads;
        const int h = global_warp - l * num_kv_heads;
        const KvLayerCompactDesc desc = layers[l];
        const int cap = desc.cache_cap;
        const bool ring = (desc.is_local_ring != 0);

        for (int d = 1; d < accepted; ++d) {
            const int u = win_nodes[d];
            if (u == d) continue;
            const int src_slot = ring ? ((past_len + u) % cap) : (past_len + u);
            const int dst_slot = ring ? ((past_len + d) % cap) : (past_len + d);
            const size_t src_idx = static_cast<size_t>(h) * cap + src_slot;
            const size_t dst_idx = static_cast<size_t>(h) * cap + dst_slot;

            if (desc.k_fp8 != nullptr) {
                *reinterpret_cast<uint32_t*>(desc.k_fp8 + dst_idx * 128 + lane * 4) =
                    *reinterpret_cast<const uint32_t*>(desc.k_fp8 + src_idx * 128 + lane * 4);
                *reinterpret_cast<uint32_t*>(desc.v_fp8 + dst_idx * 128 + lane * 4) =
                    *reinterpret_cast<const uint32_t*>(desc.v_fp8 + src_idx * 128 + lane * 4);
                if (lane == 0) {
                    desc.k_scale[dst_idx] = desc.k_scale[src_idx];
                    desc.v_scale[dst_idx] = desc.v_scale[src_idx];
                }
            } else {
                *reinterpret_cast<uint2*>(desc.k_bf16 + dst_idx * 128 + lane * 4) =
                    *reinterpret_cast<const uint2*>(desc.k_bf16 + src_idx * 128 + lane * 4);
                *reinterpret_cast<uint2*>(desc.v_bf16 + dst_idx * 128 + lane * 4) =
                    *reinterpret_cast<const uint2*>(desc.v_bf16 + src_idx * 128 + lane * 4);
            }
        }
        return;
    }

    if (d_taps != nullptr && total_tap_dim > 0) {
        const int tap_warp = global_warp - kv_warps;
        const int col = (tap_warp * 32 + lane) * 8;  // uint4 = 8 BF16 elements per lane!
        if (col >= total_tap_dim) return;
        for (int d = 1; d < accepted; ++d) {
            const int u = win_nodes[d];
            if (u == d) continue;
            *reinterpret_cast<uint4*>(d_taps + static_cast<size_t>(d) * total_tap_dim + col) =
                *reinterpret_cast<const uint4*>(d_taps + static_cast<size_t>(u) * total_tap_dim + col);
        }
    }
}

}  // namespace

void ergo_embedding_lookup(const int32_t* token_ids, const void* embed_table, DType embed_dtype,
                           float* residual_out, int num_tokens, int hidden_size,
                           int vocab_start, int vocab_count, cudaStream_t stream) {
    embedding_lookup_k<<<num_tokens, 256, 0, stream>>>(
        token_ids, embed_table, embed_dtype == DType::FP32,
        residual_out, num_tokens, hidden_size, vocab_start, vocab_count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_rmsnorm_f32_to_bf16(const float* x_f32, const float* weight_f32, __nv_bfloat16* y_bf16,
                              int num_tokens, int hidden_size, float eps, cudaStream_t stream) {
    rmsnorm_f32_to_bf16_k<<<num_tokens, 256, 0, stream>>>(x_f32, weight_f32, y_bf16, hidden_size, eps);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_precompute_spherical_ab(const float* res_scale, float* alpha_out, float* beta_out,
                                  int hidden_size, cudaStream_t stream) {
    precompute_spherical_ab_k<<<(hidden_size + 255) / 256, 256, 0, stream>>>(
        res_scale, alpha_out, beta_out, hidden_size);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_spherical_residual_norm_ab(const __nv_bfloat16* branch_bf16, const float* residual_in,
                                     const float* post_w, const float* alpha_w, const float* beta_w,
                                     const float* next_w, const __nv_bfloat16* shared_bf16,
                                     const float* shared_scale, float* residual_out,
                                     __nv_bfloat16* next_out_bf16, int num_tokens, int hidden_size,
                                     float eps, cudaStream_t stream,
                                     void* next_out_fp8, float* next_out_fp8_scale, int fp8_padded_rows) {
    const int grid = (next_out_fp8 != nullptr && fp8_padded_rows > num_tokens) ? fp8_padded_rows : num_tokens;
    spherical_residual_norm_ab_k<<<grid, 256, 0, stream>>>(
        branch_bf16, residual_in, post_w, alpha_w, beta_w, next_w, shared_bf16, shared_scale,
        residual_out, next_out_bf16, num_tokens, hidden_size, eps,
        static_cast<__nv_fp8_e4m3*>(next_out_fp8), next_out_fp8_scale);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_router_gemm_smallm(const __nv_bfloat16* x, const __nv_bfloat16* gate_kernel,
                             float* router_logits, int T, int N, int K, cudaStream_t stream) {
    SPARK_CUDA_CHECK(cudaMemsetAsync(router_logits, 0, static_cast<size_t>(T) * N * sizeof(float), stream));
    const int k_splits = 16;
    dim3 grid(N / 64, k_splits);
    router_gemm_smallm_k<<<grid, 256, 0, stream>>>(x, gate_kernel, router_logits, T, N, K, k_splits);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_router_smallm_split_topk(const __nv_bfloat16* x, const __nv_bfloat16* gate_kernel,
                                   const float* router_bias, float* split_scratch,
                                   int32_t* top_ids, float* top_weights,
                                   int T, int N, int K, int top_k,
                                   float routed_scaling_factor, cudaStream_t stream) {
    dim3 grid(N / 64, 12);
    router_gemm_split12_k<<<grid, 256, 0, stream>>>(x, gate_kernel, split_scratch, T, N, K);
    sigmoid_topk_router_split12_k<<<T, 32, 0, stream>>>(
        split_scratch, router_bias, top_ids, top_weights, T, N, top_k, routed_scaling_factor);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_build_moe_tasks_gpu(const int32_t* top_ids, const Exl3ExpertTask* base_tasks,
                              Exl3ExpertTask* out_tasks, int32_t* out_pair_tok_ids,
                              int32_t* out_pair_slot_ids, int32_t* out_pair_task_idx,
                              int T, int top_k, int expert_start, int num_local_experts,
                              cudaStream_t stream) {
    build_moe_tasks_gpu_k<<<1, 256, 0, stream>>>(
        top_ids, base_tasks, out_tasks, out_pair_tok_ids, out_pair_slot_ids, out_pair_task_idx,
        T, top_k, expert_start, num_local_experts);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_build_prefill_moe_tiles_gpu(
    const int32_t* top_ids, const Exl3ExpertTask* base_tasks,
    Exl3ExpertTask* out_tasks, Exl3PrefillTile* out_tiles,
    int32_t* out_pair_tok_ids, int32_t* out_pair_slot_ids, int32_t* out_pair_task_idx,
    int T, int top_k, int expert_start, int num_local_experts,
    int tile_bm, int max_pairs_cap, int max_tiles_cap, cudaStream_t stream) {
    build_prefill_moe_tiles_gpu_k<<<1, 256, 0, stream>>>(
        top_ids, base_tasks, out_tasks, out_tiles,
        out_pair_tok_ids, out_pair_slot_ids, out_pair_task_idx,
        T, top_k, expert_start, num_local_experts, tile_bm, max_pairs_cap, max_tiles_cap);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_spherical_residual_norm(const __nv_bfloat16* branch_bf16, const float* residual_in,
                                  const float* post_w, const float* res_scale, const float* next_w,
                                  const __nv_bfloat16* shared_bf16, const float* shared_scale,
                                  float* residual_out, __nv_bfloat16* next_out_bf16,
                                  int num_tokens, int hidden_size, float eps, cudaStream_t stream) {
    spherical_residual_norm_k<<<num_tokens, 256, 0, stream>>>(
        branch_bf16, residual_in, post_w, res_scale, next_w, shared_bf16, shared_scale,
        residual_out, next_out_bf16, hidden_size, eps);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_qkv_norm_rope_cache(const __nv_bfloat16* qkv_packed, const float* q_norm_w,
                              const float* k_norm_w, const int32_t* positions,
                              __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                              int num_tokens, int num_q_heads, int num_kv_heads, int head_dim,
                              int cache_cap, bool is_local_ring, float eps, float rope_theta,
                              float global_qk_scale, cudaStream_t stream,
                              uint8_t* k_cache_fp8, half* k_scale,
                              uint8_t* v_cache_fp8, half* v_scale,
                              int tree_past_len) {
    dim3 grid(num_q_heads + 2 * num_kv_heads, num_tokens);
    qkv_norm_rope_cache_k<<<grid, 32, 0, stream>>>(
        qkv_packed, q_norm_w, k_norm_w, positions, q_out, k_cache, v_cache,
        num_q_heads, num_kv_heads, head_dim, cache_cap, is_local_ring,
        eps, rope_theta, global_qk_scale, k_cache_fp8, k_scale, v_cache_fp8, v_scale,
        tree_past_len);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_compact_tree_kv_and_taps(
    const KvLayerCompactDesc* layers, int num_layers, int num_kv_heads, int past_len,
    const int32_t* win_nodes, int accepted,
    __nv_bfloat16* d_taps, int total_tap_dim, cudaStream_t stream) {
    if (accepted <= 1) return;
    const int kv_warps = num_layers * num_kv_heads;
    const int tap_warps = (d_taps != nullptr && total_tap_dim > 0) ? ((total_tap_dim + 255) / 256) : 0;
    const int total_warps = kv_warps + tap_warps;
    const int blocks = (total_warps + 3) / 4;
    compact_tree_kv_and_taps_k<<<blocks, 128, 0, stream>>>(
        layers, num_layers, num_kv_heads, past_len, win_nodes, accepted, d_taps, total_tap_dim);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_sigmoid_topk_router(const float* router_logits, const float* router_bias,
                              int32_t* top_ids, float* top_weights,
                              int num_tokens, int num_experts, int top_k,
                              float routed_scaling_factor, cudaStream_t stream) {
    sigmoid_topk_router_k<<<num_tokens, 32, 0, stream>>>(
        router_logits, router_bias, top_ids, top_weights,
        num_tokens, num_experts, top_k, routed_scaling_factor);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_relu2_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int64_t count, cudaStream_t stream) {
    int64_t items = ((count & 7ll) == 0) ? (count >> 3) : count;
    int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((items + 255) / 256, 4096)));
    relu2_bf16_k<<<blocks, 256, 0, stream>>>(x, y, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_expert_rmsnorm_weighted_sum(const __nv_bfloat16* ey, const float* local_expert_norm_w,
                                      const int32_t* top_ids, const float* top_weights,
                                      __nv_bfloat16* out_bf16, int num_tokens, int hidden_size,
                                      int expert_start, int num_local_experts, int top_k,
                                      float eps, cudaStream_t stream) {
    expert_rmsnorm_weighted_sum_k<<<num_tokens, 256, 0, stream>>>(
        ey, local_expert_norm_w, top_ids, top_weights, out_bf16,
        hidden_size, expert_start, num_local_experts, top_k, eps);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void argmax_multirow_f32(const float* logits, int num_rows, int count, int vocab_offset,
                         float* out_pairs, cudaStream_t stream) {
    static DeviceBuffer s_pv, s_pi;
    size_t need = static_cast<size_t>(num_rows) * ARGMAX_BLKS;
    if (s_pv.bytes() < need * sizeof(float)) {
        s_pv.alloc(need * sizeof(float));
        s_pi.alloc(need * sizeof(int32_t));
    }
    dim3 grid1(ARGMAX_BLKS, num_rows);
    argmax_multirow_stage1_k<<<grid1, 256, 0, stream>>>(logits, count, s_pv.as<float>(), s_pi.as<int32_t>());
    argmax_multirow_stage2_k<<<num_rows, 32, 0, stream>>>(s_pv.as<float>(), s_pi.as<int32_t>(), vocab_offset, out_pairs);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void sample_multirow_summary_f32(const float* logits, int num_rows, int count, int vocab_offset,
                                 float inv_temp, uint64_t rng_seed, float* out_summaries,
                                 cudaStream_t stream) {
    static DeviceBuffer s_meta, s_tv, s_ti;
    const size_t need_meta = static_cast<size_t>(num_rows) * SAMP_BLKS * 4;
    const size_t need_top = static_cast<size_t>(num_rows) * SAMP_BLKS * SAMP_TOP_PER_BLK;
    if (s_meta.bytes() < need_meta * sizeof(float)) {
        s_meta.alloc(need_meta * sizeof(float));
        s_tv.alloc(need_top * sizeof(float));
        s_ti.alloc(need_top * sizeof(int32_t));
    }
    dim3 grid1(SAMP_BLKS, num_rows);
    sample_multirow_stage1_k<<<grid1, 256, 0, stream>>>(
        logits, count, vocab_offset, inv_temp, rng_seed,
        s_meta.as<float>(), s_tv.as<float>(), s_ti.as<int32_t>());
    sample_multirow_stage2_k<<<num_rows, 256, 0, stream>>>(
        s_meta.as<float>(), s_tv.as<float>(), s_ti.as<int32_t>(), inv_temp, out_summaries);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void argmax_f32(const float* logits, int count, int vocab_offset,
                float* out_val, int32_t* out_idx, cudaStream_t stream) {
    if (out_idx == reinterpret_cast<int32_t*>(out_val + 1) && (count & 3) == 0) {
        argmax_multirow_f32(logits, 1, count, vocab_offset, out_val, stream);
        return;
    }
    argmax_f32_k<<<1, 256, 0, stream>>>(logits, count, vocab_offset, out_val, out_idx);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void reduce_rank_order_bf16(const __nv_bfloat16* partials, __nv_bfloat16* dst,
                            int world_size, size_t count, cudaStream_t stream) {
    int blocks = static_cast<int>(std::min<size_t>((count + 255) / 256, 1024));
    reduce_rank_order_bf16_k<<<blocks, 256, 0, stream>>>(partials, dst, world_size, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void reduce_rank_order_f32(const float* partials, float* dst,
                           int world_size, size_t count, cudaStream_t stream) {
    int blocks = static_cast<int>(std::min<size_t>((count + 255) / 256, 1024));
    reduce_rank_order_f32_k<<<blocks, 256, 0, stream>>>(partials, dst, world_size, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_transpose_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                         int rows, int cols, cudaStream_t stream) {
    dim3 grid((cols + 31) / 32, (rows + 31) / 32);
    dim3 block(32, 8);
    transpose_bf16_k<<<grid, block, 0, stream>>>(src, dst, rows, cols);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_quant_bf16_to_fp8_per_row(const __nv_bfloat16* src, void* dst_fp8, float* row_scales,
                                    int real_rows, int padded_rows, int cols, cudaStream_t stream) {
    quant_bf16_to_fp8_per_row_k<<<padded_rows, 256, 0, stream>>>(
        src, static_cast<__nv_fp8_e4m3*>(dst_fp8), row_scales, real_rows, cols);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_dequant_f32_rowcol(const float* c_f32, const float* row_scales, const float* col_scales,
                             void* out, int real_rows, int cols, DType out_dtype, cudaStream_t stream) {
    dim3 grid(((cols / 4) + 255) / 256, real_rows);
    if (out_dtype == DType::FP32) {
        dequant_f32_rowcol_k<true><<<grid, 256, 0, stream>>>(c_f32, row_scales, col_scales, out, real_rows, cols);
    } else {
        dequant_f32_rowcol_k<false><<<grid, 256, 0, stream>>>(c_f32, row_scales, col_scales, out, real_rows, cols);
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_dequant_bf16_rowcol(const __nv_bfloat16* c_bf16, const float* row_scales, const float* col_scales,
                              __nv_bfloat16* out_bf16, int real_rows, int cols, bool apply_relu2, cudaStream_t stream) {
    dim3 grid(((cols / 8) + 255) / 256, real_rows);
    if (apply_relu2) {
        dequant_bf16_rowcol_k<true><<<grid, 256, 0, stream>>>(c_bf16, row_scales, col_scales, out_bf16, real_rows, cols);
    } else {
        dequant_bf16_rowcol_k<false><<<grid, 256, 0, stream>>>(c_bf16, row_scales, col_scales, out_bf16, real_rows, cols);
    }
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_dequant_bf16_relu2_quant_fp8(const __nv_bfloat16* c_bf16, const float* in_row_scales,
                                       const float* col_scales, void* out_fp8, float* out_row_scales,
                                       int real_rows, int padded_rows, int cols, cudaStream_t stream) {
    dequant_bf16_relu2_quant_fp8_k<<<padded_rows, 256, 0, stream>>>(
        c_bf16, in_row_scales, col_scales, static_cast<__nv_fp8_e4m3*>(out_fp8), out_row_scales, real_rows, cols);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

void ergo_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    size_t vecs = (count + 3) >> 2;
    int blocks = static_cast<int>(std::max<size_t>(1, std::min<size_t>((vecs + 255) / 256, 4096)));
    f32_to_bf16_vec_k<<<blocks, 256, 0, stream>>>(src, dst, count);
    SPARK_CUDA_CHECK(cudaGetLastError());
}

}  // namespace kernels
}  // namespace spark
