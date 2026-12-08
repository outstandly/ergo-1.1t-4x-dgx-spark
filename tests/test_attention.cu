// Unit test for Exact-BF16 Hybrid FlashAttention (local sliding-window 512 + global causal + Split-KV decode)
#include "spark/kernels.h"
#include "spark/types.h"

#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace spark;

static bool test_case(bool is_local_ring, int cache_cap, int past_len, int T, cudaStream_t stream) {
    const int Hq = 16, Hkv = 2, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::mt19937 rng(99 + past_len + T + (is_local_ring ? 1000 : 0));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<__nv_bfloat16> h_q(T * Hq * D);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(Hkv) * cache_cap * D);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(Hkv) * cache_cap * D);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

    DeviceBuffer d_q, d_k, d_v, d_o, d_sc;
    d_q.alloc(h_q.size() * 2);
    d_k.alloc(h_k.size() * 2);
    d_v.alloc(h_v.size() * 2);
    d_o.alloc(h_q.size() * 2);
    d_sc.alloc(32ull * 64ull * Hq * 130ull * 4);
    cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);

    kernels::hybrid_flash_attention_bf16(
        d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
        d_o.as<__nv_bfloat16>(), d_sc.as<float>(),
        T, past_len, Hq, Hkv, D, cache_cap, cache_cap, is_local_ring, scale, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got(h_q.size());
    cudaMemcpy(got.data(), d_o.data(), got.size() * 2, cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    int group = Hq / Hkv;
    for (int t = 0; t < T; ++t) {
        int q_pos = past_len + t;
        int kv_start = is_local_ring ? std::max(0, q_pos - cache_cap + 1) : 0;
        int kv_end = q_pos + 1;
        for (int qh = 0; qh < Hq; ++qh) {
            int kvh = qh / group;
            std::vector<double> scores(kv_end - kv_start);
            double smax = -1e30;
            for (int p = kv_start; p < kv_end; ++p) {
                int slot = is_local_ring ? (p % cache_cap) : p;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    double qv = __bfloat162float(h_q[(t * Hq + qh) * D + d]);
                    double kv = __bfloat162float(h_k[(static_cast<size_t>(kvh) * cache_cap + slot) * D + d]);
                    dot += qv * kv;
                }
                double s = dot * scale;
                scores[p - kv_start] = s;
                smax = std::max(smax, s);
            }
            double lsum = 0.0;
            for (auto& s : scores) { s = std::exp(s - smax); lsum += s; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int p = kv_start; p < kv_end; ++p) {
                    int slot = is_local_ring ? (p % cache_cap) : p;
                    double vv = __bfloat162float(h_v[(static_cast<size_t>(kvh) * cache_cap + slot) * D + d]);
                    acc += scores[p - kv_start] * vv;
                }
                double ref = acc / lsum;
                double g = __bfloat162float(got[(t * Hq + qh) * D + d]);
                max_err = std::max(max_err, std::abs(ref - g));
            }
        }
    }

    bool pass = max_err < 1.5e-2;
    std::printf("[%s] HybridFlashAttn (%s, cap=%d, past=%d, T=%d): max_err=%.4e\n",
                pass ? "PASS" : "FAIL", is_local_ring ? "local_ring" : "global",
                cache_cap, past_len, T, max_err);
    return pass;
}

static bool test_fp8_kv_case(int cache_cap, int past_len, int T, cudaStream_t stream) {
    const int Hq = 16, Hkv = 2, D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(777 + past_len + T);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<__nv_bfloat16> h_q(T * Hq * D);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(Hkv) * cache_cap * D);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(Hkv) * cache_cap * D);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

    // Quantize K and V per-(head, token) 128-dim row into E4M3 + FP16 scale
    std::vector<uint8_t> h_k8(h_k.size()), h_v8(h_v.size());
    std::vector<half> h_ks(static_cast<size_t>(Hkv) * cache_cap), h_vs(static_cast<size_t>(Hkv) * cache_cap);
    auto quant_rows = [&](const std::vector<__nv_bfloat16>& src, std::vector<uint8_t>& dst, std::vector<half>& sc) {
        for (size_t r = 0; r < sc.size(); ++r) {
            float amax = 1e-12f;
            for (int d = 0; d < D; ++d) amax = std::max(amax, std::abs(__bfloat162float(src[r * D + d])));
            sc[r] = __float2half(amax / 448.0f);
            float inv = 448.0f / amax;
            for (int d = 0; d < D; ++d) {
                __nv_fp8_e4m3 q(__bfloat162float(src[r * D + d]) * inv);
                dst[r * D + d] = *reinterpret_cast<uint8_t*>(&q);
            }
        }
    };
    quant_rows(h_k, h_k8, h_ks);
    quant_rows(h_v, h_v8, h_vs);

    DeviceBuffer d_q, d_k_bf, d_v_bf, d_k8, d_v8, d_ks, d_vs, d_o_ref, d_o_fp8, d_sc;
    d_q.alloc(h_q.size() * 2);
    d_k_bf.alloc(h_k.size() * 2); d_v_bf.alloc(h_v.size() * 2);
    d_k8.alloc(h_k8.size()); d_v8.alloc(h_v8.size());
    d_ks.alloc(h_ks.size() * 2); d_vs.alloc(h_vs.size() * 2);
    d_o_ref.alloc(h_q.size() * 2); d_o_fp8.alloc(h_q.size() * 2);
    d_sc.alloc(32ull * 64ull * Hq * 130ull * 4);

    cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k_bf.data(), h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_bf.data(), h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k8.data(), h_k8.data(), h_k8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v8.data(), h_v8.data(), h_v8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ks.data(), h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs.data(), h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice);

    kernels::hybrid_flash_attention_bf16(
        d_q.as<__nv_bfloat16>(), d_k_bf.as<__nv_bfloat16>(), d_v_bf.as<__nv_bfloat16>(),
        d_o_ref.as<__nv_bfloat16>(), d_sc.as<float>(),
        T, past_len, Hq, Hkv, D, cache_cap, cache_cap, false, scale, stream);
    kernels::hybrid_flash_attention_bf16(
        d_q.as<__nv_bfloat16>(), nullptr, nullptr,
        d_o_fp8.as<__nv_bfloat16>(), d_sc.as<float>(),
        T, past_len, Hq, Hkv, D, cache_cap, cache_cap, false, scale, stream,
        d_k8.as<uint8_t>(), d_ks.as<half>(), d_v8.as<uint8_t>(), d_vs.as<half>());
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> ref(h_q.size()), got(h_q.size());
    cudaMemcpy(ref.data(), d_o_ref.data(), ref.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), d_o_fp8.data(), got.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0.0, nr = 0.0, ng = 0.0, max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = __bfloat162float(ref[i]);
        double g = __bfloat162float(got[i]);
        dot += r * g; nr += r * r; ng += g * g;
        max_err = std::max(max_err, std::abs(r - g));
    }
    double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
    bool pass = (cos_sim > 0.9995) && (max_err < 3e-2);
    std::printf("[%s] HybridFlashAttn FP8-KV (past=%d, T=%d): cos=%.6f max_err=%.4e\n",
                pass ? "PASS" : "FAIL", past_len, T, cos_sim, max_err);
    return pass;
}

static bool test_tree_mask_and_compact(bool is_local_ring, cudaStream_t stream) {
    const int Hq = 16, Hkv = 2, D = 128;
    const int cache_cap = 2048, window_size = 512, past_len = 1300, T = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    // Branched 16-node speculative tree:
    //   0 (root) -> {1, 2, 3}
    //   1 -> {4, 5}, 2 -> {6}, 3 -> {7}
    //   4 -> {8}, 5 -> {9, 10}, 6 -> {11}
    //   9 -> {12}, 10 -> {13}, 12 -> {14}, 14 -> {15}
    const int32_t parents[16] = {-1, 0, 0, 0, 1, 1, 2, 3, 4, 5, 5, 6, 9, 10, 12, 14};
    int32_t depths[16] = {};
    int32_t q_pos[16] = {};
    uint32_t masks[16] = {};
    for (int u = 0; u < T; ++u) {
        depths[u] = (parents[u] < 0) ? 0 : (depths[parents[u]] + 1);
        q_pos[u] = past_len + depths[u];
        masks[u] = (parents[u] < 0) ? 1u : (masks[parents[u]] | (1u << u));
    }

    std::mt19937 rng(777 + (is_local_ring ? 33 : 0));
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::vector<__nv_bfloat16> h_q(T * Hq * D);
    std::vector<__nv_bfloat16> h_k(static_cast<size_t>(Hkv) * cache_cap * D);
    std::vector<__nv_bfloat16> h_v(static_cast<size_t>(Hkv) * cache_cap * D);
    for (auto& x : h_q) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16_rn(dist(rng));

    DeviceBuffer d_q, d_k, d_v, d_o, d_sc, d_masks, d_qpos;
    d_q.alloc(h_q.size() * 2);
    d_k.alloc(h_k.size() * 2);
    d_v.alloc(h_v.size() * 2);
    d_o.alloc(h_q.size() * 2);
    d_sc.alloc(32ull * 64ull * Hq * 130ull * 4);
    d_masks.alloc(T * sizeof(uint32_t));
    d_qpos.alloc(T * sizeof(int32_t));
    cudaMemcpy(d_q.data(), h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k.data(), h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v.data(), h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_masks.data(), masks, T * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qpos.data(), q_pos, T * sizeof(int32_t), cudaMemcpyHostToDevice);

    kernels::hybrid_flash_attention_bf16(
        d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
        d_o.as<__nv_bfloat16>(), d_sc.as<float>(),
        T, past_len, Hq, Hkv, D, cache_cap, window_size, is_local_ring, scale, stream,
        nullptr, nullptr, nullptr, nullptr,
        d_masks.as<uint32_t>(), d_qpos.as<int32_t>());
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got(h_q.size());
    cudaMemcpy(got.data(), d_o.data(), got.size() * 2, cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    const int group = Hq / Hkv;
    for (int t = 0; t < T; ++t) {
        const int kv_start = is_local_ring ? std::max(0, q_pos[t] - window_size + 1) : 0;
        std::vector<int> valid_p;
        for (int p = kv_start; p < past_len; ++p) valid_p.push_back(p);
        for (int u = 0; u < T; ++u) {
            if ((masks[t] >> u) & 1u) valid_p.push_back(past_len + u);
        }
        for (int qh = 0; qh < Hq; ++qh) {
            int kvh = qh / group;
            std::vector<double> scores(valid_p.size());
            double smax = -1e30;
            for (size_t idx = 0; idx < valid_p.size(); ++idx) {
                int p = valid_p[idx];
                int slot = is_local_ring ? (p % cache_cap) : p;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    double qv = __bfloat162float(h_q[(t * Hq + qh) * D + d]);
                    double kv = __bfloat162float(h_k[(static_cast<size_t>(kvh) * cache_cap + slot) * D + d]);
                    dot += qv * kv;
                }
                scores[idx] = dot * scale;
                smax = std::max(smax, scores[idx]);
            }
            double lsum = 0.0;
            std::vector<double> out_d(D, 0.0);
            for (size_t idx = 0; idx < valid_p.size(); ++idx) {
                double w = std::exp(scores[idx] - smax);
                lsum += w;
                int slot = is_local_ring ? (valid_p[idx] % cache_cap) : valid_p[idx];
                for (int d = 0; d < D; ++d) {
                    out_d[d] += w * __bfloat162float(h_v[(static_cast<size_t>(kvh) * cache_cap + slot) * D + d]);
                }
            }
            for (int d = 0; d < D; ++d) {
                double ref_v = __bfloat162float(__float2bfloat16_rn(static_cast<float>(out_d[d] / lsum)));
                double got_v = __bfloat162float(got[(t * Hq + qh) * D + d]);
                max_err = std::max(max_err, std::abs(ref_v - got_v));
            }
        }
    }

    // Also test in-place KV + tap compaction along non-spine winning path [0, 1, 5, 9, 12, 14, 15]!
    const int32_t win[7] = {0, 1, 5, 9, 12, 14, 15};
    const int tap_dim = 512;
    std::vector<__nv_bfloat16> h_taps(T * tap_dim);
    for (size_t i = 0; i < h_taps.size(); ++i) h_taps[i] = __float2bfloat16_rn(static_cast<float>(i % 97) * 0.01f);

    DeviceBuffer d_win, d_taps, d_desc;
    d_win.alloc(sizeof(win));
    d_taps.alloc(h_taps.size() * 2);
    kernels::KvLayerCompactDesc desc{
        d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
        nullptr, nullptr, nullptr, nullptr, cache_cap, is_local_ring ? 1 : 0
    };
    d_desc.alloc(sizeof(desc));
    cudaMemcpy(d_win.data(), win, sizeof(win), cudaMemcpyHostToDevice);
    cudaMemcpy(d_taps.data(), h_taps.data(), h_taps.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_desc.data(), &desc, sizeof(desc), cudaMemcpyHostToDevice);

    kernels::ergo_compact_tree_kv_and_taps(
        d_desc.as<kernels::KvLayerCompactDesc>(), 1, Hkv, past_len,
        d_win.as<int32_t>(), 7, d_taps.as<__nv_bfloat16>(), tap_dim, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_k(h_k.size()), got_taps(h_taps.size());
    cudaMemcpy(got_k.data(), d_k.data(), got_k.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_taps.data(), d_taps.data(), got_taps.size() * 2, cudaMemcpyDeviceToHost);

    bool compact_ok = true;
    for (int d = 0; d < 7; ++d) {
        int u = win[d];
        int src_s = is_local_ring ? ((past_len + u) % cache_cap) : (past_len + u);
        int dst_s = is_local_ring ? ((past_len + d) % cache_cap) : (past_len + d);
        for (int h = 0; h < Hkv; ++h) {
            for (int c = 0; c < D; ++c) {
                if (__bfloat162float(got_k[(static_cast<size_t>(h) * cache_cap + dst_s) * D + c]) !=
                    __bfloat162float(h_k[(static_cast<size_t>(h) * cache_cap + src_s) * D + c])) {
                    compact_ok = false;
                }
            }
        }
        for (int c = 0; c < tap_dim; ++c) {
            if (__bfloat162float(got_taps[d * tap_dim + c]) != __bfloat162float(h_taps[u * tap_dim + c])) {
                compact_ok = false;
            }
        }
    }

    bool pass = (max_err < 2e-2) && compact_ok;
    std::printf("[%s] TreeMask+Compact (%s, past=%d, T=%d): max_err=%.4e compact=%d\n",
                pass ? "PASS" : "FAIL", is_local_ring ? "local_ring" : "global", past_len, T, max_err, compact_ok ? 1 : 0);
    return pass;
}

int main() {
    cudaStream_t stream;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));
    bool ok = true;
    ok &= test_case(true, 512, 0, 128, stream);     // Local prefill within window
    ok &= test_case(true, 512, 700, 64, stream);    // Local prefill wrapped around ring buffer!
    ok &= test_case(true, 512, 1234, 1, stream);    // Local Split-KV decode wrapped around ring!
    ok &= test_case(false, 4096, 0, 128, stream);   // Global prefill
    ok &= test_case(false, 4096, 2048, 1, stream);  // Global Split-KV decode across 2049 tokens!
    ok &= test_case(false, 4096, 2048, 21, stream); // Global Block-20 GQA8 NW=8 verify!
    ok &= test_fp8_kv_case(4096, 2048, 1, stream);
    ok &= test_fp8_kv_case(4096, 2048, 9, stream);
    ok &= test_fp8_kv_case(4096, 2048, 21, stream);
    ok &= test_fp8_kv_case(4096, 0, 128, stream);
    ok &= test_tree_mask_and_compact(true, stream);
    ok &= test_tree_mask_and_compact(false, stream);
    cudaStreamDestroy(stream);
    if (!ok) return 1;
    std::printf("ALL HYBRID FLASH ATTENTION TESTS PASSED!\n");
    return 0;
}
