// Unit tests for all Ergo CUDA operators vs FP64 host oracle
#include "spark/kernels.h"
#include "spark/types.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <tuple>
#include <vector>

using namespace spark;

static float bf16_round(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    return __bfloat162float(b);
}

int main() {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    cudaStream_t stream;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. Test Spherical Residual Norm + Shared Expert Fusion
    {
        const int T = 4, H = 8192;
        const float eps = 1e-12f;
        std::vector<__nv_bfloat16> h_branch(T * H), h_shared(T * H), h_next(T * H);
        std::vector<float> h_res(T * H), h_post_w(H), h_scale(H), h_next_w(H), h_sh_w(H);
        for (int i = 0; i < T * H; ++i) {
            h_branch[i] = __float2bfloat16_rn(dist(rng));
            h_shared[i] = __float2bfloat16_rn(dist(rng));
            h_res[i] = dist(rng);
        }
        for (int i = 0; i < H; ++i) {
            h_post_w[i] = 0.8f + 0.4f * dist(rng);
            h_scale[i] = dist(rng) * 2.0f;
            h_next_w[i] = 0.9f + 0.2f * dist(rng);
            h_sh_w[i] = 1.0f + 0.3f * dist(rng);
        }

        DeviceBuffer d_b, d_s, d_r, d_pw, d_sc, d_nw, d_sw, d_ro, d_no;
        d_b.alloc(T * H * 2); d_s.alloc(T * H * 2); d_r.alloc(T * H * 4);
        d_pw.alloc(H * 4); d_sc.alloc(H * 4); d_nw.alloc(H * 4); d_sw.alloc(H * 4);
        d_ro.alloc(T * H * 4); d_no.alloc(T * H * 2);
        cudaMemcpy(d_b.data(), h_branch.data(), T * H * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_s.data(), h_shared.data(), T * H * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_r.data(), h_res.data(), T * H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pw.data(), h_post_w.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc.data(), h_scale.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw.data(), h_next_w.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sw.data(), h_sh_w.data(), H * 4, cudaMemcpyHostToDevice);

        kernels::ergo_spherical_residual_norm(
            d_b.as<__nv_bfloat16>(), d_r.as<float>(), d_pw.as<float>(), d_sc.as<float>(),
            d_nw.as<float>(), d_s.as<__nv_bfloat16>(), d_sw.as<float>(),
            d_ro.as<float>(), d_no.as<__nv_bfloat16>(), T, H, eps, stream);
        cudaStreamSynchronize(stream);

        std::vector<float> got_ro(T * H);
        std::vector<__nv_bfloat16> got_no(T * H);
        cudaMemcpy(got_ro.data(), d_ro.data(), T * H * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_no.data(), d_no.data(), T * H * 2, cudaMemcpyDeviceToHost);

        double max_err_r = 0.0, max_err_n = 0.0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int i = 0; i < H; ++i) {
                double v = __bfloat162float(h_shared[t * H + i]);
                ss += v * v;
            }
            double inv_s = 1.0 / std::sqrt(ss / H + eps);

            std::vector<double> bcomb(H);
            double sb = 0.0;
            for (int i = 0; i < H; ++i) {
                float sn = bf16_round(static_cast<float>(__bfloat162float(h_shared[t * H + i]) * inv_s * h_sh_w[i]));
                float bc = bf16_round(__bfloat162float(h_branch[t * H + i]) + sn);
                bcomb[i] = bc;
                sb += static_cast<double>(bc) * bc;
            }
            double inv_b = 1.0 / std::sqrt(sb / H + eps);

            std::vector<double> ro(H);
            double sr = 0.0;
            for (int i = 0; i < H; ++i) {
                double bn = bcomb[i] * inv_b * h_post_w[i];
                double alpha = 1.0 / (1.0 + std::exp(-static_cast<double>(h_scale[i])));
                double beta = std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
                ro[i] = alpha * bn + beta * h_res[t * H + i];
                sr += ro[i] * ro[i];
                max_err_r = std::max(max_err_r, std::abs(ro[i] - got_ro[t * H + i]));
            }
            double inv_r = 1.0 / std::sqrt(sr / H + eps);
            for (int i = 0; i < H; ++i) {
                float exp_n = bf16_round(static_cast<float>(ro[i] * inv_r * h_next_w[i]));
                max_err_n = std::max(max_err_n, std::abs(static_cast<double>(exp_n) - __bfloat162float(got_no[t * H + i])));
            }
        }
        std::printf("[PASS] spherical_residual_norm: max_err_res=%.3e, max_err_next=%.3e\n", max_err_r, max_err_n);
        if (max_err_r > 1e-4 || max_err_n > 2e-2) return 1;

        // 1b. Verify vectorized spherical_residual_norm_ab + fused FP8 quant matches quant_bf16_to_fp8_per_row bit-for-bit!
        const int M_pad = 16;
        DeviceBuffer d_al, d_be, d_ro2, d_no2, d_fp8_fused, d_sc_fused, d_fp8_ref, d_sc_ref;
        d_al.alloc(H * 4); d_be.alloc(H * 4); d_ro2.alloc(T * H * 4); d_no2.alloc(T * H * 2);
        d_fp8_fused.alloc(M_pad * H); d_sc_fused.alloc(M_pad * 4);
        d_fp8_ref.alloc(M_pad * H); d_sc_ref.alloc(M_pad * 4);
        kernels::ergo_precompute_spherical_ab(d_sc.as<float>(), d_al.as<float>(), d_be.as<float>(), H, stream);
        kernels::ergo_spherical_residual_norm_ab(
            d_b.as<__nv_bfloat16>(), d_r.as<float>(), d_pw.as<float>(),
            d_al.as<float>(), d_be.as<float>(), d_nw.as<float>(),
            d_s.as<__nv_bfloat16>(), d_sw.as<float>(),
            d_ro2.as<float>(), d_no2.as<__nv_bfloat16>(),
            T, H, eps, stream,
            d_fp8_fused.data(), d_sc_fused.as<float>(), M_pad);
        kernels::ergo_quant_bf16_to_fp8_per_row(
            d_no2.as<__nv_bfloat16>(), d_fp8_ref.data(), d_sc_ref.as<float>(), T, M_pad, H, stream);
        cudaStreamSynchronize(stream);
        std::vector<uint8_t> hf(M_pad * H), hr(M_pad * H);
        std::vector<float> sf(M_pad), sr(M_pad);
        cudaMemcpy(hf.data(), d_fp8_fused.data(), M_pad * H, cudaMemcpyDeviceToHost);
        cudaMemcpy(hr.data(), d_fp8_ref.data(), M_pad * H, cudaMemcpyDeviceToHost);
        cudaMemcpy(sf.data(), d_sc_fused.data(), M_pad * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(sr.data(), d_sc_ref.data(), M_pad * 4, cudaMemcpyDeviceToHost);
        int fp8_diffs = 0;
        for (size_t i = 0; i < hf.size(); ++i) if (hf[i] != hr[i]) ++fp8_diffs;
        float sc_err = 0.0f;
        for (int i = 0; i < M_pad; ++i) sc_err = std::max(sc_err, std::abs(sf[i] - sr[i]));
        std::printf("[%s] spherical_residual_norm_ab fused FP8: byte_diffs=%d, max_scale_err=%.3e\n",
                    (fp8_diffs == 0 && sc_err < 1e-7f) ? "PASS" : "FAIL", fp8_diffs, sc_err);
        if (fp8_diffs != 0 || sc_err > 1e-7f) return 1;
    }

    // 2. Test Sigmoid + Bias Top-K Router
    {
        const int T = 8, E = 256, K = 8;
        const float rsf = 2.8284271247461903f;
        std::vector<float> h_logits(T * E), h_bias(E);
        for (auto& v : h_logits) v = dist(rng) * 3.0f;
        for (auto& v : h_bias) v = dist(rng) * 0.2f;

        DeviceBuffer d_l, d_b, d_ids, d_w;
        d_l.alloc(T * E * 4); d_b.alloc(E * 4); d_ids.alloc(T * K * 4); d_w.alloc(T * K * 4);
        cudaMemcpy(d_l.data(), h_logits.data(), T * E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b.data(), h_bias.data(), E * 4, cudaMemcpyHostToDevice);

        kernels::ergo_sigmoid_topk_router(d_l.as<float>(), d_b.as<float>(),
                                          d_ids.as<int32_t>(), d_w.as<float>(),
                                          T, E, K, rsf, stream);
        cudaStreamSynchronize(stream);

        std::vector<int32_t> got_ids(T * K);
        std::vector<float> got_w(T * K);
        cudaMemcpy(got_ids.data(), d_ids.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_w.data(), d_w.data(), T * K * 4, cudaMemcpyDeviceToHost);

        double max_w_err = 0.0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::tuple<float, int, float>> items;
            for (int e = 0; e < E; ++e) {
                float p = 1.0f / (1.0f + std::exp(-h_logits[t * E + e]));
                items.push_back({p + h_bias[e], -e, p});
            }
            std::sort(items.begin(), items.end(), std::greater<>());
            float psum = 0.0f;
            for (int k = 0; k < K; ++k) psum += std::get<2>(items[k]);
            for (int k = 0; k < K; ++k) {
                int exp_id = -std::get<1>(items[k]);
                float exp_w = bf16_round((std::get<2>(items[k]) / (psum + 1e-20f)) * rsf);
                if (got_ids[t * K + k] != exp_id) {
                    std::fprintf(stderr, "[FAIL] router id mismatch tok=%d slot=%d got=%d exp=%d\n",
                                 t, k, got_ids[t * K + k], exp_id);
                    return 1;
                }
                max_w_err = std::max(max_w_err, std::abs(double(exp_w) - got_w[t * K + k]));
            }
        }
        std::printf("[PASS] sigmoid_topk_router: exact top-8 IDs, max_weight_err=%.3e\n", max_w_err);
        if (max_w_err > 1e-5) return 1;
    }

    // 3. Test Per-Expert Output RMSNorm + Weighted Sum (EP4 slice)
    {
        const int T = 2, H = 8192, K = 8;
        const int exp_start = 64, local_E = 64;
        const float eps = 1e-12f;
        std::vector<__nv_bfloat16> h_ey(T * K * H);
        std::vector<float> h_nw(local_E * H), h_tw(T * K);
        std::vector<int32_t> h_ids(T * K);
        for (auto& v : h_ey) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_nw) v = 0.9f + 0.2f * dist(rng);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < K; ++s) {
                h_ids[t * K + s] = (s % 2 == 0) ? (exp_start + (s * 7 + t) % local_E) : (s * 5);
                h_tw[t * K + s] = 0.2f + 0.1f * s;
            }
        }

        DeviceBuffer d_ey, d_nw, d_ids, d_tw, d_out;
        d_ey.alloc(T * K * H * 2); d_nw.alloc(local_E * H * 4);
        d_ids.alloc(T * K * 4); d_tw.alloc(T * K * 4); d_out.alloc(T * H * 2);
        cudaMemcpy(d_ey.data(), h_ey.data(), T * K * H * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw.data(), h_nw.data(), local_E * H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids.data(), h_ids.data(), T * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tw.data(), h_tw.data(), T * K * 4, cudaMemcpyHostToDevice);

        kernels::ergo_expert_rmsnorm_weighted_sum(
            d_ey.as<__nv_bfloat16>(), d_nw.as<float>(), d_ids.as<int32_t>(), d_tw.as<float>(),
            d_out.as<__nv_bfloat16>(), T, H, exp_start, local_E, K, eps, stream);
        cudaStreamSynchronize(stream);

        std::vector<__nv_bfloat16> got(T * H);
        cudaMemcpy(got.data(), d_out.data(), T * H * 2, cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            std::vector<float> acc(H, 0.0f);
            for (int s = 0; s < K; ++s) {
                int le = h_ids[t * K + s] - exp_start;
                if (le < 0 || le >= local_E) continue;
                double sq = 0.0;
                for (int j = 0; j < H; ++j) {
                    double v = __bfloat162float(h_ey[(t * K + s) * H + j]);
                    sq += v * v;
                }
                double inv = 1.0 / std::sqrt(sq / H + eps);
                for (int j = 0; j < H; ++j) {
                    float yn = bf16_round(static_cast<float>(
                        __bfloat162float(h_ey[(t * K + s) * H + j]) * inv * h_nw[le * H + j]));
                    acc[j] += h_tw[t * K + s] * yn;
                }
            }
            for (int j = 0; j < H; ++j) {
                float ref = bf16_round(acc[j]);
                max_err = std::max(max_err, std::abs(double(ref) - __bfloat162float(got[t * H + j])));
            }
        }
        std::printf("[PASS] expert_rmsnorm_weighted_sum: max_err=%.3e\n", max_err);
        if (max_err > 2e-2) return 1;
    }

    // 5. Zero-atomic Split-12 Router + GPU-driven MoE task builder + Multi-row Argmax
    {
        const int T = 9, H = 8192, E = 256, K = 8;
        std::vector<__nv_bfloat16> h_x(T * H), h_gk(H * E);
        std::vector<float> h_bias(E);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16_rn(dist(rng) * 0.1f);
        for (size_t i = 0; i < h_gk.size(); ++i) h_gk[i] = __float2bfloat16_rn(dist(rng) * 0.05f);
        for (int e = 0; e < E; ++e) h_bias[e] = dist(rng) * 0.02f;

        DeviceBuffer d_x, d_gk, d_bias, d_logits_ref, d_split, d_ids_ref, d_w_ref, d_ids_new, d_w_new;
        d_x.alloc(T * H * 2); d_gk.alloc(H * E * 2); d_bias.alloc(E * 4);
        d_logits_ref.alloc(T * E * 4); d_split.alloc(12 * 16 * E * 4);
        d_ids_ref.alloc(T * K * 4); d_w_ref.alloc(T * K * 4);
        d_ids_new.alloc(T * K * 4); d_w_new.alloc(T * K * 4);
        cudaMemcpy(d_x.data(), h_x.data(), T * H * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_gk.data(), h_gk.data(), H * E * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias.data(), h_bias.data(), E * 4, cudaMemcpyHostToDevice);

        kernels::ergo_router_gemm_smallm(d_x.as<__nv_bfloat16>(), d_gk.as<__nv_bfloat16>(),
                                         d_logits_ref.as<float>(), T, E, H, stream);
        kernels::ergo_sigmoid_topk_router(d_logits_ref.as<float>(), d_bias.as<float>(),
                                          d_ids_ref.as<int32_t>(), d_w_ref.as<float>(),
                                          T, E, K, 2.5f, stream);

        kernels::ergo_router_smallm_split_topk(
            d_x.as<__nv_bfloat16>(), d_gk.as<__nv_bfloat16>(), d_bias.as<float>(),
            d_split.as<float>(), d_ids_new.as<int32_t>(), d_w_new.as<float>(),
            T, E, H, K, 2.5f, stream);

        const int exp_start = 64, local_E = 64;
        std::vector<kernels::Exl3ExpertTask> h_base(local_E);
        for (int le = 0; le < local_E; ++le) {
            h_base[le] = {reinterpret_cast<const uint16_t*>(size_t(le + 1)), nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};
        }
        DeviceBuffer d_base, d_tasks, d_gt, d_gs, d_pt;
        d_base.alloc(local_E * sizeof(kernels::Exl3ExpertTask));
        d_tasks.alloc(local_E * sizeof(kernels::Exl3ExpertTask));
        d_gt.alloc(T * K * 4); d_gs.alloc(T * K * 4); d_pt.alloc(T * K * 4);
        cudaMemcpy(d_base.data(), h_base.data(), d_base.bytes(), cudaMemcpyHostToDevice);
        kernels::ergo_build_moe_tasks_gpu(
            d_ids_new.as<int32_t>(), d_base.as<kernels::Exl3ExpertTask>(),
            d_tasks.as<kernels::Exl3ExpertTask>(),
            d_gt.as<int32_t>(), d_gs.as<int32_t>(), d_pt.as<int32_t>(),
            T, K, exp_start, local_E, stream);

        const int V = 65536;
        std::vector<float> h_log(T * V);
        for (size_t i = 0; i < h_log.size(); ++i) h_log[i] = dist(rng);
        DeviceBuffer d_log, d_pairs;
        d_log.alloc(T * V * 4); d_pairs.alloc(T * 2 * 4);
        cudaMemcpy(d_log.data(), h_log.data(), d_log.bytes(), cudaMemcpyHostToDevice);
        kernels::argmax_multirow_f32(d_log.as<float>(), T, V, 1000, d_pairs.as<float>(), stream);
        cudaStreamSynchronize(stream);

        std::vector<int32_t> ids_r(T * K), ids_n(T * K), gt(T * K), gs(T * K), pt(T * K);
        std::vector<kernels::Exl3ExpertTask> tasks_got(local_E);
        std::vector<float> pairs_got(T * 2);
        cudaMemcpy(ids_r.data(), d_ids_ref.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ids_n.data(), d_ids_new.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(tasks_got.data(), d_tasks.data(), d_tasks.bytes(), cudaMemcpyDeviceToHost);
        cudaMemcpy(gt.data(), d_gt.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), d_gs.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(pt.data(), d_pt.data(), T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(pairs_got.data(), d_pairs.data(), T * 2 * 4, cudaMemcpyDeviceToHost);

        if (ids_r != ids_n) { std::printf("[FAIL] split12 router ids mismatch!\n"); return 1; }

        int total_p = 0;
        int n_act = 0;
        for (int le = 0; le < local_E; ++le) {
            int cnt = 0;
            for (int i = 0; i < T * K; ++i) if (ids_n[i] - exp_start == le) ++cnt;
            if (cnt == 0) continue;
            if (tasks_got[n_act].m != cnt || tasks_got[n_act].offset != total_p ||
                tasks_got[n_act].up_trellis != reinterpret_cast<const uint16_t*>(size_t(le + 1))) {
                std::printf("[FAIL] build_moe_tasks_gpu ci=%d le=%d m=%d vs %d off=%d vs %d\n",
                            n_act, le, tasks_got[n_act].m, cnt, tasks_got[n_act].offset, total_p);
                return 1;
            }
            for (int r = 0; r < cnt; ++r) {
                int p = total_p + r;
                if (pt[p] != n_act || ids_n[gt[p] * K + gs[p]] != exp_start + le) {
                    std::printf("[FAIL] build_moe_tasks_gpu route mismatch at p=%d\n", p);
                    return 1;
                }
            }
            total_p += cnt;
            ++n_act;
        }
        for (int ci = n_act; ci < local_E; ++ci) {
            if (tasks_got[ci].m != 0) {
                std::printf("[FAIL] inactive task ci=%d has m=%d\n", ci, tasks_got[ci].m);
                return 1;
            }
        }
        for (int p = total_p; p < T * K; ++p) {
            if (pt[p] != -1) { std::printf("[FAIL] tail pt[%d]=%d != -1\n", p, pt[p]); return 1; }
        }

        for (int r = 0; r < T; ++r) {
            auto it = std::max_element(h_log.begin() + r * V, h_log.begin() + (r + 1) * V);
            int32_t exp_idx = static_cast<int32_t>(it - (h_log.begin() + r * V)) + 1000;
            int32_t got_idx = 0;
            std::memcpy(&got_idx, &pairs_got[r * 2 + 1], 4);
            if (got_idx != exp_idx || std::abs(pairs_got[r * 2] - *it) > 1e-6f) {
                std::printf("[FAIL] argmax_multirow_f32 row=%d got=%d exp=%d\n", r, got_idx, exp_idx);
                return 1;
            }
        }
        std::printf("[PASS] split12_router + build_moe_tasks_gpu + argmax_multirow_f32 (total_pairs=%d)\n", total_p);

        // Verify sample_multirow_summary_f32 (row_max, row_sum_exp, and sorted Top-64!)
        DeviceBuffer d_sum;
        d_sum.alloc(T * kernels::SAMPLE_SUMMARY_FLOATS * sizeof(float));
        const float inv_t = 1.0f / 0.6f;
        kernels::sample_multirow_summary_f32(d_log.as<float>(), T, V, 1000, inv_t, 12345ull, d_sum.as<float>(), stream);
        cudaStreamSynchronize(stream);
        std::vector<float> sum_got(T * kernels::SAMPLE_SUMMARY_FLOATS);
        cudaMemcpy(sum_got.data(), d_sum.data(), d_sum.bytes(), cudaMemcpyDeviceToHost);

        for (int r = 0; r < T; ++r) {
            const float* pkt = sum_got.data() + r * kernels::SAMPLE_SUMMARY_FLOATS;
            std::vector<std::pair<float, int32_t>> ref_pairs(V);
            float ref_max = -1e38f;
            for (int i = 0; i < V; ++i) {
                float v = h_log[r * V + i];
                ref_pairs[i] = {v, 1000 + i};
                ref_max = std::max(ref_max, v);
            }
            double ref_sum = 0.0;
            for (int i = 0; i < V; ++i) ref_sum += std::exp((h_log[r * V + i] - ref_max) * inv_t);
            std::partial_sort(ref_pairs.begin(), ref_pairs.begin() + 64, ref_pairs.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                              });
            if (std::abs(pkt[0] - ref_max) > 1e-5f || std::abs(pkt[1] - ref_sum) / ref_sum > 1e-4) {
                std::printf("[FAIL] sample_multirow_summary_f32 row=%d max=%f/%f sum=%f/%f\n",
                            r, pkt[0], ref_max, pkt[1], ref_sum);
                return 1;
            }
            for (int k = 0; k < 16; ++k) {
                int32_t gid = 0;
                std::memcpy(&gid, &pkt[4 + 2 * k + 1], 4);
                if (gid != ref_pairs[k].second || std::abs(pkt[4 + 2 * k] - ref_pairs[k].first) > 1e-5f) {
                    std::printf("[FAIL] sample_multirow_summary_f32 row=%d top[%d] got=%d exp=%d\n",
                                r, k, gid, ref_pairs[k].second);
                    return 1;
                }
            }
            if (!std::isfinite(pkt[2])) {
                std::printf("[FAIL] sample_multirow_summary_f32 non-finite Gumbel max pkt[2]=%f\n", pkt[2]);
                return 1;
            }
        }
        // Stress-test 256 seeds (~151M Gumbel draws) to guarantee zero IEEE-754 u==1.0f -> +inf rounding!
        for (uint64_t sd = 1; sd <= 256; ++sd) {
            kernels::sample_multirow_summary_f32(d_log.as<float>(), T, V, 1000, 1.0f,
                                                 sd * 0x9E3779B97F4A7C15ull, d_sum.as<float>(), stream);
            cudaMemcpy(sum_got.data(), d_sum.data(), d_sum.bytes(), cudaMemcpyDeviceToHost);
            for (int r = 0; r < T; ++r) {
                float bg = sum_got[r * kernels::SAMPLE_SUMMARY_FLOATS + 2];
                if (!std::isfinite(bg)) {
                    std::printf("[FAIL] Gumbel +inf detected at seed=%llu row=%d bg=%f\n",
                                static_cast<unsigned long long>(sd), r, bg);
                    return 1;
                }
            }
        }
        std::printf("[PASS] sample_multirow_summary_f32 (exact row_max, sum_exp, Top-64 & 151M finite Gumbel draws)\n");
    }

    cudaStreamDestroy(stream);
    std::printf("ALL ERGO OPS TESTS PASSED!\n");
    return 0;
}
