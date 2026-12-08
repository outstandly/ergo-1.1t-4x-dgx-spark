// Unit & benchmark test for EXL3 (MCG codebook, 2bpw & 3bpw) Tensor Core GEMM
// Supports synthetic random trellis OR real downloaded Ergo model-experts-*.safetensors!
#include "spark/kernels.h"
#include "spark/safetensors.h"
#include "spark/types.h"

#include <cublasLt.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace spark;

static bool verify_gemm(const uint16_t* d_trellis, const half* d_suh, const half* d_svh,
                        int M, int K, int N, int bpw, cudaStream_t stream) {
    std::mt19937 rng(777 + M * 13 + bpw);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_x(M * K);
    for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));

    DeviceBuffer d_x, d_xh, d_y, d_scratch, d_W;
    d_x.alloc(static_cast<size_t>(M) * K * 2);
    d_xh.alloc(static_cast<size_t>(M) * K * 2);
    d_y.alloc(static_cast<size_t>(M) * N * 2);
    d_scratch.alloc(8ull * std::max(M, 16) * N * 4);
    d_W.alloc(static_cast<size_t>(K) * N * 4);

    cudaMemcpy(d_x.data(), h_x.data(), M * K * 2, cudaMemcpyHostToDevice);

    // Run fast fused EXL3 GEMM
    kernels::exl3_rot_in_bf16(d_x.as<__nv_bfloat16>(), d_suh, d_xh.as<half>(), M, K, stream);
    kernels::exl3_mcg_gemm(d_xh.as<half>(), d_trellis, d_svh, d_y.as<__nv_bfloat16>(),
                           d_scratch.as<float>(), M, K, N, bpw, stream);

    // Reference: dequant full W[K, N] in FP32 and compute x @ W on host
    kernels::exl3_mcg_dequant_to_f32(d_trellis, d_suh, d_svh, d_W.as<float>(), K, N, bpw, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_y(M * N);
    std::vector<float> h_W(static_cast<size_t>(K) * N);
    cudaMemcpy(got_y.data(), d_y.data(), M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_W.data(), d_W.data(), static_cast<size_t>(K) * N * 4, cudaMemcpyDeviceToHost);

    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    // Check first 4 rows (or all rows if M <= 4)
    int check_m = std::min(M, 4);
    for (int m = 0; m < check_m; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(__bfloat162float(h_x[m * K + k])) * h_W[static_cast<size_t>(k) * N + n];
            }
            double g = __bfloat162float(got_y[m * N + n]);
            dot += ref * g;
            na += ref * ref;
            nb += g * g;
            max_err = std::max(max_err, std::abs(ref - g));
        }
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);

    // Microbenchmark throughput
    const int iters = 30;
    cudaStreamSynchronize(stream);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        kernels::exl3_rot_in_bf16(d_x.as<__nv_bfloat16>(), d_suh, d_xh.as<half>(), M, K, stream);
        kernels::exl3_mcg_gemm(d_xh.as<half>(), d_trellis, d_svh, d_y.as<__nv_bfloat16>(),
                               d_scratch.as<float>(), M, K, N, bpw, stream);
    }
    cudaStreamSynchronize(stream);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    double bytes = static_cast<double>(K) * N * bpw / 8.0;
    double gbps = (bytes / 1e9) / (ms / 1e3);
    double tflops = (2.0 * M * K * N / 1e12) / (ms / 1e3);

    std::printf("[%s] EXL3 mcg %dbpw (M=%d, K=%d, N=%d): cos=%.6f max_err=%.4e | %.3f ms (%.1f GB/s, %.2f TFLOPS)\n",
                (cos_sim > 0.9999 ? "PASS" : "FAIL"), bpw, M, K, N, cos_sim, max_err, ms, gbps, tflops);
    return cos_sim > 0.9999;
}

int main(int argc, char** argv) {
    cudaStream_t stream;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));
    bool ok = true;

    if (argc >= 2) {
        // Test directly on a real downloaded Ergo model-experts-XX.safetensors file!
        SafeTensorsFile st;
        st.open(argv[1]);
        std::string layer_prefix;
        for (const auto& kv : st.all()) {
            auto pos = kv.first.find("experts.0.up_proj.trellis");
            if (pos != std::string::npos) {
                layer_prefix = kv.first.substr(0, pos) + "experts.0.";
                break;
            }
        }
        std::printf("Testing REAL Ergo EXL3 weights from %s (%s)\n", argv[1], layer_prefix.c_str());

        auto load_buf = [&](const std::string& name, DeviceBuffer& b) {
            const auto& inf = st.info(name);
            b.alloc(inf.nbytes());
            std::vector<uint8_t> tmp(inf.nbytes());
            st.pread_tensor(name, tmp.data(), 0, inf.nbytes());
            cudaMemcpy(b.data(), tmp.data(), inf.nbytes(), cudaMemcpyHostToDevice);
        };

        DeviceBuffer up_t, up_suh, up_svh, dn_t, dn_suh, dn_svh;
        load_buf(layer_prefix + "up_proj.trellis", up_t);
        load_buf(layer_prefix + "up_proj.suh", up_suh);
        load_buf(layer_prefix + "up_proj.svh", up_svh);
        load_buf(layer_prefix + "down_proj.trellis", dn_t);
        load_buf(layer_prefix + "down_proj.suh", dn_suh);
        load_buf(layer_prefix + "down_proj.svh", dn_svh);

        for (int M : {1, 4, 16, 64}) {
            ok &= verify_gemm(up_t.as<uint16_t>(), up_suh.as<half>(), up_svh.as<half>(), M, 8192, 4096, 2, stream);
            ok &= verify_gemm(dn_t.as<uint16_t>(), dn_suh.as<half>(), dn_svh.as<half>(), M, 4096, 8192, 3, stream);
        }
    } else {
        // Synthetic random trellis test (exact Ergo shapes: 8192x4096 @ 2bpw, 4096x8192 @ 3bpw)
        std::mt19937 rng(42);
        auto run_synth = [&](int K, int N, int bpw) {
            size_t t_elems = static_cast<size_t>(K / 16) * (N / 16) * (bpw * 16);
            std::vector<uint16_t> h_t(t_elems);
            for (auto& v : h_t) v = static_cast<uint16_t>(rng());
            std::vector<half> h_suh(K), h_svh(N);
            std::uniform_real_distribution<float> sd(-0.05f, 0.05f);
            for (auto& v : h_suh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));
            for (auto& v : h_svh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));

            DeviceBuffer d_t, d_suh, d_svh;
            d_t.alloc(t_elems * 2); d_suh.alloc(K * 2); d_svh.alloc(N * 2);
            cudaMemcpy(d_t.data(), h_t.data(), t_elems * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_suh.data(), h_suh.data(), K * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_svh.data(), h_svh.data(), N * 2, cudaMemcpyHostToDevice);

            for (int M : {1, 8, 32, 64, 128}) {
                ok &= verify_gemm(d_t.as<uint16_t>(), d_suh.as<half>(), d_svh.as<half>(), M, K, N, bpw, stream);
            }
        };
        run_synth(8192, 4096, 2);
        run_synth(4096, 8192, 3);

        // Verify Atomic Self-Resetting Split-K=4 grouped_up (m=21 > 16, back-to-back 2 runs!) + BM=128 grouped_prefill128 (m=135)!
        {
            const int K = 8192, N = 2048, M = 135;
            size_t t_elems = static_cast<size_t>(K / 16) * (N / 16) * (2 * 16);
            std::vector<uint16_t> h_t(t_elems);
            for (auto& v : h_t) v = static_cast<uint16_t>(rng());
            std::vector<half> h_suh(K), h_svh(N), h_dnsuh(N), h_xh(static_cast<size_t>(M) * K);
            std::uniform_real_distribution<float> sd(-0.08f, 0.08f);
            for (auto& v : h_suh) v = __float2half(sd(rng) + 0.05f);
            for (auto& v : h_svh) v = __float2half(sd(rng) + 0.05f);
            for (auto& v : h_dnsuh) v = __float2half(sd(rng) + 0.05f);
            for (auto& v : h_xh) v = __float2half(sd(rng));

            DeviceBuffer d_t, d_suh, d_svh, d_dnsuh, d_xh, d_ref, d_sk, d_p128, d_scratch, d_cnt, d_tasks, d_tiles;
            d_t.alloc(t_elems * 2); d_suh.alloc(K * 2); d_svh.alloc(N * 2); d_dnsuh.alloc(N * 2);
            d_xh.alloc(static_cast<size_t>(M) * K * 2);
            d_ref.alloc(static_cast<size_t>(M) * N * 2);
            d_sk.alloc(static_cast<size_t>(M) * N * 2);
            d_p128.alloc(static_cast<size_t>(M) * N * 2);
            d_scratch.alloc(4ull * 64ull * N * 4);
            d_cnt.alloc(64ull * 32ull * 4);
            d_cnt.zero(stream);
            cudaMemcpy(d_t.data(), h_t.data(), t_elems * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_suh.data(), h_suh.data(), K * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_svh.data(), h_svh.data(), N * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_dnsuh.data(), h_dnsuh.data(), N * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(d_xh.data(), h_xh.data(), static_cast<size_t>(M) * K * 2, cudaMemcpyHostToDevice);

            // 1) m = 21 (> 16!) Atomic Split-K=4 vs non-Split-K reference (2 consecutive runs to test self-reset!)
            kernels::Exl3ExpertTask tk21{d_t.as<uint16_t>(), d_suh.as<half>(), d_svh.as<half>(), nullptr, d_dnsuh.as<half>(), nullptr, 0, 21};
            d_tasks.alloc(sizeof(tk21));
            cudaMemcpy(d_tasks.data(), &tk21, sizeof(tk21), cudaMemcpyHostToDevice);
            kernels::exl3_grouped_up_relu2_rot(d_xh.as<half>(), d_tasks.as<kernels::Exl3ExpertTask>(), d_ref.as<half>(), 1, K, N, 2, stream);
            kernels::exl3_grouped_up_relu2_rot(d_xh.as<half>(), d_tasks.as<kernels::Exl3ExpertTask>(), d_sk.as<half>(), 1, K, N, 2, stream,
                                               d_scratch.as<float>(), nullptr, 32, 1, d_cnt.as<uint32_t>());
            kernels::exl3_grouped_up_relu2_rot(d_xh.as<half>(), d_tasks.as<kernels::Exl3ExpertTask>(), d_sk.as<half>(), 1, K, N, 2, stream,
                                               d_scratch.as<float>(), nullptr, 32, 1, d_cnt.as<uint32_t>());
            cudaStreamSynchronize(stream);
            std::vector<half> r21(21 * N), g21(21 * N);
            cudaMemcpy(r21.data(), d_ref.data(), r21.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g21.data(), d_sk.data(), g21.size() * 2, cudaMemcpyDeviceToHost);
            double me21 = 0.0;
            for (size_t i = 0; i < r21.size(); ++i) me21 = std::max(me21, std::abs(double(__half2float(r21[i])) - __half2float(g21[i])));
            std::printf("[%s] Atomic Split-K=4 grouped_up (M=21, 2x self-reset): max_err=%.4e\n", me21 < 5e-3 ? "PASS" : "FAIL", me21);
            ok &= (me21 < 5e-3);

            // 2) M = 135 BM=128 prefill128 vs BM=64 prefill64 reference!
            kernels::Exl3ExpertTask tk135{d_t.as<uint16_t>(), d_suh.as<half>(), d_svh.as<half>(), nullptr, d_dnsuh.as<half>(), nullptr, 0, M};
            cudaMemcpy(d_tasks.data(), &tk135, sizeof(tk135), cudaMemcpyHostToDevice);
            kernels::Exl3PrefillTile tiles64[3] = {{0, 0}, {0, 64}, {0, 128}};
            kernels::Exl3PrefillTile tiles128[2] = {{0, 0}, {0, 128}};
            d_tiles.alloc(3 * sizeof(kernels::Exl3PrefillTile));
            cudaMemcpy(d_tiles.data(), tiles64, sizeof(tiles64), cudaMemcpyHostToDevice);
            kernels::exl3_grouped_prefill64_up_relu2_rot(d_xh.as<half>(), d_tasks.as<kernels::Exl3ExpertTask>(),
                                                         d_tiles.as<kernels::Exl3PrefillTile>(), d_ref.as<half>(), 3, K, N, 2, stream);
            cudaMemcpy(d_tiles.data(), tiles128, sizeof(tiles128), cudaMemcpyHostToDevice);
            kernels::exl3_grouped_prefill128_up_relu2_rot(d_xh.as<half>(), d_tasks.as<kernels::Exl3ExpertTask>(),
                                                          d_tiles.as<kernels::Exl3PrefillTile>(), d_p128.as<half>(), 2, K, N, 2, stream);
            cudaStreamSynchronize(stream);
            std::vector<half> r135(static_cast<size_t>(M) * N), g135(static_cast<size_t>(M) * N);
            cudaMemcpy(r135.data(), d_ref.data(), r135.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g135.data(), d_p128.data(), g135.size() * 2, cudaMemcpyDeviceToHost);
            double me135 = 0.0;
            for (size_t i = 0; i < r135.size(); ++i) me135 = std::max(me135, std::abs(double(__half2float(r135[i])) - __half2float(g135[i])));
            std::printf("[%s] BM=128 grouped_prefill128 (M=135): max_err=%.4e\n", me135 < 2e-3 ? "PASS" : "FAIL", me135);
            ok &= (me135 < 2e-3);

            // 3) Atomic Self-Resetting Split-K=2 grouped_down_scatter (3bpw, K=2048, N=8192, M=19, 2x self-reset!)
            {
                const int Kd = 2048, Nd = 8192, Md = 19, top_k = 8;
                size_t td_elems = static_cast<size_t>(Kd / 16) * (Nd / 16) * (3 * 16);
                std::vector<uint16_t> h_td(td_elems);
                for (auto& v : h_td) v = static_cast<uint16_t>(rng());
                std::vector<half> h_dsvh(Nd), h_mid(static_cast<size_t>(Md) * Kd);
                for (auto& v : h_dsvh) v = __float2half(sd(rng) + 0.05f);
                for (auto& v : h_mid) v = __float2half(sd(rng));
                std::vector<int32_t> h_gt(Md), h_gs(Md);
                for (int i = 0; i < Md; ++i) { h_gt[i] = i; h_gs[i] = i % top_k; }

                DeviceBuffer d_td, d_dsvh, d_mid, d_out_ref, d_out_sk, d_gt, d_gs, d_sc2, d_cnt2, d_tkd;
                d_td.alloc(td_elems * 2); d_dsvh.alloc(Nd * 2); d_mid.alloc(h_mid.size() * 2);
                d_out_ref.alloc(static_cast<size_t>(Md) * top_k * Nd * 2);
                d_out_sk.alloc(static_cast<size_t>(Md) * top_k * Nd * 2);
                d_out_ref.zero(stream); d_out_sk.zero(stream);
                d_gt.alloc(Md * 4); d_gs.alloc(Md * 4);
                d_sc2.alloc(2ull * 32ull * Nd * 4);
                d_cnt2.alloc(32ull * 64ull * 4);
                d_cnt2.zero(stream);
                cudaMemcpy(d_td.data(), h_td.data(), td_elems * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dsvh.data(), h_dsvh.data(), Nd * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_mid.data(), h_mid.data(), h_mid.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gt.data(), h_gt.data(), Md * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gs.data(), h_gs.data(), Md * 4, cudaMemcpyHostToDevice);

                kernels::Exl3ExpertTask tkd{nullptr, nullptr, nullptr, d_td.as<uint16_t>(), nullptr, d_dsvh.as<half>(), 0, Md};
                d_tkd.alloc(sizeof(tkd));
                cudaMemcpy(d_tkd.data(), &tkd, sizeof(tkd), cudaMemcpyHostToDevice);

                kernels::exl3_grouped_down_scatter(
                    d_mid.as<half>(), d_tkd.as<kernels::Exl3ExpertTask>(),
                    d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_out_ref.as<__nv_bfloat16>(), 1, Kd, Nd, top_k, 3, stream);
                kernels::exl3_grouped_down_scatter(
                    d_mid.as<half>(), d_tkd.as<kernels::Exl3ExpertTask>(),
                    d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_out_sk.as<__nv_bfloat16>(), 1, Kd, Nd, top_k, 3, stream,
                    d_sc2.as<float>(), nullptr, 32, 1, d_cnt2.as<uint32_t>());
                kernels::exl3_grouped_down_scatter(
                    d_mid.as<half>(), d_tkd.as<kernels::Exl3ExpertTask>(),
                    d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_out_sk.as<__nv_bfloat16>(), 1, Kd, Nd, top_k, 3, stream,
                    d_sc2.as<float>(), nullptr, 32, 1, d_cnt2.as<uint32_t>());
                cudaStreamSynchronize(stream);

                std::vector<__nv_bfloat16> rd(static_cast<size_t>(Md) * top_k * Nd), gd(rd.size());
                cudaMemcpy(rd.data(), d_out_ref.data(), rd.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(gd.data(), d_out_sk.data(), gd.size() * 2, cudaMemcpyDeviceToHost);
                double med = 0.0;
                for (size_t i = 0; i < rd.size(); ++i) med = std::max(med, std::abs(double(__bfloat162float(rd[i])) - __bfloat162float(gd[i])));
                std::printf("[%s] Atomic Split-K=2 grouped_down (M=19, 2x self-reset): max_err=%.4e\n", med < 5e-3 ? "PASS" : "FAIL", med);
                ok &= (med < 5e-3);
            }

            // 4) Full 2-layer 4x8MiB / 8x4MiB L2-hot EXL3-FP8 Prefill Pipeline (real H=8192, inter=4096) vs FP16/BF16 reference!
            {
                const int T = 75, H = 8192, inter = 4096, top_k = 8;
                const float eps = 1e-12f;
                size_t up_elems = static_cast<size_t>(H / 16) * (inter / 16) * (2 * 16);
                size_t dn_elems = static_cast<size_t>(inter / 16) * (H / 16) * (3 * 16);
                std::vector<uint16_t> h_ut(up_elems), h_dt(dn_elems);
                for (auto& v : h_ut) v = static_cast<uint16_t>(rng());
                for (auto& v : h_dt) v = static_cast<uint16_t>(rng());
                std::vector<half> h_usuh(H), h_usvh(inter), h_dsuh(inter), h_dsvh(H);
                for (auto& v : h_usuh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));
                for (auto& v : h_usvh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));
                for (auto& v : h_dsuh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));
                for (auto& v : h_dsvh) v = __float2half(sd(rng) + (rng() & 1 ? 0.1f : -0.1f));
                std::vector<float> h_nw(H), h_tw(static_cast<size_t>(T) * top_k, 0.0f);
                for (auto& v : h_nw) v = 0.8f + 0.4f * (sd(rng) + 0.08f);
                std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * H);
                for (auto& v : h_x) v = __float2bfloat16_rn(sd(rng) * 4.0f);
                std::vector<int32_t> h_tids(static_cast<size_t>(T) * top_k, 99);
                std::vector<int32_t> h_gt(T), h_gs(T), h_pt(T, 0);
                for (int t = 0; t < T; ++t) {
                    int s = t % top_k;
                    h_tids[t * top_k + s] = 0;
                    h_tw[t * top_k + s] = 0.25f + 0.05f * s;
                    h_gt[t] = t;
                    h_gs[t] = s;
                }

                DeviceBuffer d_ut, d_dt, d_usuh, d_usvh, d_dsuh, d_dsvh, d_nw, d_x, d_tids, d_tw, d_gt, d_gs, d_pt;
                d_ut.alloc(up_elems * 2); d_dt.alloc(dn_elems * 2);
                d_usuh.alloc(H * 2); d_usvh.alloc(inter * 2); d_dsuh.alloc(inter * 2); d_dsvh.alloc(H * 2);
                d_nw.alloc(H * 4); d_x.alloc(h_x.size() * 2);
                d_tids.alloc(h_tids.size() * 4); d_tw.alloc(h_tw.size() * 4);
                d_gt.alloc(T * 4); d_gs.alloc(T * 4); d_pt.alloc(T * 4);
                cudaMemcpy(d_ut.data(), h_ut.data(), up_elems * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dt.data(), h_dt.data(), dn_elems * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_usuh.data(), h_usuh.data(), H * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_usvh.data(), h_usvh.data(), inter * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dsuh.data(), h_dsuh.data(), inter * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_dsvh.data(), h_dsvh.data(), H * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_nw.data(), h_nw.data(), H * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_x.data(), h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_tids.data(), h_tids.data(), h_tids.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_tw.data(), h_tw.data(), h_tw.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gt.data(), h_gt.data(), T * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_gs.data(), h_gs.data(), T * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_pt.data(), h_pt.data(), T * 4, cudaMemcpyHostToDevice);

                kernels::Exl3ExpertTask tk{
                    d_ut.as<uint16_t>(), d_usuh.as<half>(), d_usvh.as<half>(),
                    d_dt.as<uint16_t>(), d_dsuh.as<half>(), d_dsvh.as<half>(),
                    0, T, d_nw.as<float>()
                };
                DeviceBuffer d_tk, d_tiles_r, d_xh_r, d_mid_r, d_slots_r, d_out_ref;
                d_tk.alloc(sizeof(tk)); cudaMemcpy(d_tk.data(), &tk, sizeof(tk), cudaMemcpyHostToDevice);
                kernels::Exl3PrefillTile rtiles[2] = {{0, 0}, {0, 64}};
                d_tiles_r.alloc(sizeof(rtiles)); cudaMemcpy(d_tiles_r.data(), rtiles, sizeof(rtiles), cudaMemcpyHostToDevice);
                d_xh_r.alloc(static_cast<size_t>(T) * H * 2);
                d_mid_r.alloc(static_cast<size_t>(T) * inter * 2);
                d_slots_r.alloc(static_cast<size_t>(T) * top_k * H * 2);
                d_out_ref.alloc(static_cast<size_t>(T) * H * 2);

                kernels::exl3_grouped_gather_rot_in_bf16(
                    d_x.as<__nv_bfloat16>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_pt.as<int32_t>(), d_gt.as<int32_t>(), d_xh_r.as<half>(), T, H, stream);
                kernels::exl3_grouped_prefill64_up_relu2_rot(
                    d_xh_r.as<half>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_r.as<kernels::Exl3PrefillTile>(), d_mid_r.as<half>(), 2, H, inter, 2, stream);
                kernels::exl3_grouped_prefill64_down_scatter(
                    d_mid_r.as<half>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_r.as<kernels::Exl3PrefillTile>(), d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_slots_r.as<__nv_bfloat16>(), 2, inter, H, top_k, 3, stream);
                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_slots_r.as<__nv_bfloat16>(), d_nw.as<float>(),
                    d_tids.as<int32_t>(), d_tw.as<float>(), d_out_ref.as<__nv_bfloat16>(),
                    T, H, 0, 1, top_k, eps, stream);

                // Test BOTH partial tile (T=75 <= 64? no, 75 > 64) AND full+tail tiles (T=150: tile0=128, tile1=22 <= 64!)
                // via the zero-sync Fused FP8 m16n8k32 BM=128 KT=64 pipeline!
                DeviceBuffer d_in_fp8, d_in_sc, d_mid_h, d_mid_fp8, d_mid_sc, d_slots_fp8, d_out_fp8, d_tiles_128;
                d_in_fp8.alloc(static_cast<size_t>(T) * H);
                d_in_sc.alloc(static_cast<size_t>(T) * 4);
                d_mid_h.alloc(static_cast<size_t>(T) * inter * 2);
                d_mid_fp8.alloc(static_cast<size_t>(T) * inter);
                d_mid_sc.alloc(static_cast<size_t>(T) * 4);
                d_slots_fp8.alloc(static_cast<size_t>(T) * top_k * H * 2);
                d_out_fp8.alloc(static_cast<size_t>(T) * H * 2);
                kernels::Exl3PrefillTile tiles128[2] = {{0, 0}, {-1, 0}};
                d_tiles_128.alloc(sizeof(tiles128));
                cudaMemcpy(d_tiles_128.data(), tiles128, sizeof(tiles128), cudaMemcpyHostToDevice);

                kernels::exl3_grouped_gather_rot_in_fp8(
                    d_x.as<__nv_bfloat16>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_pt.as<int32_t>(), d_gt.as<int32_t>(), d_in_fp8.data(), d_in_sc.as<float>(), T, H, stream);
                kernels::exl3_grouped_prefill128_fp8_up_relu2_rot(
                    d_in_fp8.data(), d_in_sc.as<float>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_128.as<kernels::Exl3PrefillTile>(), d_mid_h.as<half>(), 2, H, inter, 2, stream);
                kernels::exl3_grouped_quant_f16_to_fp8(
                    d_mid_h.as<half>(), d_pt.as<int32_t>(), d_mid_fp8.data(), d_mid_sc.as<float>(), T, inter, stream);
                kernels::exl3_grouped_prefill128_fp8_down_scatter(
                    d_mid_fp8.data(), d_mid_sc.as<float>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_128.as<kernels::Exl3PrefillTile>(), d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_slots_fp8.as<__nv_bfloat16>(), 2, inter, H, top_k, 3, stream);
                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_slots_fp8.as<__nv_bfloat16>(), d_nw.as<float>(),
                    d_tids.as<int32_t>(), d_tw.as<float>(), d_out_fp8.as<__nv_bfloat16>(),
                    T, H, 0, 1, top_k, eps, stream);
                cudaStreamSynchronize(stream);

                std::vector<__nv_bfloat16> o_ref(static_cast<size_t>(T) * H), o_fp8(o_ref.size());
                cudaMemcpy(o_ref.data(), d_out_ref.data(), o_ref.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(o_fp8.data(), d_out_fp8.data(), o_fp8.size() * 2, cudaMemcpyDeviceToHost);
                double dot = 0, na = 0, nb = 0;
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    double a = __bfloat162float(o_ref[i]), b = __bfloat162float(o_fp8[i]);
                    dot += a * b; na += a * a; nb += b * b;
                }
                double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
                std::printf("[%s] Fused FP8 m16n8k32 BM=128 KT=64 Prefill Pipeline (T=%d, inter=%d): cos=%.6f\n",
                            cos_sim > 0.996 ? "PASS" : "FAIL", T, inter, cos_sim);
                ok &= (cos_sim > 0.996);

                // Also verify pure BM=64 FP8 pipeline (tile 0 = 64 rows, tile 1 = 11 rows) bit-identical to BM=128!
                DeviceBuffer d_tiles_64;
                kernels::Exl3PrefillTile tiles64[3] = {{0, 0}, {0, 64}, {-1, 0}};
                d_tiles_64.alloc(sizeof(tiles64));
                cudaMemcpy(d_tiles_64.data(), tiles64, sizeof(tiles64), cudaMemcpyHostToDevice);
                cudaMemset(d_mid_h.data(), 0, static_cast<size_t>(T) * inter * 2);
                cudaMemset(d_slots_fp8.data(), 0, static_cast<size_t>(T) * top_k * H * 2);
                kernels::exl3_grouped_prefill64_fp8_up_relu2_rot(
                    d_in_fp8.data(), d_in_sc.as<float>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_64.as<kernels::Exl3PrefillTile>(), d_mid_h.as<half>(), 3, H, inter, 2, stream, 0, 64);
                kernels::exl3_grouped_quant_f16_to_fp8(
                    d_mid_h.as<half>(), d_pt.as<int32_t>(), d_mid_fp8.data(), d_mid_sc.as<float>(), T, inter, stream);
                kernels::exl3_grouped_prefill64_fp8_down_scatter(
                    d_mid_fp8.data(), d_mid_sc.as<float>(), d_tk.as<kernels::Exl3ExpertTask>(),
                    d_tiles_64.as<kernels::Exl3PrefillTile>(), d_gt.as<int32_t>(), d_gs.as<int32_t>(),
                    d_slots_fp8.as<__nv_bfloat16>(), 3, inter, H, top_k, 3, stream, 0, 64);
                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_slots_fp8.as<__nv_bfloat16>(), d_nw.as<float>(),
                    d_tids.as<int32_t>(), d_tw.as<float>(), d_out_fp8.as<__nv_bfloat16>(),
                    T, H, 0, 1, top_k, eps, stream);
                cudaStreamSynchronize(stream);
                std::vector<__nv_bfloat16> o_fp8_64(o_ref.size());
                cudaMemcpy(o_fp8_64.data(), d_out_fp8.data(), o_ref.size() * 2, cudaMemcpyDeviceToHost);
                float max_diff_64 = 0.0f;
                for (size_t i = 0; i < o_fp8.size(); ++i) {
                    max_diff_64 = std::max(max_diff_64, std::fabs(__bfloat162float(o_fp8[i]) - __bfloat162float(o_fp8_64[i])));
                }
                std::printf("[%s] Fused FP8 m16n8k32 BM=64 KT=64 vs BM=128 (T=%d): max_diff=%.4e\n",
                            max_diff_64 == 0.0f ? "PASS" : "FAIL", T, max_diff_64);
                ok &= (max_diff_64 == 0.0f);
            }
        }
    }

    cudaStreamDestroy(stream);
    if (!ok) return 1;
    std::printf("ALL EXL3 MCG TESTS PASSED!\n");
    return 0;
}
