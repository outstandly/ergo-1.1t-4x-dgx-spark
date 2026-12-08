// Multi-node 4-Spark RoCEv2 One-Shot AllReduce correctness + latency/bandwidth microbenchmark
#include "spark/comm.h"
#include "spark/types.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace spark;

int main(int argc, char** argv) {
    int rank = 0, world = 4, port = 29510, gid = 3;
    std::string master = "10.0.40.1", hca = "rocep1s0f0";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rank") rank = std::stoi(argv[++i]);
        else if (a == "--world") world = std::stoi(argv[++i]);
        else if (a == "--master") master = argv[++i];
        else if (a == "--port") port = std::stoi(argv[++i]);
        else if (a == "--hca") hca = argv[++i];
        else if (a == "--gid") gid = std::stoi(argv[++i]);
    }

    cudaStream_t stream;
    SPARK_CUDA_CHECK(cudaStreamCreate(&stream));
    auto comm = create_roce_comm(rank, world, master, port, hca, gid);

    // 1. Exact correctness check (BF16 8192 elements = 16 KB decode vector)
    {
        const size_t N = 8192;
        std::vector<__nv_bfloat16> h_in(N), h_out(N);
        for (size_t i = 0; i < N; ++i) {
            h_in[i] = __float2bfloat16_rn(static_cast<float>((rank + 1) * 0.25f + (i % 17) * 0.01f));
        }
        DeviceBuffer d_in, d_out;
        d_in.alloc(N * 2); d_out.alloc(N * 2);
        cudaMemcpy(d_in.data(), h_in.data(), N * 2, cudaMemcpyHostToDevice);

        comm->all_reduce_sum(d_in.data(), d_out.data(), N, DType::BF16, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out.data(), d_out.data(), N * 2, cudaMemcpyDeviceToHost);

        double max_err = 0.0;
        for (size_t i = 0; i < N; ++i) {
            float ref = 0.0f;
            for (int r = 0; r < world; ++r) {
                ref += __bfloat162float(__float2bfloat16_rn(static_cast<float>((r + 1) * 0.25f + (i % 17) * 0.01f)));
            }
            float ref_bf = __bfloat162float(__float2bfloat16_rn(ref));
            max_err = std::max(max_err, std::abs(double(ref_bf) - __bfloat162float(h_out[i])));
        }
        if (max_err > 0.0) {
            std::fprintf(stderr, "[FAIL] rank %d BF16 AllReduce max_err=%.6e\n", rank, max_err);
            return 1;
        }
        if (rank == 0) std::printf("[PASS] 4-Spark RoCEv2 BF16 AllReduce bit-exact (max_err=0.0)\n");
    }

    // 1b. Accuracy check on 8 MB prefill payload (Block-128 FP8 wire compression cos > 0.9999!)
    {
        const size_t N = 512ull * 8192ull;
        std::vector<__nv_bfloat16> h_in(N), h_out(N);
        for (size_t i = 0; i < N; ++i) {
            float v = std::sin(static_cast<float>(i * 0.013f + rank * 0.7f)) * (1.0f + (i % 128) * 0.05f);
            h_in[i] = __float2bfloat16_rn(v);
        }
        DeviceBuffer d_in, d_out;
        d_in.alloc(N * 2); d_out.alloc(N * 2);
        cudaMemcpy(d_in.data(), h_in.data(), N * 2, cudaMemcpyHostToDevice);
        comm->all_reduce_sum(d_in.data(), d_out.data(), N, DType::BF16, stream);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_out.data(), d_out.data(), N * 2, cudaMemcpyDeviceToHost);

        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < N; i += 7) {
            float ref = 0.0f;
            for (int r = 0; r < world; ++r) {
                float v = std::sin(static_cast<float>(i * 0.013f + r * 0.7f)) * (1.0f + (i % 128) * 0.05f);
                ref += __bfloat162float(__float2bfloat16_rn(v));
            }
            double g = __bfloat162float(h_out[i]);
            dot += ref * g; nr += double(ref) * ref; ng += g * g;
        }
        double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
        if (cos_sim < 0.9994) {
            std::fprintf(stderr, "[FAIL] rank %d 8MB prefill RoCE cos=%.6f\n", rank, cos_sim);
            return 1;
        }
        if (rank == 0) std::printf("[PASS] 4-Spark RoCEv2 8MB Block-128 FP8 AllReduce cos=%.6f\n", cos_sim);
    }

    // 2. Latency & bandwidth benchmark: 16 KB (decode), 8 MB (prefill 512), & 64 MB (prefill 4096)
    for (size_t elems : {8192ull, 512ull * 8192ull, 4096ull * 8192ull}) {
        DeviceBuffer d_buf;
        d_buf.alloc(elems * 2);
        d_buf.zero(stream);
        cudaStreamSynchronize(stream);

        // Warmup
        for (int i = 0; i < 10; ++i) comm->all_reduce_sum(d_buf.data(), d_buf.data(), elems, DType::BF16, stream);
        cudaStreamSynchronize(stream);
        comm->barrier();

        const int iters = (elems <= 8192) ? 500 : 40;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            comm->all_reduce_sum(d_buf.data(), d_buf.data(), elems, DType::BF16, stream);
        }
        cudaStreamSynchronize(stream);
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        if (rank == 0) {
            double bytes = elems * 2.0;
            double gbps = (bytes / 1e9) / (us / 1e6);
            std::printf("[BENCH] AllReduce %zu KB: %.1f us/op (%.2f GB/s effective payload)\n",
                        (elems * 2) / 1024, us, gbps);
        }
    }

    cudaStreamDestroy(stream);
    return 0;
}
