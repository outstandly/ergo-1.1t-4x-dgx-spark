#include "spark/model.h"
#include "spark/kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace spark {

namespace {

// Helper: load TP slice of wqkv [Q(Hq*D), K(Hkv*D), V(Hkv*D)] x hidden -> [local_qkv, hidden]
void load_wqkv_tp_slice(const CheckpointReader& ckpt, const std::string& name,
                        int rank, int world,
                        int num_q_heads, int num_kv_heads, int head_dim, int hidden,
                        DeviceBuffer& dst, cudaStream_t stream) {
    const auto& inf = ckpt.info(name);
    const int q_total = num_q_heads * head_dim;
    const int kv_total = num_kv_heads * head_dim;
    const int local_q = q_total / world;
    const int local_kv = kv_total / world;
    const int local_qkv = local_q + 2 * local_kv;

    // If pre-sharded checkpoint already has exact local_qkv rows, load directly!
    if (inf.shape[0] == local_qkv) {
        ckpt.load_to_gpu(name, dst, stream);
        return;
    }

    const size_t row_bytes = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
    dst.alloc(static_cast<size_t>(local_qkv) * row_bytes);
    uint8_t* out = dst.as<uint8_t>();
    std::vector<uint8_t> tmp(static_cast<size_t>(local_qkv) * row_bytes);

    ckpt.pread_tensor(name, tmp.data(), static_cast<size_t>(rank * local_q) * row_bytes,
                      static_cast<size_t>(local_q) * row_bytes);
    ckpt.pread_tensor(name, tmp.data() + static_cast<size_t>(local_q) * row_bytes,
                      static_cast<size_t>(q_total + rank * local_kv) * row_bytes,
                      static_cast<size_t>(local_kv) * row_bytes);
    ckpt.pread_tensor(name, tmp.data() + static_cast<size_t>(local_q + local_kv) * row_bytes,
                      static_cast<size_t>(q_total + kv_total + rank * local_kv) * row_bytes,
                      static_cast<size_t>(local_kv) * row_bytes);
    SPARK_CUDA_CHECK(cudaMemcpyAsync(out, tmp.data(), tmp.size(), cudaMemcpyHostToDevice, stream));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

ErgoModel::ErgoModel() = default;

ErgoModel::~ErgoModel() {
    if (shared_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(shared_mu_);
            shared_stop_ = true;
        }
        shared_cv_.notify_one();
        shared_thread_.join();
    }
    comm_shared_.reset();
    for (auto& kv : gemm_cache_) {
        if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
        if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
        if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    gemm_cache_.clear();
    for (auto& kv : gemm_cache_shared_) {
        if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
        if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
        if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    gemm_cache_shared_.clear();
    if (lt_handle_shared_) cublasLtDestroy(lt_handle_shared_);
    if (lt_handle_) cublasLtDestroy(lt_handle_);
    if (ev_norm_ready_) cudaEventDestroy(ev_norm_ready_);
    if (ev_shared_done_) cudaEventDestroy(ev_shared_done_);
    if (stream_shared_decode_) cudaStreamDestroy(stream_shared_decode_);
    if (stream_shared_) cudaStreamDestroy(stream_shared_);
    if (stream_) cudaStreamDestroy(stream_);
}

void ErgoModel::gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, void* C,
                          int M, int N, int K, bool trans_b, DType c_dtype,
                          cudaStream_t st, DeviceBuffer* ws) {
    const bool is_sh = (st != nullptr && (st == stream_shared_ || st == stream_shared_decode_));
    cudaStream_t exec_stream = st ? st : stream_;
    cublasLtHandle_t exec_lt = (is_sh && lt_handle_shared_) ? lt_handle_shared_ : lt_handle_;
    DeviceBuffer& exec_ws = ws ? *ws : lt_workspace_;
    auto& cache = is_sh ? gemm_cache_shared_ : gemm_cache_;
    GemmKey key{M, N, K, trans_b, c_dtype};
    auto it = cache.find(key);
    if (it == cache.end()) {
        GemmPlan plan;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasOperation_t op_a = CUBLAS_OP_N;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));

        if (trans_b) {
            SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, N, K));
        } else {
            SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, N, K, N));
        }
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, M, K));
        cudaDataType_t out_dt = (c_dtype == DType::FP32) ? CUDA_R_32F : CUDA_R_16BF;
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, out_dt, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_bytes = exec_ws.bytes();
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        cublasLtMatmulHeuristicResult_t heurs[12];
        int returned = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            exec_lt, plan.desc, plan.b_desc, plan.a_desc, plan.c_desc, plan.c_desc,
            pref, 12, heurs, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            throw std::runtime_error("cuBLASLt found no valid algorithm for GEMM");
        }
        plan.algo = heurs[0].algo;
        if (M <= 16 && returned > 1) {
            const float a1 = 1.0f, b0 = 0.0f;
            double best_ms = 1e18;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int hi = 0; hi < returned; ++hi) {
                if (cublasLtMatmul(exec_lt, plan.desc, &a1, B, plan.b_desc, A, plan.a_desc, &b0,
                                   C, plan.c_desc, C, plan.c_desc, &heurs[hi].algo,
                                   exec_ws.data(), exec_ws.bytes(), exec_stream) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaEventRecord(ev0, exec_stream);
                for (int r = 0; r < 3; ++r)
                    cublasLtMatmul(exec_lt, plan.desc, &a1, B, plan.b_desc, A, plan.a_desc, &b0,
                                   C, plan.c_desc, C, plan.c_desc, &heurs[hi].algo,
                                   exec_ws.data(), exec_ws.bytes(), exec_stream);
                cudaEventRecord(ev1, exec_stream);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; plan.algo = heurs[hi].algo; }
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        it = cache.emplace(key, plan).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    SPARK_CUBLAS_CHECK(cublasLtMatmul(
        exec_lt, p.desc, &alpha,
        B, p.b_desc,
        A, p.a_desc,
        &beta,
        C, p.c_desc,
        C, p.c_desc,
        &p.algo, exec_ws.data(), exec_ws.bytes(), exec_stream));
}

void ErgoModel::gemm_fp8(const __nv_bfloat16* A, const FP8Weight& W, void* C,
                         int M, int N, int K, DType c_dtype, bool on_shared_stream,
                         cudaStream_t custom_sh_stream, bool apply_relu2, bool pre_quantized,
                         bool out_quant_fp8) {
    cudaStream_t exec_stream = on_shared_stream ? (custom_sh_stream ? custom_sh_stream : stream_shared_) : stream_;
    cublasLtHandle_t exec_lt = on_shared_stream ? lt_handle_shared_ : lt_handle_;
    DeviceBuffer& exec_ws = on_shared_stream ? lt_workspace_shared_ : lt_workspace_;
    auto& cache = on_shared_stream ? gemm_cache_shared_ : gemm_cache_;
    DeviceBuffer& fp8_a = on_shared_stream ? d_fp8_a_sh_ : d_fp8_a_;
    DeviceBuffer& fp8_scale = on_shared_stream ? d_fp8_a_scale_sh_ : d_fp8_a_scale_;
    DeviceBuffer& fp8_c = on_shared_stream ? d_fp8_c_f32_sh_ : d_fp8_c_f32_;

    const int M_pad = (M <= 16) ? 16 : ((M + 15) & ~15);
    if (!pre_quantized) {
        kernels::ergo_quant_bf16_to_fp8_per_row(
            A, fp8_a.data(), fp8_scale.as<float>(), M, M_pad, K, exec_stream);
    }

    const bool out_bf16 = (c_dtype == DType::BF16);
    // Distinguish FP8->BF16 (trans_b=false) vs FP8->FP32 (trans_b=true) inside GemmKey without colliding with gemm_bf16!
    GemmKey key{M_pad, N, K, !out_bf16, DType::FP8_E4M3};
    auto it = cache.find(key);
    if (it == cache.end()) {
        GemmPlan plan;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_b = CUBLAS_OP_T, op_a = CUBLAS_OP_N;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));
        const float* one_ptr = d_one_.as<float>();
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));

        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, N, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, M_pad, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
            &plan.c_desc, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_bytes = exec_ws.bytes();
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        cublasLtMatmulHeuristicResult_t heurs[12];
        int returned = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            exec_lt, plan.desc, plan.b_desc, plan.a_desc, plan.c_desc, plan.c_desc,
            pref, 12, heurs, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            throw std::runtime_error("cuBLASLt found no valid FP8 algorithm for ErgoModel");
        }
        plan.algo = heurs[0].algo;
        if (M_pad <= 32 && returned > 1) {
            const float a1 = 1.0f, b0 = 0.0f;
            double best_ms = 1e18;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int hi = 0; hi < returned; ++hi) {
                if (cublasLtMatmul(exec_lt, plan.desc, &a1, W.w_fp8.data(), plan.b_desc,
                                   fp8_a.data(), plan.a_desc, &b0,
                                   fp8_c.data(), plan.c_desc, fp8_c.data(), plan.c_desc,
                                   &heurs[hi].algo, exec_ws.data(), exec_ws.bytes(),
                                   exec_stream) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaEventRecord(ev0, exec_stream);
                for (int r = 0; r < 3; ++r)
                    cublasLtMatmul(exec_lt, plan.desc, &a1, W.w_fp8.data(), plan.b_desc,
                                   fp8_a.data(), plan.a_desc, &b0,
                                   fp8_c.data(), plan.c_desc, fp8_c.data(), plan.c_desc,
                                   &heurs[hi].algo, exec_ws.data(), exec_ws.bytes(), exec_stream);
                cudaEventRecord(ev1, exec_stream);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; plan.algo = heurs[hi].algo; }
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        it = cache.emplace(key, plan).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    SPARK_CUBLAS_CHECK(cublasLtMatmul(
        exec_lt, p.desc, &alpha,
        W.w_fp8.data(), p.b_desc,
        fp8_a.data(), p.a_desc,
        &beta,
        fp8_c.data(), p.c_desc,
        fp8_c.data(), p.c_desc,
        &p.algo, exec_ws.data(), exec_ws.bytes(), exec_stream));

    if (out_bf16 && out_quant_fp8 && apply_relu2) {
        kernels::ergo_dequant_bf16_relu2_quant_fp8(
            fp8_c.as<__nv_bfloat16>(), fp8_scale.as<float>(), W.scale.as<float>(),
            fp8_a.data(), fp8_scale.as<float>(), M, M_pad, N, exec_stream);
    } else if (out_bf16) {
        kernels::ergo_dequant_bf16_rowcol(
            fp8_c.as<__nv_bfloat16>(), fp8_scale.as<float>(), W.scale.as<float>(),
            static_cast<__nv_bfloat16*>(C), M, N, apply_relu2, exec_stream);
    } else {
        kernels::ergo_dequant_f32_rowcol(
            fp8_c.as<float>(), fp8_scale.as<float>(), W.scale.as<float>(),
            C, M, N, c_dtype, exec_stream);
    }
}

void ErgoModel::gemm_fp8_raw_bf16(const void* A_fp8, const void* B_fp8, __nv_bfloat16* C_bf16,
                                  int M_pad, int N, int K, int ldc) {
    const int eff_ldc = (ldc > 0) ? ldc : N;
    GemmKey key{M_pad, N, K, /*out_fp32=*/false, DType::FP8_E4M3, eff_ldc};
    auto it = gemm_cache_.find(key);
    if (it == gemm_cache_.end()) {
        GemmPlan plan;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_b = CUBLAS_OP_T, op_a = CUBLAS_OP_N;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));
        const float* one_ptr = d_one_.as<float>();
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));

        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, N, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, M_pad, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M_pad, eff_ldc));

        // 0-workspace prevents Split-K workspace allocation from evicting our 4-8 MiB L2-hot W_fp8 slice (-616 ms on GB10!)
        cublasLtMatmulPreference_t pref = nullptr;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_bytes = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        cublasLtMatmulHeuristicResult_t heurs[12];
        int returned = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle_, plan.desc, plan.b_desc, plan.a_desc, plan.c_desc, plan.c_desc,
            pref, 12, heurs, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            throw std::runtime_error("cuBLASLt found no valid raw FP8->BF16 algorithm");
        }
        plan.algo = heurs[0].algo;
        if (returned > 1) {
            const float a1 = 1.0f, b0 = 0.0f;
            double best_ms = 1e18;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int hi = 0; hi < returned; ++hi) {
                if (cublasLtMatmul(lt_handle_, plan.desc, &a1, B_fp8, plan.b_desc,
                                   A_fp8, plan.a_desc, &b0, C_bf16, plan.c_desc, C_bf16, plan.c_desc,
                                   &heurs[hi].algo, nullptr, 0, stream_) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaEventRecord(ev0, stream_);
                for (int r = 0; r < 3; ++r)
                    cublasLtMatmul(lt_handle_, plan.desc, &a1, B_fp8, plan.b_desc,
                                   A_fp8, plan.a_desc, &b0, C_bf16, plan.c_desc, C_bf16, plan.c_desc,
                                   &heurs[hi].algo, nullptr, 0, stream_);
                cudaEventRecord(ev1, stream_);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; plan.algo = heurs[hi].algo; }
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        it = gemm_cache_.emplace(key, plan).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    SPARK_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.desc, &alpha,
        B_fp8, p.b_desc,
        A_fp8, p.a_desc,
        &beta,
        C_bf16, p.c_desc,
        C_bf16, p.c_desc,
        &p.algo, nullptr, 0, stream_));
}

void ErgoModel::load(const RuntimeConfig& rt, const ModelConfig& cfg, CommBackend& comm) {
    rt_ = rt;
    cfg_ = cfg;
    comm_ = &comm;

    const int rank = comm_->rank();
    const int world = comm_->world_size();
    if (cfg_.num_attention_heads % world != 0 || cfg_.num_key_value_heads % world != 0 ||
        cfg_.num_experts % world != 0 || cfg_.vocab_size % world != 0) {
        throw std::runtime_error("Ergo dimensions must divide evenly by world_size=" + std::to_string(world));
    }

    int low_prio = 0, high_prio = 0;
    SPARK_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
    SPARK_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, low_prio));
    // High-priority stream_shared_ prevents EXL3 prefill CTAs from starving shared_down + comm_shared_ RoCE pack!
    SPARK_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_shared_, cudaStreamNonBlocking, high_prio));
    // Normal-priority stream_shared_decode_ overlaps decode shared expert without preempting router on stream_!
    SPARK_CUDA_CHECK(cudaStreamCreateWithPriority(&stream_shared_decode_, cudaStreamNonBlocking, low_prio));
    SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_norm_ready_, cudaEventDisableTiming));
    SPARK_CUDA_CHECK(cudaEventCreateWithFlags(&ev_shared_done_, cudaEventDisableTiming));
    SPARK_CUBLAS_CHECK(cublasLtCreate(&lt_handle_));
    SPARK_CUBLAS_CHECK(cublasLtCreate(&lt_handle_shared_));
    lt_workspace_.alloc(32 * 1024 * 1024);         // 32 MiB cuBLASLt workspace (main stream)
    lt_workspace_shared_.alloc(32 * 1024 * 1024);  // 32 MiB cuBLASLt workspace (concurrent shared expert stream)

    if (const char* env_fp8 = std::getenv("SPARK_DENSE_FP8")) {
        int mode = std::atoi(env_fp8);
        use_fp8_ = (mode != 0);
        use_lm_head_fp8_ = (mode != 0 && mode != 2);
    } else {
        // Default mode 1: Full W8A8 FP8 across 64 Ergo layers + lm_head + ErgoDSpark (-8.0 ms/block & +6.7 GiB free RAM!)
        use_fp8_ = true;
        use_lm_head_fp8_ = true;
    }
    if (const char* env_ov = std::getenv("SPARK_OVERLAP_SHARED_ROCE")) {
        enable_overlap_shared_roce_ = (std::atoi(env_ov) != 0);
    } else {
        enable_overlap_shared_roce_ = true;
    }
    if (const char* env_sk = std::getenv("SPARK_DECODE_SPLITK")) {
        use_decode_splitk_ = (std::atoi(env_sk) != 0);
    } else {
        use_decode_splitk_ = true;
    }
    if (const char* env_usk = std::getenv("SPARK_DECODE_UP_SPLITK")) {
        decode_up_splitk_max_t_ = std::max(0, std::atoi(env_usk));
    } else {
        decode_up_splitk_max_t_ = 32;
    }
    if (const char* env_dsk = std::getenv("SPARK_DECODE_DOWN_SPLITK")) {
        decode_down_splitk_max_t_ = std::max(0, std::atoi(env_dsk));
    } else {
        decode_down_splitk_max_t_ = 0;
    }
    if (const char* env_gpm = std::getenv("SPARK_GPU_PREFILL_MOE")) {
        use_gpu_prefill_moe_ = (std::atoi(env_gpm) != 0);
    } else {
        use_gpu_prefill_moe_ = true;
    }
    if (const char* env_epf = std::getenv("SPARK_EXL3_PREFILL_FP8")) {
        use_exl3_prefill_fp8_ = (std::atoi(env_epf) != 0);
    } else {
        use_exl3_prefill_fp8_ = true;
    }
    if (const char* env_c2 = std::getenv("SPARK_DSPARK_CHAIN2")) {
        chain2_enabled_ = (std::atoi(env_c2) != 0);
    } else {
        chain2_enabled_ = true;
    }
    if (const char* env_tn = std::getenv("SPARK_TREE_NODES")) {
        max_tree_nodes_ = std::clamp(std::atoi(env_tn), 0, ErgoDSpark::MAX_TREE_NODES);
    } else {
        max_tree_nodes_ = 16;
    }
    float one_f = 1.0f;
    d_one_.alloc(sizeof(float));
    SPARK_CUDA_CHECK(cudaMemcpyAsync(d_one_.data(), &one_f, sizeof(float), cudaMemcpyHostToDevice, stream_));
    SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

    local_q_heads_ = cfg_.num_attention_heads / world;
    local_kv_heads_ = cfg_.num_key_value_heads / world;
    local_q_dim_ = local_q_heads_ * cfg_.head_dim;
    local_kv_dim_ = local_kv_heads_ * cfg_.head_dim;
    local_qkv_dim_ = local_q_dim_ + 2 * local_kv_dim_;
    local_dense_inter_ = cfg_.first_dense_intermediate_size / world;
    local_shared_inter_ = cfg_.shared_intermediate_size / world;
    num_local_experts_ = cfg_.num_experts / world;
    expert_start_ = rank * num_local_experts_;
    vocab_count_ = cfg_.vocab_size / world;
    vocab_start_ = rank * vocab_count_;

    auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[ErgoModel] rank %d/%d opening checkpoint %s ...\n",
                 rank, world, rt_.model_dir.c_str());

    CheckpointReader ckpt;
    ckpt.open_dir(rt_.model_dir, rank);

    auto quant_weight = [&](DeviceBuffer& bf16, int N, int K, bool transpose_first, FP8Weight& dst) {
        if (!use_fp8_) return;
        dst.N = N;
        dst.K = K;
        dst.w_fp8.alloc(static_cast<size_t>(N) * K);
        dst.scale.alloc(static_cast<size_t>(N) * sizeof(float));
        if (transpose_first) {
            DeviceBuffer tmp_t;
            tmp_t.alloc(static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
            kernels::ergo_transpose_bf16(bf16.as<__nv_bfloat16>(), tmp_t.as<__nv_bfloat16>(), K, N, stream_);
            kernels::ergo_quant_bf16_to_fp8_per_row(
                tmp_t.as<__nv_bfloat16>(), dst.w_fp8.data(), dst.scale.as<float>(), N, N, K, stream_);
        } else {
            kernels::ergo_quant_bf16_to_fp8_per_row(
                bf16.as<__nv_bfloat16>(), dst.w_fp8.data(), dst.scale.as<float>(), N, N, K, stream_);
        }
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        bf16.free();
    };

    // 1. Embeddings, final norm, lm_head (vocab-parallel TP-sharded)
    {
        const auto& einf = ckpt.info("tok_embeddings.weight");
        embed_dtype_ = einf.dtype;
        if (einf.shape[0] == vocab_count_) {
            ckpt.load_to_gpu("tok_embeddings.weight", tok_embeddings_, stream_);
        } else {
            ckpt.load_rows_to_gpu("tok_embeddings.weight", vocab_start_, vocab_count_, tok_embeddings_, stream_);
        }
        ckpt.load_to_gpu("norm.weight", final_norm_, stream_);
        const auto& oinf = ckpt.info("output.weight");
        if (oinf.shape[0] == vocab_count_) {
            ckpt.load_to_gpu("output.weight", lm_head_, stream_);
        } else {
            ckpt.load_rows_to_gpu("output.weight", vocab_start_, vocab_count_, lm_head_, stream_);
        }
        if (use_lm_head_fp8_) {
            quant_weight(lm_head_, vocab_count_, cfg_.hidden_size, /*transpose_first=*/false, lm_head_fp8_);
        }
    }

    // 2. Layers 0..63
    layers_.resize(cfg_.num_hidden_layers);
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        auto& lw = layers_[l];
        lw.is_moe = cfg_.is_moe_layer(l);
        const std::string p = "layers." + std::to_string(l) + ".";

        ckpt.load_to_gpu(p + "attention_norm.weight", lw.attention_norm, stream_);
        ckpt.load_to_gpu(p + "attention.q_norm.weight", lw.q_norm, stream_);
        ckpt.load_to_gpu(p + "attention.k_norm.weight", lw.k_norm, stream_);
        ckpt.load_to_gpu(p + "post_attention_norm.weight", lw.post_attention_norm, stream_);
        ckpt.load_to_gpu(p + "post_attention_residual.scale", lw.post_attention_residual_scale, stream_);
        lw.post_attention_alpha.alloc(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
        lw.post_attention_beta.alloc(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
        kernels::ergo_precompute_spherical_ab(lw.post_attention_residual_scale.as<float>(),
                                              lw.post_attention_alpha.as<float>(),
                                              lw.post_attention_beta.as<float>(),
                                              cfg_.hidden_size, stream_);
        ckpt.load_to_gpu(p + "ffn_norm.weight", lw.ffn_norm, stream_);
        ckpt.load_to_gpu(p + "post_ffn_norm.weight", lw.post_ffn_norm, stream_);
        ckpt.load_to_gpu(p + "post_ffn_residual.scale", lw.post_ffn_residual_scale, stream_);
        lw.post_ffn_alpha.alloc(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
        lw.post_ffn_beta.alloc(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
        kernels::ergo_precompute_spherical_ab(lw.post_ffn_residual_scale.as<float>(),
                                              lw.post_ffn_alpha.as<float>(),
                                              lw.post_ffn_beta.as<float>(),
                                              cfg_.hidden_size, stream_);

        load_wqkv_tp_slice(ckpt, p + "attention.wqkv.weight", rank, world,
                           cfg_.num_attention_heads, cfg_.num_key_value_heads,
                           cfg_.head_dim, cfg_.hidden_size, lw.wqkv, stream_);
        quant_weight(lw.wqkv, local_qkv_dim_, cfg_.hidden_size, /*transpose_first=*/false, lw.wqkv_fp8);

        const auto& woinf = ckpt.info(p + "attention.wo.weight");
        if (woinf.shape[1] == local_q_dim_) {
            ckpt.load_to_gpu(p + "attention.wo.weight", lw.wo, stream_);
        } else {
            ckpt.load_cols_to_gpu(p + "attention.wo.weight", rank * local_q_dim_, local_q_dim_, lw.wo, stream_);
        }
        quant_weight(lw.wo, cfg_.hidden_size, local_q_dim_, /*transpose_first=*/false, lw.wo_fp8);

        if (!lw.is_moe) {
            // Layer 0 dense MLP: up [32768, 8192] row-sharded, down [8192, 32768] col-sharded
            const auto& uinf = ckpt.info(p + "feed_forward.up.weight");
            if (uinf.shape[0] == local_dense_inter_) {
                ckpt.load_to_gpu(p + "feed_forward.up.weight", lw.dense_up, stream_);
            } else {
                ckpt.load_rows_to_gpu(p + "feed_forward.up.weight", rank * local_dense_inter_,
                                      local_dense_inter_, lw.dense_up, stream_);
            }
            quant_weight(lw.dense_up, local_dense_inter_, cfg_.hidden_size, /*transpose_first=*/false, lw.dense_up_fp8);

            const auto& dinf = ckpt.info(p + "feed_forward.down.weight");
            if (dinf.shape[1] == local_dense_inter_) {
                ckpt.load_to_gpu(p + "feed_forward.down.weight", lw.dense_down, stream_);
            } else {
                ckpt.load_cols_to_gpu(p + "feed_forward.down.weight", rank * local_dense_inter_,
                                      local_dense_inter_, lw.dense_down, stream_);
            }
            quant_weight(lw.dense_down, cfg_.hidden_size, local_dense_inter_, /*transpose_first=*/false, lw.dense_down_fp8);
        } else {
            // Router (replicated, kept exact BF16 -> FP32!)
            ckpt.load_to_gpu(p + "feed_forward.gate_kernel", lw.gate_kernel, stream_);
            ckpt.load_to_gpu(p + "feed_forward.router_bias", lw.router_bias, stream_);

            // Shared expert: native Ergo [in, out]!
            //   shared_up: [hidden, shared_inter] -> col-sharded across shared_inter!
            //   shared_down: [shared_inter, hidden] -> row-sharded across shared_inter!
            const auto& suinf = ckpt.info(p + "feed_forward.shared_up_proj");
            if (suinf.shape[1] == local_shared_inter_) {
                ckpt.load_to_gpu(p + "feed_forward.shared_up_proj", lw.shared_up, stream_);
            } else {
                ckpt.load_cols_to_gpu(p + "feed_forward.shared_up_proj", rank * local_shared_inter_,
                                      local_shared_inter_, lw.shared_up, stream_);
            }
            quant_weight(lw.shared_up, local_shared_inter_, cfg_.hidden_size, /*transpose_first=*/true, lw.shared_up_fp8);

            const auto& sdinf = ckpt.info(p + "feed_forward.shared_down_proj");
            if (sdinf.shape[0] == local_shared_inter_) {
                ckpt.load_to_gpu(p + "feed_forward.shared_down_proj", lw.shared_down, stream_);
            } else {
                ckpt.load_rows_to_gpu(p + "feed_forward.shared_down_proj", rank * local_shared_inter_,
                                      local_shared_inter_, lw.shared_down, stream_);
            }
            quant_weight(lw.shared_down, cfg_.hidden_size, local_shared_inter_, /*transpose_first=*/true, lw.shared_down_fp8);
            ckpt.load_to_gpu(p + "feed_forward.shared_expert_output_norm.scale", lw.shared_output_norm, stream_);

            // Per-expert output norm: [256, 8192] -> row-slice [expert_start, num_local_experts]
            const auto& eninf = ckpt.info(p + "feed_forward.expert_output_norm.scale");
            if (eninf.shape[0] == num_local_experts_) {
                ckpt.load_to_gpu(p + "feed_forward.expert_output_norm.scale", lw.local_expert_output_norm, stream_);
            } else {
                ckpt.load_rows_to_gpu(p + "feed_forward.expert_output_norm.scale", expert_start_,
                                      num_local_experts_, lw.local_expert_output_norm, stream_);
            }

            // Local EP4 EXL3 routed experts
            lw.up_projs.resize(num_local_experts_);
            lw.down_projs.resize(num_local_experts_);
            for (int le = 0; le < num_local_experts_; ++le) {
                int ge = expert_start_ + le;
                std::string ep = "model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(ge) + ".";
                auto& up = lw.up_projs[le];
                up.K = cfg_.hidden_size;
                up.N = cfg_.moe_intermediate_size;
                up.bpw = cfg_.exl3_up_bpw;
                ckpt.load_to_gpu(ep + "up_proj.trellis", up.trellis, stream_);
                ckpt.load_to_gpu(ep + "up_proj.suh", up.suh, stream_);
                ckpt.load_to_gpu(ep + "up_proj.svh", up.svh, stream_);

                auto& dn = lw.down_projs[le];
                dn.K = cfg_.moe_intermediate_size;
                dn.N = cfg_.hidden_size;
                dn.bpw = cfg_.exl3_down_bpw;
                ckpt.load_to_gpu(ep + "down_proj.trellis", dn.trellis, stream_);
                ckpt.load_to_gpu(ep + "down_proj.suh", dn.suh, stream_);
                ckpt.load_to_gpu(ep + "down_proj.svh", dn.svh, stream_);
            }

            // Pre-populate persistent GPU Exl3ExpertTask table for zero-sync GPU-driven MoE routing!
            std::vector<kernels::Exl3ExpertTask> base_tasks(num_local_experts_);
            for (int le = 0; le < num_local_experts_; ++le) {
                const auto& up = lw.up_projs[le];
                const auto& dn = lw.down_projs[le];
                base_tasks[le] = {
                    up.trellis.as<uint16_t>(), up.suh.as<half>(), up.svh.as<half>(),
                    dn.trellis.as<uint16_t>(), dn.suh.as<half>(), dn.svh.as<half>(),
                    0, 0,
                    lw.local_expert_output_norm.as<float>() + static_cast<size_t>(le) * cfg_.hidden_size
                };
            }
            lw.d_base_tasks.alloc(base_tasks.size() * sizeof(kernels::Exl3ExpertTask));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(lw.d_base_tasks.data(), base_tasks.data(),
                                             base_tasks.size() * sizeof(kernels::Exl3ExpertTask),
                                             cudaMemcpyHostToDevice, stream_));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }

        if ((l + 1) % 8 == 0 || l == cfg_.num_hidden_layers - 1) {
            ckpt.drop_all_page_caches();
            std::fprintf(stderr, "[ErgoModel] rank %d loaded layer %d/%d\n",
                         rank, l + 1, cfg_.num_hidden_layers);
        }
    }

    // 3. Allocate Hybrid Exact-BF16 / FP8 KV Cache (with chunk-safe local ring capacity!)
    kv_.init(cfg_, local_kv_heads_, rt_.max_seq_len, rt_.prefill_chunk_size);
    {
        std::vector<kernels::KvLayerCompactDesc> cdescs(cfg_.num_hidden_layers);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            cdescs[l] = {
                kv_.k_ptr(l), kv_.v_ptr(l),
                kv_.k_fp8_ptr(l), kv_.k_scale_ptr(l),
                kv_.v_fp8_ptr(l), kv_.v_scale_ptr(l),
                kv_.capacity(l), kv_.is_local(l) ? 1 : 0
            };
        }
        d_kv_compact_descs_.alloc(cdescs.size() * sizeof(kernels::KvLayerCompactDesc));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(d_kv_compact_descs_.data(), cdescs.data(),
                                         cdescs.size() * sizeof(kernels::KvLayerCompactDesc),
                                         cudaMemcpyHostToDevice, stream_));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // 4. Allocate activation buffers sized for max(max_chunk, MAX_SPEC_VERIFY = 32)
    const int C = rt_.prefill_chunk_size;
    const int C_min32 = std::max(C, MAX_SPEC_VERIFY);
    const int H = cfg_.hidden_size;
    d_token_ids_.alloc(C_min32 * sizeof(int32_t), /*mapped_host=*/true);
    d_positions_.alloc(C_min32 * sizeof(int32_t), /*mapped_host=*/true);
    d_tree_masks_.alloc(MAX_SPEC_VERIFY * sizeof(uint32_t), /*mapped_host=*/true);
    d_win_nodes_.alloc(MAX_SPEC_VERIFY * sizeof(int32_t), /*mapped_host=*/true);
    d_residual_.alloc(static_cast<size_t>(C_min32) * H * sizeof(float));
    d_normed_.alloc(static_cast<size_t>(C_min32) * H * sizeof(__nv_bfloat16));
    d_qkv_.alloc(static_cast<size_t>(C_min32) * local_qkv_dim_ * sizeof(__nv_bfloat16));
    d_q_.alloc(static_cast<size_t>(C_min32) * local_q_dim_ * sizeof(__nv_bfloat16));
    d_attn_out_.alloc(static_cast<size_t>(C_min32) * local_q_dim_ * sizeof(__nv_bfloat16));
    d_moe_pair_.alloc(2ull * static_cast<size_t>(C_min32) * H * sizeof(__nv_bfloat16));
    d_shared_hidden_.alloc(static_cast<size_t>(C_min32) * local_shared_inter_ * sizeof(__nv_bfloat16));
    d_dense_hidden_.alloc(static_cast<size_t>(C_min32) * local_dense_inter_ * sizeof(__nv_bfloat16));
    d_router_logits_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts * sizeof(float));
    d_top_ids_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(int32_t));
    d_top_weights_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(float));
    max_grouped_pairs_ = std::max(C_min32 * cfg_.num_experts_per_tok, 6144);
    d_expert_in_rot_.alloc(static_cast<size_t>(max_grouped_pairs_) * H * sizeof(half));
    d_expert_mid_rot_.alloc(static_cast<size_t>(max_grouped_pairs_) * cfg_.moe_intermediate_size * sizeof(half));
    d_expert_slots_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * H * sizeof(__nv_bfloat16));
    // Mapped pinned buffers (zero-copy on GB10 unified memory — zero H2D/D2H stream stalls!)
    pinned_top_ids_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(int32_t), /*mapped_host=*/true);
    pinned_grouped_toks_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(int32_t), /*mapped_host=*/true);
    pinned_grouped_slots_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(int32_t), /*mapped_host=*/true);
    pinned_pair_task_idx_.alloc(static_cast<size_t>(C_min32) * cfg_.num_experts_per_tok * sizeof(int32_t), /*mapped_host=*/true);
    pinned_expert_tasks_.alloc(static_cast<size_t>(num_local_experts_) * sizeof(kernels::Exl3ExpertTask), /*mapped_host=*/true);
    pinned_prefill_tiles_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(kernels::Exl3PrefillTile), /*mapped_host=*/true);
    // Atomic Split-K=4 EXL3 scratch: 4 splits * 256 grouped pairs * 8192 floats + self-resetting U32 counters!
    d_exl3_scratch_.alloc(4ull * 256ull * H * sizeof(float));
    d_splitk_counters_.alloc(256ull * 64ull * sizeof(uint32_t));
    d_splitk_counters_.zero(stream_);
    // Multi-token Split-KV FlashDecoding scratch: up to 64 splits * MAX_SPEC_VERIFY(64) tokens * local_q_heads * 130 floats (~34 MiB!)
    d_attn_scratch_.alloc(static_cast<size_t>(MAX_SPEC_VERIFY) * 64ull * local_q_heads_ * 130ull * sizeof(float));

    if (use_fp8_) {
        const int c_pad = std::max(32, (C + 15) & ~15);
        const int max_k_main = std::max(H, local_dense_inter_);
        // Main FP8 output buffer stores BF16 (2B) for all hidden/qkv/dense GEMMs and FP32 (4B) only for lm_head (<=32 rows)!
        const size_t max_c_main_bytes = std::max<size_t>(
            static_cast<size_t>(c_pad) * std::max({H, local_qkv_dim_, local_dense_inter_}) * sizeof(__nv_bfloat16),
            static_cast<size_t>(MAX_SPEC_VERIFY) * static_cast<size_t>(vocab_count_) * sizeof(float));
        d_fp8_a_.alloc(static_cast<size_t>(c_pad) * max_k_main);
        d_fp8_a_scale_.alloc(static_cast<size_t>(c_pad) * sizeof(float));
        d_fp8_c_f32_.alloc(max_c_main_bytes);

        const int max_k_sh = std::max(H, local_shared_inter_);
        d_fp8_a_sh_.alloc(static_cast<size_t>(c_pad) * max_k_sh);
        d_fp8_a_scale_sh_.alloc(static_cast<size_t>(c_pad) * sizeof(float));
        d_fp8_c_f32_sh_.alloc(static_cast<size_t>(c_pad) * max_k_sh * sizeof(__nv_bfloat16));
    }
    if (use_exl3_prefill_fp8_) {
        // Zero-sync fused FP8 m16n8k32 prefill scale vectors (512 KiB total; FP8 activations reuse d_expert_in_rot_!)
        d_exl3_in_scales_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(float));
        d_exl3_mid_scales_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(float));
    }
    // Room for up to MAX_SPEC_VERIFY = 32 logit rows during multi-block / PLD-20 speculative verification!
    const int max_verify_rows = MAX_SPEC_VERIFY;
    d_logits_.alloc(static_cast<size_t>(max_verify_rows) * vocab_count_ * sizeof(float));
    d_argmax_send_.alloc(static_cast<size_t>(max_verify_rows) * 2 * sizeof(float), /*mapped_host=*/true);
    d_argmax_recv_.alloc(static_cast<size_t>(world) * max_verify_rows * 2 * sizeof(float), /*mapped_host=*/true);
    d_sample_send_.alloc(static_cast<size_t>(max_verify_rows) * kernels::SAMPLE_SUMMARY_FLOATS * sizeof(float), /*mapped_host=*/true);
    d_sample_recv_.alloc(static_cast<size_t>(world) * max_verify_rows * kernels::SAMPLE_SUMMARY_FLOATS * sizeof(float), /*mapped_host=*/true);
    d_router_split_.alloc(12ull * 32ull * cfg_.num_experts * sizeof(float));
    d_gpu_tasks_.alloc(static_cast<size_t>(num_local_experts_) * sizeof(kernels::Exl3ExpertTask));
    d_gpu_gtoks_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(int32_t));
    d_gpu_gslots_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(int32_t));
    d_gpu_ptask_.alloc(static_cast<size_t>(max_grouped_pairs_) * sizeof(int32_t));
    max_prefill_tiles_ = (max_grouped_pairs_ / 32) + num_local_experts_ + 64;
    d_gpu_prefill_tiles_.alloc(static_cast<size_t>(max_prefill_tiles_) * sizeof(kernels::Exl3PrefillTile));
    cached_top_ids_.resize(static_cast<size_t>(C) * cfg_.num_experts_per_tok);
    expert_toks_.resize(num_local_experts_);
    expert_slots_.resize(num_local_experts_);
    for (int le = 0; le < num_local_experts_; ++le) {
        expert_toks_[le].reserve(C);
        expert_slots_[le].reserve(C);
    }

    // 5. Optional Amazon-FMR/Ergo-dspark block-8 lossless speculative drafter
    //    (ingest_taps already streams in 2048-token slices, saving ~560 MiB of duplicate scratch for large prefill chunks!)
    if (!rt_.dspark_dir.empty()) {
        d_taps_.alloc(static_cast<size_t>(C_min32) * ErgoDSpark::NUM_TAPS * H * sizeof(__nv_bfloat16));
        dspark_.load(rt_.dspark_dir, cfg_, *comm_, lt_handle_, lt_workspace_, stream_, std::min(C_min32, 2048));
    }

    // 6. Dedicated 2nd RoCE channel (up to 128 MiB 1-pass chunk for T=8192!) overlapping shared-expert AllReduce with EXL3!
    comm_->barrier();
    if (world > 1 && enable_overlap_shared_roce_) {
        const size_t sh_chunk_b = std::max<size_t>(64ull * 1024 * 1024, static_cast<size_t>(C_min32) * H * 2);
        comm_shared_ = create_roce_comm(rank, world, rt_.master_ip, rt_.master_port + 1,
                                        rt_.roce_hca, rt_.roce_gid_index, sh_chunk_b);
        // Disable 8-subchunk pipelining on background comm_shared_ so it fires 3 kernels instead of 24 on high_prio stream_shared_!
        comm_shared_->set_pipelined(false);
        shared_thread_ = std::thread([this]() {
            const int hidden = cfg_.hidden_size;
            while (true) {
                int job_T = 0;
                __nv_bfloat16* job_ptr = nullptr;
                {
                    std::unique_lock<std::mutex> lk(shared_mu_);
                    shared_cv_.wait(lk, [this]() { return shared_stop_ || shared_busy_; });
                    if (shared_stop_) break;
                    job_T = shared_job_T_;
                    job_ptr = shared_job_ptr_;
                }
                comm_shared_->all_reduce_sum(job_ptr, job_ptr,
                                             static_cast<size_t>(job_T) * hidden,
                                             DType::BF16, stream_shared_);
                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_shared_));
                {
                    std::lock_guard<std::mutex> lk(shared_mu_);
                    shared_busy_ = false;
                }
                shared_cv_.notify_one();
            }
        });
    }

    comm_->barrier();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    std::fprintf(stderr,
                 "[ErgoModel] rank %d READY in %.1fs | KV cache: %.2f GiB (max_seq=%d, %s) | "
                 "GPU mem free: %.2f / %.2f GiB\n",
                 rank, sec, kv_.total_bytes() / (1024.0 * 1024.0 * 1024.0), rt_.max_seq_len,
                 kv_.use_fp8_global() ? "dynamic FP8 global + exact BF16 local" : "exact BF16",
                 free_b / (1024.0 * 1024.0 * 1024.0), tot_b / (1024.0 * 1024.0 * 1024.0));
}

void ErgoModel::reset_cache() {
    kv_.reset();
    spec_queue_.clear();
    cached_tokens_.clear();
    spec_blocks_ = 0;
    spec_accepted_total_ = 0;
    ema_spec_accept_ = 5.0f;
    adaptive_max_draft_ = ErgoDSpark::BLOCK_SIZE;
    pld_cooldown_ = 0;
    pld_streak_ = false;
    pld_streak_level_ = 0;
    last_pld_mismatch_pos_ = -1;
    tokens_since_pld_hit_ = 9999;
    chain2_pause_ = 0;
    if (dspark_.is_loaded()) dspark_.reset();
}

void ErgoModel::forward_chunk(const int32_t* h_tokens, int T, int logits_rows,
                              const int32_t* h_tree_depths, const uint32_t* h_tree_masks) {
    const int H = cfg_.hidden_size;
    const int past_len = kv_.seq_len();
    const float eps = cfg_.rms_norm_eps;
    const bool is_tree = (h_tree_depths != nullptr && h_tree_masks != nullptr);
    const bool do_prof = (comm_->rank() == 0 &&
                          (profile_enabled_ || std::getenv("SPARK_PROFILE") != nullptr ||
                           ::access("/tmp/spark_profile", F_OK) == 0));
    double t_attn_gemm = 0, t_attn_flash = 0, t_attn_roce = 0, t_router = 0, t_exl3 = 0, t_moe_roce = 0, t_norms = 0, t_lm = 0;
    double tm_gath = 0, tm_up128 = 0, tm_up64 = 0, tm_quant = 0, tm_dn128 = 0, tm_dn64 = 0, tm_rms = 0;
    auto now_ms = [&]() -> double {
        if (!do_prof) return 0.0;
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_step0 = do_prof ? now_ms() : 0.0;

    // Write tokens, RoPE positions, and optional tree ancestor masks directly into mapped pinned memory (zero H2D copy!)
    std::memcpy(d_token_ids_.host_as<int32_t>(), h_tokens, T * sizeof(int32_t));
    int32_t* h_pos = d_positions_.host_as<int32_t>();
    if (is_tree) {
        for (int i = 0; i < T; ++i) h_pos[i] = past_len + h_tree_depths[i];
        std::memcpy(d_tree_masks_.host_as<uint32_t>(), h_tree_masks, T * sizeof(uint32_t));
    } else {
        for (int i = 0; i < T; ++i) h_pos[i] = past_len + i;
    }

    // 1. Embedding lookup (vocab-parallel -> AllReduce FP32 residual)
    kernels::ergo_embedding_lookup(
        d_token_ids_.as<int32_t>(), tok_embeddings_.data(), embed_dtype_,
        d_residual_.as<float>(), T, H, vocab_start_, vocab_count_, stream_);
    comm_->all_reduce_sum(d_residual_.data(), d_residual_.data(),
                          static_cast<size_t>(T) * H, DType::FP32, stream_);

    // Initial pre-attention RMSNorm for layer 0
    kernels::ergo_rmsnorm_f32_to_bf16(
        d_residual_.as<float>(), layers_[0].attention_norm.as<float>(),
        d_normed_.as<__nv_bfloat16>(), T, H, eps, stream_);
    if (T < MAX_SPEC_VERIFY) {
        // Zero padding rows [T..31] ONCE per forward_chunk (2 us) so 1.8ms Tensor Core cuBLASLt router GEMM never sees stale data!
        SPARK_CUDA_CHECK(cudaMemsetAsync(
            d_normed_.as<__nv_bfloat16>() + static_cast<size_t>(T) * H, 0,
            static_cast<size_t>(MAX_SPEC_VERIFY - T) * H * sizeof(__nv_bfloat16), stream_));
    }

    // 2. 64 Transformer layers
    const float global_qk_scale = cfg_.global_qk_scale();
    const float attn_scale = cfg_.attn_scale();

    // Contiguous pointers inside d_moe_pair_: [routed (T*H), shared (T*H)]
    __nv_bfloat16* d_branch_ptr = d_moe_pair_.as<__nv_bfloat16>();
    __nv_bfloat16* d_shared_ptr = d_moe_pair_.as<__nv_bfloat16>() + static_cast<size_t>(T) * H;

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];
        const bool is_local = kv_.is_local(l);

        // --- A. Attention ---
        double tp0 = now_ms();
        // wqkv: [local_qkv_dim, H] (layers 1..63 are already FP8-quantized inside layer l-1's post-FFN norm!)
        const int M_fp8_pad = (T <= 16) ? 16 : ((T + 15) & ~15);
        if (use_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), lw.wqkv_fp8, d_qkv_.data(), T, local_qkv_dim_, H,
                     DType::BF16, false, nullptr, false, /*pre_quantized=*/(l > 0 && H == 8192));
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.wqkv.as<__nv_bfloat16>(),
                      d_qkv_.data(), T, local_qkv_dim_, H, /*trans_b=*/true);
        }

        // Fused QKV split + QK RMSNorm + Interleaved RoPE (local) / NoPE (global) + KV cache write (BF16 or FP8!)
        kernels::ergo_qkv_norm_rope_cache(
            d_qkv_.as<__nv_bfloat16>(),
            lw.q_norm.as<float>(), lw.k_norm.as<float>(),
            d_positions_.as<int32_t>(),
            d_q_.as<__nv_bfloat16>(),
            kv_.k_ptr(l), kv_.v_ptr(l),
            T, local_q_heads_, local_kv_heads_, cfg_.head_dim,
            kv_.capacity(l), is_local, eps, cfg_.rope_theta,
            is_local ? 0.0f : global_qk_scale, stream_,
            kv_.k_fp8_ptr(l), kv_.k_scale_ptr(l),
            kv_.v_fp8_ptr(l), kv_.v_scale_ptr(l),
            is_tree ? past_len : -1);
        double tp1 = now_ms();
        t_attn_gemm += (tp1 - tp0);

        // Hybrid FlashAttention (prefill or GQA 8:1 Shared-KV Split-KV FlashDecoding across 1M FP8+BF16 KV + tree mask!)
        kernels::hybrid_flash_attention_bf16(
            d_q_.as<__nv_bfloat16>(), kv_.k_ptr(l), kv_.v_ptr(l),
            d_attn_out_.as<__nv_bfloat16>(), d_attn_scratch_.as<float>(),
            T, past_len, local_q_heads_, local_kv_heads_, cfg_.head_dim,
            kv_.capacity(l), kv_.local_window(), is_local, attn_scale, stream_,
            kv_.k_fp8_ptr(l), kv_.k_scale_ptr(l),
            kv_.v_fp8_ptr(l), kv_.v_scale_ptr(l),
            is_tree ? d_tree_masks_.as<uint32_t>() : nullptr,
            is_tree ? d_positions_.as<int32_t>() : nullptr);
        double tp2 = now_ms();
        t_attn_flash += (tp2 - tp1);

        // Output projection wo: [H, local_q_dim] -> TP4 AllReduce
        if (use_fp8_) {
            gemm_fp8(d_attn_out_.as<__nv_bfloat16>(), lw.wo_fp8, d_branch_ptr, T, H, local_q_dim_);
        } else {
            gemm_bf16(d_attn_out_.as<__nv_bfloat16>(), lw.wo.as<__nv_bfloat16>(),
                      d_branch_ptr, T, H, local_q_dim_, /*trans_b=*/true);
        }
        double tp3 = now_ms();
        t_attn_gemm += (tp3 - tp2);
        comm_->all_reduce_sum(d_branch_ptr, d_branch_ptr,
                              static_cast<size_t>(T) * H, DType::BF16, stream_);
        double tp4 = now_ms();
        t_attn_roce += (tp4 - tp3);

        // Fused vectorized post-attention norm + precomputed spherical residual + pre-FFN norm + direct FP8 quant!
        const bool skip_attn_bf16 = (use_fp8_ && !lw.is_moe && H == 8192);
        kernels::ergo_spherical_residual_norm_ab(
            d_branch_ptr, d_residual_.as<float>(),
            lw.post_attention_norm.as<float>(),
            lw.post_attention_alpha.as<float>(), lw.post_attention_beta.as<float>(),
            lw.ffn_norm.as<float>(),
            /*shared=*/nullptr, /*shared_scale=*/nullptr,
            d_residual_.as<float>(), skip_attn_bf16 ? nullptr : d_normed_.as<__nv_bfloat16>(),
            T, H, eps, stream_,
            (use_fp8_ && H == 8192) ? (lw.is_moe ? d_fp8_a_sh_.data() : d_fp8_a_.data()) : nullptr,
            (use_fp8_ && H == 8192) ? (lw.is_moe ? d_fp8_a_scale_sh_.as<float>() : d_fp8_a_scale_.as<float>()) : nullptr,
            M_fp8_pad);
        double tp5 = now_ms();
        t_norms += (tp5 - tp4);

        // --- B. Feed-Forward (Dense on Layer 0, MoE on Layers 1..63) ---
        const float* next_attn_norm = (l + 1 < cfg_.num_hidden_layers)
                                          ? layers_[l + 1].attention_norm.as<float>()
                                          : nullptr;

        if (!lw.is_moe) {
            // Layer 0 dense MLP (TP-sharded; pre-quantized by post-attn norm + fused ReLU^2 inside FP8 BF16 epilogue!)
            if (use_fp8_) {
                gemm_fp8(d_normed_.as<__nv_bfloat16>(), lw.dense_up_fp8, d_dense_hidden_.data(),
                         T, local_dense_inter_, H, DType::BF16, false, nullptr, /*apply_relu2=*/true,
                         /*pre_quantized=*/(H == 8192), /*out_quant_fp8=*/(local_dense_inter_ <= 8192));
            } else {
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.dense_up.as<__nv_bfloat16>(),
                          d_dense_hidden_.data(), T, local_dense_inter_, H, /*trans_b=*/true);
                kernels::ergo_relu2_bf16(d_dense_hidden_.as<__nv_bfloat16>(),
                                         d_dense_hidden_.as<__nv_bfloat16>(),
                                         static_cast<int64_t>(T) * local_dense_inter_, stream_);
            }
            if (use_fp8_) {
                gemm_fp8(d_dense_hidden_.as<__nv_bfloat16>(), lw.dense_down_fp8, d_branch_ptr,
                         T, H, local_dense_inter_, DType::BF16, false, nullptr, false,
                         /*pre_quantized=*/(local_dense_inter_ <= 8192));
            } else {
                gemm_bf16(d_dense_hidden_.as<__nv_bfloat16>(), lw.dense_down.as<__nv_bfloat16>(),
                          d_branch_ptr, T, H, local_dense_inter_, /*trans_b=*/true);
            }
            comm_->all_reduce_sum(d_branch_ptr, d_branch_ptr,
                                  static_cast<size_t>(T) * H, DType::BF16, stream_);

            const bool skip_ffn_bf16 = (use_fp8_ && next_attn_norm != nullptr && H == 8192);
            kernels::ergo_spherical_residual_norm_ab(
                d_branch_ptr, d_residual_.as<float>(),
                lw.post_ffn_norm.as<float>(),
                lw.post_ffn_alpha.as<float>(), lw.post_ffn_beta.as<float>(),
                next_attn_norm,
                /*shared=*/nullptr, /*shared_scale=*/nullptr,
                d_residual_.as<float>(), (next_attn_norm && !skip_ffn_bf16) ? d_normed_.as<__nv_bfloat16>() : nullptr,
                T, H, eps, stream_,
                (use_fp8_ && next_attn_norm && H == 8192) ? d_fp8_a_.data() : nullptr,
                (use_fp8_ && next_attn_norm && H == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                M_fp8_pad);
        } else {
            const bool overlap_shared_roce = (enable_overlap_shared_roce_ && T > MAX_SPEC_VERIFY && comm_shared_ != nullptr);
            const int top_k = cfg_.num_experts_per_tok;

            double tr0 = now_ms(), tr1 = 0.0, tr2 = 0.0;
            if (T <= MAX_SPEC_VERIFY) {
                // ==================== ZERO-SYNC 100% GPU-DRIVEN DECODE / SPEC-VERIFY PATH (T <= 64) ====================
                // 1) Tensor Core BF16 Router GEMM + 1.5us GPU task builder!
                const int M_rpad = (T <= 8) ? 8 : ((T <= 16) ? 16 : ((T <= 32) ? 32 : 64));
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.gate_kernel.as<__nv_bfloat16>(),
                          d_router_logits_.data(), M_rpad, cfg_.num_experts, H,
                          /*trans_b=*/false, DType::FP32);
                kernels::ergo_sigmoid_topk_router(
                    d_router_logits_.as<float>(), lw.router_bias.as<float>(),
                    d_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    T, cfg_.num_experts, top_k,
                    cfg_.moe_routed_scaling_factor, stream_);
                kernels::ergo_build_moe_tasks_gpu(
                    d_top_ids_.as<int32_t>(),
                    lw.d_base_tasks.as<kernels::Exl3ExpertTask>(),
                    d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                    d_gpu_gtoks_.as<int32_t>(),
                    d_gpu_gslots_.as<int32_t>(),
                    d_gpu_ptask_.as<int32_t>(),
                    T, top_k, expert_start_, num_local_experts_, stream_);
                SPARK_CUDA_CHECK(cudaEventRecord(ev_norm_ready_, stream_));
                tr1 = now_ms();
                t_router += (tr1 - tr0);

                // 2) Overlap shared expert on normal-priority stream_shared_decode_ AFTER router+task-builder are queued!
                //    Hardware A/B verified -8.2 ms/block faster than high_prio preemption when paired with Split-K=4 up_proj!
                SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_shared_decode_, ev_norm_ready_, 0));
                if (use_fp8_) {
                    gemm_fp8(d_normed_.as<__nv_bfloat16>(), lw.shared_up_fp8,
                             d_shared_hidden_.data(), T, local_shared_inter_, H, DType::BF16,
                             /*on_shared_stream=*/true, stream_shared_decode_, /*apply_relu2=*/true,
                             /*pre_quantized=*/(H == 8192), /*out_quant_fp8=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.shared_up.as<__nv_bfloat16>(),
                              d_shared_hidden_.data(), T, local_shared_inter_, H, /*trans_b=*/false,
                              DType::BF16, stream_shared_decode_, &lt_workspace_shared_);
                    kernels::ergo_relu2_bf16(d_shared_hidden_.as<__nv_bfloat16>(),
                                             d_shared_hidden_.as<__nv_bfloat16>(),
                                             static_cast<int64_t>(T) * local_shared_inter_, stream_shared_decode_);
                }
                if (use_fp8_) {
                    gemm_fp8(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down_fp8,
                             d_shared_ptr, T, H, local_shared_inter_, DType::BF16,
                             /*on_shared_stream=*/true, stream_shared_decode_, false,
                             /*pre_quantized=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down.as<__nv_bfloat16>(),
                              d_shared_ptr, T, H, local_shared_inter_, /*trans_b=*/false,
                              DType::BF16, stream_shared_decode_, &lt_workspace_shared_);
                }
                SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, stream_shared_decode_));

                // 3) Execute active compacted local EXL3 experts using 99.95%-quantile est_local grid!
                //    Only use Split-K=4 on up_proj when T <= decode_up_splitk_max_t_ (5); for T >= 6, N=4096 (32 blocks/expert)
                //    already launches 800-1400 CTAs (17-29 waves on 48 SMs!) with ZERO split_z L2 traffic & ZERO __threadfence()!
                const int max_pairs = T * top_k;
                const int max_active = std::min(num_local_experts_, max_pairs);
                const int world = comm_->world_size();
                const int est_local = (world > 1) ? ((max_pairs + world - 1) / world + 10) : max_pairs;
                const int grid_pairs = std::clamp(est_local, 8, max_pairs);
                const int grid_active = std::clamp(est_local, 8, max_active);
                const bool use_up_sk = (use_decode_splitk_ && T <= decode_up_splitk_max_t_);
                kernels::exl3_grouped_gather_rot_in_bf16(
                    d_normed_.as<__nv_bfloat16>(),
                    d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                    d_gpu_ptask_.as<int32_t>(),
                    d_gpu_gtoks_.as<int32_t>(),
                    d_expert_in_rot_.as<half>(), max_pairs, H, stream_, grid_pairs);
                kernels::exl3_grouped_up_relu2_rot(
                    d_expert_in_rot_.as<half>(),
                    d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                    d_expert_mid_rot_.as<half>(), max_active, H, cfg_.moe_intermediate_size,
                    cfg_.exl3_up_bpw, stream_,
                    use_up_sk ? d_exl3_scratch_.as<float>() : nullptr,
                    nullptr, max_pairs, grid_active,
                    use_up_sk ? d_splitk_counters_.as<uint32_t>() : nullptr);
                const bool use_dn_sk = (use_decode_splitk_ && T <= decode_down_splitk_max_t_);
                kernels::exl3_grouped_down_scatter(
                    d_expert_mid_rot_.as<half>(),
                    d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                    d_gpu_gtoks_.as<int32_t>(),
                    d_gpu_gslots_.as<int32_t>(),
                    d_expert_slots_.as<__nv_bfloat16>(), max_active, cfg_.moe_intermediate_size, H,
                    top_k, cfg_.exl3_down_bpw, stream_,
                    use_dn_sk ? d_exl3_scratch_.as<float>() : nullptr,
                    nullptr, max_pairs, grid_active,
                    use_dn_sk ? d_splitk_counters_.as<uint32_t>() : nullptr);

                double m_rms0 = now_ms();
                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_expert_slots_.as<__nv_bfloat16>(),
                    lw.local_expert_output_norm.as<float>(),
                    d_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    d_branch_ptr,
                    T, H, expert_start_, num_local_experts_, top_k, eps, stream_);
                tm_rms += (now_ms() - m_rms0);

                SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
                tr2 = now_ms();
                t_exl3 += (tr2 - tr1);
            } else if (use_gpu_prefill_moe_ && T * top_k <= max_grouped_pairs_) {
                // ==================== ZERO-SYNC 100% GPU-DRIVEN PREFILL PATH (T > 32, 0 host syncs across 63 layers!) ====================
                // For T >= 2560: Hybrid BM=128 (m_rem >= 65) + BM=64 (m_rem <= 64) Fused Blackwell FP8 m16n8k32!
                // For 512 <= T < 2560: Pure BM=64 Fused Blackwell FP8 m16n8k32 (3 CTAs/SM, half MMAs/s_a)!
                const bool run_fp8_mma = (use_exl3_prefill_fp8_ && T >= 512);
                const bool fp8_use_128 = (run_fp8_mma && T >= 2560);
                const int tile_bm = run_fp8_mma ? (fp8_use_128 ? 128 : 64) : ((T >= 1024) ? 64 : 32);
                const int max_pairs = T * top_k;
                const int world = comm_->world_size();
                const int max_tiles_bound = std::min(max_prefill_tiles_, (max_pairs / tile_bm) + num_local_experts_ + 8);
                // 2x skew-proof grid bounds eliminate 2nd-wave sequential tile striding when any EP4 rank gets >25% pairs!
                const int est_local_pairs = (world > 1) ? (((max_pairs + world - 1) / world) * 2 + 1024) : max_pairs;
                const int grid_pairs = std::clamp(est_local_pairs, 128, max_pairs);
                const int est_local_tiles = (world > 1)
                                                ? ((max_pairs / (world * tile_bm)) * 2 + num_local_experts_ + 32)
                                                : max_tiles_bound;
                const int grid_tiles = std::clamp(est_local_tiles, 32, max_tiles_bound);

                // 1) Run BF16 router + 5 us GPU counting sort / tile builder FIRST on uncontested stream_!
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.gate_kernel.as<__nv_bfloat16>(),
                          d_router_logits_.data(), T, cfg_.num_experts, H,
                          /*trans_b=*/false, DType::FP32);
                kernels::ergo_sigmoid_topk_router(
                    d_router_logits_.as<float>(), lw.router_bias.as<float>(),
                    d_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    T, cfg_.num_experts, top_k,
                    cfg_.moe_routed_scaling_factor, stream_);
                kernels::ergo_build_prefill_moe_tiles_gpu(
                    d_top_ids_.as<int32_t>(),
                    lw.d_base_tasks.as<kernels::Exl3ExpertTask>(),
                    d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                    d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                    d_gpu_gtoks_.as<int32_t>(),
                    d_gpu_gslots_.as<int32_t>(),
                    d_gpu_ptask_.as<int32_t>(),
                    T, top_k, expert_start_, num_local_experts_,
                    tile_bm, max_pairs, max_tiles_bound, stream_);
                SPARK_CUDA_CHECK(cudaEventRecord(ev_norm_ready_, stream_));
                tr1 = now_ms();
                t_router += (tr1 - tr0);

                // 2) Queue shared_up/down on high_prio stream_shared_ AFTER ev_norm_ready_ (0 router preemption!)
                //    and wake background comm_shared_ RoCE thread to overlap 100% with EXL3!
                SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_shared_, ev_norm_ready_, 0));
                if (use_fp8_) {
                    gemm_fp8(d_normed_.as<__nv_bfloat16>(), lw.shared_up_fp8,
                             d_shared_hidden_.data(), T, local_shared_inter_, H, DType::BF16,
                             /*on_shared_stream=*/true, nullptr, /*apply_relu2=*/true,
                             /*pre_quantized=*/(H == 8192), /*out_quant_fp8=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.shared_up.as<__nv_bfloat16>(),
                              d_shared_hidden_.data(), T, local_shared_inter_, H, /*trans_b=*/false,
                              DType::BF16, stream_shared_, &lt_workspace_shared_);
                    kernels::ergo_relu2_bf16(d_shared_hidden_.as<__nv_bfloat16>(),
                                             d_shared_hidden_.as<__nv_bfloat16>(),
                                             static_cast<int64_t>(T) * local_shared_inter_, stream_shared_);
                }
                if (use_fp8_) {
                    gemm_fp8(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down_fp8,
                             d_shared_ptr, T, H, local_shared_inter_, DType::BF16, /*on_shared_stream=*/true,
                             nullptr, false, /*pre_quantized=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down.as<__nv_bfloat16>(),
                              d_shared_ptr, T, H, local_shared_inter_, /*trans_b=*/false,
                              DType::BF16, stream_shared_, &lt_workspace_shared_);
                }
                if (overlap_shared_roce) {
                    {
                        std::lock_guard<std::mutex> lk(shared_mu_);
                        shared_job_T_ = T;
                        shared_job_ptr_ = d_shared_ptr;
                        shared_busy_ = true;
                    }
                    shared_cv_.notify_one();
                } else {
                    SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, stream_shared_));
                }

                // 3) Queue grouped gather + EXL3 (Fused FP8 m16n8k32 BM=128/64 OR FP16 BM=64/32) + expert RMSNorm (ZERO host sync!)
                if (run_fp8_mma) {
                    double m0 = now_ms();
                    kernels::exl3_grouped_gather_rot_in_fp8(
                        d_normed_.as<__nv_bfloat16>(),
                        d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                        d_gpu_ptask_.as<int32_t>(),
                        d_gpu_gtoks_.as<int32_t>(),
                        d_expert_in_rot_.data(), d_exl3_in_scales_.as<float>(),
                        max_pairs, H, stream_, grid_pairs);
                    double m1 = now_ms();
                    tm_gath += (m1 - m0);
                    if (fp8_use_128) {
                        kernels::exl3_grouped_prefill128_fp8_up_relu2_rot(
                            d_expert_in_rot_.data(),
                            d_exl3_in_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_expert_mid_rot_.as<half>(), max_tiles_bound, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_, grid_tiles, /*min_m=*/65);
                        double m2 = now_ms();
                        tm_up128 += (m2 - m1);
                        kernels::exl3_grouped_prefill64_fp8_up_relu2_rot(
                            d_expert_in_rot_.data(),
                            d_exl3_in_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_expert_mid_rot_.as<half>(), max_tiles_bound, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_, grid_tiles, /*tile_bm_arg=*/128);
                        double m3 = now_ms();
                        tm_up64 += (m3 - m2);
                    } else {
                        kernels::exl3_grouped_prefill64_fp8_up_relu2_rot(
                            d_expert_in_rot_.data(),
                            d_exl3_in_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_expert_mid_rot_.as<half>(), max_tiles_bound, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_, grid_tiles, /*tile_bm_arg=*/64);
                        double m3 = now_ms();
                        tm_up64 += (m3 - m1);
                    }
                    double m4 = now_ms();
                    // Reuse d_expert_in_rot_ (now dead after up_proj!) for mid_fp8 -> ZERO extra VRAM!
                    kernels::exl3_grouped_quant_f16_to_fp8(
                        d_expert_mid_rot_.as<half>(),
                        d_gpu_ptask_.as<int32_t>(),
                        d_expert_in_rot_.data(), d_exl3_mid_scales_.as<float>(),
                        max_pairs, cfg_.moe_intermediate_size, stream_, grid_pairs);
                    double m5 = now_ms();
                    tm_quant += (m5 - m4);
                    if (fp8_use_128) {
                        kernels::exl3_grouped_prefill128_fp8_down_scatter(
                            d_expert_in_rot_.data(),
                            d_exl3_mid_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_gpu_gtoks_.as<int32_t>(),
                            d_gpu_gslots_.as<int32_t>(),
                            d_expert_slots_.as<__nv_bfloat16>(), max_tiles_bound, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_, grid_tiles, /*min_m=*/65);
                        double m6 = now_ms();
                        tm_dn128 += (m6 - m5);
                        kernels::exl3_grouped_prefill64_fp8_down_scatter(
                            d_expert_in_rot_.data(),
                            d_exl3_mid_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_gpu_gtoks_.as<int32_t>(),
                            d_gpu_gslots_.as<int32_t>(),
                            d_expert_slots_.as<__nv_bfloat16>(), max_tiles_bound, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_, grid_tiles, /*tile_bm_arg=*/128);
                        double m7 = now_ms();
                        tm_dn64 += (m7 - m6);
                    } else {
                        kernels::exl3_grouped_prefill64_fp8_down_scatter(
                            d_expert_in_rot_.data(),
                            d_exl3_mid_scales_.as<float>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_gpu_gtoks_.as<int32_t>(),
                            d_gpu_gslots_.as<int32_t>(),
                            d_expert_slots_.as<__nv_bfloat16>(), max_tiles_bound, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_, grid_tiles, /*tile_bm_arg=*/64);
                        double m7 = now_ms();
                        tm_dn64 += (m7 - m5);
                    }
                } else {
                    kernels::exl3_grouped_gather_rot_in_bf16(
                        d_normed_.as<__nv_bfloat16>(),
                        d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                        d_gpu_ptask_.as<int32_t>(),
                        d_gpu_gtoks_.as<int32_t>(),
                        d_expert_in_rot_.as<half>(), max_pairs, H, stream_, grid_pairs);
                    if (tile_bm == 64) {
                        kernels::exl3_grouped_prefill64_up_relu2_rot(
                            d_expert_in_rot_.as<half>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_expert_mid_rot_.as<half>(), max_tiles_bound, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_, grid_tiles);
                        kernels::exl3_grouped_prefill64_down_scatter(
                            d_expert_mid_rot_.as<half>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_gpu_gtoks_.as<int32_t>(),
                            d_gpu_gslots_.as<int32_t>(),
                            d_expert_slots_.as<__nv_bfloat16>(), max_tiles_bound, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_, grid_tiles);
                    } else {
                        kernels::exl3_grouped_prefill_up_relu2_rot(
                            d_expert_in_rot_.as<half>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_expert_mid_rot_.as<half>(), max_tiles_bound, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_, grid_tiles);
                        kernels::exl3_grouped_prefill_down_scatter(
                            d_expert_mid_rot_.as<half>(),
                            d_gpu_tasks_.as<kernels::Exl3ExpertTask>(),
                            d_gpu_prefill_tiles_.as<kernels::Exl3PrefillTile>(),
                            d_gpu_gtoks_.as<int32_t>(),
                            d_gpu_gslots_.as<int32_t>(),
                            d_expert_slots_.as<__nv_bfloat16>(), max_tiles_bound, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_, grid_tiles);
                    }
                }
                double m_rms0 = now_ms();
                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_expert_slots_.as<__nv_bfloat16>(),
                    lw.local_expert_output_norm.as<float>(),
                    d_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    d_branch_ptr,
                    T, H, expert_start_, num_local_experts_, top_k, eps, stream_);
                tm_rms += (now_ms() - m_rms0);

                if (!overlap_shared_roce) {
                    SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
                }
                tr2 = now_ms();
                t_exl3 += (tr2 - tr1);
            } else {
                // ==================== HIGH-THROUGHPUT PREFILL PATH (T > 32) ====================
                // 1) Run fast BF16 router FIRST on uncontested stream_ (eliminates +739ms high_prio preemption!),
                //    then IMMEDIATELY launch shared_up/down + comm_shared_ on high_prio stream_shared_ during CPU tile sort + EXL3!
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.gate_kernel.as<__nv_bfloat16>(),
                          d_router_logits_.data(), T, cfg_.num_experts, H,
                          /*trans_b=*/false, DType::FP32);
                kernels::ergo_sigmoid_topk_router(
                    d_router_logits_.as<float>(), lw.router_bias.as<float>(),
                    pinned_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    T, cfg_.num_experts, top_k,
                    cfg_.moe_routed_scaling_factor, stream_);

                SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

                // stream_ is now synchronized -> d_normed_ is 100% ready for high_prio stream_shared_!
                if (use_fp8_) {
                    gemm_fp8(d_normed_.as<__nv_bfloat16>(), lw.shared_up_fp8,
                             d_shared_hidden_.data(), T, local_shared_inter_, H, DType::BF16,
                             /*on_shared_stream=*/true, nullptr, /*apply_relu2=*/true,
                             /*pre_quantized=*/(H == 8192), /*out_quant_fp8=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_normed_.as<__nv_bfloat16>(), lw.shared_up.as<__nv_bfloat16>(),
                              d_shared_hidden_.data(), T, local_shared_inter_, H, /*trans_b=*/false,
                              DType::BF16, stream_shared_, &lt_workspace_shared_);
                    kernels::ergo_relu2_bf16(d_shared_hidden_.as<__nv_bfloat16>(),
                                             d_shared_hidden_.as<__nv_bfloat16>(),
                                             static_cast<int64_t>(T) * local_shared_inter_, stream_shared_);
                }
                if (use_fp8_) {
                    gemm_fp8(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down_fp8,
                             d_shared_ptr, T, H, local_shared_inter_, DType::BF16, /*on_shared_stream=*/true,
                             nullptr, false, /*pre_quantized=*/(local_shared_inter_ <= 8192));
                } else {
                    gemm_bf16(d_shared_hidden_.as<__nv_bfloat16>(), lw.shared_down.as<__nv_bfloat16>(),
                              d_shared_ptr, T, H, local_shared_inter_, /*trans_b=*/false,
                              DType::BF16, stream_shared_, &lt_workspace_shared_);
                }
                if (overlap_shared_roce) {
                    {
                        std::lock_guard<std::mutex> lk(shared_mu_);
                        shared_job_T_ = T;
                        shared_job_ptr_ = d_shared_ptr;
                        shared_busy_ = true;
                    }
                    shared_cv_.notify_one();
                } else {
                    SPARK_CUDA_CHECK(cudaEventRecord(ev_shared_done_, stream_shared_));
                }

                std::memcpy(cached_top_ids_.data(), pinned_top_ids_.host_as<int32_t>(),
                            static_cast<size_t>(T) * top_k * sizeof(int32_t));
                const int32_t* h_ids = cached_top_ids_.data();

                int counts[64] = {};
                int active_idx[64];
                int total_pairs = 0;
                for (int i = 0; i < T * top_k; ++i) {
                    int le = h_ids[i] - expert_start_;
                    if (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts_)) {
                        ++counts[le];
                        ++total_pairs;
                    }
                }

                auto* h_tasks = pinned_expert_tasks_.host_as<kernels::Exl3ExpertTask>();
                int32_t* h_gtoks = pinned_grouped_toks_.host_as<int32_t>();
                int32_t* h_gslots = pinned_grouped_slots_.host_as<int32_t>();
                int32_t* h_ptask = pinned_pair_task_idx_.host_as<int32_t>();
                const auto* d_tasks = pinned_expert_tasks_.as<kernels::Exl3ExpertTask>();
                const int32_t* d_gtoks = pinned_grouped_toks_.as<int32_t>();
                const int32_t* d_gslots = pinned_grouped_slots_.as<int32_t>();
                const int32_t* d_ptask = pinned_pair_task_idx_.as<int32_t>();

                int cursors[64];
                int num_active = 0;
                int running_off = 0;
                for (int le = 0; le < num_local_experts_; ++le) {
                    int m = counts[le];
                    if (m == 0) {
                        active_idx[le] = -1;
                        continue;
                    }
                    const auto& up = lw.up_projs[le];
                    const auto& dn = lw.down_projs[le];
                    h_tasks[num_active] = {
                        up.trellis.as<uint16_t>(), up.suh.as<half>(), up.svh.as<half>(),
                        dn.trellis.as<uint16_t>(), dn.suh.as<half>(), dn.svh.as<half>(),
                        running_off, m
                    };
                    active_idx[le] = num_active;
                    cursors[le] = running_off;
                    running_off += m;
                    ++num_active;
                }

                for (int t = 0; t < T; ++t) {
                    const int base = t * top_k;
                    for (int s = 0; s < top_k; ++s) {
                        int le = h_ids[base + s] - expert_start_;
                        if (static_cast<unsigned>(le) < static_cast<unsigned>(num_local_experts_)) {
                            int pos = cursors[le]++;
                            h_gtoks[pos] = t;
                            h_gslots[pos] = s;
                            h_ptask[pos] = active_idx[le];
                        }
                    }
                }
                tr1 = now_ms();
                t_router += (tr1 - tr0);

                if (total_pairs <= max_grouped_pairs_ && num_active >= 2) {
                    auto* h_tiles = pinned_prefill_tiles_.host_as<kernels::Exl3PrefillTile>();
                    const int tile_bm = (T >= 1024) ? 64 : 32;
                    int num_tiles = 0;
                    for (int ai = 0; ai < num_active; ++ai) {
                        const int m = h_tasks[ai].m;
                        for (int m0 = 0; m0 < m; m0 += tile_bm) {
                            h_tiles[num_tiles++] = {ai, m0};
                        }
                    }
                    const auto* d_tiles = pinned_prefill_tiles_.as<kernels::Exl3PrefillTile>();
                    kernels::exl3_grouped_gather_rot_in_bf16(
                        d_normed_.as<__nv_bfloat16>(), d_tasks, d_ptask, d_gtoks,
                        d_expert_in_rot_.as<half>(), total_pairs, H, stream_);
                    if (tile_bm == 128) {
                        kernels::exl3_grouped_prefill128_up_relu2_rot(
                            d_expert_in_rot_.as<half>(), d_tasks, d_tiles,
                            d_expert_mid_rot_.as<half>(), num_tiles, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_);
                        kernels::exl3_grouped_prefill128_down_scatter(
                            d_expert_mid_rot_.as<half>(), d_tasks, d_tiles, d_gtoks, d_gslots,
                            d_expert_slots_.as<__nv_bfloat16>(), num_tiles, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_);
                    } else if (tile_bm == 64) {
                        kernels::exl3_grouped_prefill64_up_relu2_rot(
                            d_expert_in_rot_.as<half>(), d_tasks, d_tiles,
                            d_expert_mid_rot_.as<half>(), num_tiles, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_);
                        kernels::exl3_grouped_prefill64_down_scatter(
                            d_expert_mid_rot_.as<half>(), d_tasks, d_tiles, d_gtoks, d_gslots,
                            d_expert_slots_.as<__nv_bfloat16>(), num_tiles, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_);
                    } else {
                        kernels::exl3_grouped_prefill_up_relu2_rot(
                            d_expert_in_rot_.as<half>(), d_tasks, d_tiles,
                            d_expert_mid_rot_.as<half>(), num_tiles, H, cfg_.moe_intermediate_size,
                            cfg_.exl3_up_bpw, stream_);
                        kernels::exl3_grouped_prefill_down_scatter(
                            d_expert_mid_rot_.as<half>(), d_tasks, d_tiles, d_gtoks, d_gslots,
                            d_expert_slots_.as<__nv_bfloat16>(), num_tiles, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_);
                    }
                } else {
                    for (int ai = 0; ai < num_active; ++ai) {
                        const auto& tk = h_tasks[ai];
                        kernels::exl3_gather_rot_in_bf16(
                            d_normed_.as<__nv_bfloat16>(), d_gtoks + tk.offset, tk.up_suh,
                            d_expert_in_rot_.as<half>(), tk.m, H, stream_);
                        kernels::exl3_mcg_gemm_up_relu2_rot(
                            d_expert_in_rot_.as<half>(), tk.up_trellis, tk.up_svh, tk.dn_suh,
                            d_expert_mid_rot_.as<half>(), d_exl3_scratch_.as<float>(),
                            tk.m, H, cfg_.moe_intermediate_size, cfg_.exl3_up_bpw, stream_);
                        kernels::exl3_mcg_gemm_down_scatter(
                            d_expert_mid_rot_.as<half>(), tk.dn_trellis, tk.dn_svh,
                            d_expert_slots_.as<__nv_bfloat16>(), d_gtoks + tk.offset, d_gslots + tk.offset,
                            d_exl3_scratch_.as<float>(), tk.m, cfg_.moe_intermediate_size, H,
                            top_k, cfg_.exl3_down_bpw, stream_);
                    }
                }

                kernels::ergo_expert_rmsnorm_weighted_sum(
                    d_expert_slots_.as<__nv_bfloat16>(),
                    lw.local_expert_output_norm.as<float>(),
                    pinned_top_ids_.as<int32_t>(), d_top_weights_.as<float>(),
                    d_branch_ptr,
                    T, H, expert_start_, num_local_experts_, top_k, eps, stream_);

                if (!overlap_shared_roce) {
                    SPARK_CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_shared_done_, 0));
                }
                tr2 = now_ms();
                t_exl3 += (tr2 - tr1);
            }

            // 5) RoCEv2 AllReduce:
            //    - Prefill (T >= 64): d_shared_ptr was ALREADY reduced in background! Only AllReduce 32 MB d_branch_ptr!
            //    - Decode  (T <  64): Fused 1-shot AllReduce of both d_branch_ptr + d_shared_ptr in ONE op!
            if (overlap_shared_roce) {
                comm_->all_reduce_sum(d_branch_ptr, d_branch_ptr,
                                      static_cast<size_t>(T) * H, DType::BF16, stream_);
                {
                    std::unique_lock<std::mutex> lk(shared_mu_);
                    shared_cv_.wait(lk, [this]() { return !shared_busy_; });
                }
            } else {
                comm_->all_reduce_sum(d_moe_pair_.data(), d_moe_pair_.data(),
                                      2ull * static_cast<size_t>(T) * H, DType::BF16, stream_);
            }
            double tr3 = now_ms();
            t_moe_roce += (tr3 - tr2);

            // 6) Fused vectorized shared-expert RMSNorm + routed+shared sum + post-FFN RMSNorm + precomputed spherical residual + next pre-attn norm + FP8 quant!
            const bool skip_ffn_bf16 = (use_fp8_ && next_attn_norm != nullptr && H == 8192);
            kernels::ergo_spherical_residual_norm_ab(
                d_branch_ptr, d_residual_.as<float>(),
                lw.post_ffn_norm.as<float>(),
                lw.post_ffn_alpha.as<float>(), lw.post_ffn_beta.as<float>(),
                next_attn_norm,
                d_shared_ptr, lw.shared_output_norm.as<float>(),
                d_residual_.as<float>(), (next_attn_norm && !skip_ffn_bf16) ? d_normed_.as<__nv_bfloat16>() : nullptr,
                T, H, eps, stream_,
                (use_fp8_ && next_attn_norm && H == 8192) ? d_fp8_a_.data() : nullptr,
                (use_fp8_ && next_attn_norm && H == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                M_fp8_pad);
            double tr4 = now_ms();
            t_norms += (tr4 - tr3);
        }

        // Optional DSpark hidden-state tap capture at layers {1, 16, 31, 46, 61}
        if (dspark_.is_loaded()) {
            for (int ti = 0; ti < ErgoDSpark::NUM_TAPS; ++ti) {
                if (l == ErgoDSpark::TAP_LAYERS[ti]) {
                    kernels::dspark_capture_tap(
                        d_residual_.as<float>(), d_taps_.as<__nv_bfloat16>(),
                        T, H, ti, ErgoDSpark::NUM_TAPS, stream_);
                    break;
                }
            }
        }
    }

    kv_.advance(T);

    // 3. Final norm + LM head for last `logits_rows` tokens (0=none, 1=last token, T=all tokens for spec verify!)
    if (logits_rows > 0) {
        double tlm0 = now_ms();
        int start_row = T - logits_rows;
        const float* res_slice = d_residual_.as<float>() + static_cast<size_t>(start_row) * H;
        kernels::ergo_rmsnorm_f32_to_bf16(res_slice, final_norm_.as<float>(),
                                          d_normed_.as<__nv_bfloat16>(), logits_rows, H, eps, stream_);
        if (use_lm_head_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), lm_head_fp8_,
                     d_logits_.data(), logits_rows, vocab_count_, H, DType::FP32);
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), lm_head_.as<__nv_bfloat16>(),
                      d_logits_.data(), logits_rows, vocab_count_, H, /*trans_b=*/true, DType::FP32);
        }
        double tlm1 = now_ms();
        t_lm += (tlm1 - tlm0);
    }

    if (do_prof) {
        double tot = now_ms() - t_step0;
        std::fprintf(stderr,
                     "[prof] T=%d past=%d tot=%.2fms | attn_gemm=%.2f flash=%.2f attn_roce=%.2f | "
                     "router=%.2f exl3+sh=%.2f moe_roce=%.2f | norms=%.2f lm=%.2f\n",
                     T, past_len, tot, t_attn_gemm, t_attn_flash, t_attn_roce,
                     t_router, t_exl3, t_moe_roce, t_norms, t_lm);
        if (tm_gath > 0.0) {
            std::fprintf(stderr,
                         "[prof-moe] gather=%.2f up128=%.2f up64=%.2f quant=%.2f dn128=%.2f dn64=%.2f rmsnorm=%.2f\n",
                         tm_gath, tm_up128, tm_up64, tm_quant, tm_dn128, tm_dn64, tm_rms);
        }
    }
}

void ErgoModel::sample_rows_distributed(int num_rows, const SamplingParams& sp, int32_t* out_tokens) {
    const int world = comm_->world_size();
    if (sp.temperature <= 0.0f) {
        kernels::argmax_multirow_f32(d_logits_.as<float>(), num_rows, vocab_count_, vocab_start_,
                                     d_argmax_send_.as<float>(), stream_);
        if (world == 1) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            comm_->all_gather_host(d_argmax_send_.data(), d_argmax_recv_.host_as<float>(),
                                   2 * num_rows, DType::FP32, stream_);
        }
        const float* recv = (world == 1) ? d_argmax_send_.host_as<float>() : d_argmax_recv_.host_as<float>();
        for (int i = 0; i < num_rows; ++i) {
            int32_t target_tok = 0;
            if (world == 1) {
                std::memcpy(&target_tok, &recv[i * 2 + 1], sizeof(int32_t));
            } else {
                float best_v = -3.402823466e+38f;
                for (int r = 0; r < world; ++r) {
                    const float* rp = recv + (r * num_rows + i) * 2;
                    float v = rp[0];
                    int32_t idx = 0;
                    std::memcpy(&idx, &rp[1], sizeof(int32_t));
                    if (v > best_v || (v == best_v && idx < target_tok)) {
                        best_v = v;
                        target_tok = idx;
                    }
                }
            }
            out_tokens[i] = target_tok;
        }
        return;
    }

    // Fast GPU-accelerated distributed Top-K / Top-P / Gumbel-Max multi-row sampler (~0.08 ms vs 38 ms CPU!):
    // Lockstep counter guarantees all 4 ranks sample identical tokens with ZERO TCP broadcast_host!
    const uint64_t call_seq = ++sample_step_counter_;
    const uint64_t call_seed = sp.seed ^ (call_seq * 0x9E3779B97F4A7C15ull);
    const float inv_t = 1.0f / sp.temperature;

    kernels::sample_multirow_summary_f32(
        d_logits_.as<float>(), num_rows, vocab_count_, vocab_start_,
        inv_t, call_seed, d_sample_send_.as<float>(), stream_);
    if (world == 1) {
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
        comm_->all_gather_host(d_sample_send_.data(), d_sample_recv_.host_as<float>(),
                               static_cast<size_t>(num_rows) * kernels::SAMPLE_SUMMARY_FLOATS,
                               DType::FP32, stream_);
    }
    const float* recv = (world == 1) ? d_sample_send_.host_as<float>() : d_sample_recv_.host_as<float>();
    const int eff_top_k = (sp.top_k > 0) ? sp.top_k : (cfg_.vocab_size + 1);
    const double eff_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f) ? static_cast<double>(sp.top_p) : 1.0;

    auto splitmix_u01 = [](uint64_t x) -> double {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x = x ^ (x >> 31);
        return (static_cast<double>(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };

    for (int i = 0; i < num_rows; ++i) {
        // Pure full-vocab temperature sampling: exact distributed Gumbel-Max winner!
        if (eff_top_p >= 0.999999 && sp.top_k <= 0) {
            float best_g = -3.402823466e+38f;
            int32_t best_gi = 0;
            for (int r = 0; r < world; ++r) {
                const float* pkt = recv + (r * num_rows + i) * kernels::SAMPLE_SUMMARY_FLOATS;
                float g = pkt[2];
                int32_t gi = 0;
                std::memcpy(&gi, &pkt[3], sizeof(int32_t));
                if (g > best_g || (g == best_g && gi < best_gi)) {
                    best_g = g;
                    best_gi = gi;
                }
            }
            out_tokens[i] = best_gi;
            continue;
        }

        // Exact global max & 262,144-vocab partition function Z + Gumbel tail fallback
        float g_max = -3.402823466e+38f;
        float best_g = -3.402823466e+38f;
        int32_t best_gi = 0;
        for (int r = 0; r < world; ++r) {
            const float* pkt = recv + (r * num_rows + i) * kernels::SAMPLE_SUMMARY_FLOATS;
            if (pkt[0] > g_max) g_max = pkt[0];
            float g = pkt[2];
            int32_t gi = 0;
            std::memcpy(&gi, &pkt[3], sizeof(int32_t));
            if (g > best_g || (g == best_g && gi < best_gi)) {
                best_g = g;
                best_gi = gi;
            }
        }
        double Z = 0.0;
        for (int r = 0; r < world; ++r) {
            const float* pkt = recv + (r * num_rows + i) * kernels::SAMPLE_SUMMARY_FLOATS;
            Z += static_cast<double>(pkt[1]) * std::exp(static_cast<double>(pkt[0] - g_max) * inv_t);
        }
        if (Z <= 0.0) {
            out_tokens[i] = best_gi;
            continue;
        }

        // 4-way merge over pre-sorted descending Top-64 per shard (< 0.5 us, zero std::sort!)
        int cur[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        double probs[256];
        int32_t ids[256];
        int n_keep = 0;
        double cum_prob = 0.0;
        const int max_merge = std::min(256, std::min(eff_top_k, world * kernels::SAMPLE_TOP_K_LOCAL));

        while (n_keep < max_merge) {
            int win_r = -1;
            float win_v = -3.402823466e+38f;
            int32_t win_id = -1;
            for (int r = 0; r < world; ++r) {
                if (cur[r] >= kernels::SAMPLE_TOP_K_LOCAL) continue;
                const float* pkt = recv + (r * num_rows + i) * kernels::SAMPLE_SUMMARY_FLOATS;
                float v = pkt[4 + 2 * cur[r] + 0];
                int32_t id = 0;
                std::memcpy(&id, &pkt[4 + 2 * cur[r] + 1], sizeof(int32_t));
                if (id < 0) continue;
                if (win_r < 0 || v > win_v || (v == win_v && id < win_id)) {
                    win_r = r;
                    win_v = v;
                    win_id = id;
                }
            }
            if (win_r < 0) break;
            ++cur[win_r];
            double p = std::exp(static_cast<double>(win_v - g_max) * inv_t) / Z;
            probs[n_keep] = p;
            ids[n_keep] = win_id;
            ++n_keep;
            cum_prob += p;
            if (cum_prob >= eff_top_p) break;
        }

        if (n_keep == 0) {
            out_tokens[i] = best_gi;
            continue;
        }
        // If merged Top-256 hasn't yet reached eff_top_p (flat distribution), include tail mass up to eff_top_p
        const bool reached_top_p = (cum_prob >= eff_top_p) || (sp.top_k > 0 && n_keep >= sp.top_k);
        const double total_mass = reached_top_p ? cum_prob : eff_top_p;
        const double u = splitmix_u01(call_seed ^ (static_cast<uint64_t>(i) * 0xD1B54A32D192ED03ull)) * total_mass;

        double acc = 0.0;
        int32_t chosen = reached_top_p ? ids[n_keep - 1] : best_gi;
        for (int k = 0; k < n_keep; ++k) {
            acc += probs[k];
            if (u <= acc) {
                chosen = ids[k];
                break;
            }
        }
        out_tokens[i] = chosen;
    }
}

int32_t ErgoModel::sample_from_logits(int row_idx, const SamplingParams& sp) {
    if (row_idx == 0) {
        int32_t out = 0;
        sample_rows_distributed(1, sp, &out);
        return out;
    }
    int32_t outs[MAX_SPEC_VERIFY] = {};
    sample_rows_distributed(row_idx + 1, sp, outs);
    return outs[row_idx];
}

int32_t ErgoModel::prefill(const std::vector<int32_t>& prompt_tokens, const SamplingParams& sp) {
    if (prompt_tokens.empty()) throw std::runtime_error("Empty prompt");
    spec_queue_.clear();
    pld_cooldown_ = 0;
    pld_streak_ = false;
    pld_streak_level_ = 0;
    last_pld_mismatch_pos_ = -1;
    tokens_since_pld_hit_ = 9999;
    chain2_pause_ = 0;

    // 1. Lossless Longest-Common-Prefix (LCP) KV + DSpark rollback across BOTH active cache AND protected snapshot!
    //    Crucially handles multi-turn chat when thinking=<ctrl1>..<ctrl2> is stripped from past assistant turns,
    //    AND protects 20K+ conversations when DeepSeek Harness sends background 154-token chat-title requests!
    int start_pos = 0;
    const int n = static_cast<int>(prompt_tokens.size());
    const bool is_mid_turn_thought_close =
        (n >= 18 && static_cast<int>(cached_tokens_.size()) == kv_.seq_len() &&
         n == static_cast<int>(cached_tokens_.size()) + 2 && prompt_tokens[n - 1] == 9);
    if (!is_mid_turn_thought_close) {
        spec_blocks_ = 0;
        spec_accepted_total_ = 0;
    }
    const int max_local_rollback = std::max(0, kv_.capacity(0) - kv_.local_window());
    auto usable_lcp = [&](const std::vector<int32_t>& base) -> int {
        if (base.empty() || n <= 1) return 0;
        const int lim = std::min(n - 1, static_cast<int>(base.size()));
        int lcp = 0;
        while (lcp < lim && prompt_tokens[lcp] == base[lcp]) ++lcp;
        if (lcp < 16) return 0;
        const int removed = static_cast<int>(base.size()) - lcp;
        if (removed > max_local_rollback) return 0;
        return lcp;
    };

    const int lcp_active = (static_cast<int>(cached_tokens_.size()) == kv_.seq_len())
                               ? usable_lcp(cached_tokens_)
                               : 0;
    const int lcp_saved = saved_kv_snap_.valid ? usable_lcp(saved_tokens_) : 0;

    if (lcp_active >= lcp_saved && lcp_active >= 16) {
        const int removed = static_cast<int>(cached_tokens_.size()) - lcp_active;
        if (removed > 0) {
            kv_.set_seq_len(lcp_active);
            if (dspark_.is_loaded()) dspark_.truncate(lcp_active);
            cached_tokens_.resize(lcp_active);
        }
        start_pos = lcp_active;
        if (comm_->rank() == 0) {
            std::fprintf(stderr, "[ErgoModel] Prefix KV cache hit (LCP): skipped %d/%d tokens (rolled back %d)!\n",
                         start_pos, n, removed);
        }
    } else if (lcp_saved >= 16) {
        if (cached_tokens_.size() >= SNAPSHOT_MIN_TOKENS &&
            cached_tokens_.size() <= SNAPSHOT_MAX_TOKENS &&
            static_cast<int>(cached_tokens_.size()) == kv_.seq_len()) {
            std::vector<int32_t> tmp_toks = std::move(cached_tokens_);
            HybridKVCache::Snapshot tmp_kv;
            ErgoDSpark::Snapshot tmp_ds;
            kv_.save_snapshot(tmp_kv, stream_);
            if (dspark_.is_loaded()) dspark_.save_snapshot(tmp_ds, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));

            kv_.restore_snapshot(saved_kv_snap_, stream_);
            if (dspark_.is_loaded()) dspark_.restore_snapshot(saved_dspark_snap_, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cached_tokens_ = saved_tokens_;

            saved_tokens_ = std::move(tmp_toks);
            saved_kv_snap_ = std::move(tmp_kv);
            saved_dspark_snap_ = std::move(tmp_ds);
        } else {
            kv_.restore_snapshot(saved_kv_snap_, stream_);
            if (dspark_.is_loaded()) dspark_.restore_snapshot(saved_dspark_snap_, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cached_tokens_ = saved_tokens_;
        }
        const int removed = static_cast<int>(cached_tokens_.size()) - lcp_saved;
        if (removed > 0) {
            kv_.set_seq_len(lcp_saved);
            if (dspark_.is_loaded()) dspark_.truncate(lcp_saved);
            cached_tokens_.resize(lcp_saved);
        }
        start_pos = lcp_saved;
        if (comm_->rank() == 0) {
            std::fprintf(stderr,
                         "[ErgoModel] Restored protected conversation KV snapshot (LCP): skipped %d/%d tokens (rolled back %d)!\n",
                         start_pos, n, removed);
        }
    }

    if (start_pos == 0) {
        // Save any substantial active conversation (>= 1024 tokens) before a short side/title request wipes it!
        if (cached_tokens_.size() >= SNAPSHOT_MIN_TOKENS &&
            cached_tokens_.size() <= SNAPSHOT_MAX_TOKENS &&
            static_cast<int>(cached_tokens_.size()) == kv_.seq_len() &&
            (n < 2048 || n * 2 < static_cast<int>(cached_tokens_.size()))) {
            kv_.save_snapshot(saved_kv_snap_, stream_);
            if (dspark_.is_loaded()) dspark_.save_snapshot(saved_dspark_snap_, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            saved_tokens_ = cached_tokens_;
            if (comm_->rank() == 0) {
                std::fprintf(stderr, "[ErgoModel] Protected %zu-token conversation KV snapshot before %d-token request!\n",
                             saved_tokens_.size(), n);
            }
        }
        reset_cache();
    }

    const int chunk = rt_.prefill_chunk_size;
    for (int pos = start_pos; pos < n; pos += chunk) {
        int len = std::min(chunk, n - pos);
        bool is_last = (pos + len == n);
        forward_chunk(prompt_tokens.data() + pos, len, is_last ? 1 : 0);
        if (dspark_.is_loaded()) {
            dspark_.ingest_taps(d_taps_.as<__nv_bfloat16>(), len);
        }
    }
    cached_tokens_.assign(prompt_tokens.begin(), prompt_tokens.end());
    return sample_from_logits(0, sp);
}

int32_t ErgoModel::decode_step(int32_t token_id, const SamplingParams& sp) {
    if (!dspark_.is_loaded()) {
        forward_chunk(&token_id, 1, /*logits_rows=*/1);
        cached_tokens_.push_back(token_id);
        return sample_from_logits(0, sp);
    }

    // Fast path: return already target-verified token from lossless block-8 queue!
    if (!spec_queue_.empty()) {
        int32_t next = spec_queue_.front();
        spec_queue_.pop_front();
        return next;
    }

    // ==================== HYBRID 16-NODE BEAM-TREE + PLD-16 LOSSLESS SPECULATIVE ENGINE (M_pad = 16!) ====================
    auto td0 = std::chrono::steady_clock::now();

    // Fast deterministic backward multi-candidate suffix lookup in cached_tokens_ (128K window, < 10 us, lockstep across 4 ranks!):
    auto pld_find_matches = [&](const int32_t* pat, int pat_len, int min_cont, int max_cont,
                                std::vector<int32_t>& out_cont1,
                                std::vector<int32_t>* out_cont2 = nullptr,
                                int* out_diverge_idx = nullptr,
                                int* out_match_idx = nullptr) -> bool {
        const int hist_n = static_cast<int>(cached_tokens_.size());
        if (hist_n < pat_len + min_cont + 4 || pat_len < 3) return false;
        int distinct_adj = 0;
        for (int j = 1; j < pat_len; ++j) {
            if (pat[j] != pat[j - 1]) ++distinct_adj;
        }
        if (distinct_adj < (pat_len == 3 ? 2 : 1)) return false;

        const int32_t* h = cached_tokens_.data();
        uint64_t tail_pair = 0;
        std::memcpy(&tail_pair, &pat[pat_len - 2], sizeof(uint64_t));
        const int search_start = hist_n - min_cont - 2;
        const int search_min = std::max(pat_len - 1, hist_n - 131072);
        bool found1 = false;
        int hits_checked = 0;

        for (int idx = search_start; idx >= search_min; --idx) {
            uint64_t cand_pair = 0;
            std::memcpy(&cand_pair, &h[idx - 1], sizeof(uint64_t));
            if (cand_pair != tail_pair) continue;
            bool match = true;
            for (int j = 0; j < pat_len - 2; ++j) {
                if (h[idx - pat_len + 1 + j] != pat[j]) { match = false; break; }
            }
            if (!match) continue;
            int avail = std::min(max_cont, hist_n - 1 - idx);
            if (avail < min_cont) continue;

            if (!found1) {
                out_cont1.assign(h + idx + 1, h + idx + 1 + avail);
                if (out_match_idx) *out_match_idx = idx;
                found1 = true;
                if (!out_cont2 || !out_diverge_idx) return true;
                *out_diverge_idx = -1;
            } else {
                ++hits_checked;
                const int cmp_lim = std::min(static_cast<int>(out_cont1.size()), avail);
                int div_at = -1;
                for (int d = 0; d < cmp_lim; ++d) {
                    if (h[idx + 1 + d] != out_cont1[d]) { div_at = d; break; }
                }
                if (div_at >= 0) {
                    const int alt_len = std::min(6, avail - div_at);
                    if (alt_len >= 1) {
                        out_cont2->assign(h + idx + 1 + div_at, h + idx + 1 + div_at + alt_len);
                        *out_diverge_idx = div_at;
                        return true;
                    }
                }
                if (hits_checked >= 8) break;
            }
        }
        return found1;
    };

    ErgoDSpark::DraftTree tree{};
    bool used_direct_pld = false;
    bool used_tail_pld = false;
    bool used_chain2 = false;
    const bool was_pld_streak = pld_streak_;

    // 1A. High-Precision Adaptive Multi-Tier PLD (16 -> 32 -> 48 -> 64 tokens/pass, 0.00ms propose!):
    //     - Cold entry: tries 8-gram first, then high-entropy 6-gram (>=4 distinct transitions, >=10 cont tokens) inside M_pad=16!
    //     - Streak entry: uses 5-gram and scales up 16 -> 32 -> 48 -> 64 on verified full-block hits (~180-200 tok/s peak)!
    //     - Divergence-aware: stays in fast M_pad=16 with alt-branch if codebase occurrences diverge within <14 tokens!
    if (pld_cooldown_ == 0 && cached_tokens_.size() >= 24) {
        const size_t cn = cached_tokens_.size();
        const bool full_hit_expand = (tokens_since_pld_hit_ == 0 && last_pld_mismatch_pos_ == -2);
        const int tier_cap = (!full_hit_expand || pld_streak_level_ <= 0)
                                 ? MAX_PLD_PROPOSAL
                                 : ((pld_streak_level_ == 1) ? MAX_PLD_STREAK_PROPOSAL : MAX_PLD_STREAK3_PROPOSAL);
        std::vector<int32_t> cont1, cont2;
        int div_idx = -1;
        bool pld_hit = false;

        auto try_pld_gram = [&](int plen, int min_dist, int min_c, int max_c) -> bool {
            if (cn < static_cast<size_t>(plen + min_c + 4)) return false;
            int32_t pat_buf[8];
            for (int j = 0; j < plen - 1; ++j) pat_buf[j] = cached_tokens_[cn - (plen - 1) + j];
            pat_buf[plen - 1] = token_id;
            int distinct_adj = 0;
            for (int j = 1; j < plen; ++j) {
                if (pat_buf[j] != pat_buf[j - 1]) ++distinct_adj;
            }
            if (distinct_adj < min_dist) return false;
            return pld_find_matches(pat_buf, plen, min_c, max_c, cont1, &cont2, &div_idx);
        };

        if (was_pld_streak) {
            pld_hit = try_pld_gram(6, 3, 6, tier_cap - 1);
        } else {
            pld_hit = try_pld_gram(8, 3, 8, tier_cap - 1);
        }

        if (pld_hit) {
            const bool early_div = (div_idx >= 0 && div_idx < 14 && !cont2.empty());
            const bool enough_for_64 = (static_cast<int>(cont1.size()) >= 48);
            const int eff_tier = (tier_cap >= MAX_PLD_STREAK3_PROPOSAL && !enough_for_64)
                                     ? MAX_PLD_STREAK_PROPOSAL
                                     : tier_cap;
            const int pld_cap = (full_hit_expand && !early_div) ? eff_tier : MAX_PLD_PROPOSAL;
            if (static_cast<int>(cont1.size()) > pld_cap - 1) {
                cont1.resize(pld_cap - 1);
            }
            // Only graft alt-branch when pld_cap <= 32 (uint32_t tree mask limit) and divergence is immediate!
            const bool add_alt = (was_pld_streak && early_div && pld_cap <= 32 &&
                                  div_idx < (full_hit_expand ? 4 : 10));
            const int alt_keep = add_alt ? std::min(full_hit_expand ? 4 : 6, static_cast<int>(cont2.size())) : 0;
            const int spine_len = add_alt
                ? std::max(div_idx + 1, std::min(static_cast<int>(cont1.size()), pld_cap - 1 - alt_keep))
                : static_cast<int>(cont1.size());
            const int n_spine = 1 + spine_len;
            tree.num_nodes = n_spine;
            tree.tokens[0] = token_id;
            tree.parents[0] = -1;
            tree.depths[0] = 0;
            tree.attn_masks[0] = 1u;
            for (int i = 1; i < n_spine; ++i) {
                tree.tokens[i] = cont1[i - 1];
                tree.parents[i] = i - 1;
                tree.depths[i] = i;
                if (i < 32) tree.attn_masks[i] = tree.attn_masks[i - 1] | (1u << i);
            }
            tree.has_branches = false;
            if (add_alt && div_idx < n_spine) {
                int p = div_idx;
                for (int ai = 0; ai < alt_keep; ++ai) {
                    if (tree.num_nodes >= pld_cap || tree.num_nodes >= 32) break;
                    int u = tree.num_nodes++;
                    tree.tokens[u] = cont2[ai];
                    tree.parents[u] = p;
                    tree.depths[u] = tree.depths[p] + 1;
                    tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
                    tree.has_branches = true;
                    p = u;
                }
            }
            used_direct_pld = true;
        }
    }

    // 1B. Single-pass High-ROI Micro-Tree (Ergo-dspark) + 4/5-Gram Spine Tail PLD + Branched/Linear High-Conf Chain-16!
    if (!used_direct_pld) {
        pld_streak_ = false;
        pld_streak_level_ = 0;
        if (pld_cooldown_ > 0) --pld_cooldown_;
        if (chain2_pause_ > 0) --chain2_pause_;
        if (max_tree_nodes_ >= 2) {
            tree = dspark_.propose_tree(
                token_id, tok_embeddings_.data(), embed_dtype_,
                lm_head_.as<__nv_bfloat16>(), use_lm_head_fp8_ ? &lm_head_fp8_ : nullptr,
                vocab_start_, vocab_count_,
                max_tree_nodes_,
                ErgoDSpark::BLOCK_SIZE,
                sp.temperature);

            // First try 0.00ms exact 5-gram codebase tail extension whenever spine depth >= 5!
            bool pld_extended = false;
            const int max_tail_cap = (!tree.has_branches) ? 24 : MAX_PLD_PROPOSAL;
            const int room = max_tail_cap - tree.num_nodes;
            if (tree.last_spine_node > 0 && tree.depths[tree.last_spine_node] >= 5 && room >= 3) {
                int spine_chain[12];
                int sc_len = 0;
                int cur_s = tree.last_spine_node;
                while (cur_s >= 0 && sc_len < 5) {
                    spine_chain[sc_len++] = tree.tokens[cur_s];
                    cur_s = tree.parents[cur_s];
                }
                std::vector<int32_t> cont;
                if (sc_len == 5) {
                    const int32_t tail5[5] = {
                        spine_chain[4], spine_chain[3], spine_chain[2], spine_chain[1], spine_chain[0]
                    };
                    if (pld_find_matches(tail5, 5, /*min_cont=*/4, /*max_cont=*/room, cont) && !cont.empty()) {
                        const int eff_cap = (tree.spine_survived_8 && !tree.has_branches && static_cast<int>(cont.size()) >= 14)
                                                ? max_tail_cap
                                                : MAX_PLD_PROPOSAL;
                        int p = tree.last_spine_node;
                        for (int32_t ctok : cont) {
                            if (tree.num_nodes >= eff_cap) break;
                            int u = tree.num_nodes++;
                            tree.tokens[u] = ctok;
                            tree.parents[u] = p;
                            tree.depths[u] = tree.depths[p] + 1;
                            if (u < 32) tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
                            if (p != u - 1) tree.has_branches = true;
                            p = u;
                        }
                        pld_extended = true;
                        used_tail_pld = true;
                    }
                }
            }

            // Selective High-Confidence Neural Chain-16 for novel code (unbranched 9-node confident spines only!)
            const bool chain2_conf_ok =
                (tree.last_spine_cp >= 0.26f) ||
                (tree.last_spine_cp >= 0.20f && tree.last_spine_step_p >= 0.72f);
            if (!pld_extended && chain2_enabled_ && chain2_pause_ == 0 &&
                tree.spine_survived_8 && !tree.has_branches &&
                tree.num_nodes == ErgoDSpark::BLOCK_SIZE + 1 && chain2_conf_ok) {
                int n_added = dspark_.extend_tree_chain2(
                    tree, tok_embeddings_.data(), embed_dtype_,
                    lm_head_.as<__nv_bfloat16>(), use_lm_head_fp8_ ? &lm_head_fp8_ : nullptr,
                    vocab_start_, vocab_count_);
                if (n_added > 0) used_chain2 = true;
            }
        } else {
            // Fallback linear propose_block when SPARK_TREE_NODES=0
            std::vector<int32_t> prop = dspark_.propose_block(
                token_id, tok_embeddings_.data(), embed_dtype_,
                lm_head_.as<__nv_bfloat16>(), use_lm_head_fp8_ ? &lm_head_fp8_ : nullptr,
                vocab_start_, vocab_count_, ErgoDSpark::BLOCK_SIZE, chain2_enabled_);
            tree.num_nodes = static_cast<int>(prop.size());
            for (int i = 0; i < tree.num_nodes; ++i) {
                tree.tokens[i] = prop[i];
                tree.parents[i] = i - 1;
                tree.depths[i] = i;
                tree.attn_masks[i] = (i == 0) ? 1u : (tree.attn_masks[i - 1] | (1u << i));
            }
            tree.has_branches = false;
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    // 2. Verify entire draft tree (up to 16 nodes -> SAME M_pad=16 Tensor Core GEMMs!) in ONE Ergo 1.1T forward pass
    const int start_pos = kv_.seq_len();
    const int n_prop = tree.num_nodes;
    forward_chunk(tree.tokens, n_prop, /*logits_rows=*/n_prop,
                  tree.has_branches ? tree.depths : nullptr,
                  tree.has_branches ? tree.attn_masks : nullptr);
    auto td2 = std::chrono::steady_clock::now();

    // 3. Exact mathematically lossless tree verification (100% identical to target distribution for temp==0 AND temp>0!)
    int32_t target_toks[MAX_SPEC_VERIFY] = {};
    sample_rows_distributed(n_prop, sp, target_toks);

    int32_t* h_win = d_win_nodes_.host_as<int32_t>();
    int accepted = 0;
    int cur = 0;
    while (cur >= 0 && cur < n_prop) {
        const int32_t target_tok = target_toks[cur];
        h_win[accepted] = cur;
        spec_queue_.push_back(target_tok);
        cached_tokens_.push_back(tree.tokens[cur]);
        ++accepted;

        int matched_child = -1;
        for (int u = cur + 1; u < n_prop; ++u) {
            if (tree.parents[u] == cur && tree.tokens[u] == target_tok) {
                matched_child = u;
                break;
            }
        }
        cur = matched_child;
    }

    if (used_direct_pld) {
        const bool spine_full_hit = (!tree.has_branches && accepted == n_prop && n_prop >= MAX_PLD_PROPOSAL) ||
                                    (tree.has_branches && accepted >= 12 && h_win[accepted - 1] == accepted - 1);
        const bool alt_full_hit = (tree.has_branches && accepted >= 5 && h_win[accepted - 1] == n_prop - 1);
        const bool full_hit = (spine_full_hit || alt_full_hit);
        last_pld_mismatch_pos_ = full_hit ? -2 : -1;
        if (full_hit) {
            pld_streak_ = true;
            pld_streak_level_ = std::min(3, pld_streak_level_ + 1);
            pld_cooldown_ = 0;
            tokens_since_pld_hit_ = 0;
        } else if (accepted >= 8) {
            pld_streak_ = true;
            pld_streak_level_ = (accepted >= 16) ? std::max(1, pld_streak_level_ - 1) : 0;
            pld_cooldown_ = 0;
            tokens_since_pld_hit_ = 0;
        } else if (accepted >= 5) {
            pld_streak_ = false;
            pld_streak_level_ = 0;
            pld_cooldown_ = 0;
            tokens_since_pld_hit_ = 0;
        } else {
            pld_streak_ = false;
            pld_streak_level_ = 0;
            tokens_since_pld_hit_ += accepted;
            pld_cooldown_ = (accepted < 3) ? 8 : 2;
        }
    } else {
        // If post-DSpark 5-gram tail PLD hit 100% of a >= 16-token extension (e.g. 24/24!), promote IMMEDIATELY to streak PLD-32/48!
        if (used_tail_pld && !tree.has_branches && accepted == n_prop && n_prop >= MAX_PLD_PROPOSAL) {
            pld_streak_ = true;
            pld_streak_level_ = (n_prop >= 24) ? 2 : 1;
            last_pld_mismatch_pos_ = -2;
            pld_cooldown_ = 0;
            tokens_since_pld_hit_ = 0;
        } else {
            last_pld_mismatch_pos_ = -1;
            pld_streak_level_ = 0;
            tokens_since_pld_hit_ += accepted;
        }
        if (used_chain2 && accepted <= ErgoDSpark::BLOCK_SIZE + 1) {
            chain2_pause_ = 4;
        }
    }

    // 4. If an alternative tree branch won (h_win[accepted - 1] != accepted - 1), compact KV + taps in-place in 5 us!
    if (accepted > 1 && h_win[accepted - 1] != accepted - 1) {
        kernels::ergo_compact_tree_kv_and_taps(
            d_kv_compact_descs_.as<kernels::KvLayerCompactDesc>(),
            cfg_.num_hidden_layers, local_kv_heads_, start_pos,
            d_win_nodes_.as<int32_t>(), accepted,
            dspark_.is_loaded() ? d_taps_.as<__nv_bfloat16>() : nullptr,
            ErgoDSpark::NUM_TAPS * cfg_.hidden_size,
            stream_);
    }

    // 5. Commit exact accepted KV length & accepted taps to DSpark!
    kv_.set_seq_len(start_pos + accepted);
    dspark_.ingest_taps(d_taps_.as<__nv_bfloat16>(), accepted);
    auto td3 = std::chrono::steady_clock::now();
    spec_blocks_ += 1;
    spec_accepted_total_ += accepted;

    if (comm_->rank() == 0 &&
        (profile_enabled_ || std::getenv("SPARK_PROFILE") != nullptr ||
         ::access("/tmp/spark_profile", F_OK) == 0)) {
        double ms_prop = std::chrono::duration<double, std::milli>(td1 - td0).count();
        double ms_ver = std::chrono::duration<double, std::milli>(td2 - td1).count();
        double ms_ing = std::chrono::duration<double, std::milli>(td3 - td2).count();
        std::fprintf(stderr, "[spec] nodes=%d(%s) accepted=%d avg=%.2f | propose=%.2fms verify=%.2fms sample+ingest=%.2fms\n",
                     n_prop, used_direct_pld ? "pld" : (tree.has_branches ? "tree" : "lin"),
                     accepted, avg_spec_accept(), ms_prop, ms_ver, ms_ing);
    }

    int32_t out = spec_queue_.front();
    spec_queue_.pop_front();
    return out;
}

int ErgoModel::decode_batch(int32_t token_id, const SamplingParams& sp, int32_t* out_tokens, int max_out) {
    if (max_out <= 0) return 0;
    if (!spec_queue_.empty()) {
        int n = 0;
        while (!spec_queue_.empty() && n < max_out) {
            out_tokens[n++] = spec_queue_.front();
            spec_queue_.pop_front();
        }
        return n;
    }
    out_tokens[0] = decode_step(token_id, sp);
    int n = 1;
    while (!spec_queue_.empty() && n < max_out) {
        out_tokens[n++] = spec_queue_.front();
        spec_queue_.pop_front();
    }
    return n;
}

}  // namespace spark
