#include "spark/dspark.h"
#include "spark/kernels.h"
#include "spark/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace spark {

ErgoDSpark::~ErgoDSpark() {
    for (auto& kv : plan_cache_) {
        if (kv.second.b_desc) cublasLtMatrixLayoutDestroy(kv.second.b_desc);
        if (kv.second.a_desc) cublasLtMatrixLayoutDestroy(kv.second.a_desc);
        if (kv.second.c_desc) cublasLtMatrixLayoutDestroy(kv.second.c_desc);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    plan_cache_.clear();
}

void ErgoDSpark::gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, void* C,
                           int M, int N, int K, DType c_dtype) {
    PlanKey key{M, N, K, c_dtype};
    auto it = plan_cache_.find(key);
    if (it == plan_cache_.end()) {
        GemmPlan p;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_b = CUBLAS_OP_T, op_a = CUBLAS_OP_N;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, N, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, M, K));
        cudaDataType_t out_dt = (c_dtype == DType::FP32) ? CUDA_R_32F : CUDA_R_16BF;
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, out_dt, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws = lt_workspace_->bytes();
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        cublasLtMatmulHeuristicResult_t heurs[12];
        int ret = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle_, p.desc, p.b_desc, p.a_desc, p.c_desc, p.c_desc, pref, 12, heurs, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) throw std::runtime_error("DSpark cuBLASLt found no algorithm");
        p.algo = heurs[0].algo;
        if (M <= 16 && ret > 1) {
            const float a1 = 1.0f, b0 = 0.0f;
            double best_ms = 1e18;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int hi = 0; hi < ret; ++hi) {
                if (cublasLtMatmul(lt_handle_, p.desc, &a1, B, p.b_desc, A, p.a_desc, &b0,
                                   C, p.c_desc, C, p.c_desc, &heurs[hi].algo,
                                   lt_workspace_->data(), lt_workspace_->bytes(), stream_) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaEventRecord(ev0, stream_);
                for (int r = 0; r < 3; ++r)
                    cublasLtMatmul(lt_handle_, p.desc, &a1, B, p.b_desc, A, p.a_desc, &b0,
                                   C, p.c_desc, C, p.c_desc, &heurs[hi].algo,
                                   lt_workspace_->data(), lt_workspace_->bytes(), stream_);
                cudaEventRecord(ev1, stream_);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; p.algo = heurs[hi].algo; }
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        it = plan_cache_.emplace(key, p).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    SPARK_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.desc, &alpha, B, p.b_desc, A, p.a_desc, &beta, C, p.c_desc, C, p.c_desc,
        &p.algo, lt_workspace_->data(), lt_workspace_->bytes(), stream_));
}

void ErgoDSpark::gemm_fp8(const __nv_bfloat16* A, const FP8Weight& W, void* C,
                          int M, int N, int K, DType c_dtype, bool pre_quantized) {
    const int M_pad = (M <= 16) ? 16 : ((M + 15) & ~15);
    if (!pre_quantized) {
        kernels::ergo_quant_bf16_to_fp8_per_row(
            A, d_fp8_a_.data(), d_fp8_a_scale_.as<float>(), M, M_pad, K, stream_);
    }

    const bool out_bf16 = (c_dtype == DType::BF16);
    PlanKey key{M_pad, N, K, c_dtype, /*is_fp8=*/true};
    auto it = plan_cache_.find(key);
    if (it == plan_cache_.end()) {
        GemmPlan p;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op_b = CUBLAS_OP_T, op_a = CUBLAS_OP_N;
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_a, sizeof(op_a)));
        const float* one_ptr = d_one_.as<float>();
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));
        SPARK_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &one_ptr, sizeof(one_ptr)));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, N, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_8F_E4M3, K, M_pad, K));
        SPARK_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
            &p.c_desc, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws = lt_workspace_->bytes();
        SPARK_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
        cublasLtMatmulHeuristicResult_t heurs[12];
        int ret = 0;
        SPARK_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            lt_handle_, p.desc, p.b_desc, p.a_desc, p.c_desc, p.c_desc, pref, 12, heurs, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) throw std::runtime_error("DSpark cuBLASLt found no FP8 algorithm");
        p.algo = heurs[0].algo;
        if (M_pad <= 16 && ret > 1) {
            const float a1 = 1.0f, b0 = 0.0f;
            double best_ms = 1e18;
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0); cudaEventCreate(&ev1);
            for (int hi = 0; hi < ret; ++hi) {
                if (cublasLtMatmul(lt_handle_, p.desc, &a1, W.w_fp8.data(), p.b_desc,
                                   d_fp8_a_.data(), p.a_desc, &b0,
                                   d_fp8_c_f32_.data(), p.c_desc, d_fp8_c_f32_.data(), p.c_desc,
                                   &heurs[hi].algo, lt_workspace_->data(), lt_workspace_->bytes(),
                                   stream_) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaEventRecord(ev0, stream_);
                for (int r = 0; r < 3; ++r)
                    cublasLtMatmul(lt_handle_, p.desc, &a1, W.w_fp8.data(), p.b_desc,
                                   d_fp8_a_.data(), p.a_desc, &b0,
                                   d_fp8_c_f32_.data(), p.c_desc, d_fp8_c_f32_.data(), p.c_desc,
                                   &heurs[hi].algo, lt_workspace_->data(), lt_workspace_->bytes(), stream_);
                cudaEventRecord(ev1, stream_);
                cudaEventSynchronize(ev1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) { best_ms = ms; p.algo = heurs[hi].algo; }
            }
            cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        }
        it = plan_cache_.emplace(key, p).first;
    }

    const auto& p = it->second;
    const float alpha = 1.0f, beta = 0.0f;
    SPARK_CUBLAS_CHECK(cublasLtMatmul(
        lt_handle_, p.desc, &alpha, W.w_fp8.data(), p.b_desc, d_fp8_a_.data(), p.a_desc, &beta,
        d_fp8_c_f32_.data(), p.c_desc, d_fp8_c_f32_.data(), p.c_desc,
        &p.algo, lt_workspace_->data(), lt_workspace_->bytes(), stream_));

    if (out_bf16) {
        kernels::ergo_dequant_bf16_rowcol(
            d_fp8_c_f32_.as<__nv_bfloat16>(), d_fp8_a_scale_.as<float>(), W.scale.as<float>(),
            static_cast<__nv_bfloat16*>(C), M, N, /*apply_relu2=*/false, stream_);
    } else {
        kernels::ergo_dequant_f32_rowcol(
            d_fp8_c_f32_.as<float>(), d_fp8_a_scale_.as<float>(), W.scale.as<float>(),
            C, M, N, c_dtype, stream_);
    }
}

void ErgoDSpark::load(const std::string& dspark_dir, const ModelConfig& target_cfg,
                      CommBackend& comm, cublasLtHandle_t lt_handle, DeviceBuffer& lt_workspace,
                      cudaStream_t stream, int max_chunk_size) {
    comm_ = &comm;
    lt_handle_ = lt_handle;
    lt_workspace_ = &lt_workspace;
    stream_ = stream;
    max_ingest_ = std::max(2048, max_chunk_size);
    if (const char* env_fp8 = std::getenv("SPARK_DENSE_FP8")) {
        use_fp8_ = (std::atoi(env_fp8) != 0);
    } else {
        use_fp8_ = true;
    }

    const int rank = comm_->rank();
    const int world = comm_->world_size();
    hidden_ = target_cfg.hidden_size;
    inter_ = 16384;
    num_layers_ = 5;
    head_dim_ = 128;
    local_q_heads_ = 64 / world;
    local_kv_heads_ = 8 / world;
    local_q_dim_ = local_q_heads_ * head_dim_;
    local_kv_dim_ = local_kv_heads_ * head_dim_;
    local_inter_ = inter_ / world;
    local_tap_dim_ = (NUM_TAPS * hidden_) / world;
    vocab_size_ = target_cfg.vocab_size;
    vocab_count_ = vocab_size_ / world;
    vocab_start_ = rank * vocab_count_;
    ring_cap_ = 131072;

    CheckpointReader ckpt;
    ckpt.open_dir(dspark_dir);

    // Col-shard fc.weight [8192, 40960] -> [8192, 10240]
    ckpt.load_cols_to_gpu("fc.weight", rank * local_tap_dim_, local_tap_dim_, fc_weight_, stream_);
    ckpt.load_to_gpu("hidden_norm.weight", hidden_norm_, stream_);
    ckpt.load_to_gpu("norm.weight", final_norm_, stream_);
    ckpt.load_to_gpu("markov_head.markov_w1.weight", markov_w1_, stream_);
    ckpt.load_rows_to_gpu("markov_head.markov_w2.weight", vocab_start_, vocab_count_, markov_w2_local_, stream_);
    if (ckpt.has("confidence_head.proj.weight")) {
        ckpt.load_to_gpu("confidence_head.proj.weight", conf_weight_, stream_);
        if (ckpt.has("confidence_head.proj.bias")) {
            __nv_bfloat16 b_bf16;
            ckpt.pread_tensor("confidence_head.proj.bias", &b_bf16, 0, sizeof(b_bf16));
            conf_bias_ = __bfloat162float(b_bf16);
        }
        if (const char* env = std::getenv("SPARK_DSPARK_CONF")) {
            conf_threshold_ = std::stof(env);
        }
    }

    layers_.resize(num_layers_);
    for (int l = 0; l < num_layers_; ++l) {
        auto& dl = layers_[l];
        std::string p = "layers." + std::to_string(l) + ".";
        ckpt.load_to_gpu(p + "input_layernorm.weight", dl.input_norm, stream_);
        ckpt.load_to_gpu(p + "post_attention_layernorm.weight", dl.post_norm, stream_);
        ckpt.load_to_gpu(p + "self_attn.q_norm.weight", dl.q_norm, stream_);
        ckpt.load_to_gpu(p + "self_attn.k_norm.weight", dl.k_norm, stream_);

        // Fuse q_proj + k_proj + v_proj -> contiguous qkv_proj [local_q + 2*local_kv, hidden]
        {
            DeviceBuffer q_tmp, k_tmp, v_tmp;
            ckpt.load_rows_to_gpu(p + "self_attn.q_proj.weight", rank * local_q_dim_, local_q_dim_, q_tmp, stream_);
            ckpt.load_rows_to_gpu(p + "self_attn.k_proj.weight", rank * local_kv_dim_, local_kv_dim_, k_tmp, stream_);
            ckpt.load_rows_to_gpu(p + "self_attn.v_proj.weight", rank * local_kv_dim_, local_kv_dim_, v_tmp, stream_);
            size_t q_b = q_tmp.bytes(), k_b = k_tmp.bytes(), v_b = v_tmp.bytes();
            dl.qkv_proj.alloc(q_b + k_b + v_b);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dl.qkv_proj.as<uint8_t>(), q_tmp.data(), q_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dl.qkv_proj.as<uint8_t>() + q_b, k_tmp.data(), k_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dl.qkv_proj.as<uint8_t>() + q_b + k_b, v_tmp.data(), v_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        ckpt.load_cols_to_gpu(p + "self_attn.o_proj.weight", rank * local_q_dim_, local_q_dim_, dl.o_proj, stream_);

        // Fuse gate_proj + up_proj -> contiguous gate_up_proj [2*local_inter, hidden]
        {
            DeviceBuffer g_tmp, u_tmp;
            ckpt.load_rows_to_gpu(p + "mlp.gate_proj.weight", rank * local_inter_, local_inter_, g_tmp, stream_);
            ckpt.load_rows_to_gpu(p + "mlp.up_proj.weight", rank * local_inter_, local_inter_, u_tmp, stream_);
            size_t g_b = g_tmp.bytes(), u_b = u_tmp.bytes();
            dl.gate_up_proj.alloc(g_b + u_b);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dl.gate_up_proj.as<uint8_t>(), g_tmp.data(), g_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaMemcpyAsync(dl.gate_up_proj.as<uint8_t>() + g_b, u_tmp.data(), u_b, cudaMemcpyDeviceToDevice, stream_));
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        ckpt.load_cols_to_gpu(p + "mlp.down_proj.weight", rank * local_inter_, local_inter_, dl.down_proj, stream_);

        size_t kv_bytes = static_cast<size_t>(local_kv_heads_) * ring_cap_ * head_dim_ * sizeof(__nv_bfloat16);
        dl.k_ctx_ring.alloc(kv_bytes);
        dl.v_ctx_ring.alloc(kv_bytes);
    }

    // Stack all 5 layers' KV projection rows [5 * 2 * local_kv_dim, hidden] into ONE contiguous GEMM!
    {
        const size_t per_layer_kv_b = static_cast<size_t>(2 * local_kv_dim_) * hidden_ * sizeof(__nv_bfloat16);
        fused_ctx_kv_proj_.alloc(static_cast<size_t>(num_layers_) * per_layer_kv_b);
        for (int l = 0; l < num_layers_; ++l) {
            const uint8_t* src = layers_[l].qkv_proj.as<uint8_t>() +
                                 static_cast<size_t>(local_q_dim_) * hidden_ * sizeof(__nv_bfloat16);
            SPARK_CUDA_CHECK(cudaMemcpyAsync(
                fused_ctx_kv_proj_.as<uint8_t>() + static_cast<size_t>(l) * per_layer_kv_b,
                src, per_layer_kv_b, cudaMemcpyDeviceToDevice, stream_));
        }
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    if (use_fp8_) {
        auto quant_w = [&](DeviceBuffer& bf16, int N, int K, FP8Weight& dst) {
            dst.N = N;
            dst.K = K;
            dst.w_fp8.alloc(static_cast<size_t>(N) * K);
            dst.scale.alloc(static_cast<size_t>(N) * sizeof(float));
            kernels::ergo_quant_bf16_to_fp8_per_row(
                bf16.as<__nv_bfloat16>(), dst.w_fp8.data(), dst.scale.as<float>(),
                N, N, K, stream_);
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            bf16.free();
        };
        quant_w(fc_weight_, hidden_, local_tap_dim_, fc_weight_fp8_);
        quant_w(fused_ctx_kv_proj_, num_layers_ * 2 * local_kv_dim_, hidden_, fused_ctx_kv_fp8_);
        quant_w(markov_w2_local_, vocab_count_, MARKOV_RANK, markov_w2_fp8_);
        const int local_qkv_dim = local_q_dim_ + 2 * local_kv_dim_;
        for (int l = 0; l < num_layers_; ++l) {
            auto& dl = layers_[l];
            quant_w(dl.qkv_proj, local_qkv_dim, hidden_, dl.qkv_fp8);
            quant_w(dl.o_proj, hidden_, local_q_dim_, dl.o_fp8);
            quant_w(dl.gate_up_proj, 2 * local_inter_, hidden_, dl.gate_up_fp8);
            quant_w(dl.down_proj, hidden_, local_inter_, dl.down_fp8);
        }
        float one_f = 1.0f;
        d_one_.alloc(sizeof(float));
        SPARK_CUDA_CHECK(cudaMemcpyAsync(d_one_.data(), &one_f, sizeof(float), cudaMemcpyHostToDevice, stream_));
        const int m_pad_max = std::max(16, (max_ingest_ + 15) & ~15);
        d_fp8_a_.alloc(static_cast<size_t>(m_pad_max) * std::max(local_tap_dim_, hidden_));
        d_fp8_a_scale_.alloc(static_cast<size_t>(m_pad_max) * sizeof(float));
        const size_t max_c_elems = std::max<size_t>(
            static_cast<size_t>(m_pad_max) * hidden_,
            16ull * static_cast<size_t>(vocab_count_));
        d_fp8_c_f32_.alloc(max_c_elems * sizeof(float));
        SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Scratch buffers sized for MAX_CHAIN_SIZE = 16 (supports 2-block high-confidence chaining at same M_pad=16!)
    d_ctx_taps_local_.alloc(static_cast<size_t>(max_ingest_) * local_tap_dim_ * 2);
    d_ctx_h_.alloc(static_cast<size_t>(max_ingest_) * hidden_ * 2);
    d_ctx_kv_.alloc(static_cast<size_t>(max_ingest_) * 2 * local_kv_dim_ * 2);
    d_ctx_kv_all_.alloc(static_cast<size_t>(max_ingest_) * num_layers_ * 2 * local_kv_dim_ * 2);
    d_prev_toks_.alloc(MAX_CHAIN_SIZE * sizeof(int32_t), /*mapped_host=*/true);
    d_conf_out_.alloc(MAX_CHAIN_SIZE * sizeof(float), /*mapped_host=*/true);
    d_base_conf_.alloc(MAX_CHAIN_SIZE * sizeof(float));

    d_block_toks_.alloc(MAX_CHAIN_SIZE * sizeof(int32_t), /*mapped_host=*/true);
    d_h_f32_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * hidden_ * sizeof(float));
    d_h_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * hidden_ * 2);
    d_normed_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * hidden_ * 2);
    d_qkv_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * (local_q_dim_ + 2 * local_kv_dim_) * 2);
    d_q_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * local_q_dim_ * 2);
    d_k_block_.alloc(static_cast<size_t>(local_kv_heads_) * MAX_CHAIN_SIZE * head_dim_ * 2);
    d_v_block_.alloc(static_cast<size_t>(local_kv_heads_) * MAX_CHAIN_SIZE * head_dim_ * 2);
    d_attn_out_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * local_q_dim_ * 2);
    d_delta_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * hidden_ * 2);
    d_gate_up_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * 2 * local_inter_ * 2);
    d_gate_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * local_inter_ * 2);
    d_logits_.alloc(static_cast<size_t>(MAX_CHAIN_SIZE) * vocab_count_ * sizeof(float));
    d_argmax_send_.alloc(2 * sizeof(float), /*mapped_host=*/true);
    d_argmax_recv_.alloc(static_cast<size_t>(world) * 2 * sizeof(float), /*mapped_host=*/true);
    d_beam_prev_.alloc(MAX_TREE_BEAMS * sizeof(int32_t), /*mapped_host=*/true);
    d_beam_send_.alloc(MAX_TREE_BEAMS * kernels::MARKOV_BEAM_SUMMARY_FLOATS * sizeof(float), /*mapped_host=*/true);
    d_beam_recv_.alloc(static_cast<size_t>(world) * MAX_TREE_BEAMS * kernels::MARKOV_BEAM_SUMMARY_FLOATS * sizeof(float), /*mapped_host=*/true);

    loaded_ = true;
    reset();
    std::fprintf(stderr, "[ErgoDSpark] rank %d/%d loaded 5-layer tree-16 drafter (%s TP4, 128K+4K-sink ctx, conf=%.2f)\n",
                 rank, world, use_fp8_ ? "0.81 GB FP8" : "1.62 GB BF16", conf_threshold_);
}

void ErgoDSpark::reset() {
    ctx_begin_ = 0;
    ctx_end_ = 0;
}

void ErgoDSpark::truncate(int new_len) {
    if (!loaded_) return;
    if (new_len <= 0) { reset(); return; }
    if (new_len >= ctx_end_) return;
    static constexpr int SINK_CAP = 4096;
    const int tail_cap = (ring_cap_ > SINK_CAP * 2) ? (ring_cap_ - SINK_CAP) : ring_cap_;
    const int removed = ctx_end_ - new_len;
    if (new_len > ring_cap_ && removed >= tail_cap) {
        ctx_begin_ = new_len;
        ctx_end_ = new_len;
        return;
    }
    ctx_end_ = new_len;
    if (new_len <= ring_cap_) {
        ctx_begin_ = std::min(ctx_begin_, new_len);
    } else {
        const int intact_tail = tail_cap - removed;
        ctx_begin_ = std::max(SINK_CAP, std::max(ctx_begin_, new_len - intact_tail));
    }
}

void ErgoDSpark::save_snapshot(Snapshot& snap, cudaStream_t st) const {
    if (!loaded_ || ctx_end_ <= 0) { snap.valid = false; return; }
    if (snap.k_rings.size() != static_cast<size_t>(num_layers_)) {
        snap.k_rings.resize(num_layers_);
        snap.v_rings.resize(num_layers_);
    }
    const int slots_used = std::min(ctx_end_, ring_cap_);
    const int alloc_slots = std::min(ring_cap_, std::max(snap.saved_slots, ((slots_used + 4095) & ~4095)));
    const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
    const size_t alloc_b = static_cast<size_t>(local_kv_heads_) * alloc_slots * row_b;
    for (int l = 0; l < num_layers_; ++l) {
        if (snap.k_rings[l].bytes() < alloc_b) {
            snap.k_rings[l].alloc(alloc_b);
            snap.v_rings[l].alloc(alloc_b);
        }
        SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.k_rings[l].data(), alloc_slots * row_b,
                                           layers_[l].k_ctx_ring.data(), ring_cap_ * row_b,
                                           slots_used * row_b, local_kv_heads_,
                                           cudaMemcpyDeviceToDevice, st));
        SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.v_rings[l].data(), alloc_slots * row_b,
                                           layers_[l].v_ctx_ring.data(), ring_cap_ * row_b,
                                           slots_used * row_b, local_kv_heads_,
                                           cudaMemcpyDeviceToDevice, st));
    }
    snap.ctx_begin = ctx_begin_;
    snap.ctx_end = ctx_end_;
    snap.saved_slots = alloc_slots;
    snap.valid = true;
}

void ErgoDSpark::restore_snapshot(const Snapshot& snap, cudaStream_t st) {
    if (!loaded_ || !snap.valid || snap.ctx_end <= 0) return;
    const int slots_used = std::min(snap.ctx_end, ring_cap_);
    const int src_pitch_slots = (snap.saved_slots > 0) ? snap.saved_slots : ring_cap_;
    const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
    for (int l = 0; l < num_layers_; ++l) {
        SPARK_CUDA_CHECK(cudaMemcpy2DAsync(layers_[l].k_ctx_ring.data(), ring_cap_ * row_b,
                                           snap.k_rings[l].data(), src_pitch_slots * row_b,
                                           slots_used * row_b, local_kv_heads_,
                                           cudaMemcpyDeviceToDevice, st));
        SPARK_CUDA_CHECK(cudaMemcpy2DAsync(layers_[l].v_ctx_ring.data(), ring_cap_ * row_b,
                                           snap.v_rings[l].data(), src_pitch_slots * row_b,
                                           slots_used * row_b, local_kv_heads_,
                                           cudaMemcpyDeviceToDevice, st));
    }
    ctx_begin_ = snap.ctx_begin;
    ctx_end_ = snap.ctx_end;
}

void ErgoDSpark::ingest_taps(const __nv_bfloat16* d_taps, int num_tokens) {
    if (!loaded_ || num_tokens <= 0) return;
    const int rank = comm_->rank();
    const int total_tap_dim = NUM_TAPS * hidden_;

    int off = 0;
    while (off < num_tokens) {
        int n = std::min(max_ingest_, num_tokens - off);
        const __nv_bfloat16* src = d_taps + static_cast<size_t>(off) * total_tap_dim;

        // 1. Slice local [n, 10240] tap columns -> fc_weight [8192, 10240] -> AllReduce -> hidden_norm
        kernels::dspark_slice_cols_bf16(src, d_ctx_taps_local_.as<__nv_bfloat16>(),
                                        n, total_tap_dim, rank * local_tap_dim_, local_tap_dim_, stream_);
        if (use_fp8_) {
            gemm_fp8(d_ctx_taps_local_.as<__nv_bfloat16>(), fc_weight_fp8_,
                     d_ctx_h_.data(), n, hidden_, local_tap_dim_);
        } else {
            gemm_bf16(d_ctx_taps_local_.as<__nv_bfloat16>(), fc_weight_.as<__nv_bfloat16>(),
                      d_ctx_h_.data(), n, hidden_, local_tap_dim_);
        }
        comm_->all_reduce_sum(d_ctx_h_.data(), d_ctx_h_.data(),
                              static_cast<size_t>(n) * hidden_, DType::BF16, stream_);
        kernels::dspark_rmsnorm_bf16(d_ctx_h_.as<__nv_bfloat16>(), nullptr,
                                     hidden_norm_.as<__nv_bfloat16>(), d_ctx_h_.as<__nv_bfloat16>(),
                                     n, hidden_, eps_, stream_);

        // 2. Project ALL 5 draft layers' K+V in ONE fused GEMM, then scatter into context ring buffers!
        const int per_layer_kv = 2 * local_kv_dim_;
        const int all_kv_cols = num_layers_ * per_layer_kv;
        if (use_fp8_) {
            gemm_fp8(d_ctx_h_.as<__nv_bfloat16>(), fused_ctx_kv_fp8_,
                     d_ctx_kv_all_.data(), n, all_kv_cols, hidden_);
        } else {
            gemm_bf16(d_ctx_h_.as<__nv_bfloat16>(), fused_ctx_kv_proj_.as<__nv_bfloat16>(),
                      d_ctx_kv_all_.data(), n, all_kv_cols, hidden_);
        }
        for (int l = 0; l < num_layers_; ++l) {
            auto& dl = layers_[l];
            kernels::dspark_qk_rope_store(
                d_ctx_kv_all_.as<__nv_bfloat16>() + l * per_layer_kv, nullptr,
                dl.q_norm.as<__nv_bfloat16>(), dl.k_norm.as<__nv_bfloat16>(),
                dl.k_ctx_ring.as<__nv_bfloat16>(), dl.v_ctx_ring.as<__nv_bfloat16>(),
                n, local_q_heads_, local_kv_heads_, head_dim_,
                ctx_end_, ring_cap_, /*is_ctx=*/true, eps_, rope_theta_, stream_,
                /*custom_row_stride=*/all_kv_cols);
        }

        ctx_end_ += n;
        static constexpr int SINK_CAP = 4096;
        if (ring_cap_ > SINK_CAP * 2) {
            if (ctx_end_ > ring_cap_) {
                ctx_begin_ = std::max(ctx_begin_, ctx_end_ - (ring_cap_ - SINK_CAP));
            }
        } else if (ctx_end_ > ctx_begin_ + ring_cap_) {
            ctx_begin_ = ctx_end_ - ring_cap_;
        }
        off += n;
    }
}

std::vector<int32_t> ErgoDSpark::propose_block(
    int32_t anchor_token,
    const void* target_embed_table, DType target_embed_dtype,
    const __nv_bfloat16* target_lm_head,
    const FP8Weight* target_lm_head_fp8,
    int vocab_start, int vocab_count,
    int max_draft_tokens,
    bool allow_chain2) {
    const int n_draft = std::clamp(max_draft_tokens, 1, BLOCK_SIZE);
    const bool use_conf = (!conf_weight_.empty() && conf_threshold_ > 0.0f);
    const int world = comm_->world_size();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const int local_qkv_dim = local_q_dim_ + 2 * local_kv_dim_;
    float* d_pair_val = d_argmax_send_.as<float>();
    int32_t* d_pair_idx = reinterpret_cast<int32_t*>(d_argmax_send_.as<float>() + 1);
    const __nv_bfloat16* conf_w_markov = use_conf ? (conf_weight_.as<__nv_bfloat16>() + hidden_) : nullptr;

    auto run_forward_rows = [&](int B) {
        kernels::ergo_embedding_lookup(
            d_block_toks_.as<int32_t>(), target_embed_table, target_embed_dtype,
            d_h_f32_.as<float>(), B, hidden_, vocab_start, vocab_count, stream_);
        comm_->all_reduce_sum(d_h_f32_.data(), d_h_f32_.data(),
                              static_cast<size_t>(B) * hidden_, DType::FP32, stream_);
        kernels::dspark_f32_to_bf16(d_h_f32_.as<float>(), d_h_.as<__nv_bfloat16>(),
                                    static_cast<size_t>(B) * hidden_, stream_);

        for (int l = 0; l < num_layers_; ++l) {
            auto& dl = layers_[l];
            kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), nullptr,
                                         dl.input_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                         B, hidden_, eps_, stream_);
            if (use_fp8_) {
                gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.qkv_fp8, d_qkv_.data(), B, local_qkv_dim, hidden_);
            } else {
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.qkv_proj.as<__nv_bfloat16>(),
                          d_qkv_.data(), B, local_qkv_dim, hidden_);
            }
            kernels::dspark_qk_rope_store(
                d_qkv_.as<__nv_bfloat16>(), d_q_.as<__nv_bfloat16>(),
                dl.q_norm.as<__nv_bfloat16>(), dl.k_norm.as<__nv_bfloat16>(),
                d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
                B, local_q_heads_, local_kv_heads_, head_dim_,
                ctx_end_, ring_cap_, /*is_ctx=*/false, eps_, rope_theta_, stream_);
            kernels::dspark_block_attention_bf16(
                d_q_.as<__nv_bfloat16>(),
                dl.k_ctx_ring.as<__nv_bfloat16>(), dl.v_ctx_ring.as<__nv_bfloat16>(),
                d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
                d_attn_out_.as<__nv_bfloat16>(),
                B, local_q_heads_, local_kv_heads_,
                ctx_begin_, ctx_end_, ring_cap_, attn_scale, stream_);
            if (use_fp8_) {
                gemm_fp8(d_attn_out_.as<__nv_bfloat16>(), dl.o_fp8, d_delta_.data(), B, hidden_, local_q_dim_);
            } else {
                gemm_bf16(d_attn_out_.as<__nv_bfloat16>(), dl.o_proj.as<__nv_bfloat16>(),
                          d_delta_.data(), B, hidden_, local_q_dim_);
            }
            comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                                  static_cast<size_t>(B) * hidden_, DType::BF16, stream_);
            kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), d_delta_.as<__nv_bfloat16>(),
                                         dl.post_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                         B, hidden_, eps_, stream_);
            if (use_fp8_) {
                gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.gate_up_fp8, d_gate_up_.data(), B, 2 * local_inter_, hidden_);
            } else {
                gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.gate_up_proj.as<__nv_bfloat16>(),
                          d_gate_up_.data(), B, 2 * local_inter_, hidden_);
            }
            kernels::dspark_swiglu_packed_bf16(d_gate_up_.as<__nv_bfloat16>(), d_gate_.as<__nv_bfloat16>(),
                                               B, local_inter_, stream_);
            if (use_fp8_) {
                gemm_fp8(d_gate_.as<__nv_bfloat16>(), dl.down_fp8, d_delta_.data(), B, hidden_, local_inter_);
            } else {
                gemm_bf16(d_gate_.as<__nv_bfloat16>(), dl.down_proj.as<__nv_bfloat16>(),
                          d_delta_.data(), B, hidden_, local_inter_);
            }
            comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                                  static_cast<size_t>(B) * hidden_, DType::BF16, stream_);
            kernels::dspark_add_bf16(d_h_.as<__nv_bfloat16>(), d_delta_.as<__nv_bfloat16>(),
                                     static_cast<size_t>(B) * hidden_, stream_);
        }

        kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), nullptr,
                                     final_norm_.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                     B, hidden_, eps_, stream_);
        if (use_conf) {
            kernels::dspark_conf_base(d_normed_.as<__nv_bfloat16>(), conf_weight_.as<__nv_bfloat16>(),
                                      d_base_conf_.as<float>(), B, hidden_, conf_bias_, stream_);
        }
        if (use_fp8_ && target_lm_head_fp8 && !target_lm_head_fp8->empty()) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), *target_lm_head_fp8,
                     d_logits_.data(), B, vocab_count, hidden_, DType::FP32);
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), target_lm_head,
                      d_logits_.data(), B, vocab_count, hidden_, DType::FP32);
        }
    };

    auto run_markov_step = [&](int row_idx, int32_t prev_tok) -> int32_t {
        const float* row_logits = d_logits_.as<float>() + static_cast<size_t>(row_idx) * vocab_count;
        if (use_fp8_ && !markov_w2_fp8_.empty()) {
            kernels::dspark_markov_argmax_fp8(
                row_logits, markov_w1_.as<__nv_bfloat16>(),
                markov_w2_fp8_.w_fp8.data(), markov_w2_fp8_.scale.as<float>(),
                prev_tok, vocab_count, vocab_start, MARKOV_RANK,
                d_pair_val, d_pair_idx, stream_,
                use_conf ? (d_base_conf_.as<float>() + row_idx) : nullptr,
                conf_w_markov,
                use_conf ? (d_conf_out_.as<float>() + row_idx) : nullptr);
        } else {
            kernels::dspark_markov_argmax(
                row_logits, markov_w1_.as<__nv_bfloat16>(), markov_w2_local_.as<__nv_bfloat16>(),
                prev_tok, vocab_count, vocab_start, MARKOV_RANK,
                d_pair_val, d_pair_idx, stream_,
                use_conf ? (d_base_conf_.as<float>() + row_idx) : nullptr,
                conf_w_markov,
                use_conf ? (d_conf_out_.as<float>() + row_idx) : nullptr);
        }
        if (world == 1) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            int32_t idx = 0;
            std::memcpy(&idx, d_argmax_send_.host_as<float>() + 1, sizeof(int32_t));
            return idx;
        }
        comm_->all_gather_host(d_argmax_send_.data(), d_argmax_recv_.host_as<float>(), 2, DType::FP32, stream_);
        const float* all_pairs = d_argmax_recv_.host_as<float>();
        float best_v = -3.402823466e+38f;
        int32_t best_i = 0;
        for (int r = 0; r < world; ++r) {
            float v = all_pairs[r * 2];
            int32_t idx = 0;
            std::memcpy(&idx, &all_pairs[r * 2 + 1], sizeof(int32_t));
            if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
        }
        return best_i;
    };

    // 1. Block 1: Seed [anchor_token, MASK x 7]
    int32_t* h_toks = d_block_toks_.host_as<int32_t>();
    h_toks[0] = anchor_token;
    for (int i = 1; i < n_draft; ++i) h_toks[i] = MASK_TOKEN_ID;
    run_forward_rows(n_draft);

    std::vector<int32_t> proposal(MAX_CHAIN_SIZE + 1);
    proposal[0] = anchor_token;
    float cum_p = 1.0f;
    int keep = 1;
    bool survived_all_8 = true;
    for (int step = 0; step < n_draft; ++step) {
        proposal[step + 1] = run_markov_step(step, proposal[step]);
        keep = step + 2;
        if (use_conf) {
            const float step_p = d_conf_out_.host_as<float>()[step];
            cum_p *= step_p;
            const float min_step_p = std::min(0.35f, conf_threshold_ * 2.0f);
            if (cum_p < conf_threshold_ || step_p < min_step_p) {
                survived_all_8 = false;
                break;
            }
        }
    }

    // 2. High-confidence Block-2 Neural Self-Chaining (up to 15 drafts -> T=16, SAME M_pad=16 Tensor Core GEMMs!):
    //    Feeds real unmasked [anchor, d_1 .. d_8, MASK x 7] and stops immediately if step_p < 0.44f!
    if (allow_chain2 && survived_all_8 && n_draft == BLOCK_SIZE &&
        (!use_conf || cum_p >= std::max(0.28f, conf_threshold_ * 1.75f))) {
        for (int i = 0; i <= BLOCK_SIZE; ++i) h_toks[i] = proposal[i];
        for (int i = BLOCK_SIZE + 1; i < MAX_CHAIN_SIZE; ++i) h_toks[i] = MASK_TOKEN_ID;
        run_forward_rows(MAX_CHAIN_SIZE);
        for (int step = BLOCK_SIZE; step < MAX_CHAIN_SIZE; ++step) {
            proposal[step + 1] = run_markov_step(step, proposal[step]);
            if (use_conf) {
                const float step_p = d_conf_out_.host_as<float>()[step];
                if (step_p < 0.44f && step > BLOCK_SIZE) {
                    break;  // Discard uncertain tail token!
                }
                keep = step + 2;
                cum_p *= step_p;
                if (cum_p < conf_threshold_ || step_p < 0.44f) {
                    break;
                }
            } else {
                keep = step + 2;
            }
        }
    }

    proposal.resize(std::max(2, keep));
    return proposal;
}

ErgoDSpark::DraftTree ErgoDSpark::propose_tree(
    int32_t anchor_token,
    const void* target_embed_table, DType target_embed_dtype,
    const __nv_bfloat16* target_lm_head,
    const FP8Weight* target_lm_head_fp8,
    int vocab_start, int vocab_count,
    int max_tree_nodes,
    int max_draft_depth,
    float temperature) {
    const int n_draft = std::clamp(max_draft_depth, 1, BLOCK_SIZE);
    const int node_cap = std::clamp(max_tree_nodes, 2, 32);
    const bool use_conf = (!conf_weight_.empty() && conf_threshold_ > 0.0f);
    const int world = comm_->world_size();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const int local_qkv_dim = local_q_dim_ + 2 * local_kv_dim_;
    const __nv_bfloat16* conf_w_markov = use_conf ? (conf_weight_.as<__nv_bfloat16>() + hidden_) : nullptr;

    // 1. Run ONE single 5-layer W8A8 FP8 pass on [anchor_token, MASK x 7] (~6.3 ms!)
    //    Because positions 1..7 are ALL MASK_TOKEN_ID, d_logits_[0..7] is 100% invariant across all tree branches!
    int32_t* h_toks = d_block_toks_.host_as<int32_t>();
    h_toks[0] = anchor_token;
    for (int i = 1; i < n_draft; ++i) h_toks[i] = MASK_TOKEN_ID;

    kernels::ergo_embedding_lookup(
        d_block_toks_.as<int32_t>(), target_embed_table, target_embed_dtype,
        d_h_f32_.as<float>(), n_draft, hidden_, vocab_start, vocab_count, stream_);
    comm_->all_reduce_sum(d_h_f32_.data(), d_h_f32_.data(),
                          static_cast<size_t>(n_draft) * hidden_, DType::FP32, stream_);
    kernels::dspark_f32_to_bf16(d_h_f32_.as<float>(), d_h_.as<__nv_bfloat16>(),
                                static_cast<size_t>(n_draft) * hidden_, stream_);

    const int M_pad = (n_draft <= 16) ? 16 : ((n_draft + 15) & ~15);
    for (int l = 0; l < num_layers_; ++l) {
        auto& dl = layers_[l];
        kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(),
                                     (l == 0) ? nullptr : d_delta_.as<__nv_bfloat16>(),
                                     dl.input_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                     n_draft, hidden_, eps_, stream_,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                     M_pad);
        if (use_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.qkv_fp8, d_qkv_.data(), n_draft, local_qkv_dim, hidden_,
                     DType::BF16, /*pre_quantized=*/(hidden_ == 8192));
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.qkv_proj.as<__nv_bfloat16>(),
                      d_qkv_.data(), n_draft, local_qkv_dim, hidden_);
        }
        kernels::dspark_qk_rope_store(
            d_qkv_.as<__nv_bfloat16>(), d_q_.as<__nv_bfloat16>(),
            dl.q_norm.as<__nv_bfloat16>(), dl.k_norm.as<__nv_bfloat16>(),
            d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
            n_draft, local_q_heads_, local_kv_heads_, head_dim_,
            ctx_end_, ring_cap_, /*is_ctx=*/false, eps_, rope_theta_, stream_);
        kernels::dspark_block_attention_bf16(
            d_q_.as<__nv_bfloat16>(),
            dl.k_ctx_ring.as<__nv_bfloat16>(), dl.v_ctx_ring.as<__nv_bfloat16>(),
            d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
            d_attn_out_.as<__nv_bfloat16>(),
            n_draft, local_q_heads_, local_kv_heads_,
            ctx_begin_, ctx_end_, ring_cap_, attn_scale, stream_);
        if (use_fp8_) {
            gemm_fp8(d_attn_out_.as<__nv_bfloat16>(), dl.o_fp8, d_delta_.data(), n_draft, hidden_, local_q_dim_);
        } else {
            gemm_bf16(d_attn_out_.as<__nv_bfloat16>(), dl.o_proj.as<__nv_bfloat16>(),
                      d_delta_.data(), n_draft, hidden_, local_q_dim_);
        }
        comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                              static_cast<size_t>(n_draft) * hidden_, DType::BF16, stream_);
        kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), d_delta_.as<__nv_bfloat16>(),
                                     dl.post_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                     n_draft, hidden_, eps_, stream_,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                     M_pad);
        if (use_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.gate_up_fp8, d_gate_up_.data(), n_draft, 2 * local_inter_, hidden_,
                     DType::BF16, /*pre_quantized=*/(hidden_ == 8192));
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.gate_up_proj.as<__nv_bfloat16>(),
                      d_gate_up_.data(), n_draft, 2 * local_inter_, hidden_);
        }
        kernels::dspark_swiglu_packed_bf16(d_gate_up_.as<__nv_bfloat16>(), d_gate_.as<__nv_bfloat16>(),
                                           n_draft, local_inter_, stream_);
        if (use_fp8_) {
            gemm_fp8(d_gate_.as<__nv_bfloat16>(), dl.down_fp8, d_delta_.data(), n_draft, hidden_, local_inter_);
        } else {
            gemm_bf16(d_gate_.as<__nv_bfloat16>(), dl.down_proj.as<__nv_bfloat16>(),
                      d_delta_.data(), n_draft, hidden_, local_inter_);
        }
        comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                              static_cast<size_t>(n_draft) * hidden_, DType::BF16, stream_);
    }

    const bool lm_fp8 = (use_fp8_ && target_lm_head_fp8 && !target_lm_head_fp8->empty());
    kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), d_delta_.as<__nv_bfloat16>(),
                                 final_norm_.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                 n_draft, hidden_, eps_, stream_,
                                 (lm_fp8 && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                 (lm_fp8 && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                 M_pad);
    if (use_conf) {
        kernels::dspark_conf_base(d_normed_.as<__nv_bfloat16>(), conf_weight_.as<__nv_bfloat16>(),
                                  d_base_conf_.as<float>(), n_draft, hidden_, conf_bias_, stream_);
    }
    if (lm_fp8) {
        gemm_fp8(d_normed_.as<__nv_bfloat16>(), *target_lm_head_fp8,
                 d_logits_.data(), n_draft, vocab_count, hidden_, DType::FP32,
                 /*pre_quantized=*/(hidden_ == 8192));
    } else {
        gemm_bf16(d_normed_.as<__nv_bfloat16>(), target_lm_head,
                  d_logits_.data(), n_draft, vocab_count, hidden_, DType::FP32);
    }

    // 2. Build dynamic confidence-calibrated Beam-Tree across depths 0 .. n_draft-1 (1 L2 pass + 1 22us AllGather/depth!)
    DraftTree tree{};
    tree.num_nodes = 1;
    tree.tokens[0] = anchor_token;
    tree.parents[0] = -1;
    tree.depths[0] = 0;
    tree.attn_masks[0] = 1u;
    tree.has_branches = false;
    tree.spine_survived_8 = (n_draft == BLOCK_SIZE);
    tree.last_spine_node = 0;

    struct BeamState {
        int node_idx;
        float cum_p;
        bool is_spine;
    };
    BeamState beams[MAX_TREE_BEAMS];
    int num_beams = 1;
    beams[0] = {0, 1.0f, true};

    // High-ROI Marginal-Probability Micro-Tree budget:
    // Caps non-spine side branches to <= 4 high-expectation early nodes (E[marginal_toks] >= 0.25),
    // eliminating T=16 EXL3 MoE bloat (-50 ms/block on uncertain prose!) while NEVER choking the 8-step spine!
    const float t_scale = 1.0f + 0.50f * std::min(1.0f, std::max(0.0f, temperature));
    const int max_extra_branches = std::min(4, std::max(0, node_cap - (n_draft + 1) + 3));
    int extra_branches_used = 0;
    float root_gap1 = 99.0f;
    bool root_branched = false;

    const bool has_fp8_w2 = (use_fp8_ && !markov_w2_fp8_.empty());
    int32_t* h_prev = d_beam_prev_.host_as<int32_t>();

    for (int step = 0; step < n_draft; ++step) {
        if (tree.num_nodes >= node_cap || num_beams <= 0) {
            if (step < BLOCK_SIZE) tree.spine_survived_8 = false;
            break;
        }
        for (int b = 0; b < num_beams; ++b) {
            h_prev[b] = tree.tokens[beams[b].node_idx];
        }

        const float* row_logits = d_logits_.as<float>() + static_cast<size_t>(step) * vocab_count;
        kernels::dspark_markov_top3_batch(
            row_logits, markov_w1_.as<__nv_bfloat16>(),
            has_fp8_w2 ? nullptr : markov_w2_local_.as<__nv_bfloat16>(),
            has_fp8_w2 ? markov_w2_fp8_.w_fp8.data() : nullptr,
            has_fp8_w2 ? markov_w2_fp8_.scale.as<float>() : nullptr,
            d_beam_prev_.as<int32_t>(), num_beams,
            vocab_count, vocab_start, MARKOV_RANK,
            d_beam_send_.as<float>(), stream_,
            use_conf ? (d_base_conf_.as<float>() + step) : nullptr,
            conf_w_markov);

        const size_t send_floats = static_cast<size_t>(num_beams) * kernels::MARKOV_BEAM_SUMMARY_FLOATS;
        if (world == 1) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
        } else {
            comm_->all_gather_host(d_beam_send_.data(), d_beam_recv_.host_as<float>(), send_floats, DType::FP32, stream_);
        }
        const float* recv = (world == 1) ? d_beam_send_.host_as<float>() : d_beam_recv_.host_as<float>();

        float g_sc[MAX_TREE_BEAMS][3];
        int32_t g_tok[MAX_TREE_BEAMS][3];
        float step_p[MAX_TREE_BEAMS];

        for (int b = 0; b < num_beams; ++b) {
            for (int k = 0; k < 3; ++k) {
                g_sc[b][k] = -3.402823466e+38f;
                g_tok[b][k] = 0;
            }
            step_p[b] = 1.0f;
            int cur_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int r = 0; r < world; ++r) {
                const float* pkt = recv + (r * num_beams + b) * kernels::MARKOV_BEAM_SUMMARY_FLOATS;
                if (r == 0) step_p[b] = pkt[6];
            }
            for (int k = 0; k < 3; ++k) {
                int best_r = -1;
                float best_v = -3.402823466e+38f;
                int32_t best_id = -1;
                for (int r = 0; r < world; ++r) {
                    if (cur_r[r] >= 3) continue;
                    const float* pkt = recv + (r * num_beams + b) * kernels::MARKOV_BEAM_SUMMARY_FLOATS;
                    float v = pkt[2 * cur_r[r] + 0];
                    int32_t id = 0;
                    std::memcpy(&id, &pkt[2 * cur_r[r] + 1], sizeof(int32_t));
                    if (id < 0) continue;
                    if (best_r < 0 || v > best_v || (v == best_v && id < best_id)) {
                        best_r = r;
                        best_v = v;
                        best_id = id;
                    }
                }
                if (best_r < 0) break;
                ++cur_r[best_r];
                g_sc[b][k] = best_v;
                g_tok[b][k] = best_id;
            }
        }

        const float min_step_p = std::min(0.26f, conf_threshold_ * 1.60f);
        float spine_cp = beams[0].cum_p * (use_conf ? step_p[0] : 1.0f);
        if (step == 1 && root_branched && use_conf && step_p[0] >= 0.40f) {
            spine_cp = std::max(spine_cp, 0.48f * step_p[0]);
        }
        const bool spine_strong = (!use_conf) || (spine_cp >= conf_threshold_ * 0.72f && step_p[0] >= min_step_p);
        if (!spine_strong) tree.spine_survived_8 = false;

        BeamState next_beams[MAX_TREE_BEAMS];
        int next_nb = 0;

        // 1) ALWAYS emit primary spine Top-1 for the Markov step we just computed (matches propose_block keep=step+2;
        //    never discards an already-computed GPU+RoCE Markov step or starves at T=2!)
        {
            const int u = tree.num_nodes++;
            const int p = beams[0].node_idx;
            tree.tokens[u] = g_tok[0][0];
            tree.parents[u] = p;
            tree.depths[u] = tree.depths[p] + 1;
            tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
            if (p != u - 1) tree.has_branches = true;
            tree.last_spine_node = u;
            tree.last_spine_cp = spine_cp;
            tree.last_spine_step_p = use_conf ? step_p[0] : 1.0f;
            next_beams[next_nb++] = {u, spine_cp, true};
        }

        // 2) Strictly gated high-ROI early micro-branches (step == 0..2 ONLY; pure 1-beam spine for step >= 3!)
        if (step == 0) {
            const float gap1 = g_sc[0][0] - g_sc[0][1];
            const float gap2 = g_sc[0][0] - g_sc[0][2];
            root_gap1 = gap1;
            const bool allow_r2 = (gap1 < 1.30f * t_scale) ||
                                  (use_conf && step_p[0] < 0.45f && gap1 < 1.75f * t_scale);
            if (allow_r2 && g_tok[0][1] != g_tok[0][0] &&
                extra_branches_used < max_extra_branches && tree.num_nodes < node_cap) {
                const int u = tree.num_nodes++;
                tree.tokens[u] = g_tok[0][1];
                tree.parents[u] = 0;
                tree.depths[u] = 1;
                tree.attn_masks[u] = 1u | (1u << u);
                tree.has_branches = true;
                root_branched = true;
                ++extra_branches_used;
                float cp2 = std::max(spine_cp * std::exp(-0.55f * std::max(0.0f, gap1)),
                                     use_conf ? std::min(0.40f, step_p[0]) : 1.0f);
                if (next_nb < MAX_TREE_BEAMS) next_beams[next_nb++] = {u, cp2, false};

                if (gap2 < 0.85f * t_scale && g_tok[0][2] != g_tok[0][0] && g_tok[0][2] != g_tok[0][1] &&
                    extra_branches_used < max_extra_branches && tree.num_nodes < node_cap) {
                    const int u3 = tree.num_nodes++;
                    tree.tokens[u3] = g_tok[0][2];
                    tree.parents[u3] = 0;
                    tree.depths[u3] = 1;
                    tree.attn_masks[u3] = 1u | (1u << u3);
                    ++extra_branches_used;
                }
            }
        } else if (step == 1) {
            // 1-step Top-1 rollout on root Top-2 beam when root was genuinely contested
            if (num_beams > 1 && root_gap1 < 1.15f * t_scale &&
                (!use_conf || step_p[1] >= 0.36f) &&
                extra_branches_used < max_extra_branches && tree.num_nodes < node_cap) {
                const int u = tree.num_nodes++;
                const int p = beams[1].node_idx;
                tree.tokens[u] = g_tok[1][0];
                tree.parents[u] = p;
                tree.depths[u] = tree.depths[p] + 1;
                tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
                tree.has_branches = true;
                ++extra_branches_used;
                float cp_alt = beams[1].cum_p * (use_conf ? step_p[1] : 1.0f);
                if (next_nb < MAX_TREE_BEAMS && spine_strong && root_gap1 < 0.70f * t_scale) {
                    next_beams[next_nb++] = {u, cp_alt, false};
                }
            }
            // Optional Top-2 fork on confident primary spine when step 1 is a near-tie
            const float gap1 = g_sc[0][0] - g_sc[0][1];
            if (spine_strong && g_tok[0][1] != g_tok[0][0] && gap1 < 0.90f * t_scale &&
                extra_branches_used < max_extra_branches && tree.num_nodes < node_cap) {
                const int u = tree.num_nodes++;
                const int p = beams[0].node_idx;
                tree.tokens[u] = g_tok[0][1];
                tree.parents[u] = p;
                tree.depths[u] = tree.depths[p] + 1;
                tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
                tree.has_branches = true;
                ++extra_branches_used;
                float cp2 = spine_cp * std::exp(-0.55f * std::max(0.0f, gap1));
                if (next_nb < MAX_TREE_BEAMS && gap1 < 0.65f * t_scale) {
                    next_beams[next_nb++] = {u, cp2, false};
                }
            }
        } else if (step == 2 && num_beams > 1 && spine_strong) {
            float cp_alt = beams[1].cum_p * (use_conf ? step_p[1] : 1.0f);
            if ((!use_conf || (cp_alt >= conf_threshold_ && step_p[1] >= 0.45f)) &&
                extra_branches_used < max_extra_branches && tree.num_nodes < node_cap) {
                const int u = tree.num_nodes++;
                const int p = beams[1].node_idx;
                tree.tokens[u] = g_tok[1][0];
                tree.parents[u] = p;
                tree.depths[u] = tree.depths[p] + 1;
                tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
                tree.has_branches = true;
                ++extra_branches_used;
            }
        }

        // Stop AFTER emitting this step's transition token once step >= 1 falls below confidence threshold!
        // Never stop at step == 0 so we always evaluate at least 2 draft tokens (T >= 3).
        if (step >= 1 && !spine_strong) {
            break;
        }

        num_beams = next_nb;
        for (int b = 0; b < num_beams; ++b) beams[b] = next_beams[b];
    }

    return tree;
}

int ErgoDSpark::extend_tree_chain2(
    DraftTree& tree,
    const void* target_embed_table, DType target_embed_dtype,
    const __nv_bfloat16* target_lm_head,
    const FP8Weight* target_lm_head_fp8,
    int vocab_start, int vocab_count) {
    if (!loaded_ || !tree.spine_survived_8 || tree.num_nodes >= MAX_CHAIN_SIZE) return 0;
    // Trace the 9-token primary spine back from last_spine_node -> root (supports BOTH linear & branched trees!)
    int32_t spine_toks[BLOCK_SIZE + 1];
    int s_idx = BLOCK_SIZE;
    int cur_n = tree.last_spine_node;
    while (cur_n >= 0 && s_idx >= 0) {
        spine_toks[s_idx--] = tree.tokens[cur_n];
        cur_n = tree.parents[cur_n];
    }
    if (s_idx != -1) return 0;

    const bool use_conf = (!conf_weight_.empty() && conf_threshold_ > 0.0f);
    const int world = comm_->world_size();
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const int local_qkv_dim = local_q_dim_ + 2 * local_kv_dim_;
    float* d_pair_val = d_argmax_send_.as<float>();
    int32_t* d_pair_idx = reinterpret_cast<int32_t*>(d_argmax_send_.as<float>() + 1);
    const __nv_bfloat16* conf_w_markov = use_conf ? (conf_weight_.as<__nv_bfloat16>() + hidden_) : nullptr;

    // Feed real unmasked [spine[0..8], MASK x 7] into ONE M=16 W8A8 FP8 5-layer pass (~5.8 ms!)
    constexpr int B = MAX_CHAIN_SIZE;
    int32_t* h_toks = d_block_toks_.host_as<int32_t>();
    for (int i = 0; i <= BLOCK_SIZE; ++i) h_toks[i] = spine_toks[i];
    for (int i = BLOCK_SIZE + 1; i < B; ++i) h_toks[i] = MASK_TOKEN_ID;

    kernels::ergo_embedding_lookup(
        d_block_toks_.as<int32_t>(), target_embed_table, target_embed_dtype,
        d_h_f32_.as<float>(), B, hidden_, vocab_start, vocab_count, stream_);
    comm_->all_reduce_sum(d_h_f32_.data(), d_h_f32_.data(),
                          static_cast<size_t>(B) * hidden_, DType::FP32, stream_);
    kernels::dspark_f32_to_bf16(d_h_f32_.as<float>(), d_h_.as<__nv_bfloat16>(),
                                static_cast<size_t>(B) * hidden_, stream_);

    for (int l = 0; l < num_layers_; ++l) {
        auto& dl = layers_[l];
        kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(),
                                     (l == 0) ? nullptr : d_delta_.as<__nv_bfloat16>(),
                                     dl.input_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                     B, hidden_, eps_, stream_,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                     B);
        if (use_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.qkv_fp8, d_qkv_.data(), B, local_qkv_dim, hidden_,
                     DType::BF16, /*pre_quantized=*/(hidden_ == 8192));
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.qkv_proj.as<__nv_bfloat16>(),
                      d_qkv_.data(), B, local_qkv_dim, hidden_);
        }
        kernels::dspark_qk_rope_store(
            d_qkv_.as<__nv_bfloat16>(), d_q_.as<__nv_bfloat16>(),
            dl.q_norm.as<__nv_bfloat16>(), dl.k_norm.as<__nv_bfloat16>(),
            d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
            B, local_q_heads_, local_kv_heads_, head_dim_,
            ctx_end_, ring_cap_, /*is_ctx=*/false, eps_, rope_theta_, stream_);
        kernels::dspark_block_attention_bf16(
            d_q_.as<__nv_bfloat16>(),
            dl.k_ctx_ring.as<__nv_bfloat16>(), dl.v_ctx_ring.as<__nv_bfloat16>(),
            d_k_block_.as<__nv_bfloat16>(), d_v_block_.as<__nv_bfloat16>(),
            d_attn_out_.as<__nv_bfloat16>(),
            B, local_q_heads_, local_kv_heads_,
            ctx_begin_, ctx_end_, ring_cap_, attn_scale, stream_);
        if (use_fp8_) {
            gemm_fp8(d_attn_out_.as<__nv_bfloat16>(), dl.o_fp8, d_delta_.data(), B, hidden_, local_q_dim_);
        } else {
            gemm_bf16(d_attn_out_.as<__nv_bfloat16>(), dl.o_proj.as<__nv_bfloat16>(),
                      d_delta_.data(), B, hidden_, local_q_dim_);
        }
        comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                              static_cast<size_t>(B) * hidden_, DType::BF16, stream_);
        kernels::dspark_rmsnorm_bf16(d_h_.as<__nv_bfloat16>(), d_delta_.as<__nv_bfloat16>(),
                                     dl.post_norm.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                     B, hidden_, eps_, stream_,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                     (use_fp8_ && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                     B);
        if (use_fp8_) {
            gemm_fp8(d_normed_.as<__nv_bfloat16>(), dl.gate_up_fp8, d_gate_up_.data(), B, 2 * local_inter_, hidden_,
                     DType::BF16, /*pre_quantized=*/(hidden_ == 8192));
        } else {
            gemm_bf16(d_normed_.as<__nv_bfloat16>(), dl.gate_up_proj.as<__nv_bfloat16>(),
                      d_gate_up_.data(), B, 2 * local_inter_, hidden_);
        }
        kernels::dspark_swiglu_packed_bf16(d_gate_up_.as<__nv_bfloat16>(), d_gate_.as<__nv_bfloat16>(),
                                           B, local_inter_, stream_);
        if (use_fp8_) {
            gemm_fp8(d_gate_.as<__nv_bfloat16>(), dl.down_fp8, d_delta_.data(), B, hidden_, local_inter_);
        } else {
            gemm_bf16(d_gate_.as<__nv_bfloat16>(), dl.down_proj.as<__nv_bfloat16>(),
                      d_delta_.data(), B, hidden_, local_inter_);
        }
        comm_->all_reduce_sum(d_delta_.data(), d_delta_.data(),
                              static_cast<size_t>(B) * hidden_, DType::BF16, stream_);
    }

    // Only compute final_norm + lm_head for rows [BLOCK_SIZE .. B-1] (8 rows instead of 16 -> 2x faster LM head!)
    __nv_bfloat16* h_tail = d_h_.as<__nv_bfloat16>() + static_cast<size_t>(BLOCK_SIZE) * hidden_;
    const __nv_bfloat16* delta_tail = d_delta_.as<__nv_bfloat16>() + static_cast<size_t>(BLOCK_SIZE) * hidden_;
    constexpr int B_TAIL = B - BLOCK_SIZE;
    const bool lm_fp8 = (use_fp8_ && target_lm_head_fp8 && !target_lm_head_fp8->empty());
    kernels::dspark_rmsnorm_bf16(h_tail, delta_tail,
                                 final_norm_.as<__nv_bfloat16>(), d_normed_.as<__nv_bfloat16>(),
                                 B_TAIL, hidden_, eps_, stream_,
                                 (lm_fp8 && hidden_ == 8192) ? d_fp8_a_.data() : nullptr,
                                 (lm_fp8 && hidden_ == 8192) ? d_fp8_a_scale_.as<float>() : nullptr,
                                 16);
    if (use_conf) {
        kernels::dspark_conf_base(d_normed_.as<__nv_bfloat16>(), conf_weight_.as<__nv_bfloat16>(),
                                  d_base_conf_.as<float>(), B_TAIL, hidden_, conf_bias_, stream_);
    }
    if (lm_fp8) {
        gemm_fp8(d_normed_.as<__nv_bfloat16>(), *target_lm_head_fp8,
                 d_logits_.data(), B_TAIL, vocab_count, hidden_, DType::FP32,
                 /*pre_quantized=*/(hidden_ == 8192));
    } else {
        gemm_bf16(d_normed_.as<__nv_bfloat16>(), target_lm_head,
                  d_logits_.data(), B_TAIL, vocab_count, hidden_, DType::FP32);
    }

    float cum_p = tree.last_spine_cp;
    int added = 0;
    for (int t_idx = 0; t_idx < B_TAIL && tree.num_nodes < MAX_CHAIN_SIZE; ++t_idx) {
        const int32_t prev_tok = tree.tokens[tree.last_spine_node];
        const float* row_logits = d_logits_.as<float>() + static_cast<size_t>(t_idx) * vocab_count;
        if (use_fp8_ && !markov_w2_fp8_.empty()) {
            kernels::dspark_markov_argmax_fp8(
                row_logits, markov_w1_.as<__nv_bfloat16>(),
                markov_w2_fp8_.w_fp8.data(), markov_w2_fp8_.scale.as<float>(),
                prev_tok, vocab_count, vocab_start, MARKOV_RANK,
                d_pair_val, d_pair_idx, stream_,
                use_conf ? (d_base_conf_.as<float>() + t_idx) : nullptr,
                conf_w_markov,
                use_conf ? (d_conf_out_.as<float>() + t_idx) : nullptr);
        } else {
            kernels::dspark_markov_argmax(
                row_logits, markov_w1_.as<__nv_bfloat16>(), markov_w2_local_.as<__nv_bfloat16>(),
                prev_tok, vocab_count, vocab_start, MARKOV_RANK,
                d_pair_val, d_pair_idx, stream_,
                use_conf ? (d_base_conf_.as<float>() + t_idx) : nullptr,
                conf_w_markov,
                use_conf ? (d_conf_out_.as<float>() + t_idx) : nullptr);
        }
        int32_t next_tok = 0;
        if (world == 1) {
            SPARK_CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::memcpy(&next_tok, d_argmax_send_.host_as<float>() + 1, sizeof(int32_t));
        } else {
            comm_->all_gather_host(d_argmax_send_.data(), d_argmax_recv_.host_as<float>(), 2, DType::FP32, stream_);
            const float* all_pairs = d_argmax_recv_.host_as<float>();
            float best_v = -3.402823466e+38f;
            for (int r = 0; r < world; ++r) {
                float v = all_pairs[r * 2];
                int32_t idx = 0;
                std::memcpy(&idx, &all_pairs[r * 2 + 1], sizeof(int32_t));
                if (v > best_v || (v == best_v && idx < next_tok)) { best_v = v; next_tok = idx; }
            }
        }
        if (use_conf) {
            const float sp_p = d_conf_out_.host_as<float>()[t_idx];
            if (sp_p < 0.44f && t_idx > 0) break;
            const int u = tree.num_nodes++;
            const int p = tree.last_spine_node;
            tree.tokens[u] = next_tok;
            tree.parents[u] = p;
            tree.depths[u] = tree.depths[p] + 1;
            tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
            if (p != u - 1) tree.has_branches = true;
            tree.last_spine_node = u;
            ++added;
            cum_p *= sp_p;
            if (sp_p < 0.44f || cum_p < conf_threshold_) break;
        } else {
            const int u = tree.num_nodes++;
            const int p = tree.last_spine_node;
            tree.tokens[u] = next_tok;
            tree.parents[u] = p;
            tree.depths[u] = tree.depths[p] + 1;
            tree.attn_masks[u] = tree.attn_masks[p] | (1u << u);
            if (p != u - 1) tree.has_branches = true;
            tree.last_spine_node = u;
            ++added;
        }
    }
    tree.last_spine_cp = cum_p;
    return added;
}

}  // namespace spark
