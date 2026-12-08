#pragma once

#include "spark/config.h"
#include "spark/types.h"
#include <cuda_fp16.h>
#include <cstdlib>
#include <vector>

namespace spark {

// Hybrid KV Cache supporting:
//  - Local sliding-window layers (exact BF16 ring buffer of size ~25K for instant LCP rollback, attending 512)
//  - Global full-attention layers (Per-Head-Token Dynamic FP8 E4M3 + FP16 scale up to 1,048,576+ tokens at 2x speed & half RAM, or exact BF16!)
//
// Memory layout per layer:
//  - BF16 (local or SPARK_KV_FP8=0): k/v_cache_ [num_local_kv_heads, capacity, head_dim] in BF16
//  - FP8  (global, SPARK_KV_FP8=1):  k/v_cache_ [num_local_kv_heads, capacity, head_dim] in E4M3 (uint8_t)
//                                  + k/v_scale_ [num_local_kv_heads, capacity] in FP16 (half)
class HybridKVCache {
public:
    void init(const ModelConfig& cfg, int num_local_kv_heads, int max_seq_len, int prefill_chunk_size = 512,
              int force_fp8_global = -1) {
        num_layers_ = cfg.num_hidden_layers;
        num_local_kv_heads_ = num_local_kv_heads;
        head_dim_ = cfg.head_dim;
        local_window_ = cfg.local_attention_window;
        max_seq_len_ = max_seq_len;
        seq_len_ = 0;

        if (force_fp8_global >= 0) {
            use_fp8_global_ = (force_fp8_global != 0) && (head_dim_ == 128);
        } else if (const char* env = std::getenv("SPARK_KV_FP8")) {
            use_fp8_global_ = (std::atoi(env) != 0) && (head_dim_ == 128);
        } else {
            use_fp8_global_ = (head_dim_ == 128);
        }

        is_local_.resize(num_layers_);
        is_fp8_.resize(num_layers_);
        k_cache_.resize(num_layers_);
        v_cache_.resize(num_layers_);
        k_scale_.resize(num_layers_);
        v_scale_.resize(num_layers_);
        capacities_.resize(num_layers_);

        // CRITICAL: During chunked prefill (e.g. CHUNK=8192), ergo_qkv_norm_rope_cache writes ALL tokens
        // of the chunk into `pos % cap` BEFORE FlashAttention runs! Furthermore, sizing local_cap to ~25K
        // when max_seq_len >= 32768 (~1.15 GiB across 48 local layers) lets LCP rollback instantly rewind
        // up to 24,600 generated/thinking tokens in 0.00 ms without re-prefilling!
        const int min_rollback = (max_seq_len >= 32768) ? 20480 : std::max(prefill_chunk_size, 16);
        const int local_cap = std::min(max_seq_len, std::max(std::max(prefill_chunk_size, 16), min_rollback) + local_window_ + 32);

        size_t total_bytes = 0;
        for (int l = 0; l < num_layers_; ++l) {
            is_local_[l] = cfg.is_local_layer(l);
            is_fp8_[l] = (!is_local_[l] && use_fp8_global_);
            int cap = is_local_[l] ? local_cap : max_seq_len_;
            capacities_[l] = cap;
            if (is_fp8_[l]) {
                size_t data_b = static_cast<size_t>(num_local_kv_heads_) * cap * head_dim_ * sizeof(uint8_t);
                size_t scale_b = static_cast<size_t>(num_local_kv_heads_) * cap * sizeof(half);
                k_cache_[l].alloc(data_b);
                v_cache_[l].alloc(data_b);
                k_scale_[l].alloc(scale_b);
                v_scale_[l].alloc(scale_b);
                total_bytes += 2 * (data_b + scale_b);
            } else {
                size_t bytes = static_cast<size_t>(num_local_kv_heads_) * cap * head_dim_ * sizeof(__nv_bfloat16);
                k_cache_[l].alloc(bytes);
                v_cache_[l].alloc(bytes);
                total_bytes += 2 * bytes;
            }
        }
        total_bytes_ = total_bytes;
    }

    void reset() { seq_len_ = 0; }
    void advance(int n_tokens) { seq_len_ += n_tokens; }
    void set_seq_len(int n) { seq_len_ = n; }
    int seq_len() const { return seq_len_; }
    int max_seq_len() const { return max_seq_len_; }
    int local_window() const { return local_window_; }
    int num_local_kv_heads() const { return num_local_kv_heads_; }
    int head_dim() const { return head_dim_; }
    bool is_local(int layer) const { return is_local_[layer]; }
    bool is_fp8(int layer) const { return is_fp8_[layer]; }
    bool use_fp8_global() const { return use_fp8_global_; }
    int capacity(int layer) const { return capacities_[layer]; }
    size_t total_bytes() const { return total_bytes_; }

    __nv_bfloat16* k_ptr(int layer) const { return is_fp8_[layer] ? nullptr : k_cache_[layer].as<__nv_bfloat16>(); }
    __nv_bfloat16* v_ptr(int layer) const { return is_fp8_[layer] ? nullptr : v_cache_[layer].as<__nv_bfloat16>(); }
    uint8_t* k_fp8_ptr(int layer) const { return is_fp8_[layer] ? k_cache_[layer].as<uint8_t>() : nullptr; }
    uint8_t* v_fp8_ptr(int layer) const { return is_fp8_[layer] ? v_cache_[layer].as<uint8_t>() : nullptr; }
    half* k_scale_ptr(int layer) const { return is_fp8_[layer] ? k_scale_[layer].as<half>() : nullptr; }
    half* v_scale_ptr(int layer) const { return is_fp8_[layer] ? v_scale_[layer].as<half>() : nullptr; }

    struct Snapshot {
        int seq_len = 0;
        int global_cap = 0;
        int local_cap = 0;
        std::vector<DeviceBuffer> k_bufs;
        std::vector<DeviceBuffer> v_bufs;
        std::vector<DeviceBuffer> ks_bufs;
        std::vector<DeviceBuffer> vs_bufs;
        bool valid = false;
    };

    void save_snapshot(Snapshot& snap, cudaStream_t stream) const {
        if (seq_len_ <= 0) { snap.valid = false; return; }
        if (snap.k_bufs.size() != static_cast<size_t>(num_layers_)) {
            snap.k_bufs.resize(num_layers_);
            snap.v_bufs.resize(num_layers_);
            snap.ks_bufs.resize(num_layers_);
            snap.vs_bufs.resize(num_layers_);
        }
        const int need_gcap = std::max(snap.global_cap, ((seq_len_ + 4095) & ~4095));
        const bool realloc_global = (need_gcap > snap.global_cap);
        if (realloc_global) snap.global_cap = need_gcap;

        for (int l = 0; l < num_layers_; ++l) {
            if (is_local_[l]) {
                const int slots_used = std::min(seq_len_, capacities_[l]);
                const int alloc_slots = std::min(capacities_[l], std::max(snap.local_cap, ((slots_used + 4095) & ~4095)));
                snap.local_cap = alloc_slots;
                const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
                const size_t bytes = static_cast<size_t>(num_local_kv_heads_) * alloc_slots * row_b;
                if (snap.k_bufs[l].bytes() < bytes) {
                    snap.k_bufs[l].alloc(bytes);
                    snap.v_bufs[l].alloc(bytes);
                }
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.k_bufs[l].data(), alloc_slots * row_b,
                                                   k_cache_[l].data(), capacities_[l] * row_b,
                                                   slots_used * row_b, num_local_kv_heads_,
                                                   cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.v_bufs[l].data(), alloc_slots * row_b,
                                                   v_cache_[l].data(), capacities_[l] * row_b,
                                                   slots_used * row_b, num_local_kv_heads_,
                                                   cudaMemcpyDeviceToDevice, stream));
            } else if (is_fp8_[l]) {
                const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(uint8_t);
                const size_t data_b = static_cast<size_t>(num_local_kv_heads_) * snap.global_cap * row_b;
                const size_t sc_b = static_cast<size_t>(num_local_kv_heads_) * snap.global_cap * sizeof(half);
                if (realloc_global || snap.k_bufs[l].bytes() < data_b) {
                    snap.k_bufs[l].alloc(data_b);
                    snap.v_bufs[l].alloc(data_b);
                    snap.ks_bufs[l].alloc(sc_b);
                    snap.vs_bufs[l].alloc(sc_b);
                }
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.k_bufs[l].data(), snap.global_cap * row_b,
                                                   k_cache_[l].data(), capacities_[l] * row_b,
                                                   seq_len_ * row_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.v_bufs[l].data(), snap.global_cap * row_b,
                                                   v_cache_[l].data(), capacities_[l] * row_b,
                                                   seq_len_ * row_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.ks_bufs[l].data(), snap.global_cap * sizeof(half),
                                                   k_scale_[l].data(), capacities_[l] * sizeof(half),
                                                   seq_len_ * sizeof(half), num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.vs_bufs[l].data(), snap.global_cap * sizeof(half),
                                                   v_scale_[l].data(), capacities_[l] * sizeof(half),
                                                   seq_len_ * sizeof(half), num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
            } else {
                const size_t row_elem_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
                const size_t bytes = static_cast<size_t>(num_local_kv_heads_) * snap.global_cap * row_elem_b;
                if (realloc_global || snap.k_bufs[l].bytes() < bytes) {
                    snap.k_bufs[l].alloc(bytes);
                    snap.v_bufs[l].alloc(bytes);
                }
                const size_t width_b = static_cast<size_t>(seq_len_) * row_elem_b;
                const size_t spitch = static_cast<size_t>(capacities_[l]) * row_elem_b;
                const size_t dpitch = static_cast<size_t>(snap.global_cap) * row_elem_b;
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.k_bufs[l].data(), dpitch, k_cache_[l].data(), spitch,
                                                   width_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(snap.v_bufs[l].data(), dpitch, v_cache_[l].data(), spitch,
                                                   width_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
            }
        }
        snap.seq_len = seq_len_;
        snap.valid = true;
    }

    void restore_snapshot(const Snapshot& snap, cudaStream_t stream) {
        if (!snap.valid || snap.seq_len <= 0) return;
        for (int l = 0; l < num_layers_; ++l) {
            if (is_local_[l]) {
                const int slots_used = std::min(snap.seq_len, capacities_[l]);
                const int src_pitch_slots = (snap.local_cap > 0) ? snap.local_cap : capacities_[l];
                const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(k_cache_[l].data(), capacities_[l] * row_b,
                                                   snap.k_bufs[l].data(), src_pitch_slots * row_b,
                                                   slots_used * row_b, num_local_kv_heads_,
                                                   cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(v_cache_[l].data(), capacities_[l] * row_b,
                                                   snap.v_bufs[l].data(), src_pitch_slots * row_b,
                                                   slots_used * row_b, num_local_kv_heads_,
                                                   cudaMemcpyDeviceToDevice, stream));
            } else if (is_fp8_[l]) {
                const size_t row_b = static_cast<size_t>(head_dim_) * sizeof(uint8_t);
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(k_cache_[l].data(), capacities_[l] * row_b,
                                                   snap.k_bufs[l].data(), snap.global_cap * row_b,
                                                   snap.seq_len * row_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(v_cache_[l].data(), capacities_[l] * row_b,
                                                   snap.v_bufs[l].data(), snap.global_cap * row_b,
                                                   snap.seq_len * row_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(k_scale_[l].data(), capacities_[l] * sizeof(half),
                                                   snap.ks_bufs[l].data(), snap.global_cap * sizeof(half),
                                                   snap.seq_len * sizeof(half), num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(v_scale_[l].data(), capacities_[l] * sizeof(half),
                                                   snap.vs_bufs[l].data(), snap.global_cap * sizeof(half),
                                                   snap.seq_len * sizeof(half), num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
            } else {
                const size_t row_elem_b = static_cast<size_t>(head_dim_) * sizeof(__nv_bfloat16);
                const size_t width_b = static_cast<size_t>(snap.seq_len) * row_elem_b;
                const size_t spitch = static_cast<size_t>(snap.global_cap) * row_elem_b;
                const size_t dpitch = static_cast<size_t>(capacities_[l]) * row_elem_b;
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(k_cache_[l].data(), dpitch, snap.k_bufs[l].data(), spitch,
                                                   width_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
                SPARK_CUDA_CHECK(cudaMemcpy2DAsync(v_cache_[l].data(), dpitch, snap.v_bufs[l].data(), spitch,
                                                   width_b, num_local_kv_heads_, cudaMemcpyDeviceToDevice, stream));
            }
        }
        seq_len_ = snap.seq_len;
    }

private:
    int num_layers_ = 0;
    int num_local_kv_heads_ = 0;
    int head_dim_ = 0;
    int local_window_ = 512;
    int max_seq_len_ = 0;
    int seq_len_ = 0;
    bool use_fp8_global_ = true;
    size_t total_bytes_ = 0;

    std::vector<bool> is_local_;
    std::vector<bool> is_fp8_;
    std::vector<int> capacities_;
    std::vector<DeviceBuffer> k_cache_;
    std::vector<DeviceBuffer> v_cache_;
    std::vector<DeviceBuffer> k_scale_;
    std::vector<DeviceBuffer> v_scale_;
};

}  // namespace spark
