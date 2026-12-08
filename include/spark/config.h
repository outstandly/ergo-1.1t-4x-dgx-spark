#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace spark {

enum class ModelFamily {
    ERGO,
    // Extensible for future models: LLAMA, DEEPSEEK, QWEN, GLM, etc.
};

struct ModelConfig {
    ModelFamily family = ModelFamily::ERGO;
    std::string model_type = "ergo";
    std::string architecture = "ErgoForCausalLM";

    // Core Transformer geometry
    int num_hidden_layers = 64;
    int hidden_size = 8192;
    int vocab_size = 262144;
    int max_position_embeddings = 1048576;

    // Attention
    int num_attention_heads = 64;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int local_attention_window = 512;
    int global_attention_every_n_layers = 4;
    double global_attention_scale = 0.0;  // 0.0 == null / none (no extra qk_scale)
    float rope_theta = 1000000.0f;
    float rms_norm_eps = 1e-12f;

    // Dense + MoE FFN
    int num_dense_blocks = 1;
    int first_dense_intermediate_size = 32768;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 4096;
    int shared_intermediate_size = 8192;
    float moe_routed_scaling_factor = 2.8284271247461903f;
    bool moe_expert_output_rms_norm = true;

    // Quantization metadata (EXL3)
    bool is_exl3 = true;
    int exl3_up_bpw = 2;
    int exl3_down_bpw = 3;
    int exl3_codebook = 1;  // 0=3inst, 1=mcg, 2=mul1

    // Special tokens
    int bos_token_id = 2;
    int pad_token_id = 0;
    std::vector<int> eos_token_ids = {1, 248};

    bool is_local_layer(int layer) const {
        return ((layer + 1) % global_attention_every_n_layers) != 0;
    }
    bool is_global_layer(int layer) const {
        return !is_local_layer(layer);
    }
    bool is_moe_layer(int layer) const {
        return layer >= num_dense_blocks;
    }
    float attn_scale() const {
        return 1.0f / std::sqrt(static_cast<float>(head_dim));
    }
    // Global layer qk_scale: sqrt(global_attention_scale) rounded to bf16, or 0 if null
    float global_qk_scale() const {
        if (global_attention_scale <= 0.0) return 0.0f;
        float f = static_cast<float>(std::sqrt(global_attention_scale));
        // Round to BF16 as specified by Ergo reference
        uint32_t bits;
        __builtin_memcpy(&bits, &f, 4);
        uint32_t rounding_bias = 0x7fffu + ((bits >> 16) & 1u);
        bits = (bits + rounding_bias) & 0xffff0000u;
        __builtin_memcpy(&f, &bits, 4);
        return f;
    }

    static ModelConfig load_from_json_file(const std::string& path);
};

struct ClusterNodeConfig {
    int rank = 0;
    std::string name;
    std::string ip;
    std::string roce_hca = "rocep1s0f0";
    int roce_gid_index = 3;
};

struct RuntimeConfig {
    std::string model_dir;
    std::string dspark_dir;         // Optional Amazon-FMR/Ergo-dspark path for lossless block-8 spec decode!
    int rank = 0;
    int world_size = 1;
    std::string master_ip = "127.0.0.1";
    int master_port = 29500;
    std::string roce_hca = "rocep1s0f0";
    int roce_gid_index = 3;

    // Context & memory sizing
    int max_seq_len = 262144;       // Default 256K; can scale up to 1048576 (1M) in exact BF16
    int prefill_chunk_size = 512;   // Chunk size for prefill (balances activation mem & Tensor Core saturation)
    bool use_cuda_graph = false;    // Optional CUDA graph capture for single-token decode
};

}  // namespace spark
