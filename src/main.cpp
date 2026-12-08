#include "spark/comm.h"
#include "spark/config.h"
#include "spark/model.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "SparkEngine CLI — High-speed C++/CUDA + RoCEv2 LLM Inference Engine\n"
        "Usage:\n"
        "  %s bench --model-dir DIR [--dspark-dir DIR] [--rank R] [--world W] [--master IP] [--port P]\n"
        "           [--hca HCA] [--gid GID] [--max-seq N] [--chunk C]\n"
        "           [--prompt-len P] [--gen-len G]\n",
        argv0);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    std::string cmd = argv[1];
    spark::RuntimeConfig rt;
    int prompt_len = 512;
    int gen_len = 64;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--model-dir") rt.model_dir = next();
        else if (a == "--dspark-dir") rt.dspark_dir = next();
        else if (a == "--rank") rt.rank = std::stoi(next());
        else if (a == "--world") rt.world_size = std::stoi(next());
        else if (a == "--master") rt.master_ip = next();
        else if (a == "--port") rt.master_port = std::stoi(next());
        else if (a == "--hca") rt.roce_hca = next();
        else if (a == "--gid") rt.roce_gid_index = std::stoi(next());
        else if (a == "--max-seq") rt.max_seq_len = std::stoi(next());
        else if (a == "--chunk") rt.prefill_chunk_size = std::stoi(next());
        else if (a == "--prompt-len") prompt_len = std::stoi(next());
        else if (a == "--gen-len") gen_len = std::stoi(next());
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 1;
        }
    }

    if (cmd == "info") {
        auto cfg = spark::ModelConfig::load_from_json_file(rt.model_dir + "/config.json");
        std::printf("Model: %s (%s)\n", cfg.model_type.c_str(), cfg.architecture.c_str());
        std::printf("  Layers: %d (%d dense + %d MoE), hidden=%d, vocab=%d, max_ctx=%d\n",
                    cfg.num_hidden_layers, cfg.num_dense_blocks,
                    cfg.num_hidden_layers - cfg.num_dense_blocks,
                    cfg.hidden_size, cfg.vocab_size, cfg.max_position_embeddings);
        std::printf("  Heads: %d Q / %d KV (head_dim=%d), local_window=%d, global_every=%d\n",
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                    cfg.local_attention_window, cfg.global_attention_every_n_layers);
        std::printf("  Experts: %d routed (top-%d, inter=%d, EXL3 up=%dbpw/down=%dbpw) + shared(inter=%d)\n",
                    cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size,
                    cfg.exl3_up_bpw, cfg.exl3_down_bpw, cfg.shared_intermediate_size);
        return 0;
    }

    if (cmd == "bench") {
        auto cfg = spark::ModelConfig::load_from_json_file(rt.model_dir + "/config.json");
        auto comm = (rt.world_size > 1)
                        ? spark::create_roce_comm(rt.rank, rt.world_size, rt.master_ip,
                                                  rt.master_port, rt.roce_hca, rt.roce_gid_index)
                        : spark::create_single_comm();

        spark::ErgoModel model;
        model.load(rt, cfg, *comm);

        std::vector<int32_t> prompt(prompt_len, 100);
        prompt[0] = cfg.bos_token_id;
        spark::SamplingParams sp;
        sp.temperature = 0.0f;

        comm->barrier();
        auto t0 = std::chrono::steady_clock::now();
        int32_t tok = model.prefill(prompt, sp);
        auto t1 = std::chrono::steady_clock::now();

        std::vector<int32_t> out_toks = {tok};
        for (int g = 1; g < gen_len; ++g) {
            tok = model.decode_step(tok, sp);
            out_toks.push_back(tok);
        }
        auto t2 = std::chrono::steady_clock::now();

        double prefill_s = std::chrono::duration<double>(t1 - t0).count();
        double decode_s = std::chrono::duration<double>(t2 - t1).count();
        if (rt.rank == 0) {
            std::printf("=== SparkEngine Benchmark (Ergo 1.1T EXL3, TP%d/EP%d) ===\n",
                        rt.world_size, rt.world_size);
            std::printf("Prefill: %d tokens in %.3fs (%.1f tok/s)\n",
                        prompt_len, prefill_s, prompt_len / prefill_s);
            std::printf("Decode : %d tokens in %.3fs (%.2f tok/s | avg_spec_accept=%.2f tok/block)\n",
                        gen_len - 1, decode_s, (gen_len - 1) / decode_s, model.avg_spec_accept());
            std::printf("First 16 generated token IDs:");
            for (int i = 0; i < std::min<int>(16, out_toks.size()); ++i) {
                std::printf(" %d", out_toks[i]);
            }
            std::printf("\n");
        }
        return 0;
    }

    print_usage(argv[0]);
    return 1;
}
