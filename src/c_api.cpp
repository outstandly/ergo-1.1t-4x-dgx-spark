// Clean C ABI for libspark_engine.so (used by Python OpenAI HTTP/SSE + Tokenizer frontend)
#include "spark/comm.h"
#include "spark/config.h"
#include "spark/model.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct SparkEngineHandle {
    spark::ModelConfig cfg;
    spark::RuntimeConfig rt;
    std::unique_ptr<spark::CommBackend> comm;
    std::unique_ptr<spark::Model> model;
    std::string last_error;
};

extern "C" {

SparkEngineHandle* spark_create(const char* model_dir, const char* dspark_dir,
                                int rank, int world_size,
                                const char* master_ip, int master_port,
                                const char* roce_hca, int roce_gid_index,
                                int max_seq_len, int prefill_chunk_size) {
    auto* h = new SparkEngineHandle();
    try {
        h->rt.model_dir = model_dir ? model_dir : "";
        h->rt.dspark_dir = dspark_dir ? dspark_dir : "";
        h->rt.rank = rank;
        h->rt.world_size = world_size;
        h->rt.master_ip = master_ip ? master_ip : "127.0.0.1";
        h->rt.master_port = master_port;
        h->rt.roce_hca = roce_hca ? roce_hca : "rocep1s0f0";
        h->rt.roce_gid_index = roce_gid_index;
        h->rt.max_seq_len = max_seq_len;
        h->rt.prefill_chunk_size = prefill_chunk_size;

        h->cfg = spark::ModelConfig::load_from_json_file(h->rt.model_dir + "/config.json");
        if (world_size > 1) {
            h->comm = spark::create_roce_comm(rank, world_size, h->rt.master_ip, master_port,
                                              h->rt.roce_hca, roce_gid_index);
        } else {
            h->comm = spark::create_single_comm();
        }
        h->model = std::make_unique<spark::ErgoModel>();
        h->model->load(h->rt, h->cfg, *h->comm);
        return h;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark_create] ERROR: %s\n", e.what());
        delete h;
        return nullptr;
    }
}

void spark_destroy(SparkEngineHandle* h) {
    delete h;
}

void spark_reset(SparkEngineHandle* h) {
    if (h && h->model) h->model->reset_cache();
}

int32_t spark_prefill(SparkEngineHandle* h, const int32_t* tokens, int num_tokens,
                      float temperature, float top_p, int top_k) {
    if (!h || !h->model) return -1;
    try {
        // Control plane: rank 0 broadcasts prompt length + tokens + sampling params to workers
        int32_t hdr[2] = {1 /*PREFILL*/, num_tokens};
        h->comm->broadcast_host(hdr, sizeof(hdr));
        std::vector<int32_t> vec(hdr[1]);
        if (h->comm->rank() == 0 && tokens) {
            std::memcpy(vec.data(), tokens, hdr[1] * sizeof(int32_t));
        }
        h->comm->broadcast_host(vec.data(), vec.size() * sizeof(int32_t));

        spark::SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = top_p;
        sp.top_k = top_k;
        h->comm->broadcast_host(&sp, sizeof(sp));

        // Note: prefill() automatically reuses matching prefix KV cache when extending a conversation!
        return h->model->prefill(vec, sp);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark_prefill] ERROR: %s\n", e.what());
        return -1;
    }
}

struct DecodeWireCmd {
    int32_t token_id;
    float temperature;
    float top_p;
    int32_t top_k;
};

int32_t spark_decode_step(SparkEngineHandle* h, int32_t token_id,
                          float temperature, float top_p, int top_k) {
    if (!h || !h->model) return -1;
    try {
        int32_t hdr[2] = {2 /*DECODE*/, token_id};
        h->comm->broadcast_host(hdr, sizeof(hdr));
        spark::SamplingParams sp;
        sp.temperature = temperature;
        sp.top_p = top_p;
        sp.top_k = top_k;
        h->comm->broadcast_host(&sp, sizeof(sp));
        return h->model->decode_step(hdr[1], sp);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark_decode_step] ERROR: %s\n", e.what());
        return -1;
    }
}

int spark_decode_batch(SparkEngineHandle* h, int32_t token_id,
                       float temperature, float top_p, int top_k,
                       int32_t* out_tokens, int max_out) {
    if (!h || !h->model || max_out <= 0) return -1;
    try {
        int32_t hdr[2] = {4 /*DECODE_BATCH*/, max_out};
        h->comm->broadcast_host(hdr, sizeof(hdr));
        DecodeWireCmd cmd{token_id, temperature, top_p, top_k};
        h->comm->broadcast_host(&cmd, sizeof(cmd));
        spark::SamplingParams sp;
        sp.temperature = cmd.temperature;
        sp.top_p = cmd.top_p;
        sp.top_k = cmd.top_k;
        if (auto* em = dynamic_cast<spark::ErgoModel*>(h->model.get())) {
            return em->decode_batch(cmd.token_id, sp, out_tokens, max_out);
        }
        out_tokens[0] = h->model->decode_step(cmd.token_id, sp);
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark_decode_batch] ERROR: %s\n", e.what());
        return -1;
    }
}

// Worker loop for rank > 0: waits for rank 0 commands (1=PREFILL, 2=DECODE, 0=STOP)
void spark_worker_loop(SparkEngineHandle* h) {
    if (!h || !h->model || !h->comm) return;
    while (true) {
        int32_t hdr[2] = {0, 0};
        h->comm->broadcast_host(hdr, sizeof(hdr));
        if (hdr[0] == 0) break;
        if (hdr[0] == 1) {
            std::vector<int32_t> vec(hdr[1]);
            h->comm->broadcast_host(vec.data(), vec.size() * sizeof(int32_t));
            spark::SamplingParams sp;
            h->comm->broadcast_host(&sp, sizeof(sp));
            h->model->prefill(vec, sp);
        } else if (hdr[0] == 2) {
            spark::SamplingParams sp;
            h->comm->broadcast_host(&sp, sizeof(sp));
            h->model->decode_step(hdr[1], sp);
        } else if (hdr[0] == 4) {
            DecodeWireCmd cmd {};
            h->comm->broadcast_host(&cmd, sizeof(cmd));
            spark::SamplingParams sp;
            sp.temperature = cmd.temperature;
            sp.top_p = cmd.top_p;
            sp.top_k = cmd.top_k;
            int32_t dummy[32];
            int lim = (hdr[1] > 0 && hdr[1] <= 32) ? hdr[1] : 32;
            if (auto* em = dynamic_cast<spark::ErgoModel*>(h->model.get())) {
                em->decode_batch(cmd.token_id, sp, dummy, lim);
            } else {
                h->model->decode_step(cmd.token_id, sp);
            }
        } else if (hdr[0] == 3) {
            struct TuningCmd { float conf; int32_t tree_nodes; int32_t down_sk; } tc{};
            h->comm->broadcast_host(&tc, sizeof(tc));
            if (auto* em = dynamic_cast<spark::ErgoModel*>(h->model.get())) {
                em->set_dspark_conf(tc.conf);
                em->set_profile(hdr[1] != 0);
                if (tc.tree_nodes >= 0) em->set_tree_nodes(tc.tree_nodes);
                if (tc.down_sk >= 0) em->set_down_splitk_max_t(tc.down_sk);
            }
        }
    }
}

void spark_set_runtime_tuning(SparkEngineHandle* h, float dspark_conf, int profile_enabled,
                              int tree_nodes, int down_splitk_max_t) {
    if (!h || !h->model || !h->comm) return;
    int32_t hdr[2] = {3 /*TUNING*/, profile_enabled};
    h->comm->broadcast_host(hdr, sizeof(hdr));
    struct TuningCmd { float conf; int32_t tree_nodes; int32_t down_sk; } tc{
        dspark_conf, tree_nodes, down_splitk_max_t
    };
    h->comm->broadcast_host(&tc, sizeof(tc));
    if (auto* em = dynamic_cast<spark::ErgoModel*>(h->model.get())) {
        em->set_dspark_conf(tc.conf);
        em->set_profile(profile_enabled != 0);
        if (tc.tree_nodes >= 0) em->set_tree_nodes(tc.tree_nodes);
        if (tc.down_sk >= 0) em->set_down_splitk_max_t(tc.down_sk);
    }
}

void spark_stop_workers(SparkEngineHandle* h) {
    if (!h || !h->comm || h->comm->rank() != 0) return;
    int32_t hdr[2] = {0, 0};
    h->comm->broadcast_host(hdr, sizeof(hdr));
}

int spark_seq_len(SparkEngineHandle* h) {
    return (h && h->model) ? h->model->seq_len() : 0;
}

double spark_avg_spec_accept(SparkEngineHandle* h) {
    if (!h || !h->model) return 1.0;
    auto* em = dynamic_cast<spark::ErgoModel*>(h->model.get());
    return em ? em->avg_spec_accept() : 1.0;
}

}  // extern "C"
