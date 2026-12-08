#include "spark/config.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace spark {
namespace {

// Minimal strict JSON value parser for HF config.json and safetensors headers
struct JsonVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src), pos_(0) {}

    JsonVal parse() {
        skip_ws();
        JsonVal v = parse_val();
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return parse_str();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_num();
        throw std::runtime_error("JSON parse error at offset " + std::to_string(pos_));
    }

    JsonVal parse_obj() {
        JsonVal v;
        v.type = JsonVal::OBJ;
        ++pos_;  // '{'
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            JsonVal k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
            ++pos_;
            v.obj[k.s] = parse_val();
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                break;
            }
            throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return v;
    }

    JsonVal parse_arr() {
        JsonVal v;
        v.type = JsonVal::ARR;
        ++pos_;  // '['
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr.push_back(parse_val());
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                break;
            }
            throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return v;
    }

    JsonVal parse_str() {
        JsonVal v;
        v.type = JsonVal::STR;
        if (peek() != '"') throw std::runtime_error("Expected '\"' in JSON string");
        ++pos_;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return v;
            if (c == '\\' && pos_ < s_.size()) {
                char e = s_[pos_++];
                switch (e) {
                    case '"': v.s.push_back('"'); break;
                    case '\\': v.s.push_back('\\'); break;
                    case '/': v.s.push_back('/'); break;
                    case 'n': v.s.push_back('\n'); break;
                    case 'r': v.s.push_back('\r'); break;
                    case 't': v.s.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 <= s_.size()) pos_ += 4;
                        v.s.push_back('?');
                        break;
                    }
                    default: v.s.push_back(e); break;
                }
            } else {
                v.s.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonVal parse_bool() {
        JsonVal v;
        v.type = JsonVal::BOOL;
        if (s_.compare(pos_, 4, "true") == 0) {
            v.b = true;
            pos_ += 4;
            return v;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            v.b = false;
            pos_ += 5;
            return v;
        }
        throw std::runtime_error("Invalid JSON boolean");
    }

    JsonVal parse_null() {
        if (s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonVal{};
        }
        throw std::runtime_error("Invalid JSON null");
    }

    JsonVal parse_num() {
        size_t start = pos_;
        if (peek() == '-') ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        JsonVal v;
        v.type = JsonVal::NUM;
        v.n = std::stod(s_.substr(start, pos_ - start));
        return v;
    }

    const std::string& s_;
    size_t pos_;
};

int get_int(const JsonVal& obj, const std::string& k, int def) {
    const JsonVal* v = obj.get(k);
    if (!v || v->type != JsonVal::NUM) return def;
    return static_cast<int>(v->n);
}

double get_double(const JsonVal& obj, const std::string& k, double def) {
    const JsonVal* v = obj.get(k);
    if (!v || v->type != JsonVal::NUM) return def;
    return v->n;
}

bool get_bool(const JsonVal& obj, const std::string& k, bool def) {
    const JsonVal* v = obj.get(k);
    if (!v || v->type != JsonVal::BOOL) return def;
    return v->b;
}

std::string get_str(const JsonVal& obj, const std::string& k, const std::string& def) {
    const JsonVal* v = obj.get(k);
    if (!v || v->type != JsonVal::STR) return def;
    return v->s;
}

}  // namespace

ModelConfig ModelConfig::load_from_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Failed to open config.json: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string content = oss.str();

    JsonParser parser(content);
    JsonVal root = parser.parse();
    if (root.type != JsonVal::OBJ) {
        throw std::runtime_error("config.json root must be a JSON object");
    }

    ModelConfig cfg;
    cfg.model_type = get_str(root, "model_type", "ergo");
    if (cfg.model_type == "ergo") {
        cfg.family = ModelFamily::ERGO;
    } else {
        throw std::runtime_error("Unsupported model_type: " + cfg.model_type);
    }

    if (const JsonVal* archs = root.get("architectures")) {
        if (archs->type == JsonVal::ARR && !archs->arr.empty() && archs->arr[0].type == JsonVal::STR) {
            cfg.architecture = archs->arr[0].s;
        }
    }

    cfg.num_hidden_layers = get_int(root, "num_hidden_layers", cfg.num_hidden_layers);
    cfg.hidden_size = get_int(root, "hidden_size", cfg.hidden_size);
    cfg.vocab_size = get_int(root, "vocab_size", cfg.vocab_size);
    cfg.max_position_embeddings = get_int(root, "max_position_embeddings", cfg.max_position_embeddings);

    cfg.num_attention_heads = get_int(root, "num_attention_heads", cfg.num_attention_heads);
    cfg.num_key_value_heads = get_int(root, "num_key_value_heads", cfg.num_key_value_heads);
    cfg.head_dim = get_int(root, "head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.local_attention_window = get_int(root, "local_attention_window", cfg.local_attention_window);
    cfg.global_attention_every_n_layers =
        get_int(root, "global_attention_every_n_layers", cfg.global_attention_every_n_layers);
    cfg.global_attention_scale = get_double(root, "global_attention_scale", 0.0);
    cfg.rope_theta = static_cast<float>(get_double(root, "rope_theta", cfg.rope_theta));
    cfg.rms_norm_eps = static_cast<float>(get_double(root, "rms_norm_eps", cfg.rms_norm_eps));

    cfg.num_dense_blocks = get_int(root, "num_dense_blocks", cfg.num_dense_blocks);
    cfg.first_dense_intermediate_size =
        get_int(root, "first_dense_intermediate_size", cfg.first_dense_intermediate_size);
    cfg.num_experts = get_int(root, "num_experts", cfg.num_experts);
    cfg.num_experts_per_tok = get_int(root, "num_experts_per_tok", cfg.num_experts_per_tok);
    cfg.moe_intermediate_size = get_int(root, "moe_intermediate_size", cfg.moe_intermediate_size);
    cfg.shared_intermediate_size = get_int(root, "shared_intermediate_size", cfg.shared_intermediate_size);
    cfg.moe_routed_scaling_factor =
        static_cast<float>(get_double(root, "moe_routed_scaling_factor", cfg.moe_routed_scaling_factor));
    cfg.moe_expert_output_rms_norm = get_bool(root, "moe_expert_output_rms_norm", true);

    cfg.bos_token_id = get_int(root, "bos_token_id", cfg.bos_token_id);
    cfg.pad_token_id = get_int(root, "pad_token_id", cfg.pad_token_id);

    if (const JsonVal* eos = root.get("eos_token_id")) {
        if (eos->type == JsonVal::NUM) {
            cfg.eos_token_ids = {static_cast<int>(eos->n), 248};
        } else if (eos->type == JsonVal::ARR) {
            cfg.eos_token_ids.clear();
            for (const auto& e : eos->arr) {
                if (e.type == JsonVal::NUM) cfg.eos_token_ids.push_back(static_cast<int>(e.n));
            }
        }
    }

    if (const JsonVal* qcfg = root.get("quantization_config")) {
        std::string qm = get_str(*qcfg, "quant_method", "");
        if (qm == "exl3") {
            cfg.is_exl3 = true;
            std::string cb = get_str(*qcfg, "codebook", "mcg");
            cfg.exl3_codebook = (cb == "mcg") ? 1 : ((cb == "mul1") ? 2 : 0);
            if (const JsonVal* bpp = qcfg->get("bits_per_projection")) {
                cfg.exl3_up_bpw = get_int(*bpp, "up_proj", 2);
                cfg.exl3_down_bpw = get_int(*bpp, "down_proj", 3);
            }
        }
    }

    return cfg;
}

}  // namespace spark
