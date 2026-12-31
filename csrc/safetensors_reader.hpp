#pragma once
// Mmap reader for HuggingFace SafeTensors (single or sharded) + config.json

#include "strix_format.hpp"
#include <algorithm>
#include <dirent.h>
#include <filesystem>

namespace strixjet {

struct SafeTensorRef {
    std::string dtype; // "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    const uint8_t* ptr = nullptr;
    size_t nbytes = 0;
};

class SafeTensorsModel {
    struct MappedShard {
        int fd = -1;
        uint8_t* map = nullptr;
        size_t size = 0;
        ~MappedShard() {
            if (map) ::munmap(map, size);
            if (fd >= 0) ::close(fd);
        }
    };
    std::vector<std::unique_ptr<MappedShard>> shards_;
public:
    ModelConfig config;
    std::string dir_path;
    std::string prefix; // "model." or "model.language_model."
    std::unordered_map<std::string, SafeTensorRef> tensors;

    void open(const std::string& path) {
        namespace fs = std::filesystem;
        fs::path p(path);
        fs::path dir = fs::is_directory(p) ? p : p.parent_path();
        dir_path = dir.string();

        // 1. Parse config.json
        fs::path cfg_p = dir / "config.json";
        if (!fs::exists(cfg_p)) throw std::runtime_error("SafeTensorsModel: missing config.json in " + dir_path);
        std::ifstream cf(cfg_p);
        std::string cstr((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        JVal root = json_parse(cstr);
        const JVal& tc = root.has("text_config") ? root["text_config"] : root;

        config.arch = tc["model_type"].as_str(root["model_type"].as_str("llama"));
        config.n_layers = static_cast<int>(tc["num_hidden_layers"].as_i64(0));
        config.hidden_size = static_cast<int>(tc["hidden_size"].as_i64(0));
        config.intermediate_size = static_cast<int>(tc["intermediate_size"].as_i64(0));
        config.n_heads = static_cast<int>(tc["num_attention_heads"].as_i64(0));
        config.n_kv_heads = static_cast<int>(tc["num_key_value_heads"].as_i64(config.n_heads));
        config.head_dim = static_cast<int>(tc["head_dim"].as_i64(config.n_heads > 0 ? config.hidden_size / config.n_heads : 128));
        config.vocab_size = static_cast<int>(tc["vocab_size"].as_i64(0));
        config.rms_norm_eps = static_cast<float>(tc["rms_norm_eps"].as_f64(1e-6));
        config.tie_word_embeddings = tc["tie_word_embeddings"].as_bool(root["tie_word_embeddings"].as_bool(false));

        // RoPE params (handles both top-level rope_theta and Qwen3.5 nested rope_parameters)
        if (tc.has("rope_parameters") && tc["rope_parameters"].is_obj()) {
            const JVal& rp = tc["rope_parameters"];
            config.rope_theta = static_cast<float>(rp["rope_theta"].as_f64(10000000.0));
            double prf = rp["partial_rotary_factor"].as_f64(1.0);
            config.rope_dim = static_cast<int>(config.head_dim * prf);
            config.rope_interleaved = false; // Qwen3.5 uses standard NeoX split-half RoPE for text
        } else {
            config.rope_theta = static_cast<float>(tc["rope_theta"].as_f64(500000.0));
            double prf = tc["partial_rotary_factor"].as_f64(1.0);
            config.rope_dim = static_cast<int>(config.head_dim * prf);
        }
        if (config.rope_dim <= 0) config.rope_dim = config.head_dim;

        // BOS / EOS IDs
        if (tc.has("bos_token_id") && tc["bos_token_id"].is_num()) config.bos_id = static_cast<int>(tc["bos_token_id"].as_i64());
        auto add_eos = [&](const JVal& ev) {
            if (ev.is_num()) config.eos_ids.push_back(static_cast<int>(ev.as_i64()));
            else if (ev.is_arr()) {
                for (const auto& x : ev.arr) if (x.is_num()) config.eos_ids.push_back(static_cast<int>(x.as_i64()));
            }
        };
        if (tc.has("eos_token_id")) add_eos(tc["eos_token_id"]);
        else if (root.has("eos_token_id")) add_eos(root["eos_token_id"]);

        // Qwen3.5 / Hybrid linear+full attention flags
        bool is_qwen35 = (config.arch.find("qwen3_5") != std::string::npos);
        if (is_qwen35) {
            config.rms_norm_add_one = true;
            config.has_attn_gate = tc["attn_output_gate"].as_bool(true);
            config.attn_gate_in_q = true;
            config.has_qk_norm = true;
            config.dn_k_heads = static_cast<int>(tc["linear_num_key_heads"].as_i64(16));
            config.dn_v_heads = static_cast<int>(tc["linear_num_value_heads"].as_i64(16));
            config.dn_head_dim = static_cast<int>(tc["linear_key_head_dim"].as_i64(128));
            config.dn_conv_k = static_cast<int>(tc["linear_conv_kernel_dim"].as_i64(4));
            if (tc.has("layer_types") && tc["layer_types"].is_arr()) {
                for (const auto& lt : tc["layer_types"].arr) {
                    config.layer_is_linear.push_back(lt.as_str() == "linear_attention" ? 1 : 0);
                }
            }
        } else if (config.arch == "qwen3") {
            config.has_qk_norm = true;
        } else if (config.arch == "qwen2") {
            config.has_qkv_bias = true;
        }
        if (static_cast<int>(config.layer_is_linear.size()) != config.n_layers) {
            config.layer_is_linear.assign(config.n_layers, 0);
        }
        config.sw_pattern.assign(config.n_layers, 0);

        // 2. Discover & mmap all .safetensors shards
        std::vector<fs::path> shard_paths;
        if (!fs::is_directory(p) && p.extension() == ".safetensors") {
            shard_paths.push_back(p);
        } else {
            for (const auto& de : fs::directory_iterator(dir)) {
                if (de.path().extension() == ".safetensors") shard_paths.push_back(de.path());
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
        if (shard_paths.empty()) throw std::runtime_error("SafeTensorsModel: no .safetensors files in " + dir_path);

        for (const auto& sp : shard_paths) {
            auto sh = std::make_unique<MappedShard>();
            sh->fd = ::open(sp.c_str(), O_RDONLY);
            if (sh->fd < 0) throw std::runtime_error("SafeTensorsModel: cannot open " + sp.string());
            struct stat st {};
            ::fstat(sh->fd, &st);
            sh->size = static_cast<size_t>(st.st_size);
            void* m = ::mmap(nullptr, sh->size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
            if (m == MAP_FAILED) throw std::runtime_error("SafeTensorsModel: mmap failed for " + sp.string());
            sh->map = static_cast<uint8_t*>(m);

            uint64_t hlen = 0;
            std::memcpy(&hlen, sh->map, 8);
            std::string hdr(reinterpret_cast<const char*>(sh->map + 8), hlen);
            uint64_t data_base = 8 + hlen;
            JVal jh = json_parse(hdr);
            for (const auto& kv : jh.obj) {
                if (kv.first == "__metadata__") continue;
                SafeTensorRef r;
                r.dtype = kv.second["dtype"].as_str();
                for (const auto& d : kv.second["shape"].arr) r.shape.push_back(d.as_i64());
                uint64_t beg = static_cast<uint64_t>(kv.second["data_offsets"].arr[0].as_i64());
                uint64_t end = static_cast<uint64_t>(kv.second["data_offsets"].arr[1].as_i64());
                r.ptr = sh->map + data_base + beg;
                r.nbytes = static_cast<size_t>(end - beg);
                tensors.emplace(kv.first, std::move(r));
            }
            shards_.push_back(std::move(sh));
        }

        // Detect weight prefix ("model.language_model." vs "model.")
        if (tensors.count("model.language_model.embed_tokens.weight")) {
            prefix = "model.language_model.";
        } else {
            prefix = "model.";
        }
        // Check optional bias / qk_norm presence directly from actual tensors
        if (tensors.count(prefix + "layers.0.self_attn.q_proj.bias")) config.has_qkv_bias = true;
        if (tensors.count(prefix + "layers.0.self_attn.q_norm.weight")) config.has_qk_norm = true;
    }

    bool has(const std::string& name) const { return tensors.count(name) > 0; }
    const SafeTensorRef& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("SafeTensorsModel: missing " + name);
        return it->second;
    }
};

} // namespace strixjet
