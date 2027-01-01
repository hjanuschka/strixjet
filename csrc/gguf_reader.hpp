#pragma once
// Mmap reader for GGML GGUF v2/v3 format (single or multi-shard)
// + embedded tokenizer.json exporter + zero-copy mmap PLE N-gram table reader.

#include "strix_format.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>

namespace strixjet {

// Standard public GGML tensor types
enum GgmlType : uint32_t {
    GGML_F32    = 0,
    GGML_F16    = 1,
    GGML_Q4_0   = 2,
    GGML_Q8_0   = 8,
    GGML_Q4_K   = 12,
    GGML_Q5_K   = 13,
    GGML_Q6_K   = 14,
    GGML_IQ4_NL = 20,
    GGML_IQ4_XS = 23,
    GGML_BF16   = 30,
};

struct GgufTensorRef {
    std::string name;
    std::vector<int64_t> dims; // GGUF order: dims[0]=ne0 (cols K), dims[1]=ne1 (rows N), dims[2]=ne2 (experts)
    uint32_t type = 0;
    const uint8_t* ptr = nullptr;
    size_t nbytes = 0;
    std::string source_file;
};

inline size_t ggml_type_nbytes(uint32_t t, int64_t nelements) {
    switch (t) {
        case GGML_F32:    return static_cast<size_t>(nelements) * 4;
        case GGML_F16:    return static_cast<size_t>(nelements) * 2;
        case GGML_BF16:   return static_cast<size_t>(nelements) * 2;
        case GGML_Q4_0:   return static_cast<size_t>(nelements / 32) * 18;
        case GGML_Q8_0:   return static_cast<size_t>(nelements / 32) * 34;
        case GGML_Q4_K:   return static_cast<size_t>(nelements / 256) * 144;
        case GGML_Q5_K:   return static_cast<size_t>(nelements / 256) * 176;
        case GGML_Q6_K:   return static_cast<size_t>(nelements / 256) * 210;
        case GGML_IQ4_NL: return static_cast<size_t>(nelements / 32) * 18;
        case GGML_IQ4_XS: return static_cast<size_t>(nelements / 256) * 136;
        default: throw std::runtime_error("GgufModel: unsupported GGML tensor type " + std::to_string(t));
    }
}

class GgufModel {
    struct Shard {
        int fd = -1;
        uint8_t* map = nullptr;
        size_t fsize = 0;
        std::string path;
    };
    std::vector<Shard> shards_;

    void open_one_shard(const std::string& path, bool primary) {
        Shard sh;
        sh.path = path;
        sh.fd = ::open(path.c_str(), O_RDONLY);
        if (sh.fd < 0) throw std::runtime_error("GgufModel: cannot open " + path);
        struct stat st {};
        ::fstat(sh.fd, &st);
        sh.fsize = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, sh.fsize, PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (m == MAP_FAILED) { ::close(sh.fd); throw std::runtime_error("GgufModel: mmap failed " + path); }
        sh.map = static_cast<uint8_t*>(m);

        uint8_t* map_ = sh.map;
        size_t pos = 0;
        auto read_pod = [&](auto& out) {
            std::memcpy(&out, map_ + pos, sizeof(out));
            pos += sizeof(out);
        };
        auto read_str = [&]() -> std::string {
            uint64_t n = 0; read_pod(n);
            std::string s(reinterpret_cast<const char*>(map_ + pos), n);
            pos += n;
            return s;
        };

        if (std::memcmp(map_, "GGUF", 4) != 0) {
            ::munmap(sh.map, sh.fsize); ::close(sh.fd);
            throw std::runtime_error("GgufModel: invalid magic in " + path);
        }
        pos = 4;
        uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        read_pod(ver); read_pod(n_tensors); read_pod(n_kv);

        std::unordered_map<std::string, double> kv_num;
        std::unordered_map<std::string, std::string> kv_str;
        std::unordered_map<std::string, std::vector<int>> kv_iarr;
        std::unordered_map<std::string, std::vector<int64_t>> kv_i64arr;
        std::unordered_map<std::string, std::vector<uint64_t>> kv_u64arr;
        uint64_t alignment = 32;

        std::function<void(uint32_t, const std::string&)> read_val = [&](uint32_t vt, const std::string& key) {
            switch (vt) {
                case 0: { uint8_t v; read_pod(v); kv_num[key] = v; break; }
                case 1: { int8_t v; read_pod(v); kv_num[key] = v; break; }
                case 2: { uint16_t v; read_pod(v); kv_num[key] = v; break; }
                case 3: { int16_t v; read_pod(v); kv_num[key] = v; break; }
                case 4: { uint32_t v; read_pod(v); kv_num[key] = v; break; }
                case 5: { int32_t v; read_pod(v); kv_num[key] = v; break; }
                case 6: { float v; read_pod(v); kv_num[key] = v; break; }
                case 7: { uint8_t v; read_pod(v); kv_num[key] = v ? 1.0 : 0.0; break; }
                case 8: { kv_str[key] = read_str(); break; }
                case 10: { uint64_t v; read_pod(v); kv_num[key] = static_cast<double>(v); break; }
                case 11: { int64_t v; read_pod(v); kv_num[key] = static_cast<double>(v); break; }
                case 12: { double v; read_pod(v); kv_num[key] = v; break; }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    read_pod(et); read_pod(cnt);
                    if (primary && key == "tokenizer.ggml.tokens" && et == 8) {
                        vocab_tokens.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) vocab_tokens.push_back(read_str());
                    } else if (primary && key == "tokenizer.ggml.merges" && et == 8) {
                        vocab_merges.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) vocab_merges.push_back(read_str());
                    } else if (primary && key == "tokenizer.ggml.token_type" && (et == 5 || et == 4)) {
                        vocab_token_types.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) { int32_t t; read_pod(t); vocab_token_types.push_back(t); }
                    } else if (primary && et == 7 && cnt <= 256) {
                        std::vector<int> a; a.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) { uint8_t b; read_pod(b); a.push_back(b ? 1 : 0); }
                        kv_iarr[key] = std::move(a);
                    } else if (primary && (et == 4 || et == 5) && cnt <= 256) {
                        std::vector<int> a; a.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) { int32_t v; read_pod(v); a.push_back(v); }
                        kv_iarr[key] = std::move(a);
                    } else if (primary && et == 10 && cnt <= 256) {
                        std::vector<uint64_t> a; a.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) { uint64_t v; read_pod(v); a.push_back(v); }
                        kv_u64arr[key] = std::move(a);
                    } else if (primary && et == 11 && cnt <= 256) {
                        std::vector<int64_t> a; a.reserve(cnt);
                        for (uint64_t i = 0; i < cnt; ++i) { int64_t v; read_pod(v); a.push_back(v); }
                        kv_i64arr[key] = std::move(a);
                    } else {
                        static const size_t elem_sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                        if (et < 13 && elem_sz[et] > 0) {
                            pos += cnt * elem_sz[et];
                        } else if (et == 8) {
                            for (uint64_t i = 0; i < cnt; ++i) { uint64_t n = 0; read_pod(n); pos += n; }
                        } else {
                            for (uint64_t i = 0; i < cnt; ++i) read_val(et, "");
                        }
                    }
                    break;
                }
                default: throw std::runtime_error("GgufModel: unknown KV type " + std::to_string(vt));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = 0; read_pod(vt);
            read_val(vt, k);
        }

        if (kv_num.count("general.alignment")) alignment = static_cast<uint64_t>(kv_num["general.alignment"]);

        if (primary) {
            std::string arch = kv_str.count("general.architecture") ? kv_str["general.architecture"] : "llama";
            config.arch = arch;

            auto get_n = [&](const std::string& suffix, double def) -> double {
                auto it = kv_num.find(arch + "." + suffix);
                return it == kv_num.end() ? def : it->second;
            };

            int block_count = static_cast<int>(get_n("block_count", 0));
            int nextn_layers = static_cast<int>(get_n("nextn_predict_layers", 0));
            config.n_layers = (arch == "qwen4exp" && nextn_layers > 0) ? (block_count - nextn_layers) : block_count;
            config.hidden_size = static_cast<int>(get_n("embedding_length", 0));
            config.intermediate_size = static_cast<int>(get_n("feed_forward_length", 0));
            config.n_heads = static_cast<int>(get_n("attention.head_count", 0));
            config.n_kv_heads = static_cast<int>(get_n("attention.head_count_kv", config.n_heads));
            config.head_dim = static_cast<int>(get_n("attention.key_length", config.n_heads > 0 ? config.hidden_size / config.n_heads : 128));
            config.rope_theta = static_cast<float>(get_n("rope.freq_base", 500000.0));
            config.rope_dim = static_cast<int>(get_n("rope.dimension_count", config.head_dim));
            config.rope_interleaved = (arch == "muse-glimmer");
            config.rms_norm_eps = static_cast<float>(get_n("attention.layer_norm_rms_epsilon", 1e-6));
            config.vocab_size = static_cast<int>(get_n("vocab_size", static_cast<double>(vocab_tokens.size())));
            config.logit_softcap = static_cast<float>(get_n("final_logit_softcapping", 0.0));
            config.logit_scale = static_cast<float>(get_n("logit_scale", 1.0));
            config.sliding_window = static_cast<int>(get_n("attention.sliding_window", 0));
            if (kv_iarr.count(arch + ".attention.sliding_window_pattern")) {
                config.sw_pattern = kv_iarr[arch + ".attention.sliding_window_pattern"];
            } else {
                config.sw_pattern.assign(config.n_layers, config.sliding_window > 0 ? 1 : 0);
            }

            if (kv_iarr.count(arch + ".attention.recurrent_layers")) {
                const auto& rec = kv_iarr[arch + ".attention.recurrent_layers"];
                config.layer_is_linear.assign(config.n_layers, 0);
                for (int l = 0; l < config.n_layers && l < static_cast<int>(rec.size()); ++l) {
                    config.layer_is_linear[l] = rec[l] ? 1 : 0;
                }
            } else {
                config.layer_is_linear.assign(config.n_layers, 0);
            }

            // Gated DeltaNet / SSM params
            config.dn_k_heads = static_cast<int>(get_n("ssm.group_count", 0));
            config.dn_v_heads = static_cast<int>(get_n("ssm.time_step_rank", 0));
            config.dn_head_dim = static_cast<int>(get_n("ssm.state_size", 128));
            config.dn_conv_k = static_cast<int>(get_n("ssm.conv_kernel", 4));
            config.dn_a_precomputed = (arch == "qwen4exp");
            config.dn_gate_sigmoid = (arch == "qwen4exp");

            // MoE + Hyper-Connections + QSA Indexer + PLE N-gram (qwen4exp)
            config.num_experts = static_cast<int>(get_n("expert_count", 0));
            config.num_experts_per_tok = static_cast<int>(get_n("expert_used_count", 0));
            config.moe_intermediate_size = static_cast<int>(get_n("expert_feed_forward_length", 0));
            config.shared_expert_intermediate_size = static_cast<int>(get_n("expert_shared_feed_forward_length", 0));
            config.hc_count = static_cast<int>(get_n("hyper_connection.count", 1));
            config.hc_lowrank = static_cast<int>(get_n("hyper_connection.low_rank", 0));
            config.indexer_n_heads = static_cast<int>(get_n("attention.indexer.head_count", 0));
            config.indexer_head_dim = static_cast<int>(get_n("attention.indexer.key_length", 0));
            config.indexer_top_k = static_cast<int>(get_n("attention.indexer.top_k", 0));
            if (kv_iarr.count(arch + ".attention.compress_ratios")) {
                for (int r : kv_iarr[arch + ".attention.compress_ratios"]) {
                    if (r > 0) { config.indexer_compress_ratio = r; break; }
                }
            }
            if (kv_iarr.count(arch + ".ple.layers") && !kv_iarr[arch + ".ple.layers"].empty()) {
                config.ple_layer = kv_iarr[arch + ".ple.layers"][0];
            }
            config.ple_ngram_size = static_cast<int>(get_n("ple.ngram_size", 0));
            config.ple_heads_per_ngram = static_cast<int>(get_n("ple.heads_per_ngram", 0));
            config.ple_head_dim = static_cast<int>(get_n("embedding_length_per_layer_input", 0));
            config.ple_conv_kernel = static_cast<int>(get_n("ple.conv_kernel", 4));
            config.ple_eos_id = static_cast<int>(get_n("ple.eos_token_id", -1));
            config.ple_image_id = static_cast<int>(get_n("ple.image_token_id", -1));
            auto read_u64_vec = [&](const std::string& k) {
                std::vector<uint64_t> out;
                if (kv_u64arr.count(k)) return kv_u64arr[k];
                if (kv_i64arr.count(k)) { for (auto v : kv_i64arr[k]) out.push_back(static_cast<uint64_t>(v)); return out; }
                if (kv_iarr.count(k))   { for (auto v : kv_iarr[k])   out.push_back(static_cast<uint64_t>(v)); return out; }
                return out;
            };
            auto read_i64_vec = [&](const std::string& k) {
                std::vector<int64_t> out;
                if (kv_i64arr.count(k)) return kv_i64arr[k];
                if (kv_u64arr.count(k)) { for (auto v : kv_u64arr[k]) out.push_back(static_cast<int64_t>(v)); return out; }
                if (kv_iarr.count(k))   { for (auto v : kv_iarr[k])   out.push_back(static_cast<int64_t>(v)); return out; }
                return out;
            };
            config.ple_multipliers = read_u64_vec(arch + ".ple.layer_multipliers");
            config.ple_head_offsets = read_i64_vec(arch + ".ple.head_offsets");
            config.ple_head_vocab_sizes = read_i64_vec(arch + ".ple.head_vocab_sizes");

            if (kv_num.count("tokenizer.ggml.bos_token_id")) config.bos_id = static_cast<int>(kv_num["tokenizer.ggml.bos_token_id"]);
            if (kv_num.count("tokenizer.ggml.eos_token_id")) config.eos_ids.push_back(static_cast<int>(kv_num["tokenizer.ggml.eos_token_id"]));
            // Also register <|im_end|> and <|endoftext|> if present in vocab
            for (size_t i = 0; i < vocab_tokens.size(); ++i) {
                if (vocab_tokens[i] == "<|im_end|>" || vocab_tokens[i] == "<|endoftext|>") {
                    int id = static_cast<int>(i);
                    if (std::find(config.eos_ids.begin(), config.eos_ids.end(), id) == config.eos_ids.end()) {
                        config.eos_ids.push_back(id);
                    }
                }
            }
            if (kv_str.count("tokenizer.ggml.model")) tokenizer_model = kv_str["tokenizer.ggml.model"];
            if (kv_str.count("tokenizer.ggml.pre")) tokenizer_pre = kv_str["tokenizer.ggml.pre"];
            if (kv_str.count("tokenizer.chat_template")) chat_template = kv_str["tokenizer.chat_template"];
        }

        // Read tensor table
        struct RawInfo { std::string name; std::vector<int64_t> dims; uint32_t type; uint64_t off; };
        std::vector<RawInfo> infos;
        infos.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawInfo ri;
            ri.name = read_str();
            uint32_t nd = 0; read_pod(nd);
            ri.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) { uint64_t v = 0; read_pod(v); ri.dims[d] = static_cast<int64_t>(v); }
            read_pod(ri.type);
            read_pod(ri.off);
            infos.push_back(std::move(ri));
        }

        uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;
        for (const auto& ri : infos) {
            int64_t ne = 1;
            for (int64_t d : ri.dims) ne *= d;
            GgufTensorRef tr;
            tr.name = ri.name;
            tr.dims = ri.dims;
            tr.type = ri.type;
            tr.ptr = map_ + data_base + ri.off;
            tr.nbytes = ggml_type_nbytes(ri.type, ne);
            tr.source_file = path;
            tensors.emplace(tr.name, std::move(tr));
        }
        shards_.push_back(std::move(sh));
    }

public:
    ModelConfig config;
    std::unordered_map<std::string, GgufTensorRef> tensors;
    std::vector<std::string> vocab_tokens;
    std::vector<int32_t> vocab_token_types;
    std::vector<std::string> vocab_merges;
    std::string tokenizer_model;
    std::string tokenizer_pre;
    std::string chat_template;

    ~GgufModel() { close(); }

    void close() {
        for (auto& sh : shards_) {
            if (sh.map) ::munmap(sh.map, sh.fsize);
            if (sh.fd >= 0) ::close(sh.fd);
        }
        shards_.clear();
        tensors.clear();
    }

    // Open single GGUF, multi-shard GGUF (*-00001-of-0000N.gguf auto-discovers siblings),
    // or a directory containing GGUF shard(s).
    void open(const std::string& input_path) {
        namespace fs = std::filesystem;
        close();
        std::vector<std::string> shard_paths;
        fs::path p(input_path);
        if (fs::is_directory(p)) {
            for (const auto& de : fs::directory_iterator(p)) {
                if (de.path().extension() == ".gguf") {
                    std::string fn = de.path().filename().string();
                    if (fn.find("mmproj") == 0 || fn.find("dflash") == 0 || fn.find("mtp-") == 0) continue;
                    shard_paths.push_back(de.path().string());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
            if (shard_paths.empty()) throw std::runtime_error("GgufModel: no .gguf files in " + input_path);
        } else {
            shard_paths.push_back(input_path);
            // Auto-discover split siblings like Foo-00001-of-00002.gguf -> Foo-00002-of-00002.gguf
            std::string fname = p.filename().string();
            auto pos = fname.find("-00001-of-");
            if (pos != std::string::npos && pos + 15 <= fname.size()) {
                int total = std::atoi(fname.substr(pos + 10, 5).c_str());
                for (int s = 2; s <= total; ++s) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", s, total);
                    fs::path sib = p.parent_path() / (fname.substr(0, pos) + buf);
                    if (fs::exists(sib)) shard_paths.push_back(sib.string());
                }
            }
        }

        for (size_t i = 0; i < shard_paths.size(); ++i) {
            open_one_shard(shard_paths[i], i == 0);
        }

        // Auto-detect features from merged tensor table
        config.has_attn_gate = tensors.count("blk.0.attn_gate.weight") > 0 || (config.arch == "qwen4exp");
        config.attn_gate_in_q = (config.arch == "qwen4exp");
        config.has_post_norms = tensors.count("blk.0.post_attention_norm.weight") > 0;
        config.has_qk_norm = tensors.count("blk.0.attn_q_norm.weight") > 0 || tensors.count("blk.3.attn_q_norm.weight") > 0;
        config.has_qkv_bias = tensors.count("blk.0.attn_q.bias") > 0;
        config.tie_word_embeddings = tensors.count("output.weight") == 0;
        if (config.arch == "qwen4exp") {
            std::string mtp_eh = "blk." + std::to_string(config.n_layers) + ".nextn.eh_proj.weight";
            config.has_mtp = tensors.count(mtp_eh) > 0;
            if (tensors.count("per_layer_token_embd.weight")) {
                config.ple_source_path = fs::canonical(tensors.at("per_layer_token_embd.weight").source_file).string();
            }
            if (config.vocab_size == 0 && tensors.count("token_embd.weight")) {
                config.vocab_size = static_cast<int>(tensors.at("token_embd.weight").dims[1]);
            }
        }
    }

    // Synthesize a standard HuggingFace ByteLevel BPE tokenizer.json directly from GGUF embedded vocab/merges!
    void write_hf_tokenizer_json(const std::string& out_path) const {
        if (vocab_tokens.empty()) return;
        std::string tmp_path = out_path + ".tmp";
        std::ofstream f(tmp_path, std::ios::binary);
        f << "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[";
        bool first_added = true;
        for (size_t i = 0; i < vocab_tokens.size(); ++i) {
            int32_t tt = (i < vocab_token_types.size()) ? vocab_token_types[i] : 1;
            if (tt == 3 || tt == 4) {
                if (!first_added) f << ",";
                first_added = false;
                f << "{\"id\":" << i << ",\"content\":" << json_escape(vocab_tokens[i])
                  << ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":"
                  << (tt == 3 ? "true" : "false") << "}";
            }
        }
        bool is_qwen_pre = (tokenizer_pre == "qwen4" || tokenizer_pre == "qwen35" ||
                            tokenizer_pre == "qwen2" || tokenizer_pre == "qwen3" ||
                            config.arch == "qwen4exp" || config.arch == "qwen35" ||
                            config.arch == "qwen2" || config.arch == "qwen3" ||
                            config.arch == "qwen3moe");
        bool is_llama3_pre = (tokenizer_pre == "llama-bpe" || tokenizer_pre == "llama3");

        if (is_qwen_pre) {
            static const char* kQwenSplitRegex =
                R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
            f << "],\"normalizer\":{\"type\":\"NFC\"},"
              << "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
              << "{\"type\":\"Split\",\"pattern\":{\"Regex\":" << json_escape(kQwenSplitRegex)
              << "},\"behavior\":\"Isolated\",\"invert\":false},"
              << "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}"
              << "]},";
        } else if (is_llama3_pre) {
            static const char* kLlama3SplitRegex =
                R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
            f << "],\"normalizer\":null,"
              << "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
              << "{\"type\":\"Split\",\"pattern\":{\"Regex\":" << json_escape(kLlama3SplitRegex)
              << "},\"behavior\":\"Isolated\",\"invert\":false},"
              << "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}"
              << "]},";
        } else {
            f << "],\"normalizer\":null,"
              << "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":true},";
        }
        f << "\"post_processor\":null,"
          << "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},"
          << "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":null,"
          << "\"end_of_word_suffix\":null,\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{";
        for (size_t i = 0; i < vocab_tokens.size(); ++i) {
            if (i) f << ",";
            f << json_escape(vocab_tokens[i]) << ":" << i;
        }
        f << "},\"merges\":[";
        for (size_t i = 0; i < vocab_merges.size(); ++i) {
            if (i) f << ",";
            f << json_escape(vocab_merges[i]);
        }
        f << "]}}";
        f.flush();
        f.close();
        std::filesystem::rename(tmp_path, out_path);
    }
};

// Zero-copy mmap PLE N-gram table reader (reads per_layer_token_embd.weight directly from GGUF shard!)
class PleTableReader {
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t fsize_ = 0;
    const uint8_t* data_ = nullptr;
    uint32_t type_ = 0;
    int head_dim_ = 128;
    int64_t n_rows_ = 0;
    size_t row_bytes_ = 0;
    std::atomic<bool> stop_warmup_{false};
    std::thread warmup_thread_;

    static inline float fp16_bits_to_f32_host(uint16_t h) {
        uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        uint32_t f32;
        if (exp == 0) {
            if (mant == 0) {
                f32 = sign;
            } else {
                exp = 1;
                while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
                mant &= 0x3FFu;
                f32 = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f32 = sign | 0x7F800000u | (mant << 13);
        } else {
            f32 = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float out;
        std::memcpy(&out, &f32, 4);
        return out;
    }

    static inline uint16_t f32_to_bf16_host(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }

    static inline uint16_t f32_to_fp16_host(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = u & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
    }

    static inline uint64_t ple_fnv1a(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
        return h;
    }

    void start_warmup() {
        bool do_preload = !(std::getenv("STRIXJET_PLE_PRELOAD") && std::atoi(std::getenv("STRIXJET_PLE_PRELOAD")) == 0);
        if (do_preload && fsize_ > 0 && fd_ >= 0) {
            stop_warmup_.store(false, std::memory_order_relaxed);
            int fd_copy = fd_;
            size_t total = fsize_;
            warmup_thread_ = std::thread([this, fd_copy, total]() {
                constexpr size_t CHUNK = 16u << 20;
                std::vector<uint8_t> buf(CHUNK);
                for (size_t off = 0; off < total; off += CHUNK) {
                    if (stop_warmup_.load(std::memory_order_relaxed)) break;
                    size_t n = std::min(CHUNK, total - off);
                    ssize_t r = ::pread(fd_copy, buf.data(), n, static_cast<off_t>(off));
                    if (r <= 0) break;
                }
            });
        }
    }

    bool open_ple4_file(const std::string& ple4_path) {
        int fd = ::open(ple4_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 64) { ::close(fd); return false; }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { ::close(fd); return false; }
        uint8_t* mp = static_cast<uint8_t*>(m);
        if (std::memcmp(mp, "SJPL1\0\0\0", 8) != 0) { ::munmap(m, fsz); ::close(fd); return false; }
        uint32_t tt = 0, hd = 0;
        int64_t nr = 0;
        uint64_t rb = 0;
        std::memcpy(&tt, mp + 8, 4);
        std::memcpy(&hd, mp + 12, 4);
        std::memcpy(&nr, mp + 16, 8);
        std::memcpy(&rb, mp + 24, 8);
        if (64 + static_cast<size_t>(nr) * rb > fsz) { ::munmap(m, fsz); ::close(fd); return false; }
        fd_ = fd;
        map_ = mp;
        fsize_ = fsz;
        type_ = tt;
        head_dim_ = static_cast<int>(hd);
        n_rows_ = nr;
        row_bytes_ = rb;
        data_ = mp + 64;
        ::madvise(map_, fsize_, MADV_RANDOM);
        start_warmup();
        return true;
    }

    // Stream-compress large Q8_0 PLE table (e.g. 21.8 GB) into cached 4-bit Q4_0 SJPL1 (11.5 GB)!
    static bool build_ple4_from_q8(int src_fd, uint64_t src_off, int64_t n_rows, int head_dim,
                                   const std::string& dst_path) {
        std::string tmp_path = dst_path + ".tmp";
        int out_fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out_fd < 0) return false;
        int nb = head_dim >> 5;
        size_t src_rb = static_cast<size_t>(nb) * 34;
        size_t dst_rb = static_cast<size_t>(nb) * 18;
        uint8_t hdr[64] = {};
        std::memcpy(hdr, "SJPL1\0\0\0", 8);
        uint32_t tt = GGML_Q4_0, hd = static_cast<uint32_t>(head_dim);
        uint64_t rb64 = dst_rb;
        std::memcpy(hdr + 8, &tt, 4);
        std::memcpy(hdr + 12, &hd, 4);
        std::memcpy(hdr + 16, &n_rows, 8);
        std::memcpy(hdr + 24, &rb64, 8);
        if (::write(out_fd, hdr, 64) != 64) { ::close(out_fd); ::unlink(tmp_path.c_str()); return false; }

        int n_threads = std::max(1, std::min(16, static_cast<int>(std::thread::hardware_concurrency())));
        constexpr int64_t CHUNK_ROWS = 262144; // ~35 MB read -> ~18 MB write
        std::vector<uint8_t> in_buf(static_cast<size_t>(CHUNK_ROWS) * src_rb);
        std::vector<uint8_t> out_buf(static_cast<size_t>(CHUNK_ROWS) * dst_rb);
        uint64_t written_drop = 0;

        for (int64_t r0 = 0; r0 < n_rows; r0 += CHUNK_ROWS) {
            int64_t nr = std::min(CHUNK_ROWS, n_rows - r0);
            size_t in_bytes = static_cast<size_t>(nr) * src_rb;
            size_t out_bytes = static_cast<size_t>(nr) * dst_rb;
            off_t rd_off = static_cast<off_t>(src_off + static_cast<uint64_t>(r0) * src_rb);
            size_t got = 0;
            while (got < in_bytes) {
                ssize_t n = ::pread(src_fd, in_buf.data() + got, in_bytes - got, rd_off + static_cast<off_t>(got));
                if (n <= 0) { ::close(out_fd); ::unlink(tmp_path.c_str()); return false; }
                got += static_cast<size_t>(n);
            }
            // Drop read cache on source 21.8 GB GGUF immediately as we stream!
            (void)::posix_fadvise(src_fd, rd_off, static_cast<off_t>(in_bytes), POSIX_FADV_DONTNEED);

            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (int ti = 0; ti < n_threads; ++ti) {
                int64_t beg = (nr * ti) / n_threads;
                int64_t end = (nr * (ti + 1)) / n_threads;
                pool.emplace_back([&, beg, end]() {
                    for (int64_t r = beg; r < end; ++r) {
                        const uint8_t* sp = in_buf.data() + static_cast<size_t>(r) * src_rb;
                        uint8_t* dp = out_buf.data() + static_cast<size_t>(r) * dst_rb;
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t* sb = sp + b * 34;
                            uint8_t* db = dp + b * 18;
                            uint16_t d8_bits; std::memcpy(&d8_bits, sb, 2);
                            float d8 = fp16_bits_to_f32_host(d8_bits);
                            const int8_t* qs = reinterpret_cast<const int8_t*>(sb + 2);
                            int max_q = 0;
                            for (int i = 0; i < 32; ++i) {
                                int v = static_cast<int>(qs[i]);
                                if (std::abs(v) > std::abs(max_q)) max_q = v;
                            }
                            float d4 = d8 * static_cast<float>(max_q) / -8.0f;
                            uint16_t d4_bits = f32_to_fp16_host(d4);
                            std::memcpy(db, &d4_bits, 2);
                            float id4 = (max_q != 0) ? (-8.0f / static_cast<float>(max_q)) : 0.0f;
                            for (int i = 0; i < 16; ++i) {
                                int q0 = static_cast<int>(static_cast<float>(qs[i]) * id4 + 8.5f);
                                int q1 = static_cast<int>(static_cast<float>(qs[i + 16]) * id4 + 8.5f);
                                q0 = std::max(0, std::min(15, q0));
                                q1 = std::max(0, std::min(15, q1));
                                db[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
                            }
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();

            size_t put = 0;
            while (put < out_bytes) {
                ssize_t n = ::write(out_fd, out_buf.data() + put, out_bytes - put);
                if (n <= 0) { ::close(out_fd); ::unlink(tmp_path.c_str()); return false; }
                put += static_cast<size_t>(n);
            }
            uint64_t cur_off = 64 + static_cast<uint64_t>(r0 + nr) * dst_rb;
            if (cur_off - written_drop >= (256ULL << 20)) {
                (void)::posix_fadvise(out_fd, static_cast<off_t>(written_drop),
                                      static_cast<off_t>(cur_off - written_drop), POSIX_FADV_DONTNEED);
                written_drop = cur_off;
            }
        }
        (void)::fdatasync(out_fd);
        (void)::posix_fadvise(out_fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(out_fd);
        if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return false;
        }
        return true;
    }

public:
    ~PleTableReader() { close(); }

    bool open(const std::string& gguf_path, const std::string& cache_dir = "") {
        close();
        if (gguf_path.empty()) return false;
        int fd = ::open(gguf_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        ::fstat(fd, &st);
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { ::close(fd); return false; }
        uint8_t* mp = static_cast<uint8_t*>(m);
        if (std::memcmp(mp, "GGUF", 4) != 0) { ::munmap(m, fsz); ::close(fd); return false; }

        size_t pos = 4;
        auto rpod = [&](auto& o) { std::memcpy(&o, mp + pos, sizeof(o)); pos += sizeof(o); };
        auto rstr = [&]() -> std::string {
            uint64_t n = 0; rpod(n);
            std::string s(reinterpret_cast<const char*>(mp + pos), n);
            pos += n;
            return s;
        };
        uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        rpod(ver); rpod(n_tensors); rpod(n_kv);
        uint64_t alignment = 32;

        std::function<void(uint32_t, const std::string&)> skip_kv = [&](uint32_t vt, const std::string& key) {
            static const size_t sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
            if (vt == 4 && key == "general.alignment") { uint32_t a; rpod(a); alignment = a; return; }
            if (vt < 13 && sz[vt] > 0) { pos += sz[vt]; }
            else if (vt == 8) { uint64_t n; rpod(n); pos += n; }
            else if (vt == 9) {
                uint32_t et; uint64_t cnt; rpod(et); rpod(cnt);
                if (et < 13 && sz[et] > 0) pos += cnt * sz[et];
                else if (et == 8) { for (uint64_t i = 0; i < cnt; ++i) { uint64_t n; rpod(n); pos += n; } }
                else { for (uint64_t i = 0; i < cnt; ++i) skip_kv(et, ""); }
            }
        };
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rstr(); uint32_t vt; rpod(vt); skip_kv(vt, k);
        }

        uint64_t found_off = 0;
        bool found = false;
        int hd = 128; int64_t nr = 0; uint32_t tt = 0;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string name = rstr();
            uint32_t nd = 0; rpod(nd);
            std::vector<uint64_t> dims(nd);
            for (uint32_t d = 0; d < nd; ++d) rpod(dims[d]);
            uint32_t ttype = 0; uint64_t off = 0; rpod(ttype); rpod(off);
            if (name == "per_layer_token_embd.weight") {
                found = true;
                hd = static_cast<int>(dims[0]);
                nr = (nd >= 2) ? static_cast<int64_t>(dims[1]) : 0;
                tt = ttype;
                found_off = off;
            }
        }
        if (!found) { ::munmap(m, fsz); ::close(fd); return false; }
        uint64_t data_base = ((pos + alignment - 1) / alignment) * alignment;
        uint64_t abs_off = data_base + found_off;
        size_t rb = ggml_type_nbytes(tt, hd);

        // Optional 4-bit PLE cache (21.8 GB Q8_0 -> 10.7 GB Q4_0):
        // STRIXJET_PLE_Q4=1 forces 4-bit, =0 forces full Q8_0, unset auto-enables on systems with < 96 GB RAM!
        bool allow_q4 = false;
        if (const char* q4_env = std::getenv("STRIXJET_PLE_Q4")) {
            allow_q4 = (std::atoi(q4_env) != 0);
        } else {
            long pages = ::sysconf(_SC_PHYS_PAGES);
            long ps = ::sysconf(_SC_PAGE_SIZE);
            uint64_t phys_bytes = (pages > 0 && ps > 0) ? (static_cast<uint64_t>(pages) * static_cast<uint64_t>(ps)) : 0;
            allow_q4 = (phys_bytes > 0 && phys_bytes < (96ULL << 30));
        }
        if (allow_q4 && !cache_dir.empty() && tt == GGML_Q8_0 && static_cast<uint64_t>(nr) * rb > (14ULL << 30)) {
            char hex[32];
            std::snprintf(hex, sizeof(hex), "%016llx",
                          static_cast<unsigned long long>(ple_fnv1a("SJPL1|" + gguf_path + "|" + std::to_string(fsz))));
            std::string ple4_path = cache_dir + "/" + hex + ".ple4";
            ::munmap(m, fsz);
            if (!std::filesystem::exists(ple4_path)) {
                std::fprintf(stderr, "[strixjet] JIT compressing 21.8 GB Q8_0 PLE table -> 4-bit %s ...\n", ple4_path.c_str());
                auto t0 = std::chrono::steady_clock::now();
                bool ok = build_ple4_from_q8(fd, abs_off, nr, hd, ple4_path);
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ok) {
                    std::fprintf(stderr, "[strixjet] 4-bit PLE cache built in %.2fs (11.5 GB)\n", secs);
                } else {
                    std::fprintf(stderr, "[strixjet] WARNING: 4-bit PLE build failed, falling back to raw GGUF mmap\n");
                }
            }
            ::close(fd);
            if (open_ple4_file(ple4_path)) {
                std::fprintf(stderr, "[strixjet] mmap 4-bit PLE table: %s (%.2f GB)\n",
                             ple4_path.c_str(), static_cast<double>(fsize_) / (1024.0 * 1024.0 * 1024.0));
                return true;
            }
            // Fallback to raw GGUF if ple4 failed
            fd = ::open(gguf_path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            m = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m == MAP_FAILED) { ::close(fd); return false; }
            mp = static_cast<uint8_t*>(m);
        }

        fd_ = fd;
        map_ = mp;
        fsize_ = fsz;
        head_dim_ = hd;
        n_rows_ = nr;
        type_ = tt;
        data_ = map_ + abs_off;
        row_bytes_ = rb;
        ::madvise(map_, fsize_, MADV_RANDOM);
        start_warmup();
        return true;
    }

    void close() {
        stop_warmup_.store(true, std::memory_order_relaxed);
        if (warmup_thread_.joinable()) warmup_thread_.join();
        if (map_) { ::munmap(map_, fsize_); map_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        data_ = nullptr;
        fsize_ = 0;
    }

    bool is_open() const { return data_ != nullptr; }

    // Dequantize one row of length head_dim_ (128) directly into BF16 output
    void lookup_row_bf16(int64_t row_id, uint16_t* dst) const {
        if (!data_ || row_id < 0 || row_id >= n_rows_) {
            std::memset(dst, 0, static_cast<size_t>(head_dim_) * 2);
            return;
        }
        const uint8_t* rp = data_ + static_cast<size_t>(row_id) * row_bytes_;
        if (type_ == GGML_Q4_0) {
            int nb = head_dim_ >> 5;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = rp + b * 18;
                uint16_t d_bits; std::memcpy(&d_bits, bp, 2);
                float d = fp16_bits_to_f32_host(d_bits);
                uint16_t* out = dst + b * 32;
                for (int i = 0; i < 16; ++i) {
                    uint8_t q = bp[2 + i];
                    out[i]      = f32_to_bf16_host(d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8));
                    out[i + 16] = f32_to_bf16_host(d * static_cast<float>(static_cast<int>(q >> 4) - 8));
                }
            }
        } else if (type_ == GGML_Q8_0) {
            int nb = head_dim_ >> 5;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = rp + b * 34;
                uint16_t d_bits; std::memcpy(&d_bits, bp, 2);
                float d = fp16_bits_to_f32_host(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                uint16_t* out = dst + b * 32;
                for (int i = 0; i < 32; ++i) out[i] = f32_to_bf16_host(d * static_cast<float>(qs[i]));
            }
        } else if (type_ == GGML_IQ4_NL) {
            static constexpr int8_t KVALS[16] = {
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
            };
            int nb = head_dim_ >> 5;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* bp = rp + b * 18;
                uint16_t d_bits; std::memcpy(&d_bits, bp, 2);
                float d = fp16_bits_to_f32_host(d_bits);
                const uint8_t* qs = bp + 2;
                uint16_t* out = dst + b * 32;
                for (int i = 0; i < 16; ++i) {
                    out[i]      = f32_to_bf16_host(d * static_cast<float>(KVALS[qs[i] & 0xF]));
                    out[i + 16] = f32_to_bf16_host(d * static_cast<float>(KVALS[qs[i] >> 4]));
                }
            }
        } else if (type_ == GGML_BF16) {
            std::memcpy(dst, rp, static_cast<size_t>(head_dim_) * 2);
        } else if (type_ == GGML_F16) {
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(rp);
            for (int i = 0; i < head_dim_; ++i) dst[i] = f32_to_bf16_host(fp16_bits_to_f32_host(sp[i]));
        } else if (type_ == GGML_F32) {
            const float* sp = reinterpret_cast<const float*>(rp);
            for (int i = 0; i < head_dim_; ++i) dst[i] = f32_to_bf16_host(sp[i]);
        }
    }
};

} // namespace strixjet
