#pragma once
// StrixJet Container Format (SJX1 / .strix)
// 4KB-aligned mmap binary archive with JSON header for cached GPU-ready weights.
//
// File layout:
//   [0..7]     magic: "SJX1\0\0\0\0" (8 bytes)
//   [8..15]    uint64_t header_json_len
//   [16..16+L) UTF-8 JSON object: { "config": {...}, "tensors": [ { "name", "dtype", "shape", "offset", "nbytes" }, ... ] }
//   [aligned 4096..] raw tensor payloads (each tensor starts at a 4096-byte boundary)
//
// Supported tensor dtypes:
//   "SJ4"  : StrixJet Direct-Lane Wave32 Hadamard 4-bit (N_pad/128, K_pad/16, 8, 32) uint32 + trailing N_pad float32 row scales
//   "BF16" : raw IEEE bfloat16 (uint16_t)
//   "F16"  : raw IEEE float16 (uint16_t)
//   "F32"  : raw IEEE float32 (float)

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace strixjet {

// ---- Minimal self-contained JSON value & parser (public RFC 8259) ----
struct JVal {
    enum Type { JNULL, JBOOL, JNUM, JSTR, JARR, JOBJ } type = JNULL;
    bool b = false;
    double num = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    bool is_obj() const { return type == JOBJ; }
    bool is_arr() const { return type == JARR; }
    bool is_str() const { return type == JSTR; }
    bool is_num() const { return type == JNUM; }
    bool is_bool() const { return type == JBOOL; }
    bool has(const std::string& k) const { return type == JOBJ && obj.count(k) > 0; }
    const JVal& operator[](const std::string& k) const {
        static const JVal null_v;
        if (type != JOBJ) return null_v;
        auto it = obj.find(k);
        return it == obj.end() ? null_v : it->second;
    }
    int64_t as_i64(int64_t def = 0) const { return type == JNUM ? static_cast<int64_t>(num) : def; }
    double as_f64(double def = 0.0) const { return type == JNUM ? num : def; }
    bool as_bool(bool def = false) const { return type == JBOOL ? b : def; }
    std::string as_str(const std::string& def = "") const { return type == JSTR ? s : def; }
};

class JParser {
    const char* p_;
    const char* end_;
    void ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }
    std::string parse_str() {
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("JSON: expected '\"'");
        ++p_;
        std::string out;
        while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= end_) break;
                switch (*p_) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 < end_) {
                            char hex[5] = {p_[1], p_[2], p_[3], p_[4], 0};
                            unsigned cp = static_cast<unsigned>(std::strtoul(hex, nullptr, 16));
                            p_ += 4;
                            if (cp < 0x80) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800) {
                                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(*p_); break;
                }
                ++p_;
            } else {
                out.push_back(*p_++);
            }
        }
        if (p_ < end_ && *p_ == '"') ++p_;
        return out;
    }
public:
    JParser(const char* s, size_t n) : p_(s), end_(s + n) {}
    JVal parse() {
        ws();
        if (p_ >= end_) return JVal{};
        char c = *p_;
        if (c == '{') {
            ++p_;
            JVal v; v.type = JVal::JOBJ;
            ws();
            if (p_ < end_ && *p_ == '}') { ++p_; return v; }
            while (p_ < end_) {
                ws();
                std::string k = parse_str();
                ws();
                if (p_ < end_ && *p_ == ':') ++p_;
                v.obj.emplace(std::move(k), parse());
                ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == '}') { ++p_; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            JVal v; v.type = JVal::JARR;
            ws();
            if (p_ < end_ && *p_ == ']') { ++p_; return v; }
            while (p_ < end_) {
                v.arr.push_back(parse());
                ws();
                if (p_ < end_ && *p_ == ',') { ++p_; continue; }
                if (p_ < end_ && *p_ == ']') { ++p_; break; }
                break;
            }
            return v;
        }
        if (c == '"') {
            JVal v; v.type = JVal::JSTR; v.s = parse_str(); return v;
        }
        if (c == 't' && p_ + 4 <= end_ && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; JVal v; v.type = JVal::JBOOL; v.b = true; return v;
        }
        if (c == 'f' && p_ + 5 <= end_ && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; JVal v; v.type = JVal::JBOOL; v.b = false; return v;
        }
        if (c == 'n' && p_ + 4 <= end_ && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; return JVal{};
        }
        char* eptr = nullptr;
        double d = std::strtod(p_, &eptr);
        if (eptr == p_) throw std::runtime_error("JSON: invalid token");
        p_ = eptr;
        JVal v; v.type = JVal::JNUM; v.num = d; return v;
    }
};

inline JVal json_parse(const std::string& s) {
    JParser p(s.data(), s.size());
    return p.parse();
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// ---- Unified Open Transformer Model Configuration ----
struct ModelConfig {
    std::string arch = "llama";         // "llama", "qwen2", "qwen3", "qwen3_5", "qwen4exp", "muse-glimmer"
    int n_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 500000.0f;
    int rope_dim = 0;                   // 0 => head_dim
    bool rope_interleaved = false;      // false = NeoX split-half (default), true = adjacent pairs
    bool rms_norm_add_one = false;      // true for Gemma / Qwen3.5 (w + 1)
    bool has_attn_gate = false;         // true for Muse-Glimmer & Qwen3.5/Qwen4 (sigmoid output gate)
    bool attn_gate_in_q = false;        // true when q_proj packs [Q, G] interleaved per head (Qwen3.5/Qwen4)
    bool has_post_norms = false;        // true for Muse-Glimmer / Gemma2 (post_attention_norm + post_ffw_norm)
    bool has_qk_norm = false;           // true for Qwen3 / Qwen3.5 / Qwen4 / Muse-Glimmer
    bool has_qkv_bias = false;          // true for Qwen2 / Qwen2.5
    bool tie_word_embeddings = false;
    float logit_scale = 1.0f;           // Muse-Glimmer final logit scale before softcap
    float logit_softcap = 0.0f;         // >0 => softcap * tanh(x / softcap)
    int sliding_window = 0;             // >0 => sliding window for layers with sw_pattern[l]==1
    std::vector<int> sw_pattern;        // per-layer 1=sliding, 0=full
    std::vector<int> layer_is_linear;   // per-layer 1=Gated DeltaNet, 0=Full GQA
    // Gated DeltaNet params (for Qwen3.5 / Qwen4 hybrid models)
    int dn_k_heads = 0;
    int dn_v_heads = 0;
    int dn_head_dim = 128;
    int dn_conv_k = 4;
    bool dn_a_precomputed = false;      // true when dn_A_log already stores -exp(A_log) (GGUF qwen4exp)
    bool dn_gate_sigmoid = false;       // true for Qwen4 (sigmoid gate), false for Qwen3.5 (SiLU gate)
    // Sparse MoE + Shared Expert + Hyper-Connections + QSA + PLE + MTP (Qwen4 / Qwen3.8-Flash-Next)
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
    int hc_count = 1;
    int hc_lowrank = 0;
    int indexer_n_heads = 0;
    int indexer_head_dim = 0;
    int indexer_top_k = 0;
    int indexer_compress_ratio = 0;
    int ple_layer = -1;
    int ple_ngram_size = 0;
    int ple_heads_per_ngram = 0;
    int ple_head_dim = 0;
    int ple_conv_kernel = 0;
    int ple_eos_id = -1;
    int ple_image_id = -1;
    std::string ple_source_path;
    std::vector<uint64_t> ple_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;
    bool has_mtp = false;
    // Tokenizer / special IDs
    int bos_id = -1;
    std::vector<int> eos_ids;

    std::string to_json() const {
        std::ostringstream o;
        o << "{"
          << "\"arch\":" << json_escape(arch)
          << ",\"n_layers\":" << n_layers
          << ",\"hidden_size\":" << hidden_size
          << ",\"intermediate_size\":" << intermediate_size
          << ",\"n_heads\":" << n_heads
          << ",\"n_kv_heads\":" << n_kv_heads
          << ",\"head_dim\":" << head_dim
          << ",\"vocab_size\":" << vocab_size
          << ",\"rms_norm_eps\":" << rms_norm_eps
          << ",\"rope_theta\":" << rope_theta
          << ",\"rope_dim\":" << rope_dim
          << ",\"rope_interleaved\":" << (rope_interleaved ? "true" : "false")
          << ",\"rms_norm_add_one\":" << (rms_norm_add_one ? "true" : "false")
          << ",\"has_attn_gate\":" << (has_attn_gate ? "true" : "false")
          << ",\"attn_gate_in_q\":" << (attn_gate_in_q ? "true" : "false")
          << ",\"has_post_norms\":" << (has_post_norms ? "true" : "false")
          << ",\"has_qk_norm\":" << (has_qk_norm ? "true" : "false")
          << ",\"has_qkv_bias\":" << (has_qkv_bias ? "true" : "false")
          << ",\"tie_word_embeddings\":" << (tie_word_embeddings ? "true" : "false")
          << ",\"logit_scale\":" << logit_scale
          << ",\"logit_softcap\":" << logit_softcap
          << ",\"sliding_window\":" << sliding_window
          << ",\"dn_k_heads\":" << dn_k_heads
          << ",\"dn_v_heads\":" << dn_v_heads
          << ",\"dn_head_dim\":" << dn_head_dim
          << ",\"dn_conv_k\":" << dn_conv_k
          << ",\"dn_a_precomputed\":" << (dn_a_precomputed ? "true" : "false")
          << ",\"dn_gate_sigmoid\":" << (dn_gate_sigmoid ? "true" : "false")
          << ",\"num_experts\":" << num_experts
          << ",\"num_experts_per_tok\":" << num_experts_per_tok
          << ",\"moe_intermediate_size\":" << moe_intermediate_size
          << ",\"shared_expert_intermediate_size\":" << shared_expert_intermediate_size
          << ",\"hc_count\":" << hc_count
          << ",\"hc_lowrank\":" << hc_lowrank
          << ",\"indexer_n_heads\":" << indexer_n_heads
          << ",\"indexer_head_dim\":" << indexer_head_dim
          << ",\"indexer_top_k\":" << indexer_top_k
          << ",\"indexer_compress_ratio\":" << indexer_compress_ratio
          << ",\"ple_layer\":" << ple_layer
          << ",\"ple_ngram_size\":" << ple_ngram_size
          << ",\"ple_heads_per_ngram\":" << ple_heads_per_ngram
          << ",\"ple_head_dim\":" << ple_head_dim
          << ",\"ple_conv_kernel\":" << ple_conv_kernel
          << ",\"ple_eos_id\":" << ple_eos_id
          << ",\"ple_image_id\":" << ple_image_id
          << ",\"ple_source_path\":" << json_escape(ple_source_path)
          << ",\"has_mtp\":" << (has_mtp ? "true" : "false")
          << ",\"bos_id\":" << bos_id
          << ",\"ple_multipliers\":[";
        for (size_t i = 0; i < ple_multipliers.size(); ++i) {
            if (i) o << ",";
            o << json_escape(std::to_string(ple_multipliers[i]));
        }
        o << "],\"ple_head_offsets\":[";
        for (size_t i = 0; i < ple_head_offsets.size(); ++i) {
            if (i) o << ",";
            o << ple_head_offsets[i];
        }
        o << "],\"ple_head_vocab_sizes\":[";
        for (size_t i = 0; i < ple_head_vocab_sizes.size(); ++i) {
            if (i) o << ",";
            o << ple_head_vocab_sizes[i];
        }
        o << "],\"sw_pattern\":[";
        for (size_t i = 0; i < sw_pattern.size(); ++i) {
            if (i) o << ",";
            o << sw_pattern[i];
        }
        o << "],\"layer_is_linear\":[";
        for (size_t i = 0; i < layer_is_linear.size(); ++i) {
            if (i) o << ",";
            o << layer_is_linear[i];
        }
        o << "],\"eos_ids\":[";
        for (size_t i = 0; i < eos_ids.size(); ++i) {
            if (i) o << ",";
            o << eos_ids[i];
        }
        o << "]}";
        return o.str();
    }

    static ModelConfig from_json(const JVal& j) {
        ModelConfig c;
        c.arch = j["arch"].as_str("llama");
        c.n_layers = static_cast<int>(j["n_layers"].as_i64(0));
        c.hidden_size = static_cast<int>(j["hidden_size"].as_i64(0));
        c.intermediate_size = static_cast<int>(j["intermediate_size"].as_i64(0));
        c.n_heads = static_cast<int>(j["n_heads"].as_i64(0));
        c.n_kv_heads = static_cast<int>(j["n_kv_heads"].as_i64(0));
        c.head_dim = static_cast<int>(j["head_dim"].as_i64(0));
        c.vocab_size = static_cast<int>(j["vocab_size"].as_i64(0));
        c.rms_norm_eps = static_cast<float>(j["rms_norm_eps"].as_f64(1e-6));
        c.rope_theta = static_cast<float>(j["rope_theta"].as_f64(500000.0));
        c.rope_dim = static_cast<int>(j["rope_dim"].as_i64(0));
        c.rope_interleaved = j["rope_interleaved"].as_bool(false);
        c.rms_norm_add_one = j["rms_norm_add_one"].as_bool(false);
        c.has_attn_gate = j["has_attn_gate"].as_bool(false);
        c.attn_gate_in_q = j["attn_gate_in_q"].as_bool(false);
        c.has_post_norms = j["has_post_norms"].as_bool(false);
        c.has_qk_norm = j["has_qk_norm"].as_bool(false);
        c.has_qkv_bias = j["has_qkv_bias"].as_bool(false);
        c.tie_word_embeddings = j["tie_word_embeddings"].as_bool(false);
        c.logit_scale = static_cast<float>(j["logit_scale"].as_f64(1.0));
        c.logit_softcap = static_cast<float>(j["logit_softcap"].as_f64(0.0));
        c.sliding_window = static_cast<int>(j["sliding_window"].as_i64(0));
        c.dn_k_heads = static_cast<int>(j["dn_k_heads"].as_i64(0));
        c.dn_v_heads = static_cast<int>(j["dn_v_heads"].as_i64(0));
        c.dn_head_dim = static_cast<int>(j["dn_head_dim"].as_i64(128));
        c.dn_conv_k = static_cast<int>(j["dn_conv_k"].as_i64(4));
        c.dn_a_precomputed = j["dn_a_precomputed"].as_bool(false);
        c.dn_gate_sigmoid = j["dn_gate_sigmoid"].as_bool(false);
        c.num_experts = static_cast<int>(j["num_experts"].as_i64(0));
        c.num_experts_per_tok = static_cast<int>(j["num_experts_per_tok"].as_i64(0));
        c.moe_intermediate_size = static_cast<int>(j["moe_intermediate_size"].as_i64(0));
        c.shared_expert_intermediate_size = static_cast<int>(j["shared_expert_intermediate_size"].as_i64(0));
        c.hc_count = static_cast<int>(j["hc_count"].as_i64(1));
        c.hc_lowrank = static_cast<int>(j["hc_lowrank"].as_i64(0));
        c.indexer_n_heads = static_cast<int>(j["indexer_n_heads"].as_i64(0));
        c.indexer_head_dim = static_cast<int>(j["indexer_head_dim"].as_i64(0));
        c.indexer_top_k = static_cast<int>(j["indexer_top_k"].as_i64(0));
        c.indexer_compress_ratio = static_cast<int>(j["indexer_compress_ratio"].as_i64(0));
        c.ple_layer = static_cast<int>(j["ple_layer"].as_i64(-1));
        c.ple_ngram_size = static_cast<int>(j["ple_ngram_size"].as_i64(0));
        c.ple_heads_per_ngram = static_cast<int>(j["ple_heads_per_ngram"].as_i64(0));
        c.ple_head_dim = static_cast<int>(j["ple_head_dim"].as_i64(0));
        c.ple_conv_kernel = static_cast<int>(j["ple_conv_kernel"].as_i64(0));
        c.ple_eos_id = static_cast<int>(j["ple_eos_id"].as_i64(-1));
        c.ple_image_id = static_cast<int>(j["ple_image_id"].as_i64(-1));
        c.ple_source_path = j["ple_source_path"].as_str("");
        c.has_mtp = j["has_mtp"].as_bool(false);
        c.bos_id = static_cast<int>(j["bos_id"].as_i64(-1));
        for (const auto& x : j["ple_multipliers"].arr) {
            c.ple_multipliers.push_back(x.is_str() ? std::stoull(x.as_str("0")) : static_cast<uint64_t>(x.as_i64(0)));
        }
        for (const auto& x : j["ple_head_offsets"].arr) c.ple_head_offsets.push_back(x.as_i64(0));
        for (const auto& x : j["ple_head_vocab_sizes"].arr) c.ple_head_vocab_sizes.push_back(x.as_i64(0));
        for (const auto& x : j["sw_pattern"].arr) c.sw_pattern.push_back(static_cast<int>(x.as_i64(0)));
        for (const auto& x : j["layer_is_linear"].arr) c.layer_is_linear.push_back(static_cast<int>(x.as_i64(0)));
        for (const auto& x : j["eos_ids"].arr) c.eos_ids.push_back(static_cast<int>(x.as_i64(0)));
        if (c.rope_dim <= 0) c.rope_dim = c.head_dim;
        return c;
    }
};

struct StrixTensorEntry {
    std::string name;
    std::string dtype; // "SJ4", "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

// ---- SJX1 File Writer (streaming, low host RAM) ----
class StrixWriter {
    std::string path_;
    std::string tmp_path_;
    FILE* fp_ = nullptr;
    uint64_t data_pos_ = 0;
    uint64_t dropped_pos_ = 0;
    ModelConfig cfg_;
    std::vector<StrixTensorEntry> entries_;
    // We write data starting at a generous reserved header space (2 MB), then seek back to write exact header!
    static constexpr uint64_t HEADER_RESERVE = 4ULL * 1024 * 1024;
    static constexpr uint64_t ALIGN = 4096;

    static uint64_t align_up(uint64_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); }

public:
    StrixWriter(const std::string& path, const ModelConfig& cfg)
        : path_(path), tmp_path_(path + ".tmp"), cfg_(cfg) {
        fp_ = std::fopen(tmp_path_.c_str(), "wb");
        if (!fp_) throw std::runtime_error("StrixWriter: cannot open " + tmp_path_);
        std::vector<uint8_t> zeros(HEADER_RESERVE, 0);
        if (std::fwrite(zeros.data(), 1, zeros.size(), fp_) != zeros.size()) {
            throw std::runtime_error("StrixWriter: failed reserving header");
        }
        data_pos_ = HEADER_RESERVE;
    }

    ~StrixWriter() {
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
    }

    void add_tensor(const std::string& name, const std::string& dtype,
                    const std::vector<int64_t>& shape, const void* data, size_t nbytes) {
        uint64_t aligned = align_up(data_pos_);
        if (aligned > data_pos_) {
            static const uint8_t pad[ALIGN] = {};
            std::fwrite(pad, 1, aligned - data_pos_, fp_);
            data_pos_ = aligned;
        }
        if (nbytes > 0) {
            if (std::fwrite(data, 1, nbytes, fp_) != nbytes) {
                throw std::runtime_error("StrixWriter: write failed for " + name);
            }
        }
        entries_.push_back({name, dtype, shape, data_pos_, static_cast<uint64_t>(nbytes)});
        data_pos_ += nbytes;
        if (data_pos_ - dropped_pos_ >= (256ULL << 20)) {
            std::fflush(fp_);
            (void)::posix_fadvise(fileno(fp_), static_cast<off_t>(dropped_pos_),
                                  static_cast<off_t>(data_pos_ - dropped_pos_), POSIX_FADV_DONTNEED);
            dropped_pos_ = data_pos_;
        }
    }

    void finish() {
        std::ostringstream o;
        o << "{\"format\":\"SJX1\",\"config\":" << cfg_.to_json() << ",\"tensors\":[";
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (i) o << ",";
            o << "{\"name\":" << json_escape(e.name)
              << ",\"dtype\":" << json_escape(e.dtype)
              << ",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) {
                if (d) o << ",";
                o << e.shape[d];
            }
            o << "],\"offset\":" << e.offset
              << ",\"nbytes\":" << e.nbytes << "}";
        }
        o << "]}";
        std::string hdr = o.str();
        if (16 + hdr.size() > HEADER_RESERVE) {
            throw std::runtime_error("StrixWriter: JSON header exceeds 2MB reserve");
        }
        std::fseek(fp_, 0, SEEK_SET);
        const char magic[8] = {'S', 'J', 'X', '1', 0, 0, 0, 0};
        uint64_t hlen = hdr.size();
        std::fwrite(magic, 1, 8, fp_);
        std::fwrite(&hlen, 1, 8, fp_);
        std::fwrite(hdr.data(), 1, hdr.size(), fp_);
        std::fflush(fp_);
        (void)::fdatasync(fileno(fp_));
        (void)::posix_fadvise(fileno(fp_), 0, 0, POSIX_FADV_DONTNEED);
        std::fclose(fp_);
        fp_ = nullptr;
        if (std::rename(tmp_path_.c_str(), path_.c_str()) != 0) {
            throw std::runtime_error("StrixWriter: rename failed to " + path_);
        }
    }
};

// ---- SJX1 Mmap Zero-Copy Reader ----
class StrixFile {
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t fsize_ = 0;
public:
    ModelConfig config;
    std::unordered_map<std::string, StrixTensorEntry> tensors;

    StrixFile() = default;
    ~StrixFile() { close(); }
    StrixFile(const StrixFile&) = delete;
    StrixFile& operator=(const StrixFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("StrixFile: cannot open " + path);
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
        struct stat st {};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("StrixFile: fstat failed");
        fsize_ = static_cast<size_t>(st.st_size);
        if (fsize_ < 16) throw std::runtime_error("StrixFile: file too small");
        void* p = ::mmap(nullptr, fsize_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) throw std::runtime_error("StrixFile: mmap failed");
        map_ = static_cast<uint8_t*>(p);

        if (std::memcmp(map_, "SJX1\0\0\0\0", 8) != 0) {
            throw std::runtime_error("StrixFile: invalid magic (expected SJX1)");
        }
        uint64_t hlen = 0;
        std::memcpy(&hlen, map_ + 8, 8);
        if (16 + hlen > fsize_) throw std::runtime_error("StrixFile: truncated header");
        std::string hdr(reinterpret_cast<const char*>(map_ + 16), hlen);
        JVal root = json_parse(hdr);
        config = ModelConfig::from_json(root["config"]);
        for (const auto& tj : root["tensors"].arr) {
            StrixTensorEntry e;
            e.name = tj["name"].as_str();
            e.dtype = tj["dtype"].as_str();
            for (const auto& d : tj["shape"].arr) e.shape.push_back(d.as_i64());
            e.offset = static_cast<uint64_t>(tj["offset"].as_i64());
            e.nbytes = static_cast<uint64_t>(tj["nbytes"].as_i64());
            tensors.emplace(e.name, std::move(e));
        }
    }

    void close() {
        if (map_) {
            (void)::madvise(map_, fsize_, MADV_DONTNEED);
            ::munmap(map_, fsize_);
            map_ = nullptr;
        }
        if (fd_ >= 0) {
            // Drop page cache after uploading to GPU so large mmap tables (e.g. PLE) stay RAM-resident
            (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd_);
            fd_ = -1;
        }
        fsize_ = 0;
        tensors.clear();
    }

    bool has(const std::string& name) const { return tensors.count(name) > 0; }
    const StrixTensorEntry& meta(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("StrixFile: missing tensor " + name);
        return it->second;
    }
    const uint8_t* data(const std::string& name) const {
        const auto& e = meta(name);
        return map_ + e.offset;
    }
};

// Helper: pad dimension up to multiple of 128 for SJ4 Wave32 Hadamard blocks
inline int64_t sj4_pad128(int64_t x) { return ((x + 127) / 128) * 128; }

// Total bytes for an SJ4 tensor of logical shape (N, K):
//   packed uint32: (N_pad / 128) * (K_pad / 16) * 8 * 32 * 4 = (N_pad * K_pad) / 2 bytes
//   scales float32: N_pad * 4 bytes (appended directly after packed uint32s)
inline size_t sj4_packed_bytes(int64_t N, int64_t K) {
    return static_cast<size_t>(sj4_pad128(N)) * static_cast<size_t>(sj4_pad128(K)) / 2;
}
inline size_t sj4_total_bytes(int64_t N, int64_t K) {
    return sj4_packed_bytes(N, K) + static_cast<size_t>(sj4_pad128(N)) * sizeof(float);
}

} // namespace strixjet
