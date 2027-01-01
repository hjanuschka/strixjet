// StrixJet Unified HIP Engine + First-Launch GPU JIT Packer
// Supports:
//   - Qwen4-35B-A3B & Qwen3.8-Flash-Next (qwen4exp: 256/512-expert MoE + Shared Expert + 4-stream HC
//     + Gated DeltaNet + QSA Sparse Attention + PLE N-gram mmap + Built-in MTP Speculative Drafter)
//   - Standard HuggingFace SafeTensors directories (Llama, Qwen2/2.5, Qwen3, Qwen3.5 Hybrid DeltaNet, Seed-Coder, Mistral)
//   - Standard GGML GGUF v2/v3 single & multi-shard files (Q8_0, Q4_K, Q5_K, Q6_K, Q4_0, IQ4_NL, IQ4_XS, BF16, F16, F32)
//   - Open StrixJet SJX1 (.strix) cached checkpoints (4KB-aligned zero-copy mmap, SJ4 Wave32 Hadamard 4-bit)
//
// Native GGUF and SafeTensors inference on RDNA3/3.5 (gfx1151) Wave32 GPUs.

#include "strix_format.hpp"
#include "safetensors_reader.hpp"
#include "gguf_reader.hpp"
#include "kernels.hip"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define HIP_CHECK(call)                                                                           \
    do {                                                                                          \
        hipError_t err__ = (call);                                                                \
        if (err__ != hipSuccess) {                                                                \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": " + hipGetErrorString(err__)); \
        }                                                                                         \
    } while (0)

namespace strixjet {

struct Sj4Weight {
    uint32_t* packed = nullptr;   // (N_pad/128, K_pad/16, 8, 32) u32 on GPU
    float*    scales = nullptr;   // (N_pad,) f32 on GPU (points right after packed in same alloc)
    uint16_t* bias   = nullptr;   // optional (N,) bf16 on GPU
    int N = 0, K = 0;
    int N_pad = 0, K_pad = 0;
};

struct Sj4MoeWeight {
    uint32_t* packed = nullptr;   // (E, N_pad/128, K_pad/16, 8, 32) u32 on GPU
    float*    scales = nullptr;   // (E, N_pad) f32 on GPU
    int E = 0, N = 0, K = 0;
};

struct HcWeights {
    uint16_t* norm = nullptr;     // (HC * H,) bf16
    Sj4Weight down;               // (hc_lr, HC * H) SJ4
    uint16_t* inject = nullptr;   // optional (HC, HC * H) bf16
    Sj4Weight up;                 // (HC * H, hc_lr) SJ4
};

struct LayerWeights {
    bool is_linear = false;
    int sliding_window = 0;

    // Standard norms (non-HC models)
    uint16_t* attn_norm = nullptr;      // (H,) bf16
    uint16_t* post_attn_norm = nullptr; // optional (H,) bf16
    uint16_t* ffn_norm = nullptr;       // (H,) bf16
    uint16_t* post_ffn_norm = nullptr;  // optional (H,) bf16

    // Hyper-Connections (qwen4exp)
    HcWeights hc_attn, hc_ffn;

    // PLE Per-Layer N-gram (qwen4exp, active on ple_layer)
    bool has_ple = false;
    Sj4Weight ple_key, ple_value;
    uint16_t* ple_norm_key = nullptr;
    uint16_t* ple_norm_query = nullptr;
    uint16_t* ple_norm_conv = nullptr;
    uint16_t* ple_conv_w = nullptr;     // (HC * H, 4) bf16

    // Full GQA / QSA attention
    Sj4Weight q_proj, k_proj, v_proj, o_proj;
    Sj4Weight attn_gate;                // optional separate gate (Muse-Glimmer)
    uint16_t* q_norm = nullptr;         // optional (D,) bf16
    uint16_t* k_norm = nullptr;         // optional (D,) bf16
    // QSA Indexer (qwen4exp full layers)
    uint16_t* idx_q_proj = nullptr;     // (idx_n_heads * idx_dim, H) bf16
    uint16_t* idx_k_proj = nullptr;     // (idx_dim, H) bf16
    uint16_t* idx_q_norm = nullptr;     // (idx_dim,) bf16
    uint16_t* idx_k_norm = nullptr;     // (idx_dim,) bf16

    // Gated DeltaNet linear attention (Qwen3.5 & Qwen4)
    Sj4Weight dn_qkv, dn_z, dn_qkv_z, dn_out;
    uint16_t* dn_conv_w = nullptr;      // (C, 4) bf16
    uint16_t* dn_in_a = nullptr;        // (n_v_heads, H) bf16
    uint16_t* dn_in_b = nullptr;        // (n_v_heads, H) bf16
    uint16_t* dn_beta_alpha = nullptr;  // optional merged (2 * n_v_heads, H) bf16 (qwen4exp)
    float*    dn_A_log = nullptr;       // (n_v_heads,) f32
    uint16_t* dn_dt_bias = nullptr;     // (n_v_heads,) bf16
    float*    dn_norm_w = nullptr;      // (dn_head_dim,) f32

    // Dense SwiGLU MLP (non-MoE)
    Sj4Weight gate_proj, up_proj, down_proj;

    // Sparse MoE + Shared Expert (qwen4exp)
    bool is_moe = false;
    float* moe_gate_inp = nullptr;      // (E, H) f32 (for prefill)
    uint16_t* moe_gate_inp_bf16 = nullptr; // (E, H) bf16 (2x faster decode router!)
    Sj4MoeWeight moe_gate, moe_up, moe_down;
    float* sh_gate_inp = nullptr;       // (H,) f32
    Sj4Weight sh_gate, sh_up, sh_down;

    int full_idx = -1;
    int lin_idx = -1;
};

struct MtpWeights {
    bool present = false;
    uint16_t* eh_proj = nullptr;        // (H, 2 * H) BF16 (kept unquantized: identity right-half is an FWHT128 eigenmatrix)
    uint16_t* enorm = nullptr;          // (H,) bf16
    uint16_t* hnorm = nullptr;          // (HC * H,) bf16
    HcWeights hc_head;
    LayerWeights block;
};

// Vectorized BF16 GEMV for tiny projections like DeltaNet in_proj_a / in_proj_b / beta_alpha / QSA indexer
__global__ void k_tiny_bf16_matvec(
    const uint16_t* __restrict__ x,  // (T, K)
    const uint16_t* __restrict__ w,  // (N, K)
    uint16_t* __restrict__ y,        // (T, N)
    int T, int N, int K)
{
    int n = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<int64_t>(t) * K);
    const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<int64_t>(n) * K);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int k = tid; k < k4; k += 128) {
        uint2 xv = xr[k], wv = wr[k];
        acc = fmaf(bf16_to_f32(xv.x & 0xFFFFu), bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(xv.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
        acc = fmaf(bf16_to_f32(xv.y & 0xFFFFu), bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(xv.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
    }
    acc = warp_sum32(acc);
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        y[static_cast<int64_t>(t) * N + n] = f32_to_bf16(sm[0] + sm[1] + sm[2] + sm[3]);
    }
}

// ============================================================================
// First-Launch GPU JIT Packer (GGUF or SafeTensors -> Open .strix SJX1 Cache)
// ============================================================================
class GpuJitPacker {
    hipStream_t stream_ = nullptr;
    uint8_t* d_raw_ = nullptr;
    size_t d_raw_cap_ = 0;
    float* d_f32_ = nullptr;
    size_t d_f32_cap_ = 0;
    uint8_t* d_sj4_ = nullptr;
    size_t d_sj4_cap_ = 0;
    std::vector<uint8_t> h_out_;

    void ensure_raw(size_t n) {
        if (n > d_raw_cap_) {
            if (d_raw_) HIP_CHECK(hipFree(d_raw_));
            HIP_CHECK(hipMalloc(&d_raw_, n));
            d_raw_cap_ = n;
        }
    }
    void ensure_f32(size_t n_elems) {
        size_t bytes = n_elems * sizeof(float);
        if (bytes > d_f32_cap_) {
            if (d_f32_) HIP_CHECK(hipFree(d_f32_));
            HIP_CHECK(hipMalloc(&d_f32_, bytes));
            d_f32_cap_ = bytes;
        }
    }
    void ensure_sj4(size_t bytes) {
        if (bytes > d_sj4_cap_) {
            if (d_sj4_) HIP_CHECK(hipFree(d_sj4_));
            HIP_CHECK(hipMalloc(&d_sj4_, bytes));
            d_sj4_cap_ = bytes;
        }
    }

    // Core GPU 2D-FWHT128 -> SJ4 packer operating on d_f32_ of shape (N_pad, K_pad)
    void run_sj4_pack_on_df32(int64_t N, int64_t K) {
        int N_pad = static_cast<int>(sj4_pad128(N));
        int K_pad = static_cast<int>(sj4_pad128(K));
        size_t p_bytes = sj4_packed_bytes(N, K);
        size_t t_bytes = sj4_total_bytes(N, K);
        ensure_sj4(t_bytes);

        uint32_t* d_packed = reinterpret_cast<uint32_t*>(d_sj4_);
        float* d_scales = reinterpret_cast<float*>(d_sj4_ + p_bytes);

        hipLaunchKernelGGL(k_sj4_pack_fwht_k, dim3(N_pad, K_pad / 128), dim3(32), 0, stream_, d_f32_, N_pad, K_pad);
        hipLaunchKernelGGL(k_sj4_pack_fwht_n, dim3(N_pad / 128, K_pad / 32), dim3(256), 0, stream_, d_f32_, N_pad, K_pad);
        hipLaunchKernelGGL(k_sj4_pack_row_scales, dim3(N_pad), dim3(256), 0, stream_, d_f32_, d_scales, N_pad, K_pad);
        hipLaunchKernelGGL(k_sj4_pack_nibbles, dim3(N_pad / 128, K_pad / 16), dim3(256), 0, stream_,
                           d_f32_, d_scales, d_packed, N_pad, K_pad);
    }

    void finish_sj4_from_df32(StrixWriter& wr, const std::string& dst_name, int64_t N, int64_t K) {
        size_t t_bytes = sj4_total_bytes(N, K);
        run_sj4_pack_on_df32(N, K);
        h_out_.resize(t_bytes);
        HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_sj4_, t_bytes, hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(dst_name, "SJ4", {N, K}, h_out_.data(), t_bytes);
    }

public:
    GpuJitPacker() { HIP_CHECK(hipStreamCreate(&stream_)); }
    ~GpuJitPacker() {
        if (d_raw_) (void)hipFree(d_raw_);
        if (d_f32_) (void)hipFree(d_f32_);
        if (d_sj4_) (void)hipFree(d_sj4_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    void pack_st_matrix(StrixWriter& wr, const std::string& dst_name, const SafeTensorRef& ref) {
        int64_t N = ref.shape[0];
        int64_t K = ref.shape[1];
        int N_pad = static_cast<int>(sj4_pad128(N));
        int K_pad = static_cast<int>(sj4_pad128(K));
        int dtype_id = (ref.dtype == "F32") ? 0 : (ref.dtype == "F16" ? 1 : 2);

        ensure_raw(ref.nbytes);
        ensure_f32(static_cast<size_t>(N_pad) * K_pad);
        HIP_CHECK(hipMemcpyAsync(d_raw_, ref.ptr, ref.nbytes, hipMemcpyHostToDevice, stream_));
        int64_t tot = static_cast<int64_t>(N_pad) * K_pad;
        hipLaunchKernelGGL(k_copy_pad_to_f32, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                           d_raw_, d_f32_, static_cast<int>(N), static_cast<int>(K), N_pad, K_pad, dtype_id);
        finish_sj4_from_df32(wr, dst_name, N, K);
    }

    void pack_st_bf16(StrixWriter& wr, const std::string& dst_name, const SafeTensorRef& ref) {
        if (ref.dtype == "BF16") {
            wr.add_tensor(dst_name, "BF16", ref.shape, ref.ptr, ref.nbytes);
            return;
        }
        int64_t tot = 1;
        for (int64_t d : ref.shape) tot *= d;
        int dtype_id = (ref.dtype == "F32") ? 0 : 1;
        ensure_raw(ref.nbytes);
        ensure_sj4(static_cast<size_t>(tot) * 2);
        HIP_CHECK(hipMemcpyAsync(d_raw_, ref.ptr, ref.nbytes, hipMemcpyHostToDevice, stream_));
        hipLaunchKernelGGL(k_cast_to_bf16, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                           d_raw_, reinterpret_cast<uint16_t*>(d_sj4_), tot, dtype_id);
        h_out_.resize(static_cast<size_t>(tot) * 2);
        HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_sj4_, h_out_.size(), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(dst_name, "BF16", ref.shape, h_out_.data(), h_out_.size());
    }

    void pack_st_f32(StrixWriter& wr, const std::string& dst_name, const SafeTensorRef& ref) {
        if (ref.dtype == "F32") {
            wr.add_tensor(dst_name, "F32", ref.shape, ref.ptr, ref.nbytes);
            return;
        }
        int64_t tot = 1;
        for (int64_t d : ref.shape) tot *= d;
        int dtype_id = (ref.dtype == "F16") ? 1 : 2;
        ensure_raw(ref.nbytes);
        ensure_f32(static_cast<size_t>(tot));
        HIP_CHECK(hipMemcpyAsync(d_raw_, ref.ptr, ref.nbytes, hipMemcpyHostToDevice, stream_));
        hipLaunchKernelGGL(k_copy_pad_to_f32, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                           d_raw_, d_f32_, 1, static_cast<int>(tot), 1, static_cast<int>(tot), dtype_id);
        h_out_.resize(static_cast<size_t>(tot) * 4);
        HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_f32_, h_out_.size(), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(dst_name, "F32", ref.shape, h_out_.data(), h_out_.size());
    }

    void dequant_gguf_slice_to_df32(const uint8_t* ptr, size_t nbytes, uint32_t type, int N, int K, int N_pad, int K_pad) {
        ensure_raw(nbytes);
        ensure_f32(static_cast<size_t>(N_pad) * K_pad);
        HIP_CHECK(hipMemcpyAsync(d_raw_, ptr, nbytes, hipMemcpyHostToDevice, stream_));
        if (N_pad != N || K_pad != K) {
            HIP_CHECK(hipMemsetAsync(d_f32_, 0, static_cast<size_t>(N_pad) * K_pad * sizeof(float), stream_));
        }
        if (type == GGML_Q4_K) {
            hipLaunchKernelGGL(k_gguf_dequant_q4k, dim3(N, K / 256), dim3(256), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_Q5_K) {
            hipLaunchKernelGGL(k_gguf_dequant_q5k, dim3(N, K / 256), dim3(256), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_Q6_K) {
            hipLaunchKernelGGL(k_gguf_dequant_q6k, dim3(N, K / 256), dim3(256), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_Q8_0) {
            hipLaunchKernelGGL(k_gguf_dequant_q8_0, dim3(N, K / 32), dim3(32), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_Q4_0) {
            hipLaunchKernelGGL(k_gguf_dequant_q4_0, dim3(N, K / 32), dim3(32), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_IQ4_NL) {
            hipLaunchKernelGGL(k_gguf_dequant_iq4_nl, dim3(N, K / 32), dim3(32), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else if (type == GGML_IQ4_XS) {
            hipLaunchKernelGGL(k_gguf_dequant_iq4_xs, dim3(N, K / 256), dim3(256), 0, stream_, d_raw_, d_f32_, N, K, K_pad);
        } else {
            int dtype_id = (type == GGML_F32) ? 0 : (type == GGML_F16 ? 1 : 2);
            int64_t tot = static_cast<int64_t>(N_pad) * K_pad;
            hipLaunchKernelGGL(k_copy_pad_to_f32, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                               d_raw_, d_f32_, N, K, N_pad, K_pad, dtype_id);
        }
    }

    void dequant_gguf_to_df32(const GgufTensorRef& ref, int N, int K, int N_pad, int K_pad) {
        dequant_gguf_slice_to_df32(ref.ptr, ref.nbytes, ref.type, N, K, N_pad, K_pad);
    }

    void pack_gguf_matrix(StrixWriter& wr, const std::string& dst_name, const GgufTensorRef& ref) {
        int K = static_cast<int>(ref.dims[0]);
        int N = static_cast<int>(ref.dims[1]);
        int N_pad = static_cast<int>(sj4_pad128(N));
        int K_pad = static_cast<int>(sj4_pad128(K));
        dequant_gguf_to_df32(ref, N, K, N_pad, K_pad);
        finish_sj4_from_df32(wr, dst_name, N, K);
    }

    // Split merged hc_*_down_inject [hc_dim, hc_lr + hc] -> down (SJ4, [hc_lr, hc_dim]) + inject (BF16, [hc, hc_dim])
    void pack_gguf_hc_down_inject(StrixWriter& wr, const std::string& down_name, const std::string& inject_name,
                                  const GgufTensorRef& ref, int hc_lr, int hc) {
        int K = static_cast<int>(ref.dims[0]); // 8192
        int N_tot = static_cast<int>(ref.dims[1]); // 260
        size_t row_bytes = ref.nbytes / static_cast<size_t>(N_tot);

        // 1. Pack down [hc_lr, K] as SJ4 (exact multiple of 128 -> zero padding!)
        int N_pad = static_cast<int>(sj4_pad128(hc_lr));
        int K_pad = static_cast<int>(sj4_pad128(K));
        dequant_gguf_slice_to_df32(ref.ptr, static_cast<size_t>(hc_lr) * row_bytes, ref.type, hc_lr, K, N_pad, K_pad);
        finish_sj4_from_df32(wr, down_name, hc_lr, K);

        // 2. Pack inject [hc, K] as BF16 (only 64 KB, full precision!)
        dequant_gguf_slice_to_df32(ref.ptr + static_cast<size_t>(hc_lr) * row_bytes,
                                   static_cast<size_t>(hc) * row_bytes, ref.type, hc, K, hc, K);
        int64_t tot = static_cast<int64_t>(hc) * K;
        ensure_sj4(static_cast<size_t>(tot) * 2);
        hipLaunchKernelGGL(k_cast_to_bf16, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                           reinterpret_cast<const uint8_t*>(d_f32_), reinterpret_cast<uint16_t*>(d_sj4_), tot, 0);
        h_out_.resize(static_cast<size_t>(tot) * 2);
        HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_sj4_, h_out_.size(), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(inject_name, "BF16", {hc, K}, h_out_.data(), h_out_.size());
    }

    // Pack 3D expert tensor [K, N, E] -> contiguous SJ4_MOE: [E * packed_bytes] + [E * N_pad * 4]
    void pack_gguf_experts_sj4(StrixWriter& wr, const std::string& dst_name, const GgufTensorRef& ref) {
        int K = static_cast<int>(ref.dims[0]);
        int N = static_cast<int>(ref.dims[1]);
        int E = static_cast<int>(ref.dims[2]);
        int N_pad = static_cast<int>(sj4_pad128(N));
        int K_pad = static_cast<int>(sj4_pad128(K));
        size_t p_one = sj4_packed_bytes(N, K);
        size_t s_one = static_cast<size_t>(N_pad) * sizeof(float);
        size_t total_packed = static_cast<size_t>(E) * p_one;
        size_t total_scales = static_cast<size_t>(E) * s_one;
        size_t exp_src_bytes = ref.nbytes / static_cast<size_t>(E);

        std::vector<uint8_t> blob(total_packed + total_scales);
        for (int e = 0; e < E; ++e) {
            dequant_gguf_slice_to_df32(ref.ptr + static_cast<size_t>(e) * exp_src_bytes,
                                       exp_src_bytes, ref.type, N, K, N_pad, K_pad);
            run_sj4_pack_on_df32(N, K);
            HIP_CHECK(hipMemcpyAsync(blob.data() + static_cast<size_t>(e) * p_one,
                                     d_sj4_, p_one, hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipMemcpyAsync(blob.data() + total_packed + static_cast<size_t>(e) * s_one,
                                     d_sj4_ + p_one, s_one, hipMemcpyDeviceToHost, stream_));
        }
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(dst_name, "SJ4_MOE", {E, N, K}, blob.data(), blob.size());
    }

    void pack_gguf_f32(StrixWriter& wr, const std::string& dst_name, const GgufTensorRef& ref) {
        int N = (ref.dims.size() >= 2) ? static_cast<int>(ref.dims[1]) : 1;
        int K = static_cast<int>(ref.dims[0]);
        int64_t tot = static_cast<int64_t>(N) * K;
        std::vector<int64_t> shape = (ref.dims.size() >= 2) ? std::vector<int64_t>{N, K} : std::vector<int64_t>{K};
        if (ref.type == GGML_F32) {
            wr.add_tensor(dst_name, "F32", shape, ref.ptr, ref.nbytes);
            return;
        }
        dequant_gguf_to_df32(ref, N, K, N, K);
        h_out_.resize(static_cast<size_t>(tot) * 4);
        HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_f32_, h_out_.size(), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        wr.add_tensor(dst_name, "F32", shape, h_out_.data(), h_out_.size());
    }

    void pack_gguf_bf16(StrixWriter& wr, const std::string& dst_name, const GgufTensorRef& ref) {
        int N = (ref.dims.size() >= 2) ? static_cast<int>(ref.dims[1]) : 1;
        int K = static_cast<int>(ref.dims[0]);
        int64_t tot = static_cast<int64_t>(N) * K;
        std::vector<int64_t> shape = (ref.dims.size() >= 2) ? std::vector<int64_t>{N, K} : std::vector<int64_t>{K};

        if (ref.type == GGML_BF16) {
            wr.add_tensor(dst_name, "BF16", shape, ref.ptr, ref.nbytes);
            return;
        }
        const int chunk_rows = (tot > 64LL * 1024 * 1024) ? 8192 : N;
        if (chunk_rows == N) {
            dequant_gguf_to_df32(ref, N, K, N, K);
            ensure_sj4(static_cast<size_t>(tot) * 2);
            hipLaunchKernelGGL(k_cast_to_bf16, dim3(static_cast<unsigned>((tot + 255) / 256)), dim3(256), 0, stream_,
                               reinterpret_cast<const uint8_t*>(d_f32_), reinterpret_cast<uint16_t*>(d_sj4_), tot, 0);
            h_out_.resize(static_cast<size_t>(tot) * 2);
            HIP_CHECK(hipMemcpyAsync(h_out_.data(), d_sj4_, h_out_.size(), hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
            wr.add_tensor(dst_name, "BF16", shape, h_out_.data(), h_out_.size());
        } else {
            std::vector<uint8_t> full_bf16(static_cast<size_t>(tot) * 2);
            size_t row_bytes = ref.nbytes / static_cast<size_t>(N);
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                dequant_gguf_slice_to_df32(ref.ptr + static_cast<size_t>(r0) * row_bytes,
                                           static_cast<size_t>(nr) * row_bytes, ref.type, nr, K, nr, K);
                int64_t sub_tot = static_cast<int64_t>(nr) * K;
                ensure_sj4(static_cast<size_t>(sub_tot) * 2);
                hipLaunchKernelGGL(k_cast_to_bf16, dim3(static_cast<unsigned>((sub_tot + 255) / 256)), dim3(256), 0, stream_,
                                   reinterpret_cast<const uint8_t*>(d_f32_), reinterpret_cast<uint16_t*>(d_sj4_), sub_tot, 0);
                HIP_CHECK(hipMemcpyAsync(full_bf16.data() + static_cast<size_t>(r0) * K * 2,
                                         d_sj4_, static_cast<size_t>(sub_tot) * 2, hipMemcpyDeviceToHost, stream_));
                HIP_CHECK(hipStreamSynchronize(stream_));
            }
            wr.add_tensor(dst_name, "BF16", shape, full_bf16.data(), full_bf16.size());
        }
    }
};

static std::string get_cache_dir() {
    if (const char* e = std::getenv("STRIXJET_CACHE_DIR")) {
        if (*e) return std::string(e);
    }
    if (const char* h = std::getenv("HOME")) {
        if (*h) return std::string(h) + "/.cache/strixjet";
    }
    return "/tmp/strixjet-cache";
}

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static void pack_qwen4_gguf_block(GpuJitPacker& packer, StrixWriter& wr, const GgufModel& gm,
                                  int blk_idx, const std::string& dp, bool is_linear, bool is_ple) {
    std::string lp = "blk." + std::to_string(blk_idx) + ".";
    int hc = gm.config.hc_count;
    int hc_lr = gm.config.hc_lowrank;

    // Hyper-connections (attn & ffn)
    packer.pack_gguf_bf16(wr, dp + "hc_attn_norm", gm.tensors.at(lp + "hc_attn_norm.weight"));
    if (gm.tensors.count(lp + "hc_attn_down_inject.weight")) {
        packer.pack_gguf_hc_down_inject(wr, dp + "hc_attn_down", dp + "hc_attn_inject",
                                        gm.tensors.at(lp + "hc_attn_down_inject.weight"), hc_lr, hc);
    } else {
        packer.pack_gguf_matrix(wr, dp + "hc_attn_down", gm.tensors.at(lp + "hc_attn_down.weight"));
        packer.pack_gguf_bf16(wr, dp + "hc_attn_inject", gm.tensors.at(lp + "hc_attn_inject.weight"));
    }
    packer.pack_gguf_matrix(wr, dp + "hc_attn_up", gm.tensors.at(lp + "hc_attn_up.weight"));

    packer.pack_gguf_bf16(wr, dp + "hc_ffn_norm", gm.tensors.at(lp + "hc_ffn_norm.weight"));
    if (gm.tensors.count(lp + "hc_ffn_down_inject.weight")) {
        packer.pack_gguf_hc_down_inject(wr, dp + "hc_ffn_down", dp + "hc_ffn_inject",
                                        gm.tensors.at(lp + "hc_ffn_down_inject.weight"), hc_lr, hc);
    } else {
        packer.pack_gguf_matrix(wr, dp + "hc_ffn_down", gm.tensors.at(lp + "hc_ffn_down.weight"));
        packer.pack_gguf_bf16(wr, dp + "hc_ffn_inject", gm.tensors.at(lp + "hc_ffn_inject.weight"));
    }
    packer.pack_gguf_matrix(wr, dp + "hc_ffn_up", gm.tensors.at(lp + "hc_ffn_up.weight"));

    // Optional PLE block
    if (is_ple && gm.tensors.count(lp + "ple_key.weight")) {
        packer.pack_gguf_matrix(wr, dp + "ple_key", gm.tensors.at(lp + "ple_key.weight"));
        packer.pack_gguf_matrix(wr, dp + "ple_value", gm.tensors.at(lp + "ple_value.weight"));
        packer.pack_gguf_bf16(wr, dp + "ple_norm_key", gm.tensors.at(lp + "ple_norm_key.weight"));
        packer.pack_gguf_bf16(wr, dp + "ple_norm_query", gm.tensors.at(lp + "ple_norm_query.weight"));
        packer.pack_gguf_bf16(wr, dp + "ple_norm_conv", gm.tensors.at(lp + "ple_norm_conv.weight"));
        packer.pack_gguf_bf16(wr, dp + "ple_conv_w", gm.tensors.at(lp + "ple_conv1d.weight"));
    }

    // Token mixer (DeltaNet or QSA Full Attention)
    if (is_linear) {
        if (gm.tensors.count(lp + "attn_qkv_gate.weight")) {
            packer.pack_gguf_matrix(wr, dp + "dn_qkv_z", gm.tensors.at(lp + "attn_qkv_gate.weight"));
        } else {
            packer.pack_gguf_matrix(wr, dp + "dn_qkv", gm.tensors.at(lp + "attn_qkv.weight"));
            packer.pack_gguf_matrix(wr, dp + "dn_z", gm.tensors.at(lp + "attn_gate.weight"));
        }
        packer.pack_gguf_matrix(wr, dp + "dn_out", gm.tensors.at(lp + "ssm_out.weight"));
        packer.pack_gguf_bf16(wr, dp + "dn_conv_w", gm.tensors.at(lp + "ssm_conv1d.weight"));
        if (gm.tensors.count(lp + "ssm_beta_alpha.weight")) {
            packer.pack_gguf_bf16(wr, dp + "dn_beta_alpha", gm.tensors.at(lp + "ssm_beta_alpha.weight"));
        } else {
            packer.pack_gguf_bf16(wr, dp + "dn_in_a", gm.tensors.at(lp + "ssm_alpha.weight"));
            packer.pack_gguf_bf16(wr, dp + "dn_in_b", gm.tensors.at(lp + "ssm_beta.weight"));
        }
        packer.pack_gguf_f32(wr, dp + "dn_A_log", gm.tensors.at(lp + "ssm_a"));
        packer.pack_gguf_bf16(wr, dp + "dn_dt_bias", gm.tensors.at(lp + "ssm_dt.bias"));
        packer.pack_gguf_f32(wr, dp + "dn_norm_w", gm.tensors.at(lp + "ssm_norm.weight"));
    } else {
        packer.pack_gguf_matrix(wr, dp + "q_proj", gm.tensors.at(lp + "attn_q.weight"));
        packer.pack_gguf_matrix(wr, dp + "k_proj", gm.tensors.at(lp + "attn_k.weight"));
        packer.pack_gguf_matrix(wr, dp + "v_proj", gm.tensors.at(lp + "attn_v.weight"));
        packer.pack_gguf_matrix(wr, dp + "o_proj", gm.tensors.at(lp + "attn_output.weight"));
        packer.pack_gguf_bf16(wr, dp + "q_norm", gm.tensors.at(lp + "attn_q_norm.weight"));
        packer.pack_gguf_bf16(wr, dp + "k_norm", gm.tensors.at(lp + "attn_k_norm.weight"));
        if (gm.tensors.count(lp + "indexer.q_proj.weight")) {
            packer.pack_gguf_bf16(wr, dp + "idx_q_proj", gm.tensors.at(lp + "indexer.q_proj.weight"));
            packer.pack_gguf_bf16(wr, dp + "idx_k_proj", gm.tensors.at(lp + "indexer.k_proj.weight"));
            packer.pack_gguf_bf16(wr, dp + "idx_q_norm", gm.tensors.at(lp + "indexer.q_norm.weight"));
            packer.pack_gguf_bf16(wr, dp + "idx_k_norm", gm.tensors.at(lp + "indexer.k_norm.weight"));
        }
    }

    // Sparse MoE + Shared Expert
    packer.pack_gguf_f32(wr, dp + "moe_gate_inp", gm.tensors.at(lp + "ffn_gate_inp.weight"));
    packer.pack_gguf_experts_sj4(wr, dp + "moe_gate", gm.tensors.at(lp + "ffn_gate_exps.weight"));
    packer.pack_gguf_experts_sj4(wr, dp + "moe_up",   gm.tensors.at(lp + "ffn_up_exps.weight"));
    packer.pack_gguf_experts_sj4(wr, dp + "moe_down", gm.tensors.at(lp + "ffn_down_exps.weight"));
    packer.pack_gguf_f32(wr, dp + "sh_gate_inp", gm.tensors.at(lp + "ffn_gate_inp_shexp.weight"));
    packer.pack_gguf_matrix(wr, dp + "sh_gate", gm.tensors.at(lp + "ffn_gate_shexp.weight"));
    packer.pack_gguf_matrix(wr, dp + "sh_up",   gm.tensors.at(lp + "ffn_up_shexp.weight"));
    packer.pack_gguf_matrix(wr, dp + "sh_down", gm.tensors.at(lp + "ffn_down_shexp.weight"));
}

static std::string ensure_strix_cache(const std::string& input_path, std::string& out_tok_path) {
    namespace fs = std::filesystem;
    fs::path p(input_path);
    if (!fs::is_directory(p) && p.extension() == ".strix") {
        return input_path;
    }

    bool is_gguf_input = (!fs::is_directory(p) && p.extension() == ".gguf");
    if (fs::is_directory(p) && !fs::exists(p / "config.json")) {
        for (const auto& de : fs::directory_iterator(p)) {
            if (de.path().extension() == ".gguf") { is_gguf_input = true; break; }
        }
    }

    std::string cache_dir = get_cache_dir();
    fs::create_directories(cache_dir);

    std::ostringstream sig;
    sig << "SJX1_v4|" << fs::canonical(p).string();
    if (fs::is_directory(p)) {
        std::vector<fs::path> files;
        for (const auto& de : fs::directory_iterator(p)) {
            auto ext = de.path().extension();
            if (ext == ".safetensors" || ext == ".gguf" || de.path().filename() == "config.json") {
                files.push_back(de.path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& f : files) sig << "|" << f.filename().string() << ":" << fs::file_size(f);
    } else {
        sig << "|" << fs::file_size(p);
    }
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(fnv1a64(sig.str())));
    std::string cache_file = cache_dir + "/" + hex + ".strix";
    std::string cache_tok  = cache_dir + "/" + hex + ".tokenizer.v2.json";

    if (fs::exists(cache_file)) {
        std::fprintf(stderr, "[strixjet] using cached SJX1 checkpoint: %s\n", cache_file.c_str());
        if (!fs::exists(cache_tok) && is_gguf_input) {
            GgufModel gm;
            gm.open(input_path);
            if (!gm.vocab_tokens.empty()) {
                gm.write_hf_tokenizer_json(cache_tok);
                std::fprintf(stderr, "[strixjet] refreshed GGUF embedded tokenizer (%zu tokens, pre=%s) -> %s\n",
                             gm.vocab_tokens.size(),
                             gm.tokenizer_pre.empty() ? "default" : gm.tokenizer_pre.c_str(),
                             cache_tok.c_str());
            }
        }
        if (fs::exists(cache_tok)) out_tok_path = cache_tok;
        return cache_file;
    }

    auto t0 = std::chrono::steady_clock::now();
    GpuJitPacker packer;

    if (is_gguf_input) {
        std::fprintf(stderr, "[strixjet] first-launch GPU JIT packing GGUF -> %s ...\n", cache_file.c_str());
        GgufModel gm;
        gm.open(input_path);
        if (!gm.vocab_tokens.empty()) {
            gm.write_hf_tokenizer_json(cache_tok);
            out_tok_path = cache_tok;
            std::fprintf(stderr, "[strixjet] exported GGUF embedded tokenizer (%zu tokens) -> %s\n",
                         gm.vocab_tokens.size(), cache_tok.c_str());
        }
        StrixWriter wr(cache_file, gm.config);
        packer.pack_gguf_bf16(wr, "embed_tokens", gm.tensors.at("token_embd.weight"));
        if (gm.tensors.count("output.weight")) {
            packer.pack_gguf_matrix(wr, "lm_head", gm.tensors.at("output.weight"));
        } else {
            packer.pack_gguf_matrix(wr, "lm_head", gm.tensors.at("token_embd.weight"));
        }

        if (gm.config.arch == "qwen4exp") {
            packer.pack_gguf_bf16(wr, "output_hc_norm", gm.tensors.at("output_hc_norm.weight"));
            packer.pack_gguf_matrix(wr, "output_hc_down", gm.tensors.at("output_hc_down.weight"));
            packer.pack_gguf_matrix(wr, "output_hc_up", gm.tensors.at("output_hc_up.weight"));

            for (int l = 0; l < gm.config.n_layers; ++l) {
                bool is_lin = (l < static_cast<int>(gm.config.layer_is_linear.size()) && gm.config.layer_is_linear[l] != 0);
                bool is_ple = (l == gm.config.ple_layer);
                pack_qwen4_gguf_block(packer, wr, gm, l, "L" + std::to_string(l) + ".", is_lin, is_ple);
                if ((l + 1) % 4 == 0 || l + 1 == gm.config.n_layers) {
                    std::fprintf(stderr, "[strixjet]   packed Qwen4 layer %d / %d\n", l + 1, gm.config.n_layers);
                }
            }
            if (gm.config.has_mtp) {
                int ml = gm.config.n_layers;
                std::string lp = "blk." + std::to_string(ml) + ".";
                // Keep MTP.eh_proj in BF16 (16 MB): its right half has an identity diagonal
                // which is an eigenmatrix of 2D FWHT128 and cannot be 4-bit rotated cleanly.
                packer.pack_gguf_bf16(wr, "MTP.eh_proj", gm.tensors.at(lp + "nextn.eh_proj.weight"));
                packer.pack_gguf_bf16(wr, "MTP.enorm", gm.tensors.at(lp + "nextn.enorm.weight"));
                packer.pack_gguf_bf16(wr, "MTP.hnorm", gm.tensors.at(lp + "nextn.hnorm.weight"));
                packer.pack_gguf_bf16(wr, "MTP.hc_head_norm", gm.tensors.at(lp + "nextn.hc_head_norm.weight"));
                packer.pack_gguf_matrix(wr, "MTP.hc_head_down", gm.tensors.at(lp + "nextn.hc_head_down.weight"));
                packer.pack_gguf_matrix(wr, "MTP.hc_head_up", gm.tensors.at(lp + "nextn.hc_head_up.weight"));
                pack_qwen4_gguf_block(packer, wr, gm, ml, "MTP.", false, false);
                std::fprintf(stderr, "[strixjet]   packed built-in MTP speculative drafter (blk.%d)\n", ml);
            }
        } else {
            packer.pack_gguf_bf16(wr, "final_norm", gm.tensors.at("output_norm.weight"));
            for (int l = 0; l < gm.config.n_layers; ++l) {
                std::string lp = "blk." + std::to_string(l) + ".";
                std::string dp = "L" + std::to_string(l) + ".";
                packer.pack_gguf_bf16(wr, dp + "attn_norm", gm.tensors.at(lp + "attn_norm.weight"));
                if (gm.tensors.count(lp + "post_attention_norm.weight"))
                    packer.pack_gguf_bf16(wr, dp + "post_attn_norm", gm.tensors.at(lp + "post_attention_norm.weight"));
                packer.pack_gguf_bf16(wr, dp + "ffn_norm", gm.tensors.at(lp + "ffn_norm.weight"));
                if (gm.tensors.count(lp + "post_ffw_norm.weight"))
                    packer.pack_gguf_bf16(wr, dp + "post_ffn_norm", gm.tensors.at(lp + "post_ffw_norm.weight"));
                if (gm.tensors.count(lp + "attn_q_norm.weight"))
                    packer.pack_gguf_bf16(wr, dp + "q_norm", gm.tensors.at(lp + "attn_q_norm.weight"));
                if (gm.tensors.count(lp + "attn_k_norm.weight"))
                    packer.pack_gguf_bf16(wr, dp + "k_norm", gm.tensors.at(lp + "attn_k_norm.weight"));

                packer.pack_gguf_matrix(wr, dp + "q_proj", gm.tensors.at(lp + "attn_q.weight"));
                packer.pack_gguf_matrix(wr, dp + "k_proj", gm.tensors.at(lp + "attn_k.weight"));
                packer.pack_gguf_matrix(wr, dp + "v_proj", gm.tensors.at(lp + "attn_v.weight"));
                packer.pack_gguf_matrix(wr, dp + "o_proj", gm.tensors.at(lp + "attn_output.weight"));
                if (gm.tensors.count(lp + "attn_gate.weight"))
                    packer.pack_gguf_matrix(wr, dp + "attn_gate", gm.tensors.at(lp + "attn_gate.weight"));
                if (gm.tensors.count(lp + "attn_q.bias")) {
                    packer.pack_gguf_bf16(wr, dp + "q_bias", gm.tensors.at(lp + "attn_q.bias"));
                    packer.pack_gguf_bf16(wr, dp + "k_bias", gm.tensors.at(lp + "attn_k.bias"));
                    packer.pack_gguf_bf16(wr, dp + "v_bias", gm.tensors.at(lp + "attn_v.bias"));
                }
                packer.pack_gguf_matrix(wr, dp + "gate_proj", gm.tensors.at(lp + "ffn_gate.weight"));
                packer.pack_gguf_matrix(wr, dp + "up_proj", gm.tensors.at(lp + "ffn_up.weight"));
                packer.pack_gguf_matrix(wr, dp + "down_proj", gm.tensors.at(lp + "ffn_down.weight"));
                if ((l + 1) % 8 == 0 || l + 1 == gm.config.n_layers) {
                    std::fprintf(stderr, "[strixjet]   packed layer %d / %d\n", l + 1, gm.config.n_layers);
                }
            }
        }
        wr.finish();
    } else {
        std::fprintf(stderr, "[strixjet] first-launch GPU JIT packing SafeTensors -> %s ...\n", cache_file.c_str());
        SafeTensorsModel sm;
        sm.open(input_path);
        const std::string& px = sm.prefix;
        StrixWriter wr(cache_file, sm.config);
        packer.pack_st_bf16(wr, "embed_tokens", sm.get(px + "embed_tokens.weight"));
        packer.pack_st_bf16(wr, "final_norm", sm.get(px + "norm.weight"));
        if (sm.has("lm_head.weight")) {
            packer.pack_st_matrix(wr, "lm_head", sm.get("lm_head.weight"));
        } else {
            packer.pack_st_matrix(wr, "lm_head", sm.get(px + "embed_tokens.weight"));
        }
        for (int l = 0; l < sm.config.n_layers; ++l) {
            std::string lp = px + "layers." + std::to_string(l) + ".";
            std::string dp = "L" + std::to_string(l) + ".";
            packer.pack_st_bf16(wr, dp + "attn_norm", sm.get(lp + "input_layernorm.weight"));
            packer.pack_st_bf16(wr, dp + "ffn_norm", sm.get(lp + "post_attention_layernorm.weight"));

            if (sm.config.layer_is_linear[l]) {
                packer.pack_st_matrix(wr, dp + "dn_qkv", sm.get(lp + "linear_attn.in_proj_qkv.weight"));
                packer.pack_st_matrix(wr, dp + "dn_z",   sm.get(lp + "linear_attn.in_proj_z.weight"));
                packer.pack_st_matrix(wr, dp + "dn_out", sm.get(lp + "linear_attn.out_proj.weight"));
                packer.pack_st_bf16(wr, dp + "dn_conv_w", sm.get(lp + "linear_attn.conv1d.weight"));
                packer.pack_st_bf16(wr, dp + "dn_in_a",   sm.get(lp + "linear_attn.in_proj_a.weight"));
                packer.pack_st_bf16(wr, dp + "dn_in_b",   sm.get(lp + "linear_attn.in_proj_b.weight"));
                packer.pack_st_f32(wr,  dp + "dn_A_log",  sm.get(lp + "linear_attn.A_log"));
                packer.pack_st_bf16(wr, dp + "dn_dt_bias", sm.get(lp + "linear_attn.dt_bias"));
                packer.pack_st_f32(wr,  dp + "dn_norm_w", sm.get(lp + "linear_attn.norm.weight"));
            } else {
                packer.pack_st_matrix(wr, dp + "q_proj", sm.get(lp + "self_attn.q_proj.weight"));
                packer.pack_st_matrix(wr, dp + "k_proj", sm.get(lp + "self_attn.k_proj.weight"));
                packer.pack_st_matrix(wr, dp + "v_proj", sm.get(lp + "self_attn.v_proj.weight"));
                packer.pack_st_matrix(wr, dp + "o_proj", sm.get(lp + "self_attn.o_proj.weight"));
                if (sm.has(lp + "self_attn.q_norm.weight"))
                    packer.pack_st_bf16(wr, dp + "q_norm", sm.get(lp + "self_attn.q_norm.weight"));
                if (sm.has(lp + "self_attn.k_norm.weight"))
                    packer.pack_st_bf16(wr, dp + "k_norm", sm.get(lp + "self_attn.k_norm.weight"));
                if (sm.has(lp + "self_attn.q_proj.bias")) {
                    packer.pack_st_bf16(wr, dp + "q_bias", sm.get(lp + "self_attn.q_proj.bias"));
                    packer.pack_st_bf16(wr, dp + "k_bias", sm.get(lp + "self_attn.k_proj.bias"));
                    packer.pack_st_bf16(wr, dp + "v_bias", sm.get(lp + "self_attn.v_proj.bias"));
                }
            }
            packer.pack_st_matrix(wr, dp + "gate_proj", sm.get(lp + "mlp.gate_proj.weight"));
            packer.pack_st_matrix(wr, dp + "up_proj",   sm.get(lp + "mlp.up_proj.weight"));
            packer.pack_st_matrix(wr, dp + "down_proj", sm.get(lp + "mlp.down_proj.weight"));
            if ((l + 1) % 8 == 0 || l + 1 == sm.config.n_layers) {
                std::fprintf(stderr, "[strixjet]   packed layer %d / %d\n", l + 1, sm.config.n_layers);
            }
        }
        wr.finish();
    }

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[strixjet] GPU JIT pack complete in %.2fs -> %s\n", secs, cache_file.c_str());
    return cache_file;
}

// ============================================================================
// Unified StrixJet GPU Engine (SJX1 + SJ4 Wave32 + Qwen4 MoE/MTP + HIP Graphs)
// ============================================================================
// Lightweight dynamic work-stealing thread pool for parallel PLE N-gram table lookups
// Saturates NVMe queue depth (32+) during cold prefills so random page faults never stall GPU!
class PleWorkerPool {
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(int, int)> fn_;
    std::atomic<int> next_idx_{0};
    int total_items_ = 0;
    int chunk_size_ = 8;
    uint64_t gen_ = 0;
    int active_ = 0;
    bool stop_ = false;

public:
    explicit PleWorkerPool(int n_threads = 0) {
        if (n_threads <= 0) {
            int hw = static_cast<int>(std::thread::hardware_concurrency());
            n_threads = std::min(32, std::max(4, hw));
        }
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this]() {
                uint64_t my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                    if (stop_) return;
                    my_gen = gen_;
                    auto f = fn_;
                    int tot = total_items_;
                    int ch = chunk_size_;
                    lk.unlock();

                    for (;;) {
                        int b = next_idx_.fetch_add(ch, std::memory_order_relaxed);
                        if (b >= tot) break;
                        int e = std::min(tot, b + ch);
                        f(b, e);
                    }

                    lk.lock();
                    if (--active_ == 0) cv_done_.notify_one();
                }
            });
        }
    }

    ~PleWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    void parallel_for(int total, int chunk, std::function<void(int, int)> fn) {
        if (total <= chunk || workers_.empty()) {
            fn(0, total);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = std::move(fn);
            total_items_ = total;
            chunk_size_ = chunk;
            next_idx_.store(0, std::memory_order_relaxed);
            active_ = static_cast<int>(workers_.size());
            ++gen_;
        }
        cv_work_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return active_ == 0; });
    }
};

struct StateSnapshot {
    int pos = 0;
    int mtp_pos = 0;
    int32_t last_argmax_id = -1;
    int32_t prev_tok[2] = {-1, -1};
    bool has_logits = false;
    bool has_mtp_h = false;
    uint8_t* h_blob = nullptr;
    size_t total_bytes = 0;
    size_t off_k = 0, off_ks = 0, off_v = 0, off_vs = 0, off_dn = 0, off_dnc = 0;
    size_t off_ple_c = 0, off_idx_pool = 0, off_idx_ring = 0;
    size_t off_mtp_k = 0, off_mtp_ks = 0, off_mtp_v = 0, off_mtp_vs = 0, off_mtp_h = 0, off_logits = 0;
};

class StrixJetEngine {
public:
    static constexpr int MAX_CHUNK = 2048;
    static constexpr int MAX_VERIFY = 10;
    static constexpr int QSA_K_SEL = 512;
    static constexpr int KV_SNAP_CHUNK = 8192;

    ModelConfig cfg;
    bool is_qwen4 = false;
    std::string resolved_tokenizer_path;
    PleTableReader ple_reader;
    PleWorkerPool ple_pool;
    hipStream_t stream = nullptr;

    int max_ctx = 32768;
    int cur_pos = 0;
    int mtp_pos = 0;
    int mtp_drafted_pos = -1;
    int32_t mtp_drafted_tok = -1;
    int32_t last_argmax_id = -1;
    int32_t prev_tok[2] = {-1, -1};
    bool has_mtp_h = false;
    int num_full_layers = 0;
    int num_lin_layers = 0;

    std::vector<void*> weight_allocs;
    uint16_t* d_embed = nullptr;
    uint16_t* d_final_norm = nullptr;
    HcWeights output_hc;
    Sj4Weight lm_head;
    std::vector<LayerWeights> layers;
    MtpWeights mtp;

    // KV, DeltaNet, PLE, QSA, and MTP state
    uint16_t* d_k_cache = nullptr;        // (num_full, max_ctx, n_kv_heads, head_dim)
    uint16_t* d_v_cache = nullptr;
    float*    d_dn_state = nullptr;       // (num_lin, dn_v_heads, dn_head_dim, dn_head_dim)
    uint16_t* d_dn_conv = nullptr;        // (num_lin, 3, dn_c)
    float*    d_ple_conv_state = nullptr; // (9, HC * H) f32

    // Verify rollback backup + saved inputs (for instant <0.3ms rollback on speculative rejection!)
    float*    d_dn_state_bak = nullptr;
    uint16_t* d_dn_conv_bak = nullptr;
    float*    d_ple_conv_bak = nullptr;
    uint16_t* d_dn_qkv_save = nullptr;    // (num_lin, MAX_VERIFY, dn_c)
    uint16_t* d_dn_a_save = nullptr;      // (num_lin, MAX_VERIFY, dn_v_heads)
    uint16_t* d_dn_b_save = nullptr;      // (num_lin, MAX_VERIFY, dn_v_heads)
    float*    d_ple_nc_save = nullptr;    // (MAX_VERIFY, HC * H)

    // QSA Indexer caches & scratch (for full layers + optional MTP layer)
    int num_qsa_layers = 0;
    uint16_t* d_idx_k_ring = nullptr;     // (num_qsa, 4096, 128) bf16
    uint16_t* d_idx_k_pool = nullptr;     // (num_qsa, max_ctx / 4, 128) bf16
    uint16_t* d_idx_q_raw = nullptr;      // (MAX_CHUNK, 512) bf16
    uint16_t* d_idx_q = nullptr;          // (MAX_CHUNK, 512) bf16
    uint16_t* d_idx_k_raw = nullptr;      // (MAX_CHUNK, 128) bf16
    float*    d_qsa_scores = nullptr;     // (MAX_VERIFY, max_ctx / 4) f32 (dynamically grown for prefill)
    size_t    qsa_scores_cap = 0;
    int32_t*  d_qsa_top_blocks = nullptr; // (MAX_CHUNK, 512)

    // MTP state & KV cache
    uint16_t* d_mtp_k_cache = nullptr;    // (max_ctx, n_kv_heads, head_dim)
    uint16_t* d_mtp_v_cache = nullptr;
    uint16_t* d_mtp_h_trunk = nullptr;    // (1, HC * H) bf16 (saved post-layer-39 trunk residual)
    uint16_t* d_mtp_h_cur = nullptr;      // (1, HC * H) bf16 (working MTP draft state)
    uint16_t* d_mtp_eh_in = nullptr;      // (MAX_CHUNK * HC, 2 * H) bf16
    uint16_t* d_mtp_res_hc = nullptr;     // (MAX_CHUNK, HC * H) bf16
    float*    d_mtp_margin = nullptr;     // (1,) f32
    float*    h_mtp_margin = nullptr;

    // Activations
    int32_t*  d_tokens = nullptr;
    int32_t*  d_pos_var = nullptr;
    uint16_t* d_h = nullptr;              // (MAX_CHUNK, H)
    uint16_t* d_norm = nullptr;           // (MAX_CHUNK, H)
    uint16_t* d_res_hc = nullptr;         // (MAX_CHUNK, HC * H)
    uint16_t* d_hc_xn = nullptr;          // (MAX_CHUNK, HC * H)
    uint16_t* d_hc_lo = nullptr;          // (MAX_CHUNK, hc_lr)
    uint16_t* d_hc_gate = nullptr;        // (MAX_CHUNK, HC * H)
    float*    d_hc_inject = nullptr;      // (MAX_CHUNK, HC) f32
    uint16_t* d_ple_emb = nullptr;        // (MAX_CHUNK, 2048) bf16
    uint16_t* h_ple_emb = nullptr;        // pinned (MAX_CHUNK, 2048) bf16
    uint16_t* d_ple_key = nullptr;        // (MAX_CHUNK, HC * H)
    uint16_t* d_ple_val = nullptr;        // (MAX_CHUNK, H)
    float*    d_ple_gated = nullptr;      // (MAX_CHUNK, HC * H) f32
    float*    d_ple_nc = nullptr;         // (MAX_CHUNK, HC * H) f32
    uint16_t* d_q_raw = nullptr;          // (MAX_CHUNK, max(n_heads*2*D, dn_c + dn_v_dim))
    uint16_t* d_q = nullptr;              // (MAX_CHUNK, n_heads*D)
    uint16_t* d_g = nullptr;              // (MAX_CHUNK, max(n_heads*D, dn_v_dim))
    uint16_t* d_k = nullptr;              // (MAX_CHUNK, n_kv_heads*D)
    uint16_t* d_v = nullptr;              // (MAX_CHUNK, n_kv_heads*D)
    uint16_t* d_attn_out = nullptr;       // (MAX_CHUNK, max(n_heads*D, dn_v_dim))
    uint16_t* d_proj_out = nullptr;       // (MAX_CHUNK, H)
    uint16_t* d_mlp_g = nullptr;          // (MAX_CHUNK, max(inter, sh_inter))
    uint16_t* d_mlp_u = nullptr;          // (MAX_CHUNK, max(inter, sh_inter))
    uint16_t* d_sh_out = nullptr;         // (MAX_CHUNK, H)
    uint16_t* d_dn_qkv_in = nullptr;      // (MAX_CHUNK, dn_c)
    uint16_t* d_dn_qkv = nullptr;         // (MAX_CHUNK, dn_c)
    float*    d_dn_o_f32 = nullptr;       // (MAX_CHUNK, dn_v_dim) f32
    uint16_t* d_dn_ba = nullptr;          // (MAX_CHUNK, 2 * dn_v_heads)
    uint16_t* d_dn_a = nullptr;           // (MAX_CHUNK, dn_v_heads)
    uint16_t* d_dn_b = nullptr;           // (MAX_CHUNK, dn_v_heads)
    // MoE buffers
    int32_t*  d_topk_idx = nullptr;       // (MAX_CHUNK, topk)
    float*    d_topk_w = nullptr;         // (MAX_CHUNK, topk)
    int32_t*  h_topk_idx = nullptr;
    float*    h_topk_w = nullptr;
    __half*   d_moe_act_h = nullptr;      // (MAX_CHUNK * topk, moe_inter) f16
    float*    d_moe_y_f32 = nullptr;      // (MAX_CHUNK, H) f32
    int32_t*  d_tile_exp = nullptr;       // (MAX_TILES,)
    int32_t*  d_tile_beg = nullptr;
    int32_t*  d_tile_len = nullptr;
    int32_t*  d_sorted_tok = nullptr;     // (MAX_CHUNK * topk,)
    float*    d_sorted_w = nullptr;       // (MAX_CHUNK * topk,)
    int32_t*  h_tile_exp = nullptr;
    int32_t*  h_tile_beg = nullptr;
    int32_t*  h_tile_len = nullptr;
    int32_t*  h_sorted_tok = nullptr;
    float*    h_sorted_w = nullptr;

    __half*   d_sj4_xh = nullptr;         // (MAX_CHUNK * HC, max_K_pad)
    float*    d_splitk_buf = nullptr;     // (16 * MAX_VERIFY * 4096) f32 for split-K & MoE down partials
    float*    d_router_logits = nullptr;  // (MAX_CHUNK * 512) f32 for tiled router
    float*    d_sh_gate_scale = nullptr;  // (MAX_VERIFY,) f32 fused shared-expert gate sigmoid
    float*    d_logits = nullptr;         // (MAX_VERIFY, V)
    int32_t*  d_argmax = nullptr;         // (MAX_VERIFY,)
    int32_t*  h_argmax = nullptr;
    int32_t*  d_topk64_ids = nullptr;     // (MAX_VERIFY, 64)
    float*    d_topk64_vals = nullptr;    // (MAX_VERIFY, 64)
    int32_t*  h_topk64_ids = nullptr;
    float*    h_topk64_vals = nullptr;
    int8_t*   d_kv_snap_q = nullptr;
    uint16_t* d_kv_snap_s = nullptr;

    int32_t*  d_mtp_pos_var = nullptr;    // (1,) device position var for HIP-graphed MTP
    hipGraphExec_t mtp_graph_exec = nullptr;
    int mtp_graph_vlimit = -1;
    int mtp_graph_topk = 0;

    hipGraphExec_t graph_exec[MAX_VERIFY + 1] = {};
    bool use_graphs = true;
    const int32_t* cancel_ptr = nullptr;

    int next_snap_id = 1;
    std::unordered_map<int, StateSnapshot> snapshots;

    void* upload_raw(const void* src, size_t nbytes) {
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, nbytes));
        HIP_CHECK(hipMemcpy(p, src, nbytes, hipMemcpyHostToDevice));
        weight_allocs.push_back(p);
        return p;
    }

    Sj4Weight upload_sj4(const StrixFile& sf, const std::string& name, const std::string& bias_name = "") {
        const auto& m = sf.meta(name);
        Sj4Weight w;
        w.N = static_cast<int>(m.shape[0]);
        w.K = static_cast<int>(m.shape[1]);
        w.N_pad = static_cast<int>(sj4_pad128(w.N));
        w.K_pad = static_cast<int>(sj4_pad128(w.K));
        uint8_t* p = static_cast<uint8_t*>(upload_raw(sf.data(name), m.nbytes));
        w.packed = reinterpret_cast<uint32_t*>(p);
        w.scales = reinterpret_cast<float*>(p + sj4_packed_bytes(w.N, w.K));
        if (!bias_name.empty() && sf.has(bias_name)) {
            w.bias = static_cast<uint16_t*>(upload_raw(sf.data(bias_name), sf.meta(bias_name).nbytes));
        }
        return w;
    }

    Sj4MoeWeight upload_sj4_moe(const StrixFile& sf, const std::string& name) {
        const auto& m = sf.meta(name);
        Sj4MoeWeight w;
        w.E = static_cast<int>(m.shape[0]);
        w.N = static_cast<int>(m.shape[1]);
        w.K = static_cast<int>(m.shape[2]);
        uint8_t* p = static_cast<uint8_t*>(upload_raw(sf.data(name), m.nbytes));
        w.packed = reinterpret_cast<uint32_t*>(p);
        w.scales = reinterpret_cast<float*>(p + static_cast<size_t>(w.E) * sj4_packed_bytes(w.N, w.K));
        return w;
    }

    void load_qwen4_block(const StrixFile& sf, const std::string& dp, LayerWeights& L, bool is_lin, bool is_ple) {
        L.is_linear = is_lin;
        L.is_moe = true;
        L.hc_attn.norm   = static_cast<uint16_t*>(upload_raw(sf.data(dp + "hc_attn_norm"), sf.meta(dp + "hc_attn_norm").nbytes));
        L.hc_attn.down   = upload_sj4(sf, dp + "hc_attn_down");
        L.hc_attn.inject = static_cast<uint16_t*>(upload_raw(sf.data(dp + "hc_attn_inject"), sf.meta(dp + "hc_attn_inject").nbytes));
        L.hc_attn.up     = upload_sj4(sf, dp + "hc_attn_up");

        L.hc_ffn.norm   = static_cast<uint16_t*>(upload_raw(sf.data(dp + "hc_ffn_norm"), sf.meta(dp + "hc_ffn_norm").nbytes));
        L.hc_ffn.down   = upload_sj4(sf, dp + "hc_ffn_down");
        L.hc_ffn.inject = static_cast<uint16_t*>(upload_raw(sf.data(dp + "hc_ffn_inject"), sf.meta(dp + "hc_ffn_inject").nbytes));
        L.hc_ffn.up     = upload_sj4(sf, dp + "hc_ffn_up");

        if (is_ple && sf.has(dp + "ple_key")) {
            L.has_ple = true;
            L.ple_key        = upload_sj4(sf, dp + "ple_key");
            L.ple_value      = upload_sj4(sf, dp + "ple_value");
            L.ple_norm_key   = static_cast<uint16_t*>(upload_raw(sf.data(dp + "ple_norm_key"), sf.meta(dp + "ple_norm_key").nbytes));
            L.ple_norm_query = static_cast<uint16_t*>(upload_raw(sf.data(dp + "ple_norm_query"), sf.meta(dp + "ple_norm_query").nbytes));
            L.ple_norm_conv  = static_cast<uint16_t*>(upload_raw(sf.data(dp + "ple_norm_conv"), sf.meta(dp + "ple_norm_conv").nbytes));
            L.ple_conv_w     = static_cast<uint16_t*>(upload_raw(sf.data(dp + "ple_conv_w"), sf.meta(dp + "ple_conv_w").nbytes));
        }

        if (is_lin) {
            if (sf.has(dp + "dn_qkv_z")) L.dn_qkv_z = upload_sj4(sf, dp + "dn_qkv_z");
            else { L.dn_qkv = upload_sj4(sf, dp + "dn_qkv"); L.dn_z = upload_sj4(sf, dp + "dn_z"); }
            L.dn_out     = upload_sj4(sf, dp + "dn_out");
            L.dn_conv_w  = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_conv_w"), sf.meta(dp + "dn_conv_w").nbytes));
            if (sf.has(dp + "dn_beta_alpha")) {
                L.dn_beta_alpha = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_beta_alpha"), sf.meta(dp + "dn_beta_alpha").nbytes));
            } else {
                L.dn_in_a = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_in_a"), sf.meta(dp + "dn_in_a").nbytes));
                L.dn_in_b = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_in_b"), sf.meta(dp + "dn_in_b").nbytes));
            }
            L.dn_A_log   = static_cast<float*>(upload_raw(sf.data(dp + "dn_A_log"), sf.meta(dp + "dn_A_log").nbytes));
            L.dn_dt_bias = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_dt_bias"), sf.meta(dp + "dn_dt_bias").nbytes));
            L.dn_norm_w  = static_cast<float*>(upload_raw(sf.data(dp + "dn_norm_w"), sf.meta(dp + "dn_norm_w").nbytes));
        } else {
            L.q_proj = upload_sj4(sf, dp + "q_proj");
            L.k_proj = upload_sj4(sf, dp + "k_proj");
            L.v_proj = upload_sj4(sf, dp + "v_proj");
            L.o_proj = upload_sj4(sf, dp + "o_proj");
            L.q_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "q_norm"), sf.meta(dp + "q_norm").nbytes));
            L.k_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "k_norm"), sf.meta(dp + "k_norm").nbytes));
            if (sf.has(dp + "idx_q_proj")) {
                L.idx_q_proj = static_cast<uint16_t*>(upload_raw(sf.data(dp + "idx_q_proj"), sf.meta(dp + "idx_q_proj").nbytes));
                L.idx_k_proj = static_cast<uint16_t*>(upload_raw(sf.data(dp + "idx_k_proj"), sf.meta(dp + "idx_k_proj").nbytes));
                L.idx_q_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "idx_q_norm"), sf.meta(dp + "idx_q_norm").nbytes));
                L.idx_k_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "idx_k_norm"), sf.meta(dp + "idx_k_norm").nbytes));
            }
        }

        L.moe_gate_inp = static_cast<float*>(upload_raw(sf.data(dp + "moe_gate_inp"), sf.meta(dp + "moe_gate_inp").nbytes));
        {
            int64_t n_elems = static_cast<int64_t>(sf.meta(dp + "moe_gate_inp").nbytes) / sizeof(float);
            uint16_t* p_bf16 = nullptr;
            HIP_CHECK(hipMalloc(&p_bf16, static_cast<size_t>(n_elems) * sizeof(uint16_t)));
            weight_allocs.push_back(p_bf16);
            hipLaunchKernelGGL(k_cast_to_bf16, dim3(static_cast<unsigned>((n_elems + 255) / 256)), dim3(256), 0, stream,
                               reinterpret_cast<const uint8_t*>(L.moe_gate_inp), p_bf16, n_elems, 0);
            L.moe_gate_inp_bf16 = p_bf16;
        }
        L.moe_gate     = upload_sj4_moe(sf, dp + "moe_gate");
        L.moe_up       = upload_sj4_moe(sf, dp + "moe_up");
        L.moe_down     = upload_sj4_moe(sf, dp + "moe_down");
        L.sh_gate_inp  = static_cast<float*>(upload_raw(sf.data(dp + "sh_gate_inp"), sf.meta(dp + "sh_gate_inp").nbytes));
        L.sh_gate      = upload_sj4(sf, dp + "sh_gate");
        L.sh_up        = upload_sj4(sf, dp + "sh_up");
        L.sh_down      = upload_sj4(sf, dp + "sh_down");
    }

    StrixJetEngine(const std::string& input_path, int ctx_limit) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipStreamCreate(&stream));
        if (const char* ng = std::getenv("SJ_NO_GRAPH")) use_graphs = (std::atoi(ng) == 0);

        std::string strix_path = ensure_strix_cache(input_path, resolved_tokenizer_path);
        StrixFile sf;
        sf.open(strix_path);
        cfg = sf.config;
        is_qwen4 = (cfg.arch == "qwen4exp");
        max_ctx = (ctx_limit > 0) ? ctx_limit : (is_qwen4 ? 524288 : 32768);

        d_embed = static_cast<uint16_t*>(upload_raw(sf.data("embed_tokens"), sf.meta("embed_tokens").nbytes));
        lm_head = upload_sj4(sf, "lm_head");

        layers.resize(cfg.n_layers);
        if (is_qwen4) {
            output_hc.norm = static_cast<uint16_t*>(upload_raw(sf.data("output_hc_norm"), sf.meta("output_hc_norm").nbytes));
            output_hc.down = upload_sj4(sf, "output_hc_down");
            output_hc.up   = upload_sj4(sf, "output_hc_up");
            for (int l = 0; l < cfg.n_layers; ++l) {
                bool is_lin = (l < static_cast<int>(cfg.layer_is_linear.size()) && cfg.layer_is_linear[l] != 0);
                bool is_ple = (l == cfg.ple_layer);
                load_qwen4_block(sf, "L" + std::to_string(l) + ".", layers[l], is_lin, is_ple);
                if (is_lin) layers[l].lin_idx = num_lin_layers++;
                else        layers[l].full_idx = num_full_layers++;
            }
            if (cfg.has_mtp && sf.has("MTP.eh_proj")) {
                mtp.present = true;
                mtp.eh_proj = static_cast<uint16_t*>(upload_raw(sf.data("MTP.eh_proj"), sf.meta("MTP.eh_proj").nbytes));
                mtp.enorm   = static_cast<uint16_t*>(upload_raw(sf.data("MTP.enorm"), sf.meta("MTP.enorm").nbytes));
                mtp.hnorm   = static_cast<uint16_t*>(upload_raw(sf.data("MTP.hnorm"), sf.meta("MTP.hnorm").nbytes));
                mtp.hc_head.norm = static_cast<uint16_t*>(upload_raw(sf.data("MTP.hc_head_norm"), sf.meta("MTP.hc_head_norm").nbytes));
                mtp.hc_head.down = upload_sj4(sf, "MTP.hc_head_down");
                mtp.hc_head.up   = upload_sj4(sf, "MTP.hc_head_up");
                load_qwen4_block(sf, "MTP.", mtp.block, false, false);
                mtp.block.full_idx = num_full_layers; // QSA slot index for MTP
            }
            if (!cfg.ple_source_path.empty()) {
                std::string cache_dir = get_cache_dir();
                std::filesystem::create_directories(cache_dir);
                if (ple_reader.open(cfg.ple_source_path, cache_dir)) {
                    std::fprintf(stderr, "[strixjet] mmap PLE N-gram table: %s\n", cfg.ple_source_path.c_str());
                } else {
                    std::fprintf(stderr, "[strixjet] WARNING: could not open PLE table %s\n", cfg.ple_source_path.c_str());
                }
            }
        } else {
            d_final_norm = static_cast<uint16_t*>(upload_raw(sf.data("final_norm"), sf.meta("final_norm").nbytes));
            for (int l = 0; l < cfg.n_layers; ++l) {
                auto& L = layers[l];
                std::string dp = "L" + std::to_string(l) + ".";
                L.is_linear = (l < static_cast<int>(cfg.layer_is_linear.size()) && cfg.layer_is_linear[l] != 0);
                L.sliding_window = (cfg.sliding_window > 0 && l < static_cast<int>(cfg.sw_pattern.size()) && cfg.sw_pattern[l])
                                   ? cfg.sliding_window : 0;

                L.attn_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "attn_norm"), sf.meta(dp + "attn_norm").nbytes));
                if (sf.has(dp + "post_attn_norm"))
                    L.post_attn_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "post_attn_norm"), sf.meta(dp + "post_attn_norm").nbytes));
                L.ffn_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "ffn_norm"), sf.meta(dp + "ffn_norm").nbytes));
                if (sf.has(dp + "post_ffn_norm"))
                    L.post_ffn_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "post_ffn_norm"), sf.meta(dp + "post_ffn_norm").nbytes));

                if (L.is_linear) {
                    L.lin_idx = num_lin_layers++;
                    L.dn_qkv = upload_sj4(sf, dp + "dn_qkv");
                    L.dn_z   = upload_sj4(sf, dp + "dn_z");
                    L.dn_out = upload_sj4(sf, dp + "dn_out");
                    L.dn_conv_w  = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_conv_w"), sf.meta(dp + "dn_conv_w").nbytes));
                    L.dn_in_a    = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_in_a"), sf.meta(dp + "dn_in_a").nbytes));
                    L.dn_in_b    = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_in_b"), sf.meta(dp + "dn_in_b").nbytes));
                    L.dn_A_log   = static_cast<float*>(upload_raw(sf.data(dp + "dn_A_log"), sf.meta(dp + "dn_A_log").nbytes));
                    L.dn_dt_bias = static_cast<uint16_t*>(upload_raw(sf.data(dp + "dn_dt_bias"), sf.meta(dp + "dn_dt_bias").nbytes));
                    L.dn_norm_w  = static_cast<float*>(upload_raw(sf.data(dp + "dn_norm_w"), sf.meta(dp + "dn_norm_w").nbytes));
                } else {
                    L.full_idx = num_full_layers++;
                    L.q_proj = upload_sj4(sf, dp + "q_proj", dp + "q_bias");
                    L.k_proj = upload_sj4(sf, dp + "k_proj", dp + "k_bias");
                    L.v_proj = upload_sj4(sf, dp + "v_proj", dp + "v_bias");
                    L.o_proj = upload_sj4(sf, dp + "o_proj");
                    if (sf.has(dp + "attn_gate")) L.attn_gate = upload_sj4(sf, dp + "attn_gate");
                    if (sf.has(dp + "q_norm")) L.q_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "q_norm"), sf.meta(dp + "q_norm").nbytes));
                    if (sf.has(dp + "k_norm")) L.k_norm = static_cast<uint16_t*>(upload_raw(sf.data(dp + "k_norm"), sf.meta(dp + "k_norm").nbytes));
                }
                L.gate_proj = upload_sj4(sf, dp + "gate_proj");
                L.up_proj   = upload_sj4(sf, dp + "up_proj");
                L.down_proj = upload_sj4(sf, dp + "down_proj");
            }
        }

        // Allocate KV cache + DeltaNet state
        if (num_full_layers > 0) {
            size_t kv_bytes = static_cast<size_t>(num_full_layers) * max_ctx * cfg.n_kv_heads * cfg.head_dim * sizeof(uint16_t);
            HIP_CHECK(hipMalloc(&d_k_cache, kv_bytes));
            HIP_CHECK(hipMalloc(&d_v_cache, kv_bytes));
        }
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        int dn_v_dim = cfg.dn_v_heads * cfg.dn_head_dim;
        if (num_lin_layers > 0) {
            size_t s_bytes = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
            size_t c_bytes = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
            HIP_CHECK(hipMalloc(&d_dn_state, s_bytes));
            HIP_CHECK(hipMalloc(&d_dn_conv,  c_bytes));
            if (is_qwen4) {
                HIP_CHECK(hipMalloc(&d_dn_state_bak, s_bytes));
                HIP_CHECK(hipMalloc(&d_dn_conv_bak,  c_bytes));
                HIP_CHECK(hipMalloc(&d_dn_qkv_save, static_cast<size_t>(num_lin_layers) * MAX_VERIFY * dn_c * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_dn_a_save,   static_cast<size_t>(num_lin_layers) * MAX_VERIFY * cfg.dn_v_heads * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_dn_b_save,   static_cast<size_t>(num_lin_layers) * MAX_VERIFY * cfg.dn_v_heads * sizeof(uint16_t)));
            }
        }

        // Allocate activation buffers
        int H = cfg.hidden_size;
        int HC = std::max(cfg.hc_count, 1);
        int hc_dim = HC * H;
        int inter = std::max({cfg.intermediate_size, cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size, 1});
        int q_dim = cfg.n_heads * cfg.head_dim;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        int max_k_pad = static_cast<int>(sj4_pad128(std::max({H, hc_dim, inter, q_dim, dn_v_dim, 2 * H})));
        int q_raw_dim = std::max({q_dim * (cfg.attn_gate_in_q ? 2 : 1), dn_c + dn_v_dim, 1});
        int attn_buf_dim = std::max({q_dim, dn_v_dim, 1});

        HIP_CHECK(hipMalloc(&d_tokens, MAX_CHUNK * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_pos_var, sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_h, static_cast<size_t>(MAX_CHUNK) * H * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_norm, static_cast<size_t>(MAX_CHUNK) * H * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_q_raw, static_cast<size_t>(MAX_CHUNK) * q_raw_dim * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_q, static_cast<size_t>(MAX_CHUNK) * q_dim * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_g, static_cast<size_t>(MAX_CHUNK) * std::max({q_dim, dn_v_dim, 1}) * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_k, static_cast<size_t>(MAX_CHUNK) * kv_dim * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_v, static_cast<size_t>(MAX_CHUNK) * kv_dim * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_attn_out, static_cast<size_t>(MAX_CHUNK) * attn_buf_dim * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_proj_out, static_cast<size_t>(MAX_CHUNK) * H * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_mlp_g, static_cast<size_t>(MAX_CHUNK) * inter * sizeof(uint16_t)));
        HIP_CHECK(hipMalloc(&d_mlp_u, static_cast<size_t>(MAX_CHUNK) * inter * sizeof(uint16_t)));
        if (num_lin_layers > 0) {
            HIP_CHECK(hipMalloc(&d_dn_qkv_in, static_cast<size_t>(MAX_CHUNK) * dn_c * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_dn_qkv, static_cast<size_t>(MAX_CHUNK) * dn_c * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_dn_o_f32, static_cast<size_t>(MAX_CHUNK) * dn_v_dim * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_dn_ba,  static_cast<size_t>(MAX_CHUNK) * 2 * cfg.dn_v_heads * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_dn_a,   static_cast<size_t>(MAX_CHUNK) * cfg.dn_v_heads * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_dn_b,   static_cast<size_t>(MAX_CHUNK) * cfg.dn_v_heads * sizeof(uint16_t)));
        }

        if (is_qwen4) {
            HIP_CHECK(hipMalloc(&d_res_hc, static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_hc_xn,  static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_hc_lo,  static_cast<size_t>(MAX_CHUNK) * cfg.hc_lowrank * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_hc_gate, static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(uint16_t)));
            HIP_CHECK(hipMalloc(&d_hc_inject, static_cast<size_t>(MAX_CHUNK) * HC * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_sh_out, static_cast<size_t>(MAX_CHUNK) * H * sizeof(uint16_t)));

            if (cfg.ple_layer >= 0) {
                int ple_dim = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram * cfg.ple_head_dim;
                HIP_CHECK(hipMalloc(&d_ple_emb, static_cast<size_t>(MAX_CHUNK) * ple_dim * sizeof(uint16_t)));
                HIP_CHECK(hipHostMalloc(&h_ple_emb, static_cast<size_t>(MAX_CHUNK) * ple_dim * sizeof(uint16_t), hipHostMallocDefault));
                HIP_CHECK(hipMalloc(&d_ple_key, static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_ple_val, static_cast<size_t>(MAX_CHUNK) * H * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_ple_gated, static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_ple_nc, static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_ple_conv_state, static_cast<size_t>(9) * hc_dim * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_ple_conv_bak,   static_cast<size_t>(9) * hc_dim * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_ple_nc_save,    static_cast<size_t>(MAX_VERIFY) * hc_dim * sizeof(float)));
            }

            // QSA Indexer buffers
            num_qsa_layers = num_full_layers + (mtp.present ? 1 : 0);
            if (cfg.indexer_head_dim > 0 && num_qsa_layers > 0) {
                HIP_CHECK(hipMalloc(&d_idx_k_ring, static_cast<size_t>(num_qsa_layers) * 4096 * cfg.indexer_head_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_idx_k_pool, static_cast<size_t>(num_qsa_layers) * (max_ctx / 4) * cfg.indexer_head_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_idx_q_raw,  static_cast<size_t>(MAX_CHUNK) * cfg.indexer_n_heads * cfg.indexer_head_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_idx_q,      static_cast<size_t>(MAX_CHUNK) * cfg.indexer_n_heads * cfg.indexer_head_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_idx_k_raw,  static_cast<size_t>(MAX_CHUNK) * cfg.indexer_head_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_qsa_top_blocks, static_cast<size_t>(MAX_CHUNK) * QSA_K_SEL * sizeof(int32_t)));
            }

            // MoE buffers
            int topk = std::max(cfg.num_experts_per_tok, 1);
            int max_slots = MAX_CHUNK * topk;
            int max_tiles = cfg.num_experts + max_slots / 64 + 64;
            HIP_CHECK(hipMalloc(&d_topk_idx, static_cast<size_t>(max_slots) * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_topk_w,   static_cast<size_t>(max_slots) * sizeof(float)));
            HIP_CHECK(hipHostMalloc(&h_topk_idx, static_cast<size_t>(max_slots) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_topk_w,   static_cast<size_t>(max_slots) * sizeof(float), hipHostMallocDefault));
            HIP_CHECK(hipMalloc(&d_moe_act_h, static_cast<size_t>(MAX_CHUNK) * (topk + 1) * cfg.moe_intermediate_size * sizeof(__half)));
            HIP_CHECK(hipMalloc(&d_moe_y_f32, static_cast<size_t>(MAX_CHUNK) * H * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_tile_exp,   static_cast<size_t>(max_tiles) * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_tile_beg,   static_cast<size_t>(max_tiles) * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_tile_len,   static_cast<size_t>(max_tiles) * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_sorted_tok, static_cast<size_t>(max_slots) * sizeof(int32_t)));
            HIP_CHECK(hipMalloc(&d_sorted_w,   static_cast<size_t>(max_slots) * sizeof(float)));
            HIP_CHECK(hipHostMalloc(&h_tile_exp,   static_cast<size_t>(max_tiles) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_tile_beg,   static_cast<size_t>(max_tiles) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_tile_len,   static_cast<size_t>(max_tiles) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_sorted_tok, static_cast<size_t>(max_slots) * sizeof(int32_t), hipHostMallocDefault));
            HIP_CHECK(hipHostMalloc(&h_sorted_w,   static_cast<size_t>(max_slots) * sizeof(float), hipHostMallocDefault));

            // MTP buffers
            if (mtp.present) {
                size_t mkv = static_cast<size_t>(max_ctx) * cfg.n_kv_heads * cfg.head_dim * sizeof(uint16_t);
                HIP_CHECK(hipMalloc(&d_mtp_k_cache, mkv));
                HIP_CHECK(hipMalloc(&d_mtp_v_cache, mkv));
                HIP_CHECK(hipMalloc(&d_mtp_h_trunk, static_cast<size_t>(hc_dim) * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_mtp_h_cur,   static_cast<size_t>(hc_dim) * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_mtp_eh_in,   static_cast<size_t>(MAX_CHUNK) * HC * 2 * H * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_mtp_res_hc,  static_cast<size_t>(MAX_CHUNK) * hc_dim * sizeof(uint16_t)));
                HIP_CHECK(hipMalloc(&d_mtp_margin,  sizeof(float)));
                HIP_CHECK(hipHostMalloc(&h_mtp_margin, sizeof(float), hipHostMallocDefault));
                HIP_CHECK(hipMalloc(&d_mtp_pos_var, sizeof(int32_t)));
            }
        }

        HIP_CHECK(hipMalloc(&d_sj4_xh, static_cast<size_t>(MAX_CHUNK) * std::max(HC, 1) * max_k_pad * sizeof(__half)));
        HIP_CHECK(hipMalloc(&d_splitk_buf, static_cast<size_t>(16) * MAX_VERIFY * 4096 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_router_logits, static_cast<size_t>(MAX_CHUNK) * 512 * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_sh_gate_scale, MAX_VERIFY * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_logits, static_cast<size_t>(MAX_VERIFY) * cfg.vocab_size * sizeof(float)));
        HIP_CHECK(hipMalloc(&d_argmax, MAX_VERIFY * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_argmax, MAX_VERIFY * sizeof(int32_t), hipHostMallocDefault));
        HIP_CHECK(hipMalloc(&d_topk64_ids, MAX_VERIFY * 64 * sizeof(int32_t)));
        HIP_CHECK(hipMalloc(&d_topk64_vals, MAX_VERIFY * 64 * sizeof(float)));
        HIP_CHECK(hipHostMalloc(&h_topk64_ids, MAX_VERIFY * 64 * sizeof(int32_t), hipHostMallocDefault));
        HIP_CHECK(hipHostMalloc(&h_topk64_vals, MAX_VERIFY * 64 * sizeof(float), hipHostMallocDefault));
        HIP_CHECK(hipMalloc(&d_kv_snap_q, static_cast<size_t>(KV_SNAP_CHUNK) * cfg.n_kv_heads * cfg.head_dim));
        HIP_CHECK(hipMalloc(&d_kv_snap_s, static_cast<size_t>(KV_SNAP_CHUNK) * cfg.n_kv_heads * sizeof(uint16_t)));

        reset();
        std::fprintf(stderr, "[strixjet] loaded arch=%s L=%d (full=%d lin=%d) H=%d Q=%d KV=%d D=%d E=%d/%d V=%d mtp=%d ctx=%d\n",
                     cfg.arch.c_str(), cfg.n_layers, num_full_layers, num_lin_layers,
                     cfg.hidden_size, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                     cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size,
                     mtp.present ? 1 : 0, max_ctx);
    }

    ~StrixJetEngine() {
        for (int t = 0; t <= MAX_VERIFY; ++t) if (graph_exec[t]) (void)hipGraphExecDestroy(graph_exec[t]);
        if (mtp_graph_exec) (void)hipGraphExecDestroy(mtp_graph_exec);
        for (auto& kv : snapshots) if (kv.second.h_blob) std::free(kv.second.h_blob);
        for (void* p : weight_allocs) (void)hipFree(p);
        auto fre = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        auto hfre = [](auto*& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };
        fre(d_k_cache); fre(d_v_cache); fre(d_dn_state); fre(d_dn_conv); fre(d_ple_conv_state);
        fre(d_dn_state_bak); fre(d_dn_conv_bak); fre(d_ple_conv_bak);
        fre(d_dn_qkv_save); fre(d_dn_a_save); fre(d_dn_b_save); fre(d_ple_nc_save);
        fre(d_idx_k_ring); fre(d_idx_k_pool); fre(d_idx_q_raw); fre(d_idx_q); fre(d_idx_k_raw);
        fre(d_qsa_scores); fre(d_qsa_top_blocks);
        fre(d_mtp_k_cache); fre(d_mtp_v_cache); fre(d_mtp_h_trunk); fre(d_mtp_h_cur);
        fre(d_mtp_eh_in); fre(d_mtp_res_hc); fre(d_mtp_margin); hfre(h_mtp_margin); fre(d_mtp_pos_var);
        fre(d_tokens); fre(d_pos_var); fre(d_h); fre(d_norm); fre(d_res_hc); fre(d_hc_xn);
        fre(d_hc_lo); fre(d_hc_gate); fre(d_hc_inject); fre(d_ple_emb); hfre(h_ple_emb);
        fre(d_ple_key); fre(d_ple_val); fre(d_ple_gated); fre(d_ple_nc);
        fre(d_q_raw); fre(d_q); fre(d_g); fre(d_k); fre(d_v); fre(d_attn_out); fre(d_proj_out);
        fre(d_mlp_g); fre(d_mlp_u); fre(d_sh_out); fre(d_dn_qkv_in); fre(d_dn_qkv); fre(d_dn_o_f32);
        fre(d_dn_ba); fre(d_dn_a); fre(d_dn_b);
        fre(d_topk_idx); fre(d_topk_w); hfre(h_topk_idx); hfre(h_topk_w);
        fre(d_moe_act_h); fre(d_moe_y_f32);
        fre(d_tile_exp); fre(d_tile_beg); fre(d_tile_len); fre(d_sorted_tok); fre(d_sorted_w);
        hfre(h_tile_exp); hfre(h_tile_beg); hfre(h_tile_len); hfre(h_sorted_tok); hfre(h_sorted_w);
        fre(d_sj4_xh); fre(d_splitk_buf); fre(d_router_logits); fre(d_sh_gate_scale);
        fre(d_logits); fre(d_argmax); hfre(h_argmax);
        fre(d_topk64_ids); fre(d_topk64_vals); hfre(h_topk64_ids); hfre(h_topk64_vals);
        fre(d_kv_snap_q); fre(d_kv_snap_s);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void reset() {
        cur_pos = 0;
        mtp_pos = 0;
        mtp_drafted_pos = -1;
        mtp_drafted_tok = -1;
        last_argmax_id = -1;
        prev_tok[0] = -1;
        prev_tok[1] = -1;
        has_mtp_h = false;
        if (num_lin_layers > 0) {
            int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
            HIP_CHECK(hipMemsetAsync(d_dn_state, 0, static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float), stream));
            HIP_CHECK(hipMemsetAsync(d_dn_conv,  0, static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t), stream));
        }
        if (d_ple_conv_state) {
            HIP_CHECK(hipMemsetAsync(d_ple_conv_state, 0, static_cast<size_t>(9) * cfg.hc_count * cfg.hidden_size * sizeof(float), stream));
        }
    }

    void ensure_qsa_scores(size_t n_floats) {
        size_t bytes = n_floats * sizeof(float);
        if (bytes > qsa_scores_cap) {
            if (d_qsa_scores) HIP_CHECK(hipFree(d_qsa_scores));
            HIP_CHECK(hipMalloc(&d_qsa_scores, bytes));
            qsa_scores_cap = bytes;
        }
    }

    void run_sj4_limit(const Sj4Weight& w, const uint16_t* x_bf16, uint16_t* y_bf16, float* y_f32,
                       int T, int N_limit, bool reuse_xh = false) {
        if (!reuse_xh) {
            hipLaunchKernelGGL(k_sj4_in_fwht128, dim3(w.K_pad / 128, T), dim3(32), 0, stream,
                               x_bf16, d_sj4_xh, T, w.K, w.K_pad);
        }
        int N_eff = (N_limit > 0 && N_limit < w.N) ? N_limit : w.N;
        int N_pad_eff = static_cast<int>(sj4_pad128(N_eff));
        int ng = N_pad_eff / 128;
        // Use Split-K when T <= 9 and small N leaves CUs idle (saturates all 40 CUs on gfx1151!)
        static const bool allow_splitk = !(std::getenv("SJ_SPLITK") && std::atoi(std::getenv("SJ_SPLITK")) == 0);
        int split_k = 1;
        if (allow_splitk && T <= 9 && ng < 32 && N_pad_eff <= 4096 && w.K_pad >= 512) {
            int max_sk = std::min(16, w.K_pad / 256);
            int target_sk = (32 + ng - 1) / ng;
            split_k = std::min(max_sk, std::max(1, target_sk));
        }
        if (T <= 9 && split_k > 1) {
            if (T == 1) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<1>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, 1, N_pad_eff, w.K_pad, split_k);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<4>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, N_pad_eff, w.K_pad, split_k);
            } else if (T <= 6) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<6>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, N_pad_eff, w.K_pad, split_k);
            } else {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<9>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, N_pad_eff, w.K_pad, split_k);
            }
            hipLaunchKernelGGL(k_sj4_splitk_reduce_fwht, dim3(ng, T), dim3(32), 0, stream,
                               d_splitk_buf, w.scales, w.bias, y_bf16, y_f32, T, N_eff, N_pad_eff, split_k);
        } else if (T == 1) {
            hipLaunchKernelGGL((k_sj4_gemv_ilp<1, 4>), dim3(ng), dim3(256), 0, stream,
                               w.packed, w.scales, d_sj4_xh, w.bias, y_bf16, y_f32, 1, N_eff, N_pad_eff, w.K_pad);
        } else if (T <= 4) {
            hipLaunchKernelGGL((k_sj4_gemv_ilp<4, 4>), dim3(ng), dim3(256), 0, stream,
                               w.packed, w.scales, d_sj4_xh, w.bias, y_bf16, y_f32, T, N_eff, N_pad_eff, w.K_pad);
        } else if (T <= 6) {
            hipLaunchKernelGGL((k_sj4_gemv_ilp<6, 4>), dim3(ng), dim3(256), 0, stream,
                               w.packed, w.scales, d_sj4_xh, w.bias, y_bf16, y_f32, T, N_eff, N_pad_eff, w.K_pad);
        } else if (T <= 9) {
            hipLaunchKernelGGL((k_sj4_gemv_ilp<9, 4>), dim3(ng), dim3(256), 0, stream,
                               w.packed, w.scales, d_sj4_xh, w.bias, y_bf16, y_f32, T, N_eff, N_pad_eff, w.K_pad);
        } else {
            hipLaunchKernelGGL(k_sj4_gemm_wmma, dim3(ng, (T + 63) / 64), dim3(256), 0, stream,
                               w.packed, w.scales, d_sj4_xh, w.bias, y_bf16, y_f32, T, N_eff, N_pad_eff, w.K_pad);
        }
    }

    void run_sj4(const Sj4Weight& w, const uint16_t* x_bf16, uint16_t* y_bf16, float* y_f32, int T, bool reuse_xh = false) {
        run_sj4_limit(w, x_bf16, y_bf16, y_f32, T, w.N, reuse_xh);
    }

    // Fused SJ4 Split-K projection + HC 4-Stream Combine (eliminates 40x k_hc_combine_bf16 + d_proj_out round-trip!)
    void run_sj4_hc_combine(const Sj4Weight& w, const uint16_t* x_bf16, uint16_t* res_hc, uint16_t* scratch_bf16,
                            int T, bool reuse_xh = false) {
        int H = cfg.hidden_size;
        int HC = cfg.hc_count;
        int ng = w.N_pad / 128;
        static const bool allow_splitk = !(std::getenv("SJ_SPLITK") && std::atoi(std::getenv("SJ_SPLITK")) == 0);
        int split_k = 1;
        if (allow_splitk && T <= 9 && ng < 32 && w.N == H && (H & 127) == 0 && w.N_pad <= 4096 && w.K_pad >= 512) {
            int max_sk = std::min(16, w.K_pad / 256);
            int target_sk = (32 + ng - 1) / ng;
            split_k = std::min(max_sk, std::max(1, target_sk));
        }
        if (T <= 9 && split_k > 1) {
            if (!reuse_xh) {
                hipLaunchKernelGGL(k_sj4_in_fwht128, dim3(w.K_pad / 128, T), dim3(32), 0, stream,
                                   x_bf16, d_sj4_xh, T, w.K, w.K_pad);
            }
            if (T == 1) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<1>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, 1, w.N_pad, w.K_pad, split_k);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<4>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, w.N_pad, w.K_pad, split_k);
            } else if (T <= 6) {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<6>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, w.N_pad, w.K_pad, split_k);
            } else {
                hipLaunchKernelGGL((k_sj4_gemv_splitk<9>), dim3(ng, split_k), dim3(256), 0, stream,
                                   w.packed, d_sj4_xh, d_splitk_buf, T, w.N_pad, w.K_pad, split_k);
            }
            hipLaunchKernelGGL(k_sj4_splitk_reduce_hc_combine, dim3(ng, T), dim3(32), 0, stream,
                               d_splitk_buf, w.scales, w.bias, res_hc, d_hc_inject, T, HC, H, split_k);
            return;
        }
        run_sj4(w, x_bf16, scratch_bf16, nullptr, T, reuse_xh);
        hipLaunchKernelGGL(k_hc_combine_bf16, dim3(T * HC), dim3(256), 0, stream,
                           res_hc, scratch_bf16, d_hc_inject, T, HC, H);
    }

    // Prepare PLE N-gram embeddings on CPU from mmap'd table & upload to d_ple_emb
    // Parallelized across 32 work-stealing threads for T > 32 to saturate NVMe queue depth!
    void upload_ple_for_tokens(const int32_t* ids, int T) {
        if (!is_qwen4 || cfg.ple_layer < 0 || !ple_reader.is_open()) return;
        int n_gram = cfg.ple_ngram_size;
        int per_gram = cfg.ple_heads_per_ngram;
        int hd = cfg.ple_head_dim;
        int n_heads = (n_gram - 1) * per_gram;
        int ple_dim = n_heads * hd;

        auto do_range = [&](int t_beg, int t_end) {
            for (int t = t_beg; t < t_end; ++t) {
                int32_t ctx[4] = {};
                ctx[0] = ids[t];
                bool cut = false;
                for (int s = 1; s < n_gram; ++s) {
                    int32_t pt = cut ? -1 : ((t >= s) ? ids[t - s] : prev_tok[2 - (s - t)]);
                    cut = cut || pt < 0 || pt == cfg.ple_eos_id;
                    ctx[s] = cut ? cfg.ple_eos_id : pt;
                }
                uint16_t* dst = h_ple_emb + static_cast<size_t>(t) * ple_dim;
                for (int n = 2; n <= n_gram; ++n) {
                    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_multipliers[0];
                    for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_multipliers[j];
                    int base = (n - 2) * per_gram;
                    for (int g = 0; g < per_gram; ++g) {
                        int h_i = base + g;
                        int64_t row = static_cast<int64_t>(mixed % static_cast<uint64_t>(cfg.ple_head_vocab_sizes[h_i]))
                                      + cfg.ple_head_offsets[h_i];
                        ple_reader.lookup_row_bf16(row, dst + h_i * hd);
                    }
                }
            }
        };

        if (T > 32) {
            ple_pool.parallel_for(T, 8, do_range);
        } else {
            do_range(0, T);
        }
        HIP_CHECK(hipMemcpyAsync(d_ple_emb, h_ple_emb, static_cast<size_t>(T) * ple_dim * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, stream));
    }

    void advance_prev_tok(const int32_t* ids, int n_keep) {
        if (n_keep >= 2) {
            prev_tok[0] = ids[n_keep - 2];
            prev_tok[1] = ids[n_keep - 1];
        } else if (n_keep == 1) {
            prev_tok[0] = prev_tok[1];
            prev_tok[1] = ids[0];
        }
    }

    // ---- Qwen4 Hyper-Connection Mix (returns true if d_sj4_xh was populated with FWHT128(mixed_out)!) ----
    bool run_hc_mix(const HcWeights& hc, const uint16_t* res_hc, uint16_t* mixed_out, int T,
                    bool compute_inject, bool emit_xh = true) {
        int HC = cfg.hc_count;
        int H = cfg.hidden_size;
        int hc_dim = HC * H;
        float inv_hc = 1.0f / static_cast<float>(HC);

        if (T <= 9 && cfg.hc_lowrank <= 256 && cfg.hc_lowrank == hc.down.N_pad &&
            (H & 127) == 0 && (cfg.hc_lowrank & 127) == 0) {
            // Ultra-fused decode/verify path: 9 kernels -> 4 kernels TOTAL (including hc.inject AND output FWHT128!)
            hipLaunchKernelGGL(k_hc_norm_fwht128, dim3(T * HC), dim3(256), 0, stream,
                               res_hc, hc.norm, d_hc_xn, d_sj4_xh, T, HC, H, cfg.rms_norm_eps);

            int ng_dn = hc.down.N_pad / 128;
            int split_k = std::min(16, hc.down.K_pad / 256);
            bool do_inj = (compute_inject && hc.inject != nullptr);
            int extra_y = do_inj ? ((HC + ng_dn - 1) / ng_dn) : 0;
            const uint16_t* inj_w = do_inj ? hc.inject : nullptr;
            if (T == 1) {
                hipLaunchKernelGGL((k_hc_down_splitk_and_inject<1>), dim3(ng_dn, split_k + extra_y), dim3(256), 0, stream,
                                   hc.down.packed, d_sj4_xh, d_splitk_buf, d_hc_xn, inj_w, d_hc_inject,
                                   1, hc.down.N_pad, hc.down.K_pad, split_k, HC, hc_dim, inv_hc);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_hc_down_splitk_and_inject<4>), dim3(ng_dn, split_k + extra_y), dim3(256), 0, stream,
                                   hc.down.packed, d_sj4_xh, d_splitk_buf, d_hc_xn, inj_w, d_hc_inject,
                                   T, hc.down.N_pad, hc.down.K_pad, split_k, HC, hc_dim, inv_hc);
            } else if (T <= 6) {
                hipLaunchKernelGGL((k_hc_down_splitk_and_inject<6>), dim3(ng_dn, split_k + extra_y), dim3(256), 0, stream,
                                   hc.down.packed, d_sj4_xh, d_splitk_buf, d_hc_xn, inj_w, d_hc_inject,
                                   T, hc.down.N_pad, hc.down.K_pad, split_k, HC, hc_dim, inv_hc);
            } else {
                hipLaunchKernelGGL((k_hc_down_splitk_and_inject<9>), dim3(ng_dn, split_k + extra_y), dim3(256), 0, stream,
                                   hc.down.packed, d_sj4_xh, d_splitk_buf, d_hc_xn, inj_w, d_hc_inject,
                                   T, hc.down.N_pad, hc.down.K_pad, split_k, HC, hc_dim, inv_hc);
            }
            // Write FWHT128'd hc_lo into d_hc_lo (separate from d_sj4_xh so k_hc_up_collapse_fused can write d_sj4_xh race-free!)
            __half* lo_xh = reinterpret_cast<__half*>(d_hc_lo);
            hipLaunchKernelGGL(k_hc_down_reduce_silu_fwht, dim3(ng_dn, T), dim3(32), 0, stream,
                               d_splitk_buf, hc.down.scales, lo_xh, T, hc.down.N_pad, split_k, inv_hc);

            __half* xh_dst = emit_xh ? d_sj4_xh : nullptr;
            if (T == 1) {
                hipLaunchKernelGGL((k_hc_up_collapse_fused<1>), dim3(H / 128), dim3(256), 0, stream,
                                   hc.up.packed, hc.up.scales, lo_xh, d_hc_xn, mixed_out, xh_dst, 1, HC, H, hc.up.K_pad);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_hc_up_collapse_fused<4>), dim3(H / 128), dim3(256), 0, stream,
                                   hc.up.packed, hc.up.scales, lo_xh, d_hc_xn, mixed_out, xh_dst, T, HC, H, hc.up.K_pad);
            } else if (T <= 6) {
                hipLaunchKernelGGL((k_hc_up_collapse_fused<6>), dim3(H / 128), dim3(256), 0, stream,
                                   hc.up.packed, hc.up.scales, lo_xh, d_hc_xn, mixed_out, xh_dst, T, HC, H, hc.up.K_pad);
            } else {
                hipLaunchKernelGGL((k_hc_up_collapse_fused<9>), dim3(H / 128), dim3(256), 0, stream,
                                   hc.up.packed, hc.up.scales, lo_xh, d_hc_xn, mixed_out, xh_dst, T, HC, H, hc.up.K_pad);
            }
            return emit_xh;
        }

        hipLaunchKernelGGL(k_hc_grouped_rmsnorm, dim3(T * HC), dim3(256), 0, stream,
                           res_hc, hc.norm, d_hc_xn, T, HC, H, cfg.rms_norm_eps);
        run_sj4(hc.down, d_hc_xn, d_hc_lo, nullptr, T, false);
        int64_t tot_lo = static_cast<int64_t>(T) * cfg.hc_lowrank;
        hipLaunchKernelGGL(k_hc_silu_scale_bf16, dim3(static_cast<unsigned>((tot_lo + 255) / 256)), dim3(256), 0, stream,
                           d_hc_lo, tot_lo, inv_hc);
        run_sj4(hc.up, d_hc_lo, d_hc_gate, nullptr, T, false);
        hipLaunchKernelGGL(k_hc_gate_collapse_bf16, dim3(T), dim3(256), 0, stream,
                           d_hc_xn, d_hc_gate, mixed_out, T, HC, H);
        if (compute_inject && hc.inject) {
            hipLaunchKernelGGL(k_bf16_gemm_tiled, dim3((HC + 7) / 8, (T + 15) / 16), dim3(256), 0, stream,
                               d_hc_xn, hc.inject, nullptr, d_hc_inject, T, HC, hc_dim, inv_hc);
        }
        return false;
    }

    // ---- Qwen4 Full GQA / QSA Attention Block ----
    void run_qwen4_full_attn(const LayerWeights& L, const uint16_t* x_in, uint16_t* out_bf16,
                             uint16_t* kc, uint16_t* vc, int qsa_slot,
                             int T, int pos_offset, const int32_t* pos_ptr, bool use_qsa_sparse,
                             bool reuse_xh = false, uint16_t* hc_res_combine = nullptr) {
        int H = cfg.hidden_size;
        int D = cfg.head_dim;

        // Share input FWHT128 across Q, K, V (and directly from run_hc_mix when reuse_xh=true!)
        run_sj4(L.q_proj, x_in, d_q_raw, nullptr, T, reuse_xh);
        run_sj4(L.k_proj, x_in, d_k,     nullptr, T, true);
        run_sj4(L.v_proj, x_in, d_v,     nullptr, T, true);

        hipLaunchKernelGGL(k_prep_q_rope_generic, dim3(T * cfg.n_heads), dim3(D), 0, stream,
                           d_q_raw, L.q_norm, d_q, d_g,
                           T, cfg.n_heads, D, cfg.rope_dim, cfg.rope_theta,
                           cfg.rms_norm_eps, 0, 1, 0, pos_offset, pos_ptr);
        hipLaunchKernelGGL(k_prep_kv_rope_generic, dim3(T * cfg.n_kv_heads), dim3(D), 0, stream,
                           d_k, d_v, L.k_norm, kc, vc,
                           T, cfg.n_kv_heads, D, cfg.rope_dim, cfg.rope_theta,
                           cfg.rms_norm_eps, 0, 0, pos_offset, pos_ptr);

        // Update QSA indexer pooled-key cache so long context (>2048) is always ready!
        bool has_qsa = (L.idx_k_proj != nullptr && d_idx_k_pool != nullptr);
        if (has_qsa) {
            int idx_d = cfg.indexer_head_dim;
            int idx_nh = cfg.indexer_n_heads;
            uint16_t* k_ring = d_idx_k_ring + static_cast<size_t>(qsa_slot) * 4096 * idx_d;
            uint16_t* k_pool = d_idx_k_pool + static_cast<size_t>(qsa_slot) * (max_ctx / 4) * idx_d;
            if (T >= 10) {
                hipLaunchKernelGGL(k_bf16_gemm_tiled, dim3((idx_d + 7) / 8, (T + 15) / 16), dim3(256), 0, stream,
                                   x_in, L.idx_k_proj, d_idx_k_raw, nullptr, T, idx_d, H, 1.0f);
            } else {
                hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(idx_d, T), dim3(128), 0, stream,
                                   x_in, L.idx_k_proj, d_idx_k_raw, T, idx_d, H);
            }
            hipLaunchKernelGGL(k_qsa_update_kpool, dim3(T), dim3(idx_d), 0, stream,
                               d_idx_k_raw, L.idx_k_norm, k_ring, k_pool,
                               T, idx_d, cfg.rope_dim, cfg.rope_theta, cfg.rms_norm_eps, pos_offset, pos_ptr);
            int max_new_b = (T + 3) / 4 + 1;
            hipLaunchKernelGGL(k_qsa_pool_blocks, dim3(max_new_b), dim3(idx_d), 0, stream,
                               k_ring, L.idx_k_norm, k_pool,
                               T, idx_d, cfg.rope_dim, cfg.rope_theta, cfg.rms_norm_eps, pos_offset, pos_ptr);

            if (use_qsa_sparse) {
                int max_pool = (pos_offset + T) >> 2;
                ensure_qsa_scores(static_cast<size_t>(T) * std::max(max_pool, 1));
                if (T >= 10) {
                    hipLaunchKernelGGL(k_bf16_gemm_tiled, dim3((idx_nh * idx_d + 7) / 8, (T + 15) / 16), dim3(256), 0, stream,
                                       x_in, L.idx_q_proj, d_idx_q_raw, nullptr, T, idx_nh * idx_d, H, 1.0f);
                } else {
                    hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(idx_nh * idx_d, T), dim3(128), 0, stream,
                                       x_in, L.idx_q_proj, d_idx_q_raw, T, idx_nh * idx_d, H);
                }
                hipLaunchKernelGGL(k_prep_q_rope_generic, dim3(T * idx_nh), dim3(idx_d), 0, stream,
                                   d_idx_q_raw, L.idx_q_norm, d_idx_q, nullptr,
                                   T, idx_nh, idx_d, cfg.rope_dim, cfg.rope_theta,
                                   cfg.rms_norm_eps, 0, 0, 0, pos_offset, pos_ptr);
                if (T >= 16 && pos_ptr == nullptr) {
                    hipLaunchKernelGGL(k_qsa_score_blocks_wmma, dim3((max_pool + 63) / 64, (T + 31) / 32), dim3(256), 0, stream,
                                       d_idx_q, k_pool, d_qsa_scores, T, max_pool, pos_offset);
                } else {
                    hipLaunchKernelGGL(k_qsa_score_blocks, dim3(max_pool, T), dim3(idx_d), 0, stream,
                                       d_idx_q, k_pool, d_qsa_scores, T, max_pool, pos_offset, pos_ptr);
                }
                hipLaunchKernelGGL(k_qsa_topk_blocks, dim3(T), dim3(256), 0, stream,
                                   d_qsa_scores, d_qsa_top_blocks, T, max_pool, QSA_K_SEL, pos_offset, pos_ptr);
                if (T >= 16 && pos_ptr == nullptr && (cfg.n_heads / cfg.n_kv_heads) == 8 && D == 256) {
                    hipLaunchKernelGGL(k_gqa_attn_qsa_grouped8, dim3(cfg.n_kv_heads, T), dim3(256), 0, stream,
                                       d_q, d_g, kc, vc, d_qsa_top_blocks, d_attn_out,
                                       T, cfg.n_heads, cfg.n_kv_heads, QSA_K_SEL, pos_offset);
                } else {
                    hipLaunchKernelGGL(k_gqa_attn_qsa, dim3(cfg.n_heads, T), dim3(256), 0, stream,
                                       d_q, d_g, kc, vc, d_qsa_top_blocks, d_attn_out,
                                       T, cfg.n_heads, cfg.n_kv_heads, D, QSA_K_SEL, pos_offset, pos_ptr);
                }
            } else {
                hipLaunchKernelGGL(k_gqa_attn_generic, dim3(cfg.n_heads, T), dim3(256), 0, stream,
                                   d_q, d_g, kc, vc, d_attn_out,
                                   T, cfg.n_heads, cfg.n_kv_heads, D, 0, pos_offset, pos_ptr);
            }
        } else {
            hipLaunchKernelGGL(k_gqa_attn_generic, dim3(cfg.n_heads, T), dim3(256), 0, stream,
                               d_q, d_g, kc, vc, d_attn_out,
                               T, cfg.n_heads, cfg.n_kv_heads, D, 0, pos_offset, pos_ptr);
        }

        if (hc_res_combine) {
            run_sj4_hc_combine(L.o_proj, d_attn_out, hc_res_combine, out_bf16, T, false);
        } else {
            run_sj4(L.o_proj, d_attn_out, out_bf16, nullptr, T, false);
        }
    }

    // ---- Qwen4 Sparse MoE + Shared Expert Block ----
    void run_qwen4_moe(const LayerWeights& L, const uint16_t* x_in, uint16_t* out_bf16, int T,
                       uint16_t* hc_res_combine = nullptr, bool reuse_xh = false) {
        int H = cfg.hidden_size;
        int E = cfg.num_experts;
        int topk = cfg.num_experts_per_tok;
        int moe_inter = cfg.moe_intermediate_size;
        int sh_inter = cfg.shared_expert_intermediate_size;

        // 1. Router + input FWHT128 (shared across ALL routed experts AND shared expert gate/up!)
        if (T >= 10) {
            hipLaunchKernelGGL(k_moe_router_logits_tiled, dim3((E + 7) / 8, (T + 15) / 16), dim3(256), 0, stream,
                               x_in, L.moe_gate_inp, d_router_logits, T, H, E);
            hipLaunchKernelGGL(k_moe_softmax_topk_fast, dim3(T), dim3(256), 0, stream,
                               d_router_logits, d_topk_idx, d_topk_w, T, E, topk);
            if (!reuse_xh) {
                hipLaunchKernelGGL(k_sj4_in_fwht128, dim3(H / 128, T), dim3(32), 0, stream,
                                   x_in, d_sj4_xh, T, H, H);
            }
            run_sj4(L.sh_gate, x_in, d_mlp_g, nullptr, T, true);
            run_sj4(L.sh_up,   x_in, d_mlp_u, nullptr, T, true);
        } else {
            // Decode / Verify path: 33-block BF16 parallel router (2x less DRAM!) + fused shared gate sigmoid!
            int rblocks = (E + 7) / 8 + 1;
            if (T == 1) {
                hipLaunchKernelGGL((k_moe_router_logits_decode_bf16<1>), dim3(rblocks), dim3(256), 0, stream,
                                   x_in, L.moe_gate_inp_bf16, L.sh_gate_inp, d_router_logits, d_sh_gate_scale, 1, H, E);
            } else if (T <= 4) {
                hipLaunchKernelGGL((k_moe_router_logits_decode_bf16<4>), dim3(rblocks), dim3(256), 0, stream,
                                   x_in, L.moe_gate_inp_bf16, L.sh_gate_inp, d_router_logits, d_sh_gate_scale, T, H, E);
            } else if (T <= 6) {
                hipLaunchKernelGGL((k_moe_router_logits_decode_bf16<6>), dim3(rblocks), dim3(256), 0, stream,
                                   x_in, L.moe_gate_inp_bf16, L.sh_gate_inp, d_router_logits, d_sh_gate_scale, T, H, E);
            } else {
                hipLaunchKernelGGL((k_moe_router_logits_decode_bf16<9>), dim3(rblocks), dim3(256), 0, stream,
                                   x_in, L.moe_gate_inp_bf16, L.sh_gate_inp, d_router_logits, d_sh_gate_scale, T, H, E);
            }
            hipLaunchKernelGGL(k_moe_softmax_topk_fast, dim3(T), dim3(256), 0, stream,
                               d_router_logits, d_topk_idx, d_topk_w, T, E, topk);
            if (!reuse_xh) {
                hipLaunchKernelGGL(k_sj4_in_fwht128, dim3(H / 128, T), dim3(32), 0, stream,
                                   x_in, d_sj4_xh, T, H, H);
            }

            if (sh_inter == moe_inter) {
                int n_slots = topk + 1;
                hipLaunchKernelGGL(k_sj4_moe_gate_up_silu_fwht, dim3(moe_inter / 128, n_slots, T), dim3(256), 0, stream,
                                   L.moe_gate.packed, L.moe_gate.scales, L.moe_up.packed, L.moe_up.scales,
                                   L.sh_gate.packed, L.sh_gate.scales, L.sh_up.packed, L.sh_up.scales,
                                   d_sj4_xh, d_topk_idx, d_moe_act_h, T, topk, n_slots, moe_inter, H);
                hipLaunchKernelGGL(k_sj4_moe_down_split, dim3(H / 128, n_slots, T), dim3(256), 0, stream,
                                   L.moe_down.packed, L.moe_down.scales, L.sh_down.packed, L.sh_down.scales,
                                   d_sh_gate_scale, d_moe_act_h, d_topk_idx, d_topk_w, d_splitk_buf,
                                   T, topk, n_slots, moe_inter, H);
                if (hc_res_combine) {
                    hipLaunchKernelGGL(k_sj4_moe_down_reduce_hc_combine, dim3(H / 128, T), dim3(32), 0, stream,
                                       d_splitk_buf, hc_res_combine, d_hc_inject, T, n_slots, cfg.hc_count, H);
                } else {
                    hipLaunchKernelGGL(k_sj4_moe_down_reduce_fwht, dim3(H / 128, T), dim3(32), 0, stream,
                                       d_splitk_buf, out_bf16, T, n_slots, H);
                }
            } else {
                run_sj4(L.sh_gate, x_in, d_mlp_g, nullptr, T, true);
                run_sj4(L.sh_up,   x_in, d_mlp_u, nullptr, T, true);
                hipLaunchKernelGGL(k_sj4_moe_gate_up_silu_fwht, dim3(moe_inter / 128, topk, T), dim3(256), 0, stream,
                                   L.moe_gate.packed, L.moe_gate.scales, L.moe_up.packed, L.moe_up.scales,
                                   nullptr, nullptr, nullptr, nullptr,
                                   d_sj4_xh, d_topk_idx, d_moe_act_h, T, topk, topk, moe_inter, H);
                hipLaunchKernelGGL(k_sj4_moe_down_split, dim3(H / 128, topk, T), dim3(256), 0, stream,
                                   L.moe_down.packed, L.moe_down.scales, nullptr, nullptr, nullptr,
                                   d_moe_act_h, d_topk_idx, d_topk_w, d_splitk_buf, T, topk, topk, moe_inter, H);
                hipLaunchKernelGGL(k_sj4_moe_down_reduce_fwht, dim3(H / 128, T), dim3(32), 0, stream,
                                   d_splitk_buf, out_bf16, T, topk, H);
                int64_t ts = static_cast<int64_t>(T) * sh_inter;
                hipLaunchKernelGGL(k_silu_mul_bf16, dim3(static_cast<unsigned>((ts + 255) / 256)), dim3(256), 0, stream,
                                   d_mlp_g, d_mlp_u, d_mlp_g, ts);
                run_sj4(L.sh_down, d_mlp_g, d_sh_out, nullptr, T, false);
                hipLaunchKernelGGL(k_add_gated_shared_expert, dim3(T), dim3(256), 0, stream,
                                   x_in, L.sh_gate_inp, d_sh_out, nullptr, out_bf16, T, H);
                if (hc_res_combine) {
                    hipLaunchKernelGGL(k_hc_combine_bf16, dim3(T * cfg.hc_count), dim3(256), 0, stream,
                                       hc_res_combine, out_bf16, d_hc_inject, T, cfg.hc_count, H);
                }
            }
            return;
        }
        {
            // Prefill path (T >= 10): bucket by expert ID -> Wave32 FP16 WMMA across all 40 CUs!
            int total_slots = T * topk;
            HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, total_slots * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipMemcpyAsync(h_topk_w,   d_topk_w,   total_slots * sizeof(float),   hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<int> counts(E, 0);
            for (int i = 0; i < total_slots; ++i) counts[h_topk_idx[i]]++;
            std::vector<int> offsets(E + 1, 0);
            for (int e = 0; e < E; ++e) offsets[e + 1] = offsets[e] + counts[e];
            std::vector<int> cur(offsets.begin(), offsets.end());
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < topk; ++k) {
                    int e = h_topk_idx[t * topk + k];
                    int p = cur[e]++;
                    h_sorted_tok[p] = t;
                    h_sorted_w[p] = h_topk_w[t * topk + k];
                }
            }
            int n_tiles = 0;
            for (int e = 0; e < E; ++e) {
                int c = counts[e];
                for (int off = 0; off < c; off += 64) {
                    h_tile_exp[n_tiles] = e;
                    h_tile_beg[n_tiles] = offsets[e] + off;
                    h_tile_len[n_tiles] = std::min(64, c - off);
                    n_tiles++;
                }
            }

            HIP_CHECK(hipMemcpyAsync(d_tile_exp,   h_tile_exp,   n_tiles * sizeof(int32_t),     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_tile_beg,   h_tile_beg,   n_tiles * sizeof(int32_t),     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_tile_len,   h_tile_len,   n_tiles * sizeof(int32_t),     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_sorted_tok, h_sorted_tok, total_slots * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_sorted_w,   h_sorted_w,   total_slots * sizeof(float),   hipMemcpyHostToDevice, stream));

            hipLaunchKernelGGL(k_sj4_moe_prefill_gate_up_wmma, dim3(moe_inter / 128, n_tiles), dim3(256), 0, stream,
                               L.moe_gate.packed, L.moe_gate.scales, L.moe_up.packed, L.moe_up.scales,
                               d_sj4_xh, d_tile_exp, d_tile_beg, d_tile_len, d_sorted_tok, d_moe_act_h, moe_inter, H);
            HIP_CHECK(hipMemsetAsync(d_moe_y_f32, 0, static_cast<size_t>(T) * H * sizeof(float), stream));
            hipLaunchKernelGGL(k_sj4_moe_prefill_down_wmma, dim3(H / 128, n_tiles), dim3(256), 0, stream,
                               L.moe_down.packed, L.moe_down.scales, d_moe_act_h,
                               d_tile_exp, d_tile_beg, d_tile_len, d_sorted_tok, d_sorted_w, d_moe_y_f32, moe_inter, H);

            int64_t ts = static_cast<int64_t>(T) * sh_inter;
            hipLaunchKernelGGL(k_silu_mul_bf16, dim3(static_cast<unsigned>((ts + 255) / 256)), dim3(256), 0, stream,
                               d_mlp_g, d_mlp_u, d_mlp_g, ts);
            run_sj4(L.sh_down, d_mlp_g, d_sh_out, nullptr, T, false);
            hipLaunchKernelGGL(k_add_gated_shared_expert, dim3(T), dim3(256), 0, stream,
                               x_in, L.sh_gate_inp, d_sh_out, d_moe_y_f32, out_bf16, T, H);
        }
    }

    // ---- Qwen4 Full Trunk Forward Body ----
    void emit_qwen4_forward_body(int T, int pos_offset, const int32_t* pos_ptr, bool all_logits,
                                 bool save_verify_inputs, bool use_qsa_sparse) {
        int H = cfg.hidden_size;
        int HC = cfg.hc_count;
        int hc_dim = HC * H;
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        int dn_v_dim = cfg.dn_v_heads * cfg.dn_head_dim;

        hipLaunchKernelGGL(k_embed_bf16, dim3(T), dim3(256), 0, stream, d_embed, d_tokens, d_h, T, cfg.vocab_size, H);
        int64_t tot_hc = static_cast<int64_t>(T) * hc_dim;
        hipLaunchKernelGGL(k_hc_init_bf16, dim3(static_cast<unsigned>((tot_hc + 255) / 256)), dim3(256), 0, stream,
                           d_h, d_res_hc, T, HC, H);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& L = layers[l];

            // Optional Layer 1 PLE N-gram injection (before HC attn mix!)
            if (L.has_ple && ple_reader.is_open()) {
                run_sj4(L.ple_key,   d_ple_emb, d_ple_key, nullptr, T, false);
                run_sj4(L.ple_value, d_ple_emb, d_ple_val, nullptr, T, true);
                hipLaunchKernelGGL(k_ple_gate_and_norm, dim3(T * HC), dim3(256), 0, stream,
                                   d_ple_key, d_ple_val, d_res_hc, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                   d_ple_gated, d_ple_nc, T, HC, H, cfg.rms_norm_eps);
                if (save_verify_inputs) {
                    HIP_CHECK(hipMemcpyAsync(d_ple_nc_save, d_ple_nc, static_cast<size_t>(T) * hc_dim * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream));
                }
                hipLaunchKernelGGL(k_ple_dilated_conv1d_add, dim3(hc_dim / 256), dim3(256), 0, stream,
                                   d_ple_nc, d_ple_gated, L.ple_conv_w, d_ple_conv_state, d_res_hc, T, hc_dim);
            }

            // Attention / DeltaNet HC Mix (also emits FWHT128(d_norm) -> d_sj4_xh!)
            bool attn_xh = run_hc_mix(L.hc_attn, d_res_hc, d_norm, T, true, true);

            if (L.is_linear) {
                uint16_t* cs = d_dn_conv + static_cast<size_t>(L.lin_idx) * 3 * dn_c;
                float*    ds = d_dn_state + static_cast<size_t>(L.lin_idx) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim;
                if (L.dn_qkv_z.packed && L.dn_beta_alpha && T <= MAX_VERIFY) {
                    // Ultra-fast fused decode/verify DeltaNet path (eliminates k_dn_split_qkv_z, k_dn_split_ba, 3x D2D memcpy, 2x FWHT128, AND k_hc_combine_bf16!)
                    run_sj4(L.dn_qkv_z, d_norm, d_q_raw, nullptr, T, attn_xh);
                    uint16_t* qkv_sv = save_verify_inputs ? (d_dn_qkv_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * dn_c) : nullptr;
                    uint16_t* a_sv   = save_verify_inputs ? (d_dn_a_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads) : nullptr;
                    uint16_t* b_sv   = save_verify_inputs ? (d_dn_b_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads) : nullptr;
                    hipLaunchKernelGGL(k_dn_ba_matvec_split, dim3(2 * cfg.dn_v_heads, T), dim3(128), 0, stream,
                                       d_norm, L.dn_beta_alpha, d_dn_b, d_dn_a, b_sv, a_sv, T, cfg.dn_v_heads, H);
                    hipLaunchKernelGGL(k_dn_conv1d_silu_strided, dim3((dn_c + 255) / 256), dim3(256), 0, stream,
                                       d_q_raw, L.dn_conv_w, cs, d_dn_qkv, qkv_sv, T, dn_c, dn_c + dn_v_dim);
                    hipLaunchKernelGGL(k_dn_recurrent_fast, dim3(cfg.dn_v_heads, 8), dim3(128), 0, stream,
                                       d_dn_qkv, d_dn_a, d_dn_b, L.dn_A_log, L.dn_dt_bias,
                                       ds, d_dn_o_f32, T, cfg.dn_k_heads, cfg.dn_v_heads,
                                       cfg.rms_norm_eps, cfg.dn_a_precomputed ? 1 : 0);
                    hipLaunchKernelGGL(k_dn_norm_gate_fwht128, dim3(cfg.dn_v_heads, T), dim3(32), 0, stream,
                                       d_dn_o_f32, d_q_raw, L.dn_norm_w, d_sj4_xh,
                                       cfg.dn_v_heads, dn_c + dn_v_dim, dn_c, cfg.rms_norm_eps, cfg.dn_gate_sigmoid ? 1 : 0);
                    run_sj4_hc_combine(L.dn_out, d_attn_out, d_res_hc, d_proj_out, T, true);
                } else {
                    if (L.dn_qkv_z.packed) {
                        run_sj4(L.dn_qkv_z, d_norm, d_q_raw, nullptr, T, attn_xh);
                        int64_t tot_qz = static_cast<int64_t>(T) * (dn_c + dn_v_dim);
                        hipLaunchKernelGGL(k_dn_split_qkv_z, dim3(static_cast<unsigned>((tot_qz + 255) / 256)), dim3(256), 0, stream,
                                           d_q_raw, d_dn_qkv_in, d_g, T, dn_c, dn_v_dim);
                    } else {
                        run_sj4(L.dn_qkv, d_norm, d_dn_qkv_in, nullptr, T, attn_xh);
                        run_sj4(L.dn_z,   d_norm, d_g,         nullptr, T, true);
                    }
                    if (L.dn_beta_alpha) {
                        if (T >= 10) {
                            hipLaunchKernelGGL(k_bf16_gemm_tiled, dim3((2 * cfg.dn_v_heads + 7) / 8, (T + 15) / 16), dim3(256), 0, stream,
                                               d_norm, L.dn_beta_alpha, d_dn_ba, nullptr, T, 2 * cfg.dn_v_heads, H, 1.0f);
                        } else {
                            hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(2 * cfg.dn_v_heads, T), dim3(128), 0, stream,
                                               d_norm, L.dn_beta_alpha, d_dn_ba, T, 2 * cfg.dn_v_heads, H);
                        }
                        int64_t tot_ba = static_cast<int64_t>(T) * 2 * cfg.dn_v_heads;
                        hipLaunchKernelGGL(k_dn_split_ba, dim3(static_cast<unsigned>((tot_ba + 255) / 256)), dim3(256), 0, stream,
                                           d_dn_ba, d_dn_b, d_dn_a, T, cfg.dn_v_heads);
                    } else {
                        hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                           d_norm, L.dn_in_a, d_dn_a, T, cfg.dn_v_heads, H);
                        hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                           d_norm, L.dn_in_b, d_dn_b, T, cfg.dn_v_heads, H);
                    }
                    if (save_verify_inputs) {
                        HIP_CHECK(hipMemcpyAsync(d_dn_qkv_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * dn_c,
                                                 d_dn_qkv_in, static_cast<size_t>(T) * dn_c * sizeof(uint16_t),
                                                 hipMemcpyDeviceToDevice, stream));
                        HIP_CHECK(hipMemcpyAsync(d_dn_a_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads,
                                                 d_dn_a, static_cast<size_t>(T) * cfg.dn_v_heads * sizeof(uint16_t),
                                                 hipMemcpyDeviceToDevice, stream));
                        HIP_CHECK(hipMemcpyAsync(d_dn_b_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads,
                                                 d_dn_b, static_cast<size_t>(T) * cfg.dn_v_heads * sizeof(uint16_t),
                                                 hipMemcpyDeviceToDevice, stream));
                    }
                    hipLaunchKernelGGL(k_dn_conv1d_silu_generic, dim3((dn_c + 255) / 256), dim3(256), 0, stream,
                                       d_dn_qkv_in, L.dn_conv_w, cs, d_dn_qkv, T, dn_c);
                    hipLaunchKernelGGL(k_dn_recurrent_fast, dim3(cfg.dn_v_heads, 8), dim3(128), 0, stream,
                                       d_dn_qkv, d_dn_a, d_dn_b, L.dn_A_log, L.dn_dt_bias,
                                       ds, d_dn_o_f32, T, cfg.dn_k_heads, cfg.dn_v_heads,
                                       cfg.rms_norm_eps, cfg.dn_a_precomputed ? 1 : 0);
                    hipLaunchKernelGGL(k_dn_norm_gate, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                       d_dn_o_f32, d_g, L.dn_norm_w, d_attn_out,
                                       cfg.dn_v_heads, cfg.rms_norm_eps, cfg.dn_gate_sigmoid ? 1 : 0);
                    run_sj4_hc_combine(L.dn_out, d_attn_out, d_res_hc, d_proj_out, T, false);
                }
            } else {
                uint16_t* kc = d_k_cache + static_cast<size_t>(L.full_idx) * max_ctx * cfg.n_kv_heads * cfg.head_dim;
                uint16_t* vc = d_v_cache + static_cast<size_t>(L.full_idx) * max_ctx * cfg.n_kv_heads * cfg.head_dim;
                run_qwen4_full_attn(L, d_norm, d_proj_out, kc, vc, L.full_idx, T, pos_offset, pos_ptr, use_qsa_sparse,
                                    attn_xh, d_res_hc);
            }

            // MoE HC Mix (also emits FWHT128(d_norm) -> d_sj4_xh!) -> MoE + Shared Expert -> Fused HC Combine!
            bool ffn_xh = run_hc_mix(L.hc_ffn, d_res_hc, d_norm, T, true, true);
            if (T <= MAX_VERIFY) {
                run_qwen4_moe(L, d_norm, d_proj_out, T, d_res_hc, ffn_xh);
            } else {
                run_qwen4_moe(L, d_norm, d_proj_out, T, nullptr, ffn_xh);
                hipLaunchKernelGGL(k_hc_combine_bf16, dim3(T * HC), dim3(256), 0, stream,
                                   d_res_hc, d_proj_out, d_hc_inject, T, HC, H);
            }
        }

        // Output HC Mixer -> lm_head -> argmax
        int n_log = all_logits ? T : 1;
        const uint16_t* h_last = all_logits ? d_res_hc : (d_res_hc + static_cast<int64_t>(T - 1) * hc_dim);
        bool out_xh = run_hc_mix(output_hc, h_last, d_norm, n_log, false, true);
        run_sj4(lm_head, d_norm, nullptr, d_logits, n_log, out_xh);
        hipLaunchKernelGGL(k_argmax_f32_batch, dim3(n_log), dim3(1024), 0, stream,
                           d_logits, n_log, cfg.vocab_size, d_argmax);
    }

    // ---- Built-in MTP (blk.40) Forward Pass ----
    void emit_mtp_body(const int32_t* d_tok_ptr, const uint16_t* d_h_in, int T, int pos_offset,
                       const int32_t* pos_ptr, bool compute_logits, int v_limit, bool use_qsa, bool extract_topk64) {
        int H = cfg.hidden_size;
        int HC = cfg.hc_count;
        int hc_dim = HC * H;

        hipLaunchKernelGGL(k_embed_bf16, dim3(T), dim3(256), 0, stream, d_embed, d_tok_ptr, d_h, T, cfg.vocab_size, H);
        hipLaunchKernelGGL(k_mtp_eh_concat_norm, dim3(T), dim3(256), 0, stream,
                           d_h, d_h_in, mtp.enorm, mtp.hnorm, d_mtp_eh_in, T, HC, H, cfg.rms_norm_eps);
        int te = T * HC;
        hipLaunchKernelGGL(k_bf16_gemm_tiled, dim3((H + 7) / 8, (te + 15) / 16), dim3(256), 0, stream,
                           d_mtp_eh_in, mtp.eh_proj, d_mtp_res_hc, nullptr, te, H, 2 * H, 1.0f);

        bool mtp_attn_xh = run_hc_mix(mtp.block.hc_attn, d_mtp_res_hc, d_norm, T, true, true);
        run_qwen4_full_attn(mtp.block, d_norm, d_proj_out, d_mtp_k_cache, d_mtp_v_cache,
                            mtp.block.full_idx, T, pos_offset, pos_ptr, use_qsa, mtp_attn_xh, d_mtp_res_hc);

        bool mtp_ffn_xh = run_hc_mix(mtp.block.hc_ffn, d_mtp_res_hc, d_norm, T, true, true);
        if (T <= MAX_VERIFY) {
            run_qwen4_moe(mtp.block, d_norm, d_proj_out, T, d_mtp_res_hc, mtp_ffn_xh);
        } else {
            run_qwen4_moe(mtp.block, d_norm, d_proj_out, T, nullptr, mtp_ffn_xh);
            hipLaunchKernelGGL(k_hc_combine_bf16, dim3(T * HC), dim3(256), 0, stream,
                               d_mtp_res_hc, d_proj_out, d_hc_inject, T, HC, H);
        }

        if (compute_logits) {
            bool mtp_out_xh = run_hc_mix(mtp.hc_head, d_mtp_res_hc + static_cast<int64_t>(T - 1) * hc_dim, d_norm, 1, false, true);
            int vl = (v_limit > 0 && v_limit < cfg.vocab_size) ? v_limit : cfg.vocab_size;
            run_sj4_limit(lm_head, d_norm, nullptr, d_logits, 1, vl, mtp_out_xh);
            if (extract_topk64) {
                hipLaunchKernelGGL(k_extract_topk64, dim3(1), dim3(1024), 0, stream,
                                   d_logits, cfg.vocab_size, vl, d_topk64_ids, d_topk64_vals);
            } else {
                hipLaunchKernelGGL(k_argmax_top2_margin, dim3(1), dim3(1024), 0, stream,
                                   d_logits, vl, d_argmax, d_mtp_margin);
            }
        }
    }

    // Runs T tokens of (tok_ids[0..T-1], h_trunk[0..T-1]) at MTP KV position pos_offset!
    void run_mtp_block(const int32_t* d_tok_ptr, const uint16_t* d_h_in, int T, int pos_offset,
                       bool compute_logits, int v_limit, bool extract_topk64 = false) {
        if (!mtp.present || T <= 0) return;
        bool use_qsa = (cfg.indexer_top_k > 0 && (pos_offset + T) > cfg.indexer_top_k);
        int vl = (v_limit > 0 && v_limit < cfg.vocab_size) ? v_limit : cfg.vocab_size;
        int tk_mode = extract_topk64 ? 1 : 0;

        // HIP-graphed fast path for T=1 MTP drafting from d_mtp_h_cur!
        if (use_graphs && T == 1 && compute_logits && !use_qsa && d_tok_ptr == d_tokens && d_h_in == d_mtp_h_cur) {
            HIP_CHECK(hipMemcpyAsync(d_mtp_pos_var, &pos_offset, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            if (!mtp_graph_exec || mtp_graph_vlimit != vl || mtp_graph_topk != tk_mode) {
                if (mtp_graph_exec) { (void)hipGraphExecDestroy(mtp_graph_exec); mtp_graph_exec = nullptr; }
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                emit_mtp_body(d_tokens, d_mtp_h_cur, 1, 0, d_mtp_pos_var, true, vl, false, extract_topk64);
                HIP_CHECK(hipStreamEndCapture(stream, &g));
                HIP_CHECK(hipGraphInstantiate(&mtp_graph_exec, g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
                mtp_graph_vlimit = vl;
                mtp_graph_topk = tk_mode;
            }
            HIP_CHECK(hipGraphLaunch(mtp_graph_exec, stream));
            return;
        }
        emit_mtp_body(d_tok_ptr, d_h_in, T, pos_offset, nullptr, compute_logits, vl, use_qsa, extract_topk64);
    }

    // ---- Standard (Non-Qwen4) Forward Body ----
    void emit_forward_body(int T, int pos_offset, const int32_t* pos_ptr, bool all_logits) {
        int H = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int D = cfg.head_dim;
        int ao = cfg.rms_norm_add_one ? 1 : 0;
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;

        hipLaunchKernelGGL(k_embed_bf16, dim3(T), dim3(256), 0, stream, d_embed, d_tokens, d_h, T, cfg.vocab_size, H);
        if (cfg.arch == "muse-glimmer") {
            hipLaunchKernelGGL(k_rmsnorm, dim3(T), dim3(256), 0, stream,
                               d_h, nullptr, d_h, T, H, cfg.rms_norm_eps, 0);
        }

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& L = layers[l];
            hipLaunchKernelGGL(k_rmsnorm, dim3(T), dim3(256), 0, stream,
                               d_h, L.attn_norm, d_norm, T, H, cfg.rms_norm_eps, ao);

            if (L.is_linear) {
                run_sj4(L.dn_qkv, d_norm, d_q_raw, nullptr, T, false);
                run_sj4(L.dn_z,   d_norm, d_g,     nullptr, T, true);
                hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                   d_norm, L.dn_in_a, d_dn_a, T, cfg.dn_v_heads, H);
                hipLaunchKernelGGL(k_tiny_bf16_matvec, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                   d_norm, L.dn_in_b, d_dn_b, T, cfg.dn_v_heads, H);
                uint16_t* cs = d_dn_conv + static_cast<size_t>(L.lin_idx) * 3 * dn_c;
                float*    ds = d_dn_state + static_cast<size_t>(L.lin_idx) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim;
                hipLaunchKernelGGL(k_dn_conv1d_silu_generic, dim3((dn_c + 255) / 256), dim3(256), 0, stream,
                                   d_q_raw, L.dn_conv_w, cs, d_dn_qkv, T, dn_c);
                hipLaunchKernelGGL(k_dn_recurrent_fast, dim3(cfg.dn_v_heads, 8), dim3(128), 0, stream,
                                   d_dn_qkv, d_dn_a, d_dn_b, L.dn_A_log, L.dn_dt_bias,
                                   ds, d_dn_o_f32, T, cfg.dn_k_heads, cfg.dn_v_heads,
                                   cfg.rms_norm_eps, 0);
                hipLaunchKernelGGL(k_dn_norm_gate, dim3(cfg.dn_v_heads, T), dim3(128), 0, stream,
                                   d_dn_o_f32, d_g, L.dn_norm_w, d_attn_out,
                                   cfg.dn_v_heads, cfg.rms_norm_eps, 0);
                run_sj4(L.dn_out, d_attn_out, d_proj_out, nullptr, T, false);
            } else {
                run_sj4(L.q_proj, d_norm, d_q_raw, nullptr, T, false);
                run_sj4(L.k_proj, d_norm, d_k,     nullptr, T, true);
                run_sj4(L.v_proj, d_norm, d_v,     nullptr, T, true);
                if (L.attn_gate.packed) run_sj4(L.attn_gate, d_norm, d_g, nullptr, T, true);

                uint16_t* kc = d_k_cache + static_cast<size_t>(L.full_idx) * max_ctx * cfg.n_kv_heads * D;
                uint16_t* vc = d_v_cache + static_cast<size_t>(L.full_idx) * max_ctx * cfg.n_kv_heads * D;
                const uint16_t* g_ptr = (L.attn_gate.packed || cfg.attn_gate_in_q) ? d_g : nullptr;
                int l_rope_dim = (cfg.arch == "muse-glimmer" && L.sliding_window == 0) ? 0 : cfg.rope_dim;
                int l_interleaved = (cfg.rope_interleaved || cfg.arch == "muse-glimmer") ? 1 : 0;

                hipLaunchKernelGGL(k_prep_q_rope_generic, dim3(T * cfg.n_heads), dim3(D), 0, stream,
                                   d_q_raw, L.q_norm, d_q, cfg.attn_gate_in_q ? d_g : nullptr,
                                   T, cfg.n_heads, D, l_rope_dim, cfg.rope_theta,
                                   cfg.rms_norm_eps, ao, cfg.attn_gate_in_q ? 1 : 0,
                                   l_interleaved, pos_offset, pos_ptr);
                hipLaunchKernelGGL(k_prep_kv_rope_generic, dim3(T * cfg.n_kv_heads), dim3(D), 0, stream,
                                   d_k, d_v, L.k_norm, kc, vc,
                                   T, cfg.n_kv_heads, D, l_rope_dim, cfg.rope_theta,
                                   cfg.rms_norm_eps, ao, l_interleaved, pos_offset, pos_ptr);
                hipLaunchKernelGGL(k_gqa_attn_generic, dim3(cfg.n_heads, T), dim3(256), 0, stream,
                                   d_q, g_ptr, kc, vc, d_attn_out,
                                   T, cfg.n_heads, cfg.n_kv_heads, D, L.sliding_window, pos_offset, pos_ptr);
                run_sj4(L.o_proj, d_attn_out, d_proj_out, nullptr, T, false);
            }

            if (L.post_attn_norm) {
                hipLaunchKernelGGL(k_rmsnorm, dim3(T), dim3(256), 0, stream,
                                   d_proj_out, L.post_attn_norm, d_proj_out, T, H, cfg.rms_norm_eps, ao);
            }
            int64_t th = static_cast<int64_t>(T) * H;
            hipLaunchKernelGGL(k_residual_add_bf16, dim3(static_cast<unsigned>((th + 255) / 256)), dim3(256), 0, stream,
                               d_h, d_proj_out, th);

            hipLaunchKernelGGL(k_rmsnorm, dim3(T), dim3(256), 0, stream,
                               d_h, L.ffn_norm, d_norm, T, H, cfg.rms_norm_eps, ao);
            run_sj4(L.gate_proj, d_norm, d_mlp_g, nullptr, T, false);
            run_sj4(L.up_proj,   d_norm, d_mlp_u, nullptr, T, true);
            int64_t ti = static_cast<int64_t>(T) * inter;
            hipLaunchKernelGGL(k_silu_mul_bf16, dim3(static_cast<unsigned>((ti + 255) / 256)), dim3(256), 0, stream,
                               d_mlp_g, d_mlp_u, d_mlp_g, ti);
            run_sj4(L.down_proj, d_mlp_g, d_proj_out, nullptr, T, false);

            if (L.post_ffn_norm) {
                hipLaunchKernelGGL(k_rmsnorm, dim3(T), dim3(256), 0, stream,
                                   d_proj_out, L.post_ffn_norm, d_proj_out, T, H, cfg.rms_norm_eps, ao);
            }
            hipLaunchKernelGGL(k_residual_add_bf16, dim3(static_cast<unsigned>((th + 255) / 256)), dim3(256), 0, stream,
                               d_h, d_proj_out, th);
        }

        int n_log = all_logits ? T : 1;
        const uint16_t* h_last = all_logits ? d_h : (d_h + static_cast<int64_t>(T - 1) * H);
        hipLaunchKernelGGL(k_rmsnorm, dim3(n_log), dim3(256), 0, stream,
                           h_last, d_final_norm, d_norm, n_log, H, cfg.rms_norm_eps, ao);
        run_sj4(lm_head, d_norm, nullptr, d_logits, n_log, false);
        if (cfg.logit_scale != 1.0f || cfg.logit_softcap > 0.0f) {
            int64_t tv = static_cast<int64_t>(n_log) * cfg.vocab_size;
            hipLaunchKernelGGL(k_logit_scale_softcap, dim3(static_cast<unsigned>((tv + 255) / 256)), dim3(256), 0, stream,
                               d_logits, tv, cfg.logit_scale, cfg.logit_softcap);
        }
        hipLaunchKernelGGL(k_argmax_f32_batch, dim3(n_log), dim3(1024), 0, stream,
                           d_logits, n_log, cfg.vocab_size, d_argmax);
    }

    void run_graphed_step(const int32_t* tokens, int T, bool save_verify_inputs) {
        HIP_CHECK(hipMemcpyAsync(d_tokens, tokens, T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_pos_var, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        bool need_qsa = (is_qwen4 && cfg.indexer_top_k > 0 && (cur_pos + T) > cfg.indexer_top_k);
        if (use_graphs && T <= MAX_VERIFY && !need_qsa) {
            if (!graph_exec[T]) {
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                if (is_qwen4) emit_qwen4_forward_body(T, 0, d_pos_var, T > 1, T > 1, false);
                else          emit_forward_body(T, 0, d_pos_var, T > 1);
                HIP_CHECK(hipStreamEndCapture(stream, &g));
                HIP_CHECK(hipGraphInstantiate(&graph_exec[T], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
            }
            HIP_CHECK(hipGraphLaunch(graph_exec[T], stream));
        } else {
            if (is_qwen4) emit_qwen4_forward_body(T, cur_pos, nullptr, T > 1, save_verify_inputs, need_qsa);
            else          emit_forward_body(T, cur_pos, nullptr, T > 1);
        }
    }

    int32_t forward(const int32_t* ids, int T, float* out_logits_host, bool populate_mtp) {
        if (T <= 0) return -1;
        int hc_dim = cfg.hc_count * cfg.hidden_size;

        if (T == 1) {
            if (is_qwen4 && mtp.present && populate_mtp) {
                if (cur_pos == 0 && mtp_pos == 0) {
                    // Position 0: feed (ids[0], ZEROS) into MTP at pos=0 (exact match with Qwen4 MTP training!)
                    HIP_CHECK(hipMemsetAsync(d_mtp_h_trunk, 0, static_cast<size_t>(hc_dim) * sizeof(uint16_t), stream));
                    HIP_CHECK(hipMemcpyAsync(d_tokens, ids, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    run_mtp_block(d_tokens, d_mtp_h_trunk, 1, 0, false, 0);
                    mtp_pos = 1;
                } else if (has_mtp_h && mtp_pos == cur_pos) {
                    if (mtp_drafted_pos == mtp_pos && mtp_drafted_tok == ids[0]) {
                        mtp_pos += 1;
                    } else {
                        HIP_CHECK(hipMemcpyAsync(d_tokens, ids, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                        run_mtp_block(d_tokens, d_mtp_h_trunk, 1, mtp_pos, false, 0);
                        mtp_pos += 1;
                    }
                }
            }
            mtp_drafted_pos = -1;
            mtp_drafted_tok = -1;
            if (is_qwen4) upload_ple_for_tokens(ids, 1);
            run_graphed_step(ids, 1, false);
            if (is_qwen4 && mtp.present) {
                HIP_CHECK(hipMemcpyAsync(d_mtp_h_trunk, d_res_hc, static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                         hipMemcpyDeviceToDevice, stream));
                has_mtp_h = true;
            }
            advance_prev_tok(ids, 1);
            cur_pos += 1;
            HIP_CHECK(hipMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            if (out_logits_host) {
                HIP_CHECK(hipMemcpyAsync(out_logits_host, d_logits, cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
            }
            HIP_CHECK(hipStreamSynchronize(stream));
            last_argmax_id = h_argmax[0];
            return last_argmax_id;
        }

        // Chunked prefill (T > 1)
        int done = 0;
        auto t_pf0 = std::chrono::steady_clock::now();
        auto t_last_log = t_pf0;
        while (done < T) {
            if (cancel_ptr && __atomic_load_n(cancel_ptr, __ATOMIC_RELAXED) != 0) {
                std::fprintf(stderr, "[strixjet] prefill cancelled at %d/%d\n", done, T);
                (void)hipStreamSynchronize(stream);
                reset();
                return -2;
            }
            int chunk_lim = (is_qwen4 && (cur_pos + T - done) > 8192) ? 1024 : MAX_CHUNK;
            int c = std::min(chunk_lim, T - done);
            if (is_qwen4 && mtp.present && populate_mtp) {
                if (cur_pos == 0 && mtp_pos == 0) {
                    HIP_CHECK(hipMemsetAsync(d_mtp_h_trunk, 0, static_cast<size_t>(hc_dim) * sizeof(uint16_t), stream));
                    HIP_CHECK(hipMemcpyAsync(d_tokens, ids + done, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    run_mtp_block(d_tokens, d_mtp_h_trunk, 1, 0, false, 0);
                    mtp_pos = 1;
                } else if (has_mtp_h && mtp_pos == cur_pos) {
                    HIP_CHECK(hipMemcpyAsync(d_tokens, ids + done, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    run_mtp_block(d_tokens, d_mtp_h_trunk, 1, mtp_pos, false, 0);
                    mtp_pos += 1;
                }
            }
            mtp_drafted_pos = -1;
            mtp_drafted_tok = -1;
            if (is_qwen4) upload_ple_for_tokens(ids + done, c);
            HIP_CHECK(hipMemcpyAsync(d_tokens, ids + done, c * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            if (is_qwen4) {
                bool use_qsa = (cfg.indexer_top_k > 0 && (cur_pos + c) > cfg.indexer_top_k);
                emit_qwen4_forward_body(c, cur_pos, nullptr, false, false, use_qsa);
                if (mtp.present) {
                    if (populate_mtp && c > 1) {
                        HIP_CHECK(hipMemcpyAsync(d_tokens, ids + done + 1, (c - 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                        run_mtp_block(d_tokens, d_res_hc, c - 1, mtp_pos, false, 0);
                        mtp_pos += (c - 1);
                    }
                    HIP_CHECK(hipMemcpyAsync(d_mtp_h_trunk, d_res_hc + static_cast<int64_t>(c - 1) * hc_dim,
                                             static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                             hipMemcpyDeviceToDevice, stream));
                    has_mtp_h = true;
                }
            } else {
                emit_forward_body(c, cur_pos, nullptr, false);
            }
            advance_prev_tok(ids + done, c);
            cur_pos += c;
            done += c;
            if (T > 4096) {
                auto now = std::chrono::steady_clock::now();
                double since = std::chrono::duration<double>(now - t_last_log).count();
                if (since >= 3.0 || done == T) {
                    double elapsed = std::chrono::duration<double>(now - t_pf0).count();
                    std::fprintf(stderr, "[strixjet] prefill %d/%d (%.1f%%, %.0f tok/s, %.1fs)\n",
                                 done, T, 100.0 * done / T, elapsed > 0.0 ? (done / elapsed) : 0.0, elapsed);
                    t_last_log = now;
                }
            }
        }
        HIP_CHECK(hipMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        if (out_logits_host) {
            HIP_CHECK(hipMemcpyAsync(out_logits_host, d_logits, cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        last_argmax_id = h_argmax[0];
        return last_argmax_id;
    }

    int mtp_draft_adaptive_v(int32_t tok_id, int min_k, int max_k, float min_margin, int v_draft, int32_t* out_ids) {
        if (!is_qwen4 || !mtp.present || !has_mtp_h || max_k <= 0) return 0;
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        HIP_CHECK(hipMemcpyAsync(d_mtp_h_cur, d_mtp_h_trunk, static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream));
        int32_t cur_tok = tok_id;
        int n_draft = 0;
        for (int step = 0; step < max_k; ++step) {
            HIP_CHECK(hipMemcpyAsync(d_tokens, &cur_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            run_mtp_block(d_tokens, d_mtp_h_cur, 1, mtp_pos + step, true, v_draft);
            HIP_CHECK(hipMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipMemcpyAsync(h_mtp_margin, d_mtp_margin, sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            if (step == 0) {
                mtp_drafted_pos = mtp_pos;
                mtp_drafted_tok = tok_id;
            }
            int32_t next_tok = h_argmax[0];
            float margin = h_mtp_margin[0];
            out_ids[n_draft++] = next_tok;
            cur_tok = next_tok;
            if (n_draft >= min_k && min_margin > 0.0f && margin < min_margin) break;
        }
        return n_draft;
    }

    // Single MTP draft step returning exact top-64 (id, logit) pairs for lossless speculative sampling!
    int mtp_draft_step_topk(int32_t cur_tok, int step, int v_draft, int32_t* out_ids64, float* out_vals64) {
        if (!is_qwen4 || !mtp.present || !has_mtp_h) return 0;
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        if (step == 0) {
            HIP_CHECK(hipMemcpyAsync(d_mtp_h_cur, d_mtp_h_trunk, static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, stream));
        }
        int vl = (v_draft > 0 && v_draft < cfg.vocab_size) ? v_draft : cfg.vocab_size;
        HIP_CHECK(hipMemcpyAsync(d_tokens, &cur_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        run_mtp_block(d_tokens, d_mtp_h_cur, 1, mtp_pos + step, true, vl, true);
        HIP_CHECK(hipMemcpyAsync(d_mtp_h_cur, d_mtp_res_hc, static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk64_ids,  d_topk64_ids,  64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk64_vals, d_topk64_vals, 64 * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        if (step == 0) {
            mtp_drafted_pos = mtp_pos;
            mtp_drafted_tok = cur_tok;
        }
        std::memcpy(out_ids64,  h_topk64_ids,  64 * sizeof(int32_t));
        std::memcpy(out_vals64, h_topk64_vals, 64 * sizeof(float));
        return 64;
    }

    // Batched HIP-graphed target evaluation returning exact top-64 (id, logit) per row for speculative sampling!
    // Must be followed by verify_commit(ids, T, n_keep, last_tok).
    int verify_topk(const int32_t* ids, int T, int32_t* out_ids64, float* out_vals64) {
        if (T <= 0 || T > MAX_VERIFY) return 0;
        if (is_qwen4) {
            int hc_dim = cfg.hc_count * cfg.hidden_size;
            int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
            size_t s_bytes = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
            size_t c_bytes = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
            size_t p_bytes = static_cast<size_t>(9) * hc_dim * sizeof(float);
            upload_ple_for_tokens(ids, T);
            if (T > 1) {
                HIP_CHECK(hipMemcpyAsync(d_dn_state_bak, d_dn_state, s_bytes, hipMemcpyDeviceToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_dn_conv_bak,  d_dn_conv,  c_bytes, hipMemcpyDeviceToDevice, stream));
                if (d_ple_conv_state) {
                    HIP_CHECK(hipMemcpyAsync(d_ple_conv_bak, d_ple_conv_state, p_bytes, hipMemcpyDeviceToDevice, stream));
                }
            }
            run_graphed_step(ids, T, T > 1);
        } else {
            run_graphed_step(ids, T, false);
        }
        hipLaunchKernelGGL(k_extract_topk64, dim3(T), dim3(1024), 0, stream,
                           d_logits, cfg.vocab_size, cfg.vocab_size, d_topk64_ids, d_topk64_vals);
        HIP_CHECK(hipMemcpyAsync(h_topk64_ids,  d_topk64_ids,  static_cast<size_t>(T) * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_topk64_vals, d_topk64_vals, static_cast<size_t>(T) * 64 * sizeof(float),   hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        std::memcpy(out_ids64,  h_topk64_ids,  static_cast<size_t>(T) * 64 * sizeof(int32_t));
        std::memcpy(out_vals64, h_topk64_vals, static_cast<size_t>(T) * 64 * sizeof(float));
        return T;
    }

    // Commit n_keep tokens after verify_topk (with instant <0.3ms DeltaNet/PLE rollback + MTP KV sync!)
    void verify_commit(const int32_t* ids, int T, int n_keep, int32_t last_tok) {
        if (T <= 0 || n_keep <= 0) return;
        int base_pos = cur_pos;
        if (!is_qwen4) {
            cur_pos = base_pos + n_keep;
            last_argmax_id = last_tok;
            return;
        }
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        size_t s_bytes = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
        size_t c_bytes = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
        size_t p_bytes = static_cast<size_t>(9) * hc_dim * sizeof(float);

        if (n_keep < T) {
            HIP_CHECK(hipMemcpyAsync(d_dn_state, d_dn_state_bak, s_bytes, hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_dn_conv,  d_dn_conv_bak,  c_bytes, hipMemcpyDeviceToDevice, stream));
            if (d_ple_conv_state) {
                HIP_CHECK(hipMemcpyAsync(d_ple_conv_state, d_ple_conv_bak, p_bytes, hipMemcpyDeviceToDevice, stream));
                const auto& Lp = layers[cfg.ple_layer];
                hipLaunchKernelGGL(k_ple_dilated_conv1d_add, dim3(hc_dim / 256), dim3(256), 0, stream,
                                   d_ple_nc_save, nullptr, Lp.ple_conv_w, d_ple_conv_state, nullptr, n_keep, hc_dim);
            }
            for (int l = 0; l < cfg.n_layers; ++l) {
                const auto& L = layers[l];
                if (!L.is_linear) continue;
                uint16_t* qkv_in = d_dn_qkv_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * dn_c;
                uint16_t* a_in   = d_dn_a_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads;
                uint16_t* b_in   = d_dn_b_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads;
                uint16_t* cs = d_dn_conv + static_cast<size_t>(L.lin_idx) * 3 * dn_c;
                float*    ds = d_dn_state + static_cast<size_t>(L.lin_idx) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim;
                hipLaunchKernelGGL(k_dn_conv1d_silu_generic, dim3((dn_c + 255) / 256), dim3(256), 0, stream,
                                   qkv_in, L.dn_conv_w, cs, d_dn_qkv, n_keep, dn_c);
                hipLaunchKernelGGL(k_dn_recurrent_fast, dim3(cfg.dn_v_heads, 8), dim3(128), 0, stream,
                                   d_dn_qkv, a_in, b_in, L.dn_A_log, L.dn_dt_bias,
                                   ds, nullptr, n_keep, cfg.dn_k_heads, cfg.dn_v_heads,
                                   cfg.rms_norm_eps, cfg.dn_a_precomputed ? 1 : 0);
            }
        }

        if (mtp.present) {
            if (has_mtp_h && mtp_pos == base_pos) {
                if (mtp_drafted_pos == mtp_pos && mtp_drafted_tok == ids[0]) {
                    mtp_pos = base_pos + 1;
                } else {
                    HIP_CHECK(hipMemcpyAsync(d_tokens, ids, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    run_mtp_block(d_tokens, d_mtp_h_trunk, 1, mtp_pos, false, 0);
                    mtp_pos = base_pos + 1;
                }
            }
            mtp_drafted_pos = -1;
            mtp_drafted_tok = -1;
            if (n_keep > 1) {
                HIP_CHECK(hipMemcpyAsync(d_tokens, ids + 1, (n_keep - 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                run_mtp_block(d_tokens, d_res_hc, n_keep - 1, base_pos + 1, false, 0);
                mtp_pos = base_pos + n_keep;
            }
            HIP_CHECK(hipMemcpyAsync(d_mtp_h_trunk, d_res_hc + static_cast<int64_t>(n_keep - 1) * hc_dim,
                                     static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, stream));
            has_mtp_h = true;
        }

        advance_prev_tok(ids, n_keep);
        cur_pos = base_pos + n_keep;
        last_argmax_id = last_tok;
    }

    int verify_greedy(const int32_t* ids, int T, int32_t* out_next) {
        if (T <= 0 || T > MAX_VERIFY) return 0;

        if (!is_qwen4) {
            if (num_lin_layers > 0) {
                int n_keep = 0;
                for (int i = 0; i < T; ++i) {
                    int32_t pred = forward(ids + i, 1, nullptr, false);
                    out_next[n_keep++] = pred;
                    if (i + 1 < T && pred != ids[i + 1]) break;
                }
                return n_keep;
            }
            int base_pos = cur_pos;
            run_graphed_step(ids, T, false);
            HIP_CHECK(hipMemcpyAsync(h_argmax, d_argmax, T * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            int n_keep = 0;
            for (int i = 0; i < T; ++i) {
                out_next[n_keep++] = h_argmax[i];
                if (i + 1 < T && h_argmax[i] != ids[i + 1]) break;
            }
            cur_pos = base_pos + n_keep;
            last_argmax_id = out_next[n_keep - 1];
            return n_keep;
        }

        // Qwen4 batched graphed verification with instant (<0.3ms) DeltaNet + PLE rollback!
        int base_pos = cur_pos;
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        size_t s_bytes = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
        size_t c_bytes = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
        size_t p_bytes = static_cast<size_t>(9) * hc_dim * sizeof(float);

        upload_ple_for_tokens(ids, T);
        if (T > 1) {
            HIP_CHECK(hipMemcpyAsync(d_dn_state_bak, d_dn_state, s_bytes, hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_dn_conv_bak,  d_dn_conv,  c_bytes, hipMemcpyDeviceToDevice, stream));
            if (d_ple_conv_state) {
                HIP_CHECK(hipMemcpyAsync(d_ple_conv_bak, d_ple_conv_state, p_bytes, hipMemcpyDeviceToDevice, stream));
            }
        }

        run_graphed_step(ids, T, T > 1);
        HIP_CHECK(hipMemcpyAsync(h_argmax, d_argmax, T * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        int n_keep = 0;
        for (int i = 0; i < T; ++i) {
            out_next[n_keep++] = h_argmax[i];
            if (i + 1 < T && h_argmax[i] != ids[i + 1]) break;
        }

        // Rollback recurrent states if any draft token was rejected (ZERO matmuls!)
        if (n_keep < T) {
            HIP_CHECK(hipMemcpyAsync(d_dn_state, d_dn_state_bak, s_bytes, hipMemcpyDeviceToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_dn_conv,  d_dn_conv_bak,  c_bytes, hipMemcpyDeviceToDevice, stream));
            if (d_ple_conv_state) {
                HIP_CHECK(hipMemcpyAsync(d_ple_conv_state, d_ple_conv_bak, p_bytes, hipMemcpyDeviceToDevice, stream));
                const auto& Lp = layers[cfg.ple_layer];
                hipLaunchKernelGGL(k_ple_dilated_conv1d_add, dim3(hc_dim / 256), dim3(256), 0, stream,
                                   d_ple_nc_save, nullptr, Lp.ple_conv_w, d_ple_conv_state, nullptr, n_keep, hc_dim);
            }
            for (int l = 0; l < cfg.n_layers; ++l) {
                const auto& L = layers[l];
                if (!L.is_linear) continue;
                uint16_t* qkv_in = d_dn_qkv_save + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * dn_c;
                uint16_t* a_in   = d_dn_a_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads;
                uint16_t* b_in   = d_dn_b_save   + static_cast<size_t>(L.lin_idx) * MAX_VERIFY * cfg.dn_v_heads;
                uint16_t* cs = d_dn_conv + static_cast<size_t>(L.lin_idx) * 3 * dn_c;
                float*    ds = d_dn_state + static_cast<size_t>(L.lin_idx) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim;
                hipLaunchKernelGGL(k_dn_conv1d_silu_generic, dim3((dn_c + 255) / 256), dim3(256), 0, stream,
                                   qkv_in, L.dn_conv_w, cs, d_dn_qkv, n_keep, dn_c);
                hipLaunchKernelGGL(k_dn_recurrent_fast, dim3(cfg.dn_v_heads, 8), dim3(128), 0, stream,
                                   d_dn_qkv, a_in, b_in, L.dn_A_log, L.dn_dt_bias,
                                   ds, nullptr, n_keep, cfg.dn_k_heads, cfg.dn_v_heads,
                                   cfg.rms_norm_eps, cfg.dn_a_precomputed ? 1 : 0);
            }
        }

        // Keep MTP KV & trunk state 100% synchronized (mtp_pos tracks cur_pos!)
        if (mtp.present) {
            if (has_mtp_h && mtp_pos == base_pos) {
                if (mtp_drafted_pos == mtp_pos && mtp_drafted_tok == ids[0]) {
                    mtp_pos = base_pos + 1;
                } else {
                    HIP_CHECK(hipMemcpyAsync(d_tokens, ids, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    run_mtp_block(d_tokens, d_mtp_h_trunk, 1, mtp_pos, false, 0);
                    mtp_pos = base_pos + 1;
                }
            }
            mtp_drafted_pos = -1;
            mtp_drafted_tok = -1;
            if (n_keep > 1) {
                HIP_CHECK(hipMemcpyAsync(d_tokens, ids + 1, (n_keep - 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                run_mtp_block(d_tokens, d_res_hc, n_keep - 1, base_pos + 1, false, 0);
                mtp_pos = base_pos + n_keep;
            }
            HIP_CHECK(hipMemcpyAsync(d_mtp_h_trunk, d_res_hc + static_cast<int64_t>(n_keep - 1) * hc_dim,
                                     static_cast<size_t>(hc_dim) * sizeof(uint16_t),
                                     hipMemcpyDeviceToDevice, stream));
            has_mtp_h = true;
        }

        advance_prev_tok(ids, n_keep);
        cur_pos = base_pos + n_keep;
        last_argmax_id = out_next[n_keep - 1];
        return n_keep;
    }

    int snapshot_save(bool include_logits) {
        StateSnapshot s;
        s.pos = cur_pos;
        s.mtp_pos = mtp_pos;
        s.last_argmax_id = last_argmax_id;
        s.prev_tok[0] = prev_tok[0];
        s.prev_tok[1] = prev_tok[1];
        s.has_logits = include_logits;
        s.has_mtp_h = has_mtp_h;

        auto a256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
        size_t lkv_q = static_cast<size_t>(cur_pos) * cfg.n_kv_heads * cfg.head_dim;
        size_t lkv_s = static_cast<size_t>(cur_pos) * cfg.n_kv_heads * sizeof(uint16_t);
        size_t kv_q_tot = static_cast<size_t>(num_full_layers) * lkv_q;
        size_t kv_s_tot = static_cast<size_t>(num_full_layers) * lkv_s;
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        size_t dn_b = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
        size_t dnc_b = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        size_t ple_b = d_ple_conv_state ? (static_cast<size_t>(9) * hc_dim * sizeof(float)) : 0;
        size_t n_pool = static_cast<size_t>(cur_pos / 4);
        size_t idx_p_one = n_pool * cfg.indexer_head_dim * sizeof(uint16_t);
        size_t idx_p_b = (d_idx_k_pool && n_pool > 0) ? (static_cast<size_t>(num_qsa_layers) * idx_p_one) : 0;
        size_t idx_r_b = d_idx_k_ring ? (static_cast<size_t>(num_qsa_layers) * 4 * cfg.indexer_head_dim * sizeof(uint16_t)) : 0;
        size_t mtp_kv_q = (mtp.present && mtp_pos > 0) ? (static_cast<size_t>(mtp_pos) * cfg.n_kv_heads * cfg.head_dim) : 0;
        size_t mtp_kv_s = (mtp.present && mtp_pos > 0) ? (static_cast<size_t>(mtp_pos) * cfg.n_kv_heads * sizeof(uint16_t)) : 0;
        size_t mtp_h_b = (mtp.present && has_mtp_h) ? (static_cast<size_t>(hc_dim) * sizeof(uint16_t)) : 0;
        size_t log_b = include_logits ? (static_cast<size_t>(cfg.vocab_size) * sizeof(float)) : 0;

        size_t off = 0;
        s.off_k = off;        off += a256(kv_q_tot);
        s.off_ks = off;       off += a256(kv_s_tot);
        s.off_v = off;        off += a256(kv_q_tot);
        s.off_vs = off;       off += a256(kv_s_tot);
        s.off_dn = off;       off += a256(dn_b);
        s.off_dnc = off;      off += a256(dnc_b);
        s.off_ple_c = off;    off += a256(ple_b);
        s.off_idx_pool = off; off += a256(idx_p_b);
        s.off_idx_ring = off; off += a256(idx_r_b);
        s.off_mtp_k = off;    off += a256(mtp_kv_q);
        s.off_mtp_ks = off;   off += a256(mtp_kv_s);
        s.off_mtp_v = off;    off += a256(mtp_kv_q);
        s.off_mtp_vs = off;   off += a256(mtp_kv_s);
        s.off_mtp_h = off;    off += a256(mtp_h_b);
        s.off_logits = off;   off += a256(log_b);
        s.total_bytes = std::max<size_t>(off, 256);

        // Use regular pageable host RAM (never locks pinned DMA memory or starves Linux page cache!)
        s.h_blob = static_cast<uint8_t*>(std::malloc(s.total_bytes));
        if (!s.h_blob) return -1;

        auto pack_kv = [&](const uint16_t* d_src, uint8_t* h_q, uint8_t* h_s, int n_pos) {
            for (int p0 = 0; p0 < n_pos; p0 += KV_SNAP_CHUNK) {
                int np = std::min(KV_SNAP_CHUNK, n_pos - p0);
                int nv = np * cfg.n_kv_heads;
                const uint16_t* sp = d_src + static_cast<size_t>(p0) * cfg.n_kv_heads * cfg.head_dim;
                hipLaunchKernelGGL(k_kv_pack_bf16_to_i8, dim3(nv), dim3(256), 0, stream,
                                   sp, d_kv_snap_q, d_kv_snap_s, nv, cfg.head_dim);
                size_t qo = static_cast<size_t>(p0) * cfg.n_kv_heads * cfg.head_dim;
                size_t so = static_cast<size_t>(p0) * cfg.n_kv_heads * sizeof(uint16_t);
                HIP_CHECK(hipMemcpyAsync(h_q + qo, d_kv_snap_q, static_cast<size_t>(nv) * cfg.head_dim, hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipMemcpyAsync(h_s + so, d_kv_snap_s, static_cast<size_t>(nv) * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
            }
        };

        if (cur_pos > 0) {
            size_t stride = static_cast<size_t>(max_ctx) * cfg.n_kv_heads * cfg.head_dim;
            for (int f = 0; f < num_full_layers; ++f) {
                pack_kv(d_k_cache + f * stride, s.h_blob + s.off_k + f * lkv_q, s.h_blob + s.off_ks + f * lkv_s, cur_pos);
                pack_kv(d_v_cache + f * stride, s.h_blob + s.off_v + f * lkv_q, s.h_blob + s.off_vs + f * lkv_s, cur_pos);
            }
        }
        if (dn_b > 0) {
            HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_dn,  d_dn_state, dn_b, hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_dnc, d_dn_conv,  dnc_b, hipMemcpyDeviceToHost, stream));
        }
        if (ple_b > 0) {
            HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_ple_c, d_ple_conv_state, ple_b, hipMemcpyDeviceToHost, stream));
        }
        if (idx_p_b > 0) {
            size_t p_stride = static_cast<size_t>(max_ctx / 4) * cfg.indexer_head_dim;
            for (int q = 0; q < num_qsa_layers; ++q) {
                HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_idx_pool + q * idx_p_one, d_idx_k_pool + q * p_stride, idx_p_one, hipMemcpyDeviceToHost, stream));
            }
        }
        if (idx_r_b > 0) {
            int tail_start = (cur_pos & ~3) & 4095;
            size_t r_one = static_cast<size_t>(4) * cfg.indexer_head_dim * sizeof(uint16_t);
            for (int q = 0; q < num_qsa_layers; ++q) {
                HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_idx_ring + q * r_one,
                                         d_idx_k_ring + (static_cast<size_t>(q) * 4096 + tail_start) * cfg.indexer_head_dim,
                                         r_one, hipMemcpyDeviceToHost, stream));
            }
        }
        if (mtp_kv_q > 0) {
            pack_kv(d_mtp_k_cache, s.h_blob + s.off_mtp_k, s.h_blob + s.off_mtp_ks, mtp_pos);
            pack_kv(d_mtp_v_cache, s.h_blob + s.off_mtp_v, s.h_blob + s.off_mtp_vs, mtp_pos);
        }
        if (mtp_h_b > 0) {
            HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_mtp_h, d_mtp_h_trunk, mtp_h_b, hipMemcpyDeviceToHost, stream));
        }
        if (log_b > 0) {
            HIP_CHECK(hipMemcpyAsync(s.h_blob + s.off_logits, d_logits, log_b, hipMemcpyDeviceToHost, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        int id = next_snap_id++;
        snapshots.emplace(id, std::move(s));
        return id;
    }

    int32_t snapshot_restore(int snap_id, float* out_logits) {
        auto it = snapshots.find(snap_id);
        if (it == snapshots.end()) return -1;
        const auto& s = it->second;
        cur_pos = s.pos;
        mtp_pos = s.mtp_pos;
        mtp_drafted_pos = -1;
        mtp_drafted_tok = -1;
        last_argmax_id = s.last_argmax_id;
        prev_tok[0] = s.prev_tok[0];
        prev_tok[1] = s.prev_tok[1];
        has_mtp_h = s.has_mtp_h;

        auto unpack_kv = [&](const uint8_t* h_q, const uint8_t* h_s, uint16_t* d_dst, int n_pos) {
            for (int p0 = 0; p0 < n_pos; p0 += KV_SNAP_CHUNK) {
                int np = std::min(KV_SNAP_CHUNK, n_pos - p0);
                int nv = np * cfg.n_kv_heads;
                size_t qo = static_cast<size_t>(p0) * cfg.n_kv_heads * cfg.head_dim;
                size_t so = static_cast<size_t>(p0) * cfg.n_kv_heads * sizeof(uint16_t);
                HIP_CHECK(hipMemcpyAsync(d_kv_snap_q, h_q + qo, static_cast<size_t>(nv) * cfg.head_dim, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_kv_snap_s, h_s + so, static_cast<size_t>(nv) * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                uint16_t* dp = d_dst + static_cast<size_t>(p0) * cfg.n_kv_heads * cfg.head_dim;
                hipLaunchKernelGGL(k_kv_unpack_i8_to_bf16, dim3(nv), dim3(256), 0, stream,
                                   d_kv_snap_q, d_kv_snap_s, dp, nv, cfg.head_dim);
                HIP_CHECK(hipStreamSynchronize(stream));
            }
        };

        if (s.pos > 0) {
            size_t lkv_q = static_cast<size_t>(s.pos) * cfg.n_kv_heads * cfg.head_dim;
            size_t lkv_s = static_cast<size_t>(s.pos) * cfg.n_kv_heads * sizeof(uint16_t);
            size_t stride = static_cast<size_t>(max_ctx) * cfg.n_kv_heads * cfg.head_dim;
            for (int f = 0; f < num_full_layers; ++f) {
                unpack_kv(s.h_blob + s.off_k + f * lkv_q, s.h_blob + s.off_ks + f * lkv_s, d_k_cache + f * stride, s.pos);
                unpack_kv(s.h_blob + s.off_v + f * lkv_q, s.h_blob + s.off_vs + f * lkv_s, d_v_cache + f * stride, s.pos);
            }
        }
        int dn_c = 2 * cfg.dn_k_heads * cfg.dn_head_dim + cfg.dn_v_heads * cfg.dn_head_dim;
        size_t dn_b = static_cast<size_t>(num_lin_layers) * cfg.dn_v_heads * cfg.dn_head_dim * cfg.dn_head_dim * sizeof(float);
        size_t dnc_b = static_cast<size_t>(num_lin_layers) * 3 * dn_c * sizeof(uint16_t);
        if (dn_b > 0) {
            HIP_CHECK(hipMemcpyAsync(d_dn_state, s.h_blob + s.off_dn,  dn_b, hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_dn_conv,  s.h_blob + s.off_dnc, dnc_b, hipMemcpyHostToDevice, stream));
        }
        int hc_dim = cfg.hc_count * cfg.hidden_size;
        if (d_ple_conv_state) {
            HIP_CHECK(hipMemcpyAsync(d_ple_conv_state, s.h_blob + s.off_ple_c, static_cast<size_t>(9) * hc_dim * sizeof(float), hipMemcpyHostToDevice, stream));
        }
        size_t n_pool = static_cast<size_t>(s.pos / 4);
        if (d_idx_k_pool && n_pool > 0) {
            size_t idx_p_one = n_pool * cfg.indexer_head_dim * sizeof(uint16_t);
            size_t p_stride = static_cast<size_t>(max_ctx / 4) * cfg.indexer_head_dim;
            for (int q = 0; q < num_qsa_layers; ++q) {
                HIP_CHECK(hipMemcpyAsync(d_idx_k_pool + q * p_stride, s.h_blob + s.off_idx_pool + q * idx_p_one, idx_p_one, hipMemcpyHostToDevice, stream));
            }
        }
        if (d_idx_k_ring) {
            int tail_start = (s.pos & ~3) & 4095;
            size_t r_one = static_cast<size_t>(4) * cfg.indexer_head_dim * sizeof(uint16_t);
            for (int q = 0; q < num_qsa_layers; ++q) {
                HIP_CHECK(hipMemcpyAsync(d_idx_k_ring + (static_cast<size_t>(q) * 4096 + tail_start) * cfg.indexer_head_dim,
                                         s.h_blob + s.off_idx_ring + q * r_one, r_one, hipMemcpyHostToDevice, stream));
            }
        }
        if (mtp.present && s.mtp_pos > 0) {
            unpack_kv(s.h_blob + s.off_mtp_k, s.h_blob + s.off_mtp_ks, d_mtp_k_cache, s.mtp_pos);
            unpack_kv(s.h_blob + s.off_mtp_v, s.h_blob + s.off_mtp_vs, d_mtp_v_cache, s.mtp_pos);
        }
        if (mtp.present && s.has_mtp_h) {
            HIP_CHECK(hipMemcpyAsync(d_mtp_h_trunk, s.h_blob + s.off_mtp_h, static_cast<size_t>(hc_dim) * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
        }
        if (s.has_logits) {
            size_t log_b = static_cast<size_t>(cfg.vocab_size) * sizeof(float);
            HIP_CHECK(hipMemcpyAsync(d_logits, s.h_blob + s.off_logits, log_b, hipMemcpyHostToDevice, stream));
            if (out_logits) std::memcpy(out_logits, s.h_blob + s.off_logits, log_b);
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        return s.last_argmax_id;
    }

    void snapshot_free(int snap_id) {
        auto it = snapshots.find(snap_id);
        if (it != snapshots.end()) {
            if (it->second.h_blob) std::free(it->second.h_blob);
            snapshots.erase(it);
        }
    }

    uint64_t snapshot_bytes(int snap_id) const {
        auto it = snapshots.find(snap_id);
        return it == snapshots.end() ? 0 : static_cast<uint64_t>(it->second.total_bytes);
    }
};

} // namespace strixjet

// ============================================================================
// Clean C ABI (used directly by Rust strixjet-server via libloading)
// ============================================================================
extern "C" {

void* sj_engine_create_ex(const char* ckpt_path, const char* /*unused*/, const char* /*unused*/, int max_ctx) {
    try {
        return new strixjet::StrixJetEngine(ckpt_path ? ckpt_path : "", max_ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] create failed: %s\n", e.what());
        return nullptr;
    }
}

void sj_engine_destroy(void* h) { delete static_cast<strixjet::StrixJetEngine*>(h); }
void sj_engine_reset(void* h)   { static_cast<strixjet::StrixJetEngine*>(h)->reset(); }
void sj_engine_set_cancel_ptr(void* h, const int32_t* ptr) {
    static_cast<strixjet::StrixJetEngine*>(h)->cancel_ptr = ptr;
}

int32_t sj_engine_forward_ex(void* h, const int32_t* ids, int T, float* out_logits, int populate_mtp) {
    try {
        return static_cast<strixjet::StrixJetEngine*>(h)->forward(ids, T, out_logits, populate_mtp != 0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] forward failed: %s\n", e.what());
        return -1;
    }
}

int sj_engine_vocab_size(void* h) { return static_cast<strixjet::StrixJetEngine*>(h)->cfg.vocab_size; }
int sj_engine_has_mtp(void* h)    { return static_cast<strixjet::StrixJetEngine*>(h)->mtp.present ? 1 : 0; }

int sj_engine_mtp_draft(void* h, int32_t tok, int k, int32_t* out) {
    auto* eng = static_cast<strixjet::StrixJetEngine*>(h);
    return eng->mtp_draft_adaptive_v(tok, k, k, 0.0f, eng->cfg.vocab_size, out);
}

int sj_engine_mtp_draft_adaptive_v(void* h, int32_t tok, int min_k, int max_k, float m, int v, int32_t* out) {
    try {
        return static_cast<strixjet::StrixJetEngine*>(h)->mtp_draft_adaptive_v(tok, min_k, max_k, m, v, out);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] mtp_draft failed: %s\n", e.what());
        return 0;
    }
}

int sj_engine_verify_greedy(void* h, const int32_t* ids, int T, int32_t* out_next, float* /*out_logits*/) {
    try {
        return static_cast<strixjet::StrixJetEngine*>(h)->verify_greedy(ids, T, out_next);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] verify_greedy failed: %s\n", e.what());
        return 0;
    }
}

int sj_engine_mtp_draft_step_topk(void* h, int32_t cur_tok, int step, int v_draft, int32_t* out_ids64, float* out_vals64) {
    try {
        return static_cast<strixjet::StrixJetEngine*>(h)->mtp_draft_step_topk(cur_tok, step, v_draft, out_ids64, out_vals64);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] mtp_draft_step_topk failed: %s\n", e.what());
        return 0;
    }
}

int sj_engine_verify_topk(void* h, const int32_t* ids, int T, int32_t* out_ids64, float* out_vals64) {
    try {
        return static_cast<strixjet::StrixJetEngine*>(h)->verify_topk(ids, T, out_ids64, out_vals64);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] verify_topk failed: %s\n", e.what());
        return 0;
    }
}

void sj_engine_verify_commit(void* h, const int32_t* ids, int T, int n_keep, int32_t last_tok) {
    try {
        static_cast<strixjet::StrixJetEngine*>(h)->verify_commit(ids, T, n_keep, last_tok);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[strixjet] verify_commit failed: %s\n", e.what());
    }
}

int sj_engine_snapshot_save(void* h, int include_logits) {
    return static_cast<strixjet::StrixJetEngine*>(h)->snapshot_save(include_logits != 0);
}
int32_t sj_engine_snapshot_restore(void* h, int snap_id, float* out_logits) {
    return static_cast<strixjet::StrixJetEngine*>(h)->snapshot_restore(snap_id, out_logits);
}
void sj_engine_snapshot_free(void* h, int snap_id) {
    static_cast<strixjet::StrixJetEngine*>(h)->snapshot_free(snap_id);
}
uint64_t sj_engine_snapshot_bytes(void* h, int snap_id) {
    return static_cast<strixjet::StrixJetEngine*>(h)->snapshot_bytes(snap_id);
}

const char* sj_engine_tokenizer_path(void* h) {
    return static_cast<strixjet::StrixJetEngine*>(h)->resolved_tokenizer_path.c_str();
}
const char* sj_engine_arch(void* h) {
    return static_cast<strixjet::StrixJetEngine*>(h)->cfg.arch.c_str();
}
int sj_engine_eos_ids(void* h, int32_t* out, int cap) {
    const auto& v = static_cast<strixjet::StrixJetEngine*>(h)->cfg.eos_ids;
    int n = std::min<int>(static_cast<int>(v.size()), cap);
    for (int i = 0; i < n; ++i) out[i] = v[i];
    return n;
}

} // extern "C"
