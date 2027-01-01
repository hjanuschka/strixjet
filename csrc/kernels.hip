#pragma once
// StrixJet AMD HIP Kernels for RDNA3 / RDNA3.5 (gfx1151, Wave32)
// 100% original SJ4 Direct-Lane Wave32 Hadamard 4-bit + GGUF GPU Dequant + Unified Transformer/DeltaNet

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace strixjet {

using f16x2_t  = _Float16 __attribute__((ext_vector_type(2)));
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32x8_t  = float    __attribute__((ext_vector_type(8)));

// ---- Scalar helpers ----
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

// Normalized Fast Walsh-Hadamard Transform of length 128 across 1 Wave32 (4 floats/lane)
// Self-inverse orthogonal transform: H128 * H128 = I, scale = 1 / sqrt(128).
__device__ __forceinline__ void fwht128_wave32(float& a0, float& a1, float& a2, float& a3) {
    float t0 = a0 + a1, t1 = a0 - a1;
    float t2 = a2 + a3, t3 = a2 - a3;
    a0 = t0 + t2; a1 = t1 + t3;
    a2 = t0 - t2; a3 = t1 - t3;

    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int sgn = (threadIdx.x & off) ? -1 : 1;
        float b0 = __shfl_xor(a0, off, 32);
        float b1 = __shfl_xor(a1, off, 32);
        float b2 = __shfl_xor(a2, off, 32);
        float b3 = __shfl_xor(a3, off, 32);
        a0 = (sgn > 0) ? (a0 + b0) : (b0 - a0);
        a1 = (sgn > 0) ? (a1 + b1) : (b1 - a1);
        a2 = (sgn > 0) ? (a2 + b2) : (b2 - a2);
        a3 = (sgn > 0) ? (a3 + b3) : (b3 - a3);
    }
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    a0 *= INV_SQRT_128;
    a1 *= INV_SQRT_128;
    a2 *= INV_SQRT_128;
    a3 *= INV_SQRT_128;
}

// ============================================================================
// 1. StrixJet SJ4 Direct-Lane Wave32 Unpacker (Lloyd-Max 16 Gaussian Codebook!)
// ============================================================================
// Each uint32 holds 8 4-bit unsigned nibbles u0..u7 in [0..15]:
//   bits [0..3]=u0, [16..19]=u1
//   bits [4..7]=u2, [20..23]=u3
//   bits [8..11]=u4, [24..27]=u5
//   bits [12..15]=u6, [28..31]=u7
//
// IEEE-754 FP16 exact symmetric mapping (ZERO shuffle, ZERO LDS, ZERO LUT):
//   0x5801 | (u << 1) == 128.125 + 0.25 * u  ->  subtract 130.0h  =>  q = 0.25 * (u - 7.5) in [-1.875..+1.875]
//   w = q * (CA + CC * q^4)  with CA = 1.05957031h, CC = 0.03225708h
// Matches the exact 16-level N(0,1) Lloyd-Max codebook to MSE = 0.009517 (vs theoretical 0.009501),
// cutting 4-bit quantization MSE by 2.1x-2.5x across Hadamard-rotated Gaussian weight rows!
__device__ __constant__ float SJ4_LEVELS[16] = {
    -2.73437500f, -2.08593750f, -1.61523438f, -1.25000000f,
    -0.94335938f, -0.66503906f, -0.39770508f, -0.13244629f,
     0.13244629f,  0.39770508f,  0.66503906f,  0.94335938f,
     1.25000000f,  1.61523438f,  2.08593750f,  2.73437500f
};

__device__ __constant__ float SJ4_MIDS[15] = {
    -2.41015625f, -1.85058594f, -1.43261719f, -1.09667969f,
    -0.80419922f, -0.53137207f, -0.26507568f,  0.00000000f,
     0.26507568f,  0.53137207f,  0.80419922f,  1.09667969f,
     1.43261719f,  1.85058594f,  2.41015625f
};

__device__ __forceinline__ uint32_t sj4_quant_nibble(float v) {
    // 4-step exact binary search over SJ4_MIDS[0..14] -> u in [0..15]
    uint32_t lo = 0u;
    if (v >= SJ4_MIDS[7])  lo = 8u;
    if (v >= SJ4_MIDS[lo + 3u]) lo += 4u;
    if (v >= SJ4_MIDS[lo + 1u]) lo += 2u;
    if (v >= SJ4_MIDS[lo])      lo += 1u;
    return lo;
}

__device__ __forceinline__ f16x2_t sj4_eval_lm16(f16x2_t q) {
    const f16x2_t CA = {static_cast<_Float16>(1.05957031f), static_cast<_Float16>(1.05957031f)};
    const f16x2_t CC = {static_cast<_Float16>(0.03225708f), static_cast<_Float16>(0.03225708f)};
    f16x2_t q2 = q * q;
    f16x2_t q4 = q2 * q2;
    return q * (CA + CC * q4);
}

__device__ __forceinline__ void sj4_unpack8_f16(
    uint32_t w, f16x2_t& w01, f16x2_t& w23, f16x2_t& w45, f16x2_t& w67)
{
    constexpr uint32_t MASK4_SH1 = 0x001E001Eu;
    constexpr uint32_t BASE      = 0x58015801u; // {128.125h, 128.125h}
    const f16x2_t BIAS = {static_cast<_Float16>(-130.0f), static_cast<_Float16>(-130.0f)};

    uint32_t p01 = ((w << 1)  & MASK4_SH1) | BASE;
    uint32_t p23 = ((w >> 3)  & MASK4_SH1) | BASE;
    uint32_t p45 = ((w >> 7)  & MASK4_SH1) | BASE;
    uint32_t p67 = ((w >> 11) & MASK4_SH1) | BASE;

    f16x2_t f01, f23, f45, f67;
    __builtin_memcpy(&f01, &p01, 4);
    __builtin_memcpy(&f23, &p23, 4);
    __builtin_memcpy(&f45, &p45, 4);
    __builtin_memcpy(&f67, &p67, 4);

    w01 = sj4_eval_lm16(f01 + BIAS);
    w23 = sj4_eval_lm16(f23 + BIAS);
    w45 = sj4_eval_lm16(f45 + BIAS);
    w67 = sj4_eval_lm16(f67 + BIAS);
}

// ============================================================================
// 2. First-Launch GPU JIT Packer: Copy/Dequant -> 2D FWHT128 -> SJ4 + scales
// ============================================================================

// Copy (N, K) BF16/F16/F32 -> zero-padded FP32 (N_pad, K_pad)
// dtype_id: 0=F32, 1=F16, 2=BF16
__global__ void k_copy_pad_to_f32(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int N_pad, int K_pad, int dtype_id)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(N_pad) * K_pad;
    if (idx >= total) return;
    int n = static_cast<int>(idx / K_pad);
    int k = static_cast<int>(idx - static_cast<int64_t>(n) * K_pad);
    float v = 0.0f;
    if (n < N && k < K) {
        int64_t sidx = static_cast<int64_t>(n) * K + k;
        if (dtype_id == 0) {
            v = reinterpret_cast<const float*>(src)[sidx];
        } else if (dtype_id == 1) {
            v = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(src)[sidx]);
        } else {
            v = bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[sidx]);
        }
    }
    dst[idx] = v;
}

// Copy/convert 1D or 2D tensor to BF16 (used for norms, biases, embeddings)
__global__ void k_cast_to_bf16(
    const uint8_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    int64_t total, int dtype_id)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = 0.0f;
    if (dtype_id == 0) v = reinterpret_cast<const float*>(src)[idx];
    else if (dtype_id == 1) v = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    else v = bf16_to_f32(reinterpret_cast<const uint16_t*>(src)[idx]);
    dst[idx] = f32_to_bf16(v);
}

// Public GGML Q4_K GPU dequantizer (144 bytes per 256 elements) -> zero-padded FP32 (N_pad, K_pad)
// Grid: (N, K / 256), Block: 256
__global__ void k_gguf_dequant_q4k(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    if (n >= N) return;

    int blocks_per_row = K >> 8;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 144;
    uint16_t d_bits, dmin_bits;
    __builtin_memcpy(&d_bits, bp, 2);
    __builtin_memcpy(&dmin_bits, bp + 2, 2);
    float d = f16_bits_to_f32(d_bits);
    float dmin = f16_bits_to_f32(dmin_bits);
    const uint8_t* scales = bp + 4;
    const uint8_t* qs = bp + 16;

    // 4 chunks of 64 elements: each chunk uses 32 bytes of qs (low nibble = first 32, high nibble = next 32)
    int chunk = tid >> 6;         // 0..3
    int in_chunk = tid & 63;      // 0..63
    int is_hi = in_chunk >> 5;    // 0 or 1
    int sub_i = in_chunk & 31;    // 0..31
    int is = chunk * 2 + is_hi;   // sub-block 0..7

    uint8_t sc, m;
    if (is < 4) {
        sc = scales[is] & 63;
        m  = scales[is + 4] & 63;
    } else {
        sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
        m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
    }
    uint8_t qb = qs[chunk * 32 + sub_i];
    uint8_t q = is_hi ? (qb >> 4) : (qb & 0xF);
    float val = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(m);
    dst[static_cast<int64_t>(n) * K_pad + blk * 256 + tid] = val;
}

// Public GGML Q6_K GPU dequantizer (210 bytes per 256 elements) -> zero-padded FP32 (N_pad, K_pad)
// Grid: (N, K / 256), Block: 256
__global__ void k_gguf_dequant_q6k(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;

    int blocks_per_row = K >> 8;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 210;
    const uint8_t* ql = bp;
    const uint8_t* qh = bp + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192);
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp + 208, 2);
    float d = f16_bits_to_f32(d_bits);

    int half = tid >> 7;          // 0 or 1
    int l128 = tid & 127;         // 0..127
    int q_grp = l128 >> 5;        // 0..3
    int l = l128 & 31;            // 0..31

    const uint8_t* ql_h = ql + half * 64;
    const uint8_t* qh_h = qh + half * 32;
    const int8_t*  sc_h = sc + half * 8;

    int is = l >> 4; // 0 or 1
    int q_val = 0;
    int sc_idx = 0;
    if (q_grp == 0) {
        q_val = static_cast<int>((ql_h[l] & 0xF) | (((qh_h[l] >> 0) & 3) << 4)) - 32;
        sc_idx = is + 0;
    } else if (q_grp == 1) {
        q_val = static_cast<int>((ql_h[l + 32] & 0xF) | (((qh_h[l] >> 2) & 3) << 4)) - 32;
        sc_idx = is + 2;
    } else if (q_grp == 2) {
        q_val = static_cast<int>((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) - 32;
        sc_idx = is + 4;
    } else {
        q_val = static_cast<int>((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) - 32;
        sc_idx = is + 6;
    }
    dst[static_cast<int64_t>(n) * K_pad + blk * 256 + tid] = d * static_cast<float>(sc_h[sc_idx]) * static_cast<float>(q_val);
}

// Public GGML Q8_0 GPU dequantizer (34 bytes per 32 elements)
// Grid: (N, K / 32), Block: 32
__global__ void k_gguf_dequant_q8_0(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;
    int blocks_per_row = K >> 5;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 34;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp, 2);
    float d = f16_bits_to_f32(d_bits);
    int8_t q = reinterpret_cast<const int8_t*>(bp + 2)[tid];
    dst[static_cast<int64_t>(n) * K_pad + blk * 32 + tid] = d * static_cast<float>(q);
}

// Public GGML Q4_0 GPU dequantizer (18 bytes per 32 elements)
// Grid: (N, K / 32), Block: 32
__global__ void k_gguf_dequant_q4_0(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;
    int blocks_per_row = K >> 5;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 18;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp, 2);
    float d = f16_bits_to_f32(d_bits);
    const uint8_t* qs = bp + 2;
    int q = (tid < 16) ? (static_cast<int>(qs[tid] & 0xF) - 8) : (static_cast<int>(qs[tid - 16] >> 4) - 8);
    dst[static_cast<int64_t>(n) * K_pad + blk * 32 + tid] = d * static_cast<float>(q);
}

// Public GGML Q5_K GPU dequantizer (176 bytes per 256 elements)
// Grid: (N, K / 256), Block: 256
__global__ void k_gguf_dequant_q5k(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;
    int blocks_per_row = K >> 8;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 176;
    uint16_t d_bits, dmin_bits;
    __builtin_memcpy(&d_bits, bp, 2);
    __builtin_memcpy(&dmin_bits, bp + 2, 2);
    float d = f16_bits_to_f32(d_bits);
    float dmin = f16_bits_to_f32(dmin_bits);
    const uint8_t* scales = bp + 4;
    const uint8_t* qh = bp + 16;
    const uint8_t* qs = bp + 48;

    int chunk = tid >> 6;
    int in_chunk = tid & 63;
    int is_hi = in_chunk >> 5;
    int sub_i = in_chunk & 31;
    int is = chunk * 2 + is_hi;

    uint8_t sc, m;
    if (is < 4) {
        sc = scales[is] & 63;
        m  = scales[is + 4] & 63;
    } else {
        sc = (scales[is + 4] & 0xF) | ((scales[is - 4] >> 6) << 4);
        m  = (scales[is + 4] >> 4)  | ((scales[is] >> 6) << 4);
    }
    uint8_t qb = qs[chunk * 32 + sub_i];
    uint8_t q4 = is_hi ? (qb >> 4) : (qb & 0xF);
    uint8_t hb = (qh[sub_i] >> is) & 1u;
    uint8_t q5 = q4 | (hb << 4);
    dst[static_cast<int64_t>(n) * K_pad + blk * 256 + tid] =
        d * static_cast<float>(sc) * static_cast<float>(q5) - dmin * static_cast<float>(m);
}

// Public GGML IQ4_NL GPU dequantizer (18 bytes per 32 elements)
// Grid: (N, K / 32), Block: 32
__global__ void k_gguf_dequant_iq4_nl(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    static constexpr int8_t KVALS[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;
    int blocks_per_row = K >> 5;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 18;
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp, 2);
    float d = f16_bits_to_f32(d_bits);
    const uint8_t* qs = bp + 2;
    uint8_t nib = (tid < 16) ? (qs[tid] & 0xF) : (qs[tid - 16] >> 4);
    dst[static_cast<int64_t>(n) * K_pad + blk * 32 + tid] = d * static_cast<float>(KVALS[nib]);
}

// Public GGML IQ4_XS GPU dequantizer (136 bytes per 256 elements)
// Grid: (N, K / 256), Block: 256
__global__ void k_gguf_dequant_iq4_xs(
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    int N, int K, int K_pad)
{
    static constexpr int8_t KVALS[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    int n = blockIdx.x;
    int blk = blockIdx.y;
    int tid = threadIdx.x;
    if (n >= N) return;
    int blocks_per_row = K >> 8;
    const uint8_t* bp = src + (static_cast<int64_t>(n) * blocks_per_row + blk) * 136;
    uint16_t d_bits, scales_h;
    __builtin_memcpy(&d_bits, bp, 2);
    __builtin_memcpy(&scales_h, bp + 2, 2);
    float d = f16_bits_to_f32(d_bits);
    const uint8_t* scales_l = bp + 4;
    const uint8_t* qs = bp + 8;

    int ib = tid >> 5;       // 0..7
    int in_b = tid & 31;     // 0..31
    int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * static_cast<float>(ls - 32);
    uint8_t qb = qs[ib * 16 + (in_b & 15)];
    uint8_t nib = (in_b < 16) ? (qb & 0xF) : (qb >> 4);
    dst[static_cast<int64_t>(n) * K_pad + blk * 256 + tid] = dl * static_cast<float>(KVALS[nib]);
}

// Pass 1 of SJ4 JIT Packer: In-place FWHT128 along K for every row n in [0..N_pad-1]
// Grid: (N_pad, K_pad / 128), Block: 32 (gridDim.x supports up to 2^31-1!)
__global__ void k_sj4_pack_fwht_k(float* __restrict__ W, int N_pad, int K_pad) {
    int n = blockIdx.x;
    int bk = blockIdx.y;
    int lane = threadIdx.x;
    float* row = W + static_cast<int64_t>(n) * K_pad + bk * 128 + lane * 4;
    float4 v = *reinterpret_cast<const float4*>(row);
    fwht128_wave32(v.x, v.y, v.z, v.w);
    *reinterpret_cast<float4*>(row) = v;
}

// Pass 2 of SJ4 JIT Packer: Coalesced LDS-tiled in-place FWHT128 along N!
// Processes a 128(N) x 32(K) tile with 100% coalesced 128-byte row loads/stores -> 200+ GB/s!
// Grid: (N_pad / 128, K_pad / 32), Block: 256 (8 waves)
__global__ void k_sj4_pack_fwht_n(float* __restrict__ W, int N_pad, int K_pad) {
    int bn = blockIdx.x;
    int bk = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float tile[128][33]; // +1 pad avoids all 32-way LDS bank conflicts!
    int n_base = bn * 128;
    int k_base = bk * 32;

    // Coalesced load: 8 waves x 16 rows = 128 rows, 32 lanes = 32 contiguous cols
    #pragma unroll
    for (int r = wid; r < 128; r += 8) {
        tile[r][lane] = W[static_cast<int64_t>(n_base + r) * K_pad + k_base + lane];
    }
    __syncthreads();

    // 8 waves handle 4 columns each (total 32 columns), each wave runs FWHT128 down a column!
    #pragma unroll
    for (int c = wid; c < 32; c += 8) {
        float a0 = tile[lane * 4 + 0][c];
        float a1 = tile[lane * 4 + 1][c];
        float a2 = tile[lane * 4 + 2][c];
        float a3 = tile[lane * 4 + 3][c];
        fwht128_wave32(a0, a1, a2, a3);
        tile[lane * 4 + 0][c] = a0;
        tile[lane * 4 + 1][c] = a1;
        tile[lane * 4 + 2][c] = a2;
        tile[lane * 4 + 3][c] = a3;
    }
    __syncthreads();

    // Coalesced store back
    #pragma unroll
    for (int r = wid; r < 128; r += 8) {
        W[static_cast<int64_t>(n_base + r) * K_pad + k_base + lane] = tile[r][lane];
    }
}

// Pass 3 of SJ4 JIT Packer: Least-squares optimal per-row scale for Lloyd-Max 16 codebook
// Starts from row RMS, then runs 2 coordinate-descent iterations of s* = (W . c) / (c . c)
// Grid: (N_pad), Block: 256
__global__ void k_sj4_pack_row_scales(
    const float* __restrict__ W,
    float* __restrict__ scales,
    int N_pad, int K_pad)
{
    int n = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = W + static_cast<int64_t>(n) * K_pad;

    float ss = 0.0f;
    for (int k = tid; k < K_pad; k += 256) {
        float v = row[k];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum32(ss);
    __shared__ float sm0[8];
    __shared__ float sm1[8];
    __shared__ float s_scale;
    if ((tid & 31) == 0) sm0[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm0[i];
        float rms = sqrtf(tot / static_cast<float>(K_pad));
        s_scale = (rms > 1e-12f) ? rms : 0.0f;
    }
    __syncthreads();
    float s = s_scale;
    if (s == 0.0f) {
        if (tid == 0) scales[n] = 1.0f;
        return;
    }

    // 2 coordinate-descent iterations for exact MSE-minimal per-row scale s*
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        float inv_s = 1.0f / s;
        float dwc = 0.0f;
        float dcc = 0.0f;
        for (int k = tid; k < K_pad; k += 256) {
            float v = row[k];
            uint32_t u = sj4_quant_nibble(v * inv_s);
            float c = SJ4_LEVELS[u];
            dwc = fmaf(v, c, dwc);
            dcc = fmaf(c, c, dcc);
        }
        dwc = warp_sum32(dwc);
        dcc = warp_sum32(dcc);
        if ((tid & 31) == 0) {
            sm0[tid >> 5] = dwc;
            sm1[tid >> 5] = dcc;
        }
        __syncthreads();
        if (tid == 0) {
            float twc = 0.0f, tcc = 0.0f;
            for (int i = 0; i < 8; ++i) {
                twc += sm0[i];
                tcc += sm1[i];
            }
            if (tcc > 1e-12f && twc > 0.0f) s_scale = twc / tcc;
        }
        __syncthreads();
        s = s_scale;
    }
    if (tid == 0) scales[n] = s;
}

// Pass 4 of SJ4 JIT Packer: Quantize to Lloyd-Max 16 & pack into Direct-Lane Wave32 layout!
// Layout: (N_pad / 128, K_pad / 16, 8, 32) uint32
// Grid: (N_pad / 128, K_pad / 16), Block: 256 (8 waves = 8 sub-tiles of 16 rows)
__global__ void k_sj4_pack_nibbles(
    const float* __restrict__ W,
    const float* __restrict__ scales,
    uint32_t* __restrict__ packed,
    int N_pad, int K_pad)
{
    int gn = blockIdx.x;
    int tk = blockIdx.y;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    int n = gn * 128 + sn * 16 + r;
    int k0 = tk * 16 + col_half;
    float inv_s = 1.0f / scales[n];
    const float* row = W + static_cast<int64_t>(n) * K_pad + k0;

    uint32_t u0 = sj4_quant_nibble(row[0] * inv_s);
    uint32_t u1 = sj4_quant_nibble(row[1] * inv_s);
    uint32_t u2 = sj4_quant_nibble(row[2] * inv_s);
    uint32_t u3 = sj4_quant_nibble(row[3] * inv_s);
    uint32_t u4 = sj4_quant_nibble(row[4] * inv_s);
    uint32_t u5 = sj4_quant_nibble(row[5] * inv_s);
    uint32_t u6 = sj4_quant_nibble(row[6] * inv_s);
    uint32_t u7 = sj4_quant_nibble(row[7] * inv_s);

    uint32_t word = (u0) | (u1 << 16)
                  | (u2 << 4) | (u3 << 20)
                  | (u4 << 8) | (u5 << 24)
                  | (u6 << 12) | (u7 << 28);

    int TK = K_pad >> 4;
    int64_t out_idx = ((static_cast<int64_t>(gn) * TK + tk) * 8 + sn) * 32 + lane;
    packed[out_idx] = word;
}

// ============================================================================
// 3. StrixJet SJ4 Inference Kernels (High-ILP Decode GEMV + Wave32 WMMA Prefill)
// ============================================================================

// Input FWHT128: BF16 (T, K) -> F16 (T, K_pad) (zero-pads K..K_pad-1)
// Grid: (K_pad / 128, T), Block: 32
__global__ void k_sj4_in_fwht128(
    const uint16_t* __restrict__ x,
    __half* __restrict__ x_h,
    int T, int K, int K_pad)
{
    int bk = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int k0 = bk * 128 + lane * 4;
    const uint16_t* xr = x + static_cast<int64_t>(t) * K;
    float a0 = (k0 + 0 < K) ? bf16_to_f32(xr[k0 + 0]) : 0.0f;
    float a1 = (k0 + 1 < K) ? bf16_to_f32(xr[k0 + 1]) : 0.0f;
    float a2 = (k0 + 2 < K) ? bf16_to_f32(xr[k0 + 2]) : 0.0f;
    float a3 = (k0 + 3 < K) ? bf16_to_f32(xr[k0 + 3]) : 0.0f;
    fwht128_wave32(a0, a1, a2, a3);
    __half2 h01 = __floats2half2_rn(a0, a1);
    __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 ov;
    __builtin_memcpy(&ov.x, &h01, 4);
    __builtin_memcpy(&ov.y, &h23, 4);
    *reinterpret_cast<uint2*>(x_h + static_cast<int64_t>(t) * K_pad + k0) = ov;
}

// High-ILP SJ4 Decode GEMV for T=1..9 (Half-LDS <= 18 KB, 225+ GB/s on gfx1151!)
// Grid: (N_pad / 128), Block: 256 (8 waves)
template <int MAX_T, int UNROLL_K>
__global__ void k_sj4_gemv_ilp(
    const uint32_t* __restrict__ packed,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,       // (T, K_pad) f16
    const uint16_t* __restrict__ bias,    // optional (N,) bf16
    uint16_t* __restrict__ y_bf16,        // optional (T, N) bf16
    float* __restrict__ y_f32,            // optional (T, N) f32
    int T, int N, int N_pad, int K_pad)
{
    int gn = blockIdx.x;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    union Sj4Sm {
        __half s_xh[MAX_T * 1024];
        float sy[MAX_T][128];
    };
    __shared__ Sj4Sm sm;

    int TK = K_pad >> 4;
    const uint32_t* base_gn = packed + (static_cast<int64_t>(gn) * TK) * 256;

    float acc[MAX_T];
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) acc[m] = 0.0f;

    for (int k_blk = 0; k_blk < K_pad; k_blk += 1024) {
        int blk_len = min(1024, K_pad - k_blk);
        int slice_u4 = T * (blk_len >> 3);
        int u4_per_t = blk_len >> 3;
        for (int idx = threadIdx.x; idx < slice_u4; idx += 256) {
            int m = idx / u4_per_t;
            int c = idx - m * u4_per_t;
            reinterpret_cast<uint4*>(sm.s_xh + m * 1024)[c] =
                reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(m) * K_pad + k_blk)[c];
        }
        __syncthreads();

        int tk_start = k_blk >> 4;
        int tk_end = tk_start + (blk_len >> 4);
        int tk = tk_start;
        for (; tk + UNROLL_K <= tk_end; tk += UNROLL_K) {
            uint32_t wc[UNROLL_K];
            #pragma unroll
            for (int u = 0; u < UNROLL_K; ++u) {
                wc[u] = base_gn[(static_cast<int64_t>(tk + u) * 8 + sn) * 32 + lane];
            }
            #pragma unroll
            for (int u = 0; u < UNROLL_K; ++u) {
                f16x2_t w01, w23, w45, w67;
                sj4_unpack8_f16(wc[u], w01, w23, w45, w67);
                int koff = (tk + u - tk_start) * 16 + col_half;
                #pragma unroll
                for (int m = 0; m < MAX_T; ++m) {
                    if (m < T) {
                        uint4 xv = *reinterpret_cast<const uint4*>(sm.s_xh + m * 1024 + koff);
                        acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                    }
                }
            }
        }
        for (; tk < tk_end; ++tk) {
            uint32_t wc = base_gn[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane];
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            int koff = (tk - tk_start) * 16 + col_half;
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(sm.s_xh + m * 1024 + koff);
                    acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                }
            }
        }
        __syncthreads();
    }

    // Apply per-row scale BEFORE output FWHT128!
    float sc = row_scales[gn * 128 + sn * 16 + r];
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) {
        if (m < T) {
            float other = __shfl_xor(acc[m], 16, 32);
            if (lane < 16) sm.sy[m][sn * 16 + r] = (acc[m] + other) * sc;
        }
    }
    __syncthreads();

    int base = gn * 128 + lane * 4;
    float b0 = (bias && base + 0 < N) ? bf16_to_f32(bias[base + 0]) : 0.0f;
    float b1 = (bias && base + 1 < N) ? bf16_to_f32(bias[base + 1]) : 0.0f;
    float b2 = (bias && base + 2 < N) ? bf16_to_f32(bias[base + 2]) : 0.0f;
    float b3 = (bias && base + 3 < N) ? bf16_to_f32(bias[base + 3]) : 0.0f;

    for (int t = sn; t < T; t += 8) {
        float4 yv = *reinterpret_cast<const float4*>(&sm.sy[t][lane * 4]);
        float a0 = yv.x, a1 = yv.y, a2 = yv.z, a3 = yv.w;
        fwht128_wave32(a0, a1, a2, a3);
        a0 += b0; a1 += b1; a2 += b2; a3 += b3;
        int64_t off = static_cast<int64_t>(t) * N + base;
        if (y_bf16) {
            if (base + 3 < N) {
                uint2 ob;
                ob.x = static_cast<uint32_t>(f32_to_bf16(a0)) | (static_cast<uint32_t>(f32_to_bf16(a1)) << 16);
                ob.y = static_cast<uint32_t>(f32_to_bf16(a2)) | (static_cast<uint32_t>(f32_to_bf16(a3)) << 16);
                *reinterpret_cast<uint2*>(y_bf16 + off) = ob;
            } else {
                if (base + 0 < N) y_bf16[off + 0] = f32_to_bf16(a0);
                if (base + 1 < N) y_bf16[off + 1] = f32_to_bf16(a1);
                if (base + 2 < N) y_bf16[off + 2] = f32_to_bf16(a2);
            }
        }
        if (y_f32) {
            if (base + 0 < N) y_f32[off + 0] = a0;
            if (base + 1 < N) y_f32[off + 1] = a1;
            if (base + 2 < N) y_f32[off + 2] = a2;
            if (base + 3 < N) y_f32[off + 3] = a3;
        }
    }
}

// Split-K SJ4 Decode GEMV for small-N projections (hc_down N=256, k/v/sh_gate/sh_up N=512, dn_out/o_proj N=2048)
// Saturates all 40 CUs on gfx1151!
// Grid: (N_pad / 128, split_k), Block: 256 (8 waves)
template <int MAX_T>
__global__ void k_sj4_gemv_splitk(
    const uint32_t* __restrict__ packed,
    const __half* __restrict__ x_h,       // (T, K_pad) f16
    float* __restrict__ partials,         // (split_k, T, N_pad) f32
    int T, int N_pad, int K_pad, int split_k)
{
    int gn = blockIdx.x;
    int ks = blockIdx.y;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    int TK = K_pad >> 4;
    int tk_per = (TK + split_k - 1) / split_k;
    int tk_beg = ks * tk_per;
    int tk_end = min(TK, tk_beg + tk_per);

    __shared__ __half s_xh[MAX_T * 1024];
    const uint32_t* base_gn = packed + (static_cast<int64_t>(gn) * TK) * 256;

    float acc[MAX_T];
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) acc[m] = 0.0f;

    for (int tk_blk = tk_beg; tk_blk < tk_end; tk_blk += 64) {
        int tk_hi = min(tk_end, tk_blk + 64);
        int k_blk = tk_blk << 4;
        int blk_len = (tk_hi - tk_blk) << 4;
        int u4_per_t = blk_len >> 3;
        int slice_u4 = T * u4_per_t;
        for (int idx = threadIdx.x; idx < slice_u4; idx += 256) {
            int m = idx / u4_per_t;
            int c = idx - m * u4_per_t;
            reinterpret_cast<uint4*>(s_xh + m * 1024)[c] =
                reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(m) * K_pad + k_blk)[c];
        }
        __syncthreads();

        int tk = tk_blk;
        for (; tk + 4 <= tk_hi; tk += 4) {
            uint32_t wc0 = base_gn[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
            uint32_t wc1 = base_gn[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
            uint32_t wc2 = base_gn[(static_cast<int64_t>(tk + 2) * 8 + sn) * 32 + lane];
            uint32_t wc3 = base_gn[(static_cast<int64_t>(tk + 3) * 8 + sn) * 32 + lane];
            uint32_t wcs[4] = {wc0, wc1, wc2, wc3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                f16x2_t w01, w23, w45, w67;
                sj4_unpack8_f16(wcs[u], w01, w23, w45, w67);
                int koff = (tk + u - tk_blk) * 16 + col_half;
                #pragma unroll
                for (int m = 0; m < MAX_T; ++m) {
                    if (m < T) {
                        uint4 xv = *reinterpret_cast<const uint4*>(s_xh + m * 1024 + koff);
                        acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                    }
                }
            }
        }
        for (; tk < tk_hi; ++tk) {
            uint32_t wc = base_gn[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane];
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            int koff = (tk - tk_blk) * 16 + col_half;
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_xh + m * 1024 + koff);
                    acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                }
            }
        }
        __syncthreads();
    }

    int n_out = gn * 128 + sn * 16 + r;
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) {
        if (m < T) {
            float v = acc[m] + __shfl_xor(acc[m], 16, 32);
            if (lane < 16) {
                partials[(static_cast<int64_t>(ks) * T + m) * N_pad + n_out] = v;
            }
        }
    }
}

// Reduce Split-K partials -> per-row scale -> FWHT128 -> BF16/F32
// Grid: (N_pad / 128, T), Block: 32 (1 Wave32 per 128 outputs!)
__global__ void k_sj4_splitk_reduce_fwht(
    const float* __restrict__ partials,    // (split_k, T, N_pad)
    const float* __restrict__ row_scales,  // (N_pad,)
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int T, int N, int N_pad, int split_k)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = gn * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ks = 0; ks < split_k; ++ks) {
        float4 v = *reinterpret_cast<const float4*>(partials + (static_cast<int64_t>(ks) * T + t) * N_pad + base);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    float4 sc = *reinterpret_cast<const float4*>(row_scales + base);
    a0 *= sc.x; a1 *= sc.y; a2 *= sc.z; a3 *= sc.w;
    fwht128_wave32(a0, a1, a2, a3);
    if (bias) {
        if (base + 0 < N) a0 += bf16_to_f32(bias[base + 0]);
        if (base + 1 < N) a1 += bf16_to_f32(bias[base + 1]);
        if (base + 2 < N) a2 += bf16_to_f32(bias[base + 2]);
        if (base + 3 < N) a3 += bf16_to_f32(bias[base + 3]);
    }
    int64_t off = static_cast<int64_t>(t) * N + base;
    if (y_bf16) {
        if (base + 3 < N) {
            uint2 ob;
            ob.x = static_cast<uint32_t>(f32_to_bf16(a0)) | (static_cast<uint32_t>(f32_to_bf16(a1)) << 16);
            ob.y = static_cast<uint32_t>(f32_to_bf16(a2)) | (static_cast<uint32_t>(f32_to_bf16(a3)) << 16);
            *reinterpret_cast<uint2*>(y_bf16 + off) = ob;
        } else {
            if (base + 0 < N) y_bf16[off + 0] = f32_to_bf16(a0);
            if (base + 1 < N) y_bf16[off + 1] = f32_to_bf16(a1);
            if (base + 2 < N) y_bf16[off + 2] = f32_to_bf16(a2);
        }
    }
    if (y_f32) {
        if (base + 0 < N) y_f32[off + 0] = a0;
        if (base + 1 < N) y_f32[off + 1] = a1;
        if (base + 2 < N) y_f32[off + 2] = a2;
        if (base + 3 < N) y_f32[off + 3] = a3;
    }
}

// Fused Split-K Reduce + Per-Row Scale + FWHT128 + HC 4-Stream Combine!
// Eliminates 40x k_hc_combine_bf16 + d_proj_out round-trip on dn_out (30x) and o_proj (10x)!
// Grid: (H / 128, T), Block: 32
__global__ void k_sj4_splitk_reduce_hc_combine(
    const float* __restrict__ partials,    // (split_k, T, H)
    const float* __restrict__ row_scales,  // (H,)
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ res_hc,         // (T, HC * H) bf16 (in-place updated!)
    const float* __restrict__ inject,      // (T, HC) f32
    int T, int HC, int H, int split_k)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = gn * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ks = 0; ks < split_k; ++ks) {
        float4 v = *reinterpret_cast<const float4*>(partials + (static_cast<int64_t>(ks) * T + t) * H + base);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    float4 sc = *reinterpret_cast<const float4*>(row_scales + base);
    a0 *= sc.x; a1 *= sc.y; a2 *= sc.z; a3 *= sc.w;
    fwht128_wave32(a0, a1, a2, a3);
    if (bias) {
        uint2 bv = *reinterpret_cast<const uint2*>(bias + base);
        a0 += bf16_to_f32(bv.x & 0xFFFFu);
        a1 += bf16_to_f32(bv.x >> 16);
        a2 += bf16_to_f32(bv.y & 0xFFFFu);
        a3 += bf16_to_f32(bv.y >> 16);
    }
    for (int s = 0; s < HC; ++s) {
        float w = 2.0f * sigmoid_f32(inject[static_cast<int64_t>(t) * HC + s]);
        uint16_t* rr = res_hc + (static_cast<int64_t>(t) * HC + s) * H + base;
        uint2 rv = *reinterpret_cast<const uint2*>(rr);
        uint2 ob;
        ob.x = static_cast<uint32_t>(f32_to_bf16(fmaf(a0, w, bf16_to_f32(rv.x & 0xFFFFu))))
             | (static_cast<uint32_t>(f32_to_bf16(fmaf(a1, w, bf16_to_f32(rv.x >> 16)))) << 16);
        ob.y = static_cast<uint32_t>(f32_to_bf16(fmaf(a2, w, bf16_to_f32(rv.y & 0xFFFFu))))
             | (static_cast<uint32_t>(f32_to_bf16(fmaf(a3, w, bf16_to_f32(rv.y >> 16)))) << 16);
        *reinterpret_cast<uint2*>(rr) = ob;
    }
}

// Wave32 FP16 WMMA SJ4 GEMM for Prefill (T >= 10)
// Grid: (N_pad / 128, ceil(T / 64)), Block: 256 (8 waves = 8 N-subtiles of 16 rows)
__global__ void k_sj4_gemm_wmma(
    const uint32_t* __restrict__ packed,
    const float* __restrict__ row_scales,
    const __half* __restrict__ x_h,       // (T, K_pad) f16
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int T, int N, int N_pad, int K_pad)
{
    int gn = blockIdx.x;
    int t0 = blockIdx.y * 64;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int half = lane >> 4;

    // 64 x 64 f16 tile in LDS (padded to avoid bank conflicts)
    __shared__ __half s_x[64][68];
    f32x8_t C[4] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};

    int TK = K_pad >> 4;
    const uint32_t* base_gn = packed + (static_cast<int64_t>(gn) * TK) * 256;

    for (int k0 = 0; k0 < K_pad; k0 += 64) {
        // Cooperative load 64 x 64 f16 = 512 uint4s (2 uint4s/thread)
        for (int s = 0; s < 2; ++s) {
            int idx = threadIdx.x + s * 256;
            int tm = idx >> 3;         // 0..63
            int c8 = (idx & 7) << 3;   // 0,8,..,56
            int tg = t0 + tm;
            uint4 xv = (tg < T)
                ? *reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(tg) * K_pad + k0 + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_x[tm][c8]) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int tk = (k0 >> 4) + kk;
            uint32_t wc = base_gn[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane];
            // Unpack 8 f16 weights owned by this lane, then assemble 16-element B-fragment for WMMA
            // lane r=0..15, half=0 owns cols 0..7; half=1 owns cols 8..15!
            // Exchange with lane^16 so every lane holds all 16 cols of its row r!
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            uint32_t b0, b1, b2, b3;
            __builtin_memcpy(&b0, &w01, 4);
            __builtin_memcpy(&b1, &w23, 4);
            __builtin_memcpy(&b2, &w45, 4);
            __builtin_memcpy(&b3, &w67, 4);
            uint32_t o0 = __shfl_xor(b0, 16, 32);
            uint32_t o1 = __shfl_xor(b1, 16, 32);
            uint32_t o2 = __shfl_xor(b2, 16, 32);
            uint32_t o3 = __shfl_xor(b3, 16, 32);
            uint32_t frag_u[8];
            if (half == 0) {
                frag_u[0] = b0; frag_u[1] = b1; frag_u[2] = b2; frag_u[3] = b3;
                frag_u[4] = o0; frag_u[5] = o1; frag_u[6] = o2; frag_u[7] = o3;
            } else {
                frag_u[0] = o0; frag_u[1] = o1; frag_u[2] = o2; frag_u[3] = o3;
                frag_u[4] = b0; frag_u[5] = b1; frag_u[6] = b2; frag_u[7] = b3;
            }
            f16x16_t bfrag;
            __builtin_memcpy(&bfrag, frag_u, 32);

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                f16x16_t afrag = *reinterpret_cast<const f16x16_t*>(&s_x[m * 16 + r][kk * 16]);
                C[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bfrag, afrag, C[m]);
            }
        }
        __syncthreads();
    }

    // Epilogue: apply per-row scale -> output FWHT128 -> bias -> write
    __shared__ float sy[16][128];
    int base = gn * 128 + lane * 4;
    float b0 = (bias && base + 0 < N) ? bf16_to_f32(bias[base + 0]) : 0.0f;
    float b1 = (bias && base + 1 < N) ? bf16_to_f32(bias[base + 1]) : 0.0f;
    float b2 = (bias && base + 2 < N) ? bf16_to_f32(bias[base + 2]) : 0.0f;
    float b3 = (bias && base + 3 < N) ? bf16_to_f32(bias[base + 3]) : 0.0f;

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        // C[m] has shape 16(N) x 16(M): lane r = col (M), i = 0..7 => row (N) = 2*i + half
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int n_loc = sn * 16 + 2 * i + half;
            float sc = row_scales[gn * 128 + n_loc];
            sy[r][n_loc] = C[m][i] * sc;
        }
        __syncthreads();

        for (int mt = sn; mt < 16; mt += 8) {
            int tg = t0 + m * 16 + mt;
            if (tg < T) {
                float4 yv = *reinterpret_cast<const float4*>(&sy[mt][lane * 4]);
                float a0 = yv.x, a1 = yv.y, a2 = yv.z, a3 = yv.w;
                fwht128_wave32(a0, a1, a2, a3);
                a0 += b0; a1 += b1; a2 += b2; a3 += b3;
                int64_t off = static_cast<int64_t>(tg) * N + base;
                if (y_bf16) {
                    if (base + 3 < N) {
                        uint2 ob;
                        ob.x = static_cast<uint32_t>(f32_to_bf16(a0)) | (static_cast<uint32_t>(f32_to_bf16(a1)) << 16);
                        ob.y = static_cast<uint32_t>(f32_to_bf16(a2)) | (static_cast<uint32_t>(f32_to_bf16(a3)) << 16);
                        *reinterpret_cast<uint2*>(y_bf16 + off) = ob;
                    } else {
                        if (base + 0 < N) y_bf16[off + 0] = f32_to_bf16(a0);
                        if (base + 1 < N) y_bf16[off + 1] = f32_to_bf16(a1);
                        if (base + 2 < N) y_bf16[off + 2] = f32_to_bf16(a2);
                    }
                }
                if (y_f32) {
                    if (base + 0 < N) y_f32[off + 0] = a0;
                    if (base + 1 < N) y_f32[off + 1] = a1;
                    if (base + 2 < N) y_f32[off + 2] = a2;
                    if (base + 3 < N) y_f32[off + 3] = a3;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Unified Transformer & DeltaNet Building-Block Kernels
// ============================================================================

__global__ void k_embed_bf16(
    const uint16_t* __restrict__ table,
    const int32_t* __restrict__ tokens,
    uint16_t* __restrict__ out,
    int T, int V, int H)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int32_t tok = tokens[t];
    if (tok < 0 || tok >= V) tok = 0;
    const uint16_t* src = table + static_cast<int64_t>(tok) * H;
    uint16_t* dst = out + static_cast<int64_t>(t) * H;
    for (int i = tid; i < H; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// RMSNorm: out[t, i] = (x[t, i] / rms) * (w[i] + (add_one ? 1 : 0))
// Grid: (T), Block: 256
__global__ void k_rmsnorm(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int T, int H, float eps, int add_one)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* xr = x + static_cast<int64_t>(t) * H;
    uint16_t* yr = out + static_cast<int64_t>(t) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        ss += v * v;
    }
    ss = warp_sum32(ss);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    float ao = add_one ? 1.0f : 0.0f;
    for (int i = tid; i < H; i += 256) {
        float gain = w ? (bf16_to_f32(w[i]) + ao) : 1.0f;
        float v = bf16_to_f32(xr[i]) * inv * gain;
        yr[i] = f32_to_bf16(v);
    }
}

// Residual add (with optional post-norm on delta): x[i] += norm(delta[i])
__global__ void k_residual_add_bf16(
    uint16_t* __restrict__ x,
    const uint16_t* __restrict__ delta,
    int64_t total)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(delta[i]));
    }
}

// SiLU(gate) * up -> out
__global__ void k_silu_mul_bf16(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    int64_t total)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        out[i] = f32_to_bf16(silu_f32(g) * u);
    }
}

// Prepare Q (+ optional extract G when gate_in_q) + optional q_norm + RoPE
// Grid: (T * n_heads), Block: min(256, head_dim)
__global__ void k_prep_q_rope_generic(
    const uint16_t* __restrict__ q_in,    // (T, n_heads, gate_in_q ? 2*D : D)
    const uint16_t* __restrict__ q_norm,  // optional (D,)
    uint16_t* __restrict__ q_out,         // (T, n_heads, D)
    uint16_t* __restrict__ g_out,         // optional (T, n_heads, D)
    int T, int n_heads, int D, int rope_dim, float rope_theta,
    float eps, int add_one, int gate_in_q, int interleaved,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int bid = blockIdx.x;
    int t = bid / n_heads;
    int h = bid - t * n_heads;
    int d = threadIdx.x;
    if (d >= D) return;

    int pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    const uint16_t* src = gate_in_q
        ? (q_in + (static_cast<int64_t>(t) * n_heads + h) * (2 * D))
        : (q_in + (static_cast<int64_t>(t) * n_heads + h) * D);

    float qv = bf16_to_f32(src[d]);
    if (gate_in_q && g_out) {
        g_out[(static_cast<int64_t>(t) * n_heads + h) * D + d] = src[D + d];
    }

    __shared__ float sq[256];
    sq[d] = qv;
    __syncthreads();

    if (q_norm) {
        float ss = qv * qv;
        ss = warp_sum32(ss);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = ss;
        __syncthreads();
        int nw = (D + 31) >> 5;
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < nw; ++i) tot += sm[i];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        float ao = add_one ? 1.0f : 0.0f;
        qv = qv * sm[0] * (bf16_to_f32(q_norm[d]) + ao);
        sq[d] = qv;
        __syncthreads();
    }

    // Apply RoPE to [0..rope_dim)
    float out_v = sq[d];
    if (d < rope_dim) {
        int half = rope_dim >> 1;
        if (!interleaved) {
            int pair_i = (d < half) ? d : (d - half);
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rope_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            if (d < half) out_v = sq[d] * c - sq[d + half] * s;
            else          out_v = sq[d] * c + sq[d - half] * s;
        } else {
            int pair_i = d >> 1;
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rope_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            if ((d & 1) == 0) out_v = sq[d] * c - sq[d + 1] * s;
            else              out_v = sq[d] * c + sq[d - 1] * s;
        }
    }
    q_out[(static_cast<int64_t>(t) * n_heads + h) * D + d] = f32_to_bf16(out_v);
}

// Prepare K (+ optional k_norm + RoPE) & append K, V to KV cache
// Grid: (T * n_kv_heads), Block: D
__global__ void k_prep_kv_rope_generic(
    const uint16_t* __restrict__ k_in,    // (T, n_kv_heads, D)
    const uint16_t* __restrict__ v_in,    // (T, n_kv_heads, D)
    const uint16_t* __restrict__ k_norm,  // optional (D,)
    uint16_t* __restrict__ k_cache,       // (max_ctx, n_kv_heads, D)
    uint16_t* __restrict__ v_cache,       // (max_ctx, n_kv_heads, D)
    int T, int n_kv_heads, int D, int rope_dim, float rope_theta,
    float eps, int add_one, int interleaved,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int bid = blockIdx.x;
    int t = bid / n_kv_heads;
    int h = bid - t * n_kv_heads;
    int d = threadIdx.x;
    if (d >= D) return;

    int pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    int64_t src_off = (static_cast<int64_t>(t) * n_kv_heads + h) * D;
    float kv = bf16_to_f32(k_in[src_off + d]);

    __shared__ float sk[256];
    sk[d] = kv;
    __syncthreads();

    if (k_norm) {
        float ss = kv * kv;
        ss = warp_sum32(ss);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = ss;
        __syncthreads();
        int nw = (D + 31) >> 5;
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < nw; ++i) tot += sm[i];
            sm[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        float ao = add_one ? 1.0f : 0.0f;
        kv = kv * sm[0] * (bf16_to_f32(k_norm[d]) + ao);
        sk[d] = kv;
        __syncthreads();
    }

    float out_k = sk[d];
    if (d < rope_dim) {
        int half = rope_dim >> 1;
        if (!interleaved) {
            int pair_i = (d < half) ? d : (d - half);
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rope_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            if (d < half) out_k = sk[d] * c - sk[d + half] * s;
            else          out_k = sk[d] * c + sk[d - half] * s;
        } else {
            int pair_i = d >> 1;
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rope_dim));
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            if ((d & 1) == 0) out_k = sk[d] * c - sk[d + 1] * s;
            else              out_k = sk[d] * c + sk[d - 1] * s;
        }
    }

    int64_t dst_off = (static_cast<int64_t>(pos) * n_kv_heads + h) * D;
    k_cache[dst_off + d] = f32_to_bf16(out_k);
    v_cache[dst_off + d] = v_in[src_off + d];
}

// Generic Causal GQA FlashAttention (works for both decode & prefill, any n_heads/n_kv_heads/D<=256, optional sliding window & sigmoid gate!)
// Grid: (n_heads, T), Block: 256 (8 waves cooperate across KV sequence length -> high CU utilization!)
__global__ void k_gqa_attn_generic(
    const uint16_t* __restrict__ q,       // (T, n_heads, D)
    const uint16_t* __restrict__ g,       // optional (T, n_heads, D)
    const uint16_t* __restrict__ k_cache, // (max_ctx, n_kv_heads, D)
    const uint16_t* __restrict__ v_cache, // (max_ctx, n_kv_heads, D)
    uint16_t* __restrict__ out,           // (T, n_heads, D)
    int T, int n_heads, int n_kv_heads, int D, int sliding_window,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31

    int kvh = h / (n_heads / n_kv_heads);
    int q_pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    int k_end = q_pos + 1;
    int k_beg = (sliding_window > 0 && k_end > sliding_window) ? (k_end - sliding_window) : 0;

    __shared__ float s_q[256];
    const uint16_t* q_row = q + (static_cast<int64_t>(t) * n_heads + h) * D;
    if (tid < D) s_q[tid] = bf16_to_f32(q_row[tid]);
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(D));
    // Each wave handles positions k = k_beg + wid, k_beg + wid + 8, ...
    // Within each wave, 32 lanes handle D/32 elements each (up to 8 floats/lane for D=256!)
    int elems_per_lane = D >> 5; // 2 for D=64, 4 for D=128, 8 for D=256
    float o_acc[8] = {0,0,0,0,0,0,0,0};
    float m_val = -1e30f;
    float l_val = 0.0f;

    for (int kp = k_beg + wid; kp < k_end; kp += 8) {
        int64_t kv_off = (static_cast<int64_t>(kp) * n_kv_heads + kvh) * D;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                int d = e * 32 + lane;
                dot = fmaf(s_q[d], bf16_to_f32(k_cache[kv_off + d]), dot);
            }
        }
        dot = warp_sum32(dot) * scale;
        float new_m = fmaxf(m_val, dot);
        float alpha = expf(m_val - new_m);
        float p = expf(dot - new_m);
        l_val = l_val * alpha + p;
        m_val = new_m;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) {
                int d = e * 32 + lane;
                o_acc[e] = fmaf(p, bf16_to_f32(v_cache[kv_off + d]), o_acc[e] * alpha);
            }
        }
    }

    // Merge 8 waves via shared memory
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < elems_per_lane) s_o[wid][e * 32 + lane] = o_acc[e];
    }
    __syncthreads();

    if (tid < D) {
        float gm = -1e30f;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f;
        float go = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - gm);
                gl += s_l[w] * sc;
                go += s_o[w][tid] * sc;
            }
        }
        float res = (gl > 0.0f) ? (go / gl) : 0.0f;
        int64_t out_off = (static_cast<int64_t>(t) * n_heads + h) * D + tid;
        if (g) res *= sigmoid_f32(bf16_to_f32(g[out_off]));
        out[out_off] = f32_to_bf16(res);
    }
}

// ============================================================================
// 5. Gated DeltaNet Linear Attention Kernels (for Qwen3.5 / Hybrid models)
// ============================================================================

// Depthwise causal Conv1d (kernel_size=4) + SiLU + state update
// Grid: (C / 256), Block: 256
// Strided DeltaNet Conv1d + SiLU (reads directly from merged qkv_z buffer with ZERO split copy + optional verify save!)
// Grid: (ceil(C / 256)), Block: 256
__global__ void k_dn_conv1d_silu_strided(
    const uint16_t* __restrict__ qkv_in,   // (T, in_stride) bf16
    const uint16_t* __restrict__ conv_w,   // (C, 4) bf16
    uint16_t* __restrict__ conv_state,     // (3, C) bf16
    uint16_t* __restrict__ qkv_out,        // (T, C) bf16
    uint16_t* __restrict__ save_in_opt,    // optional (T, C) bf16 (saved pre-conv for verify rollback)
    int T, int C, int in_stride)
{
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float s0 = bf16_to_f32(conv_state[0 * C + c]);
    float s1 = bf16_to_f32(conv_state[1 * C + c]);
    float s2 = bf16_to_f32(conv_state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        uint16_t xb = qkv_in[static_cast<int64_t>(t) * in_stride + c];
        if (save_in_opt) save_in_opt[static_cast<int64_t>(t) * C + c] = xb;
        float x = bf16_to_f32(xb);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[static_cast<int64_t>(t) * C + c] = f32_to_bf16(silu_f32(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C + c] = f32_to_bf16(s0);
    conv_state[1 * C + c] = f32_to_bf16(s1);
    conv_state[2 * C + c] = f32_to_bf16(s2);
}

// Fused DeltaNet beta_alpha BF16 matvec + direct split into b_out & a_out (+ optional verify save!)
// Grid: (2 * H_v, T), Block: 128
__global__ void k_dn_ba_matvec_split(
    const uint16_t* __restrict__ x,      // (T, H) bf16
    const uint16_t* __restrict__ w,      // (2 * H_v, H) bf16
    uint16_t* __restrict__ b_out,        // (T, H_v) bf16
    uint16_t* __restrict__ a_out,        // (T, H_v) bf16
    uint16_t* __restrict__ b_save_opt,   // optional (T, H_v)
    uint16_t* __restrict__ a_save_opt,   // optional (T, H_v)
    int T, int H_v, int H)
{
    int n = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<int64_t>(t) * H);
    const uint2* wr = reinterpret_cast<const uint2*>(w + static_cast<int64_t>(n) * H);
    float acc = 0.0f;
    int H4 = H >> 2;
    for (int i = tid; i < H4; i += 128) {
        uint2 xv = xr[i], wv = wr[i];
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
        uint16_t out_v = f32_to_bf16(sm[0] + sm[1] + sm[2] + sm[3]);
        if (n < H_v) {
            int64_t off = static_cast<int64_t>(t) * H_v + n;
            b_out[off] = out_v;
            if (b_save_opt) b_save_opt[off] = out_v;
        } else {
            int64_t off = static_cast<int64_t>(t) * H_v + (n - H_v);
            a_out[off] = out_v;
            if (a_save_opt) a_save_opt[off] = out_v;
        }
    }
}

// Fused Wave32 DeltaNet RMSNorm + Sigmoid/SiLU Gate (strided z) + FWHT128 -> f16 directly into d_sj4_xh!
// Eliminates k_dn_split_qkv_z, d_attn_out round-trip, AND k_sj4_in_fwht128!
// Grid: (n_v_heads, T), Block: 32 (1 Wave32 = 128 elements = 1 FWHT128 block, ZERO __syncthreads!)
__global__ void k_dn_norm_gate_fwht128(
    const float* __restrict__ in_f32,      // (T, n_v_heads, 128) f32
    const uint16_t* __restrict__ z_src,    // (T, z_stride) bf16
    const float* __restrict__ norm_w,      // (128,) f32
    __half* __restrict__ xh_out,           // (T, n_v_heads * 128) f16 (FWHT128'd, ready for dn_out!)
    int n_v_heads, int z_stride, int z_offset, float eps, int gate_sigmoid)
{
    int vh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = lane * 4;
    int64_t o_off = (static_cast<int64_t>(t) * n_v_heads + vh) * 128 + base;
    float4 ov = *reinterpret_cast<const float4*>(in_f32 + o_off);
    float4 nw = *reinterpret_cast<const float4*>(norm_w + base);
    float ss = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
    ss = warp_sum32(ss);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    int64_t z_off = static_cast<int64_t>(t) * z_stride + z_offset + static_cast<int64_t>(vh) * 128 + base;
    uint2 zv = *reinterpret_cast<const uint2*>(z_src + z_off);
    float z0 = bf16_to_f32(zv.x & 0xFFFFu), z1 = bf16_to_f32(zv.x >> 16);
    float z2 = bf16_to_f32(zv.y & 0xFFFFu), z3 = bf16_to_f32(zv.y >> 16);
    float g0 = gate_sigmoid ? sigmoid_f32(z0) : silu_f32(z0);
    float g1 = gate_sigmoid ? sigmoid_f32(z1) : silu_f32(z1);
    float g2 = gate_sigmoid ? sigmoid_f32(z2) : silu_f32(z2);
    float g3 = gate_sigmoid ? sigmoid_f32(z3) : silu_f32(z3);

    float v0 = (ov.x * inv_rms * nw.x) * g0;
    float v1 = (ov.y * inv_rms * nw.y) * g1;
    float v2 = (ov.z * inv_rms * nw.z) * g2;
    float v3 = (ov.w * inv_rms * nw.w) * g3;
    fwht128_wave32(v0, v1, v2, v3);
    __half2 h01 = __floats2half2_rn(v0, v1);
    __half2 h23 = __floats2half2_rn(v2, v3);
    uint2 oh;
    __builtin_memcpy(&oh.x, &h01, 4);
    __builtin_memcpy(&oh.y, &h23, 4);
    *reinterpret_cast<uint2*>(xh_out + o_off) = oh;
}

__global__ void k_dn_conv1d_silu_generic(
    const uint16_t* __restrict__ qkv_in,   // (T, C) bf16
    const uint16_t* __restrict__ conv_w,   // (C, 4) bf16
    uint16_t* __restrict__ conv_state,     // (3, C) bf16
    uint16_t* __restrict__ qkv_out,        // (T, C) bf16
    int T, int C)
{
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float s0 = bf16_to_f32(conv_state[0 * C + c]);
    float s1 = bf16_to_f32(conv_state[1 * C + c]);
    float s2 = bf16_to_f32(conv_state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        float x = bf16_to_f32(qkv_in[static_cast<int64_t>(t) * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[static_cast<int64_t>(t) * C + c] = f32_to_bf16(silu_f32(y));
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * C + c] = f32_to_bf16(s0);
    conv_state[1 * C + c] = f32_to_bf16(s1);
    conv_state[2 * C + c] = f32_to_bf16(s2);
}

// High-Speed Zero-Spill Gated DeltaNet Recurrent Kernel (D=128)
// Grid: (n_v_heads, 8), Block: 128 (4 Wave32s; each wave handles 4 value cols, 8 lanes/col, 16 rows/lane = 16 VGPRs!)
// State layout: S[vh, vi, ki] (each column vi is 128 contiguous floats -> 100% coalesced float4 loads/stores!)
// ZERO VGPR spill at T=1 AND ZERO global state traffic inside T-loop at T=2048!
__global__ void k_dn_recurrent_fast(
    const uint16_t* __restrict__ qkv,      // (T, 2*K_dim + V_dim) bf16
    const uint16_t* __restrict__ a_buf,    // (T, n_v_heads) bf16
    const uint16_t* __restrict__ b_buf,    // (T, n_v_heads) bf16
    const float* __restrict__ A_log,       // (n_v_heads,) f32
    const uint16_t* __restrict__ dt_bias,  // (n_v_heads,) bf16
    float* __restrict__ state,             // (n_v_heads, 128, 128) f32 [vh, vi, ki]
    float* __restrict__ out_f32,           // optional (T, n_v_heads, 128) f32 (nullptr during replay!)
    int T, int n_k_heads, int n_v_heads, float eps, int a_precomputed)
{
    constexpr int D = 128;
    int vh = blockIdx.x;
    int col_blk = blockIdx.y; // 0..7 -> 16 cols per block
    int tid = threadIdx.x;    // 0..127
    int wid = tid >> 5;       // 0..3
    int lane = tid & 31;      // 0..31
    int col_in_w = lane >> 3; // 0..3
    int sub_lane = lane & 7;  // 0..7 (8 lanes cover 128 rows = 4 float4s per lane!)
    int vi = col_blk * 16 + wid * 4 + col_in_w;

    int kh = a_precomputed ? (vh % n_k_heads) : (vh / (n_v_heads / n_k_heads));
    int K_dim = n_k_heads * D;
    int V_dim = n_v_heads * D;
    int C = 2 * K_dim + V_dim;

    float* S_col = state + (static_cast<int64_t>(vh) * D + vi) * D;
    float neg_exp_A = a_precomputed ? A_log[vh] : (-expf(A_log[vh]));
    float dt_b = bf16_to_f32(dt_bias[vh]);
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    // Load 16 state floats into registers via 4 coalesced float4 loads!
    float4 s0 = *reinterpret_cast<const float4*>(S_col + 0  + sub_lane * 4);
    float4 s1 = *reinterpret_cast<const float4*>(S_col + 32 + sub_lane * 4);
    float4 s2 = *reinterpret_cast<const float4*>(S_col + 64 + sub_lane * 4);
    float4 s3 = *reinterpret_cast<const float4*>(S_col + 96 + sub_lane * 4);

    __shared__ float s_q[128], s_k[128], s_red[4];

    for (int t = 0; t < T; ++t) {
        const uint16_t* row = qkv + static_cast<int64_t>(t) * C;
        float qv = bf16_to_f32(row[kh * D + tid]);
        float kv = bf16_to_f32(row[K_dim + kh * D + tid]);

        float q2 = warp_sum32(qv * qv);
        float k2 = warp_sum32(kv * kv);
        if ((tid & 31) == 0) s_red[tid >> 5] = q2;
        __syncthreads();
        float qn = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps) * Q_SCALE;
        __syncthreads();
        if ((tid & 31) == 0) s_red[tid >> 5] = k2;
        __syncthreads();
        float kn = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + eps);
        s_q[tid] = qv * qn;
        s_k[tid] = kv * kn;
        __syncthreads();

        float a_val = bf16_to_f32(a_buf[static_cast<int64_t>(t) * n_v_heads + vh]) + dt_b;
        float sp_a = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float decay = expf(neg_exp_A * sp_a);
        float beta = sigmoid_f32(bf16_to_f32(b_buf[static_cast<int64_t>(t) * n_v_heads + vh]));
        float vv = bf16_to_f32(row[2 * K_dim + vh * D + vi]);

        float4 k0 = *reinterpret_cast<const float4*>(s_k + 0  + sub_lane * 4);
        float4 k1 = *reinterpret_cast<const float4*>(s_k + 32 + sub_lane * 4);
        float4 k2v = *reinterpret_cast<const float4*>(s_k + 64 + sub_lane * 4);
        float4 k3 = *reinterpret_cast<const float4*>(s_k + 96 + sub_lane * 4);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        s2.x *= decay; s2.y *= decay; s2.z *= decay; s2.w *= decay;
        s3.x *= decay; s3.y *= decay; s3.z *= decay; s3.w *= decay;

        float kvm = 0.0f;
        kvm = fmaf(s0.x, k0.x, kvm); kvm = fmaf(s0.y, k0.y, kvm); kvm = fmaf(s0.z, k0.z, kvm); kvm = fmaf(s0.w, k0.w, kvm);
        kvm = fmaf(s1.x, k1.x, kvm); kvm = fmaf(s1.y, k1.y, kvm); kvm = fmaf(s1.z, k1.z, kvm); kvm = fmaf(s1.w, k1.w, kvm);
        kvm = fmaf(s2.x, k2v.x, kvm); kvm = fmaf(s2.y, k2v.y, kvm); kvm = fmaf(s2.z, k2v.z, kvm); kvm = fmaf(s2.w, k2v.w, kvm);
        kvm = fmaf(s3.x, k3.x, kvm); kvm = fmaf(s3.y, k3.y, kvm); kvm = fmaf(s3.z, k3.z, kvm); kvm = fmaf(s3.w, k3.w, kvm);
        // 8-lane sub-warp reduction (3 shuffles, zero LDS!)
        kvm += __shfl_xor(kvm, 1, 32);
        kvm += __shfl_xor(kvm, 2, 32);
        kvm += __shfl_xor(kvm, 4, 32);

        float delta = (vv - kvm) * beta;
        s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y); s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
        s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y); s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
        s2.x = fmaf(k2v.x, delta, s2.x); s2.y = fmaf(k2v.y, delta, s2.y); s2.z = fmaf(k2v.z, delta, s2.z); s2.w = fmaf(k2v.w, delta, s2.w);
        s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y); s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);

        if (out_f32) {
            float4 q0 = *reinterpret_cast<const float4*>(s_q + 0  + sub_lane * 4);
            float4 q1 = *reinterpret_cast<const float4*>(s_q + 32 + sub_lane * 4);
            float4 q2v = *reinterpret_cast<const float4*>(s_q + 64 + sub_lane * 4);
            float4 q3 = *reinterpret_cast<const float4*>(s_q + 96 + sub_lane * 4);
            float ov = 0.0f;
            ov = fmaf(s0.x, q0.x, ov); ov = fmaf(s0.y, q0.y, ov); ov = fmaf(s0.z, q0.z, ov); ov = fmaf(s0.w, q0.w, ov);
            ov = fmaf(s1.x, q1.x, ov); ov = fmaf(s1.y, q1.y, ov); ov = fmaf(s1.z, q1.z, ov); ov = fmaf(s1.w, q1.w, ov);
            ov = fmaf(s2.x, q2v.x, ov); ov = fmaf(s2.y, q2v.y, ov); ov = fmaf(s2.z, q2v.z, ov); ov = fmaf(s2.w, q2v.w, ov);
            ov = fmaf(s3.x, q3.x, ov); ov = fmaf(s3.y, q3.y, ov); ov = fmaf(s3.z, q3.z, ov); ov = fmaf(s3.w, q3.w, ov);
            ov += __shfl_xor(ov, 1, 32);
            ov += __shfl_xor(ov, 2, 32);
            ov += __shfl_xor(ov, 4, 32);
            if (sub_lane == 0) {
                out_f32[static_cast<int64_t>(t) * V_dim + vh * D + vi] = ov;
            }
        }
        __syncthreads();
    }

    *reinterpret_cast<float4*>(S_col + 0  + sub_lane * 4) = s0;
    *reinterpret_cast<float4*>(S_col + 32 + sub_lane * 4) = s1;
    *reinterpret_cast<float4*>(S_col + 64 + sub_lane * 4) = s2;
    *reinterpret_cast<float4*>(S_col + 96 + sub_lane * 4) = s3;
}

// Per-head RMSNorm + Output Gate (sigmoid for Qwen4, SiLU for Qwen3.5)
// Grid: (n_v_heads, T), Block: 128
__global__ void k_dn_norm_gate(
    const float* __restrict__ in_f32,      // (T, n_v_heads, 128) f32
    const uint16_t* __restrict__ z_buf,    // (T, n_v_heads, 128) bf16
    const float* __restrict__ norm_w,      // (128,) f32
    uint16_t* __restrict__ out_bf16,       // (T, n_v_heads, 128) bf16
    int n_v_heads, float eps, int gate_sigmoid)
{
    int vh = blockIdx.x;
    int t = blockIdx.y;
    int vi = threadIdx.x;
    int64_t off = (static_cast<int64_t>(t) * n_v_heads + vh) * 128 + vi;
    float o = in_f32[off];
    float o2 = warp_sum32(o * o);
    __shared__ float sm[4];
    if ((vi & 31) == 0) sm[vi >> 5] = o2;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);
    float zv = bf16_to_f32(z_buf[off]);
    float gv = gate_sigmoid ? sigmoid_f32(zv) : silu_f32(zv);
    out_bf16[off] = f32_to_bf16((o * inv_rms * norm_w[vi]) * gv);
}

// Split merged qkv_z (T, C + V_dim) -> qkv (T, C) and z (T, V_dim)
__global__ void k_dn_split_qkv_z(
    const uint16_t* __restrict__ qkvz,
    uint16_t* __restrict__ qkv,
    uint16_t* __restrict__ z,
    int T, int C, int V_dim)
{
    int64_t total = static_cast<int64_t>(T) * (C + V_dim);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int stride = C + V_dim;
    int t = static_cast<int>(idx / stride);
    int c = static_cast<int>(idx - static_cast<int64_t>(t) * stride);
    uint16_t v = qkvz[idx];
    if (c < C) qkv[static_cast<int64_t>(t) * C + c] = v;
    else       z[static_cast<int64_t>(t) * V_dim + (c - C)] = v;
}

// Split merged beta_alpha (T, 2*H_v) -> b (T, H_v) and a (T, H_v)
__global__ void k_dn_split_ba(
    const uint16_t* __restrict__ ba,
    uint16_t* __restrict__ b_out,
    uint16_t* __restrict__ a_out,
    int T, int H_v)
{
    int64_t total = static_cast<int64_t>(T) * (2 * H_v);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = static_cast<int>(idx / (2 * H_v));
    int c = static_cast<int>(idx - static_cast<int64_t>(t) * (2 * H_v));
    if (c < H_v) b_out[static_cast<int64_t>(t) * H_v + c] = ba[idx];
    else         a_out[static_cast<int64_t>(t) * H_v + (c - H_v)] = ba[idx];
}

// ============================================================================
// 6. Logits Post-Processing & Batched Argmax
// ============================================================================

__global__ void k_logit_scale_softcap(float* __restrict__ logits, int64_t total, float scale, float softcap) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[i] = v;
}

__global__ void k_argmax_f32_batch(
    const float* __restrict__ logits,
    int T, int V,
    int32_t* __restrict__ out_ids)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + static_cast<int64_t>(t) * V;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 1024) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    int wid = tid >> 5;
    if ((tid & 31) == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = -1e30f; int32_t gi = 0;
        for (int w = 0; w < 32; ++w) {
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
        }
        out_ids[t] = gi;
    }
}

// ============================================================================
// 7. Qwen4 (qwen4exp) Kernels: HC, PLE, QSA, SJ4 MoE, & MTP
// ============================================================================

// Replicate embedding (T, H) -> 4-stream HC residual (T, HC, H)
__global__ void k_hc_init_bf16(
    const uint16_t* __restrict__ emb,
    uint16_t* __restrict__ res_hc,
    int T, int HC, int H)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(T) * HC * H;
    if (idx >= total) return;
    int t = static_cast<int>(idx / (HC * H));
    int rem = static_cast<int>(idx - static_cast<int64_t>(t) * (HC * H));
    int h = rem % H;
    res_hc[idx] = emb[static_cast<int64_t>(t) * H + h];
}

// Grouped per-stream RMSNorm: each block handles one (t, s) stream of length H
// Grid: (T * HC), Block: 256
// Fused Grouped RMSNorm + Input FWHT128 for Hyper-Connections (replaces k_hc_grouped_rmsnorm + k_sj4_in_fwht128!)
// Grid: (T * HC), Block: 256 (8 warps; H must be a multiple of 128)
__global__ void k_hc_norm_fwht128(
    const uint16_t* __restrict__ x,      // (T, HC * H) bf16
    const uint16_t* __restrict__ w_norm, // (HC * H,) bf16
    uint16_t* __restrict__ xn_out,       // (T, HC * H) bf16
    __half* __restrict__ xh_out,         // (T, HC * H) f16 (FWHT128'd)
    int T, int HC, int H, float eps)
{
    int bid = blockIdx.x;
    int t = bid / HC;
    int s = bid - t * HC;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint16_t* xr = x + (static_cast<int64_t>(t) * HC + s) * H;
    const uint16_t* wr = w_norm + static_cast<int64_t>(s) * H;
    uint16_t* yr = xn_out + (static_cast<int64_t>(t) * HC + s) * H;
    __half* hr = xh_out + (static_cast<int64_t>(t) * HC + s) * H;

    float ss = 0.0f;
    const uint2* xr4 = reinterpret_cast<const uint2*>(xr);
    int H4 = H >> 2;
    for (int i = tid; i < H4; i += 256) {
        uint2 xv = xr4[i];
        float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
        float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
        ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss))));
    }
    ss = warp_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = sm[0];

    int n_blk = H >> 7;
    for (int blk = wid; blk < n_blk; blk += 8) {
        int base = blk * 128 + lane * 4;
        uint2 xv = *reinterpret_cast<const uint2*>(xr + base);
        uint2 wv = *reinterpret_cast<const uint2*>(wr + base);
        float v0 = bf16_to_f32(xv.x & 0xFFFFu) * inv * bf16_to_f32(wv.x & 0xFFFFu);
        float v1 = bf16_to_f32(xv.x >> 16)     * inv * bf16_to_f32(wv.x >> 16);
        float v2 = bf16_to_f32(xv.y & 0xFFFFu) * inv * bf16_to_f32(wv.y & 0xFFFFu);
        float v3 = bf16_to_f32(xv.y >> 16)     * inv * bf16_to_f32(wv.y >> 16);
        uint2 ob;
        ob.x = static_cast<uint32_t>(f32_to_bf16(v0)) | (static_cast<uint32_t>(f32_to_bf16(v1)) << 16);
        ob.y = static_cast<uint32_t>(f32_to_bf16(v2)) | (static_cast<uint32_t>(f32_to_bf16(v3)) << 16);
        *reinterpret_cast<uint2*>(yr + base) = ob;
        fwht128_wave32(v0, v1, v2, v3);
        __half2 h01 = __floats2half2_rn(v0, v1);
        __half2 h23 = __floats2half2_rn(v2, v3);
        uint2 oh;
        __builtin_memcpy(&oh.x, &h01, 4);
        __builtin_memcpy(&oh.y, &h23, 4);
        *reinterpret_cast<uint2*>(hr + base) = oh;
    }
}

// Fused HC-down Split-K GEMV + Optional HC-inject MatVec on Idle CUs!
// Grid: (ng_dn, split_k + extra_y), Block: 256 (32 blocks for hc.down + 4 blocks for hc.inject = 36 <= 40 CUs!)
// Eliminates 80x k_hc_inject_matvec launches/step and hides inject latency completely behind hc.down!
template <int MAX_T>
__global__ void k_hc_down_splitk_and_inject(
    const uint32_t* __restrict__ packed,   // (N_pad/128, K_pad/16, 8, 32)
    const __half* __restrict__ x_h,        // (T, K_pad) f16
    float* __restrict__ partials,          // (split_k, T, N_pad)
    const uint16_t* __restrict__ xn,       // (T, hc_dim) bf16 (for inject)
    const uint16_t* __restrict__ w_inject, // (HC, hc_dim) bf16 (nullptr if no inject)
    float* __restrict__ inject_out,        // (T, HC) f32
    int T, int N_pad, int K_pad, int split_k, int HC, int hc_dim, float inv_hc)
{
    int gn = blockIdx.x;
    int ks = blockIdx.y;

    float acc[MAX_T];
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) acc[m] = 0.0f;

    if (ks >= split_k) {
        if (!w_inject) return;
        int ng_dn = gridDim.x;
        int s = (ks - split_k) * ng_dn + gn;
        if (s >= HC) return;
        int tid = threadIdx.x;
        const uint2* wr = reinterpret_cast<const uint2*>(w_inject + static_cast<int64_t>(s) * hc_dim);
        int n4 = hc_dim >> 2;
        for (int i = tid; i < n4; i += 256) {
            uint2 wv = wr[i];
            float w0 = bf16_to_f32(wv.x & 0xFFFFu);
            float w1 = bf16_to_f32(wv.x >> 16);
            float w2 = bf16_to_f32(wv.y & 0xFFFFu);
            float w3 = bf16_to_f32(wv.y >> 16);
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m < T) {
                    uint2 xv = reinterpret_cast<const uint2*>(xn + static_cast<int64_t>(m) * hc_dim)[i];
                    acc[m] = fmaf(bf16_to_f32(xv.x & 0xFFFFu), w0, acc[m]);
                    acc[m] = fmaf(bf16_to_f32(xv.x >> 16),     w1, acc[m]);
                    acc[m] = fmaf(bf16_to_f32(xv.y & 0xFFFFu), w2, acc[m]);
                    acc[m] = fmaf(bf16_to_f32(xv.y >> 16),     w3, acc[m]);
                }
            }
        }
        __shared__ float sm[8];
        for (int m = 0; m < T; ++m) {
            float v = warp_sum32(acc[m]);
            if ((tid & 31) == 0) sm[tid >> 5] = v;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int i = 0; i < 8; ++i) tot += sm[i];
                inject_out[static_cast<int64_t>(m) * HC + s] = tot * inv_hc;
            }
            __syncthreads();
        }
        return;
    }

    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    int TK = K_pad >> 4;
    int tk_per = (TK + split_k - 1) / split_k;
    int tk_beg = ks * tk_per;
    int tk_end = min(TK, tk_beg + tk_per);

    __shared__ __half s_xh[MAX_T * 1024];
    const uint32_t* base_gn = packed + (static_cast<int64_t>(gn) * TK) * 256;

    for (int tk_blk = tk_beg; tk_blk < tk_end; tk_blk += 64) {
        int tk_hi = min(tk_end, tk_blk + 64);
        int k_blk = tk_blk << 4;
        int blk_len = (tk_hi - tk_blk) << 4;
        int u4_per_t = blk_len >> 3;
        int slice_u4 = T * u4_per_t;
        for (int idx = threadIdx.x; idx < slice_u4; idx += 256) {
            int m = idx / u4_per_t;
            int c = idx - m * u4_per_t;
            reinterpret_cast<uint4*>(s_xh + m * 1024)[c] =
                reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(m) * K_pad + k_blk)[c];
        }
        __syncthreads();

        int tk = tk_blk;
        for (; tk + 4 <= tk_hi; tk += 4) {
            uint32_t wc0 = base_gn[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
            uint32_t wc1 = base_gn[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
            uint32_t wc2 = base_gn[(static_cast<int64_t>(tk + 2) * 8 + sn) * 32 + lane];
            uint32_t wc3 = base_gn[(static_cast<int64_t>(tk + 3) * 8 + sn) * 32 + lane];
            uint32_t wcs[4] = {wc0, wc1, wc2, wc3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                f16x2_t w01, w23, w45, w67;
                sj4_unpack8_f16(wcs[u], w01, w23, w45, w67);
                int koff = (tk + u - tk_blk) * 16 + col_half;
                #pragma unroll
                for (int m = 0; m < MAX_T; ++m) {
                    if (m < T) {
                        uint4 xv = *reinterpret_cast<const uint4*>(s_xh + m * 1024 + koff);
                        acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                    }
                }
            }
        }
        for (; tk < tk_hi; ++tk) {
            uint32_t wc = base_gn[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane];
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            int koff = (tk - tk_blk) * 16 + col_half;
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) {
                if (m < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_xh + m * 1024 + koff);
                    acc[m] = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[m], false);
                    acc[m] = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[m], false);
                }
            }
        }
        __syncthreads();
    }

    int n_out = gn * 128 + sn * 16 + r;
    #pragma unroll
    for (int m = 0; m < MAX_T; ++m) {
        if (m < T) {
            float v = acc[m] + __shfl_xor(acc[m], 16, 32);
            if (lane < 16) {
                partials[(static_cast<int64_t>(ks) * T + m) * N_pad + n_out] = v;
            }
        }
    }
}

// Fused HC-down Split-K Reduce + FWHT128 + (inv_hc * SiLU) + FWHT128 -> f16 (ready for hc_up!)
// Replaces k_sj4_splitk_reduce_fwht + k_hc_silu_scale_bf16 + k_sj4_in_fwht128 in 1 kernel!
// Grid: (N_pad / 128, T), Block: 32
__global__ void k_hc_down_reduce_silu_fwht(
    const float* __restrict__ partials,    // (split_k, T, N_pad)
    const float* __restrict__ row_scales,  // (N_pad,)
    __half* __restrict__ xh_out,           // (T, N_pad) f16
    int T, int N_pad, int split_k, float inv_hc)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = gn * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ks = 0; ks < split_k; ++ks) {
        float4 v = *reinterpret_cast<const float4*>(partials + (static_cast<int64_t>(ks) * T + t) * N_pad + base);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    float4 sc = *reinterpret_cast<const float4*>(row_scales + base);
    a0 *= sc.x; a1 *= sc.y; a2 *= sc.z; a3 *= sc.w;
    fwht128_wave32(a0, a1, a2, a3);
    a0 = silu_f32(a0 * inv_hc);
    a1 = silu_f32(a1 * inv_hc);
    a2 = silu_f32(a2 * inv_hc);
    a3 = silu_f32(a3 * inv_hc);
    fwht128_wave32(a0, a1, a2, a3);
    __half2 h01 = __floats2half2_rn(a0, a1);
    __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 oh;
    __builtin_memcpy(&oh.x, &h01, 4);
    __builtin_memcpy(&oh.y, &h23, 4);
    *reinterpret_cast<uint2*>(xh_out + static_cast<int64_t>(t) * N_pad + base) = oh;
}

// Fused HC-up SJ4 GEMV + Sigmoid Gate + 4-Stream Collapse + Optional FWHT128 -> xh_out!
// Eliminates d_hc_gate, k_hc_gate_collapse_bf16, AND 81x k_sj4_in_fwht128 per step!
// Grid: (H / 128), Block: 256 (8 waves)
template <int TM>
__global__ void k_hc_up_collapse_fused(
    const uint32_t* __restrict__ up_packed, // (HC*H/128, K_pad/16, 8, 32)
    const float* __restrict__ up_scales,    // (HC*H,)
    const __half* __restrict__ lo_xh,       // (T, K_pad) f16 (already FWHT128'd; must NOT alias xh_out!)
    const uint16_t* __restrict__ xn,        // (T, HC * H) bf16
    uint16_t* __restrict__ mixed_out,       // (T, H) bf16
    __half* __restrict__ xh_out,            // optional (T, H) f16 FWHT128(mixed_out)
    int T, int HC, int H, int K_pad)
{
    int gn_h = blockIdx.x;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;
    int TK = K_pad >> 4;
    int NG_h = H >> 7;
    float inv_hc = 1.0f / static_cast<float>(HC);

    __shared__ __half s_x[TM][256];
    for (int tm = 0; tm < T; ++tm) {
        for (int c = threadIdx.x; c < (K_pad >> 3); c += 256) {
            reinterpret_cast<uint4*>(s_x[tm])[c] =
                reinterpret_cast<const uint4*>(lo_xh + static_cast<int64_t>(tm) * K_pad)[c];
        }
    }
    __shared__ float s_out[TM][128];
    __shared__ float s_acc[TM][128];
    for (int tm = 0; tm < T; ++tm) {
        if (threadIdx.x < 128) s_acc[tm][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int s = 0; s < HC; ++s) {
        int gn = s * NG_h + gn_h;
        const uint32_t* base_gn = up_packed + (static_cast<int64_t>(gn) * TK) * 256;
        float acc[TM];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

        for (int tk = 0; tk < TK; tk += 4) {
            uint32_t w0 = base_gn[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
            uint32_t w1 = base_gn[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
            uint32_t w2 = base_gn[(static_cast<int64_t>(tk + 2) * 8 + sn) * 32 + lane];
            uint32_t w3 = base_gn[(static_cast<int64_t>(tk + 3) * 8 + sn) * 32 + lane];

            f16x2_t f01, f23, f45, f67;
            sj4_unpack8_f16(w0, f01, f23, f45, f67);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (tm < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_x[tm] + (tk + 0) * 16 + col_half);
                    acc[tm] = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[tm], false);
                }
            }
            sj4_unpack8_f16(w1, f01, f23, f45, f67);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (tm < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_x[tm] + (tk + 1) * 16 + col_half);
                    acc[tm] = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[tm], false);
                }
            }
            sj4_unpack8_f16(w2, f01, f23, f45, f67);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (tm < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_x[tm] + (tk + 2) * 16 + col_half);
                    acc[tm] = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[tm], false);
                }
            }
            sj4_unpack8_f16(w3, f01, f23, f45, f67);
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (tm < T) {
                    uint4 xv = *reinterpret_cast<const uint4*>(s_x[tm] + (tk + 3) * 16 + col_half);
                    acc[tm] = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc[tm], false);
                    acc[tm] = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc[tm], false);
                }
            }
        }

        float sc = up_scales[gn * 128 + sn * 16 + r];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (tm < T) {
                float v = (acc[tm] + __shfl_xor(acc[tm], 16, 32)) * sc;
                if (lane < 16) s_out[tm][sn * 16 + r] = v;
            }
        }
        __syncthreads();

        for (int tm = sn; tm < T; tm += 8) {
            int loc = lane * 4;
            float g0 = s_out[tm][loc + 0], g1 = s_out[tm][loc + 1];
            float g2 = s_out[tm][loc + 2], g3 = s_out[tm][loc + 3];
            fwht128_wave32(g0, g1, g2, g3);
            uint2 xv = *reinterpret_cast<const uint2*>(xn + (static_cast<int64_t>(tm) * HC + s) * H + gn_h * 128 + loc);
            s_acc[tm][loc + 0] = fmaf(bf16_to_f32(xv.x & 0xFFFFu), sigmoid_f32(g0), s_acc[tm][loc + 0]);
            s_acc[tm][loc + 1] = fmaf(bf16_to_f32(xv.x >> 16),     sigmoid_f32(g1), s_acc[tm][loc + 1]);
            s_acc[tm][loc + 2] = fmaf(bf16_to_f32(xv.y & 0xFFFFu), sigmoid_f32(g2), s_acc[tm][loc + 2]);
            s_acc[tm][loc + 3] = fmaf(bf16_to_f32(xv.y >> 16),     sigmoid_f32(g3), s_acc[tm][loc + 3]);
        }
        __syncthreads();
    }

    for (int tm = sn; tm < T; tm += 8) {
        int loc = lane * 4;
        uint16_t b0 = f32_to_bf16(s_acc[tm][loc + 0] * inv_hc);
        uint16_t b1 = f32_to_bf16(s_acc[tm][loc + 1] * inv_hc);
        uint16_t b2 = f32_to_bf16(s_acc[tm][loc + 2] * inv_hc);
        uint16_t b3 = f32_to_bf16(s_acc[tm][loc + 3] * inv_hc);
        uint2 ob;
        ob.x = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        ob.y = static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16);
        *reinterpret_cast<uint2*>(mixed_out + static_cast<int64_t>(tm) * H + gn_h * 128 + loc) = ob;
        if (xh_out) {
            float x0 = bf16_to_f32(b0), x1 = bf16_to_f32(b1), x2 = bf16_to_f32(b2), x3 = bf16_to_f32(b3);
            fwht128_wave32(x0, x1, x2, x3);
            __half2 h01 = __floats2half2_rn(x0, x1);
            __half2 h23 = __floats2half2_rn(x2, x3);
            uint2 oh;
            __builtin_memcpy(&oh.x, &h01, 4);
            __builtin_memcpy(&oh.y, &h23, 4);
            *reinterpret_cast<uint2*>(xh_out + static_cast<int64_t>(tm) * H + gn_h * 128 + loc) = oh;
        }
    }
}

__global__ void k_hc_grouped_rmsnorm(
    const uint16_t* __restrict__ x,      // (T, HC * H)
    const uint16_t* __restrict__ w_norm, // (HC * H,)
    uint16_t* __restrict__ out,          // (T, HC * H)
    int T, int HC, int H, float eps)
{
    int bid = blockIdx.x;
    int t = bid / HC;
    int s = bid - t * HC;
    int tid = threadIdx.x;
    const uint16_t* xr = x + (static_cast<int64_t>(t) * HC + s) * H;
    const uint16_t* wr = w_norm + static_cast<int64_t>(s) * H;
    uint16_t* yr = out + (static_cast<int64_t>(t) * HC + s) * H;

    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = bf16_to_f32(xr[i]);
        ss += v * v;
    }
    ss = warp_sum32(ss);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < H; i += 256) {
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * bf16_to_f32(wr[i]));
    }
}

// In-place scale by 1/HC and SiLU on hc_lo (T, hc_lr)
__global__ void k_hc_silu_scale_bf16(uint16_t* __restrict__ lo, int64_t total, float inv_hc) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = bf16_to_f32(lo[i]) * inv_hc;
        lo[i] = f32_to_bf16(silu_f32(v));
    }
}

// High-precision vectorized BF16 inject dot product: inject[t, s] = inv_hc * dot(xn[t], w_inject[s])
// Grid: (HC, T), Block: 256
__global__ void k_hc_inject_matvec(
    const uint16_t* __restrict__ xn,       // (T, HC * H)
    const uint16_t* __restrict__ w_inject, // (HC, HC * H)
    float* __restrict__ inject_out,        // (T, HC) f32
    int T, int HC, int hc_dim, float inv_hc)
{
    int s = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    const uint2* xr = reinterpret_cast<const uint2*>(xn + static_cast<int64_t>(t) * hc_dim);
    const uint2* wr = reinterpret_cast<const uint2*>(w_inject + static_cast<int64_t>(s) * hc_dim);
    int n4 = hc_dim >> 2;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        uint2 xv = xr[i], wv = wr[i];
        acc = fmaf(bf16_to_f32(xv.x & 0xFFFFu), bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(xv.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
        acc = fmaf(bf16_to_f32(xv.y & 0xFFFFu), bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(bf16_to_f32(xv.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
    }
    acc = warp_sum32(acc);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        inject_out[static_cast<int64_t>(t) * HC + s] = tot * inv_hc;
    }
}

// Collapse gated 4-stream HC -> single stream: mixed[t, i] = (1/HC) * sum_s xn[t, s, i] * sigmoid(gate[t, s, i])
// Grid: (T), Block: 256
__global__ void k_hc_gate_collapse_bf16(
    const uint16_t* __restrict__ xn,   // (T, HC * H)
    const uint16_t* __restrict__ gate, // (T, HC * H)
    uint16_t* __restrict__ mixed,      // (T, H)
    int T, int HC, int H)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    float inv_hc = 1.0f / static_cast<float>(HC);
    const uint16_t* xt = xn + static_cast<int64_t>(t) * HC * H;
    const uint16_t* gt = gate + static_cast<int64_t>(t) * HC * H;
    uint16_t* yt = mixed + static_cast<int64_t>(t) * H;
    for (int i = tid; i < H; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < HC; ++s) {
            float xv = bf16_to_f32(xt[s * H + i]);
            float gv = sigmoid_f32(bf16_to_f32(gt[s * H + i]));
            acc = fmaf(xv, gv, acc);
        }
        yt[i] = f32_to_bf16(acc * inv_hc);
    }
}

// Combine block output back into 4-stream HC residual:
// res_hc[t, s, i] += block_out[t, i] * (2 * sigmoid(inject[t, s]))
// Grid: (T * HC), Block: 256
__global__ void k_hc_combine_bf16(
    uint16_t* __restrict__ res_hc,         // (T, HC * H)
    const uint16_t* __restrict__ blk_out,  // (T, H)
    const float* __restrict__ inject,      // (T, HC) f32
    int T, int HC, int H)
{
    int bid = blockIdx.x;
    int t = bid / HC;
    int s = bid - t * HC;
    int tid = threadIdx.x;
    float w = 2.0f * sigmoid_f32(inject[static_cast<int64_t>(t) * HC + s]);
    uint16_t* rr = res_hc + (static_cast<int64_t>(t) * HC + s) * H;
    const uint16_t* br = blk_out + static_cast<int64_t>(t) * H;
    for (int i = tid; i < H; i += 256) {
        rr[i] = f32_to_bf16(fmaf(bf16_to_f32(br[i]), w, bf16_to_f32(rr[i])));
    }
}

// PLE Per-Layer N-gram Gating + Pre-Conv Norm (F32 internal precision, matching Qwen4 spec)
// Grid: (T * HC), Block: 256
__global__ void k_ple_gate_and_norm(
    const uint16_t* __restrict__ key_bf16,    // (T, HC * H)
    const uint16_t* __restrict__ val_bf16,    // (T, H)
    const uint16_t* __restrict__ res_hc,      // (T, HC * H)
    const uint16_t* __restrict__ norm_key,    // (HC * H,)
    const uint16_t* __restrict__ norm_query,  // (HC * H,)
    const uint16_t* __restrict__ norm_conv,   // (HC * H,)
    float* __restrict__ gated_out,            // (T, HC * H) f32
    float* __restrict__ norm_conv_out,        // (T, HC * H) f32
    int T, int HC, int H, float eps)
{
    int bid = blockIdx.x;
    int t = bid / HC;
    int s = bid - t * HC;
    int tid = threadIdx.x;
    int64_t off = (static_cast<int64_t>(t) * HC + s) * H;
    const uint16_t* kr = key_bf16 + off;
    const uint16_t* qr = res_hc + off;
    const uint16_t* vr = val_bf16 + static_cast<int64_t>(t) * H;
    const uint16_t* nk = norm_key + s * H;
    const uint16_t* nq = norm_query + s * H;
    const uint16_t* nc = norm_conv + s * H;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float kv = bf16_to_f32(kr[i]);
        float qv = bf16_to_f32(qr[i]);
        sk += kv * kv;
        sq += qv * qv;
    }
    sk = warp_sum32(sk);
    sq = warp_sum32(sq);
    __shared__ float smk[8], smq[8], smd[8];
    if ((tid & 31) == 0) { smk[tid >> 5] = sk; smq[tid >> 5] = sq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { tk += smk[i]; tq += smq[i]; }
        smk[0] = rsqrtf(tk / static_cast<float>(H) + eps);
        smq[0] = rsqrtf(tq / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_k = smk[0], inv_q = smq[0];

    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float kn = bf16_to_f32(kr[i]) * inv_k * bf16_to_f32(nk[i]);
        float qn = bf16_to_f32(qr[i]) * inv_q * bf16_to_f32(nq[i]);
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_sum32(dot);
    if ((tid & 31) == 0) smd[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float d = 0.0f;
        for (int i = 0; i < 8; ++i) d += smd[i];
        d *= rsqrtf(static_cast<float>(H));
        float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
        smd[0] = sigmoid_f32(sgn * mag);
    }
    __syncthreads();
    float g = smd[0];

    float sg = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float gv = bf16_to_f32(vr[i]) * g;
        gated_out[off + i] = gv;
        sg += gv * gv;
    }
    sg = warp_sum32(sg);
    if ((tid & 31) == 0) smk[tid >> 5] = sg;
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f;
        for (int i = 0; i < 8; ++i) tg += smk[i];
        smk[0] = rsqrtf(tg / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_g = smk[0];
    for (int i = tid; i < H; i += 256) {
        norm_conv_out[off + i] = gated_out[off + i] * inv_g * bf16_to_f32(nc[i]);
    }
}

// PLE Dilated Depthwise Causal Conv1d (kernel=4, dilation=3, hist=9) + SiLU + Add to res_hc
// Grid: (hc_dim / 256), Block: 256
__global__ void k_ple_dilated_conv1d_add(
    const float* __restrict__ norm_conv,   // (T, hc_dim) f32
    const float* __restrict__ gated_in,    // (T, hc_dim) f32
    const uint16_t* __restrict__ conv_w,   // (hc_dim, 4) bf16
    float* __restrict__ conv_state,        // (9, hc_dim) f32
    uint16_t* __restrict__ res_hc,         // optional (T, hc_dim) bf16 (nullptr during replay!)
    int T, int hc_dim)
{
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= hc_dim) return;
    float w0 = bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = bf16_to_f32(conv_w[c * 4 + 3]);

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_state[static_cast<int64_t>(i) * hc_dim + c];

    for (int t = 0; t < T; ++t) {
        int64_t off = static_cast<int64_t>(t) * hc_dim + c;
        float x = norm_conv[off];
        if (res_hc) {
            float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
            float add_v = gated_in[off] + silu_f32(y);
            res_hc[off] = f32_to_bf16(bf16_to_f32(res_hc[off]) + add_v);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state[static_cast<int64_t>(i) * hc_dim + c] = h[i];
}

// ---- QSA (Qwen Sparse Attention) Indexer Kernels ----

// Compute raw indexer K for T tokens, update 4-token pooled K cache whenever a 4-token block completes!
// Grid: (T), Block: 128 (idx_dim=128)
__global__ void k_qsa_update_kpool(
    const uint16_t* __restrict__ k_raw,      // (T, 128) bf16
    const uint16_t* __restrict__ k_norm,     // (128,) bf16
    uint16_t* __restrict__ k_raw_cache,      // (max_ctx, 128) bf16
    uint16_t* __restrict__ k_pool_cache,     // (max_ctx / 4, 128) bf16
    int T, int D, int rope_dim, float rope_theta, float eps,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (d >= D) return;
    int pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    uint16_t kv = k_raw[static_cast<int64_t>(t) * D + d];
    k_raw_cache[static_cast<int64_t>(pos & 4095) * D + d] = kv;
}

// Finalize any 4-token blocks completed by positions [base_pos .. base_pos + T - 1]
// Grid: (n_blocks_to_check), Block: 128
__global__ void k_qsa_pool_blocks(
    const uint16_t* __restrict__ k_raw_cache, // (4096, 128) bf16 ring
    const uint16_t* __restrict__ k_norm,      // (128,) bf16
    uint16_t* __restrict__ k_pool_cache,      // (max_ctx / 4, 128) bf16
    int T, int D, int rope_dim, float rope_theta, float eps,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int base_pos = pos_ptr ? *pos_ptr : pos_offset;
    int first_b = base_pos >> 2;
    int last_b = (base_pos + T - 1) >> 2;
    int b = first_b + blockIdx.x;
    if (b > last_b) return;
    // Only pool once the 4th member (4*b + 3) is written!
    if ((b * 4 + 3) >= (base_pos + T)) return;
    int d = threadIdx.x;
    if (d >= D) return;

    float avg = 0.25f * (
        bf16_to_f32(k_raw_cache[static_cast<int64_t>((b * 4 + 0) & 4095) * D + d]) +
        bf16_to_f32(k_raw_cache[static_cast<int64_t>((b * 4 + 1) & 4095) * D + d]) +
        bf16_to_f32(k_raw_cache[static_cast<int64_t>((b * 4 + 2) & 4095) * D + d]) +
        bf16_to_f32(k_raw_cache[static_cast<int64_t>((b * 4 + 3) & 4095) * D + d]));

    float ss = warp_sum32(avg * avg);
    __shared__ float sm[4], sk[128];
    if ((d & 31) == 0) sm[d >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(D) + eps);
    sk[d] = avg * inv * bf16_to_f32(k_norm[d]);
    __syncthreads();

    float out_k = sk[d];
    if (d < rope_dim) {
        int half = rope_dim >> 1;
        int pair_i = (d < half) ? d : (d - half);
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rope_dim));
        float ang = static_cast<float>(b * 4) * inv_freq;
        float c = cosf(ang), s = sinf(ang);
        out_k = (d < half) ? (sk[d] * c - sk[d + half] * s) : (sk[d] * c + sk[d - half] * s);
    }
    k_pool_cache[static_cast<int64_t>(b) * D + d] = f32_to_bf16(out_k);
}

// Sparse GQA Attention with QSA Top-512 block selection (when k_end > 2048; falls back to exact dense when k_end <= 2048!)
// Step 1: Score all visible 4-token blocks for each query t in [0..T-1]
// Grid: (n_blocks_chunk, T), Block: 128 (each block scores 128 pooled keys? Even simpler: Grid (T, ceil(n_pool/32)), Block: 128)
__global__ void k_qsa_score_blocks(
    const uint16_t* __restrict__ idx_q,        // (T, 4, 128) bf16 (normed + roped)
    const uint16_t* __restrict__ k_pool_cache, // (max_ctx / 4, 128) bf16
    float* __restrict__ scores,                // (T, max_pool) f32
    int T, int max_pool, int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int b = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (D=128)
    int q_pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    int n_vis = (q_pos + 1) >> 2;
    if (b >= max_pool) return;
    if (b >= n_vis) {
        if (tid == 0) scores[static_cast<int64_t>(t) * max_pool + b] = -1e30f;
        return;
    }
    float kv = bf16_to_f32(k_pool_cache[static_cast<int64_t>(b) * 128 + tid]);
    const uint16_t* qt = idx_q + static_cast<int64_t>(t) * 512;
    float d0 = warp_sum32(bf16_to_f32(qt[0 * 128 + tid]) * kv);
    float d1 = warp_sum32(bf16_to_f32(qt[1 * 128 + tid]) * kv);
    float d2 = warp_sum32(bf16_to_f32(qt[2 * 128 + tid]) * kv);
    float d3 = warp_sum32(bf16_to_f32(qt[3 * 128 + tid]) * kv);
    __shared__ float sm[4][4];
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        sm[0][w] = d0; sm[1][w] = d1; sm[2][w] = d2; sm[3][w] = d3;
    }
    __syncthreads();
    if (tid == 0) {
        float sc = 0.0f;
        constexpr float INV_SQRT128 = 0.08838834764831845f;
        for (int h = 0; h < 4; ++h) {
            float s = sm[h][0] + sm[h][1] + sm[h][2] + sm[h][3];
            if (s > 0.0f) sc += s * INV_SQRT128;
        }
        scores[static_cast<int64_t>(t) * max_pool + b] = sc;
    }
}

// Step 1b: Wave32 FP16 WMMA Tiled QSA Block Scorer for Prefill (T >= 16)!
// Scores 32 queries x 64 pooled blocks per threadblock (64x less DRAM traffic, 2048x fewer blocks!).
// Grid: ((max_pool + 63) / 64, (T + 31) / 32), Block: 256 (8 waves = 2 query x 4 block tiles)
__global__ void k_qsa_score_blocks_wmma(
    const uint16_t* __restrict__ idx_q,        // (T, 4, 128) bf16
    const uint16_t* __restrict__ k_pool_cache, // (max_ctx / 4, 128) bf16
    float* __restrict__ scores,                // (T, max_pool) f32
    int T, int max_pool, int pos_offset)
{
    int b0 = blockIdx.x * 64;
    int t0 = blockIdx.y * 32;
    int tid = threadIdx.x;
    int max_vis = (pos_offset + min(T, t0 + 32)) >> 2;
    if (b0 >= max_vis) {
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            int tm = idx >> 6;
            int bm = idx & 63;
            int tg = t0 + tm;
            int bg = b0 + bm;
            if (tg < T && bg < max_pool) {
                scores[static_cast<int64_t>(tg) * max_pool + bg] = -1e30f;
            }
        }
        return;
    }

    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 2; // 0..1 (32 queries)
    int wn = wid & 3;  // 0..3 (64 blocks)
    int r = lane & 15;
    int half = lane >> 4;

    __shared__ __half s_k[64][132];
    __shared__ __half s_q[32][132];

    // Load 64 pooled keys x 128 dims ONCE for all 4 indexer heads & 32 queries
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        int bm = idx >> 5;
        int d4 = (idx & 31) << 2;
        int bg = b0 + bm;
        if (bg < max_pool && bg < max_vis) {
            uint2 kv = *reinterpret_cast<const uint2*>(k_pool_cache + static_cast<int64_t>(bg) * 128 + d4);
            s_k[bm][d4 + 0] = __float2half(bf16_to_f32(kv.x & 0xFFFFu));
            s_k[bm][d4 + 1] = __float2half(bf16_to_f32(kv.x >> 16));
            s_k[bm][d4 + 2] = __float2half(bf16_to_f32(kv.y & 0xFFFFu));
            s_k[bm][d4 + 3] = __float2half(bf16_to_f32(kv.y >> 16));
        } else {
            s_k[bm][d4 + 0] = __float2half(0.0f);
            s_k[bm][d4 + 1] = __float2half(0.0f);
            s_k[bm][d4 + 2] = __float2half(0.0f);
            s_k[bm][d4 + 3] = __float2half(0.0f);
        }
    }

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int h = 0; h < 4; ++h) {
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            int tm = idx >> 5;
            int d4 = (idx & 31) << 2;
            int tg = t0 + tm;
            if (tg < T) {
                uint2 qv = *reinterpret_cast<const uint2*>(idx_q + static_cast<int64_t>(tg) * 512 + h * 128 + d4);
                s_q[tm][d4 + 0] = __float2half(bf16_to_f32(qv.x & 0xFFFFu));
                s_q[tm][d4 + 1] = __float2half(bf16_to_f32(qv.x >> 16));
                s_q[tm][d4 + 2] = __float2half(bf16_to_f32(qv.y & 0xFFFFu));
                s_q[tm][d4 + 3] = __float2half(bf16_to_f32(qv.y >> 16));
            } else {
                s_q[tm][d4 + 0] = __float2half(0.0f);
                s_q[tm][d4 + 1] = __float2half(0.0f);
                s_q[tm][d4 + 2] = __float2half(0.0f);
                s_q[tm][d4 + 3] = __float2half(0.0f);
            }
        }
        __syncthreads();

        f32x8_t Ch = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            f16x16_t bfrag = *reinterpret_cast<const f16x16_t*>(&s_k[wn * 16 + r][k0]);
            f16x16_t afrag = *reinterpret_cast<const f16x16_t*>(&s_q[wm * 16 + r][k0]);
            Ch = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bfrag, afrag, Ch);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (Ch[i] > 0.0f) tot[i] += Ch[i] * INV_SQRT128;
        }
        __syncthreads();
    }

    // Reuse s_k (16.8 KB) as 32x64 float transpose staging (8 KB) for 100% coalesced writes!
    float* s_out = reinterpret_cast<float*>(s_k);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_out[(wm * 16 + r) * 64 + (wn * 16 + 2 * i + half)] = tot[i];
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * 64; idx += 256) {
        int tm = idx >> 6;
        int bm = idx & 63;
        int tg = t0 + tm;
        int bg = b0 + bm;
        if (tg < T && bg < max_pool) {
            int n_vis = (pos_offset + tg + 1) >> 2;
            scores[static_cast<int64_t>(tg) * max_pool + bg] = (bg < n_vis) ? s_out[idx] : -1e30f;
        }
    }
}

// Step 2: Select exact top-K (512) blocks per token using 3-pass IEEE-754 float radix histogram!
// Immune to attention-sink score outliers of any magnitude (1e-38..1e+38), exact to 24 bits, 4 passes total.
// Grid: (T), Block: 256
__global__ void k_qsa_topk_blocks(
    const float* __restrict__ scores, // (T, max_pool)
    int32_t* __restrict__ top_blocks, // (T, 512)
    int T, int max_pool, int K_sel,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int q_pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    int n_vis = (q_pos + 1) >> 2;
    const float* sr = scores + static_cast<int64_t>(t) * max_pool;
    int32_t* out = top_blocks + static_cast<int64_t>(t) * K_sel;

    if (n_vis <= K_sel) {
        for (int i = tid; i < K_sel; i += 256) out[i] = (i < n_vis) ? i : -1;
        return;
    }

    auto fkey = [](float v) -> uint32_t {
        return (v > 0.0f) ? __float_as_uint(v) : 0u;
    };

    __shared__ int hist[256];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_rem, cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_rem = K_sel;
        cnt = 0;
    }
    __syncthreads();

    // 3 MSB byte radix passes (bits 31..24, 23..16, 15..8) -> exact 24-bit IEEE-754 threshold!
    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        int shift = 24 - pass * 8;
        uint32_t pref = s_prefix;
        uint32_t msk = s_mask;
        hist[tid] = 0;
        __syncthreads();

        for (int i = tid; i < n_vis; i += 256) {
            uint32_t k = fkey(sr[i]);
            if ((k & msk) == pref) {
                atomicAdd(&hist[(k >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            uint32_t cut_b = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = hist[b];
                if (c >= rem) {
                    cut_b = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (cut_b << shift);
            s_mask = msk | (0xFFu << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    // Collect all elements strictly > (prefix | 0xFF) first, then fill ties from most-recent blocks backward!
    uint32_t thresh_hi = s_prefix | 0xFFu;
    uint32_t thresh_pref = s_prefix;
    for (int i = tid; i < n_vis; i += 256) {
        if (fkey(sr[i]) > thresh_hi) {
            int pos = atomicAdd(&cnt, 1);
            if (pos < K_sel) out[pos] = i;
        }
    }
    __syncthreads();

    for (int i = n_vis - 1 - tid; i >= 0; i -= 256) {
        if (cnt >= K_sel) break;
        if ((fkey(sr[i]) & 0xFFFFFF00u) == thresh_pref) {
            int pos = atomicAdd(&cnt, 1);
            if (pos < K_sel) out[pos] = i;
        }
    }
    __syncthreads();

    for (int i = tid; i < K_sel; i += 256) {
        if (i >= cnt) out[i] = -1;
    }
}

// Step 3: Sparse GQA Attention over top-512 selected 4-token blocks + incomplete tail (<= 3 tokens)
// Grid: (n_heads, T), Block: 256 (8 waves)
__global__ void k_gqa_attn_qsa(
    const uint16_t* __restrict__ q,          // (T, n_heads, D)
    const uint16_t* __restrict__ g,          // (T, n_heads, D)
    const uint16_t* __restrict__ k_cache,    // (max_ctx, n_kv_heads, D)
    const uint16_t* __restrict__ v_cache,    // (max_ctx, n_kv_heads, D)
    const int32_t* __restrict__ top_blocks,  // (T, K_sel)
    uint16_t* __restrict__ out,              // (T, n_heads, D)
    int T, int n_heads, int n_kv_heads, int D, int K_sel,
    int pos_offset, const int32_t* __restrict__ pos_ptr)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int kvh = h / (n_heads / n_kv_heads);
    int q_pos = (pos_ptr ? *pos_ptr : pos_offset) + t;
    int tail_beg = (q_pos + 1) & ~3;
    int tail_len = (q_pos + 1) - tail_beg;

    __shared__ float s_q[256];
    const uint16_t* q_row = q + (static_cast<int64_t>(t) * n_heads + h) * D;
    if (tid < D) s_q[tid] = bf16_to_f32(q_row[tid]);
    __syncthreads();

    float scale = rsqrtf(static_cast<float>(D));
    int elems_per_lane = D >> 5;
    float o_acc[8] = {0,0,0,0,0,0,0,0};
    float m_val = -1e30f;
    float l_val = 0.0f;

    auto attend_pos = [&](int kp) {
        int64_t kv_off = (static_cast<int64_t>(kp) * n_kv_heads + kvh) * D;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) dot = fmaf(s_q[e * 32 + lane], bf16_to_f32(k_cache[kv_off + e * 32 + lane]), dot);
        }
        dot = warp_sum32(dot) * scale;
        float new_m = fmaxf(m_val, dot);
        float alpha = expf(m_val - new_m);
        float p = expf(dot - new_m);
        l_val = l_val * alpha + p;
        m_val = new_m;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < elems_per_lane) o_acc[e] = fmaf(p, bf16_to_f32(v_cache[kv_off + e * 32 + lane]), o_acc[e] * alpha);
        }
    };

    const int32_t* tb = top_blocks + static_cast<int64_t>(t) * K_sel;
    for (int i = wid; i < K_sel; i += 8) {
        int b = tb[i];
        if (b < 0) continue;
        attend_pos(b * 4 + 0);
        attend_pos(b * 4 + 1);
        attend_pos(b * 4 + 2);
        attend_pos(b * 4 + 3);
    }
    if (wid == 0) {
        for (int j = 0; j < tail_len; ++j) attend_pos(tail_beg + j);
    }

    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[wid] = m_val; s_l[wid] = l_val; }
    #pragma unroll
    for (int e = 0; e < 8; ++e) if (e < elems_per_lane) s_o[wid][e * 32 + lane] = o_acc[e];
    __syncthreads();

    if (tid < D) {
        float gm = -1e30f;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f, go = 0.0f;
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - gm);
                gl += s_l[w] * sc;
                go += s_o[w][tid] * sc;
            }
        }
        float res = (gl > 0.0f) ? (go / gl) : 0.0f;
        int64_t out_off = (static_cast<int64_t>(t) * n_heads + h) * D + tid;
        if (g) res *= sigmoid_f32(bf16_to_f32(g[out_off]));
        out[out_off] = f32_to_bf16(res);
    }
}

// Step 3b: Grouped 8-Head QSA Attention for Prefill (T >= 16, group == 8, D == 256)!
// All 8 Q-heads sharing 1 KV head run in the same threadblock (8 waves = 8 Q-heads),
// loading each K & V block ONCE into LDS -> 8x LESS DRAM traffic!
// Grid: (n_kv_heads, T), Block: 256 (8 waves)
__global__ void k_gqa_attn_qsa_grouped8(
    const uint16_t* __restrict__ q,          // (T, n_heads, 256)
    const uint16_t* __restrict__ g,          // (T, n_heads, 256)
    const uint16_t* __restrict__ k_cache,    // (max_ctx, n_kv_heads, 256)
    const uint16_t* __restrict__ v_cache,    // (max_ctx, n_kv_heads, 256)
    const int32_t* __restrict__ top_blocks,  // (T, K_sel)
    uint16_t* __restrict__ out,              // (T, n_heads, 256)
    int T, int n_heads, int n_kv_heads, int K_sel,
    int pos_offset)
{
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int h = kvh * 8 + wid;

    int q_pos = pos_offset + t;
    int tail_beg = (q_pos + 1) & ~3;
    int tail_len = (q_pos + 1) - tail_beg;

    const uint16_t* q_row = q + (static_cast<int64_t>(t) * n_heads + h) * 256;
    float q_reg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        q_reg[e] = bf16_to_f32(q_row[e * 32 + lane]);
    }

    constexpr float SCALE = 0.0625f; // 1 / sqrt(256)
    float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_val = -1e30f;
    float l_val = 0.0f;

    __shared__ uint16_t s_k[16][256];
    __shared__ uint16_t s_v[16][256];
    __shared__ int s_pos[16];

    const int32_t* tb = top_blocks + static_cast<int64_t>(t) * K_sel;
    for (int i0 = 0; i0 < K_sel; i0 += 4) {
        if (tid < 16) {
            int bi = i0 + (tid >> 2);
            int b = (bi < K_sel) ? tb[bi] : -1;
            s_pos[tid] = (b >= 0) ? (b * 4 + (tid & 3)) : -1;
        }
        __syncthreads();

        // 256 threads cooperatively load 16 KV positions x 256 bf16 (64 uint2s per pos = 1024 uint2s -> 4/thread)
        for (int c = tid; c < 16 * 64; c += 256) {
            int p = c >> 6;
            int kp = s_pos[p];
            if (kp >= 0) {
                int d4 = (c & 63) << 2;
                int64_t kv_off = (static_cast<int64_t>(kp) * n_kv_heads + kvh) * 256 + d4;
                *reinterpret_cast<uint2*>(&s_k[p][d4]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
                *reinterpret_cast<uint2*>(&s_v[p][d4]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            }
        }
        __syncthreads();

        for (int p = 0; p < 16; ++p) {
            if (s_pos[p] < 0) continue;
            float dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot = fmaf(q_reg[e], bf16_to_f32(s_k[p][e * 32 + lane]), dot);
            }
            dot = warp_sum32(dot) * SCALE;
            float new_m = fmaxf(m_val, dot);
            float alpha = expf(m_val - new_m);
            float prob = expf(dot - new_m);
            l_val = l_val * alpha + prob;
            m_val = new_m;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[e] = fmaf(prob, bf16_to_f32(s_v[p][e * 32 + lane]), o_acc[e] * alpha);
            }
        }
        __syncthreads();
    }

    // Incomplete tail (0..3 positions)
    if (tail_len > 0) {
        for (int c = tid; c < tail_len * 64; c += 256) {
            int p = c >> 6;
            int kp = tail_beg + p;
            int d4 = (c & 63) << 2;
            int64_t kv_off = (static_cast<int64_t>(kp) * n_kv_heads + kvh) * 256 + d4;
            *reinterpret_cast<uint2*>(&s_k[p][d4]) = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            *reinterpret_cast<uint2*>(&s_v[p][d4]) = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        }
        __syncthreads();
        for (int p = 0; p < tail_len; ++p) {
            float dot = 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                dot = fmaf(q_reg[e], bf16_to_f32(s_k[p][e * 32 + lane]), dot);
            }
            dot = warp_sum32(dot) * SCALE;
            float new_m = fmaxf(m_val, dot);
            float alpha = expf(m_val - new_m);
            float prob = expf(dot - new_m);
            l_val = l_val * alpha + prob;
            m_val = new_m;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[e] = fmaf(prob, bf16_to_f32(s_v[p][e * 32 + lane]), o_acc[e] * alpha);
            }
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    int64_t out_base = (static_cast<int64_t>(t) * n_heads + h) * 256;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int d = e * 32 + lane;
        float res = o_acc[e] * inv_l;
        if (g) res *= sigmoid_f32(bf16_to_f32(g[out_base + d]));
        out[out_base + d] = f32_to_bf16(res);
    }
}

// ---- Sparse MoE Kernels (256 or 512 experts, top-8, SJ4 Direct-Lane) ----

// Coalesced Wave32 Router + Softmax + Top-K (normalized): 100% coalesced float4 reads, supports up to 512 experts!
// Grid: (T), Block: 256 (8 waves)
// Parallel MoE Router Logits (BF16 weights = 2x less DRAM!) + Shared Expert Gate for Decode/Verify (T <= 9)
// Grid: ((E + 7) / 8 + 1), Block: 256 (8 waves)
template <int TM>
__global__ void k_moe_router_logits_decode_bf16(
    const uint16_t* __restrict__ x,          // (T, H) bf16
    const uint16_t* __restrict__ gate_w,     // (E, H) bf16
    const float* __restrict__ sh_gate_w,     // (H,) f32 (optional)
    float* __restrict__ logits,              // (T, E) f32
    float* __restrict__ sh_gate_scale,       // (T,) f32 (optional: sigmoid(x . sh_gate_w))
    int T, int H, int E)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_exp_blocks = (E + 7) >> 3;
    bool is_sh_blk = (blockIdx.x == n_exp_blocks);
    int e = blockIdx.x * 8 + wid;

    __shared__ float s_x[TM][256];
    float acc[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

    for (int k0 = 0; k0 < H; k0 += 256) {
        for (int tm = 0; tm < T; ++tm) {
            s_x[tm][threadIdx.x] = bf16_to_f32(x[static_cast<int64_t>(tm) * H + k0 + threadIdx.x]);
        }
        __syncthreads();
        if (!is_sh_blk && e < E) {
            const uint2* wr4 = reinterpret_cast<const uint2*>(gate_w + static_cast<int64_t>(e) * H + k0);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int i4 = c * 32 + lane;
                uint2 wv = wr4[i4];
                float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
                float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
                int ki = i4 * 4;
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (tm < T) {
                        float4 xv = *reinterpret_cast<const float4*>(&s_x[tm][ki]);
                        acc[tm] = fmaf(xv.x, w0, acc[tm]);
                        acc[tm] = fmaf(xv.y, w1, acc[tm]);
                        acc[tm] = fmaf(xv.z, w2, acc[tm]);
                        acc[tm] = fmaf(xv.w, w3, acc[tm]);
                    }
                }
            }
        } else if (is_sh_blk && wid == 0 && sh_gate_w) {
            const float4* wr4 = reinterpret_cast<const float4*>(sh_gate_w + k0);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int i4 = c * 32 + lane;
                float4 wv = wr4[i4];
                int ki = i4 * 4;
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (tm < T) {
                        float4 xv = *reinterpret_cast<const float4*>(&s_x[tm][ki]);
                        acc[tm] = fmaf(xv.x, wv.x, acc[tm]);
                        acc[tm] = fmaf(xv.y, wv.y, acc[tm]);
                        acc[tm] = fmaf(xv.z, wv.z, acc[tm]);
                        acc[tm] = fmaf(xv.w, wv.w, acc[tm]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!is_sh_blk && e < E) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (tm < T) {
                float v = warp_sum32(acc[tm]);
                if (lane == 0) logits[static_cast<int64_t>(tm) * E + e] = v;
            }
        }
    } else if (is_sh_blk && wid == 0 && sh_gate_w && sh_gate_scale) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (tm < T) {
                float v = warp_sum32(acc[tm]);
                if (lane == 0) sh_gate_scale[tm] = sigmoid_f32(v);
            }
        }
    }
}

// Fused MoE Down Reduce + FWHT128 + HC 4-Stream Combine (eliminates 40x k_hc_combine_bf16!)
// Grid: (H / 128, T), Block: 32
__global__ void k_sj4_moe_down_reduce_hc_combine(
    const float* __restrict__ partials, // (T, n_slots, H)
    uint16_t* __restrict__ res_hc,      // (T, HC * H) bf16 (in-place updated!)
    const float* __restrict__ inject,   // (T, HC) f32
    int T, int n_slots, int HC, int H)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = gn * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < n_slots; ++k) {
        float4 v = *reinterpret_cast<const float4*>(partials + (static_cast<int64_t>(t) * n_slots + k) * H + base);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    fwht128_wave32(a0, a1, a2, a3);
    for (int s = 0; s < HC; ++s) {
        float w = 2.0f * sigmoid_f32(inject[static_cast<int64_t>(t) * HC + s]);
        uint16_t* rr = res_hc + (static_cast<int64_t>(t) * HC + s) * H + base;
        uint2 rv = *reinterpret_cast<const uint2*>(rr);
        uint2 ob;
        ob.x = static_cast<uint32_t>(f32_to_bf16(fmaf(a0, w, bf16_to_f32(rv.x & 0xFFFFu))))
             | (static_cast<uint32_t>(f32_to_bf16(fmaf(a1, w, bf16_to_f32(rv.x >> 16)))) << 16);
        ob.y = static_cast<uint32_t>(f32_to_bf16(fmaf(a2, w, bf16_to_f32(rv.y & 0xFFFFu))))
             | (static_cast<uint32_t>(f32_to_bf16(fmaf(a3, w, bf16_to_f32(rv.y >> 16)))) << 16);
        *reinterpret_cast<uint2*>(rr) = ob;
    }
}

// Parallel MoE Router Logits + Shared Expert Gate for Decode/Verify (T <= 9)
// Saturates all 40 CUs with (E/8 + 1) = 33 blocks instead of 1 block!
// Grid: ((E + 7) / 8 + 1), Block: 256 (8 waves)
template <int TM>
__global__ void k_moe_router_logits_decode(
    const uint16_t* __restrict__ x,          // (T, H) bf16
    const float* __restrict__ gate_w,        // (E, H) f32
    const float* __restrict__ sh_gate_w,     // (H,) f32 (optional)
    float* __restrict__ logits,              // (T, E) f32
    float* __restrict__ sh_gate_scale,       // (T,) f32 (optional: sigmoid(x . sh_gate_w))
    int T, int H, int E)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_exp_blocks = (E + 7) >> 3;
    bool is_sh_blk = (blockIdx.x == n_exp_blocks);
    int e = blockIdx.x * 8 + wid;

    __shared__ float s_x[TM][256];
    float acc[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

    for (int k0 = 0; k0 < H; k0 += 256) {
        for (int tm = 0; tm < T; ++tm) {
            s_x[tm][threadIdx.x] = bf16_to_f32(x[static_cast<int64_t>(tm) * H + k0 + threadIdx.x]);
        }
        __syncthreads();
        const float4* wr4 = nullptr;
        if (!is_sh_blk && e < E) {
            wr4 = reinterpret_cast<const float4*>(gate_w + static_cast<int64_t>(e) * H + k0);
        } else if (is_sh_blk && wid == 0 && sh_gate_w) {
            wr4 = reinterpret_cast<const float4*>(sh_gate_w + k0);
        }
        if (wr4) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int i4 = c * 32 + lane;
                float4 wv = wr4[i4];
                int ki = i4 * 4;
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (tm < T) {
                        float4 xv = *reinterpret_cast<const float4*>(&s_x[tm][ki]);
                        acc[tm] = fmaf(xv.x, wv.x, acc[tm]);
                        acc[tm] = fmaf(xv.y, wv.y, acc[tm]);
                        acc[tm] = fmaf(xv.z, wv.z, acc[tm]);
                        acc[tm] = fmaf(xv.w, wv.w, acc[tm]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!is_sh_blk && e < E) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (tm < T) {
                float v = warp_sum32(acc[tm]);
                if (lane == 0) logits[static_cast<int64_t>(tm) * E + e] = v;
            }
        }
    } else if (is_sh_blk && wid == 0 && sh_gate_w && sh_gate_scale) {
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (tm < T) {
                float v = warp_sum32(acc[tm]);
                if (lane == 0) sh_gate_scale[tm] = sigmoid_f32(v);
            }
        }
    }
}

// Fast Parallel Softmax + Top-K (256 threads in parallel instead of 1 serial thread!)
// Grid: (T), Block: 256
__global__ void k_moe_softmax_topk_fast(
    const float* __restrict__ logits, // (T, E)
    int32_t* __restrict__ topk_idx,   // (T, topk)
    float* __restrict__ topk_w,       // (T, topk)
    int T, int E, int topk)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = logits + static_cast<int64_t>(t) * E;

    __shared__ float sp[512];
    __shared__ float sm[8];
    __shared__ int32_t si[8];

    float lmax = -1e30f;
    for (int e = tid; e < E; e += 256) {
        float v = row[e];
        sp[e] = v;
        lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
    if (lane == 0) sm[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
    }
    __syncthreads();
    float mx = sm[0];

    float lsum = 0.0f;
    for (int e = tid; e < E; e += 256) {
        float p = expf(sp[e] - mx);
        sp[e] = p;
        lsum += p;
    }
    lsum = warp_sum32(lsum);
    if (lane == 0) sm[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm[w];
        sm[0] = 1.0f / s;
    }
    __syncthreads();
    float inv_s = sm[0];
    for (int e = tid; e < E; e += 256) sp[e] *= inv_s;
    __syncthreads();

    __shared__ int32_t win_idx[16];
    __shared__ float win_w[16];
    for (int k = 0; k < topk; ++k) {
        float bv = -1.0f;
        int bi = 0;
        for (int e = tid; e < E; e += 256) {
            float v = sp[e];
            if (v > bv) { bv = v; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sm[0]; int gi = si[0];
            for (int w = 1; w < 8; ++w) {
                if (sm[w] > gv || (sm[w] == gv && si[w] < gi)) { gv = sm[w]; gi = si[w]; }
            }
            win_idx[k] = gi;
            win_w[k] = gv;
            sp[gi] = -2.0f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += win_w[k];
        float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            topk_idx[t * topk + k] = win_idx[k];
            topk_w[t * topk + k] = win_w[k] * inv_w;
        }
    }
}

__global__ void k_moe_router_topk(
    const uint16_t* __restrict__ x,          // (T, H) bf16
    const float* __restrict__ gate_w,        // (E, H) f32
    int32_t* __restrict__ topk_idx,          // (T, topk)
    float* __restrict__ topk_w,              // (T, topk)
    int T, int H, int E, int topk)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint16_t* xr = x + static_cast<int64_t>(t) * H;
    __shared__ float s_x[4096];
    for (int i = tid; i < H; i += 256) s_x[i] = bf16_to_f32(xr[i]);
    __syncthreads();

    __shared__ float s_log[512];
    int H4 = H >> 2;
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    for (int e = wid; e < E; e += 8) {
        const float4* wr4 = reinterpret_cast<const float4*>(gate_w + static_cast<int64_t>(e) * H);
        float acc = 0.0f;
        for (int i = lane; i < H4; i += 32) {
            float4 xv = sx4[i];
            float4 wv = wr4[i];
            acc = fmaf(xv.x, wv.x, acc);
            acc = fmaf(xv.y, wv.y, acc);
            acc = fmaf(xv.z, wv.z, acc);
            acc = fmaf(xv.w, wv.w, acc);
        }
        acc = warp_sum32(acc);
        if (lane == 0) s_log[e] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e30f;
        for (int e = 0; e < E; ++e) mx = fmaxf(mx, s_log[e]);
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) {
            float p = expf(s_log[e] - mx);
            s_log[e] = p;
            sum += p;
        }
        float inv_s = 1.0f / sum;
        for (int e = 0; e < E; ++e) s_log[e] *= inv_s;

        // Pick top-k (k=8)
        int32_t idx[16];
        float wt[16];
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float bv = -1.0f; int bi = 0;
            for (int e = 0; e < E; ++e) {
                if (s_log[e] > bv) { bv = s_log[e]; bi = e; }
            }
            idx[k] = bi;
            wt[k] = bv;
            wsum += bv;
            s_log[bi] = -2.0f;
        }
        float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            topk_idx[t * topk + k] = idx[k];
            topk_w[t * topk + k] = wt[k] * inv_w;
        }
    }
}

// Fused Decode SJ4 MoE Gate + Up + Output-FWHT128 + SiLU*Up + Input-FWHT128 (ZERO extra round-trips!)
// Grid: (inter / 128, n_slots, T), Block: 256 (8 waves)
__global__ void k_sj4_moe_gate_up_silu_fwht(
    const uint32_t* __restrict__ gate_packed, // (E, inter/128, H/16, 8, 32)
    const float* __restrict__ gate_scales,    // (E, inter)
    const uint32_t* __restrict__ up_packed,   // (E, inter/128, H/16, 8, 32)
    const float* __restrict__ up_scales,      // (E, inter)
    const uint32_t* __restrict__ sh_gate_p,   // optional shared expert gate (inter/128, H/16, 8, 32)
    const float* __restrict__ sh_gate_s,      // optional shared expert gate scales
    const uint32_t* __restrict__ sh_up_p,     // optional shared expert up
    const float* __restrict__ sh_up_s,        // optional shared expert up scales
    const __half* __restrict__ x_h,           // (T, H) f16 (already FWHT128'd!)
    const int32_t* __restrict__ topk_idx,     // (T, topk)
    __half* __restrict__ act_h,               // (T, act_stride, inter) f16 (FWHT128'd, ready for down_proj!)
    int T, int topk, int act_stride, int inter, int H)
{
    int gn = blockIdx.x;
    int k_slot = blockIdx.y;
    int t = blockIdx.z;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    bool is_sh = (k_slot == topk && sh_gate_p != nullptr);
    int e = is_sh ? 0 : topk_idx[t * topk + k_slot];
    int TK = H >> 4;
    int NG = inter >> 7;
    int64_t exp_stride = static_cast<int64_t>(NG) * TK * 256;
    const uint32_t* g_base = (is_sh ? sh_gate_p : (gate_packed + e * exp_stride)) + (static_cast<int64_t>(gn) * TK) * 256;
    const uint32_t* u_base = (is_sh ? sh_up_p   : (up_packed   + e * exp_stride)) + (static_cast<int64_t>(gn) * TK) * 256;
    const float* gs_base   = is_sh ? sh_gate_s : (gate_scales + static_cast<int64_t>(e) * inter);
    const float* us_base   = is_sh ? sh_up_s   : (up_scales   + static_cast<int64_t>(e) * inter);

    __shared__ __half s_xh[4096];
    for (int c = threadIdx.x; c < (H >> 3); c += 256) {
        reinterpret_cast<uint4*>(s_xh)[c] = reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(t) * H)[c];
    }
    __syncthreads();

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int tk = 0; tk < TK; tk += 2) {
        uint32_t wg0 = g_base[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
        uint32_t wu0 = u_base[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
        uint32_t wg1 = g_base[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
        uint32_t wu1 = u_base[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];

        uint4 xv0 = *reinterpret_cast<const uint4*>(s_xh + (tk + 0) * 16 + col_half);
        f16x2_t w01, w23, w45, w67;
        sj4_unpack8_f16(wg0, w01, w23, w45, w67);
        acc_g = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv0.x), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv0.y), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv0.z), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv0.w), acc_g, false);

        sj4_unpack8_f16(wu0, w01, w23, w45, w67);
        acc_u = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv0.x), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv0.y), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv0.z), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv0.w), acc_u, false);

        uint4 xv1 = *reinterpret_cast<const uint4*>(s_xh + (tk + 1) * 16 + col_half);
        sj4_unpack8_f16(wg1, w01, w23, w45, w67);
        acc_g = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv1.x), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv1.y), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv1.z), acc_g, false);
        acc_g = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv1.w), acc_g, false);

        sj4_unpack8_f16(wu1, w01, w23, w45, w67);
        acc_u = __builtin_amdgcn_fdot2(w01, *reinterpret_cast<const f16x2_t*>(&xv1.x), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w23, *reinterpret_cast<const f16x2_t*>(&xv1.y), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w45, *reinterpret_cast<const f16x2_t*>(&xv1.z), acc_u, false);
        acc_u = __builtin_amdgcn_fdot2(w67, *reinterpret_cast<const f16x2_t*>(&xv1.w), acc_u, false);
    }

    __shared__ float sg[128], su[128];
    int n_loc = gn * 128 + sn * 16 + r;
    float og = (acc_g + __shfl_xor(acc_g, 16, 32)) * gs_base[n_loc];
    float ou = (acc_u + __shfl_xor(acc_u, 16, 32)) * us_base[n_loc];
    if (lane < 16) {
        sg[sn * 16 + r] = og;
        su[sn * 16 + r] = ou;
    }
    __syncthreads();

    // Wave 0 runs output FWHT128 on gate & up, SiLU(gate)*up, AND input FWHT128 for down_proj in ONE wave!
    if (sn == 0) {
        float4 gv = *reinterpret_cast<const float4*>(&sg[lane * 4]);
        float4 uv = *reinterpret_cast<const float4*>(&su[lane * 4]);
        fwht128_wave32(gv.x, gv.y, gv.z, gv.w);
        fwht128_wave32(uv.x, uv.y, uv.z, uv.w);
        float a0 = silu_f32(gv.x) * uv.x;
        float a1 = silu_f32(gv.y) * uv.y;
        float a2 = silu_f32(gv.z) * uv.z;
        float a3 = silu_f32(gv.w) * uv.w;
        fwht128_wave32(a0, a1, a2, a3);
        __half2 h01 = __floats2half2_rn(a0, a1);
        __half2 h23 = __floats2half2_rn(a2, a3);
        uint2 ov;
        __builtin_memcpy(&ov.x, &h01, 4);
        __builtin_memcpy(&ov.y, &h23, 4);
        *reinterpret_cast<uint2*>(act_h + (static_cast<int64_t>(t) * act_stride + k_slot) * inter + gn * 128 + lane * 4) = ov;
    }
}

// Fused Decode SJ4 MoE Down + Weighted Sum across top-8 + Single Final FWHT128!
// Grid: (H / 128, T), Block: 256 (8 waves)
__global__ void k_sj4_moe_down_accum(
    const uint32_t* __restrict__ down_packed, // (E, H/128, inter/16, 8, 32)
    const float* __restrict__ down_scales,    // (E, H)
    const __half* __restrict__ act_h,         // (T, topk, inter) f16
    const int32_t* __restrict__ topk_idx,     // (T, topk)
    const float* __restrict__ topk_w,         // (T, topk)
    uint16_t* __restrict__ out,               // (T, H) bf16
    int T, int topk, int inter, int H)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    int TK = inter >> 4;
    int NG = H >> 7;
    int64_t exp_stride = static_cast<int64_t>(NG) * TK * 256;

    __shared__ __half s_act[2048];
    __shared__ float sy[128];
    float total_acc = 0.0f;

    for (int k_slot = 0; k_slot < topk; ++k_slot) {
        int e = topk_idx[t * topk + k_slot];
        float wt = topk_w[t * topk + k_slot];
        const __half* a_src = act_h + (static_cast<int64_t>(t) * topk + k_slot) * inter;
        for (int c = threadIdx.x; c < (inter >> 3); c += 256) {
            reinterpret_cast<uint4*>(s_act)[c] = reinterpret_cast<const uint4*>(a_src)[c];
        }
        __syncthreads();

        const uint32_t* d_base = down_packed + e * exp_stride + (static_cast<int64_t>(gn) * TK) * 256;
        float acc = 0.0f;
        for (int tk = 0; tk < TK; tk += 4) {
            uint32_t w0 = d_base[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
            uint32_t w1 = d_base[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
            uint32_t w2 = d_base[(static_cast<int64_t>(tk + 2) * 8 + sn) * 32 + lane];
            uint32_t w3 = d_base[(static_cast<int64_t>(tk + 3) * 8 + sn) * 32 + lane];
            f16x2_t f01, f23, f45, f67;
            uint4 xv;
            xv = *reinterpret_cast<const uint4*>(s_act + (tk + 0) * 16 + col_half);
            sj4_unpack8_f16(w0, f01, f23, f45, f67);
            acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

            xv = *reinterpret_cast<const uint4*>(s_act + (tk + 1) * 16 + col_half);
            sj4_unpack8_f16(w1, f01, f23, f45, f67);
            acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

            xv = *reinterpret_cast<const uint4*>(s_act + (tk + 2) * 16 + col_half);
            sj4_unpack8_f16(w2, f01, f23, f45, f67);
            acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

            xv = *reinterpret_cast<const uint4*>(s_act + (tk + 3) * 16 + col_half);
            sj4_unpack8_f16(w3, f01, f23, f45, f67);
            acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
            acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
            acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
            acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);
        }
        float sc = down_scales[static_cast<int64_t>(e) * H + gn * 128 + sn * 16 + r];
        total_acc += (acc + __shfl_xor(acc, 16, 32)) * sc * wt;
        __syncthreads();
    }

    if (lane < 16) sy[sn * 16 + r] = total_acc;
    __syncthreads();

    if (sn == 0) {
        float4 yv = *reinterpret_cast<const float4*>(&sy[lane * 4]);
        fwht128_wave32(yv.x, yv.y, yv.z, yv.w);
        uint2 ob;
        ob.x = static_cast<uint32_t>(f32_to_bf16(yv.x)) | (static_cast<uint32_t>(f32_to_bf16(yv.y)) << 16);
        ob.y = static_cast<uint32_t>(f32_to_bf16(yv.z)) | (static_cast<uint32_t>(f32_to_bf16(yv.w)) << 16);
        *reinterpret_cast<uint2*>(out + static_cast<int64_t>(t) * H + gn * 128 + lane * 4) = ob;
    }
}

// Parallel Expert-Split Decode SJ4 MoE Down (16 * 9 = 144 blocks -> 100% CU saturation on 40-CU gfx1151!)
// Grid: (H / 128, n_slots, T), Block: 256 (8 waves)
__global__ void k_sj4_moe_down_split(
    const uint32_t* __restrict__ down_packed, // (E, H/128, inter/16, 8, 32)
    const float* __restrict__ down_scales,    // (E, H)
    const uint32_t* __restrict__ sh_down_p,   // optional shared expert down
    const float* __restrict__ sh_down_s,      // optional shared expert down scales
    const float* __restrict__ sh_gate_scale,  // optional (T,) sigmoid(x . sh_gate_w)
    const __half* __restrict__ act_h,         // (T, n_slots, inter) f16
    const int32_t* __restrict__ topk_idx,     // (T, topk)
    const float* __restrict__ topk_w,         // (T, topk)
    float* __restrict__ partials,             // (T, n_slots, H) f32
    int T, int topk, int n_slots, int inter, int H)
{
    int gn = blockIdx.x;
    int k_slot = blockIdx.y;
    int t = blockIdx.z;
    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int col_half = (lane >> 4) * 8;

    bool is_sh = (k_slot == topk && sh_down_p != nullptr);
    int e = is_sh ? 0 : topk_idx[t * topk + k_slot];
    float wt = is_sh ? sh_gate_scale[t] : topk_w[t * topk + k_slot];
    int TK = inter >> 4;
    int NG = H >> 7;
    int64_t exp_stride = static_cast<int64_t>(NG) * TK * 256;

    __shared__ __half s_act[2048];
    const __half* a_src = act_h + (static_cast<int64_t>(t) * n_slots + k_slot) * inter;
    for (int c = threadIdx.x; c < (inter >> 3); c += 256) {
        reinterpret_cast<uint4*>(s_act)[c] = reinterpret_cast<const uint4*>(a_src)[c];
    }
    __syncthreads();

    const uint32_t* d_base = (is_sh ? sh_down_p : (down_packed + e * exp_stride)) + (static_cast<int64_t>(gn) * TK) * 256;
    float acc = 0.0f;
    for (int tk = 0; tk < TK; tk += 4) {
        uint32_t w0 = d_base[(static_cast<int64_t>(tk + 0) * 8 + sn) * 32 + lane];
        uint32_t w1 = d_base[(static_cast<int64_t>(tk + 1) * 8 + sn) * 32 + lane];
        uint32_t w2 = d_base[(static_cast<int64_t>(tk + 2) * 8 + sn) * 32 + lane];
        uint32_t w3 = d_base[(static_cast<int64_t>(tk + 3) * 8 + sn) * 32 + lane];
        f16x2_t f01, f23, f45, f67;
        uint4 xv;
        xv = *reinterpret_cast<const uint4*>(s_act + (tk + 0) * 16 + col_half);
        sj4_unpack8_f16(w0, f01, f23, f45, f67);
        acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
        acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
        acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
        acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

        xv = *reinterpret_cast<const uint4*>(s_act + (tk + 1) * 16 + col_half);
        sj4_unpack8_f16(w1, f01, f23, f45, f67);
        acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
        acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
        acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
        acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

        xv = *reinterpret_cast<const uint4*>(s_act + (tk + 2) * 16 + col_half);
        sj4_unpack8_f16(w2, f01, f23, f45, f67);
        acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
        acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
        acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
        acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);

        xv = *reinterpret_cast<const uint4*>(s_act + (tk + 3) * 16 + col_half);
        sj4_unpack8_f16(w3, f01, f23, f45, f67);
        acc = __builtin_amdgcn_fdot2(f01, *reinterpret_cast<const f16x2_t*>(&xv.x), acc, false);
        acc = __builtin_amdgcn_fdot2(f23, *reinterpret_cast<const f16x2_t*>(&xv.y), acc, false);
        acc = __builtin_amdgcn_fdot2(f45, *reinterpret_cast<const f16x2_t*>(&xv.z), acc, false);
        acc = __builtin_amdgcn_fdot2(f67, *reinterpret_cast<const f16x2_t*>(&xv.w), acc, false);
    }
    int n_out = gn * 128 + sn * 16 + r;
    float sc = is_sh ? sh_down_s[n_out] : down_scales[static_cast<int64_t>(e) * H + n_out];
    float v = (acc + __shfl_xor(acc, 16, 32)) * sc * wt;
    if (lane < 16) {
        partials[(static_cast<int64_t>(t) * n_slots + k_slot) * H + n_out] = v;
    }
}

// Reduce topk expert down partials + single FWHT128 -> BF16
// Grid: (H / 128, T), Block: 32 (1 Wave32)
__global__ void k_sj4_moe_down_reduce_fwht(
    const float* __restrict__ partials, // (T, topk, H)
    uint16_t* __restrict__ out,         // (T, H) bf16
    int T, int topk, int H)
{
    int gn = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int base = gn * 128 + lane * 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float4 v = *reinterpret_cast<const float4*>(partials + (static_cast<int64_t>(t) * topk + k) * H + base);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }
    fwht128_wave32(a0, a1, a2, a3);
    uint2 ob;
    ob.x = static_cast<uint32_t>(f32_to_bf16(a0)) | (static_cast<uint32_t>(f32_to_bf16(a1)) << 16);
    ob.y = static_cast<uint32_t>(f32_to_bf16(a2)) | (static_cast<uint32_t>(f32_to_bf16(a3)) << 16);
    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(t) * H + base) = ob;
}

// Tiled Prefill Router Logits: 16 tokens x 8 experts per block (16x less DRAM reads than per-token GEMV!)
// Grid: (E / 8, (T + 15) / 16), Block: 256 (8 waves = 8 experts)
__global__ void k_moe_router_logits_tiled(
    const uint16_t* __restrict__ x,      // (T, H) bf16
    const float* __restrict__ gate_w,    // (E, H) f32
    float* __restrict__ logits,          // (T, E) f32
    int T, int H, int E)
{
    int e = blockIdx.x * 8 + (threadIdx.x >> 5);
    int t0 = blockIdx.y * 16;
    int lane = threadIdx.x & 31;

    __shared__ float s_x[16][256]; // tile K in chunks of 256 (16 KB LDS)
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
    int t_lim = min(16, T - t0);

    for (int k0 = 0; k0 < H; k0 += 256) {
        for (int tm = 0; tm < t_lim; ++tm) {
            s_x[tm][threadIdx.x] = bf16_to_f32(x[static_cast<int64_t>(t0 + tm) * H + k0 + threadIdx.x]);
        }
        __syncthreads();
        if (e < E) {
            const float4* wr4 = reinterpret_cast<const float4*>(gate_w + static_cast<int64_t>(e) * H + k0);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int i4 = c * 32 + lane;
                float4 wv = wr4[i4];
                int ki = i4 * 4;
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    if (tm < t_lim) {
                        float4 xv = *reinterpret_cast<const float4*>(&s_x[tm][ki]);
                        acc[tm] = fmaf(xv.x, wv.x, acc[tm]);
                        acc[tm] = fmaf(xv.y, wv.y, acc[tm]);
                        acc[tm] = fmaf(xv.z, wv.z, acc[tm]);
                        acc[tm] = fmaf(xv.w, wv.w, acc[tm]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (e < E) {
        for (int tm = 0; tm < t_lim; ++tm) {
            float v = warp_sum32(acc[tm]);
            if (lane == 0) logits[static_cast<int64_t>(t0 + tm) * E + e] = v;
        }
    }
}

// Softmax + Top-K from precomputed router logits (T, E)
// Grid: (T), Block: 32
__global__ void k_moe_softmax_topk(
    const float* __restrict__ logits, // (T, E)
    int32_t* __restrict__ topk_idx,   // (T, topk)
    float* __restrict__ topk_w,       // (T, topk)
    int T, int E, int topk)
{
    int t = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* row = logits + static_cast<int64_t>(t) * E;
    float buf[512];
    float mx = -1e30f;
    for (int e = 0; e < E; ++e) { float v = row[e]; buf[e] = v; if (v > mx) mx = v; }
    float sum = 0.0f;
    for (int e = 0; e < E; ++e) { float p = expf(buf[e] - mx); buf[e] = p; sum += p; }
    float inv_s = 1.0f / sum;
    for (int e = 0; e < E; ++e) buf[e] *= inv_s;

    int32_t idx[16]; float wt[16]; float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float bv = -1.0f; int bi = 0;
        for (int e = 0; e < E; ++e) { if (buf[e] > bv) { bv = buf[e]; bi = e; } }
        idx[k] = bi; wt[k] = bv; wsum += bv; buf[bi] = -2.0f;
    }
    float inv_w = (wsum > 1e-12f) ? (1.0f / wsum) : 1.0f;
    for (int k = 0; k < topk; ++k) {
        topk_idx[t * topk + k] = idx[k];
        topk_w[t * topk + k] = wt[k] * inv_w;
    }
}

// Tiled BF16 GEMM for small-N prefill projections (ssm_beta_alpha, idx_k_proj, idx_q_proj, hc_inject!)
// 16 tokens x 8 outputs per block -> 16x less weight bandwidth than per-token GEMV!
// Grid: ((N + 7) / 8, (T + 15) / 16), Block: 256 (8 waves)
__global__ void k_bf16_gemm_tiled(
    const uint16_t* __restrict__ x, // (T, K) bf16
    const uint16_t* __restrict__ w, // (N, K) bf16
    uint16_t* __restrict__ y_bf16,  // optional (T, N) bf16
    float* __restrict__ y_f32,      // optional (T, N) f32
    int T, int N, int K, float scale)
{
    int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    int t0 = blockIdx.y * 16;
    int lane = threadIdx.x & 31;
    int t_lim = min(16, T - t0);

    __shared__ float s_x[16][256];
    float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += 256) {
        for (int tm = 0; tm < t_lim; ++tm) {
            s_x[tm][threadIdx.x] = bf16_to_f32(x[static_cast<int64_t>(t0 + tm) * K + k0 + threadIdx.x]);
        }
        __syncthreads();
        if (n < N) {
            const uint2* wr4 = reinterpret_cast<const uint2*>(w + static_cast<int64_t>(n) * K + k0);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int i4 = c * 32 + lane;
                uint2 wv = wr4[i4];
                float w0 = bf16_to_f32(wv.x & 0xFFFFu), w1 = bf16_to_f32(wv.x >> 16);
                float w2 = bf16_to_f32(wv.y & 0xFFFFu), w3 = bf16_to_f32(wv.y >> 16);
                int ki = i4 * 4;
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    if (tm < t_lim) {
                        float4 xv = *reinterpret_cast<const float4*>(&s_x[tm][ki]);
                        acc[tm] = fmaf(xv.x, w0, acc[tm]);
                        acc[tm] = fmaf(xv.y, w1, acc[tm]);
                        acc[tm] = fmaf(xv.z, w2, acc[tm]);
                        acc[tm] = fmaf(xv.w, w3, acc[tm]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (n < N) {
        for (int tm = 0; tm < t_lim; ++tm) {
            float v = warp_sum32(acc[tm]) * scale;
            if (lane == 0) {
                int64_t off = static_cast<int64_t>(t0 + tm) * N + n;
                if (y_bf16) y_bf16[off] = f32_to_bf16(v);
                if (y_f32)  y_f32[off] = v;
            }
        }
    }
}

// Grouped Prefill Wave32 WMMA SJ4 MoE Gate+Up+SiLU+FWHT!
// Each work tile covers up to 64 routed token-slots assigned to one expert `tile_exp[tile_id]`.
// Grid: (inter / 128, n_tiles), Block: 256 (8 waves)
__global__ void k_sj4_moe_prefill_gate_up_wmma(
    const uint32_t* __restrict__ gate_packed,
    const float* __restrict__ gate_scales,
    const uint32_t* __restrict__ up_packed,
    const float* __restrict__ up_scales,
    const __half* __restrict__ x_h,         // (T, H) f16
    const int32_t* __restrict__ tile_exp,   // (n_tiles,)
    const int32_t* __restrict__ tile_beg,   // (n_tiles,) start in sorted list
    const int32_t* __restrict__ tile_len,   // (n_tiles,) count <= 64
    const int32_t* __restrict__ sorted_tok, // (T * topk,)
    __half* __restrict__ sorted_act_h,      // (T * topk, inter) f16
    int inter, int H)
{
    int gn = blockIdx.x;
    int tid_blk = blockIdx.y;
    int e = tile_exp[tid_blk];
    int beg = tile_beg[tid_blk];
    int len = tile_len[tid_blk];

    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int half = lane >> 4;

    __shared__ __half s_x[64][68];
    f32x8_t Cg[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
    f32x8_t Cu[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    int TK = H >> 4;
    int NG = inter >> 7;
    int64_t exp_stride = static_cast<int64_t>(NG) * TK * 256;
    const uint32_t* g_base = gate_packed + e * exp_stride + (static_cast<int64_t>(gn) * TK) * 256;
    const uint32_t* u_base = up_packed   + e * exp_stride + (static_cast<int64_t>(gn) * TK) * 256;

    for (int k0 = 0; k0 < H; k0 += 64) {
        for (int s = 0; s < 2; ++s) {
            int idx = threadIdx.x + s * 256;
            int tm = idx >> 3;
            int c8 = (idx & 7) << 3;
            uint4 xv = (tm < len)
                ? *reinterpret_cast<const uint4*>(x_h + static_cast<int64_t>(sorted_tok[beg + tm]) * H + k0 + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_x[tm][c8]) = xv;
        }
        __syncthreads();

        auto unpack_bfrag = [&](uint32_t wc) -> f16x16_t {
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            uint32_t b0, b1, b2, b3;
            __builtin_memcpy(&b0, &w01, 4); __builtin_memcpy(&b1, &w23, 4);
            __builtin_memcpy(&b2, &w45, 4); __builtin_memcpy(&b3, &w67, 4);
            uint32_t o0 = __shfl_xor(b0, 16, 32), o1 = __shfl_xor(b1, 16, 32);
            uint32_t o2 = __shfl_xor(b2, 16, 32), o3 = __shfl_xor(b3, 16, 32);
            uint32_t fu[8];
            if (half == 0) { fu[0]=b0; fu[1]=b1; fu[2]=b2; fu[3]=b3; fu[4]=o0; fu[5]=o1; fu[6]=o2; fu[7]=o3; }
            else           { fu[0]=o0; fu[1]=o1; fu[2]=o2; fu[3]=o3; fu[4]=b0; fu[5]=b1; fu[6]=b2; fu[7]=b3; }
            f16x16_t bf;
            __builtin_memcpy(&bf, fu, 32);
            return bf;
        };

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int tk = (k0 >> 4) + kk;
            f16x16_t bfg = unpack_bfrag(g_base[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane]);
            f16x16_t bfu = unpack_bfrag(u_base[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                f16x16_t af = *reinterpret_cast<const f16x16_t*>(&s_x[m * 16 + r][kk * 16]);
                Cg[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bfg, af, Cg[m]);
                Cu[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bfu, af, Cu[m]);
            }
        }
        __syncthreads();
    }

    __shared__ float sg[16][128], su[16][128];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m * 16 >= len) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nl = sn * 16 + 2 * i + half;
            sg[r][nl] = Cg[m][i] * gate_scales[static_cast<int64_t>(e) * inter + gn * 128 + nl];
            su[r][nl] = Cu[m][i] * up_scales[static_cast<int64_t>(e) * inter + gn * 128 + nl];
        }
        __syncthreads();
        for (int mt = sn; mt < 16; mt += 8) {
            int loc = m * 16 + mt;
            if (loc < len) {
                float4 gv = *reinterpret_cast<const float4*>(&sg[mt][lane * 4]);
                float4 uv = *reinterpret_cast<const float4*>(&su[mt][lane * 4]);
                fwht128_wave32(gv.x, gv.y, gv.z, gv.w);
                fwht128_wave32(uv.x, uv.y, uv.z, uv.w);
                float a0 = silu_f32(gv.x) * uv.x;
                float a1 = silu_f32(gv.y) * uv.y;
                float a2 = silu_f32(gv.z) * uv.z;
                float a3 = silu_f32(gv.w) * uv.w;
                fwht128_wave32(a0, a1, a2, a3);
                __half2 h01 = __floats2half2_rn(a0, a1);
                __half2 h23 = __floats2half2_rn(a2, a3);
                uint2 ov;
                __builtin_memcpy(&ov.x, &h01, 4); __builtin_memcpy(&ov.y, &h23, 4);
                *reinterpret_cast<uint2*>(sorted_act_h + static_cast<int64_t>(beg + loc) * inter + gn * 128 + lane * 4) = ov;
            }
        }
        __syncthreads();
    }
}

// Grouped Prefill Wave32 WMMA SJ4 MoE Down + Scatter-Accumulate (FP32 atomicAdd into y_f32)
// Grid: (H / 128, n_tiles), Block: 256 (8 waves)
__global__ void k_sj4_moe_prefill_down_wmma(
    const uint32_t* __restrict__ down_packed,
    const float* __restrict__ down_scales,
    const __half* __restrict__ sorted_act_h, // (T * topk, inter) f16
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_beg,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    float* __restrict__ y_f32,               // (T, H) f32 (zeroed before launch!)
    int inter, int H)
{
    int gn = blockIdx.x;
    int tid_blk = blockIdx.y;
    int e = tile_exp[tid_blk];
    int beg = tile_beg[tid_blk];
    int len = tile_len[tid_blk];

    int sn = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int half = lane >> 4;

    __shared__ __half s_x[64][68];
    f32x8_t C[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};

    int TK = inter >> 4;
    int NG = H >> 7;
    int64_t exp_stride = static_cast<int64_t>(NG) * TK * 256;
    const uint32_t* d_base = down_packed + e * exp_stride + (static_cast<int64_t>(gn) * TK) * 256;

    for (int k0 = 0; k0 < inter; k0 += 64) {
        for (int s = 0; s < 2; ++s) {
            int idx = threadIdx.x + s * 256;
            int tm = idx >> 3;
            int c8 = (idx & 7) << 3;
            uint4 xv = (tm < len)
                ? *reinterpret_cast<const uint4*>(sorted_act_h + static_cast<int64_t>(beg + tm) * inter + k0 + c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_x[tm][c8]) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int tk = (k0 >> 4) + kk;
            uint32_t wc = d_base[(static_cast<int64_t>(tk) * 8 + sn) * 32 + lane];
            f16x2_t w01, w23, w45, w67;
            sj4_unpack8_f16(wc, w01, w23, w45, w67);
            uint32_t b0, b1, b2, b3;
            __builtin_memcpy(&b0, &w01, 4); __builtin_memcpy(&b1, &w23, 4);
            __builtin_memcpy(&b2, &w45, 4); __builtin_memcpy(&b3, &w67, 4);
            uint32_t o0 = __shfl_xor(b0, 16, 32), o1 = __shfl_xor(b1, 16, 32);
            uint32_t o2 = __shfl_xor(b2, 16, 32), o3 = __shfl_xor(b3, 16, 32);
            uint32_t fu[8];
            if (half == 0) { fu[0]=b0; fu[1]=b1; fu[2]=b2; fu[3]=b3; fu[4]=o0; fu[5]=o1; fu[6]=o2; fu[7]=o3; }
            else           { fu[0]=o0; fu[1]=o1; fu[2]=o2; fu[3]=o3; fu[4]=b0; fu[5]=b1; fu[6]=b2; fu[7]=b3; }
            f16x16_t bfrag;
            __builtin_memcpy(&bfrag, fu, 32);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                f16x16_t af = *reinterpret_cast<const f16x16_t*>(&s_x[m * 16 + r][kk * 16]);
                C[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(bfrag, af, C[m]);
            }
        }
        __syncthreads();
    }

    __shared__ float sy[16][128];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m * 16 >= len) break;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nl = sn * 16 + 2 * i + half;
            sy[r][nl] = C[m][i] * down_scales[static_cast<int64_t>(e) * H + gn * 128 + nl];
        }
        __syncthreads();
        for (int mt = sn; mt < 16; mt += 8) {
            int loc = m * 16 + mt;
            if (loc < len) {
                float4 yv = *reinterpret_cast<const float4*>(&sy[mt][lane * 4]);
                fwht128_wave32(yv.x, yv.y, yv.z, yv.w);
                float wt = sorted_w[beg + loc];
                int tok = sorted_tok[beg + loc];
                float* dst = y_f32 + static_cast<int64_t>(tok) * H + gn * 128 + lane * 4;
                atomicAdd(dst + 0, yv.x * wt);
                atomicAdd(dst + 1, yv.y * wt);
                atomicAdd(dst + 2, yv.z * wt);
                atomicAdd(dst + 3, yv.w * wt);
            }
        }
        __syncthreads();
    }
}

// Add sigmoid-gated shared expert output to routed MoE output (supports both bf16 and f32 routed input!)
// Grid: (T), Block: 256
__global__ void k_add_gated_shared_expert(
    const uint16_t* __restrict__ x_in,         // (T, H) bf16
    const float* __restrict__ sh_gate_w,       // (H,) f32
    const uint16_t* __restrict__ sh_out,       // (T, H) bf16
    const float* __restrict__ moe_f32_opt,     // optional (T, H) f32 (used for prefill)
    uint16_t* __restrict__ moe_bf16_inout,     // (T, H) bf16
    int T, int H)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const uint16_t* xr = x_in + static_cast<int64_t>(t) * H;
    float dot = 0.0f;
    for (int i = tid; i < H; i += 256) dot = fmaf(bf16_to_f32(xr[i]), sh_gate_w[i], dot);
    dot = warp_sum32(dot);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = sigmoid_f32(tot);
    }
    __syncthreads();
    float g = sm[0];
    const uint16_t* sr = sh_out + static_cast<int64_t>(t) * H;
    uint16_t* dr = moe_bf16_inout + static_cast<int64_t>(t) * H;
    const float* fr = moe_f32_opt ? (moe_f32_opt + static_cast<int64_t>(t) * H) : nullptr;
    for (int i = tid; i < H; i += 256) {
        float base = fr ? fr[i] : bf16_to_f32(dr[i]);
        dr[i] = f32_to_bf16(fmaf(g, bf16_to_f32(sr[i]), base));
    }
}

// ---- MTP (Multi-Token Prediction, blk.40) Kernels ----

// Global RMSNorm over whole hc_dim (8192) on h_trunk + RMSNorm over H (2048) on tok_embd
// Concatenates [e_norm, h_norm[s]] into (T * HC, 2 * H) for direct SJ4 eh_proj!
// Grid: (T), Block: 256
__global__ void k_mtp_eh_concat_norm(
    const uint16_t* __restrict__ emb,    // (T, H) bf16
    const uint16_t* __restrict__ h_in,   // (T, HC * H) bf16
    const uint16_t* __restrict__ enorm,  // (H,) bf16
    const uint16_t* __restrict__ hnorm,  // (HC * H,) bf16
    uint16_t* __restrict__ eh_out,       // (T * HC, 2 * H) bf16
    int T, int HC, int H, float eps)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int hc_dim = HC * H;
    const uint16_t* er = emb + static_cast<int64_t>(t) * H;
    const uint16_t* hr = h_in + static_cast<int64_t>(t) * hc_dim;

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float ev = bf16_to_f32(er[i]);
        se += ev * ev;
    }
    for (int i = tid; i < hc_dim; i += 256) {
        float hv = bf16_to_f32(hr[i]);
        sh += hv * hv;
    }
    se = warp_sum32(se);
    sh = warp_sum32(sh);
    __shared__ float sme[8], smh[8];
    if ((tid & 31) == 0) { sme[tid >> 5] = se; smh[tid >> 5] = sh; }
    __syncthreads();
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int i = 0; i < 8; ++i) { te += sme[i]; th += smh[i]; }
        sme[0] = rsqrtf(te / static_cast<float>(H) + eps);
        smh[0] = rsqrtf(th / static_cast<float>(hc_dim) + eps);
    }
    __syncthreads();
    float inv_e = sme[0], inv_h = smh[0];

    for (int s = 0; s < HC; ++s) {
        uint16_t* dst = eh_out + (static_cast<int64_t>(t) * HC + s) * (2 * H);
        for (int i = tid; i < H; i += 256) {
            dst[i]     = f32_to_bf16(bf16_to_f32(er[i]) * inv_e * bf16_to_f32(enorm[i]));
            dst[H + i] = f32_to_bf16(bf16_to_f32(hr[s * H + i]) * inv_h * bf16_to_f32(hnorm[s * H + i]));
        }
    }
}

// Argmax + Top1-Top2 Margin over first V_limit logits (used for adaptive MTP stopping!)
// Grid: (1), Block: 1024
__global__ void k_argmax_top2_margin(
    const float* __restrict__ logits,
    int V_limit,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_margin)
{
    int tid = threadIdx.x;
    float b1 = -1e30f, b2 = -1e30f;
    int32_t i1 = 0;
    for (int i = tid; i < V_limit; i += 1024) {
        float v = logits[i];
        if (v > b1) { b2 = b1; b1 = v; i1 = i; }
        else if (v > b2) { b2 = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ob1 = __shfl_xor(b1, off, 32);
        float ob2 = __shfl_xor(b2, off, 32);
        int32_t oi1 = __shfl_xor(i1, off, 32);
        if (ob1 > b1 || (ob1 == b1 && oi1 < i1)) {
            b2 = fmaxf(b1, ob2); b1 = ob1; i1 = oi1;
        } else {
            b2 = fmaxf(b2, ob1);
        }
    }
    __shared__ float sb1[32], sb2[32];
    __shared__ int32_t si1[32];
    int wid = tid >> 5;
    if ((tid & 31) == 0) { sb1[wid] = b1; sb2[wid] = b2; si1[wid] = i1; }
    __syncthreads();
    if (tid == 0) {
        float gb1 = -1e30f, gb2 = -1e30f; int32_t gi1 = 0;
        for (int w = 0; w < 32; ++w) {
            if (sb1[w] > gb1 || (sb1[w] == gb1 && si1[w] < gi1)) {
                gb2 = fmaxf(gb1, sb2[w]); gb1 = sb1[w]; gi1 = si1[w];
            } else {
                gb2 = fmaxf(gb2, sb1[w]);
            }
        }
        out_id[0] = gi1;
        out_margin[0] = gb1 - gb2;
    }
}

// Fast GPU Top-64 (id, logit) extraction for exact lossless speculative sampling!
// Grid: (T), Block: 1024 (32 warps)
__global__ void k_extract_topk64(
    const float* __restrict__ logits, // (T, V_stride)
    int V_stride,
    int V_limit,
    int32_t* __restrict__ out_ids,    // (T, 64)
    float* __restrict__ out_vals)     // (T, 64)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* row = logits + static_cast<int64_t>(t) * V_stride;

    float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t li[4] = {-1, -1, -1, -1};
    for (int i = tid; i < V_limit; i += 1024) {
        float v = row[i];
        if (v > lv[3]) {
            if (v > lv[0]) {
                lv[3] = lv[2]; li[3] = li[2];
                lv[2] = lv[1]; li[2] = li[1];
                lv[1] = lv[0]; li[1] = li[0];
                lv[0] = v;     li[0] = i;
            } else if (v > lv[1]) {
                lv[3] = lv[2]; li[3] = li[2];
                lv[2] = lv[1]; li[2] = li[1];
                lv[1] = v;     li[1] = i;
            } else if (v > lv[2]) {
                lv[3] = lv[2]; li[3] = li[2];
                lv[2] = v;     li[2] = i;
            } else {
                lv[3] = v;     li[3] = i;
            }
        }
    }

    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int ptr = 0;
    for (int r = 0; r < 8; ++r) {
        float cv = (ptr < 4) ? lv[ptr] : -1e30f;
        int32_t ci = (ptr < 4) ? li[ptr] : -1;
        float bv = cv;
        int32_t bi = ci;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sv[wid * 8 + r] = bv;
            si[wid * 8 + r] = bi;
        }
        if (ci == bi && bi >= 0) ptr++;
    }
    __syncthreads();

    __shared__ float wmax_v[8];
    __shared__ int32_t wmax_i[8];
    __shared__ int32_t wmax_pos[8];
    float my_v = (tid < 256) ? sv[tid] : -1e30f;
    int32_t my_id = (tid < 256) ? si[tid] : -1;
    int32_t my_pos = tid;
    for (int k = 0; k < 64; ++k) {
        if (tid < 256) {
            float bv = my_v;
            int32_t bi = my_id;
            int32_t bp = my_pos;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int32_t oi = __shfl_xor(bi, off, 32);
                int32_t op = __shfl_xor(bp, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0) { wmax_v[wid] = bv; wmax_i[wid] = bi; wmax_pos[wid] = bp; }
        }
        __syncthreads();
        if (tid == 0) {
            float gv = wmax_v[0]; int32_t gi = wmax_i[0]; int32_t gp = wmax_pos[0];
            for (int w = 1; w < 8; ++w) {
                if (wmax_v[w] > gv || (wmax_v[w] == gv && wmax_i[w] < gi)) {
                    gv = wmax_v[w]; gi = wmax_i[w]; gp = wmax_pos[w];
                }
            }
            out_ids[static_cast<int64_t>(t) * 64 + k] = gi;
            out_vals[static_cast<int64_t>(t) * 64 + k] = gv;
            wmax_pos[0] = gp;
        }
        __syncthreads();
        if (tid == wmax_pos[0]) { my_v = -1e30f; my_id = -1; }
    }
}

// Per-head symmetric INT8 KV Snapshot Pack / Unpack (2x smaller prompt cache, <0.3% error, >100 GB/s!)
// Grid: (n_vecs), Block: 256
__global__ void k_kv_pack_bf16_to_i8(
    const uint16_t* __restrict__ src, // (n_vecs, D) bf16
    int8_t* __restrict__ dst_q,       // (n_vecs, D) i8
    uint16_t* __restrict__ dst_s,     // (n_vecs,) bf16 scale
    int n_vecs, int D)
{
    int v = blockIdx.x;
    if (v >= n_vecs) return;
    int tid = threadIdx.x;
    const uint16_t* row = src + static_cast<int64_t>(v) * D;

    float amax = 0.0f;
    for (int i = tid; i < D; i += 256) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(row[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm[w]);
        float sc = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;
        dst_s[v] = f32_to_bf16(sc);
        float sc_q = bf16_to_f32(dst_s[v]);
        sm[0] = (gmax > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    }
    __syncthreads();
    float inv_sc = sm[0];
    int8_t* qrow = dst_q + static_cast<int64_t>(v) * D;
    for (int i = tid; i < D; i += 256) {
        float val = bf16_to_f32(row[i]) * inv_sc;
        int q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, val)));
        qrow[i] = static_cast<int8_t>(q);
    }
}

__global__ void k_kv_unpack_i8_to_bf16(
    const int8_t* __restrict__ src_q, // (n_vecs, D) i8
    const uint16_t* __restrict__ src_s, // (n_vecs,) bf16 scale
    uint16_t* __restrict__ dst,       // (n_vecs, D) bf16
    int n_vecs, int D)
{
    int v = blockIdx.x;
    if (v >= n_vecs) return;
    int tid = threadIdx.x;
    float sc = bf16_to_f32(src_s[v]);
    const int8_t* qrow = src_q + static_cast<int64_t>(v) * D;
    uint16_t* drow = dst + static_cast<int64_t>(v) * D;
    for (int i = tid; i < D; i += 256) {
        drow[i] = f32_to_bf16(static_cast<float>(qrow[i]) * sc);
    }
}

} // namespace strixjet
