// src/poly/kernels_bailing.cu - CUDA kernels for BailingMoE3 (Ling-3.0-tiny) MLA and bailingmoe3_loop cross-pass gates.
#include "strata/poly/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int MLA_THREADS = 256;
constexpr int MLA_MAX_ELEMS = 4;  // up to 1024 k_dim / v_dim per head (4 * 256)
constexpr int MLA_DEC_WARPS = 16; // 16 warps = 512 threads: all 16 MLA heads share each KV tile load
constexpr int MLA_DEC_BK = 16;    // 16 KV rows staged into shared memory per cooperative load
constexpr int MLA_PREFILL_Q = 256;
constexpr int MLA_PREFILL_K = 256;
constexpr int LOOP_MAX_CORE = 128;

// ggml IQ4_NL non-linear 4-bit centroid lookup table (exact match to ggml kvalues_iq4nl).
__device__ __constant__ static const int8_t k_bailing_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
int grid(size_t n, int b) { return (int) ((n + (size_t) b - 1) / (size_t) b); }
size_t align4(size_t n) { return (n + 3u) & ~size_t(3u); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void blas_ck(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) st));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float x, float* part) {
    x = warp_max(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = -CUDART_INF_F;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__global__ void split_nope_kernel(const float* __restrict__ q_all, float* __restrict__ q_nope,
                                  int head_dim, int nope_dim, int n_heads_total) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_heads_total) * nope_dim;
    if (idx >= total) return;
    const size_t h = idx / nope_dim;
    const size_t d = idx % nope_dim;
    q_nope[idx] = q_all[h * head_dim + d];
}

__global__ void concat_q_kernel(const float* __restrict__ q_abs, const float* __restrict__ q_all,
                                float* __restrict__ q_mla, int kv_rank, int nope_dim, int rope_dim,
                                int n_heads_total) {
    const int k_dim = kv_rank + rope_dim;
    const int head_dim = nope_dim + rope_dim;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(n_heads_total) * k_dim;
    if (idx >= total) return;
    const size_t h = idx / k_dim;
    const int d = int(idx % k_dim);
    if (d < kv_rank) {
        q_mla[idx] = q_abs[h * kv_rank + d];
    } else {
        q_mla[idx] = q_all[h * head_dim + nope_dim + (d - kv_rank)];
    }
}

__global__ void norm_kv_prefix_kernel(const float* __restrict__ kv_all, const float* __restrict__ norm_w,
                                      float* __restrict__ kv_mla, int kv_rank, int rope_dim, float eps) {
    __shared__ float part[8];
    const int k_dim = kv_rank + rope_dim;
    const float* src = kv_all + size_t(blockIdx.x) * k_dim;
    float* dst = kv_mla + size_t(blockIdx.x) * k_dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < kv_rank; i += blockDim.x) ss += src[i] * src[i];
    ss = block_sum(ss, part);
    const float inv = rsqrtf(ss / float(kv_rank) + eps);
    for (int i = threadIdx.x; i < kv_rank; i += blockDim.x) dst[i] = src[i] * inv * norm_w[i];
    for (int i = threadIdx.x; i < rope_dim; i += blockDim.x) dst[kv_rank + i] = src[kv_rank + i];
}

__device__ __forceinline__ float halfwarp_sum(float x) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, 16);
    return x;
}

__device__ __forceinline__ float halfwarp_max(float x) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, 16));
    return x;
}

__device__ __forceinline__ uint4 pack_h2_x4(half2 h0, half2 h1, half2 h2, half2 h3) {
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(&h0);
    v.y = *reinterpret_cast<const uint32_t*>(&h1);
    v.z = *reinterpret_cast<const uint32_t*>(&h2);
    v.w = *reinterpret_cast<const uint32_t*>(&h3);
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Vectorized 8-element cooperative KV tile dequantization into shared memory `s_kv` (128-bit uint4 stores).
// Uses shared-memory `s_iq4nl[16]` for IQ4_NL so divergent nibbles never serialize the constant cache.
template <int QFMT, int BLOCK_THREADS>
__device__ __forceinline__ void stage_kv_tile_vec8(
    half* __restrict__ s_kv,
    const uint16_t* __restrict__ lat,
    const int8_t* __restrict__ lat_codes,
    const uint16_t* __restrict__ lat_scales,
    const float* __restrict__ s_iq4nl,
    long long p_tile, int tile_n, int k_dim, int k_stride) {
    const int vec_per_row = k_dim >> 3;
    const int vec_stride = k_stride >> 3;
    const int total_vec = tile_n * vec_per_row;
    uint4* dst4 = reinterpret_cast<uint4*>(s_kv);

    if constexpr (QFMT == 0) {
        const bool use_vec4 = ((k_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(lat) & 15) == 0);
        if (use_vec4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(lat) + size_t(p_tile) * k_dim);
            for (int i = threadIdx.x; i < total_vec; i += BLOCK_THREADS) {
                const int r = i / vec_per_row;
                const int c = i % vec_per_row;
                dst4[r * vec_stride + c] = src4[r * vec_per_row + c];
            }
        } else {
            const int k_dim2 = k_dim >> 1;
            const int k_stride2 = k_stride >> 1;
            const int total_h2 = tile_n * k_dim2;
            const half2* src2 = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(lat) + size_t(p_tile) * k_dim);
            half2* dst2 = reinterpret_cast<half2*>(s_kv);
            for (int i = threadIdx.x; i < total_h2; i += BLOCK_THREADS) {
                const int r = i / k_dim2;
                const int c = i % k_dim2;
                dst2[r * k_stride2 + c] = src2[r * k_dim2 + c];
            }
        }
    } else if constexpr (QFMT == 1) {
        const int nb = k_dim >> 5;
        for (int i = threadIdx.x; i < total_vec; i += BLOCK_THREADS) {
            const int r = i / vec_per_row;
            const int c = i % vec_per_row;
            const size_t row_idx = size_t(p_tile + r);
            const float d = __half2float(__ushort_as_half(lat_scales[row_idx * nb + (c >> 2)]));
            const uint2 raw = reinterpret_cast<const uint2*>(lat_codes + row_idx * k_dim)[c];
            const half2 h0 = __floats2half2_rn(float(int8_t(raw.x & 0xffu)) * d, float(int8_t((raw.x >> 8) & 0xffu)) * d);
            const half2 h1 = __floats2half2_rn(float(int8_t((raw.x >> 16) & 0xffu)) * d, float(int8_t(raw.x >> 24)) * d);
            const half2 h2 = __floats2half2_rn(float(int8_t(raw.y & 0xffu)) * d, float(int8_t((raw.y >> 8) & 0xffu)) * d);
            const half2 h3 = __floats2half2_rn(float(int8_t((raw.y >> 16) & 0xffu)) * d, float(int8_t(raw.y >> 24)) * d);
            dst4[r * vec_stride + c] = pack_h2_x4(h0, h1, h2, h3);
        }
    } else {
        const int nb = k_dim >> 5;
        const uint8_t* codes_u8 = reinterpret_cast<const uint8_t*>(lat_codes);
        const int row_bytes = k_dim >> 1;
        for (int i = threadIdx.x; i < total_vec; i += BLOCK_THREADS) {
            const int r = i / vec_per_row;
            const int c = i % vec_per_row;
            const size_t row_idx = size_t(p_tile + r);
            const float d = __half2float(__ushort_as_half(lat_scales[row_idx * nb + (c >> 2)]));
            const uint32_t raw = reinterpret_cast<const uint32_t*>(codes_u8 + row_idx * row_bytes)[c];
            half2 h0, h1, h2, h3;
            if constexpr (QFMT == 2) {
                h0 = __floats2half2_rn(float(int(raw & 0xfu) - 8) * d, float(int((raw >> 4) & 0xfu) - 8) * d);
                h1 = __floats2half2_rn(float(int((raw >> 8) & 0xfu) - 8) * d, float(int((raw >> 12) & 0xfu) - 8) * d);
                h2 = __floats2half2_rn(float(int((raw >> 16) & 0xfu) - 8) * d, float(int((raw >> 20) & 0xfu) - 8) * d);
                h3 = __floats2half2_rn(float(int((raw >> 24) & 0xfu) - 8) * d, float(int(raw >> 28) - 8) * d);
            } else {
                h0 = __floats2half2_rn(s_iq4nl[raw & 0xfu] * d, s_iq4nl[(raw >> 4) & 0xfu] * d);
                h1 = __floats2half2_rn(s_iq4nl[(raw >> 8) & 0xfu] * d, s_iq4nl[(raw >> 12) & 0xfu] * d);
                h2 = __floats2half2_rn(s_iq4nl[(raw >> 16) & 0xfu] * d, s_iq4nl[(raw >> 20) & 0xfu] * d);
                h3 = __floats2half2_rn(s_iq4nl[(raw >> 24) & 0xfu] * d, s_iq4nl[raw >> 28] * d);
            }
            dst4[r * vec_stride + c] = pack_h2_x4(h0, h1, h2, h3);
        }
    }
}

// Tensor-Core (sm_80+ mma.sync m16n8k16 f16->f32) split-KV MLA decode/window kernel:
// 8 warps (256 threads) per block handle 16 query heads of one token across one KV split (BK = 16 keys/tile).
// QK uses all 8 warps (4 K-splits x 2 N-tiles); softmax uses all 256 threads (16 heads x 16 keys in 1 step);
// PV uses all 8 warps (each warp owns v_dim / 8 columns = up to 8 m16n8 tiles in FP32 registers).
constexpr int MLA_TC_THREADS = 256;
constexpr int MLA_TC_BK = 16;

template <int MAX_V_NTILES, int QFMT>
__global__ void __launch_bounds__(MLA_TC_THREADS, 2)
mla_decode_tc_kernel(const float* __restrict__ q,
                     const uint16_t* __restrict__ lat,
                     const int8_t* __restrict__ lat_codes,
                     const uint16_t* __restrict__ lat_scales,
                     long long pos, const long long* __restrict__ at,
                     float* __restrict__ out_or_tmp, int splits,
                     int k_dim, int v_dim, int k_stride, int n_head, int rows, float scale) {
    extern __shared__ uint8_t smem_u8[];
    const size_t q_bytes = size_t(16) * size_t(k_stride) * sizeof(half);
    half* s_q = reinterpret_cast<half*>(smem_u8);
    half* s_kv = reinterpret_cast<half*>(smem_u8 + q_bytes);
    float* s_qk_part = reinterpret_cast<float*>(smem_u8 + 2 * q_bytes);  // [4][16][16] = 4096 B
    half* s_p = reinterpret_cast<half*>(s_qk_part + 1024);               // [16][16]    = 512 B
    float* s_m = reinterpret_cast<float*>(s_p + 256);                    // [16]
    float* s_l = s_m + 16;                                               // [16]
    float* s_alpha = s_l + 16;                                           // [16]
    float* s_iq4nl = s_alpha + 16;                                       // [16]

    const int s_id = blockIdx.x;
    const int groups_per_tok = n_head >> 4;
    const int tok = blockIdx.y / groups_per_tok;
    const int head_base = (blockIdx.y % groups_per_tok) << 4;
    const int q_base = tok * n_head + head_base;

    const long long base_pos = at ? *at : pos;
    const long long n_keys_block = base_pos + rows;
    const long long n_keys_q = base_pos + tok + 1;

    const long long chunk = (n_keys_block + splits - 1) / splits;
    const long long p_lo = chunk * s_id;
    const long long p_hi = p_lo + chunk < n_keys_block ? p_lo + chunk : n_keys_block;

    // Fast exit for empty splits (short contexts where splits > n_keys_block).
    if (p_lo >= p_hi || p_lo >= n_keys_q) {
        if (splits == 1) {
            const int total = 16 * v_dim;
            float* dst = out_or_tmp + size_t(q_base) * v_dim;
            for (int i = threadIdx.x; i < total; i += MLA_TC_THREADS) dst[i] = 0.0f;
        } else if (threadIdx.x < 16) {
            const size_t stride = size_t(v_dim + 2);
            float* dst = out_or_tmp + (size_t(q_base + threadIdx.x) * splits + s_id) * stride;
            dst[v_dim] = -CUDART_INF_F;
            dst[v_dim + 1] = 0.0f;
        }
        return;
    }

    // Initialize softmax state & IQ4_NL shared lookup table, and stage Q[16, k_dim] -> fp16 s_q.
    if (threadIdx.x < 16) {
        s_m[threadIdx.x] = -CUDART_INF_F;
        s_l[threadIdx.x] = 0.0f;
        s_alpha[threadIdx.x] = 1.0f;
        if constexpr (QFMT == 3) s_iq4nl[threadIdx.x] = float(k_bailing_iq4nl[threadIdx.x]);
    }
    const int k_dim2 = k_dim >> 1;
    const int k_stride2 = k_stride >> 1;
    const float* q_src = q + size_t(q_base) * k_dim;
    half2* sq2 = reinterpret_cast<half2*>(s_q);
    for (int i = threadIdx.x; i < 16 * k_dim2; i += MLA_TC_THREADS) {
        const int h = i / k_dim2;
        const int c = i % k_dim2;
        sq2[h * k_stride2 + c] = __floats2half2_rn(q_src[h * k_dim + 2 * c], q_src[h * k_dim + 2 * c + 1]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;    // 0..7
    const int tid4 = lane & 3;    // 0..3
    const int kw = warp_id >> 1;  // 0..3 (K-split for QK)
    const int nw = warp_id & 1;   // 0..1 (N-tile for QK: keys 0..7 or 8..15)
    const int k_tiles = k_dim >> 4;
    const int v_cols_per_warp = v_dim >> 3;
    const int v_ntiles = v_cols_per_warp >> 3;  // n8 tiles owned by this warp
    const int v_warp_col = warp_id * v_cols_per_warp;

    float acc[MAX_V_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_V_NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const uint32_t* sq_u32 = reinterpret_cast<const uint32_t*>(s_q);
    const uint32_t* skv_u32 = reinterpret_cast<const uint32_t*>(s_kv);
    const uint32_t* sp_u32 = reinterpret_cast<const uint32_t*>(s_p);

    for (long long p_tile = p_lo; p_tile < p_hi; p_tile += MLA_TC_BK) {
        if (p_tile >= n_keys_q) break;
        const int tile_n = int((p_tile + MLA_TC_BK < p_hi) ? MLA_TC_BK : (p_hi - p_tile));

        // 1. Stage MLA_TC_BK KV rows into s_kv (dequantizing on the fly when QFMT > 0).
        stage_kv_tile_vec8<QFMT, MLA_TC_THREADS>(s_kv, lat, lat_codes, lat_scales, s_iq4nl,
                                                 p_tile, tile_n, k_dim, k_stride);
        __syncthreads();

        // 2. QK GEMM: S[16, 16] = Q[16, k_dim] * KV[16, k_dim]^T via Tensor Core m16n8k16.
        float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
        const int kv_row = nw * 8 + gid;
        for (int kt = kw; kt < k_tiles; kt += 4) {
            const int k_col2 = kt * 8 + tid4;
            const uint32_t a0 = sq_u32[gid * k_stride2 + k_col2];
            const uint32_t a1 = sq_u32[(gid + 8) * k_stride2 + k_col2];
            const uint32_t a2 = sq_u32[gid * k_stride2 + k_col2 + 4];
            const uint32_t a3 = sq_u32[(gid + 8) * k_stride2 + k_col2 + 4];
            const uint32_t b0 = (kv_row < tile_n) ? skv_u32[kv_row * k_stride2 + k_col2] : 0u;
            const uint32_t b1 = (kv_row < tile_n) ? skv_u32[kv_row * k_stride2 + k_col2 + 4] : 0u;
            mma_m16n8k16_f32_f16(qk0, qk1, qk2, qk3, a0, a1, a2, a3, b0, b1, qk0, qk1, qk2, qk3);
        }
        float* qk_dst = s_qk_part + kw * 256;
        const int col0 = nw * 8 + tid4 * 2;
        qk_dst[gid * 16 + col0] = qk0;
        qk_dst[gid * 16 + col0 + 1] = qk1;
        qk_dst[(gid + 8) * 16 + col0] = qk2;
        qk_dst[(gid + 8) * 16 + col0 + 1] = qk3;
        __syncthreads();

        // 3. Online softmax over [16 heads, 16 keys]: 256 threads = 1 thread per (head, key).
        {
            const int h = threadIdx.x >> 4;
            const int j = threadIdx.x & 15;
            const bool valid_k = (j < tile_n) && (p_tile + j < n_keys_q);
            const float raw_dot = s_qk_part[h * 16 + j] + s_qk_part[256 + h * 16 + j] +
                                  s_qk_part[512 + h * 16 + j] + s_qk_part[768 + h * 16 + j];
            const float s = valid_k ? (raw_dot * scale) : -CUDART_INF_F;
            const float m_tile = halfwarp_max(s);
            const float m_old = s_m[h];
            float w = 0.0f;
            float alpha = 1.0f;
            if (m_tile != -CUDART_INF_F) {
                const float m_new = fmaxf(m_old, m_tile);
                alpha = (m_old == -CUDART_INF_F) ? 0.0f : expf(m_old - m_new);
                w = valid_k ? expf(s - m_new) : 0.0f;
                const float l_tile = halfwarp_sum(w);
                if (j == 0) {
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + l_tile;
                    s_alpha[h] = alpha;
                }
            } else if (j == 0) {
                s_alpha[h] = 1.0f;
            }
            s_p[h * 16 + j] = __float2half(w);
        }
        __syncthreads();

        // 4. PV GEMM: O[16, v_dim] = diag(alpha) * O + P[16, 16] * V[16, v_dim] via Tensor Core m16n8k16.
        const uint32_t pa0 = sp_u32[gid * 8 + tid4];
        const uint32_t pa1 = sp_u32[(gid + 8) * 8 + tid4];
        const uint32_t pa2 = sp_u32[gid * 8 + tid4 + 4];
        const uint32_t pa3 = sp_u32[(gid + 8) * 8 + tid4 + 4];
        const float alpha0 = s_alpha[gid];
        const float alpha1 = s_alpha[gid + 8];
        const int r0 = tid4 * 2;
        const int r1 = r0 + 1;
        const int r2 = r0 + 8;
        const int r3 = r2 + 1;
#pragma unroll
        for (int nt = 0; nt < MAX_V_NTILES; ++nt) {
            if (nt < v_ntiles) {
                if (alpha0 != 1.0f) {
                    acc[nt][0] *= alpha0;
                    acc[nt][1] *= alpha0;
                }
                if (alpha1 != 1.0f) {
                    acc[nt][2] *= alpha1;
                    acc[nt][3] *= alpha1;
                }
                const int vcol = v_warp_col + nt * 8 + gid;
                const half2 vh0 = __halves2half2(r0 < tile_n ? s_kv[r0 * k_stride + vcol] : __float2half(0.0f),
                                                 r1 < tile_n ? s_kv[r1 * k_stride + vcol] : __float2half(0.0f));
                const half2 vh1 = __halves2half2(r2 < tile_n ? s_kv[r2 * k_stride + vcol] : __float2half(0.0f),
                                                 r3 < tile_n ? s_kv[r3 * k_stride + vcol] : __float2half(0.0f));
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&vh0);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&vh1);
                mma_m16n8k16_f32_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                     pa0, pa1, pa2, pa3, vb0, vb1,
                                     acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: write normalized output (splits==1) or partial [acc, m, l] (splits>1).
    const float l0 = s_l[gid];
    const float l1 = s_l[gid + 8];
    if (splits == 1) {
        const float inv0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
        const float inv1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
        float* dst0 = out_or_tmp + size_t(q_base + gid) * v_dim + v_warp_col;
        float* dst1 = out_or_tmp + size_t(q_base + gid + 8) * v_dim + v_warp_col;
#pragma unroll
        for (int nt = 0; nt < MAX_V_NTILES; ++nt) {
            if (nt < v_ntiles) {
                const int c = nt * 8 + tid4 * 2;
                dst0[c] = acc[nt][0] * inv0;
                dst0[c + 1] = acc[nt][1] * inv0;
                dst1[c] = acc[nt][2] * inv1;
                dst1[c + 1] = acc[nt][3] * inv1;
            }
        }
    } else {
        const size_t stride = size_t(v_dim + 2);
        float* dst0 = out_or_tmp + (size_t(q_base + gid) * splits + s_id) * stride;
        float* dst1 = out_or_tmp + (size_t(q_base + gid + 8) * splits + s_id) * stride;
        if (l0 > 0.0f) {
#pragma unroll
            for (int nt = 0; nt < MAX_V_NTILES; ++nt) {
                if (nt < v_ntiles) {
                    const int c = v_warp_col + nt * 8 + tid4 * 2;
                    dst0[c] = acc[nt][0];
                    dst0[c + 1] = acc[nt][1];
                }
            }
        }
        if (l1 > 0.0f) {
#pragma unroll
            for (int nt = 0; nt < MAX_V_NTILES; ++nt) {
                if (nt < v_ntiles) {
                    const int c = v_warp_col + nt * 8 + tid4 * 2;
                    dst1[c] = acc[nt][2];
                    dst1[c + 1] = acc[nt][3];
                }
            }
        }
        if (threadIdx.x < 16) {
            float* dm = out_or_tmp + (size_t(q_base + threadIdx.x) * splits + s_id) * stride;
            dm[v_dim] = s_m[threadIdx.x];
            dm[v_dim + 1] = s_l[threadIdx.x];
        }
    }
}

bool device_has_sm80() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static int cached[16] = {};
    if (dev >= 0 && dev < 16 && cached[dev] != 0) return cached[dev] > 0;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (dev >= 0 && dev < 16) cached[dev] = (major >= 8) ? 1 : -1;
    return major >= 8;
}

template <int MAX_V_NTILES>
void launch_mla_decode_tc(int lat_fmt, dim3 g, size_t smem, cudaStream_t s,
                          const float* q, const uint16_t* lat, Kvq8 lat_q,
                          long long pos, const long long* at, float* dst, int splits,
                          int k_dim, int v_dim, int k_stride, int n_head, int rows, float scale) {
    if (lat_fmt == 0) {
        mla_decode_tc_kernel<MAX_V_NTILES, 0><<<g, MLA_TC_THREADS, smem, s>>>(
            q, lat, nullptr, nullptr, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else if (lat_fmt == 1) {
        mla_decode_tc_kernel<MAX_V_NTILES, 1><<<g, MLA_TC_THREADS, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else if (lat_fmt == 2) {
        mla_decode_tc_kernel<MAX_V_NTILES, 2><<<g, MLA_TC_THREADS, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else {
        mla_decode_tc_kernel<MAX_V_NTILES, 3><<<g, MLA_TC_THREADS, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    }
}

// Shared-KV multi-head split-KV MLA decode/window kernel (portable scalar fallback for sm_75 or unusual shapes):
// 16 warps (512 threads) per block, 1 warp per query head. All 16 heads cooperate to stage MLA_DEC_BK KV rows
// from the single shared latent cache `lat` (QFMT=0: fp16; QFMT=1: Q8_0; QFMT=2: Q4_0; QFMT=3: IQ4_NL) into shared
// memory as fp16, then each warp computes dot products via warp_sum (zero per-key __syncthreads) and online softmax
// in registers.
template <int MAX_K2, int MAX_V2, int QFMT>
__global__ void mla_decode_shared_kernel(const float* __restrict__ q,
                                         const uint16_t* __restrict__ lat,
                                         const int8_t* __restrict__ lat_codes,
                                         const uint16_t* __restrict__ lat_scales,
                                         long long pos, const long long* __restrict__ at,
                                         float* __restrict__ out_or_tmp, int splits,
                                         int k_dim, int v_dim, int k_stride, int n_head, int rows, float scale) {
    extern __shared__ uint16_t smem_raw[];
    half* s_kv = reinterpret_cast<half*>(smem_raw);

    const int s_id = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_total = rows * n_head;
    const int q_idx = blockIdx.y * MLA_DEC_WARPS + warp_id;
    const bool valid_q = q_idx < q_total;

    const long long base_pos = at ? *at : pos;
    const long long n_keys_block = base_pos + rows;
    const int tok = valid_q ? (q_idx / n_head) : 0;
    const long long n_keys_q = base_pos + tok + 1;

    const long long chunk = (n_keys_block + splits - 1) / splits;
    const long long p_lo = chunk * s_id;
    const long long p_hi = p_lo + chunk < n_keys_block ? p_lo + chunk : n_keys_block;

    const int k_dim2 = k_dim >> 1;
    const int v_dim2 = v_dim >> 1;
    const int k_stride2 = k_stride >> 1;

    // Fast exit for empty splits (common at short contexts when splits > n_keys_block).
    if (p_lo >= p_hi) {
        if (!valid_q) return;
        if (splits == 1) {
            float* dst = out_or_tmp + size_t(q_idx) * v_dim;
#pragma unroll
            for (int e = 0; e < MAX_V2; ++e) {
                const int d2 = lane + e * WARP;
                if (d2 < v_dim2) {
                    dst[2 * d2] = 0.0f;
                    dst[2 * d2 + 1] = 0.0f;
                }
            }
        } else if (lane == 0) {
            const size_t stride = size_t(v_dim + 2);
            float* dst = out_or_tmp + (size_t(q_idx) * splits + s_id) * stride;
            dst[v_dim] = -CUDART_INF_F;
            dst[v_dim + 1] = 0.0f;
        }
        return;
    }

    float2 q_reg[MAX_K2];
    float2 acc[MAX_V2];
    const float* q_row = valid_q ? (q + size_t(q_idx) * k_dim) : nullptr;
#pragma unroll
    for (int e = 0; e < MAX_K2; ++e) {
        const int d2 = lane + e * WARP;
        if (valid_q && d2 < k_dim2) {
            q_reg[e] = make_float2(q_row[2 * d2], q_row[2 * d2 + 1]);
        } else {
            q_reg[e] = make_float2(0.0f, 0.0f);
        }
    }
#pragma unroll
    for (int e = 0; e < MAX_V2; ++e) acc[e] = make_float2(0.0f, 0.0f);

    float m = -CUDART_INF_F;
    float l = 0.0f;
    const half* cache = (QFMT == 0) ? reinterpret_cast<const half*>(lat) : nullptr;
    const bool use_vec4 = (QFMT == 0) && ((k_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(lat) & 15) == 0);
    const int nb = k_dim >> 5;
    const uint8_t* codes_u8 = (QFMT >= 2) ? reinterpret_cast<const uint8_t*>(lat_codes) : nullptr;

    for (long long p_tile = p_lo; p_tile < p_hi; p_tile += MLA_DEC_BK) {
        const int tile_n = int((p_tile + MLA_DEC_BK < p_hi) ? MLA_DEC_BK : (p_hi - p_tile));
        if constexpr (QFMT == 0) {
            if (use_vec4) {
                const int vec_per_row = k_dim >> 3;
                const int vec_stride = k_stride >> 3;
                const int total_vec = tile_n * vec_per_row;
                const uint4* src4 = reinterpret_cast<const uint4*>(cache + size_t(p_tile) * k_dim);
                uint4* dst4 = reinterpret_cast<uint4*>(s_kv);
                for (int i = threadIdx.x; i < total_vec; i += MLA_DEC_WARPS * WARP) {
                    const int r = i / vec_per_row;
                    const int c = i % vec_per_row;
                    dst4[r * vec_stride + c] = src4[r * vec_per_row + c];
                }
            } else {
                const int total_h2 = tile_n * k_dim2;
                const half2* src2 = reinterpret_cast<const half2*>(cache + size_t(p_tile) * k_dim);
                half2* dst2 = reinterpret_cast<half2*>(s_kv);
                for (int i = threadIdx.x; i < total_h2; i += MLA_DEC_WARPS * WARP) {
                    const int r = i / k_dim2;
                    const int c = i % k_dim2;
                    dst2[r * k_stride2 + c] = src2[r * k_dim2 + c];
                }
            }
        } else {
            const int total_h2 = tile_n * k_dim2;
            half2* dst2 = reinterpret_cast<half2*>(s_kv);
            for (int i = threadIdx.x; i < total_h2; i += MLA_DEC_WARPS * WARP) {
                const int r = i / k_dim2;
                const int c = i % k_dim2;
                const size_t row_idx = size_t(p_tile + r);
                const float d = __half2float(__ushort_as_half(lat_scales[row_idx * nb + (c >> 4)]));
                if constexpr (QFMT == 1) {
                    const uint16_t pair = reinterpret_cast<const uint16_t*>(lat_codes + row_idx * k_dim)[c];
                    const int8_t q0 = static_cast<int8_t>(pair & 0xffu);
                    const int8_t q1 = static_cast<int8_t>(pair >> 8);
                    dst2[r * k_stride2 + c] = __floats2half2_rn(float(q0) * d, float(q1) * d);
                } else {
                    const uint8_t b = codes_u8[row_idx * k_dim2 + c];
                    const int lo = b & 0x0f;
                    const int hi = b >> 4;
                    if constexpr (QFMT == 2) {
                        dst2[r * k_stride2 + c] = __floats2half2_rn(float(lo - 8) * d, float(hi - 8) * d);
                    } else {
                        dst2[r * k_stride2 + c] =
                            __floats2half2_rn(float(k_bailing_iq4nl[lo]) * d, float(k_bailing_iq4nl[hi]) * d);
                    }
                }
            }
        }
        __syncthreads();

        if (valid_q) {
            const half2* smem2 = reinterpret_cast<const half2*>(s_kv);
            for (int j = 0; j < tile_n; ++j) {
                if (p_tile + j >= n_keys_q) break;
                const half2* k_row2 = smem2 + size_t(j) * k_stride2;
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < MAX_K2; ++e) {
                    const int d2 = lane + e * WARP;
                    if (d2 < k_dim2) {
                        const float2 kv = __half22float2(k_row2[d2]);
                        dot = fmaf(q_reg[e].x, kv.x, dot);
                        dot = fmaf(q_reg[e].y, kv.y, dot);
                    }
                }
                const float score = warp_sum(dot) * scale;
                const float m_new = fmaxf(m, score);
                const float alpha = (m == -CUDART_INF_F) ? 0.0f : expf(m - m_new);
                const float w = expf(score - m_new);
                l = l * alpha + w;
                m = m_new;
#pragma unroll
                for (int e = 0; e < MAX_V2; ++e) {
                    const int d2 = lane + e * WARP;
                    if (d2 < v_dim2) {
                        const float2 kv = __half22float2(k_row2[d2]);
                        acc[e].x = fmaf(acc[e].x, alpha, w * kv.x);
                        acc[e].y = fmaf(acc[e].y, alpha, w * kv.y);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_q) return;

    if (splits == 1) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        float* dst = out_or_tmp + size_t(q_idx) * v_dim;
#pragma unroll
        for (int e = 0; e < MAX_V2; ++e) {
            const int d2 = lane + e * WARP;
            if (d2 < v_dim2) {
                dst[2 * d2] = acc[e].x * inv_l;
                dst[2 * d2 + 1] = acc[e].y * inv_l;
            }
        }
    } else {
        // tmp layout: [q_idx, s_id, v_dim + 2] -> [acc[0..v_dim-1], m, l]
        const size_t stride = size_t(v_dim + 2);
        float* dst = out_or_tmp + (size_t(q_idx) * splits + s_id) * stride;
        if (l > 0.0f) {
#pragma unroll
            for (int e = 0; e < MAX_V2; ++e) {
                const int d2 = lane + e * WARP;
                if (d2 < v_dim2) {
                    dst[2 * d2] = acc[e].x;
                    dst[2 * d2 + 1] = acc[e].y;
                }
            }
        }
        if (lane == 0) {
            dst[v_dim] = m;
            dst[v_dim + 1] = l;
        }
    }
}

template <int QFMT>
__global__ void mla_dequant_tile_kernel(const int8_t* __restrict__ lat_codes,
                                        const uint16_t* __restrict__ lat_scales,
                                        half* __restrict__ dst, long long k0, int nk, int k_dim) {
    const int k_dim2 = k_dim >> 1;
    const int nb = k_dim >> 5;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(nk) * size_t(k_dim2);
    if (idx >= total) return;
    const int r = int(idx / k_dim2);
    const int c = int(idx % k_dim2);
    const size_t row_idx = size_t(k0 + r);
    const float d = __half2float(__ushort_as_half(lat_scales[row_idx * nb + (c >> 4)]));
    half2* dst2 = reinterpret_cast<half2*>(dst);
    if constexpr (QFMT == 1) {
        const uint16_t pair = reinterpret_cast<const uint16_t*>(lat_codes + row_idx * k_dim)[c];
        const int8_t q0 = static_cast<int8_t>(pair & 0xffu);
        const int8_t q1 = static_cast<int8_t>(pair >> 8);
        dst2[idx] = __floats2half2_rn(float(q0) * d, float(q1) * d);
    } else {
        const uint8_t b = reinterpret_cast<const uint8_t*>(lat_codes)[row_idx * k_dim2 + c];
        const int lo = b & 0x0f;
        const int hi = b >> 4;
        if constexpr (QFMT == 2) {
            dst2[idx] = __floats2half2_rn(float(lo - 8) * d, float(hi - 8) * d);
        } else {
            dst2[idx] = __floats2half2_rn(float(k_bailing_iq4nl[lo]) * d, float(k_bailing_iq4nl[hi]) * d);
        }
    }
}

template <int K2, int V2>
void launch_mla_decode(int lat_fmt, dim3 g, int b, size_t smem, cudaStream_t s,
                       const float* q, const uint16_t* lat, Kvq8 lat_q,
                       long long pos, const long long* at, float* dst, int splits,
                       int k_dim, int v_dim, int k_stride, int n_head, int rows, float scale) {
    if (lat_fmt == 0) {
        mla_decode_shared_kernel<K2, V2, 0><<<g, b, smem, s>>>(
            q, lat, nullptr, nullptr, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else if (lat_fmt == 1) {
        mla_decode_shared_kernel<K2, V2, 1><<<g, b, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else if (lat_fmt == 2) {
        mla_decode_shared_kernel<K2, V2, 2><<<g, b, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    } else {
        mla_decode_shared_kernel<K2, V2, 3><<<g, b, smem, s>>>(
            q, nullptr, lat_q.codes, lat_q.scales, pos, at, dst, splits, k_dim, v_dim, k_stride, n_head, rows, scale);
    }
}

__global__ void mla_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void mla_tile_softmax_kernel(const float* __restrict__ s_f32, half* __restrict__ p_f16,
                                        float* __restrict__ m_run, float* __restrict__ l_run,
                                        float* __restrict__ alpha_out, int nk, int n_head,
                                        long long pos0, long long k0, float scale, bool is_first) {
    __shared__ float part[MLA_PREFILL_K / WARP];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int tok = r / n_head;
    const long long max_k = pos0 + tok;

    const float s = (tid < nk && (k0 + tid) <= max_k) ? (s_f32[size_t(r) * nk + tid] * scale) : -CUDART_INF_F;
    const float m_tile = block_max(s, part);

    const float m_old = is_first ? -CUDART_INF_F : m_run[r];
    if (m_tile == -CUDART_INF_F) {
        if (tid < nk) p_f16[size_t(r) * nk + tid] = __float2half(0.0f);
        if (tid == 0) {
            if (is_first) {
                m_run[r] = -CUDART_INF_F;
                l_run[r] = 0.0f;
            }
            alpha_out[r] = 1.0f;
        }
        return;
    }

    const float m_new = fmaxf(m_old, m_tile);
    const float a = (m_old == -CUDART_INF_F) ? 0.0f : expf(m_old - m_new);
    const float w = (tid < nk && (k0 + tid) <= max_k) ? expf(s - m_new) : 0.0f;
    if (tid < nk) p_f16[size_t(r) * nk + tid] = __float2half(w);
    const float l_tile = block_sum(w, part);
    if (tid == 0) {
        m_run[r] = m_new;
        l_run[r] = (is_first ? 0.0f : l_run[r] * a) + l_tile;
        alpha_out[r] = a;
    }
}

__global__ void mla_tile_accum_kernel(float* __restrict__ out, const float* __restrict__ pv,
                                      const float* __restrict__ alpha, const float* __restrict__ l_run,
                                      int v_dim, int M, bool is_first, bool is_last) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(M) * v_dim;
    if (idx >= total) return;
    const int r = int(idx / v_dim);
    float v = is_first ? pv[idx] : fmaf(out[idx], alpha[r], pv[idx]);
    if (is_last) {
        const float lr = l_run[r];
        v *= (lr > 0.0f) ? (1.0f / lr) : 0.0f;
    }
    out[idx] = v;
}

__global__ void mla_reduce_kernel(const float* __restrict__ tmp, float* __restrict__ out,
                                  int splits, int v_dim, int n_head) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t stride = size_t(v_dim + 2);
    const float* base = tmp + (size_t(tok) * n_head + h) * splits * stride;

    float m_max = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) {
        const float ms = base[size_t(s) * stride + v_dim];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float acc[MLA_MAX_ELEMS] = {};
    for (int s = 0; s < splits; ++s) {
        const float* src = base + size_t(s) * stride;
        const float ms = src[v_dim];
        const float ls = src[v_dim + 1];
        if (ls <= 0.0f || ms == -CUDART_INF_F) continue;
        const float w = expf(ms - m_max);
        l_sum += ls * w;
#pragma unroll
        for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
            const int d = tid + e * MLA_THREADS;
            if (d < v_dim) acc[e] = fmaf(src[d], w, acc[e]);
        }
    }
    const float inv_l = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
    float* dst = out + (size_t(tok) * n_head + h) * v_dim;
#pragma unroll
    for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
        const int d = tid + e * MLA_THREADS;
        if (d < v_dim) dst[d] = acc[e] * inv_l;
    }
}

__global__ void loop_store_state_kernel(const float* __restrict__ r, float* __restrict__ raw_stack,
                                        float* __restrict__ key_stack, int n_core, int core_idx,
                                        int n_embd, float eps) {
    __shared__ float part[8];
    const int tok = blockIdx.x;
    const float* src = r + size_t(tok) * n_embd;
    const size_t dst_off = (size_t(tok) * n_core + core_idx) * n_embd;
    float* raw_dst = raw_stack + dst_off;
    float* key_dst = key_stack + dst_off;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = src[i];
        raw_dst[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss, part);
    const float inv = rsqrtf(ss / float(n_embd) + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        key_dst[i] = raw_dst[i] * inv;
    }
}

__global__ void loop_mix_kernel(const float* __restrict__ key_stack, const float* __restrict__ raw_stack,
                                const float* __restrict__ msg_query, float* __restrict__ m_attn,
                                float* __restrict__ m_ffn, int n_core, int n_embd) {
    __shared__ float part[8];
    __shared__ float weights[LOOP_MAX_CORE];
    const int ch = blockIdx.x;   // 0 = attn, 1 = ffn
    const int tok = blockIdx.y;
    const float* q = msg_query + size_t(ch) * n_embd;
    const float* k_base = key_stack + size_t(tok) * n_core * n_embd;
    const float* r_base = raw_stack + size_t(tok) * n_core * n_embd;
    const float scale = rsqrtf(float(n_embd));

    for (int c = 0; c < n_core; ++c) {
        const float* kc = k_base + size_t(c) * n_embd;
        float dot = 0.0f;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dot = fmaf(kc[i], q[i], dot);
        const float s = block_sum(dot, part) * scale;
        if (threadIdx.x == 0) weights[c] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = weights[0];
        for (int c = 1; c < n_core; ++c) mx = fmaxf(mx, weights[c]);
        float sum = 0.0f;
        for (int c = 0; c < n_core; ++c) {
            weights[c] = expf(weights[c] - mx);
            sum += weights[c];
        }
        const float inv = 1.0f / sum;
        for (int c = 0; c < n_core; ++c) weights[c] *= inv;
    }
    __syncthreads();

    float* dst = (ch == 0 ? m_attn : m_ffn) + size_t(tok) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < n_core; ++c) acc = fmaf(weights[c], r_base[size_t(c) * n_embd + i], acc);
        dst[i] = acc;
    }
}

__global__ void loop_cat_rms_norm_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                                         float* __restrict__ cat_out, int n_embd, float eps) {
    __shared__ float part[8];
    const int half_id = blockIdx.x;  // 0 = cur, 1 = msg
    const int tok = blockIdx.y;
    const float* src = (half_id == 0 ? cur : msg) + size_t(tok) * n_embd;
    float* dst = cat_out + size_t(tok) * (2 * n_embd) + size_t(half_id) * n_embd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) ss += src[i] * src[i];
    ss = block_sum(ss, part);
    const float inv = rsqrtf(ss / float(n_embd) + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dst[i] = src[i] * inv;
}

__global__ void loop_gate_apply_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                                       const float* __restrict__ forget, const float* __restrict__ gain,
                                       float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = cur[i];
    const float f = tanhf(forget[i]);
    const float g = tanhf(gain[i]);
    out[i] = (c - f * c) + g * msg[i];
}

constexpr int ROUTE_MAX_EXP = 512;
constexpr int ROUTE_MAX_GRP = 64;
constexpr float ROUTE_MIN_SUM = 6.103515625e-5f;

__global__ void bailing_route_grouped_kernel(const float* __restrict__ logits, int n_expert, int n_used,
                                             int n_groups, int n_group_used, int gate,
                                             const float* __restrict__ bias, bool norm, float w_scale,
                                             int32_t* __restrict__ ids, float* __restrict__ w) {
    __shared__ float s_probs[ROUTE_MAX_EXP];
    __shared__ float s_pick[ROUTE_MAX_EXP];
    __shared__ float s_gscore[ROUTE_MAX_GRP];
    __shared__ unsigned long long s_keep_mask;

    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* row_logits = logits + size_t(row) * n_expert;

    if (gate == 1) {
        for (int e = lane; e < n_expert; e += WARP) {
            const float p = 1.0f / (1.0f + expf(-row_logits[e]));
            s_probs[e] = p;
            s_pick[e] = bias ? (p + bias[e]) : p;
        }
    } else {
        float mx = -INFINITY;
        for (int e = lane; e < n_expert; e += WARP) mx = fmaxf(mx, row_logits[e]);
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o, WARP));
        float sum = 0.0f;
        for (int e = lane; e < n_expert; e += WARP) {
            const float ex = expf(row_logits[e] - mx);
            s_probs[e] = ex;
            sum += ex;
        }
        sum = warp_sum(sum);
        const float inv = 1.0f / sum;
        for (int e = lane; e < n_expert; e += WARP) {
            const float p = s_probs[e] * inv;
            s_probs[e] = p;
            s_pick[e] = bias ? (p + bias[e]) : p;
        }
    }
    __syncwarp();

    const int per_grp = n_expert / n_groups;
    for (int g = lane; g < n_groups; g += WARP) {
        const int base = g * per_grp;
        float m1 = -INFINITY, m2 = -INFINITY;
        for (int i = 0; i < per_grp; ++i) {
            const float v = s_pick[base + i];
            if (v > m1) {
                m2 = m1;
                m1 = v;
            } else if (v > m2) {
                m2 = v;
            }
        }
        s_gscore[g] = per_grp > 1 ? (m1 + m2) : m1;
    }
    __syncwarp();

    if (lane == 0) {
        unsigned long long mask = 0ull;
        for (int k = 0; k < n_group_used; ++k) {
            int best = 0;
            for (int g = 1; g < n_groups; ++g) {
                if (s_gscore[g] > s_gscore[best]) best = g;
            }
            s_gscore[best] = -INFINITY;
            mask |= (1ull << best);
        }
        s_keep_mask = mask;
    }
    __syncwarp();

    const unsigned long long keep_mask = s_keep_mask;
    for (int e = lane; e < n_expert; e += WARP) {
        if (!((keep_mask >> (e / per_grp)) & 1ull)) s_pick[e] = -INFINITY;
    }
    __syncwarp();

    if (lane == 0) {
        int32_t* out_ids = ids + size_t(row) * n_used;
        float* out_w = w + size_t(row) * n_used;
        float wsum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert; ++e) {
                if (s_pick[e] > s_pick[best]) best = e;
            }
            s_pick[best] = -INFINITY;
            out_ids[k] = best;
            const float wk = s_probs[best];
            out_w[k] = wk;
            wsum += wk;
        }
        const float denom = norm ? fmaxf(wsum, ROUTE_MIN_SUM) : 1.0f;
        const float scale = (w_scale != 0.0f) ? (w_scale / denom) : (1.0f / denom);
        for (int k = 0; k < n_used; ++k) out_w[k] *= scale;
    }
}

__global__ void dflash_scatter_aux_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                          int n_embd, int n_taps, int tap_idx, int rows) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * size_t(n_embd);
    if (idx >= total) return;
    const size_t r = idx / size_t(n_embd);
    const size_t d = idx % size_t(n_embd);
    dst[(r * size_t(n_taps) + size_t(tap_idx)) * size_t(n_embd) + d] = src[idx];
}

}  // namespace

void bailing_split_nope(const float* q_all, float* q_nope, int head_dim, int nope_dim, int n_heads_total,
                        void* stream) {
    const size_t total = size_t(n_heads_total) * nope_dim;
    if (!total) return;
    split_nope_kernel<<<grid(total, 256), 256, 0, cs(stream)>>>(q_all, q_nope, head_dim, nope_dim, n_heads_total);
    ck("bailing_split_nope");
}

void bailing_concat_q(const float* q_abs, const float* q_all, float* q_mla, int kv_rank, int nope_dim, int rope_dim,
                      int n_heads_total, void* stream) {
    const size_t total = size_t(n_heads_total) * (kv_rank + rope_dim);
    if (!total) return;
    concat_q_kernel<<<grid(total, 256), 256, 0, cs(stream)>>>(
        q_abs, q_all, q_mla, kv_rank, nope_dim, rope_dim, n_heads_total);
    ck("bailing_concat_q");
}

void bailing_norm_kv_prefix(const float* kv_all, const float* norm_w, float* kv_mla, int kv_rank, int rope_dim,
                            int rows, float eps, void* stream) {
    if (rows <= 0) return;
    norm_kv_prefix_kernel<<<rows, 256, 0, cs(stream)>>>(kv_all, norm_w, kv_mla, kv_rank, rope_dim, eps);
    ck("bailing_norm_kv_prefix");
}

size_t mla_work_floats(int splits, int split_max_rows, int n_head, int k_dim, int v_dim) {
    const size_t dec = size_t(std::max(1, split_max_rows)) * size_t(n_head) * size_t(std::max(1, splits)) *
                       size_t(v_dim + 2);
    const size_t M_max = size_t(MLA_PREFILL_Q) * size_t(n_head);
    const size_t q16_f = align4((M_max * size_t(k_dim) + 1u) / 2u);
    const size_t s32_f = align4(M_max * size_t(MLA_PREFILL_K));
    const size_t p16_f = align4((M_max * size_t(MLA_PREFILL_K) + 1u) / 2u);
    const size_t pv32_f = align4(M_max * size_t(v_dim));
    const size_t vec_f = align4(M_max);
    const size_t kv16_f = align4((size_t(MLA_PREFILL_K) * size_t(k_dim) + 1u) / 2u);
    const size_t pref = q16_f + s32_f + p16_f + pv32_f + 3u * vec_f + kv16_f;
    return std::max(dec, pref);
}

void mla_attend(const float* q, const uint16_t* lat, int64_t pos, int rows, float* tmp, int splits, int split_max_rows,
                float* out, int k_dim, int v_dim, int n_head, float scale, void* stream, const long long* at,
                void* blas, Kvq8 lat_q) {
    if (rows <= 0) return;
    if (k_dim > MLA_THREADS * MLA_MAX_ELEMS || v_dim > k_dim || (k_dim & 1) || (v_dim & 1))
        throw std::invalid_argument("mla_attend: k_dim/v_dim must be even and <= 1024");
    const int lat_fmt = lat_q.codes ? (lat_q.kind ? lat_q.kind : 1) : 0;
    if (lat_fmt < 0 || lat_fmt > 3)
        throw std::invalid_argument("mla_attend: unsupported quantized KV format");
    if (lat_fmt > 0 && ((k_dim & 31) != 0 || lat_q.scales == nullptr))
        throw std::invalid_argument("mla_attend: quantized MLA requires k_dim % 32 == 0 and non-null scales");

    // Prefill path: tiled cuBLAS FP16 Tensor Core GEMMs with FP32 accumulation + online softmax.
    if (rows > split_max_rows && at == nullptr && blas != nullptr && tmp != nullptr) {
        const cublasHandle_t handle = (cublasHandle_t) blas;
        const size_t M_max = size_t(MLA_PREFILL_Q) * size_t(n_head);
        const size_t q16_f = align4((M_max * size_t(k_dim) + 1u) / 2u);
        const size_t s32_f = align4(M_max * size_t(MLA_PREFILL_K));
        const size_t p16_f = align4((M_max * size_t(MLA_PREFILL_K) + 1u) / 2u);
        const size_t pv32_f = align4(M_max * size_t(v_dim));
        const size_t vec_f = align4(M_max);

        half* q_f16 = reinterpret_cast<half*>(tmp);
        float* s_f32 = tmp + q16_f;
        half* p_f16 = reinterpret_cast<half*>(s_f32 + s32_f);
        float* pv_f32 = s_f32 + s32_f + p16_f;
        float* m_run = pv_f32 + pv32_f;
        float* l_run = m_run + vec_f;
        float* alpha = l_run + vec_f;
        half* kv_deq_f16 = reinterpret_cast<half*>(alpha + vec_f);

        const float one = 1.0f, zero = 0.0f;
        for (int q0 = 0; q0 < rows; q0 += MLA_PREFILL_Q) {
            const int qr = std::min(MLA_PREFILL_Q, rows - q0);
            const int M = qr * n_head;
            const int64_t pos0 = pos + q0;
            const int64_t n_keys = pos0 + qr;

            const size_t q_elems = size_t(M) * size_t(k_dim);
            mla_f32_to_f16_kernel<<<grid(q_elems, 256), 256, 0, cs(stream)>>>(
                q + size_t(q0) * size_t(n_head) * size_t(k_dim), q_f16, q_elems);
            ck("mla_f32_to_f16");

            float* out_chunk = out + size_t(q0) * size_t(n_head) * size_t(v_dim);
            for (int64_t k0 = 0; k0 < n_keys; k0 += MLA_PREFILL_K) {
                const int nk = (int) std::min<int64_t>(MLA_PREFILL_K, n_keys - k0);
                const bool is_first = (k0 == 0);
                const bool is_last = (k0 + nk >= n_keys);
                const void* kv_tile = nullptr;
                if (lat_fmt == 0) {
                    kv_tile = lat + size_t(k0) * size_t(k_dim);
                } else {
                    const size_t pairs = size_t(nk) * size_t(k_dim >> 1);
                    if (lat_fmt == 1) {
                        mla_dequant_tile_kernel<1><<<grid(pairs, 256), 256, 0, cs(stream)>>>(
                            lat_q.codes, lat_q.scales, kv_deq_f16, (long long) k0, nk, k_dim);
                    } else if (lat_fmt == 2) {
                        mla_dequant_tile_kernel<2><<<grid(pairs, 256), 256, 0, cs(stream)>>>(
                            lat_q.codes, lat_q.scales, kv_deq_f16, (long long) k0, nk, k_dim);
                    } else {
                        mla_dequant_tile_kernel<3><<<grid(pairs, 256), 256, 0, cs(stream)>>>(
                            lat_q.codes, lat_q.scales, kv_deq_f16, (long long) k0, nk, k_dim);
                    }
                    ck("mla_dequant_tile");
                    kv_tile = kv_deq_f16;
                }

                blas_ck(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nk, M, k_dim, &one,
                                     kv_tile, CUDA_R_16F, k_dim,
                                     q_f16, CUDA_R_16F, k_dim,
                                     &zero, s_f32, CUDA_R_32F, nk,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "mla_attend QK");

                mla_tile_softmax_kernel<<<M, MLA_PREFILL_K, 0, cs(stream)>>>(
                    s_f32, p_f16, m_run, l_run, alpha, nk, n_head, (long long) pos0, (long long) k0, scale, is_first);
                ck("mla_tile_softmax");

                blas_ck(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, v_dim, M, nk, &one,
                                     kv_tile, CUDA_R_16F, k_dim,
                                     p_f16, CUDA_R_16F, nk,
                                     &zero, pv_f32, CUDA_R_32F, v_dim,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "mla_attend PV");

                const size_t out_elems = size_t(M) * size_t(v_dim);
                mla_tile_accum_kernel<<<grid(out_elems, 256), 256, 0, cs(stream)>>>(
                    out_chunk, pv_f32, alpha, l_run, v_dim, M, is_first, is_last);
                ck("mla_tile_accum");
            }
        }
        return;
    }

    // Decode / speculative-window path: Tensor Core m16n8k16 on sm_80+ for standard MLA shapes (CUDA-graph safe via `at`).
    const int use_splits = (rows <= split_max_rows && splits > 1 && tmp != nullptr) ? splits : 1;
    float* dst = use_splits == 1 ? out : tmp;
    const bool use_tc = device_has_sm80() && ((n_head & 15) == 0) && ((k_dim & 15) == 0) && ((v_dim & 63) == 0) &&
                        k_dim <= 640 && v_dim <= 512;
    if (use_tc) {
        const int q_groups = rows * (n_head >> 4);
        // k_stride = multiple of 16 + 8 (8-half = 16-byte aligned for uint4, bank-conflict-free for strided PV loads).
        const int k_stride = ((k_dim + 15) & ~15) + 8;
        const size_t smem_bytes =
            2 * size_t(16) * size_t(k_stride) * sizeof(half) + 1024 * sizeof(float) + 256 * sizeof(half) + 64 * sizeof(float);
        launch_mla_decode_tc<8>(lat_fmt, dim3(use_splits, q_groups), smem_bytes, cs(stream),
                                q, lat, lat_q, (long long) pos, at, dst, use_splits, k_dim, v_dim, k_stride, n_head,
                                rows, scale);
    } else {
        const int q_blocks = (rows * n_head + MLA_DEC_WARPS - 1) / MLA_DEC_WARPS;
        const int k_stride = (k_dim + 7) & ~7;
        const size_t smem_bytes = size_t(MLA_DEC_BK) * size_t(k_stride) * sizeof(half);
        if (k_dim <= 640 && v_dim <= 512) {
            launch_mla_decode<10, 8>(lat_fmt, dim3(use_splits, q_blocks), MLA_DEC_WARPS * WARP, smem_bytes, cs(stream),
                                     q, lat, lat_q, (long long) pos, at, dst, use_splits, k_dim, v_dim, k_stride, n_head,
                                     rows, scale);
        } else {
            launch_mla_decode<16, 16>(lat_fmt, dim3(use_splits, q_blocks), MLA_DEC_WARPS * WARP, smem_bytes, cs(stream),
                                      q, lat, lat_q, (long long) pos, at, dst, use_splits, k_dim, v_dim, k_stride, n_head,
                                      rows, scale);
        }
    }
    ck("mla_attend");
    if (use_splits > 1) {
        mla_reduce_kernel<<<dim3(n_head, rows), MLA_THREADS, 0, cs(stream)>>>(tmp, out, use_splits, v_dim, n_head);
        ck("mla_reduce");
    }
}

void loop_store_state(const float* r, float* raw_stack, float* key_stack, int n_core, int core_idx, int n_embd,
                      int rows, float eps, void* stream) {
    if (rows <= 0) return;
    loop_store_state_kernel<<<rows, 256, 0, cs(stream)>>>(r, raw_stack, key_stack, n_core, core_idx, n_embd, eps);
    ck("loop_store_state");
}

void loop_mix(const float* key_stack, const float* raw_stack, const float* msg_query, float* m_attn, float* m_ffn,
              int n_core, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    if (n_core <= 0 || n_core > LOOP_MAX_CORE)
        throw std::invalid_argument("loop_mix: n_core out of range (1..128)");
    loop_mix_kernel<<<dim3(2, rows), 256, 0, cs(stream)>>>(
        key_stack, raw_stack, msg_query, m_attn, m_ffn, n_core, n_embd);
    ck("loop_mix");
}

void loop_cat_rms_norm(const float* cur, const float* msg, float* cat_out, int n_embd, int rows, float eps,
                       void* stream) {
    if (rows <= 0) return;
    loop_cat_rms_norm_kernel<<<dim3(2, rows), 256, 0, cs(stream)>>>(cur, msg, cat_out, n_embd, eps);
    ck("loop_cat_rms_norm");
}

void loop_gate_apply(const float* cur, const float* msg, const float* forget, const float* gain, float* out,
                     size_t n, void* stream) {
    if (!n) return;
    loop_gate_apply_kernel<<<grid(n, 256), 256, 0, cs(stream)>>>(cur, msg, forget, gain, out, n);
    ck("loop_gate_apply");
}

void bailing_route_grouped(const float* logits, int n_expert, int n_used, int n_groups, int n_group_used, int rows,
                           int gate, const float* bias, bool norm, float w_scale, int32_t* ids, float* w,
                           void* stream) {
    if (rows <= 0) return;
    if (n_expert <= 0 || n_expert > ROUTE_MAX_EXP || n_groups <= 0 || n_groups > ROUTE_MAX_GRP ||
        n_expert % n_groups != 0 || n_group_used <= 0 || n_group_used > n_groups || n_used <= 0 || n_used > n_expert)
        throw std::invalid_argument("bailing_route_grouped: unsupported expert/group dimensions");
    bailing_route_grouped_kernel<<<rows, WARP, 0, cs(stream)>>>(
        logits, n_expert, n_used, n_groups, n_group_used, gate, bias, norm, w_scale, ids, w);
    ck("bailing_route_grouped");
}

void dflash_scatter_aux(const float* src, float* dst, int n_embd, int n_taps, int tap_idx, int rows, void* stream) {
    const size_t total = size_t(rows) * size_t(n_embd);
    if (!total) return;
    dflash_scatter_aux_kernel<<<grid(total, 256), 256, 0, cs(stream)>>>(src, dst, n_embd, n_taps, tap_idx, rows);
    ck("dflash_scatter_aux");
}

}  // namespace strata::poly
