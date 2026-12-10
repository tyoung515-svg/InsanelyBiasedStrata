// src/poly/qwen4_fused.cu - Fused CUDA decode & QSA indexer kernels for Qwen4 (qwen4exp / qwen4exp_loop).
//
// Ported from PolyStrata (eb5ff835a, 316008cc7, 0e9f8b600) for InsanelyBiasedRusty_Strata.
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_fused.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }
inline int grid_div(size_t n, int per) { return static_cast<int>((n + static_cast<size_t>(per) - 1) / static_cast<size_t>(per)); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return static_cast<int>(static_cast<uint32_t>(x16[2 * i32 + 0]) | (static_cast<uint32_t>(x16[2 * i32 + 1]) << 16));
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = static_cast<uint32_t>(x) ^ 0x20202020u;
    return static_cast<int>(u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq,
                  int n_embd, int hc, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = (static_cast<size_t>(t) * hc + c) * n_embd;
    const size_t w_off = static_cast<size_t>(c) * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn + row_off;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[static_cast<size_t>(t) * hc + c] / float(hc));
        bo = block_out + static_cast<size_t>(t) * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + (static_cast<size_t>(t) * hc + c) * (n_embd >> 5);
        }
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * __ldg(wn + i);
            xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
        }
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + (static_cast<size_t>(t) * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[static_cast<size_t>(t) * hc + c] / float(hc));
    float* r_row = r + (static_cast<size_t>(t) * hc + c) * n_embd;
    const float* bo = block_out + static_cast<size_t>(t) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + static_cast<size_t>(t) * (hc_lr + hc)) : (lo + static_cast<size_t>(t) * hc_lr);
    float* dst = lo + static_cast<size_t>(t) * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + static_cast<size_t>(t) * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[static_cast<size_t>(t) * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = static_cast<size_t>(t) * H * n_embd;
    float* out = mixed + static_cast<size_t>(t) * n_embd;
    QB* q_out = QUANT ? (mixed_xq + static_cast<size_t>(t) * (n_embd >> 5)) : nullptr;

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + static_cast<size_t>(c) * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + static_cast<size_t>(c) * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. Fused GDN Decode Kernels ----

__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            float* snap_past, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + static_cast<size_t>(t) * static_cast<size_t>(2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = static_cast<size_t>(conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + static_cast<size_t>(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[static_cast<size_t>(t) * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + static_cast<size_t>(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[static_cast<size_t>(t) * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        float* snap, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = static_cast<size_t>(dim) * k_heads;
    const size_t d_inner = static_cast<size_t>(dim) * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = (static_cast<size_t>(h) * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + static_cast<size_t>(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[static_cast<size_t>(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + static_cast<size_t>(hk) * dim + lane + k * WARP];
        }
        v = x[2 * keys + static_cast<size_t>(h) * dim + j];
        dc = decay[static_cast<size_t>(row) * n_head + h];
        sh = share[static_cast<size_t>(row) * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (m) __stcs(m + i, nv);
#else
            if (m) m[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[static_cast<size_t>(row) * d_inner + static_cast<size_t>(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = static_cast<size_t>(conv_dim + d_inner);

    const size_t at = static_cast<size_t>(bh) * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[static_cast<size_t>(t) * qg_stride + static_cast<size_t>(conv_dim) + static_cast<size_t>(h) * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + static_cast<size_t>(t) * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

// ---- 3. Fused SwiGLU Clamp Q8_1, GR Down/Up GEMV, MoE Combine GR Write, Mul Sigmoid Q8_1 ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = static_cast<size_t>(blockIdx.y) * static_cast<size_t>(n) + static_cast<size_t>(i);
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(n >> 5), i, h);
}

template <int MAX_T, bool QUANT>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    __shared__ float part[3][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
                v += part[0][t][lane];
                v += part[1][t][lane];
                v += part[2][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[static_cast<size_t>(tid) * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[static_cast<size_t>(tid) * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(lo + static_cast<size_t>(t) * hc_lr + g0 + lane);
            q8_put(lo_xq + static_cast<size_t>(t) * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const Q80B* wrow = w + static_cast<size_t>(r) * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int n_pairs = nb << 2;
    for (int p = tid; p < n_pairs; p += 128) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        const Q80B* wb = wrow + b;
        const int v0 = load_int_b2(wb->qs, iqs);
        const int v1 = load_int_b2(wb->qs, iqs + 1);
        const float dw = __half2float(wb->d);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + static_cast<size_t>(t) * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + static_cast<size_t>(r) * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + static_cast<size_t>(t) * nb_q8 + b0;
                const QB* xb1 = xn_xq + static_cast<size_t>(t) * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + static_cast<size_t>(r) * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + static_cast<size_t>(t) * hc_dim + static_cast<size_t>(j) * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + static_cast<size_t>(t) * n_embd + g0 + lane);
            q8_put(mixed_xq + static_cast<size_t>(t) * (n_embd >> 5), g0 + lane, y);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + static_cast<size_t>(t) * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = static_cast<size_t>(c) * n_embd + static_cast<size_t>(d);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[(static_cast<size_t>(lane) * hc + c) * n_embd + static_cast<size_t>(d)];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[static_cast<size_t>(lane) * n_embd + static_cast<size_t>(d)] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + static_cast<size_t>(t) * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + (static_cast<size_t>(c) * n_embd + static_cast<size_t>(d)) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[(static_cast<size_t>(lane) * hc + c) * n_embd + static_cast<size_t>(d)];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[static_cast<size_t>(lane) * n_embd + static_cast<size_t>(d)] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + (static_cast<size_t>(c) * n_embd + static_cast<size_t>(d)) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[(static_cast<size_t>(lane) * hc + c) * n_embd + static_cast<size_t>(d)];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[static_cast<size_t>(lane) * n_embd + static_cast<size_t>(d)] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r, const float* fo, const float* sg, const float* d,
                               const float* w, const float* __restrict__ down_scale,
                               const int32_t* ids, const float* inject, float* tap_out,
                               int64_t tap_stride, int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = static_cast<size_t>(t) * static_cast<size_t>(n_used);

    float fo_i = fo[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(i)] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * static_cast<size_t>(n_embd) + static_cast<size_t>(i)];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)] / float(hc));
        float* rp = r + (static_cast<size_t>(t) * static_cast<size_t>(hc) + static_cast<size_t>(c)) * static_cast<size_t>(n_embd) + static_cast<size_t>(i);
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[static_cast<size_t>(t) * static_cast<size_t>(tap_stride) + static_cast<size_t>(i)] = tap_s / float(hc);
    }
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = static_cast<size_t>(t) * static_cast<size_t>(d_inner) + static_cast<size_t>(idx);
    const size_t g_i = (static_cast<size_t>(t) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * static_cast<size_t>(2 * head_dim) + static_cast<size_t>(head_dim) + static_cast<size_t>(d);
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + static_cast<size_t>(t) * static_cast<size_t>(d_inner >> 5), idx, y);
}

// ---- 4. Tiled QSA Indexer Scoring & Coalesced 4-Pass Radix Top-K ----

__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[static_cast<size_t>(t) * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + static_cast<size_t>(b) * idx_dim;
    const float* qt = idx_q + static_cast<size_t>(t) * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + static_cast<size_t>(h) * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[static_cast<size_t>(t) * score_stride + b] = total * inv_sqrt_d;
}

constexpr int kScT = 32, kScB = 64;
__device__ __forceinline__ int sc_swz(int r, int l) { return ((l ^ r) & 31) * 4; }

__global__ void __launch_bounds__(256)
q4_qsa_score_tiled_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                          float* __restrict__ score, int score_stride, int max_blocks, int rows, int idx_heads,
                          int idx_dim, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ __align__(16) float sk[kScB][128];
    __shared__ __align__(16) float sq[kScT][128];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int b0 = blockIdx.x * kScB, t0 = blockIdx.y * kScT;
    const long long p0 = at ? at[0] : pos;
    const long long nv_last = (p0 + min(t0 + kScT, rows)) / idx_block;
    for (int i = tid; i < kScB * 32; i += 256) {
        const int r = i >> 5, l = i & 31;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (b0 + r < max_blocks && b0 + r < nv_last)
            v = *reinterpret_cast<const float4*>(idx_pool + static_cast<size_t>(b0 + r) * 128 + l * 4);
        *reinterpret_cast<float4*>(&sk[r][sc_swz(r, l)]) = v;
    }
    float total[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[a][c] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        __syncthreads();
        for (int i = tid; i < kScT * 32; i += 256) {
            const int r = i >> 5, l = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < rows)
                v = *reinterpret_cast<const float4*>(idx_q + (static_cast<size_t>(t0 + r) * idx_heads + h) * 128 + l * 4);
            *reinterpret_cast<float4*>(&sq[r][sc_swz(r, l)]) = v;
        }
        __syncthreads();
        float st[2][4][5];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int l = ((j & 1) << 4) | ((j & 2) << 2) | (j & 4) | ((j & 8) >> 2) | ((j & 16) >> 4);
            float4 qv[2], kv[4];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const int r = ty + 16 * a;
                qv[a] = *reinterpret_cast<const float4*>(&sq[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int r = tx + 16 * c;
                kv[c] = *reinterpret_cast<const float4*>(&sk[r][sc_swz(r, l)]);
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 k4 = kv[c], q4 = qv[a];
                    float v = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    int lvl = 0;
#pragma unroll
                    for (; lvl < 5 && ((j >> lvl) & 1); ++lvl) v = st[a][c][lvl] + v;
                    if (lvl < 5) st[a][c][lvl] = v;
                    else total[a][c] += (v > 0.0f ? v : 0.0f);
                }
        }
    }
    const float inv_sqrt_d = rsqrtf(float(idx_dim));
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int t = t0 + ty + 16 * a;
        if (t >= rows) continue;
        const long long nv = (p0 + t + 1) / idx_block;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int b = b0 + tx + 16 * c;
            if (b >= max_blocks) continue;
            score[static_cast<size_t>(t) * score_stride + b] = b >= nv ? -INFINITY : total[a][c] * inv_sqrt_d;
        }
    }
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(256)
q4_qsa_topk_coal_kernel(const float* __restrict__ score, int score_stride,
                        int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                        int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_digit, s_above;
    __shared__ int s_wg[8], s_we[8];

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + static_cast<size_t>(qi) * sel_cap;

    if (nv <= top_blocks) {
        if (sel_count && tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + static_cast<size_t>(qi) * score_stride;
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = tid; b < nv; b += 256) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    const unsigned lt = (1u << lane) - 1u;
    int eq_seen = 0, written = 0;
    for (int base = 0; base < nv; base += 256) {
        const int b = base + tid;
        const uint32_t k = b < nv ? order_key(sc[b]) : 0u;
        const bool g = b < nv && k > thr;
        const bool e = b < nv && k == thr;
        const unsigned me = __ballot_sync(0xffffffffu, e);
        if (lane == 0) s_we[warp] = __popc(me);
        __syncthreads();
        int e_before = eq_seen, e_round = 0;
        for (int w = 0; w < 8; ++w) {
            e_before += w < warp ? s_we[w] : 0;
            e_round += s_we[w];
        }
        const bool sel = g || (e && e_before + __popc(me & lt) < eq_budget);
        const unsigned ms = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wg[warp] = __popc(ms);
        __syncthreads();
        int s_before = written, s_round = 0;
        for (int w = 0; w < 8; ++w) {
            s_before += w < warp ? s_wg[w] : 0;
            s_round += s_wg[w];
        }
        if (sel) {
            int wpos = (s_before + __popc(ms & lt)) * idx_block;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
        eq_seen += e_round;
        written += s_round;
        __syncthreads();
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (sel_count && tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

template <bool IS_Q8>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (IS_Q8) {
        const size_t cs = static_cast<size_t>(n_kv) * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + static_cast<size_t>(kvh) * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + static_cast<size_t>(kvh) * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else {
        const uint16_t* kp = keys + row * static_cast<size_t>(n_kv * dim) + static_cast<size_t>(kvh) * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <bool IS_Q8>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (IS_Q8) {
        const size_t cs = static_cast<size_t>(n_kv) * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + static_cast<size_t>(kvh) * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + static_cast<size_t>(kvh) * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * static_cast<size_t>(n_kv * dim) + static_cast<size_t>(kvh) * dim + d]));
    }
}

template <bool IS_Q8, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + static_cast<size_t>(tid) * n_chunks] = -FLT_MAX;
            part_l[ml_base + static_cast<size_t>(tid) * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[static_cast<size_t>(qi) * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    for (int c = warp; c < n_here; c += 8) {
        const size_t row = static_cast<size_t>(scell[c]);
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + static_cast<size_t>(h) * n_chunks] = m;
            part_l[ml_base + static_cast<size_t>(h) * n_chunks] = l;
        }
    }
    __syncthreads();

    if constexpr (IS_Q8) {
        if (dim == 256 && G == 8 && G_MAX >= 8) {
            const int cg = tid >> 6;
            const int dq = tid & 63;
            const int d0 = dq * 4;
            const size_t v_cs = static_cast<size_t>(n_kv) * 256;
            const size_t v_ss = v_cs >> 5;
            const size_t v_h_off = static_cast<size_t>(kvh) * 256 + d0;
            const size_t s_h_off = static_cast<size_t>(kvh) * 8 + (dq >> 3);
            float acc4[8][4];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                acc4[h][0] = 0.0f;
                acc4[h][1] = 0.0f;
                acc4[h][2] = 0.0f;
                acc4[h][3] = 0.0f;
            }
            for (int c = cg; c < n_here; c += 4) {
                const size_t row = static_cast<size_t>(scell[c]);
                const int32_t raw4 = *reinterpret_cast<const int32_t*>(vq8.codes + row * v_cs + v_h_off);
                const float sc = __half2float(__ushort_as_half(vq8.scales[row * v_ss + s_h_off]));
                const float v0 = float(static_cast<int8_t>(raw4)) * sc;
                const float v1 = float(static_cast<int8_t>(raw4 >> 8)) * sc;
                const float v2 = float(static_cast<int8_t>(raw4 >> 16)) * sc;
                const float v3 = float(static_cast<int8_t>(raw4 >> 24)) * sc;
                const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                acc4[0][0] = fmaf(wa.x, v0, acc4[0][0]); acc4[0][1] = fmaf(wa.x, v1, acc4[0][1]);
                acc4[0][2] = fmaf(wa.x, v2, acc4[0][2]); acc4[0][3] = fmaf(wa.x, v3, acc4[0][3]);
                acc4[1][0] = fmaf(wa.y, v0, acc4[1][0]); acc4[1][1] = fmaf(wa.y, v1, acc4[1][1]);
                acc4[1][2] = fmaf(wa.y, v2, acc4[1][2]); acc4[1][3] = fmaf(wa.y, v3, acc4[1][3]);
                acc4[2][0] = fmaf(wa.z, v0, acc4[2][0]); acc4[2][1] = fmaf(wa.z, v1, acc4[2][1]);
                acc4[2][2] = fmaf(wa.z, v2, acc4[2][2]); acc4[2][3] = fmaf(wa.z, v3, acc4[2][3]);
                acc4[3][0] = fmaf(wa.w, v0, acc4[3][0]); acc4[3][1] = fmaf(wa.w, v1, acc4[3][1]);
                acc4[3][2] = fmaf(wa.w, v2, acc4[3][2]); acc4[3][3] = fmaf(wa.w, v3, acc4[3][3]);
                acc4[4][0] = fmaf(wb.x, v0, acc4[4][0]); acc4[4][1] = fmaf(wb.x, v1, acc4[4][1]);
                acc4[4][2] = fmaf(wb.x, v2, acc4[4][2]); acc4[4][3] = fmaf(wb.x, v3, acc4[4][3]);
                acc4[5][0] = fmaf(wb.y, v0, acc4[5][0]); acc4[5][1] = fmaf(wb.y, v1, acc4[5][1]);
                acc4[5][2] = fmaf(wb.y, v2, acc4[5][2]); acc4[5][3] = fmaf(wb.y, v3, acc4[5][3]);
                acc4[6][0] = fmaf(wb.z, v0, acc4[6][0]); acc4[6][1] = fmaf(wb.z, v1, acc4[6][1]);
                acc4[6][2] = fmaf(wb.z, v2, acc4[6][2]); acc4[6][3] = fmaf(wb.z, v3, acc4[6][3]);
                acc4[7][0] = fmaf(wb.w, v0, acc4[7][0]); acc4[7][1] = fmaf(wb.w, v1, acc4[7][1]);
                acc4[7][2] = fmaf(wb.w, v2, acc4[7][2]); acc4[7][3] = fmaf(wb.w, v3, acc4[7][3]);
            }
            for (int h = 0; h < 8; ++h) {
                *reinterpret_cast<float4*>(&sq[cg][d0]) = make_float4(acc4[h][0], acc4[h][1], acc4[h][2], acc4[h][3]);
                __syncthreads();
                const size_t slot = (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * 8 + h) * n_chunks + chunk;
                part_acc[slot * 256 + tid] = sq[0][tid] + sq[1][tid] + sq[2][tid] + sq[3][tid];
                __syncthreads();
            }
            return;
        }
    }

    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<IS_Q8>(vals, vq8, static_cast<size_t>(scell[c]), kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = (static_cast<size_t>(qi) * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[(static_cast<size_t>(qi) * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

template <bool IS_Q8, int G_MAX, bool G8 = false, bool VEC_V = false>
__global__ void __launch_bounds__(256, 2)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    static_assert(!G8 || G_MAX == 8, "G8 is the eight-head instance");
    static_assert(!VEC_V || (IS_Q8 && G8), "VEC_V requires Q8 and G8");
    constexpr bool g8 = G8;
    float acc[VEC_V ? 1 : G_MAX];
    if constexpr (!VEC_V) {
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
    }
    float acc4[VEC_V ? 8 : 1][4];
    if constexpr (VEC_V) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            acc4[h][0] = 0.0f;
            acc4[h][1] = 0.0f;
            acc4[h][2] = 0.0f;
            acc4[h][3] = 0.0f;
        }
    }
    float qr[(g8 && !VEC_V) ? 8 : 1][8];
    if constexpr (g8 && !VEC_V) {
        const int d0 = lane * 8;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 8; ++j) qr[h][j] = (d0 < dim) ? sq[h][d0 + j] : 0.0f;
        }
    }

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[static_cast<size_t>(qi) * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        if constexpr (g8) {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = static_cast<size_t>(scell[c]);
                float dot[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) dot[h] = 0.0f;
                const int d0 = lane * 8;
                if (d0 < dim) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        if constexpr (VEC_V) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                            dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        } else {
                            dot[h] += k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
                        }
                    }
                }
                const bool b16 = (lane & 16) != 0;
                float r4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = b16 ? dot[j + 4] : dot[j];
                    const float send = b16 ? dot[j] : dot[j + 4];
                    r4[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16, WARP);
                }
                const bool b8 = (lane & 8) != 0;
                float r2[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = b8 ? r4[j + 2] : r4[j];
                    const float send = b8 ? r4[j] : r4[j + 2];
                    r2[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8, WARP);
                }
                const bool b4 = (lane & 4) != 0;
                float t = (b4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, b4 ? r2[0] : r2[1], 4, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 2, WARP);
                t += __shfl_xor_sync(0xffffffffu, t, 1, WARP);
                if ((lane & 3) == 0) sp[(b4 ? 1 : 0) + (b8 ? 2 : 0) + (b16 ? 4 : 0)][c] = t * scale;
            }
        } else {
            for (int c = warp; c < n_here; c += 8) {
                const size_t row = static_cast<size_t>(scell[c]);
                float dot[G_MAX];
#pragma unroll
                for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
                for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                    float k8[8];
                    load_k8<IS_Q8>(keys, kq8, row, kvh, n_kv, dim, d0, k8);
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                        dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
                }
                for (int h = 0; h < G; ++h) {
                    const float s = warp_sum(dot[h]);
                    if (lane == 0) sp[h][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            __syncwarp();
            if (lane < n_here) sp[h][lane] = w0, spt[lane][h] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1, spt[lane + 32][h] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if constexpr (VEC_V) {
            const int cg = tid >> 6;
            const int dq = tid & 63;
            const int d0 = dq * 4;
            const size_t v_cs = static_cast<size_t>(n_kv) * 256;
            const size_t v_ss = v_cs >> 5;
            const size_t v_h_off = static_cast<size_t>(kvh) * 256 + d0;
            const size_t s_h_off = static_cast<size_t>(kvh) * 8 + (dq >> 3);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float a = s_alpha[h];
                acc4[h][0] *= a;
                acc4[h][1] *= a;
                acc4[h][2] *= a;
                acc4[h][3] *= a;
            }
            for (int c = cg; c < n_here; c += 4) {
                const size_t row = static_cast<size_t>(scell[c]);
                const int32_t raw4 = *reinterpret_cast<const int32_t*>(vq8.codes + row * v_cs + v_h_off);
                const float sc = __half2float(__ushort_as_half(vq8.scales[row * v_ss + s_h_off]));
                const float v0 = float(static_cast<int8_t>(raw4)) * sc;
                const float v1 = float(static_cast<int8_t>(raw4 >> 8)) * sc;
                const float v2 = float(static_cast<int8_t>(raw4 >> 16)) * sc;
                const float v3 = float(static_cast<int8_t>(raw4 >> 24)) * sc;
                const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                acc4[0][0] = fmaf(wa.x, v0, acc4[0][0]); acc4[0][1] = fmaf(wa.x, v1, acc4[0][1]);
                acc4[0][2] = fmaf(wa.x, v2, acc4[0][2]); acc4[0][3] = fmaf(wa.x, v3, acc4[0][3]);
                acc4[1][0] = fmaf(wa.y, v0, acc4[1][0]); acc4[1][1] = fmaf(wa.y, v1, acc4[1][1]);
                acc4[1][2] = fmaf(wa.y, v2, acc4[1][2]); acc4[1][3] = fmaf(wa.y, v3, acc4[1][3]);
                acc4[2][0] = fmaf(wa.z, v0, acc4[2][0]); acc4[2][1] = fmaf(wa.z, v1, acc4[2][1]);
                acc4[2][2] = fmaf(wa.z, v2, acc4[2][2]); acc4[2][3] = fmaf(wa.z, v3, acc4[2][3]);
                acc4[3][0] = fmaf(wa.w, v0, acc4[3][0]); acc4[3][1] = fmaf(wa.w, v1, acc4[3][1]);
                acc4[3][2] = fmaf(wa.w, v2, acc4[3][2]); acc4[3][3] = fmaf(wa.w, v3, acc4[3][3]);
                acc4[4][0] = fmaf(wb.x, v0, acc4[4][0]); acc4[4][1] = fmaf(wb.x, v1, acc4[4][1]);
                acc4[4][2] = fmaf(wb.x, v2, acc4[4][2]); acc4[4][3] = fmaf(wb.x, v3, acc4[4][3]);
                acc4[5][0] = fmaf(wb.y, v0, acc4[5][0]); acc4[5][1] = fmaf(wb.y, v1, acc4[5][1]);
                acc4[5][2] = fmaf(wb.y, v2, acc4[5][2]); acc4[5][3] = fmaf(wb.y, v3, acc4[5][3]);
                acc4[6][0] = fmaf(wb.z, v0, acc4[6][0]); acc4[6][1] = fmaf(wb.z, v1, acc4[6][1]);
                acc4[6][2] = fmaf(wb.z, v2, acc4[6][2]); acc4[6][3] = fmaf(wb.z, v3, acc4[6][3]);
                acc4[7][0] = fmaf(wb.w, v0, acc4[7][0]); acc4[7][1] = fmaf(wb.w, v1, acc4[7][1]);
                acc4[7][2] = fmaf(wb.w, v2, acc4[7][2]); acc4[7][3] = fmaf(wb.w, v3, acc4[7][3]);
            }
        } else if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            if constexpr (g8) {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, static_cast<size_t>(scell[c]), kvh, n_kv, dim, tid);
                    const float4 wa = *reinterpret_cast<const float4*>(&spt[c][0]);
                    const float4 wb = *reinterpret_cast<const float4*>(&spt[c][4]);
                    acc[0] = fmaf(wa.x, v, acc[0]);
                    acc[1] = fmaf(wa.y, v, acc[1]);
                    acc[2] = fmaf(wa.z, v, acc[2]);
                    acc[3] = fmaf(wa.w, v, acc[3]);
                    acc[4] = fmaf(wb.x, v, acc[4]);
                    acc[5] = fmaf(wb.y, v, acc[5]);
                    acc[6] = fmaf(wb.z, v, acc[6]);
                    acc[7] = fmaf(wb.w, v, acc[7]);
                }
            } else {
                for (int c = 0; c < n_here; ++c) {
                    const float v = load_v1<IS_Q8>(vals, vq8, static_cast<size_t>(scell[c]), kvh, n_kv, dim, tid);
                    for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (VEC_V) {
        const int cg = tid >> 6;
        const int dq = tid & 63;
        const int d0 = dq * 4;
        float* o_base = out + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * 8) * 256;
        for (int h = 0; h < 8; ++h) {
            *reinterpret_cast<float4*>(&sq[cg][d0]) = make_float4(acc4[h][0], acc4[h][1], acc4[h][2], acc4[h][3]);
            __syncthreads();
            const float l = s_l[h];
            const float sum = sq[0][tid] + sq[1][tid] + sq[2][tid] + sq[3][tid];
            o_base[static_cast<size_t>(h) * 256 + tid] = (l > 0.0f) ? (sum / l) : 0.0f;
            __syncthreads();
        }
    } else if (tid < dim) {
        float* o_base = out + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[static_cast<size_t>(h) * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

template <int MAX_T>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const Q80B*>(w), static_cast<const QB*>(xn_xq), lo, static_cast<QB*>(lo_xq), inject,
                   q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const Q80B*>(w), static_cast<const QB*>(xn_xq), lo, static_cast<QB*>(nullptr), inject,
                   static_cast<unsigned*>(nullptr), hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const Q6KB*>(w), static_cast<const QB*>(xn_xq), lo, static_cast<QB*>(lo_xq), inject,
                   q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const Q6KB*>(w), static_cast<const QB*>(xn_xq), lo, static_cast<QB*>(nullptr), inject,
                   static_cast<unsigned*>(nullptr), hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const uint16_t*>(w), xn_f32, lo, static_cast<QB*>(lo_xq), inject, q8_cnt, hc_dim, hc_lr,
                   hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   static_cast<const uint16_t*>(w), xn_f32, lo, static_cast<QB*>(nullptr), inject,
                   static_cast<unsigned*>(nullptr), hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const Q6KB*>(w_up), static_cast<const QB*>(lo_xq), xn, mixed, static_cast<QB*>(mixed_xq),
                   q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const Q6KB*>(w_up), static_cast<const QB*>(lo_xq), xn, mixed, static_cast<QB*>(nullptr),
                   static_cast<unsigned*>(nullptr), n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                     unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const Q80B*>(w_up), static_cast<const QB*>(lo_xq), xn, mixed, static_cast<QB*>(mixed_xq),
                   q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const Q80B*>(w_up), static_cast<const QB*>(lo_xq), xn, mixed, static_cast<QB*>(nullptr),
                   static_cast<unsigned*>(nullptr), n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const uint16_t*>(w_up), lo_f32, xn, mixed, static_cast<QB*>(mixed_xq), q8_cnt, n_embd,
                   hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   static_cast<const uint16_t*>(w_up), lo_f32, xn, mixed, static_cast<QB*>(nullptr),
                   static_cast<unsigned*>(nullptr), n_embd, hc, hc_lr, rows);
}

}  // namespace

// ---- Host Launch Wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), w_norm,
                   xn, static_cast<QB*>(xq), n_embd, hc, eps);
    } else {
        launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), static_cast<const float*>(nullptr), static_cast<const float*>(nullptr), w_norm,
                   xn, static_cast<QB*>(nullptr), n_embd, hc, eps);
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, static_cast<QB*>(xq), n_embd, hc, eps);
    } else {
        launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, static_cast<QB*>(nullptr), n_embd, hc, eps);
    }
    launched("q4_gr_write_norm_quant");
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, static_cast<QB*>(lo_xq), inject, hc_lr, hc);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, static_cast<QB*>(lo_xq), nullptr, hc_lr, hc);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc);
    launched("q4_gr_silu_quant");
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, static_cast<QB*>(mixed_xq), n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, static_cast<QB*>(mixed_xq), n_embd, hc);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    if (lo_xq != nullptr && (q8_cnt == nullptr || lo_xq == xn_xq)) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;

    if (w_type == kTypeQ8_0_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
        if (rows == 1) launch_gr_down_q8<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q8<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q8<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q8<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q8");
        return true;
    }
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || (((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(xn_f32)) & 15u) != 0))
            return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, lo_xq, inject, q8_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_bf16");
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || q8_cnt == nullptr)) return false;
    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (!lo_xq || (hc_lr % 256) != 0) return false;
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || ((reinterpret_cast<uintptr_t>(w_up) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past, float* snap_state,
                         size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (s_dim != 128) throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, static_cast<QB*>(out_xq), s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, static_cast<QB*>(nullptr), s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, static_cast<QB*>(q8), n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, static_cast<float*>(nullptr), int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, static_cast<QB*>(q8), head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    if (idx_dim == 128 && rows >= 16) {
        const dim3 tiles(grid_div(max_blocks, kScB), grid_div(rows, kScT));
        q4_qsa_score_tiled_kernel<<<tiles, 256, 0, cs(stream)>>>(
            idx_q, idx_pool, score, score_stride, max_blocks, rows, idx_heads, idx_dim, idx_block,
            static_cast<long long>(pos), at);
        launched("q4_qsa_score");
        return;
    }
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block,
        static_cast<long long>(pos), at);
    launched("q4_qsa_score");
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    q4_qsa_topk_coal_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, static_cast<long long>(pos), at);
    launched("q4_qsa_topk");
}

size_t q4_qsa_attend_part_floats(int max_rows, int n_head, int sel_cap, int dim) {
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    return static_cast<size_t>(max_rows) * static_cast<size_t>(n_head) * static_cast<size_t>(n_chunks) *
           static_cast<size_t>(dim + 2);
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = static_cast<size_t>(rows) * n_head * n_chunks * dim;
    const size_t ml_floats = static_cast<size_t>(rows) * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (G == 8) {
            if (is_q8 && dim == 256)
                q4_qsa_attend_batch_kernel<true, 8, true, true><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else if (is_q8)
                q4_qsa_attend_batch_kernel<true, 8, true, false><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 8, true, false><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<true, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<true, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<false, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<false, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

}  // namespace strata::poly
