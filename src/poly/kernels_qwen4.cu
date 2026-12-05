// src/poly/kernels_qwen4.cu - CUDA kernels for Qwen4Exp (qwen4exp / qwen4exp_loop):
// low-rank 4-stream hyper-connections, Engram PLE gated dilated conv1d, QSA sparse indexer + sparse GQA,
// and 4-stream cross-pass loop summary.
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;
constexpr int kPleMaxHist = 24;

inline cudaStream_t cs(void* stream) { return static_cast<cudaStream_t>(stream); }
inline int grid_n(size_t n, int block) { return static_cast<int>((n + size_t(block) - 1) / size_t(block)); }

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = kWarp / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & (kWarp - 1);
    const int wid = threadIdx.x / kWarp;
    const int warps = (blockDim.x + kWarp - 1) / kWarp;
    v = warp_sum(v);
    if (lane == 0) part[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = lane < warps ? part[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) part[0] = total;
    }
    __syncthreads();
    return part[0];
}

// Grouped RMSNorm: one block per (token, stream). x, y: [rows, hc, n_embd]; w: [hc, n_embd].
__global__ void qwen4_grouped_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                              float* __restrict__ y, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const size_t blk = blockIdx.x;
    const int s = static_cast<int>(blk % size_t(hc));
    const float* xr = x + blk * size_t(n_embd);
    const float* wr = w + size_t(s) * size_t(n_embd);
    float* yr = y + blk * size_t(n_embd);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, part) / float(n_embd) + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) yr[i] = xr[i] * inv * wr[i];
}

// Scales [hc_lr | hc] (or [hc_lr]) by 1/hc, applies SiLU to lo, copies scaled inject.
__global__ void qwen4_hc_scale_silu_split_kernel(const float* __restrict__ src, float* __restrict__ lo,
                                                 float* __restrict__ inject, int hc_lr, int hc, int rows) {
    const int stride = hc_lr + (inject ? hc : 0);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * size_t(stride);
    if (idx >= total) return;
    const size_t t = idx / size_t(stride);
    const int c = static_cast<int>(idx % size_t(stride));
    const float v = src[idx] * (1.0f / float(hc));
    if (c < hc_lr) {
        lo[t * size_t(hc_lr) + size_t(c)] = v * sigmoidf(v);
    } else if (inject) {
        inject[t * size_t(hc) + size_t(c - hc_lr)] = v;
    }
}

// Low-rank HC collapse: mixed[t, i] = (1/hc) * sum_s xn[t, s, i] * sigmoid(gate[t, s, i]).
__global__ void qwen4_hc_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                                    float* __restrict__ mixed, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t t = blockIdx.y;
    const size_t base = t * size_t(hc) * size_t(n_embd) + size_t(i);
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t off = base + size_t(s) * size_t(n_embd);
        acc += xn[off] * sigmoidf(gate[off]);
    }
    mixed[t * size_t(n_embd) + size_t(i)] = acc * (1.0f / float(hc));
}

// Low-rank HC residual scatter: r[t, s, i] += (2 * sigmoid(inject[t, s])) * block_out[t, i].
__global__ void qwen4_hc_combine_kernel(float* __restrict__ r, const float* __restrict__ block_out,
                                        const float* __restrict__ inject, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t t = blockIdx.y;
    const float bo = block_out[t * size_t(n_embd) + size_t(i)];
    const size_t base = t * size_t(hc) * size_t(n_embd) + size_t(i);
    const float* inj = inject + t * size_t(hc);
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * sigmoidf(inj[s]);
        r[base + size_t(s) * size_t(n_embd)] += bo * w;
    }
}

// Splits [rows, na + nb] -> a [rows, na], b [rows, nb].
__global__ void qwen4_split_2_kernel(const float* __restrict__ src, float* __restrict__ a, float* __restrict__ b,
                                     int na, int nb, int rows) {
    const int stride = na + nb;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * size_t(stride);
    if (idx >= total) return;
    const size_t t = idx / size_t(stride);
    const int c = static_cast<int>(idx % size_t(stride));
    if (c < na) a[t * size_t(na) + size_t(c)] = src[idx];
    else b[t * size_t(nb) + size_t(c - na)] = src[idx];
}

// PLE per-stream signed-sqrt sigmoid gate applied to broadcast value:
// One block per (token, stream).
__global__ void qwen4_ple_gate_value_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                            const float* __restrict__ value, float* __restrict__ gated,
                                            int n_embd, int hc) {
    __shared__ float part[8];
    const size_t blk = blockIdx.x;
    const size_t t = blk / size_t(hc);
    const float* kr = key + blk * size_t(n_embd);
    const float* qr = query + blk * size_t(n_embd);
    const float* vr = value + t * size_t(n_embd);
    float* gr = gated + blk * size_t(n_embd);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dot += kr[i] * qr[i];
    const float s = block_sum(dot, part) * rsqrtf(float(n_embd));
    const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
    const float g = sigmoidf(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) gr[i] = vr[i] * g;
}

// PLE dilated causal depthwise conv1d + SiLU + residual add (small batch / snapshot path).
// state: [channels, hist] oldest-first; w: [channels, kern] oldest-tap-first.
__global__ void qwen4_ple_conv_seq_kernel(const float* __restrict__ x, float* __restrict__ state,
                                          const float* __restrict__ w, const float* __restrict__ gated,
                                          float* __restrict__ r, int channels, int kern, int dil, int rows,
                                          float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hist = (kern - 1) * dil;
    float buf[kPleMaxHist];
    float* st = state + size_t(c) * size_t(hist);
    for (int i = 0; i < hist; ++i) buf[i] = st[i];
    const float* wc = w + size_t(c) * size_t(kern);
    int snap_idx = 0;
    for (int t = 0; t < rows; ++t) {
        const size_t off = size_t(t) * size_t(channels) + size_t(c);
        const float xt = x[off];
        float acc = wc[kern - 1] * xt;
        for (int k = 0; k < kern - 1; ++k) {
            // tap k looks back by (kern - 1 - k) * dil, which is buf[hist - (kern - 1 - k) * dil] = buf[k * dil]
            acc += wc[k] * buf[k * dil];
        }
        r[off] += gated[off] + acc * sigmoidf(acc);
        for (int i = 0; i < hist - 1; ++i) buf[i] = buf[i + 1];
        if (hist > 0) buf[hist - 1] = xt;
        if (snap && ((snaps >> t) & 1u)) {
            float* dst = snap + size_t(snap_idx) * stride + size_t(c) * size_t(hist);
            for (int i = 0; i < hist; ++i) dst[i] = buf[i];
            ++snap_idx;
        }
    }
    for (int i = 0; i < hist; ++i) st[i] = buf[i];
}

// PLE dilated causal depthwise conv1d + SiLU + residual add (large prompt batch, no snaps).
__global__ void qwen4_ple_conv_rows_kernel(const float* __restrict__ x, const float* __restrict__ state,
                                           const float* __restrict__ w, const float* __restrict__ gated,
                                           float* __restrict__ r, int channels, int kern, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hist = (kern - 1) * dil;
    const float* st = state + size_t(c) * size_t(hist);
    const float* wc = w + size_t(c) * size_t(kern);
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int idx = t - (kern - 1 - k) * dil;
        const float v = idx >= 0 ? x[size_t(idx) * size_t(channels) + size_t(c)] : st[hist + idx];
        acc += wc[k] * v;
    }
    const size_t off = size_t(t) * size_t(channels) + size_t(c);
    r[off] += gated[off] + acc * sigmoidf(acc);
}

__global__ void qwen4_ple_conv_state_kernel(const float* __restrict__ x, float* __restrict__ state,
                                            int channels, int hist, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || hist <= 0) return;
    float* st = state + size_t(c) * size_t(hist);
    if (rows >= hist) {
        for (int i = 0; i < hist; ++i) {
            st[i] = x[size_t(rows - hist + i) * size_t(channels) + size_t(c)];
        }
    } else {
        const int keep = hist - rows;
        for (int i = 0; i < keep; ++i) st[i] = st[i + rows];
        for (int i = 0; i < rows; ++i) st[keep + i] = x[size_t(i) * size_t(channels) + size_t(c)];
    }
}

// Store raw indexer keys into ring buffer.
__global__ void qwen4_idx_store_raw_kernel(const float* __restrict__ k_raw, float* __restrict__ ring,
                                           int ring_rows, int dim, long long pos, int rows,
                                           const long long* __restrict__ at) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(rows) * size_t(dim);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / size_t(dim));
    const int d = static_cast<int>(idx % size_t(dim));
    const long long p = (at ? *at : pos) + t;
    ring[size_t(p % ring_rows) * size_t(dim) + size_t(d)] = k_raw[idx];
}

// Pool completed blocks of kpool raw keys: mean -> RMSNorm(k_norm) -> NeoX RoPE(pool_id * kpool).
// Launched with `rows` blocks of `dim` threads; only tokens ending a pool (p % kpool == kpool - 1) execute.
__global__ void qwen4_idx_pool_kernel(const float* __restrict__ ring, int ring_rows, float* __restrict__ pool,
                                      const float* __restrict__ k_norm, int dim, int n_rot, float theta_scale,
                                      int kpool, long long pos, float eps, const long long* __restrict__ at) {
    __shared__ float part[8];
    __shared__ float buf[256];
    const long long p = (at ? *at : pos) + blockIdx.x;
    if ((p + 1) % kpool != 0) return;
    const long long pool_id = p / kpool;
    const long long p_first = pool_id * kpool;
    const int d = threadIdx.x;
    if (d >= dim) return;
    float sum = 0.0f;
    for (int j = 0; j < kpool; ++j) {
        const long long rp = (p_first + j) % ring_rows;
        sum += ring[size_t(rp) * size_t(dim) + size_t(d)];
    }
    const float mean_v = sum * (1.0f / float(kpool));
    const float ss = block_sum(mean_v * mean_v, part);
    const float inv = rsqrtf(ss / float(dim) + eps);
    buf[d] = mean_v * inv * k_norm[d];
    __syncthreads();

    float out_v = buf[d];
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int j = d < half ? d : d - half;
        const float theta = float(p_first) * powf(theta_scale, float(j));
        const float x0 = buf[j];
        const float x1 = buf[j + half];
        out_v = d < half ? (x0 * cosf(theta) - x1 * sinf(theta)) : (x0 * sinf(theta) + x1 * cosf(theta));
    }
    pool[size_t(pool_id) * size_t(dim) + size_t(d)] = out_v;
}

// QSA unweighted indexer score: score[t, p] = (1/sqrt(dim)) * sum_{h=0..n_head-1} relu(dot(q[t, h], pool[p])).
// One block of 128 threads handles 4 pools (one warp per pool) for token blockIdx.y.
__global__ void qwen4_idx_score_kernel(const float* __restrict__ q, const float* __restrict__ pool,
                                       float* __restrict__ score, int score_stride, int dim, int n_head,
                                       int kpool, long long pos, float scale, const long long* __restrict__ at_dev) {
    const int wid = threadIdx.x / kWarp;
    const int lane = threadIdx.x & (kWarp - 1);
    const int warps = blockDim.x / kWarp;
    const int t = blockIdx.y;
    const long long at = (at_dev ? *at_dev : pos) + t;
    const int n_pool = static_cast<int>((at + 1) / kpool);
    const int p = blockIdx.x * warps + wid;
    if (p >= n_pool) return;

    const float* pk = pool + size_t(p) * size_t(dim);
    const float* qt = q + size_t(t) * size_t(n_head) * size_t(dim);
    float total = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float* qh = qt + size_t(h) * size_t(dim);
        float dot = 0.0f;
        for (int d = lane; d < dim; d += kWarp) dot += qh[d] * pk[d];
        dot = warp_sum(dot);
        if (lane == 0) total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) score[size_t(t) * size_t(score_stride) + size_t(p)] = total * scale;
}

constexpr int kSparseSplits = 32;
constexpr int kSparseSplitMaxRows = 8;

__device__ __constant__ static const int8_t k_q4_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

template <int QFMT>
__device__ __forceinline__ float qwen4_kv_load(const half* __restrict__ fp16_cache,
                                               const int8_t* __restrict__ codes,
                                               const uint16_t* __restrict__ scales, size_t idx) {
    if constexpr (QFMT == 0) {
        return __half2float(fp16_cache[idx]);
    } else {
        const float d = __half2float(__ushort_as_half(scales[idx >> 5]));
        if constexpr (QFMT == 1) {
            return (float) codes[idx] * d;
        } else if constexpr (QFMT == 2) {
            const uint8_t b = reinterpret_cast<const uint8_t*>(codes)[idx >> 1];
            const int nib = (idx & 1) ? (b >> 4) : (b & 0x0f);
            return (float) (nib - 8) * d;
        } else {
            const uint8_t b = reinterpret_cast<const uint8_t*>(codes)[idx >> 1];
            const int nib = (idx & 1) ? (b >> 4) : (b & 0x0f);
            return (float) k_q4_iq4nl[nib] * d;
        }
    }
}

// Shared-KV multi-head split-KV sparse GQA attention.
// One block handles all `G = n_head / kv_heads` query heads sharing KV head `g`, for one split `sp` of token `t`.
// Each KV row is loaded ONCE and reused across all G query heads!
template <int G, int QFMT = 0>
__global__ void qwen4_attend_sparse_group_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                                                 const half* __restrict__ vcache, const int32_t* __restrict__ sel,
                                                 int sel_stride, int n_top, int kpool, long long pos,
                                                 float* __restrict__ out, float* __restrict__ part_buf, int dim,
                                                 int n_head, int kv_heads, int n_splits, float scale,
                                                 const long long* __restrict__ at_dev,
                                                 const int8_t* __restrict__ kcodes = nullptr,
                                                 const uint16_t* __restrict__ kscales = nullptr,
                                                 const int8_t* __restrict__ vcodes = nullptr,
                                                 const uint16_t* __restrict__ vscales = nullptr) {
    __shared__ float s_part[G][8];
    const int g = blockIdx.x / n_splits;
    const int sp = blockIdx.x % n_splits;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & (kWarp - 1);
    const int wid = d / kWarp;
    const int warps = dim / kWarp;
    const long long p = (at_dev ? *at_dev : pos) + t;
    const int n_sel = n_top * kpool + static_cast<int>((p + 1) % kpool);
    const int j0 = (n_sel * sp) / n_splits;
    const int j1 = (n_sel * (sp + 1)) / n_splits;

    const int32_t* srow = sel + size_t(t) * size_t(sel_stride);
    const size_t kv_stride = size_t(kv_heads) * size_t(dim);
    const size_t g_off = size_t(g) * size_t(dim) + size_t(d);

    float qd[G], mx[G], sum[G], acc[G];
#pragma unroll
    for (int k = 0; k < G; ++k) {
        const int h = g * G + k;
        qd[k] = q[(size_t(t) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)];
        mx[k] = -INFINITY;
        sum[k] = 0.0f;
        acc[k] = 0.0f;
    }

    for (int j = j0; j < j1; ++j) {
        const size_t row = size_t(srow[j]);
        const size_t idx = row * kv_stride + g_off;
        const float kd = qwen4_kv_load<QFMT>(kcache, kcodes, kscales, idx);
        const float vd = qwen4_kv_load<QFMT>(vcache, vcodes, vscales, idx);
#pragma unroll
        for (int k = 0; k < G; ++k) {
            float v = warp_sum(qd[k] * kd);
            if (lane == 0) s_part[k][wid] = v;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < G; ++k) {
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warps) dot += s_part[k][w];
            }
            dot *= scale;
            const float new_mx = fmaxf(mx[k], dot);
            const float alpha = expf(mx[k] - new_mx);
            const float pw = expf(dot - new_mx);
            sum[k] = sum[k] * alpha + pw;
            acc[k] = acc[k] * alpha + pw * vd;
            mx[k] = new_mx;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int h = g * G + k;
            out[(size_t(t) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)] = acc[k] / sum[k];
        }
    } else {
        const size_t slot_stride = size_t(dim) + 2;
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int h = g * G + k;
            float* dst = part_buf + ((size_t(t) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(sp)) * slot_stride;
            dst[d] = acc[k];
            if (d == 0) {
                dst[dim] = mx[k];
                dst[dim + 1] = sum[k];
            }
        }
    }
}

__global__ void qwen4_attend_sparse_reduce_kernel(const float* __restrict__ part_buf, float* __restrict__ out,
                                                  int dim, int n_head, int n_splits) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const size_t slot_stride = size_t(dim) + 2;
    const float* base = part_buf + (size_t(t) * size_t(n_head) + size_t(h)) * size_t(n_splits) * slot_stride;

    float mx = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float sm = base[size_t(sp) * slot_stride + size_t(dim)];
        if (sm > mx) mx = sm;
    }
    float sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float* p = base + size_t(sp) * slot_stride;
        const float sl = p[dim + 1];
        if (sl <= 0.0f) continue;
        const float alpha = expf(p[dim] - mx);
        sum += sl * alpha;
        acc += p[d] * alpha;
    }
    out[(size_t(t) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)] = acc / sum;
}

// Generic fallback for any G not specialized above.
template <int QFMT = 0>
__global__ void qwen4_attend_sparse_kernel(const float* __restrict__ q, const half* __restrict__ kcache,
                                           const half* __restrict__ vcache, const int32_t* __restrict__ sel,
                                           int sel_stride, int n_top, int kpool, long long pos, float* __restrict__ out,
                                           int dim, int n_head, int kv_heads, float scale,
                                           const long long* __restrict__ at_dev,
                                           const int8_t* __restrict__ kcodes = nullptr,
                                           const uint16_t* __restrict__ kscales = nullptr,
                                           const int8_t* __restrict__ vcodes = nullptr,
                                           const uint16_t* __restrict__ vscales = nullptr) {
    __shared__ float part[8];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int g = h / (n_head / kv_heads);
    const long long p = (at_dev ? *at_dev : pos) + t;
    const int n_sel = n_top * kpool + static_cast<int>((p + 1) % kpool);
    const int32_t* srow = sel + size_t(t) * size_t(sel_stride);
    const float qd = q[(size_t(t) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)];
    const size_t kv_stride = size_t(kv_heads) * size_t(dim);
    const size_t g_off = size_t(g) * size_t(dim) + size_t(d);

    float mx = -INFINITY;
    float sum = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j < n_sel; ++j) {
        const size_t row = size_t(srow[j]);
        const size_t idx = row * kv_stride + g_off;
        const float kd = qwen4_kv_load<QFMT>(kcache, kcodes, kscales, idx);
        const float dot = block_sum(qd * kd, part) * scale;
        const float new_mx = fmaxf(mx, dot);
        const float alpha = expf(mx - new_mx);
        const float w = expf(dot - new_mx);
        const float vd = qwen4_kv_load<QFMT>(vcache, vcodes, vscales, idx);
        sum = sum * alpha + w;
        acc = acc * alpha + w * vd;
        mx = new_mx;
    }
    out[(size_t(t) * size_t(n_head) + size_t(h)) * size_t(dim) + size_t(d)] = acc / sum;
}

// 4-stream mean + weightless RMSNorm -> dst_stack[tok, core_idx].
__global__ void qwen4_loop_store_summary_kernel(const float* __restrict__ r, float* __restrict__ dst_stack,
                                                int n_embd, int hc, int n_core, int core_idx, float eps) {
    __shared__ float part[8];
    const size_t t = blockIdx.x;
    const float* rt = r + t * size_t(hc) * size_t(n_embd);
    float* dst = dst_stack + (t * size_t(n_core) + size_t(core_idx)) * size_t(n_embd);
    const float inv_hc = 1.0f / float(hc);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float m = 0.0f;
        for (int s = 0; s < hc; ++s) m += rt[size_t(s) * size_t(n_embd) + size_t(i)];
        m *= inv_hc;
        dst[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum(ss, part) / float(n_embd) + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) dst[i] *= inv;
}

// Broadcast e_norm [rows, n_embd] concatenated with per-stream h_norm [rows, hc, n_embd] -> [rows, hc, 2 * n_embd].
__global__ void qwen4_mtp_concat_kernel(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                        float* __restrict__ out, int n_embd, int hc, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t blk = blockIdx.y;  // t * hc + s
    const size_t t = blk / size_t(hc);
    float* dst = out + blk * size_t(2 * n_embd);
    dst[i] = e_norm[t * size_t(n_embd) + size_t(i)];
    dst[n_embd + i] = h_norm[blk * size_t(n_embd) + size_t(i)];
}

}  // namespace

void qwen4_grouped_rms_norm(const float* x, const float* w, float* y, int n_embd, int hc, int rows, float eps,
                            void* stream) {
    if (rows <= 0) return;
    qwen4_grouped_rms_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(x, w, y, n_embd, hc, eps);
}

void qwen4_hc_scale_silu_split(const float* src, float* lo, float* inject, int hc_lr, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = size_t(rows) * size_t(hc_lr + (inject ? hc : 0));
    qwen4_hc_scale_silu_split_kernel<<<grid_n(total, 256), 256, 0, cs(stream)>>>(src, lo, inject, hc_lr, hc, rows);
}

void qwen4_hc_mix(const float* xn, const float* gate, float* mixed, int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    qwen4_hc_mix_kernel<<<dim3(grid_n(n_embd, 256), rows), 256, 0, cs(stream)>>>(xn, gate, mixed, n_embd, hc);
}

void qwen4_hc_combine(float* r, const float* block_out, const float* inject, int n_embd, int hc, int rows,
                      void* stream) {
    if (rows <= 0) return;
    qwen4_hc_combine_kernel<<<dim3(grid_n(n_embd, 256), rows), 256, 0, cs(stream)>>>(r, block_out, inject, n_embd, hc);
}

void qwen4_split_2(const float* src, float* a, float* b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = size_t(rows) * size_t(na + nb);
    qwen4_split_2_kernel<<<grid_n(total, 256), 256, 0, cs(stream)>>>(src, a, b, na, nb, rows);
}

void qwen4_ple_gate_value(const float* key, const float* query, const float* value, float* gated, int n_embd, int hc,
                          int rows, void* stream) {
    if (rows <= 0) return;
    qwen4_ple_gate_value_kernel<<<rows * hc, 256, 0, cs(stream)>>>(key, query, value, gated, n_embd, hc);
}

void qwen4_ple_dilated_conv_silu_add(const float* x, float* state, const float* w, const float* gated, float* r,
                                     int channels, int kern, int dil, int rows, void* stream, float* snap,
                                     size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hist = (kern - 1) * dil;
    if (hist > kPleMaxHist) throw std::invalid_argument("qwen4_ple_dilated_conv: (kern-1)*dil exceeds 24");
    if (rows >= 32 && (!snap || !snaps)) {
        qwen4_ple_conv_rows_kernel<<<dim3(grid_n(channels, 256), rows), 256, 0, cs(stream)>>>(
            x, state, w, gated, r, channels, kern, dil);
        qwen4_ple_conv_state_kernel<<<grid_n(channels, 256), 256, 0, cs(stream)>>>(x, state, channels, hist, rows);
        return;
    }
    qwen4_ple_conv_seq_kernel<<<grid_n(channels, 256), 256, 0, cs(stream)>>>(
        x, state, w, gated, r, channels, kern, dil, rows, snap, stride, snaps);
}

void qwen4_idx_store_raw(const float* k_raw, float* ring, int ring_rows, int dim, int64_t pos, int rows, void* stream,
                         const long long* at) {
    if (rows <= 0) return;
    const size_t total = size_t(rows) * size_t(dim);
    qwen4_idx_store_raw_kernel<<<grid_n(total, 256), 256, 0, cs(stream)>>>(
        k_raw, ring, ring_rows, dim, (long long) pos, rows, at);
}

void qwen4_idx_pool(const float* ring, int ring_rows, float* pool, const float* k_norm, int dim, int n_rot,
                    float theta_scale, int kpool, int64_t pos, int rows, float eps, void* stream,
                    const long long* at) {
    if (rows <= 0) return;
    if (dim <= 0 || dim > 256 || dim % kWarp != 0)
        throw std::invalid_argument("qwen4_idx_pool: dim must be a multiple of 32 up to 256");
    qwen4_idx_pool_kernel<<<rows, dim, 0, cs(stream)>>>(ring, ring_rows, pool, k_norm, dim, n_rot, theta_scale, kpool,
                                                        (long long) pos, eps, at);
}

void qwen4_idx_score(const float* q, const float* pool, float* score, int score_stride, int dim, int n_head, int kpool,
                     int64_t pos, int rows, void* stream, const long long* at, int room) {
    if (rows <= 0) return;
    const int max_pools = static_cast<int>((at && room > 0 ? int64_t(room) : pos + rows) / kpool);
    if (max_pools <= 0) return;
    constexpr int kWarpsPerBlock = 4;
    const float scale = 1.0f / std::sqrt(float(dim));
    qwen4_idx_score_kernel<<<dim3(grid_n(max_pools, kWarpsPerBlock), rows), kWarpsPerBlock * kWarp, 0, cs(stream)>>>(
        q, pool, score, score_stride, dim, n_head, kpool, (long long) pos, scale, at);
}

size_t qwen4_sparse_work_floats(int n_head, int dim) {
    return size_t(kSparseSplitMaxRows) * size_t(n_head) * size_t(kSparseSplits) * (size_t(dim) + 2);
}

void qwen4_attend_sparse(const float* q, const uint16_t* kcache, const uint16_t* vcache, const int32_t* sel,
                         int sel_stride, int n_top, int kpool, int64_t pos, int rows, float* out, int dim, int n_head,
                         int kv_heads, float scale, void* stream, float* tmp, const long long* at, Kvq8 kq, Kvq8 vq) {
    if (rows <= 0) return;
    if (dim <= 0 || dim > 256 || dim % kWarp != 0)
        throw std::invalid_argument("qwen4_attend_sparse: dim must be a multiple of 32 up to 256");
    const int per = n_head / kv_heads;
    const int n_splits = (tmp != nullptr && rows <= kSparseSplitMaxRows) ? kSparseSplits : 1;
    const half* kc = reinterpret_cast<const half*>(kcache);
    const half* vc = reinterpret_cast<const half*>(vcache);
    const int kq_fmt = kq.codes ? (kq.kind ? kq.kind : 1) : 0;
    const int vq_fmt = vq.codes ? (vq.kind ? vq.kind : 1) : 0;
    if (kq_fmt != vq_fmt) throw std::invalid_argument("qwen4_attend_sparse: K and V cache formats must match");
    auto dispatch_fmt = [&](auto fmt_tag) {
        constexpr int F = decltype(fmt_tag)::value;
        auto launch = [&](auto g_tag) {
            constexpr int G = decltype(g_tag)::value;
            qwen4_attend_sparse_group_kernel<G, F><<<dim3(kv_heads * n_splits, rows), dim, 0, cs(stream)>>>(
                q, kc, vc, sel, sel_stride, n_top, kpool, (long long) pos, out, tmp, dim, n_head, kv_heads, n_splits,
                scale, at, kq.codes, kq.scales, vq.codes, vq.scales);
            if (n_splits > 1) {
                qwen4_attend_sparse_reduce_kernel<<<dim3(n_head, rows), dim, 0, cs(stream)>>>(
                    tmp, out, dim, n_head, n_splits);
            }
        };
        if (per == 8) { launch(std::integral_constant<int, 8>{}); return; }
        if (per == 4) { launch(std::integral_constant<int, 4>{}); return; }
        if (per == 2) { launch(std::integral_constant<int, 2>{}); return; }
        if (per == 1) { launch(std::integral_constant<int, 1>{}); return; }
        qwen4_attend_sparse_kernel<F><<<dim3(n_head, rows), dim, 0, cs(stream)>>>(
            q, kc, vc, sel, sel_stride, n_top, kpool, (long long) pos, out, dim, n_head, kv_heads, scale, at,
            kq.codes, kq.scales, vq.codes, vq.scales);
    };
    switch (kq_fmt) {
    case 0: dispatch_fmt(std::integral_constant<int, 0>{}); break;
    case 1: dispatch_fmt(std::integral_constant<int, 1>{}); break;
    case 2: dispatch_fmt(std::integral_constant<int, 2>{}); break;
    case 3: dispatch_fmt(std::integral_constant<int, 3>{}); break;
    default: throw std::invalid_argument("qwen4_attend_sparse: unknown KV format");
    }
}

void qwen4_loop_store_summary(const float* r, float* dst_stack, int n_embd, int hc, int n_core, int core_idx, int rows,
                              float eps, void* stream) {
    if (rows <= 0) return;
    qwen4_loop_store_summary_kernel<<<rows, 256, 0, cs(stream)>>>(r, dst_stack, n_embd, hc, n_core, core_idx, eps);
}

void qwen4_mtp_concat(const float* e_norm, const float* h_norm, float* out, int n_embd, int hc, int rows,
                      void* stream) {
    if (rows <= 0) return;
    qwen4_mtp_concat_kernel<<<dim3(grid_n(n_embd, 256), rows * hc), 256, 0, cs(stream)>>>(
        e_norm, h_norm, out, n_embd, hc, rows);
}

// Broadcast e_norm [rows, n_embd] concatenated with per-stream h_norm [rows, hc, n_embd] -> [rows, hc, 2 * n_embd].
__global__ void qwen4_mtp_concat_kernel(const float* __restrict__ e_norm, const float* __restrict__ h_norm,
                                        float* __restrict__ out, int n_embd, int hc, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t blk = blockIdx.y;  // t * hc + s
    const size_t t = blk / size_t(hc);
    float* dst = out + blk * size_t(2 * n_embd);
    dst[i] = e_norm[t * size_t(n_embd) + size_t(i)];
    dst[n_embd + i] = h_norm[blk * size_t(n_embd) + size_t(i)];
}

}  // namespace strata::poly
