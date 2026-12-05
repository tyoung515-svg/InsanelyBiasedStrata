// src/poly/kernels_bailing.cu - CUDA kernels for BailingMoE3 (Ling-3.0-tiny) MLA and bailingmoe3_loop cross-pass gates.
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int MLA_THREADS = 256;
constexpr int MLA_MAX_ELEMS = 4;  // up to 1024 k_dim / v_dim per head (4 * 256)
constexpr int LOOP_MAX_CORE = 128;

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
int grid(size_t n, int b) { return (int) ((n + (size_t) b - 1) / (size_t) b); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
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

// Online-softmax MLA kernel: one block per (split, head, token).
// Reads each fp16 cache row once into registers, computing Q.K over [0, k_dim) and accumulating P.V over [0, v_dim).
__global__ void mla_flash_kernel(const float* __restrict__ q, const uint16_t* __restrict__ lat,
                                 long long pos, const long long* __restrict__ at,
                                 float* __restrict__ out_or_tmp, int splits,
                                 int k_dim, int v_dim, int n_head, float scale) {
    __shared__ float part[MLA_THREADS / WARP];
    const int s_id = blockIdx.x;
    const int h = blockIdx.y;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;

    const long long base_pos = at ? *at : pos;
    const long long n_keys = base_pos + tok + 1;
    const long long chunk = (n_keys + splits - 1) / splits;
    const long long p_lo = chunk * s_id;
    const long long p_hi = p_lo + chunk < n_keys ? p_lo + chunk : n_keys;

    const float* q_row = q + (size_t(tok) * n_head + h) * k_dim;
    float q_reg[MLA_MAX_ELEMS];
    float acc[MLA_MAX_ELEMS];
#pragma unroll
    for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
        const int d = tid + e * MLA_THREADS;
        q_reg[e] = d < k_dim ? q_row[d] : 0.0f;
        acc[e] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    const half* cache = reinterpret_cast<const half*>(lat);

    for (long long p = p_lo; p < p_hi; ++p) {
        const half* row = cache + size_t(p) * k_dim;
        float k_reg[MLA_MAX_ELEMS];
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
            const int d = tid + e * MLA_THREADS;
            const float kv = d < k_dim ? __half2float(row[d]) : 0.0f;
            k_reg[e] = kv;
            dot = fmaf(q_reg[e], kv, dot);
        }
        const float score = block_sum(dot, part) * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = m == -INFINITY ? 0.0f : expf(m - m_new);
        const float w = expf(score - m_new);
        l = l * alpha + w;
        m = m_new;
#pragma unroll
        for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
            const int d = tid + e * MLA_THREADS;
            if (d < v_dim) acc[e] = fmaf(acc[e], alpha, w * k_reg[e]);
        }
    }

    if (splits == 1) {
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        float* dst = out_or_tmp + (size_t(tok) * n_head + h) * v_dim;
#pragma unroll
        for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
            const int d = tid + e * MLA_THREADS;
            if (d < v_dim) dst[d] = acc[e] * inv_l;
        }
    } else {
        // tmp layout: [tok, h, s_id, v_dim + 2] -> [acc[0..v_dim-1], m, l]
        const size_t stride = size_t(v_dim + 2);
        float* dst = out_or_tmp + ((size_t(tok) * n_head + h) * splits + s_id) * stride;
#pragma unroll
        for (int e = 0; e < MLA_MAX_ELEMS; ++e) {
            const int d = tid + e * MLA_THREADS;
            if (d < v_dim) dst[d] = acc[e];
        }
        if (tid == 0) {
            dst[v_dim] = m;
            dst[v_dim + 1] = l;
        }
    }
}

__global__ void mla_reduce_kernel(const float* __restrict__ tmp, float* __restrict__ out,
                                  int splits, int v_dim, int n_head) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t stride = size_t(v_dim + 2);
    const float* base = tmp + (size_t(tok) * n_head + h) * splits * stride;

    float m_max = -INFINITY;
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
        if (ls <= 0.0f || ms == -INFINITY) continue;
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

void mla_attend(const float* q, const uint16_t* lat, int64_t pos, int rows, float* tmp, int splits, int split_max_rows,
                float* out, int k_dim, int v_dim, int n_head, float scale, void* stream, const long long* at) {
    if (rows <= 0) return;
    if (k_dim > MLA_THREADS * MLA_MAX_ELEMS || v_dim > k_dim)
        throw std::invalid_argument("mla_attend: head dim exceeds kernel capacity (1024)");
    const int use_splits = (rows <= split_max_rows && splits > 1 && tmp != nullptr) ? splits : 1;
    mla_flash_kernel<<<dim3(use_splits, n_head, rows), MLA_THREADS, 0, cs(stream)>>>(
        q, lat, (long long) pos, at, use_splits == 1 ? out : tmp, use_splits, k_dim, v_dim, n_head, scale);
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

}  // namespace strata::poly
