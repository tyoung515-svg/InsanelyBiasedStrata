// src/poly/qwen4_test.cu - GPU unit tests for Qwen4Exp kernels against double-precision host reference.
#include "draft_head_q4.hpp"
#include "qwen4_fused.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

int g_pass = 0, g_fail = 0;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double mx = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        if (d > mx || !std::isfinite(d)) {
            mx = d;
            worst = i;
        }
    }
    if (mx <= tol && std::isfinite(mx)) {
        std::printf("PASS %-36s max_err=%.3e (tol=%.1e)\n", name, mx, tol);
        ++g_pass;
    } else {
        std::printf("FAIL %-36s max_err=%.3e at %zu (got=%.6f ref=%.6f, tol=%.1e)\n",
                    name, mx, worst, got[worst], ref[worst], tol);
        ++g_fail;
    }
}

double sigd(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void test_hc() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int rows = 5, hc = 4, n_embd = 64, hc_lr = 32;
    const float eps = 1e-6f;
    std::vector<float> r(rows * hc * n_embd), w(hc * n_embd), src(rows * (hc_lr + hc)), gate(rows * hc * n_embd);
    std::vector<float> bo(rows * n_embd);
    for (auto& v : r) v = dist(rng);
    for (auto& v : w) v = 0.5f + 0.5f * dist(rng);
    for (auto& v : src) v = dist(rng);
    for (auto& v : gate) v = dist(rng);
    for (auto& v : bo) v = dist(rng);

    // Reference grouped RMSNorm
    std::vector<double> ref_xn(r.size());
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            double ss = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                double v = r[(t * hc + s) * n_embd + i];
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / n_embd + eps);
            for (int i = 0; i < n_embd; ++i) {
                ref_xn[(t * hc + s) * n_embd + i] = double(r[(t * hc + s) * n_embd + i]) * inv * double(w[s * n_embd + i]);
            }
        }
    }

    // Reference scale+silu+split
    std::vector<double> ref_lo(rows * hc_lr), ref_inj(rows * hc);
    for (int t = 0; t < rows; ++t) {
        for (int j = 0; j < hc_lr; ++j) {
            double v = double(src[t * (hc_lr + hc) + j]) / hc;
            ref_lo[t * hc_lr + j] = v * sigd(v);
        }
        for (int s = 0; s < hc; ++s) {
            ref_inj[t * hc + s] = double(src[t * (hc_lr + hc) + hc_lr + s]) / hc;
        }
    }

    // Reference hc_mix
    std::vector<double> ref_mix(rows * n_embd);
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            double acc = 0.0;
            for (int s = 0; s < hc; ++s) {
                size_t idx = (t * hc + s) * n_embd + i;
                acc += ref_xn[idx] * sigd(double(gate[idx]));
            }
            ref_mix[t * n_embd + i] = acc / hc;
        }
    }

    // Reference hc_combine
    std::vector<double> ref_comb(r.size());
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            double wt = 2.0 * sigd(ref_inj[t * hc + s]);
            for (int i = 0; i < n_embd; ++i) {
                size_t idx = (t * hc + s) * n_embd + i;
                ref_comb[idx] = double(r[idx]) + double(bo[t * n_embd + i]) * wt;
            }
        }
    }

    float *d_r, *d_w, *d_xn, *d_src, *d_lo, *d_inj, *d_gate, *d_mix, *d_bo;
    ck(cudaMalloc(&d_r, r.size() * 4), "m");
    ck(cudaMalloc(&d_w, w.size() * 4), "m");
    ck(cudaMalloc(&d_xn, r.size() * 4), "m");
    ck(cudaMalloc(&d_src, src.size() * 4), "m");
    ck(cudaMalloc(&d_lo, ref_lo.size() * 4), "m");
    ck(cudaMalloc(&d_inj, ref_inj.size() * 4), "m");
    ck(cudaMalloc(&d_gate, gate.size() * 4), "m");
    ck(cudaMalloc(&d_mix, ref_mix.size() * 4), "m");
    ck(cudaMalloc(&d_bo, bo.size() * 4), "m");

    ck(cudaMemcpy(d_r, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_src, src.data(), src.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "h2d");

    qwen4_grouped_rms_norm(d_r, d_w, d_xn, n_embd, hc, rows, eps, nullptr);
    qwen4_hc_scale_silu_split(d_src, d_lo, d_inj, hc_lr, hc, rows, nullptr);
    qwen4_hc_mix(d_xn, d_gate, d_mix, n_embd, hc, rows, nullptr);
    qwen4_hc_combine(d_r, d_bo, d_inj, n_embd, hc, rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> got_xn(r.size()), got_lo(ref_lo.size()), got_inj(ref_inj.size()), got_mix(ref_mix.size()), got_comb(r.size());
    ck(cudaMemcpy(got_xn.data(), d_xn, got_xn.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_lo.data(), d_lo, got_lo.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_inj.data(), d_inj, got_inj.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_mix.data(), d_mix, got_mix.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_comb.data(), d_r, got_comb.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    check_close("qwen4_grouped_rms_norm", got_xn, ref_xn, 1e-5);
    check_close("qwen4_hc_scale_silu_split.lo", got_lo, ref_lo, 1e-6);
    check_close("qwen4_hc_scale_silu_split.inj", got_inj, ref_inj, 1e-6);
    check_close("qwen4_hc_mix", got_mix, ref_mix, 1e-5);
    check_close("qwen4_hc_combine", got_comb, ref_comb, 1e-5);

    cudaFree(d_r); cudaFree(d_w); cudaFree(d_xn); cudaFree(d_src); cudaFree(d_lo);
    cudaFree(d_inj); cudaFree(d_gate); cudaFree(d_mix); cudaFree(d_bo);
}

void test_ple() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int n_embd = 64, hc = 4, ch = n_embd * hc, kern = 4, dil = 3, hist = (kern - 1) * dil;
    const int rows = 40;  // exercises batch path (>= 32) vs sequential chunked path!

    std::vector<float> key(rows * ch), query(rows * ch), val(rows * n_embd);
    std::vector<float> w(ch * kern), init_r(rows * ch), x(rows * ch);
    for (auto& v : key) v = dist(rng);
    for (auto& v : query) v = dist(rng);
    for (auto& v : val) v = dist(rng);
    for (auto& v : w) v = dist(rng);
    for (auto& v : init_r) v = dist(rng);
    for (auto& v : x) v = dist(rng);

    // Reference ple_gate_value
    std::vector<double> ref_gated(rows * ch);
    for (int t = 0; t < rows; ++t) {
        for (int s = 0; s < hc; ++s) {
            double dot = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                size_t idx = (t * hc + s) * n_embd + i;
                dot += double(key[idx]) * double(query[idx]);
            }
            double sv = dot / std::sqrt(double(n_embd));
            double sgn = sv > 0.0 ? 1.0 : (sv < 0.0 ? -1.0 : 0.0);
            double g = sigd(sgn * std::sqrt(std::max(std::fabs(sv), 1e-6)));
            for (int i = 0; i < n_embd; ++i) {
                ref_gated[(t * hc + s) * n_embd + i] = double(val[t * n_embd + i]) * g;
            }
        }
    }

    // Reference dilated conv + silu + residual add
    std::vector<double> ref_r(rows * ch), ref_state(ch * hist, 0.0);
    for (int c = 0; c < ch; ++c) {
        std::vector<double> st(hist, 0.0);
        for (int t = 0; t < rows; ++t) {
            double acc = 0.0;
            for (int k = 0; k < kern; ++k) {
                int idx = t - (kern - 1 - k) * dil;
                double xv = idx >= 0 ? double(x[idx * ch + c]) : 0.0;
                acc += double(w[c * kern + k]) * xv;
            }
            ref_r[t * ch + c] = double(init_r[t * ch + c]) + ref_gated[t * ch + c] + acc * sigd(acc);
            for (int i = 0; i < hist - 1; ++i) st[i] = st[i + 1];
            st[hist - 1] = double(x[t * ch + c]);
        }
        for (int i = 0; i < hist; ++i) ref_state[c * hist + i] = st[i];
    }

    float *d_k, *d_q, *d_v, *d_g, *d_x, *d_w, *d_st1, *d_st2, *d_r1, *d_r2;
    ck(cudaMalloc(&d_k, key.size() * 4), "m");
    ck(cudaMalloc(&d_q, query.size() * 4), "m");
    ck(cudaMalloc(&d_v, val.size() * 4), "m");
    ck(cudaMalloc(&d_g, ref_gated.size() * 4), "m");
    ck(cudaMalloc(&d_x, x.size() * 4), "m");
    ck(cudaMalloc(&d_w, w.size() * 4), "m");
    ck(cudaMalloc(&d_st1, ch * hist * 4), "m");
    ck(cudaMalloc(&d_st2, ch * hist * 4), "m");
    ck(cudaMalloc(&d_r1, init_r.size() * 4), "m");
    ck(cudaMalloc(&d_r2, init_r.size() * 4), "m");

    ck(cudaMemcpy(d_k, key.data(), key.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_q, query.data(), query.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_v, val.data(), val.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_r1, init_r.data(), init_r.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_r2, init_r.data(), init_r.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemset(d_st1, 0, ch * hist * 4), "z");
    ck(cudaMemset(d_st2, 0, ch * hist * 4), "z");

    qwen4_ple_gate_value(d_k, d_q, d_v, d_g, n_embd, hc, rows, nullptr);
    // Batch path (rows=40 >= 32)
    qwen4_ple_dilated_conv_silu_add(d_x, d_st1, d_w, d_g, d_r1, ch, kern, dil, rows, nullptr);
    // Chunked sequential path (rows=5 x 8 chunks)
    for (int t = 0; t < rows; t += 5) {
        qwen4_ple_dilated_conv_silu_add(d_x + t * ch, d_st2, d_w, d_g + t * ch, d_r2 + t * ch, ch, kern, dil, 5, nullptr);
    }
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> got_g(ref_gated.size()), got_r1(ref_r.size()), got_r2(ref_r.size()), got_s1(ch * hist), got_s2(ch * hist);
    ck(cudaMemcpy(got_g.data(), d_g, got_g.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_r1.data(), d_r1, got_r1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_r2.data(), d_r2, got_r2.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_s1.data(), d_st1, got_s1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_s2.data(), d_st2, got_s2.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    check_close("qwen4_ple_gate_value", got_g, ref_gated, 1e-5);
    check_close("qwen4_ple_conv_batch", got_r1, ref_r, 1e-5);
    check_close("qwen4_ple_conv_chunked", got_r2, ref_r, 1e-5);
    check_close("qwen4_ple_conv_state_batch", got_s1, ref_state, 1e-6);
    check_close("qwen4_ple_conv_state_chunked", got_s2, ref_state, 1e-6);

    cudaFree(d_k); cudaFree(d_q); cudaFree(d_v); cudaFree(d_g); cudaFree(d_x);
    cudaFree(d_w); cudaFree(d_st1); cudaFree(d_st2); cudaFree(d_r1); cudaFree(d_r2);
}

void test_qsa_and_loop() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int seq_len = 26;   // 6 full pools (24 tokens) + 2 tail tokens
    const int kpool = 4, n_top = 3, idx_dim = 64, idx_h = 4, n_rot = 32;
    const int head_dim = 64, n_head = 8, kv_heads = 2;
    const float eps = 1e-6f, theta_scale = std::pow(10000.f, -2.f / float(n_rot));
    const float attn_scale = 1.0f / std::sqrt(float(head_dim));
    const int ring_rows = 32, score_stride = 16, sel_stride = n_top * kpool + kpool;

    std::vector<float> k_raw(seq_len * idx_dim), k_norm(idx_dim), iq(idx_h * idx_dim);
    std::vector<float> q_attn(n_head * head_dim), k_f(seq_len * kv_heads * head_dim), v_f(seq_len * kv_heads * head_dim);
    for (auto& v : k_raw) v = dist(rng);
    for (auto& v : k_norm) v = 0.8f + 0.2f * dist(rng);
    for (auto& v : iq) v = dist(rng);
    for (auto& v : q_attn) v = dist(rng);
    for (auto& v : k_f) v = dist(rng);
    for (auto& v : v_f) v = dist(rng);

    std::vector<uint16_t> k_h(k_f.size()), v_h(v_f.size());
    for (size_t i = 0; i < k_f.size(); ++i) {
        k_h[i] = __half_as_ushort(__float2half(k_f[i]));
        v_h[i] = __half_as_ushort(__float2half(v_f[i]));
    }

    // Reference pools (6 pools)
    const int n_pools = seq_len / kpool;
    std::vector<double> ref_pool(n_pools * idx_dim);
    for (int p = 0; p < n_pools; ++p) {
        std::vector<double> m(idx_dim, 0.0);
        for (int j = 0; j < kpool; ++j)
            for (int d = 0; d < idx_dim; ++d) m[d] += k_raw[(p * kpool + j) * idx_dim + d] / double(kpool);
        double ss = 0.0;
        for (int d = 0; d < idx_dim; ++d) ss += m[d] * m[d];
        double inv = 1.0 / std::sqrt(ss / idx_dim + eps);
        std::vector<double> nm(idx_dim);
        for (int d = 0; d < idx_dim; ++d) nm[d] = m[d] * inv * k_norm[d];
        const int half = n_rot / 2;
        for (int d = 0; d < idx_dim; ++d) {
            if (d >= n_rot) {
                ref_pool[p * idx_dim + d] = nm[d];
            } else {
                int j = d < half ? d : d - half;
                double theta = double(p * kpool) * std::pow(double(theta_scale), double(j));
                ref_pool[p * idx_dim + d] = d < half ? (nm[j] * std::cos(theta) - nm[j + half] * std::sin(theta))
                                                     : (nm[j] * std::sin(theta) + nm[j + half] * std::cos(theta));
            }
        }
    }

    // Reference indexer score for last token (pos = seq_len - 1 = 25)
    std::vector<double> ref_score(n_pools, 0.0);
    for (int p = 0; p < n_pools; ++p) {
        double tot = 0.0;
        for (int h = 0; h < idx_h; ++h) {
            double dot = 0.0;
            for (int d = 0; d < idx_dim; ++d) dot += double(iq[h * idx_dim + d]) * ref_pool[p * idx_dim + d];
            tot += std::max(dot, 0.0);
        }
        ref_score[p] = tot / std::sqrt(double(idx_dim));
    }

    // Pick top n_top pools (lower pool first on ties) + tail
    std::vector<int> ord(n_pools);
    for (int p = 0; p < n_pools; ++p) ord[p] = p;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ref_score[a] > ref_score[b]; });
    std::vector<int> sel_ref;
    for (int i = 0; i < n_top; ++i)
        for (int j = 0; j < kpool; ++j) sel_ref.push_back(ord[i] * kpool + j);
    for (int p = n_pools * kpool; p < seq_len; ++p) sel_ref.push_back(p);

    // Reference sparse GQA attention
    std::vector<double> ref_att(n_head * head_dim, 0.0);
    for (int h = 0; h < n_head; ++h) {
        const int g = h / (n_head / kv_heads);
        std::vector<double> sc(sel_ref.size());
        double mx = -1e30;
        for (size_t j = 0; j < sel_ref.size(); ++j) {
            int row = sel_ref[j];
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                double kv = double(__half2float(__ushort_as_half(k_h[(row * kv_heads + g) * head_dim + d])));
                dot += double(q_attn[h * head_dim + d]) * kv;
            }
            sc[j] = dot * attn_scale;
            mx = std::max(mx, sc[j]);
        }
        double sum = 0.0;
        for (double& v : sc) { v = std::exp(v - mx); sum += v; }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (size_t j = 0; j < sel_ref.size(); ++j) {
                int row = sel_ref[j];
                double vv = double(__half2float(__ushort_as_half(v_h[(row * kv_heads + g) * head_dim + d])));
                acc += (sc[j] / sum) * vv;
            }
            ref_att[h * head_dim + d] = acc;
        }
    }

    float *d_kraw, *d_ring, *d_pool, *d_knorm, *d_iq, *d_score, *d_qatt, *d_att;
    uint16_t *d_kc, *d_vc;
    int32_t* d_sel;
    ck(cudaMalloc(&d_kraw, k_raw.size() * 4), "m");
    ck(cudaMalloc(&d_ring, ring_rows * idx_dim * 4), "m");
    ck(cudaMalloc(&d_pool, n_pools * idx_dim * 4), "m");
    ck(cudaMalloc(&d_knorm, idx_dim * 4), "m");
    ck(cudaMalloc(&d_iq, iq.size() * 4), "m");
    ck(cudaMalloc(&d_score, score_stride * 4), "m");
    ck(cudaMalloc(&d_sel, sel_stride * 4), "m");
    ck(cudaMalloc(&d_qatt, q_attn.size() * 4), "m");
    ck(cudaMalloc(&d_att, ref_att.size() * 4), "m");
    ck(cudaMalloc(&d_kc, k_h.size() * 2), "m");
    ck(cudaMalloc(&d_vc, v_h.size() * 2), "m");

    ck(cudaMemcpy(d_kraw, k_raw.data(), k_raw.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_knorm, k_norm.data(), idx_dim * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_qatt, q_attn.data(), q_attn.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_kc, k_h.data(), k_h.size() * 2, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_vc, v_h.data(), v_h.size() * 2, cudaMemcpyHostToDevice), "h2d");

    float *d_tmp = nullptr;
    ck(cudaMalloc(&d_tmp, qwen4_sparse_work_floats(n_head, head_dim) * 4), "m");
    qwen4_idx_store_raw(d_kraw, d_ring, ring_rows, idx_dim, 0, seq_len, nullptr);
    qwen4_idx_pool(d_ring, ring_rows, d_pool, d_knorm, idx_dim, n_rot, theta_scale, kpool, 0, seq_len, eps, nullptr);
    qwen4_idx_score(d_iq, d_pool, d_score, score_stride, idx_dim, idx_h, kpool, seq_len - 1, 1, nullptr);
    idx_select(d_score, score_stride, d_sel, sel_stride, n_top, kpool, seq_len - 1, 1, nullptr);
    qwen4_attend_sparse(d_qatt, d_kc, d_vc, d_sel, sel_stride, n_top, kpool, seq_len - 1, 1, d_att, head_dim, n_head,
                        kv_heads, attn_scale, nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> got_pool(n_pools * idx_dim), got_score(n_pools), got_att(ref_att.size()), got_att_sp(ref_att.size());
    ck(cudaMemcpy(got_pool.data(), d_pool, got_pool.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_score.data(), d_score, n_pools * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_att.data(), d_att, got_att.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    qwen4_attend_sparse(d_qatt, d_kc, d_vc, d_sel, sel_stride, n_top, kpool, seq_len - 1, 1, d_att, head_dim, n_head,
                        kv_heads, attn_scale, nullptr, d_tmp);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(got_att_sp.data(), d_att, got_att_sp.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    cudaFree(d_tmp);

    check_close("qwen4_idx_pool", got_pool, ref_pool, 1e-5);
    check_close("qwen4_idx_score", got_score, ref_score, 1e-5);
    check_close("qwen4_attend_sparse", got_att, ref_att, 1e-5);
    check_close("qwen4_attend_sparse_splitkv", got_att_sp, ref_att, 1e-5);

    // Loop summary test
    const int rows = 3, hc = 4, n_embd = 64, n_core = 4, core_idx = 2;
    std::vector<float> r(rows * hc * n_embd);
    for (auto& v : r) v = dist(rng);
    std::vector<double> ref_sum(rows * n_embd);
    for (int t = 0; t < rows; ++t) {
        double ss = 0.0;
        for (int i = 0; i < n_embd; ++i) {
            double m = 0.0;
            for (int s = 0; s < hc; ++s) m += r[(t * hc + s) * n_embd + i];
            m /= hc;
            ref_sum[t * n_embd + i] = m;
            ss += m * m;
        }
        double inv = 1.0 / std::sqrt(ss / n_embd + eps);
        for (int i = 0; i < n_embd; ++i) ref_sum[t * n_embd + i] *= inv;
    }
    float *d_r, *d_stk;
    ck(cudaMalloc(&d_r, r.size() * 4), "m");
    ck(cudaMalloc(&d_stk, rows * n_core * n_embd * 4), "m");
    ck(cudaMemcpy(d_r, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d");
    qwen4_loop_store_summary(d_r, d_stk, n_embd, hc, n_core, core_idx, rows, eps, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<float> stk(rows * n_core * n_embd), got_sum(rows * n_embd);
    ck(cudaMemcpy(stk.data(), d_stk, stk.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < n_embd; ++i) got_sum[t * n_embd + i] = stk[(t * n_core + core_idx) * n_embd + i];
    check_close("qwen4_loop_store_summary", got_sum, ref_sum, 1e-5);

    cudaFree(d_kraw); cudaFree(d_ring); cudaFree(d_pool); cudaFree(d_knorm); cudaFree(d_iq);
    cudaFree(d_score); cudaFree(d_sel); cudaFree(d_qatt); cudaFree(d_att); cudaFree(d_kc);
    cudaFree(d_vc); cudaFree(d_r); cudaFree(d_stk);
}

static void test_kv_quant() {
    std::mt19937 rng(777);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    const int seq_len = 24, kv_heads = 2, n_head = 16, head_dim = 256, kpool = 4, n_top = 4;
    const int kv_width = kv_heads * head_dim;
    const float attn_scale = 1.0f / std::sqrt(float(head_dim));
    static constexpr int8_t kIQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    std::vector<float> kf(seq_len * kv_width), vf(seq_len * kv_width), qf(n_head * head_dim);
    for (auto& v : kf) v = ndist(rng);
    for (auto& v : vf) v = ndist(rng);
    for (auto& v : qf) v = ndist(rng) * 0.5f;

    std::vector<int32_t> sel(n_top * kpool + (seq_len % kpool));
    for (size_t i = 0; i < sel.size(); ++i) sel[i] = static_cast<int32_t>(i);

    float *d_kf, *d_vf, *d_q, *d_score, *d_out, *d_tmp;
    int32_t* d_sel;
    ck(cudaMalloc(&d_kf, kf.size() * 4), "m");
    ck(cudaMalloc(&d_vf, vf.size() * 4), "m");
    ck(cudaMalloc(&d_q, qf.size() * 4), "m");
    ck(cudaMalloc(&d_score, n_head * seq_len * 4 * 4), "m");
    ck(cudaMalloc(&d_out, qf.size() * 4), "m");
    ck(cudaMalloc(&d_tmp, qwen4_sparse_work_floats(n_head, head_dim) * 4), "m");
    ck(cudaMalloc(&d_sel, sel.size() * 4), "m");
    ck(cudaMemcpy(d_kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_q, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "h2d");

    auto dequant_host = [&](const std::vector<int8_t>& codes, const std::vector<uint16_t>& scales, int kind) {
        std::vector<double> out(seq_len * kv_width);
        for (size_t i = 0; i < out.size(); ++i) {
            const double d = static_cast<double>(__half2float(__ushort_as_half(scales[i >> 5])));
            if (kind == 1) {
                out[i] = static_cast<double>(codes[i]) * d;
            } else {
                const uint8_t b = reinterpret_cast<const uint8_t*>(codes.data())[i >> 1];
                const int nib = (i & 1) ? (b >> 4) : (b & 0x0f);
                out[i] = static_cast<double>(kind == 2 ? (nib - 8) : kIQ4[nib]) * d;
            }
        }
        return out;
    };

    const char* names[4] = {"", "q8_0", "q4_0", "iq4_nl"};
    double mse_q4 = 0.0, mse_iq4 = 0.0;
    for (int kind = 1; kind <= 3; ++kind) {
        const size_t cbytes = (kind == 1 ? size_t(kv_width) : size_t(kv_width / 2)) * seq_len;
        const size_t scount = size_t(kv_width / 32) * seq_len;
        int8_t *d_kc, *d_vc;
        uint16_t *d_ks, *d_vs;
        ck(cudaMalloc(&d_kc, cbytes), "m");
        ck(cudaMalloc(&d_vc, cbytes), "m");
        ck(cudaMalloc(&d_ks, scount * 2), "m");
        ck(cudaMalloc(&d_vs, scount * 2), "m");

        store_kv_q(d_kf, d_kc, d_ks, kv_width, 0, seq_len, kind, nullptr);
        store_kv_q(d_vf, d_vc, d_vs, kv_width, 0, seq_len, kind, nullptr);
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<int8_t> h_kc(cbytes), h_vc(cbytes);
        std::vector<uint16_t> h_ks(scount), h_vs(scount);
        ck(cudaMemcpy(h_kc.data(), d_kc, cbytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(h_vc.data(), d_vc, cbytes, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(h_ks.data(), d_ks, scount * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(h_vs.data(), d_vs, scount * 2, cudaMemcpyDeviceToHost), "d2h");
        auto kd = dequant_host(h_kc, h_ks, kind);
        auto vd = dequant_host(h_vc, h_vs, kind);

        double mse = 0.0;
        for (size_t i = 0; i < kf.size(); ++i) {
            const double diff = kd[i] - kf[i];
            mse += diff * diff;
        }
        mse /= double(kf.size());
        if (kind == 2) mse_q4 = mse;
        if (kind == 3) mse_iq4 = mse;

        // Dense attend() reference against exact dequantized K/V
        std::vector<double> ref_dense(n_head * head_dim, 0.0);
        for (int h = 0; h < n_head; ++h) {
            const int g = h / (n_head / kv_heads);
            std::vector<double> sc(seq_len);
            double mx = -1e30;
            for (int r = 0; r < seq_len; ++r) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += qf[h * head_dim + d] * kd[(r * kv_heads + g) * head_dim + d];
                sc[r] = dot * attn_scale;
                mx = std::max(mx, sc[r]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int r = 0; r < seq_len; ++r) acc += (sc[r] / sum) * vd[(r * kv_heads + g) * head_dim + d];
                ref_dense[h * head_dim + d] = acc;
            }
        }

        const Kvq8 kq{d_kc, d_ks, kind}, vq{d_vc, d_vs, kind};
        attend(d_q, nullptr, nullptr, seq_len - 1, 1, d_score, 1, d_out, head_dim, n_head, kv_heads, attn_scale,
               nullptr, 0, 0, false, nullptr, 0, 0, kq, vq);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got_dense(qf.size());
        ck(cudaMemcpy(got_dense.data(), d_out, got_dense.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        check_close((std::string("kv_dense_") + names[kind]).c_str(), got_dense, ref_dense, 1e-4);

        // Sparse qwen4_attend_sparse() reference against exact dequantized K/V
        const int n_sel = n_top * kpool + (seq_len % kpool);
        std::vector<double> ref_sparse(n_head * head_dim, 0.0);
        for (int h = 0; h < n_head; ++h) {
            const int g = h / (n_head / kv_heads);
            std::vector<double> sc(n_sel);
            double mx = -1e30;
            for (int j = 0; j < n_sel; ++j) {
                const int r = sel[j];
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) dot += qf[h * head_dim + d] * kd[(r * kv_heads + g) * head_dim + d];
                sc[j] = dot * attn_scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); sum += s; }
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < n_sel; ++j) acc += (sc[j] / sum) * vd[(sel[j] * kv_heads + g) * head_dim + d];
                ref_sparse[h * head_dim + d] = acc;
            }
        }
        qwen4_attend_sparse(d_q, nullptr, nullptr, d_sel, static_cast<int>(sel.size()), n_top, kpool, seq_len - 1, 1,
                            d_out, head_dim, n_head, kv_heads, attn_scale, nullptr, d_tmp, nullptr, kq, vq);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got_sparse(qf.size());
        ck(cudaMemcpy(got_sparse.data(), d_out, got_sparse.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        check_close((std::string("kv_sparse_") + names[kind]).c_str(), got_sparse, ref_sparse, 1e-4);

        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    }
    if (mse_iq4 < mse_q4) {
        std::printf("PASS kv_iq4_nl_beats_q4_0               iq4_mse=%.5f < q4_mse=%.5f\n", mse_iq4, mse_q4);
        ++g_pass;
    } else {
        std::printf("FAIL kv_iq4_nl_beats_q4_0               iq4_mse=%.5f >= q4_mse=%.5f\n", mse_iq4, mse_q4);
        ++g_fail;
    }

    cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_q); cudaFree(d_score);
    cudaFree(d_out); cudaFree(d_tmp); cudaFree(d_sel);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, 4);
    return x;
}

static void check_bytes_eq(const char* name, const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref) {
    size_t diffs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) ++diffs;
    }
    if (diffs == 0) {
        std::printf("PASS %-36s bitwise-exact (%zu bytes)\n", name, got.size());
        ++g_pass;
    } else {
        std::printf("FAIL %-36s %zu / %zu bytes differ\n", name, diffs, got.size());
        ++g_fail;
    }
}

static void test_fused_turbo() {
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. Fused GR write_norm_quant + down/up BF16 + Q8_1 parity + self-resetting q8_cnt
    {
        const int rows = 3, hc = 4, n_embd = 128, hc_lr = 64, hc_dim = hc * n_embd;
        const float eps = 1e-6f;
        std::vector<float> r(rows * hc_dim), bo(rows * n_embd), prev_inj(rows * hc), wn(hc_dim);
        for (auto& v : r) v = nd(rng);
        for (auto& v : bo) v = nd(rng);
        for (auto& v : prev_inj) v = nd(rng);
        for (auto& v : wn) v = 1.0f + 0.1f * nd(rng);

        std::vector<float> r_ref = r, xn_ref(rows * hc_dim);
        for (int t = 0; t < rows; ++t) {
            for (int c = 0; c < hc; ++c) {
                const float gw = 2.0f / (1.0f + std::exp(-prev_inj[t * hc + c] / float(hc)));
                double ss = 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    const size_t idx = (size_t(t) * hc + c) * n_embd + d;
                    r_ref[idx] = std::fma(bo[size_t(t) * n_embd + d], gw, r_ref[idx]);
                    ss += double(r_ref[idx]) * double(r_ref[idx]);
                }
                const double inv = 1.0 / std::sqrt(ss / n_embd + eps);
                for (int d = 0; d < n_embd; ++d) {
                    const size_t idx = (size_t(t) * hc + c) * n_embd + d;
                    xn_ref[idx] = float(double(r_ref[idx]) * inv * double(wn[size_t(c) * n_embd + d]));
                }
            }
        }

        // BF16 weights for down(+inject) [hc_lr + hc, hc_dim] and up [hc_dim, hc_lr]
        std::vector<uint16_t> w_down((hc_lr + hc) * hc_dim), w_up(hc_dim * hc_lr);
        for (auto& w : w_down) w = f32_to_bf16(nd(rng) * 0.2f);
        for (auto& w : w_up) w = f32_to_bf16(nd(rng) * 0.2f);

        std::vector<double> lo_ref(rows * hc_lr, 0.0), inj_ref(rows * hc, 0.0), mix_ref(rows * n_embd, 0.0);
        for (int t = 0; t < rows; ++t) {
            for (int o = 0; o < hc_lr + hc; ++o) {
                double s = 0.0;
                for (int i = 0; i < hc_dim; ++i)
                    s += double(bf16_to_f32_host(w_down[size_t(o) * hc_dim + i])) * double(xn_ref[size_t(t) * hc_dim + i]);
                if (o < hc_lr) {
                    const double v = s / hc;
                    lo_ref[size_t(t) * hc_lr + o] = v / (1.0 + std::exp(-v));
                } else {
                    inj_ref[size_t(t) * hc + (o - hc_lr)] = s;
                }
            }
            for (int d = 0; d < n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < hc; ++c) {
                    double g = 0.0;
                    const size_t wrow = size_t(c) * n_embd + d;
                    for (int k = 0; k < hc_lr; ++k)
                        g += double(bf16_to_f32_host(w_up[wrow * hc_lr + k])) * lo_ref[size_t(t) * hc_lr + k];
                    acc += double(xn_ref[(size_t(t) * hc + c) * n_embd + d]) / (1.0 + std::exp(-g));
                }
                mix_ref[size_t(t) * n_embd + d] = acc / hc;
            }
        }

        float *d_r, *d_bo, *d_pinj, *d_wn, *d_xn, *d_lo, *d_inj, *d_mix;
        uint16_t *d_wd, *d_wu;
        void *d_lo_xq, *d_mix_xq, *d_mix_xq_ref;
        unsigned* d_cnt;
        const size_t lo_q8_b = size_t(rows) * strata::kernels::native_q8_1_bytes(hc_lr);
        const size_t mix_q8_b = size_t(rows) * strata::kernels::native_q8_1_bytes(n_embd);
        ck(cudaMalloc(&d_r, r.size() * 4), "m");
        ck(cudaMalloc(&d_bo, bo.size() * 4), "m");
        ck(cudaMalloc(&d_pinj, prev_inj.size() * 4), "m");
        ck(cudaMalloc(&d_wn, wn.size() * 4), "m");
        ck(cudaMalloc(&d_xn, xn_ref.size() * 4), "m");
        ck(cudaMalloc(&d_lo, rows * hc_lr * 4), "m");
        ck(cudaMalloc(&d_inj, rows * hc * 4), "m");
        ck(cudaMalloc(&d_mix, rows * n_embd * 4), "m");
        ck(cudaMalloc(&d_wd, w_down.size() * 2), "m");
        ck(cudaMalloc(&d_wu, w_up.size() * 2), "m");
        ck(cudaMalloc(&d_lo_xq, lo_q8_b), "m");
        ck(cudaMalloc(&d_mix_xq, mix_q8_b), "m");
        ck(cudaMalloc(&d_mix_xq_ref, mix_q8_b), "m");
        ck(cudaMalloc(&d_cnt, (std::max(hc_lr, n_embd) / 32) * sizeof(unsigned)), "m");
        ck(cudaMemset(d_cnt, 0, (std::max(hc_lr, n_embd) / 32) * sizeof(unsigned)), "z");
        ck(cudaMemcpy(d_r, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_pinj, prev_inj.data(), prev_inj.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wd, w_down.data(), w_down.size() * 2, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_wu, w_up.data(), w_up.size() * 2, cudaMemcpyHostToDevice), "h2d");

        q4_gr_write_norm_quant(d_r, d_bo, d_pinj, d_wn, d_xn, nullptr, n_embd, hc, rows, eps, stream);
        const bool ok_d = q4_gr_down_silu_quant(30, d_wd, nullptr, d_xn, d_lo, d_lo_xq, d_inj, d_cnt,
                                                hc_dim, hc_lr, hc, true, rows, stream);
        const bool ok_u = q4_gr_up_gate_mean_quant(30, d_wu, nullptr, d_lo, d_xn, d_mix, d_mix_xq, d_cnt,
                                                   n_embd, hc, hc_lr, rows, stream);
        strata::kernels::native_quantize_q8_1(d_mix, d_mix_xq_ref, n_embd, rows, stream);
        ck(cudaStreamSynchronize(stream), "sync");

        std::vector<float> got_lo(rows * hc_lr), got_inj(rows * hc), got_mix(rows * n_embd);
        std::vector<uint8_t> got_q8(mix_q8_b), ref_q8(mix_q8_b);
        ck(cudaMemcpy(got_lo.data(), d_lo, got_lo.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_inj.data(), d_inj, got_inj.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_mix.data(), d_mix, got_mix.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_q8.data(), d_mix_xq, mix_q8_b, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(ref_q8.data(), d_mix_xq_ref, mix_q8_b, cudaMemcpyDeviceToHost), "d2h");
        if (!ok_d || !ok_u) { std::printf("FAIL q4_gr_bf16_dispatch\n"); ++g_fail; }
        check_close("q4_gr_down_silu_bf16", got_lo, lo_ref, 1e-4);
        check_close("q4_gr_down_inject_bf16", got_inj, inj_ref, 1e-4);
        check_close("q4_gr_up_gate_mean_bf16", got_mix, mix_ref, 1e-4);
        check_bytes_eq("q4_gr_up_q8_1_parity", got_q8, ref_q8);

        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_pinj); cudaFree(d_wn); cudaFree(d_xn);
        cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_mix); cudaFree(d_wd); cudaFree(d_wu);
        cudaFree(d_lo_xq); cudaFree(d_mix_xq); cudaFree(d_mix_xq_ref); cudaFree(d_cnt);
    }

    // 2. Fused GDN decode (conv+l2+gates+state+out+Q8_1) vs conv4_silu + gdn_step
    {
        const int rows = 3, s_dim = 128, k_heads = 2, v_heads = 4;
        const int conv_dim = (2 * k_heads + v_heads) * s_dim;
        const int d_inner = v_heads * s_dim;
        const float eps = 1e-6f;
        std::vector<float> qkvg(rows * (conv_dim + d_inner)), ba(rows * 2 * v_heads);
        std::vector<float> cw(conv_dim * 4), past(conv_dim * 3), dt(v_heads), a(v_heads);
        std::vector<float> st(v_heads * s_dim * s_dim), onorm(s_dim);
        for (auto& v : qkvg) v = nd(rng) * 0.3f;
        for (auto& v : ba) v = nd(rng) * 0.3f;
        for (auto& v : cw) v = nd(rng) * 0.2f;
        for (auto& v : past) v = nd(rng) * 0.2f;
        for (auto& v : dt) v = nd(rng) * 0.1f;
        for (auto& v : a) v = -std::fabs(nd(rng)) - 0.1f;
        for (auto& v : st) v = nd(rng) * 0.05f;
        for (auto& v : onorm) v = 1.0f + 0.1f * nd(rng);

        std::vector<float> proj(rows * conv_dim), z(rows * d_inner), alpha(rows * v_heads), beta(rows * v_heads);
        for (int t = 0; t < rows; ++t) {
            std::memcpy(proj.data() + t * conv_dim, qkvg.data() + t * (conv_dim + d_inner), conv_dim * 4);
            std::memcpy(z.data() + t * d_inner, qkvg.data() + t * (conv_dim + d_inner) + conv_dim, d_inner * 4);
            std::memcpy(beta.data() + t * v_heads, ba.data() + t * 2 * v_heads, v_heads * 4);
            std::memcpy(alpha.data() + t * v_heads, ba.data() + t * 2 * v_heads + v_heads, v_heads * 4);
        }

        float *d_qkvg, *d_ba, *d_cw, *d_p1, *d_p2, *d_dt, *d_a, *d_s1, *d_s2, *d_on;
        float *d_proj, *d_z, *d_qkv, *d_al, *d_be, *d_o1, *d_o2;
        void *d_oq1, *d_oq2;
        const size_t oq_b = size_t(rows) * strata::kernels::native_q8_1_bytes(d_inner);
        ck(cudaMalloc(&d_qkvg, qkvg.size() * 4), "m"); ck(cudaMalloc(&d_ba, ba.size() * 4), "m");
        ck(cudaMalloc(&d_cw, cw.size() * 4), "m"); ck(cudaMalloc(&d_p1, past.size() * 4), "m");
        ck(cudaMalloc(&d_p2, past.size() * 4), "m"); ck(cudaMalloc(&d_dt, dt.size() * 4), "m");
        ck(cudaMalloc(&d_a, a.size() * 4), "m"); ck(cudaMalloc(&d_s1, st.size() * 4), "m");
        ck(cudaMalloc(&d_s2, st.size() * 4), "m"); ck(cudaMalloc(&d_on, onorm.size() * 4), "m");
        ck(cudaMalloc(&d_proj, proj.size() * 4), "m"); ck(cudaMalloc(&d_z, z.size() * 4), "m");
        ck(cudaMalloc(&d_qkv, proj.size() * 4), "m"); ck(cudaMalloc(&d_al, alpha.size() * 4), "m");
        ck(cudaMalloc(&d_be, beta.size() * 4), "m"); ck(cudaMalloc(&d_o1, z.size() * 4), "m");
        ck(cudaMalloc(&d_o2, z.size() * 4), "m"); ck(cudaMalloc(&d_oq1, oq_b), "m"); ck(cudaMalloc(&d_oq2, oq_b), "m");
        ck(cudaMemcpy(d_qkvg, qkvg.data(), qkvg.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_ba, ba.data(), ba.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_cw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_p1, past.data(), past.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_p2, past.data(), past.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_dt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_a, a.data(), a.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_s1, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_s2, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_on, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_proj, proj.data(), proj.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_z, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_al, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_be, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice), "h2d");

        conv4_silu(d_proj, d_p1, d_cw, d_qkv, conv_dim, rows, stream);
        gdn_step(d_qkv, d_al, d_be, d_dt, d_a, d_s1, d_z, d_on, d_o1, s_dim, v_heads, k_heads, rows, eps, stream,
                 nullptr, 0, 0, true);
        strata::kernels::native_quantize_q8_1(d_o1, d_oq1, d_inner, rows, stream);

        q4_gdn_decode_fused(d_qkvg, d_ba, d_cw, d_p2, d_qkv, d_al, d_be, d_dt, d_a, d_s2, d_on,
                            d_o2, d_oq2, s_dim, v_heads, k_heads, rows, eps, stream);
        ck(cudaStreamSynchronize(stream), "sync");

        std::vector<float> o1(z.size()), o2(z.size());
        ck(cudaMemcpy(o1.data(), d_o1, o1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(o2.data(), d_o2, o2.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        std::vector<double> o1d(o1.begin(), o1.end());
        check_close("q4_gdn_decode_fused", o2, o1d, 1e-5);

        cudaFree(d_qkvg); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_p1); cudaFree(d_p2);
        cudaFree(d_dt); cudaFree(d_a); cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_on);
        cudaFree(d_proj); cudaFree(d_z); cudaFree(d_qkv); cudaFree(d_al); cudaFree(d_be);
        cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_oq1); cudaFree(d_oq2);
    }

    // 3. Fused SwiGLU Q8_1 (shared + routed), mul_sigmoid_q8_1, moe_combine_gr_write
    {
        const int rows = 2, n = 128, n_used = 4, hc = 4;
        std::vector<float> g(rows * n), u(rows * n), gu(rows * 2 * n);
        for (int t = 0; t < rows; ++t) {
            for (int i = 0; i < n; ++i) {
                g[t * n + i] = nd(rng);
                u[t * n + i] = nd(rng);
                gu[t * 2 * n + i] = g[t * n + i];
                gu[t * 2 * n + n + i] = u[t * n + i];
            }
        }
        const size_t q8_b = size_t(rows) * strata::kernels::native_q8_1_bytes(n);
        float *d_g, *d_u, *d_gu, *d_h;
        void *d_q1, *d_q2, *d_q3;
        ck(cudaMalloc(&d_g, g.size() * 4), "m"); ck(cudaMalloc(&d_u, u.size() * 4), "m");
        ck(cudaMalloc(&d_gu, gu.size() * 4), "m"); ck(cudaMalloc(&d_h, g.size() * 4), "m");
        ck(cudaMalloc(&d_q1, q8_b), "m"); ck(cudaMalloc(&d_q2, q8_b), "m"); ck(cudaMalloc(&d_q3, q8_b), "m");
        ck(cudaMemcpy(d_g, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_u, u.data(), u.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_gu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice), "h2d");

        swiglu_clamp(d_g, d_u, d_h, rows * n, 7.0f, stream);
        strata::kernels::native_quantize_q8_1(d_h, d_q1, n, rows, stream);
        q4_swiglu_clamp_q8_1(d_g, d_u, d_q2, n, rows, 7.0f, stream);
        swiglu_clamp_q8_rows(d_gu, d_q3, n, rows, 7.0f, stream);
        ck(cudaStreamSynchronize(stream), "sync");
        std::vector<uint8_t> b1(q8_b), b2(q8_b), b3(q8_b);
        ck(cudaMemcpy(b1.data(), d_q1, q8_b, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b2.data(), d_q2, q8_b, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b3.data(), d_q3, q8_b, cudaMemcpyDeviceToHost), "d2h");
        check_bytes_eq("q4_swiglu_clamp_q8_1", b2, b1);
        check_bytes_eq("swiglu_clamp_q8_rows", b3, b1);

        // q4_moe_combine_gr_write
        std::vector<float> r(rows * hc * n), fo(rows * n), sg(rows), d_exp(rows * n_used * n);
        std::vector<float> w_exp(rows * n_used), inj(rows * hc);
        for (auto& v : r) v = nd(rng);
        for (auto& v : fo) v = nd(rng);
        for (auto& v : sg) v = nd(rng);
        for (auto& v : d_exp) v = nd(rng);
        for (auto& v : w_exp) v = std::fabs(nd(rng));
        for (auto& v : inj) v = nd(rng);
        std::vector<double> r_ref(r.begin(), r.end());
        for (int t = 0; t < rows; ++t) {
            for (int i = 0; i < n; ++i) {
                double f = double(fo[t * n + i]) / (1.0 + std::exp(-double(sg[t])));
                for (int k = 0; k < n_used; ++k)
                    f += double(w_exp[t * n_used + k]) * double(d_exp[(t * n_used + k) * n + i]);
                for (int c = 0; c < hc; ++c) {
                    const double gw = 2.0 / (1.0 + std::exp(-double(inj[t * hc + c]) / hc));
                    r_ref[(size_t(t) * hc + c) * n + i] += f * gw;
                }
            }
        }
        float *d_r, *d_fo, *d_sg, *d_de, *d_we, *d_ij;
        ck(cudaMalloc(&d_r, r.size() * 4), "m"); ck(cudaMalloc(&d_fo, fo.size() * 4), "m");
        ck(cudaMalloc(&d_sg, sg.size() * 4), "m"); ck(cudaMalloc(&d_de, d_exp.size() * 4), "m");
        ck(cudaMalloc(&d_we, w_exp.size() * 4), "m"); ck(cudaMalloc(&d_ij, inj.size() * 4), "m");
        ck(cudaMemcpy(d_r, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_fo, fo.data(), fo.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_de, d_exp.data(), d_exp.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_we, w_exp.data(), w_exp.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_ij, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice), "h2d");
        q4_moe_combine_gr_write(d_r, d_fo, d_sg, d_de, d_we, nullptr, nullptr, d_ij, nullptr, 0, n, n_used, hc, rows, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> got_r(r.size());
        ck(cudaMemcpy(got_r.data(), d_r, r.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        check_close("q4_moe_combine_gr_write", got_r, r_ref, 1e-5);

        cudaFree(d_g); cudaFree(d_u); cudaFree(d_gu); cudaFree(d_h);
        cudaFree(d_q1); cudaFree(d_q2); cudaFree(d_q3);
        cudaFree(d_r); cudaFree(d_fo); cudaFree(d_sg); cudaFree(d_de); cudaFree(d_we); cudaFree(d_ij);
    }

    // 4. Tiled QSA indexer score + coalesced top-k
    {
        const int rows = 20, idx_heads = 4, idx_dim = 128, kpool = 4, max_blocks = 80, top_blocks = 12;
        const int64_t pos = 260;
        std::vector<float> iq(rows * idx_heads * idx_dim), pool(max_blocks * idx_dim);
        for (auto& v : iq) v = nd(rng);
        for (auto& v : pool) v = nd(rng);
        float *d_iq, *d_pool, *d_sc;
        int32_t* d_sel;
        const int sel_cap = top_blocks * kpool + kpool;
        ck(cudaMalloc(&d_iq, iq.size() * 4), "m"); ck(cudaMalloc(&d_pool, pool.size() * 4), "m");
        ck(cudaMalloc(&d_sc, rows * max_blocks * 4), "m"); ck(cudaMalloc(&d_sel, rows * sel_cap * 4), "m");
        ck(cudaMemcpy(d_iq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_pool, pool.data(), pool.size() * 4, cudaMemcpyHostToDevice), "h2d");

        q4_qsa_score(d_iq, d_pool, d_sc, max_blocks, max_blocks, idx_heads, idx_dim, kpool, pos, rows, nullptr);
        q4_qsa_topk(d_sc, max_blocks, d_sel, sel_cap, nullptr, top_blocks, kpool, pos, rows, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<float> sc(rows * max_blocks);
        std::vector<int32_t> sel(rows * sel_cap);
        ck(cudaMemcpy(sc.data(), d_sc, sc.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(sel.data(), d_sel, sel.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        const double inv_sd = 1.0 / std::sqrt(double(idx_dim));
        double max_err = 0.0;
        for (int t = 0; t < rows; ++t) {
            const int nv = int((pos + t + 1) / kpool);
            for (int b = 0; b < nv; ++b) {
                double tot = 0.0;
                for (int h = 0; h < idx_heads; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < idx_dim; ++d)
                        dot += double(iq[(t * idx_heads + h) * idx_dim + d]) * double(pool[b * idx_dim + d]);
                    if (dot > 0.0) tot += dot;
                }
                max_err = std::max(max_err, std::fabs(double(sc[t * max_blocks + b]) - tot * inv_sd));
            }
        }
        if (max_err <= 1e-4) {
            std::printf("PASS %-36s max_err=%.3e\n", "q4_qsa_score_tiled", max_err);
            ++g_pass;
        } else {
            std::printf("FAIL %-36s max_err=%.3e\n", "q4_qsa_score_tiled", max_err);
            ++g_fail;
        }
        // Verify top-k emits strictly ascending block cells + tail cells
        bool topk_ok = true;
        for (int t = 0; t < rows; ++t) {
            const int n_sel = top_blocks * kpool + int((pos + t + 1) % kpool);
            for (int j = 1; j < n_sel; ++j) {
                if (sel[t * sel_cap + j] <= sel[t * sel_cap + j - 1]) topk_ok = false;
            }
        }
        if (topk_ok) {
            std::printf("PASS %-36s ascending & complete\n", "q4_qsa_topk_coal");
            ++g_pass;
        } else {
            std::printf("FAIL %-36s invalid selection order\n", "q4_qsa_topk_coal");
            ++g_fail;
        }
        cudaFree(d_iq); cudaFree(d_pool); cudaFree(d_sc); cudaFree(d_sel);
    }

    // 5. Planar Q4_0 Draft LM Head pack + gemv + likeliest_remap
    {
        const int n_in = 256, src_rows = 64, out_rows = 32;
        std::vector<float> head_f32(src_rows * n_in), x(n_in);
        for (auto& v : head_f32) v = nd(rng) * 0.25f;
        for (auto& v : x) v = nd(rng);
        // Make row 17 (mapped from vocab[5]) strongly dominant so argmax is unambiguous
        const int win_slot = 5, win_tok = 17;
        for (int i = 0; i < n_in; ++i) head_f32[win_tok * n_in + i] = x[i] * 0.5f;
        std::vector<int32_t> vocab(out_rows);
        for (int i = 0; i < out_rows; ++i) vocab[i] = (i == win_slot) ? win_tok : (i * 2 + (i >= 9 ? 1 : 0)) % src_rows;
        vocab[win_slot] = win_tok;

        float *d_src, *d_x, *d_y;
        int32_t* d_voc;
        void *d_q4, *d_act;
        Likeliest* d_out;
        ck(cudaMalloc(&d_src, head_f32.size() * 4), "m");
        ck(cudaMalloc(&d_x, x.size() * 4), "m");
        ck(cudaMalloc(&d_y, out_rows * 4), "m");
        ck(cudaMalloc(&d_voc, vocab.size() * 4), "m");
        ck(cudaMalloc(&d_q4, q4_draft_head_bytes(n_in, out_rows)), "m");
        ck(cudaMalloc(&d_act, q4_draft_head_act_bytes(n_in, 1)), "m");
        ck(cudaMalloc(&d_out, sizeof(Likeliest)), "m");
        ck(cudaMemcpy(d_src, head_f32.data(), head_f32.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_voc, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice), "h2d");

        q4_draft_head_pack(d_src, 0u, n_in, src_rows, d_voc, out_rows, d_q4, nullptr);
        q4_draft_head_gemv(d_q4, d_x, d_act, d_y, n_in, out_rows, 1, 1.0f, nullptr);
        q4_likeliest_remap(d_y, out_rows, d_voc, d_out, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        Likeliest res{};
        ck(cudaMemcpy(&res, d_out, sizeof(Likeliest), cudaMemcpyDeviceToHost), "d2h");
        if (res.token == win_tok && res.prob > 0.9f) {
            std::printf("PASS %-36s token=%d prob=%.4f\n", "q4_draft_head_pack_gemv_remap", res.token, res.prob);
            ++g_pass;
        } else {
            std::printf("FAIL %-36s got token=%d (want %d) prob=%.4f\n", "q4_draft_head_pack_gemv_remap",
                        res.token, win_tok, res.prob);
            ++g_fail;
        }
        cudaFree(d_src); cudaFree(d_x); cudaFree(d_y); cudaFree(d_voc);
        cudaFree(d_q4); cudaFree(d_act); cudaFree(d_out);
    }

    // 6. Fast QSA sparse attention (q4_qsa_attend) vs qwen4_attend_sparse:
    //    FP16 + Q8_0 KV, decode (rows=3, split-K) + prefill (rows=20, batch G8).
    {
        const int n_head = 16, n_kv = 2, dim = 256, kv_w = n_kv * dim;
        const int seq_len = 260, kpool = 4, top_blocks = 32;
        const int sel_cap = top_blocks * kpool + kpool;
        const float attn_scale = 1.0f / std::sqrt(float(dim));
        std::vector<float> kf(size_t(seq_len) * kv_w), vf(size_t(seq_len) * kv_w);
        std::vector<uint16_t> kh(kf.size()), vh(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) {
            kf[i] = nd(rng) * 0.5f;
            vf[i] = nd(rng) * 0.5f;
            kh[i] = __half_as_ushort(__float2half(kf[i]));
            vh[i] = __half_as_ushort(__float2half(vf[i]));
        }

        float *d_kf, *d_vf;
        uint16_t *d_kh, *d_vh, *d_ks, *d_vs;
        int8_t *d_kc, *d_vc;
        const size_t cbytes = size_t(seq_len) * kv_w;
        const size_t scount = size_t(seq_len) * (kv_w / 32);
        ck(cudaMalloc(&d_kf, kf.size() * 4), "m"); ck(cudaMalloc(&d_vf, vf.size() * 4), "m");
        ck(cudaMalloc(&d_kh, kh.size() * 2), "m"); ck(cudaMalloc(&d_vh, vh.size() * 2), "m");
        ck(cudaMalloc(&d_kc, cbytes), "m");        ck(cudaMalloc(&d_vc, cbytes), "m");
        ck(cudaMalloc(&d_ks, scount * 2), "m");    ck(cudaMalloc(&d_vs, scount * 2), "m");
        ck(cudaMemcpy(d_kf, kf.data(), kf.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_vf, vf.data(), vf.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_kh, kh.data(), kh.size() * 2, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_vh, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice), "h2d");
        store_kv_q(d_kf, d_kc, d_ks, kv_w, 0, seq_len, 1, stream);
        store_kv_q(d_vf, d_vc, d_vs, kv_w, 0, seq_len, 1, stream);

        const Kvq8 kq8{d_kc, d_ks, 1}, vq8{d_vc, d_vs, 1};
        const Kvq8 noq{};

        const int row_cases[2] = {3, 20};
        for (int rc = 0; rc < 2; ++rc) {
            const int rows = row_cases[rc];
            const int64_t pos = seq_len - rows;
            std::vector<float> qf(size_t(rows) * n_head * dim);
            for (auto& v : qf) v = nd(rng) * 0.5f;
            std::vector<int32_t> sel(size_t(rows) * sel_cap, 0), cnt(rows, 0);
            for (int t = 0; t < rows; ++t) {
                const int64_t p = pos + t;
                const int n_tail = int((p + 1) % kpool);
                const int n_sel = top_blocks * kpool + n_tail;
                cnt[t] = n_sel;
                // Deterministic strictly ascending selected blocks + tail
                for (int b = 0; b < top_blocks; ++b) {
                    const int blk = b * 2;
                    for (int s = 0; s < kpool; ++s) sel[size_t(t) * sel_cap + b * kpool + s] = blk * kpool + s;
                }
                const int tail_start = int(((p + 1) / kpool) * kpool);
                for (int s = 0; s < n_tail; ++s) sel[size_t(t) * sel_cap + top_blocks * kpool + s] = tail_start + s;
            }

            float *d_q, *d_ref, *d_got, *d_tmp, *d_part;
            int32_t *d_sel, *d_cnt;
            const size_t part_floats = q4_qsa_attend_part_floats(rows, n_head, sel_cap, dim);
            ck(cudaMalloc(&d_q, qf.size() * 4), "m");
            ck(cudaMalloc(&d_ref, qf.size() * 4), "m");
            ck(cudaMalloc(&d_got, qf.size() * 4), "m");
            ck(cudaMalloc(&d_tmp, qwen4_sparse_work_floats(n_head, dim) * 4), "m");
            ck(cudaMalloc(&d_part, std::max<size_t>(1, part_floats) * 4), "m");
            ck(cudaMalloc(&d_sel, sel.size() * 4), "m");
            ck(cudaMalloc(&d_cnt, cnt.size() * 4), "m");
            ck(cudaMemcpy(d_q, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "h2d");
            ck(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "h2d");
            ck(cudaMemcpy(d_cnt, cnt.data(), cnt.size() * 4, cudaMemcpyHostToDevice), "h2d");

            for (int use_q8 = 0; use_q8 < 2; ++use_q8) {
                qwen4_attend_sparse(d_q, use_q8 ? nullptr : d_kh, use_q8 ? nullptr : d_vh,
                                    d_sel, sel_cap, top_blocks, kpool, pos, rows, d_ref,
                                    dim, n_head, n_kv, attn_scale, stream, d_tmp, nullptr,
                                    use_q8 ? kq8 : noq, use_q8 ? vq8 : noq);
                q4_qsa_attend(d_q, use_q8 ? nullptr : d_kh, use_q8 ? nullptr : d_vh,
                              use_q8 ? kq8 : noq, use_q8 ? vq8 : noq,
                              d_sel, sel_cap, d_cnt, d_got, d_part, part_floats,
                              dim, n_head, n_kv, rows, attn_scale, 0, stream);
                ck(cudaStreamSynchronize(stream), "sync");
                std::vector<float> h_ref(qf.size()), h_got(qf.size());
                ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                std::vector<double> dref(h_ref.begin(), h_ref.end());
                char label[64];
                std::snprintf(label, sizeof(label), "q4_qsa_attend_%s_r%d", use_q8 ? "q8" : "fp16", rows);
                check_close(label, h_got, dref, 1e-4);
            }

            cudaFree(d_q); cudaFree(d_ref); cudaFree(d_got); cudaFree(d_tmp);
            cudaFree(d_part); cudaFree(d_sel); cudaFree(d_cnt);
        }

        cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_kh); cudaFree(d_vh);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ks); cudaFree(d_vs);
    }
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        test_hc();
        test_ple();
        test_qsa_and_loop();
        test_kv_quant();
        test_fused_turbo();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
