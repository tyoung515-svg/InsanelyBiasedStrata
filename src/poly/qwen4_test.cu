// src/poly/qwen4_test.cu - GPU unit tests for Qwen4Exp kernels against double-precision host reference.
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

}  // namespace

int main() {
    test_hc();
    test_ple();
    test_qsa_and_loop();
    std::printf("\nResult: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
