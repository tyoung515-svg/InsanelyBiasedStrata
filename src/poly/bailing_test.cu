// src/poly/bailing_test.cu - Double-precision host parity tests for BailingMoE3 MLA and loop-adapter CUDA kernels.
#include "strata/poly/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::abs(double(got[i]) - ref[i]);
        if (d > max_abs) {
            max_abs = d;
            worst = i;
        }
    }
    if (max_abs > tol || std::isnan(max_abs)) {
        std::fprintf(stderr, "FAIL %-28s max_abs=%.3e (tol=%.1e) at %zu: got=%.6f ref=%.6f\n",
                     name, max_abs, tol, worst, got[worst], ref[worst]);
        ++failures;
    } else {
        std::printf("ok   %-28s max_abs=%.3e\n", name, max_abs);
    }
}

void test_mla_prep_and_attend() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int n_head = 16, kv_rank = 512, qk_rope = 64, qk_nope = 128;
    const int head_dim = qk_nope + qk_rope;
    const int k_dim = kv_rank + qk_rope;
    const int ctx = 620;
    const float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt(float(head_dim));

    // 1. Test split_nope, concat_q, norm_kv_prefix
    {
        const int rows = 3;
        std::vector<float> h_qall(rows * n_head * head_dim), h_qabs(rows * n_head * kv_rank);
        std::vector<float> h_kvall(rows * k_dim), h_normw(kv_rank);
        for (float& v : h_qall) v = dist(rng);
        for (float& v : h_qabs) v = dist(rng);
        for (float& v : h_kvall) v = dist(rng);
        for (float& v : h_normw) v = 0.5f + dist(rng);

        float *d_qall, *d_qnope, *d_qabs, *d_qmla, *d_kvall, *d_normw, *d_kvmla;
        ck(cudaMalloc(&d_qall, h_qall.size() * 4), "malloc");
        ck(cudaMalloc(&d_qnope, rows * n_head * qk_nope * 4), "malloc");
        ck(cudaMalloc(&d_qabs, h_qabs.size() * 4), "malloc");
        ck(cudaMalloc(&d_qmla, rows * n_head * k_dim * 4), "malloc");
        ck(cudaMalloc(&d_kvall, h_kvall.size() * 4), "malloc");
        ck(cudaMalloc(&d_normw, h_normw.size() * 4), "malloc");
        ck(cudaMalloc(&d_kvmla, h_kvall.size() * 4), "malloc");
        ck(cudaMemcpy(d_qall, h_qall.data(), h_qall.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_qabs, h_qabs.data(), h_qabs.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_kvall, h_kvall.data(), h_kvall.size() * 4, cudaMemcpyHostToDevice), "h2d");
        ck(cudaMemcpy(d_normw, h_normw.data(), h_normw.size() * 4, cudaMemcpyHostToDevice), "h2d");

        bailing_split_nope(d_qall, d_qnope, head_dim, qk_nope, rows * n_head, nullptr);
        bailing_concat_q(d_qabs, d_qall, d_qmla, kv_rank, qk_nope, qk_rope, rows * n_head, nullptr);
        bailing_norm_kv_prefix(d_kvall, d_normw, d_kvmla, kv_rank, qk_rope, rows, eps, nullptr);
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> got_nope(rows * n_head * qk_nope), got_qmla(rows * n_head * k_dim), got_kv(rows * k_dim);
        ck(cudaMemcpy(got_nope.data(), d_qnope, got_nope.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_qmla.data(), d_qmla, got_qmla.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_kv.data(), d_kvmla, got_kv.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        std::vector<double> ref_nope(got_nope.size()), ref_qmla(got_qmla.size()), ref_kv(got_kv.size());
        for (int h = 0; h < rows * n_head; ++h) {
            for (int d = 0; d < qk_nope; ++d) ref_nope[h * qk_nope + d] = h_qall[h * head_dim + d];
            for (int d = 0; d < kv_rank; ++d) ref_qmla[h * k_dim + d] = h_qabs[h * kv_rank + d];
            for (int d = 0; d < qk_rope; ++d) ref_qmla[h * k_dim + kv_rank + d] = h_qall[h * head_dim + qk_nope + d];
        }
        for (int r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (int d = 0; d < kv_rank; ++d) ss += double(h_kvall[r * k_dim + d]) * double(h_kvall[r * k_dim + d]);
            const double inv = 1.0 / std::sqrt(ss / double(kv_rank) + eps);
            for (int d = 0; d < kv_rank; ++d) ref_kv[r * k_dim + d] = h_kvall[r * k_dim + d] * inv * h_normw[d];
            for (int d = 0; d < qk_rope; ++d) ref_kv[r * k_dim + kv_rank + d] = h_kvall[r * k_dim + kv_rank + d];
        }
        check_close("bailing_split_nope", got_nope, ref_nope, 0.0);
        check_close("bailing_concat_q", got_qmla, ref_qmla, 0.0);
        check_close("bailing_norm_kv_prefix", got_kv, ref_kv, 1e-5);

        cudaFree(d_qall); cudaFree(d_qnope); cudaFree(d_qabs); cudaFree(d_qmla);
        cudaFree(d_kvall); cudaFree(d_normw); cudaFree(d_kvmla);
    }

    // 2. Test mla_attend (split decode + at pointer, small window, and batched prefill)
    std::vector<uint16_t> h_lat(ctx * k_dim);
    std::vector<float> h_lat_f(ctx * k_dim);
    for (size_t i = 0; i < h_lat.size(); ++i) {
        half h = __float2half(dist(rng));
        h_lat[i] = *reinterpret_cast<uint16_t*>(&h);
        h_lat_f[i] = __half2float(h);
    }
    uint16_t* d_lat;
    ck(cudaMalloc(&d_lat, h_lat.size() * 2), "malloc");
    ck(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice), "h2d");

    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        std::exit(1);
    }

    auto run_case = [&](const char* label, int pos, int rows, int splits, bool use_at, bool use_blas, double tol) {
        std::vector<float> h_q(rows * n_head * k_dim);
        for (float& v : h_q) v = dist(rng);
        float *d_q, *d_out, *d_tmp;
        long long* d_at = nullptr;
        const size_t work_f = mla_work_floats(splits, 8, n_head, k_dim, kv_rank);
        ck(cudaMalloc(&d_q, h_q.size() * 4), "malloc");
        ck(cudaMalloc(&d_out, rows * n_head * kv_rank * 4), "malloc");
        ck(cudaMalloc(&d_tmp, work_f * 4), "malloc");
        ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "h2d");
        if (use_at) {
            ck(cudaMalloc(&d_at, sizeof(long long)), "malloc");
            long long hp = pos;
            ck(cudaMemcpy(d_at, &hp, sizeof(long long), cudaMemcpyHostToDevice), "h2d");
        }

        mla_attend(d_q, d_lat, use_at ? 0 : pos, rows, d_tmp, splits, 8, d_out, k_dim, kv_rank, n_head, scale,
                   nullptr, d_at, use_blas ? (void*) blas : nullptr);
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> got(rows * n_head * kv_rank);
        ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        std::vector<double> ref(got.size(), 0.0);
        for (int t = 0; t < rows; ++t) {
            const int n_keys = pos + t + 1;
            for (int h = 0; h < n_head; ++h) {
                const float* qh = h_q.data() + (t * n_head + h) * k_dim;
                std::vector<double> sc(n_keys);
                double mx = -1e300;
                for (int p = 0; p < n_keys; ++p) {
                    double dot = 0.0;
                    for (int d = 0; d < k_dim; ++d) dot += double(qh[d]) * double(h_lat_f[p * k_dim + d]);
                    sc[p] = dot * scale;
                    if (sc[p] > mx) mx = sc[p];
                }
                double sum = 0.0;
                for (int p = 0; p < n_keys; ++p) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
                for (int d = 0; d < kv_rank; ++d) {
                    double acc = 0.0;
                    for (int p = 0; p < n_keys; ++p) acc += (sc[p] / sum) * double(h_lat_f[p * k_dim + d]);
                    ref[(t * n_head + h) * kv_rank + d] = acc;
                }
            }
        }
        check_close(label, got, ref, tol);
        cudaFree(d_q); cudaFree(d_out); cudaFree(d_tmp);
        if (d_at) cudaFree(d_at);
    };

    run_case("mla_attend decode pos=0",      0,   1, 128, false, false, 1e-4);
    run_case("mla_attend decode pos=17",     17,  1, 128, true,  false, 1e-4);
    run_case("mla_attend window pos=257",    257, 4, 128, true,  false, 1e-4);
    run_case("mla_attend decode pos=600",    600, 1, 128, true,  false, 1e-4);
    run_case("mla_attend prefill rows=16",   0,  16, 128, false, true,  1e-3);
    run_case("mla_attend prefill tiled 300", 270, 300, 128, false, true, 1e-3);

    // 3. Test quantized MLA KV cache (Q8_0=1, Q4_0=2, IQ4_NL=3) for decode (with at + splits=128) and cuBLAS prefill
    {
        static const int8_t k_iq4nl_host[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        std::normal_distribution<float> gdist(0.0f, 0.35f);
        std::vector<float> h_lat_raw(ctx * k_dim);
        for (float& v : h_lat_raw) v = gdist(rng);

        float* d_lat_raw = nullptr;
        ck(cudaMalloc(&d_lat_raw, h_lat_raw.size() * 4), "malloc");
        ck(cudaMemcpy(d_lat_raw, h_lat_raw.data(), h_lat_raw.size() * 4, cudaMemcpyHostToDevice), "h2d");

        double mse_q4 = 0.0, mse_iq4 = 0.0;
        const char* kname[4] = {"fp16", "q8_0", "q4_0", "iq4_nl"};
        for (int kind : {1, 2, 3}) {
            const size_t c_bytes = (kind == 1) ? size_t(ctx) * k_dim : size_t(ctx) * (k_dim / 2);
            const size_t s_elems = size_t(ctx) * (k_dim / 32);
            int8_t* d_codes = nullptr;
            uint16_t* d_scales = nullptr;
            ck(cudaMalloc(&d_codes, c_bytes), "malloc");
            ck(cudaMalloc(&d_scales, s_elems * 2), "malloc");

            // Bulk store rows [0, ctx - 4) via store_kv_q, and last 4 rows via store_kv_q_at
            store_kv_q(d_lat_raw, d_codes, d_scales, k_dim, 0, ctx - 4, kind, nullptr);
            long long* d_at_w = nullptr;
            long long hp_w = ctx - 4;
            ck(cudaMalloc(&d_at_w, sizeof(long long)), "malloc");
            ck(cudaMemcpy(d_at_w, &hp_w, sizeof(long long), cudaMemcpyHostToDevice), "h2d");
            store_kv_q_at(d_lat_raw + size_t(ctx - 4) * k_dim, d_codes, d_scales, k_dim, d_at_w, 4, 0, kind, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            cudaFree(d_at_w);

            // Read back quantized cache and build exact dequantized FP16 reference on host
            std::vector<int8_t> h_codes(c_bytes);
            std::vector<uint16_t> h_scales(s_elems);
            ck(cudaMemcpy(h_codes.data(), d_codes, c_bytes, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(h_scales.data(), d_scales, s_elems * 2, cudaMemcpyDeviceToHost), "d2h");

            std::vector<float> h_deq(ctx * k_dim);
            double mse = 0.0;
            const int nb = k_dim / 32;
            const uint8_t* cu8 = reinterpret_cast<const uint8_t*>(h_codes.data());
            for (int r = 0; r < ctx; ++r) {
                for (int d = 0; d < k_dim; ++d) {
                    const uint16_t su = h_scales[r * nb + (d / 32)];
                    const float sc = __half2float(*reinterpret_cast<const half*>(&su));
                    float v = 0.0f;
                    if (kind == 1) {
                        v = float(h_codes[r * k_dim + d]) * sc;
                    } else {
                        const uint8_t b = cu8[r * (k_dim / 2) + (d / 2)];
                        const int nib = (d & 1) ? (b >> 4) : (b & 0x0f);
                        v = (kind == 2) ? (float(nib - 8) * sc) : (float(k_iq4nl_host[nib]) * sc);
                    }
                    // Match fp16 staging inside s_kv / kv_deq_f16
                    half hv = __float2half(v);
                    h_deq[r * k_dim + d] = __half2float(hv);
                    const double err = double(v) - double(h_lat_raw[r * k_dim + d]);
                    mse += err * err;
                }
            }
            mse /= double(h_lat_raw.size());
            if (kind == 2) mse_q4 = mse;
            if (kind == 3) mse_iq4 = mse;

            auto run_q = [&](const char* sub, int pos, int rows, bool use_at, bool use_blas, double tol) {
                std::vector<float> h_q(rows * n_head * k_dim);
                for (float& v : h_q) v = dist(rng);
                float *d_q, *d_out, *d_tmp;
                long long* d_at = nullptr;
                const size_t work_f = mla_work_floats(128, 8, n_head, k_dim, kv_rank);
                ck(cudaMalloc(&d_q, h_q.size() * 4), "malloc");
                ck(cudaMalloc(&d_out, rows * n_head * kv_rank * 4), "malloc");
                ck(cudaMalloc(&d_tmp, work_f * 4), "malloc");
                ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "h2d");
                if (use_at) {
                    ck(cudaMalloc(&d_at, sizeof(long long)), "malloc");
                    long long hp = pos;
                    ck(cudaMemcpy(d_at, &hp, sizeof(long long), cudaMemcpyHostToDevice), "h2d");
                }

                // Pass nullptr for fp16 lat to verify quantized path never touches fp16 pointer
                mla_attend(d_q, nullptr, use_at ? 0 : pos, rows, d_tmp, 128, 8, d_out, k_dim, kv_rank, n_head, scale,
                           nullptr, d_at, use_blas ? (void*) blas : nullptr, Kvq8{d_codes, d_scales, kind});
                ck(cudaDeviceSynchronize(), "sync");

                std::vector<float> got(rows * n_head * kv_rank);
                ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "d2h");

                std::vector<double> ref(got.size(), 0.0);
                for (int t = 0; t < rows; ++t) {
                    const int n_keys = pos + t + 1;
                    for (int h = 0; h < n_head; ++h) {
                        const float* qh = h_q.data() + (t * n_head + h) * k_dim;
                        std::vector<double> sc(n_keys);
                        double mx = -1e300;
                        for (int p = 0; p < n_keys; ++p) {
                            double dot = 0.0;
                            for (int d = 0; d < k_dim; ++d) dot += double(qh[d]) * double(h_deq[p * k_dim + d]);
                            sc[p] = dot * scale;
                            if (sc[p] > mx) mx = sc[p];
                        }
                        double sum = 0.0;
                        for (int p = 0; p < n_keys; ++p) { sc[p] = std::exp(sc[p] - mx); sum += sc[p]; }
                        for (int d = 0; d < kv_rank; ++d) {
                            double acc = 0.0;
                            for (int p = 0; p < n_keys; ++p) acc += (sc[p] / sum) * double(h_deq[p * k_dim + d]);
                            ref[(t * n_head + h) * kv_rank + d] = acc;
                        }
                    }
                }
                char label[64];
                std::snprintf(label, sizeof(label), "mla_%s %s", kname[kind], sub);
                check_close(label, got, ref, tol);
                cudaFree(d_q); cudaFree(d_out); cudaFree(d_tmp);
                if (d_at) cudaFree(d_at);
            };

            run_q("decode pos=17",   17,   1, true,  false, 1e-4);
            run_q("window pos=616",  616,  4, true,  false, 1e-4);
            run_q("prefill tiled",   270, 300, false, true,  1e-3);

            cudaFree(d_codes);
            cudaFree(d_scales);
        }
        if (mse_iq4 >= mse_q4) {
            std::fprintf(stderr, "FAIL mla iq4_nl MSE (%.6f) >= q4_0 MSE (%.6f)\n", mse_iq4, mse_q4);
            ++failures;
        } else {
            std::printf("ok   %-28s iq4_nl=%.6f < q4_0=%.6f\n", "mla iq4_nl MSE < q4_0", mse_iq4, mse_q4);
        }
        cudaFree(d_lat_raw);
    }

    cublasDestroy(blas);
    cudaFree(d_lat);
}

void test_loop_kernels() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int n_core = 16, n_embd = 1536, rows = 4;
    const float eps = 1e-6f;

    std::vector<std::vector<float>> states(n_core, std::vector<float>(rows * n_embd));
    for (auto& s : states) for (float& v : s) v = dist(rng);
    std::vector<float> h_query(2 * n_embd);
    for (float& v : h_query) v = dist(rng);

    float *d_r, *d_raw, *d_key, *d_q, *d_ma, *d_mf;
    ck(cudaMalloc(&d_r, rows * n_embd * 4), "malloc");
    ck(cudaMalloc(&d_raw, size_t(rows) * n_core * n_embd * 4), "malloc");
    ck(cudaMalloc(&d_key, size_t(rows) * n_core * n_embd * 4), "malloc");
    ck(cudaMalloc(&d_q, h_query.size() * 4), "malloc");
    ck(cudaMalloc(&d_ma, rows * n_embd * 4), "malloc");
    ck(cudaMalloc(&d_mf, rows * n_embd * 4), "malloc");
    ck(cudaMemcpy(d_q, h_query.data(), h_query.size() * 4, cudaMemcpyHostToDevice), "h2d");

    for (int c = 0; c < n_core; ++c) {
        ck(cudaMemcpy(d_r, states[c].data(), states[c].size() * 4, cudaMemcpyHostToDevice), "h2d");
        loop_store_state(d_r, d_raw, d_key, n_core, c, n_embd, rows, eps, nullptr);
    }
    loop_mix(d_key, d_raw, d_q, d_ma, d_mf, n_core, n_embd, rows, nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> got_ma(rows * n_embd), got_mf(rows * n_embd);
    ck(cudaMemcpy(got_ma.data(), d_ma, got_ma.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_mf.data(), d_mf, got_mf.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    // Host reference
    std::vector<double> ref_ma(rows * n_embd, 0.0), ref_mf(rows * n_embd, 0.0);
    const double scale = 1.0 / std::sqrt(double(n_embd));
    for (int t = 0; t < rows; ++t) {
        std::vector<std::vector<double>> keys(n_core, std::vector<double>(n_embd));
        for (int c = 0; c < n_core; ++c) {
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) { double v = states[c][t * n_embd + d]; ss += v * v; }
            double inv = 1.0 / std::sqrt(ss / double(n_embd) + eps);
            for (int d = 0; d < n_embd; ++d) keys[c][d] = states[c][t * n_embd + d] * inv;
        }
        for (int ch = 0; ch < 2; ++ch) {
            std::vector<double> w(n_core);
            double mx = -1e300;
            for (int c = 0; c < n_core; ++c) {
                double dot = 0.0;
                for (int d = 0; d < n_embd; ++d) dot += keys[c][d] * double(h_query[ch * n_embd + d]);
                w[c] = dot * scale;
                if (w[c] > mx) mx = w[c];
            }
            double sum = 0.0;
            for (int c = 0; c < n_core; ++c) { w[c] = std::exp(w[c] - mx); sum += w[c]; }
            auto& dst = (ch == 0 ? ref_ma : ref_mf);
            for (int d = 0; d < n_embd; ++d) {
                double acc = 0.0;
                for (int c = 0; c < n_core; ++c) acc += (w[c] / sum) * double(states[c][t * n_embd + d]);
                dst[t * n_embd + d] = acc;
            }
        }
    }
    check_close("loop_mix (attn)", got_ma, ref_ma, 1e-5);
    check_close("loop_mix (ffn)", got_mf, ref_mf, 1e-5);

    // Test loop_cat_rms_norm and loop_gate_apply (both non-zero and step-0 zero identity)
    std::vector<float> h_cur(rows * n_embd), h_f(rows * n_embd), h_g(rows * n_embd), h_zero(rows * n_embd, 0.f);
    for (float& v : h_cur) v = dist(rng);
    for (float& v : h_f) v = dist(rng);
    for (float& v : h_g) v = dist(rng);

    float *d_cur, *d_cat, *d_f, *d_g, *d_out;
    ck(cudaMalloc(&d_cur, h_cur.size() * 4), "malloc");
    ck(cudaMalloc(&d_cat, rows * 2 * n_embd * 4), "malloc");
    ck(cudaMalloc(&d_f, h_f.size() * 4), "malloc");
    ck(cudaMalloc(&d_g, h_g.size() * 4), "malloc");
    ck(cudaMalloc(&d_out, h_cur.size() * 4), "malloc");
    ck(cudaMemcpy(d_cur, h_cur.data(), h_cur.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_f, h_f.data(), h_f.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice), "h2d");

    loop_cat_rms_norm(d_cur, d_ma, d_cat, n_embd, rows, eps, nullptr);
    loop_gate_apply(d_cur, d_ma, d_f, d_g, d_out, h_cur.size(), nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> got_cat(rows * 2 * n_embd), got_out(rows * n_embd);
    ck(cudaMemcpy(got_cat.data(), d_cat, got_cat.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost), "d2h");

    std::vector<double> ref_cat(rows * 2 * n_embd), ref_out(rows * n_embd);
    for (int t = 0; t < rows; ++t) {
        double ss0 = 0.0, ss1 = 0.0;
        for (int d = 0; d < n_embd; ++d) {
            ss0 += double(h_cur[t * n_embd + d]) * double(h_cur[t * n_embd + d]);
            ss1 += double(got_ma[t * n_embd + d]) * double(got_ma[t * n_embd + d]);
        }
        double inv0 = 1.0 / std::sqrt(ss0 / double(n_embd) + eps);
        double inv1 = 1.0 / std::sqrt(ss1 / double(n_embd) + eps);
        for (int d = 0; d < n_embd; ++d) {
            ref_cat[t * 2 * n_embd + d] = h_cur[t * n_embd + d] * inv0;
            ref_cat[t * 2 * n_embd + n_embd + d] = got_ma[t * n_embd + d] * inv1;
        }
    }
    for (size_t i = 0; i < h_cur.size(); ++i) {
        ref_out[i] = double(h_cur[i]) - std::tanh(double(h_f[i])) * double(h_cur[i]) +
                     std::tanh(double(h_g[i])) * double(got_ma[i]);
    }
    check_close("loop_cat_rms_norm", got_cat, ref_cat, 1e-5);
    check_close("loop_gate_apply", got_out, ref_out, 1e-5);

    // Step-0 zero-gate bitwise identity check
    ck(cudaMemcpy(d_f, h_zero.data(), h_zero.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_g, h_zero.data(), h_zero.size() * 4, cudaMemcpyHostToDevice), "h2d");
    loop_gate_apply(d_cur, d_ma, d_f, d_g, d_out, h_cur.size(), nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(got_out.data(), d_out, got_out.size() * 4, cudaMemcpyDeviceToHost), "d2h");
    std::vector<double> ref_id(h_cur.begin(), h_cur.end());
    check_close("loop_gate_apply (step0 id)", got_out, ref_id, 0.0);

    cudaFree(d_r); cudaFree(d_raw); cudaFree(d_key); cudaFree(d_q); cudaFree(d_ma); cudaFree(d_mf);
    cudaFree(d_cur); cudaFree(d_cat); cudaFree(d_f); cudaFree(d_g); cudaFree(d_out);
}

void test_route_grouped() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    constexpr int rows = 5, n_exp = 128, n_used = 8, n_grp = 8, n_gused = 4;
    constexpr float w_scale = 2.5f;
    std::vector<float> h_logits(rows * n_exp), h_bias(n_exp);
    for (float& x : h_logits) x = dist(rng);
    for (float& x : h_bias) x = 0.25f * dist(rng);

    float *d_logits, *d_bias, *d_w;
    int32_t* d_ids;
    ck(cudaMalloc(&d_logits, h_logits.size() * 4), "malloc");
    ck(cudaMalloc(&d_bias, h_bias.size() * 4), "malloc");
    ck(cudaMalloc(&d_ids, rows * n_used * 4), "malloc");
    ck(cudaMalloc(&d_w, rows * n_used * 4), "malloc");
    ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "h2d");
    ck(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice), "h2d");

    for (int gate : {1, 0}) {
        bailing_route_grouped(d_logits, n_exp, n_used, n_grp, n_gused, rows, gate, d_bias, true, w_scale, d_ids, d_w,
                              nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> got_ids(rows * n_used);
        std::vector<float> got_w(rows * n_used);
        ck(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(got_w.data(), d_w, got_w.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        std::vector<double> ref_w(rows * n_used);
        int id_mismatches = 0;
        for (int r = 0; r < rows; ++r) {
            const float* row = h_logits.data() + r * n_exp;
            std::vector<float> probs(n_exp), pick(n_exp);
            if (gate == 1) {
                for (int e = 0; e < n_exp; ++e) {
                    probs[e] = 1.0f / (1.0f + std::exp(-row[e]));
                    pick[e] = probs[e] + h_bias[e];
                }
            } else {
                float mx = row[0];
                for (int e = 1; e < n_exp; ++e) mx = std::max(mx, row[e]);
                float s = 0.0f;
                for (int e = 0; e < n_exp; ++e) s += probs[e] = std::exp(row[e] - mx);
                for (int e = 0; e < n_exp; ++e) {
                    probs[e] /= s;
                    pick[e] = probs[e] + h_bias[e];
                }
            }
            const int per = n_exp / n_grp;
            std::vector<float> gs(n_grp);
            for (int g = 0; g < n_grp; ++g) {
                float m1 = -INFINITY, m2 = -INFINITY;
                for (int i = 0; i < per; ++i) {
                    float v = pick[g * per + i];
                    if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
                }
                gs[g] = m1 + m2;
            }
            uint64_t mask = 0;
            for (int k = 0; k < n_gused; ++k) {
                int best = 0;
                for (int g = 1; g < n_grp; ++g) if (gs[g] > gs[best]) best = g;
                gs[best] = -INFINITY;
                mask |= (uint64_t(1) << best);
            }
            for (int e = 0; e < n_exp; ++e) if (!((mask >> (e / per)) & 1ull)) pick[e] = -INFINITY;
            double sum = 0.0;
            for (int k = 0; k < n_used; ++k) {
                int best = 0;
                for (int e = 1; e < n_exp; ++e) if (pick[e] > pick[best]) best = e;
                pick[best] = -INFINITY;
                if (got_ids[r * n_used + k] != best) ++id_mismatches;
                ref_w[r * n_used + k] = probs[best];
                sum += probs[best];
            }
            const double denom = std::max(sum, 6.103515625e-5);
            for (int k = 0; k < n_used; ++k) ref_w[r * n_used + k] = ref_w[r * n_used + k] / denom * w_scale;
        }
        if (id_mismatches) {
            std::fprintf(stderr, "FAIL %-26s id_mismatches=%d\n",
                         gate == 1 ? "route_grouped (sigmoid)" : "route_grouped (softmax)", id_mismatches);
            ++failures;
        }
        check_close(gate == 1 ? "route_grouped (sigmoid)" : "route_grouped (softmax)", got_w, ref_w, 1e-5);
    }

    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_w);
}

}  // namespace

int main() {
    test_mla_prep_and_attend();
    test_loop_kernels();
    test_route_grouped();
    if (failures) {
        std::fprintf(stderr, "poly_bailing_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("poly_bailing_test: all checks passed\n");
    return 0;
}
