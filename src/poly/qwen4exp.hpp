// src/poly/qwen4exp.hpp - Qwen4-35B-A3B ("qwen4exp") and En-Sane looped-depth ("qwen4exp_loop").
//
// Four-stream low-rank hyper-connection residual (hc=4, low_rank=256), 3:1 hybrid Gated DeltaNet (sigmoid output
// gate) + QSA sparse-indexer full GQA attention (gated Q, IMRoPE, 4-to-1 pooled indexer keys, top-2048), CPU-resident
// Engram Per-Layer Embeddings (PLE) with dilated causal depthwise conv1d in the prelude, and 256-expert top-8 MoE
// with a sigmoid-gated shared expert.  For "qwen4exp_loop", core layers [core_start, core_end) run loop.count times
// with isolated per-pass GDN/QSA states and FP32 cross-pass depth-attention + rank-r forget/gain gates.
#pragma once

#include "engine.hpp"

#include <cstdint>
#include <vector>

namespace strata::poly {

class Qwen4Exp final : public Engine {
public:
    explicit Qwen4Exp(bool looped);
    ~Qwen4Exp() override;

    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    bool has_output_norm() const override { return false; }
    void load_head() override;
    void check_draft_block() override;
    void load_drafter() override;
    size_t draft_hidden_floats() const override { return static_cast<size_t>(hc_dim_); }
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void draft_step(int32_t token, int i) override;
    bool draft_step_pick(int32_t token, int i) override;
    void draft_step_run(int32_t token, int i);
    bool has_ple() const override { return ple_n_heads_ > 0; }
    bool ple_layer_major() const override { return turbo_; }
    // The doorbell rides on Turbo's in_card_moe_ layout (the early ring runs inside the fused passes), so the pre-Turbo path
    // (STRATA_QWEN4_TURBO=0) never rings it.
    bool bells() const override { return turbo_ && bells_on_; }
    bool bell_early_ring() const override { return turbo_ && bells_on_; }
    void on_run_tokens(const int32_t* tokens, int64_t pos, int n) override;
    void on_read_layer_call(int il, const int32_t* tokens, int64_t pos, int n) override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;

    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    int guess_vocab() const override { return 131072; }
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    bool scratch_layouts() const override { return true; }
    int widest() const override;
    int streams() const override;
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void router_scores(const Layer& L, int n) override;
    bool moe_sum_later(const Layer& L, int n) const override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return false; }
    int64_t turn(int64_t row) const override;

    // Looped-depth execution hooks (active when looped_ && n_passes_run_ > 1)
    bool has_loop() const override { return looped_ && n_passes_run_ > 1; }
    int loop_start() const override { return core_start_; }
    int loop_end() const override { return core_end_; }
    int loop_passes() const override { return n_passes_run_; }
    void set_loop_pass(int pass) override {
        active_pass_ = pass;
        stack_cur_ = pass & 1;
        stack_prev_ = (pass - 1) & 1;
    }
    void on_loop_pass(int pass, int n) override;
    void on_loop_layer_done(int il, int pass, int n) override;

private:
    struct Block {
        bool gdn = false;
        bool is_ple = false;
        bool has_idx = false;
        int n_slots = 1;  ///< 1 for prelude/coda, n_passes_run_ for core layers

        // Low-rank 4-stream hyper-connections (attn & ffn)
        Dev hc_attn_norm, hc_attn_up, hc_attn_down_inject, hc_attn_down, hc_attn_inject;
        Dev hc_ffn_norm, hc_ffn_up, hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject;

        // Engram PLE (prelude layer only, always 1 slot)
        Dev ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
        float* ple_past = nullptr;  ///< (ple_conv_k_ - 1) * ple_ngram_ * hc_dim_ floats in state_

        // Gated DeltaNet (GDN)
        Dev wqkv_z, wqkv, wz;
        Dev beta_alpha, alpha, beta;
        Dev conv, dt, a, o_norm, wo;
        std::vector<float*> past;  ///< per-pass slot: 3 * conv_dim_
        std::vector<float*> s;     ///< per-pass slot: v_heads_ * s_dim_ * s_dim_

        // QSA sparse-indexer full GQA attention
        Dev wq, wk, wv, q_norm, k_norm;
        Dev idx_q, idx_k, idx_q_norm, idx_k_norm;
        std::vector<uint16_t*> keys;    ///< per-pass slot: max_context * n_kv_ * head_dim_, fp16
        std::vector<uint16_t*> vals;    ///< per-pass slot: max_context * n_kv_ * head_dim_, fp16
        std::vector<int8_t*> k_codes;   ///< per-pass slot: quantized K codes (Q8_0/Q4_0/IQ4_NL)
        std::vector<uint16_t*> k_scales;///< per-pass slot: quantized K fp16 scales (n_kv_ * head_dim_ / 32)
        std::vector<int8_t*> v_codes;   ///< per-pass slot: quantized V codes (Q8_0/Q4_0/IQ4_NL)
        std::vector<uint16_t*> v_scales;///< per-pass slot: quantized V fp16 scales (n_kv_ * head_dim_ / 32)
        std::vector<float*> idx_pool;   ///< per-pass slot: (max_context / kpool_) * idx_dim_, fp32
        std::vector<float*> idx_ring;   ///< per-pass slot: ring_ * idx_dim_, fp32

        // Shared expert gate
        Dev sh_gate_inp;

        // Cross-pass loop adapter (FP32, core layers only)
        bool has_loop_ctrl = false;
        Dev loop_msg_query;
        Dev loop_attn_down, loop_attn_gain, loop_attn_forget;
        Dev loop_ffn_down, loop_ffn_gain, loop_ffn_forget;
    };

    void hc_mix(const float* r, const Dev& w_norm, const Dev& w_down_inj, const Dev& w_down, const Dev& w_up,
                const Dev& w_inj, float* mixed_out, float* inj_out, int n,
                void* mixed_xq = nullptr, float* r_write = nullptr, const float* prev_bo = nullptr,
                const float* prev_inj = nullptr);
    bool defer_moe_combine(const Layer& L, int n) const;
    bool fuse_sh_gate(const Layer& L, int il, int n) const;
    bool lin_mixed(const Dev* const* ws, float* const* ys, int count, int n);
    /// Two matrices on the same input: Engine::lin_pair() with Turbo, two lin() calls without.
    void pair_(const Dev& a, const Dev& b, const float* x, float* ya, float* yb, int n, const void* xq = nullptr) {
        if (turbo_) {
            lin_pair(a, b, x, ya, yb, n, xq);
        } else {
            lin(a, x, ya, n, xq);
            lin(b, x, yb, n, xq);
        }
    }
    void setup_draft_head_q4();
    void run_ple(Block& B, int n);
    void run_gdn(Block& B, int slot, int n);
    void qsa_store(Block& B, int slot, int64_t pos, int n, bool kv_proj_done = false, bool idx_k_done = false,
                   bool wq_mqx_ready = false);
    void run_qsa(Block& B, int slot, int64_t pos, int n);
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    void mtp_project(const int32_t* tokens, int64_t pos, const float* h_in, int m);
    void apply_loop_ctrl(const Dev& down, const Dev& forget, const Dev& gain,
                         const float* cur, const float* msg, float* out, int n);
    void gather_ple_row(int64_t row_idx, float* dst) const;

    bool looped_ = false;
    bool turbo_ = true;   ///< STRATA_QWEN4_TURBO=0 selects the pre-Turbo forward path
    int prev_b6_ = 0;
    std::vector<Block> blocks_;

    // Final hyper-connection head mixer (replaces output_norm.weight)
    Dev hc_head_norm_, hc_head_down_, hc_head_up_;
    // MTP draft block head mixer (blk.n_layer_.nextn.hc_head_*)
    Dev d_hc_head_norm_, d_hc_head_down_, d_hc_head_up_;

    // Architecture geometry
    int hc_ = 4, hc_lr_ = 256, hc_dim_ = 0;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0, sections_ = 1;
    float theta_scale_ = 0.f;
    int32_t* axes_ = nullptr;
    std::vector<int32_t> h_axes_;
    int64_t axes_pos_ = -1;
    int axes_n_ = 0;
    uint64_t axes_set_ = 0;
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0, kpool_ = 0;
    std::vector<uint8_t> is_recr_;
    std::vector<int> compress_ratios_;
    std::vector<uint8_t> is_ple_;

    // PLE (Engram) configuration & CPU-resident table
    int ple_ngram_ = 0, ple_heads_per_ngram_ = 0, ple_n_heads_ = 0, ple_head_dim_ = 0, ple_conv_k_ = 0;
    int ple_hist_ = 0;
    int32_t ple_eos_ = 0, ple_image_tok_ = 0;
    std::vector<uint64_t> ple_mult_;
    std::vector<uint64_t> ple_head_off_;
    std::vector<uint64_t> ple_head_vocab_;
    const uint8_t* ple_table_ = nullptr;
    size_t ple_table_row_ = 0;
    uint32_t ple_table_type_ = 0;
    int64_t ple_table_rows_ = 0;
    float ple_table_scale_ = 1.f;
    float* h_ple_emb_ = nullptr;  ///< pinned host [rows_, ple_n_heads_ * ple_head_dim_]
    float* d_ple_emb_ = nullptr;  ///< device [rows_, ple_n_heads_ * ple_head_dim_]
    std::vector<std::vector<int32_t>> seq_toks_;  ///< per-sequence token history for PLE n-gram hashing

    // Loop geometry
    int core_start_ = 0, core_end_ = 0, n_passes_file_ = 1, n_passes_run_ = 1, gate_rank_ = 0;
    int active_pass_ = 0;
    int stack_prev_ = 0, stack_cur_ = 0;

    // Slot totals across runs(il)
    int n_gdn_slots_ = 0, n_qsa_slots_ = 0, n_ple_layers_ = 0;
    int ring_ = 0;
    int dense_max_kv_ = 0, chunk_ = 1;
    int idx_score_stride_ = 0, idx_score_rows_ = 1, sel_stride_ = 0;

    // Device scratch (HC)
    float *hc_xn_ = nullptr, *hc_lo_inj_ = nullptr, *hc_lo_ = nullptr, *hc_gate_ = nullptr;
    float *inj_attn_ = nullptr, *inj_ffn_ = nullptr;
    void *hc_xq_ = nullptr, *hc_lo_xq_ = nullptr, *attn_q8_ = nullptr, *sh_q8_ = nullptr;
    unsigned* q8_cnt_ = nullptr;

    // Opt-in planar Q4_0 draft LM head & curated draft vocabulary
    bool draft_head_init_ = false;
    void* draft_head_q4_ = nullptr;
    void* draft_head_act_ = nullptr;
    int32_t* draft_vocab_dev_ = nullptr;
    int draft_q4_rows_ = 0;

    // Device scratch (PLE)
    float *ple_k_ = nullptr, *ple_v_ = nullptr, *ple_kn_ = nullptr, *ple_qn_ = nullptr;
    float *ple_gated_ = nullptr, *ple_normed_ = nullptr;

    // Device scratch (GDN)
    float *qkvz_ = nullptr, *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr;
    float *ba_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;

    // Device scratch (QSA)
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr;
    float *att_ = nullptr, *attn_score_ = nullptr, *awork_ = nullptr, *q8w_ = nullptr;
    size_t work_halves_ = 0;
    float *ikr_ = nullptr, *iqr_ = nullptr, *iq_ = nullptr, *idx_score_ = nullptr, *sparse_tmp_ = nullptr;
    size_t sparse_tmp_floats_ = 0;
    int32_t* sel_ = nullptr;
    int32_t* sel_count_ = nullptr;
    float* sg_ = nullptr;
    std::vector<char> sg_ready_;   ///< per layer: router_scores() has written sg_ (assert in moe_shared())

    // Device scratch (Loop cross-pass)
    float *r_prelude_ = nullptr;
    float *key_stack_[2] = {nullptr, nullptr};
    float *m_attn_ = nullptr, *m_ffn_ = nullptr;
    float *loop_cat_ = nullptr, *loop_r_ = nullptr, *loop_f_ = nullptr, *loop_g_ = nullptr;

    // Device scratch (MTP draft block)
    float *mtp_en_ = nullptr, *mtp_hn_ = nullptr, *mtp_cat_ = nullptr, *mtp_r_ = nullptr;
    std::map<int, void*> draft_graphs_;  ///< non-owning handles (owned by Engine::graphs_)
    bool bells_on_ = true;               ///< STRATA_QWEN4_BELL (default ON; =0 disables)
};

}  // namespace strata::poly
