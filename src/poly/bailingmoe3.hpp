// src/poly/bailingmoe3.hpp - InclusionAI Ling-3.0-tiny / BailingMoE3 ("bailingmoe3" and "bailingmoe3_loop").
//
// Single residual stream, 3:1 hybrid KDA (Kimi Delta Attention) + dense MLA (Multi-Head Latent Attention with
// interleaved RoPE and per-head sigmoid output gate), leading dense FFN layers followed by routed MoE + shared
// expert.  For "bailingmoe3_loop", physical core layers [core_start, core_end) run loop.count times with
// isolated per-pass KDA/MLA states and FP32 cross-pass depth-attention + rank-r forget/gain gates.
#pragma once

#include "engine.hpp"
#include "strata/poly/kernels.hpp"

#include <vector>

namespace strata::poly {

class BailingMoe3 final : public Engine {
public:
    explicit BailingMoe3(bool looped) : looped_(looped) {}
    ~BailingMoe3() override;

    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    int draft_window() const override { return dflash_ ? d_block_size_ : 4; }
    bool draft_parallel() const override { return dflash_; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void load_drafter() override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    void output_rows(int first, int rows, float* h) override;
    void draft_rows(const int32_t* tokens, int first, int n) override;
    void draft_step(int32_t token, int i) override;
    bool draft_cached(int32_t token, int i, int32_t* out_tok, float* out_prob) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override { (void) il, (void) n; return 0; }
    bool batch_heads() const override { return false; }

    // Looped-depth execution hooks (active when looped_ && n_passes_run_ > 1)
    bool has_loop() const override { return looped_ && n_passes_run_ > 1; }
    int loop_start() const override { return core_start_; }
    int loop_end() const override { return core_end_; }
    int loop_passes() const override { return n_passes_run_; }
    void set_loop_pass(int pass) override { active_pass_ = pass; }
    void on_loop_pass(int pass, int n) override;
    void on_loop_layer_done(int il, int pass, int n) override;

private:
    struct Block {
        bool mla = false;
        int n_slots = 1;  ///< 1 for prelude/coda, n_passes_run_ for core layers
        Dev wo;

        // KDA (recurrent)
        Dev wq, wk, wv, conv_q, conv_k, conv_v;
        Dev f_a, f_b, dt_b, beta, a, g_a, g_b, o_norm;
        bool has_f_b = false, has_g_b = false;
        std::vector<float*> conv;  ///< per-pass slot: 3 * d_inner * (d_conv - 1)
        std::vector<float*> s;     ///< per-pass slot: n_head * kda_dim * kda_dim

        // MLA (dense latent attention with interleaved RoPE + per-head output gate)
        Dev q_a, q_a_norm, q_b, wq_direct;
        Dev kv_a, kv_a_norm, k_b, v_b, attn_gate;
        std::vector<uint16_t*> lat;        ///< per-pass slot: max_context * (kv_rank + qk_rope), fp16
        std::vector<int8_t*> lat_codes;    ///< per-pass slot: quantized latent codes (Q8_0 / Q4_0 / IQ4_NL)
        std::vector<uint16_t*> lat_scales; ///< per-pass slot: fp16 scales per 32-element block

        // Leading dense FFN
        Dev ffn_gate, ffn_up, ffn_down;

        // MoE bias
        std::vector<float> probs_b;
        Dev probs_b_dev;

        // Cross-pass loop adapter (FP32, core layers only)
        bool has_loop_ctrl = false;
        Dev loop_msg_query;
        Dev loop_attn_down, loop_attn_gain, loop_attn_forget;
        Dev loop_ffn_down, loop_ffn_gain, loop_ffn_forget;
    };

    void kda(Block& B, int slot, int n);
    void mla(Block& B, int slot, int64_t pos, int n);
    void dense_ffn(Block& B, int il, int n);
    void apply_loop_ctrl(const Dev& down, const Dev& forget, const Dev& gain,
                         const float* cur, const float* msg, float* out, int n);
    void load_dflash_shape();
    void maybe_tap_dflash(int il, int n);

    struct DFlashBlock {
        Dev attn_norm, wq, wk, wv, q_norm, k_norm, wo;
        Dev ffn_norm, ffn_gate, ffn_up, ffn_down;
        uint16_t *k = nullptr, *v = nullptr;
        int8_t *k_codes = nullptr, *v_codes = nullptr;
        uint16_t *k_scales = nullptr, *v_scales = nullptr;
    };

    bool looped_ = false;
    std::vector<Block> blocks_;

    // Architecture geometry
    int n_head_ = 0, kda_dim_ = 0, d_inner_ = 0;
    int q_rank_ = 0, kv_rank_ = 0, mla_k_ = 0, mla_v_ = 0, qk_rope_ = 0, qk_nope_ = 0, mla_k_cache_ = 0;
    int n_dense_lead_ = 0;
    int gating_func_ = 2;  ///< 1 = softmax, 2 = sigmoid
    int n_expert_groups_ = 1, n_group_used_ = 1;
    float kda_lb_ = -1.f, w_scale_ = 1.f;
    bool w_norm_ = false;
    Rope rope_;

    // Loop geometry
    int core_start_ = 0, core_end_ = 0, n_passes_file_ = 1, n_passes_run_ = 1, gate_rank_ = 0;
    int active_pass_ = 0;
    int stack_prev_ = 0, stack_cur_ = 0;

    // Slot totals across runs(il)
    int n_kda_slots_ = 0, n_mla_slots_ = 0;
    int64_t gate_rank_kda_ = 0;

    // Device scratch (KDA)
    float *proj_ = nullptr, *qkv_ = nullptr, *fa_ = nullptr, *ga_ = nullptr;
    float *g1_ = nullptr, *g2_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;

    // Device scratch (MLA)
    float *q_t1_ = nullptr, *q_qr_ = nullptr, *q_all_ = nullptr, *q_nope_ = nullptr;
    float *q_abs_ = nullptr, *q_mla_ = nullptr, *kv_all_ = nullptr, *kv_mla_ = nullptr;
    float *mla_tmp_ = nullptr, *kqv_ = nullptr, *vout_ = nullptr, *attn_gate_ = nullptr;

    // Device scratch (Loop cross-pass)
    float *h_prelude_ = nullptr;
    float *raw_stack_[2] = {nullptr, nullptr};
    float *key_stack_[2] = {nullptr, nullptr};
    float *m_attn_ = nullptr, *m_ffn_ = nullptr;
    float *loop_cat_ = nullptr, *loop_r_ = nullptr, *loop_f_ = nullptr, *loop_g_ = nullptr;

    // Optional DFlash parallel block-diffusion drafter (--draft-model dflash-*.gguf)
    bool dflash_ = false;
    int d_n_layer_ = 0, d_ff_ = 0, d_n_head_ = 0, d_n_kv_ = 0, d_head_dim_ = 0;
    int d_block_size_ = 16, d_block_valid_ = 0, d_mask_tok_ = 0;
    int d_n_taps_ = 0, d_tap_pass_ = 0, d_score_chunk_ = 4, d_cached_n_ = 0;
    float d_eps_ = 1e-6f, d_rope_scale_ = 1.f;
    std::vector<int> d_tap_layers_;  ///< target layer indices to capture (e.g., [4, 8, 12, 16, 22])
    std::vector<int> d_tap_idx_;     ///< per-layer tap slot (-1 if not tapped)
    std::vector<DFlashBlock> dblocks_;
    Dev d_fc_, d_hnorm_, d_norm_;
    Likeliest* d_h_guesses_ = nullptr;  ///< pinned host array of up to 32 batched Likeliest results
    float *d_aux_ = nullptr, *d_aux_win_ = nullptr, *d_ctx_ = nullptr;
    float *d_h_ = nullptr, *d_out_ = nullptr, *d_xn_ = nullptr, *d_cur_ = nullptr;
    float *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_ao_ = nullptr;
    float *d_g_ = nullptr, *d_u_ = nullptr, *d_f_ = nullptr, *d_score_ = nullptr;
};

}  // namespace strata::poly
