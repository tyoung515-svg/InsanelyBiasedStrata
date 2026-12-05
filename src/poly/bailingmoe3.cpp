// src/poly/bailingmoe3.cpp - InclusionAI Ling-3.0-tiny (bailingmoe3) & looped-depth (bailingmoe3_loop) layers.
// Reference math: llama.cpp src/models/bailingmoe3.cpp and bailingmoe3-loop.cpp.
#include "bailingmoe3.hpp"

#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kConv = 4;
constexpr int kMlaSplits = 128;
constexpr int kMlaSplitMaxRows = 8;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr float kLoopNormEps = 1e-6f;

}  // namespace

BailingMoe3::~BailingMoe3() {
    if (d_h_guesses_) cudaFreeHost(d_h_guesses_);
}

void BailingMoe3::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    dblocks_.assign((size_t) d_n_layer_, DFlashBlock{});
    n_kda_slots_ = n_mla_slots_ = 0;
    gate_rank_kda_ = 0;
    active_pass_ = 0;
}

void BailingMoe3::load_dflash_shape() {
    const Shards& g = *dg_;
    const std::string file = opt_.draft_model;
    auto need = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(file + " is not a valid DFlash draft model for bailingmoe3: " + what);
    };
    auto req_u = [&](const char* k) -> int {
        const MetaValue* v = g.get(k);
        need(v != nullptr && v->is_num(), std::string("missing ") + k);
        return (int) v->u;
    };
    auto req_f = [&](const char* k) -> float {
        const MetaValue* v = g.get(k);
        need(v != nullptr && v->is_num(), std::string("missing ") + k);
        return (float) v->num();
    };
    const MetaValue* arch = g.get("general.architecture");
    need(arch && arch->s == "dflash", "general.architecture is not 'dflash'");

    d_n_layer_ = req_u("dflash.block_count");
    const int d_embd = req_u("dflash.embedding_length");
    d_ff_ = req_u("dflash.feed_forward_length");
    d_n_head_ = req_u("dflash.attention.head_count");
    d_n_kv_ = req_u("dflash.attention.head_count_kv");
    d_head_dim_ = req_u("dflash.attention.key_length");
    d_eps_ = req_f("dflash.attention.layer_norm_rms_epsilon");
    const float rope_base = req_f("dflash.rope.freq_base");
    d_rope_scale_ = std::pow(rope_base, -2.f / (float) d_head_dim_);
    d_block_size_ = req_u("dflash.block_size");
    d_mask_tok_ = req_u("dflash.mask_token_id");

    const MetaValue* taps = g.get("dflash.target_layer_ids");
    need(taps && taps->type == MetaType::ARRAY && !taps->items.empty(), "missing dflash.target_layer_ids");
    d_tap_layers_.clear();
    for (const MetaValue& it : taps->items) d_tap_layers_.push_back((int) it.u);
    d_n_taps_ = (int) d_tap_layers_.size();

    need(d_embd == n_embd_, "embedding_length mismatch (" + std::to_string(d_embd) + " vs " + std::to_string(n_embd_) + ")");
    need(d_n_layer_ > 0 && d_ff_ > 0 && d_n_head_ > 0 && d_n_kv_ > 0 && d_n_head_ % d_n_kv_ == 0 && d_head_dim_ > 0,
         "invalid attention/FFN geometry");
    need(!kv_is_quant(opt_.kv_format) || ((d_n_kv_ * d_head_dim_) % 32 == 0),
         "quantized KV requires dflash kv_heads * head_dim to be a multiple of 32");
    need(d_block_size_ >= 2 && d_block_size_ <= 32, "dflash.block_size must be in [2, 32]");
    need(d_mask_tok_ >= 0 && d_mask_tok_ < n_vocab_, "dflash.mask_token_id out of vocab range");

    d_tap_idx_.assign((size_t) n_layer_, -1);
    for (int t = 0; t < d_n_taps_; ++t) {
        const int il = d_tap_layers_[(size_t) t];
        need(il >= 0 && il < n_layer_ && d_tap_idx_[(size_t) il] < 0,
             "invalid or duplicate layer id in dflash.target_layer_ids");
        d_tap_idx_[(size_t) il] = t;
    }

    // Default to Pass 0 on looped models: core layers [4, 8, 12, 16] stay closest to un-looped OG Ling-3.0-tiny.
    d_tap_pass_ = 0;
    if (const char* env = std::getenv("STRATA_DFLASH_PASS"); env && has_loop()) {
        d_tap_pass_ = std::clamp(std::atoi(env), 0, n_passes_run_ - 1);
    }
    // Cap DFlash block to the verification window (default 8) so each draft GEMM runs in 1 batched launch instead of 2.
    const int win_b = opt_.window > 0 ? opt_.window : 8;
    const int file_b = d_block_size_;
    d_block_size_ = std::min(file_b, std::max(2, win_b));
    if (const char* env = std::getenv("STRATA_DFLASH_BLOCK")) {
        const int req_b = std::atoi(env);
        if (req_b >= 2 && req_b <= file_b) d_block_size_ = req_b;
    }
    std::fprintf(stderr, "strata-poly: bailingmoe3 DFlash drafter: %d layers, block=%d, mask=%d, taps=%d, tap_pass=%d\n",
                 d_n_layer_, d_block_size_, d_mask_tok_, d_n_taps_, d_tap_pass_);
}

void BailingMoe3::load_geometry() {
    // Stash external --draft-model before load_shape() so Engine does not require a blk.N.nextn.* tensor inside it.
    std::unique_ptr<Shards> other = std::move(dg_);
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };

    // Disable built-in MTP block on bailingmoe3; external DFlash drafter is loaded below if provided.
    if (draft_) {
        draft_ = false;
        block_layer_ = false;
        block_ = nullptr;
    }

    n_ff_ = shape_i("feed_forward_length");
    n_head_ = shape_i("attention.head_count");
    kda_dim_ = shape_i("kda.head_dim");
    kda_lb_ = shape_f("kda.gate_lower_bound");
    d_inner_ = n_head_ * kda_dim_;

    mla_k_ = shape_i("attention.key_length_mla");
    mla_v_ = shape_i("attention.value_length_mla");
    kv_rank_ = shape_i("attention.kv_lora_rank");
    const MetaValue* qr = find("attention.q_lora_rank");
    q_rank_ = qr ? (int) qr->u : 0;
    qk_rope_ = shape_i("rope.dimension_count");
    qk_nope_ = mla_k_ - qk_rope_;
    mla_k_cache_ = kv_rank_ + qk_rope_;

    const MetaValue* lead = find("leading_dense_block_count");
    n_dense_lead_ = lead ? (int) lead->u : 0;
    const MetaValue* ws = find("expert_weights_scale");
    w_scale_ = ws ? (float) ws->f : 1.f;
    const MetaValue* wn = find("expert_weights_norm");
    w_norm_ = wn ? (wn->u != 0) : false;
    const MetaValue* gf = find("expert_gating_func");
    gating_func_ = gf ? (int) gf->u : 2;
    const MetaValue* eg = find("expert_group_count");
    n_expert_groups_ = eg ? std::max(1, (int) eg->u) : 1;
    const MetaValue* egu = find("expert_group_used_count");
    n_group_used_ = egu ? std::max(1, (int) egu->u) : n_expert_groups_;
    const MetaValue* sh_cnt = find("expert_shared_count");
    const int n_sh = sh_cnt ? (int) sh_cnt->u : 1;
    if (!find("expert_shared_feed_forward_length")) {
        n_ff_shexp_ = n_ff_exp_ * std::max(1, n_sh);
    }

    // RoPE (LLAMA_ROPE_TYPE_NORM, interleaved pairs)
    const MetaValue* fb = find("rope.freq_base");
    const float freq_base = fb ? (float) fb->f : 10000.f;
    rope_ = Rope{};
    rope_.theta_scale = std::pow(freq_base, -2.f / (float) qk_rope_);
    if (const MetaValue* rf = find("rope.scaling.factor"); rf && rf->f > 0.0) {
        rope_.freq_scale = 1.f / (float) rf->f;
    }

    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(kda_dim_ > 0 && kda_dim_ % 32 == 0 && kda_dim_ <= 256, "kda.head_dim is not a multiple of 32 up to 256");
    need(kda_lb_ < 0.f, "kda.gate_lower_bound must be negative");
    need(qk_rope_ > 0 && qk_rope_ % 2 == 0 && qk_nope_ > 0, "bad MLA rope/nope dimensions");
    need(mla_k_cache_ <= 1024, "MLA kv_lora_rank + rope_dim exceeds 1024");
    need(!kv_is_quant(opt_.kv_format) || (mla_k_cache_ % 32 == 0),
         "quantized MLA KV requires (kv_lora_rank + rope_dim) to be a multiple of 32");
    need(gating_func_ == 1 || gating_func_ == 2, "expert_gating_func must be softmax (1) or sigmoid (2)");
    need(n_expert_groups_ >= 1 && n_expert_groups_ <= 64 && (n_expert_ == 0 || n_expert_ % n_expert_groups_ == 0) &&
             n_group_used_ >= 1 && n_group_used_ <= n_expert_groups_,
         "invalid expert_group_count / expert_group_used_count");

    clamp_exp_ = clamp_limits(find("swiglu_clamp_exp"), n_layer_);
    clamp_shexp_ = find("swiglu_clamp_shexp") ? clamp_limits(find("swiglu_clamp_shexp"), n_layer_) : clamp_exp_;

    if (looped_) {
        core_start_ = shape_i("loop.start");
        core_end_ = shape_i("loop.end");
        n_passes_file_ = shape_i("loop.count");
        gate_rank_ = shape_i("loop.gate_rank");
        need(n_passes_file_ >= 1 && gate_rank_ > 0 && core_start_ >= 0 && core_start_ < core_end_ &&
                 core_end_ <= n_layer_,
             "invalid loop.{start,end,count,gate_rank}");
        n_passes_run_ = n_passes_file_;
        int req = opt_.loop_count;
        if (req <= 0) {
            if (const char* env = std::getenv("STRATA_LOOP_COUNT")) req = std::atoi(env);
            else if (const char* env2 = std::getenv("LLAMA_LOOP_COUNT")) req = std::atoi(env2);
        }
        if (req > 0) {
            if (req <= n_passes_file_) {
                n_passes_run_ = req;
                if (n_passes_run_ != n_passes_file_)
                    std::fprintf(stderr, "strata-poly: bailingmoe3_loop: loop count override %d (file has %d)\n",
                                 n_passes_run_, n_passes_file_);
            } else {
                std::fprintf(stderr, "strata-poly: bailingmoe3_loop: ignoring loop_count=%d > file loop.count=%d\n",
                             req, n_passes_file_);
            }
        }
    }

    if (other) {
        dg_ = std::move(other);
        load_dflash_shape();
        block_ = dg_.get();
        block_layer_ = false;
        dflash_ = true;
        draft_ = true;
    }
}

void BailingMoe3::load_drafter() {
    if (!dflash_) return;
    const Shards& g = *dg_;
    auto up = [&](const std::string& name, int64_t a, int64_t b, Want w) {
        return upload(g.find(name), name, a, b, w);
    };
    d_fc_ = up("dflash.fc.weight", (int64_t) d_n_taps_ * n_embd_, n_embd_, kGuessMat);
    d_hnorm_ = up("dflash.hidden_norm.weight", n_embd_, 1, kF32);
    d_norm_ = up("dflash.output_norm.weight", n_embd_, 1, kF32);
    for (int l = 0; l < d_n_layer_; ++l) {
        DFlashBlock& D = dblocks_[(size_t) l];
        const std::string p = "dflash.blk." + std::to_string(l) + ".";
        D.attn_norm = up(p + "attn_norm.weight", n_embd_, 1, kF32);
        D.wq = up(p + "attn_q.weight", n_embd_, (int64_t) d_n_head_ * d_head_dim_, kGuessMat);
        D.wk = up(p + "attn_k.weight", n_embd_, (int64_t) d_n_kv_ * d_head_dim_, kGuessMat);
        D.wv = up(p + "attn_v.weight", n_embd_, (int64_t) d_n_kv_ * d_head_dim_, kGuessMat);
        D.q_norm = up(p + "attn_q_norm.weight", d_head_dim_, 1, kF32);
        D.k_norm = up(p + "attn_k_norm.weight", d_head_dim_, 1, kF32);
        D.wo = up(p + "attn_output.weight", (int64_t) d_n_head_ * d_head_dim_, n_embd_, kGuessMat);
        D.ffn_norm = up(p + "ffn_norm.weight", n_embd_, 1, kF32);
        D.ffn_gate = up(p + "ffn_gate.weight", n_embd_, d_ff_, kGuessMat);
        D.ffn_up = up(p + "ffn_up.weight", n_embd_, d_ff_, kGuessMat);
        D.ffn_down = up(p + "ffn_down.weight", d_ff_, n_embd_, kGuessMat);
    }
}

void BailingMoe3::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b, Want w = kAnyMat) {
        return upload(tensor(il, n), blk(il, n), a, b, w);
    };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };
    auto rank = [&](const char* n) {
        const TensorInfo* t = tensor(il, n);
        if (!t || t->shape.size() < 2) throw std::runtime_error("the GGUF has no matrix " + blk(il, n));
        return (int64_t) t->shape[1];
    };

    const bool in_core = looped_ && il >= core_start_ && il < core_end_;
    B.n_slots = (in_core && n_passes_run_ > 1) ? n_passes_run_ : 1;

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    L.fixed = true;  // both KDA and MLA support CUDA graph capture via at_

    B.mla = has("attn_kv_a_mqa.weight");
    if (B.mla) {
        if (q_rank_ > 0) {
            B.q_a = mat("attn_q_a.weight", n_embd_, q_rank_);
            B.q_a_norm = f32("attn_q_a_norm.weight", q_rank_);
            B.q_b = mat("attn_q_b.weight", q_rank_, (int64_t) n_head_ * mla_k_);
        } else {
            B.wq_direct = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * mla_k_);
        }
        B.kv_a = mat("attn_kv_a_mqa.weight", n_embd_, mla_k_cache_);
        B.kv_a_norm = f32("attn_kv_a_norm.weight", kv_rank_);
        B.k_b = mat("attn_k_b.weight", qk_nope_, (int64_t) kv_rank_ * n_head_, kFloatMat);
        B.v_b = mat("attn_v_b.weight", kv_rank_, (int64_t) mla_v_ * n_head_, kFloatMat);
        if (has("attn_gate.weight")) B.attn_gate = mat("attn_gate.weight", n_embd_, n_head_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * mla_v_, n_embd_);
        if (runs(il)) n_mla_slots_ += B.n_slots;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, d_inner_);
        B.wk = mat("attn_k.weight", n_embd_, d_inner_);
        B.wv = mat("attn_v.weight", n_embd_, d_inner_);
        B.wo = mat("attn_output.weight", d_inner_, n_embd_);
        B.conv_q = f32("ssm_conv1d_q.weight", kConv, d_inner_);
        B.conv_k = f32("ssm_conv1d_k.weight", kConv, d_inner_);
        B.conv_v = f32("ssm_conv1d_v.weight", kConv, d_inner_);

        B.has_f_b = has("ssm_f_b.weight");
        if (B.has_f_b) {
            const int64_t fr = rank("ssm_f_a.weight");
            gate_rank_kda_ = std::max(gate_rank_kda_, fr);
            B.f_a = mat("ssm_f_a.weight", n_embd_, fr);
            B.f_b = mat("ssm_f_b.weight", fr, d_inner_);
        } else {
            B.f_a = mat("ssm_f_a.weight", n_embd_, d_inner_);
        }
        B.dt_b = f32("ssm_dt.bias", d_inner_);
        B.beta = mat("ssm_beta.weight", n_embd_, n_head_);

        // bailingmoe3.cpp computes gate = lower_bound * sigmoid(g1 * ssm_a).
        // kda_step_kernel computes exp(lower_bound / (1 + exp(g1 * a_dev))) = exp(lower_bound * sigmoid(-(g1 * a_dev))).
        // Negating ssm_a on upload matches bailingmoe3.cpp regardless of ssm_a's stored sign.
        const TensorInfo* a_t = tensor(il, "ssm_a");
        if (!a_t || (int64_t) a_t->elements() != n_head_)
            throw std::runtime_error(blk(il, "ssm_a") + " missing or wrong size");
        const int64_t a0 = (int64_t) a_t->shape[0];
        const int64_t a1 = (int64_t) (a_t->elements() / std::max<uint64_t>(a_t->shape[0], 1));
        B.a = upload(a_t, blk(il, "ssm_a"), a0, a1, kF32, [](float v) { return -v; });

        B.has_g_b = has("ssm_g_b.weight");
        if (B.has_g_b) {
            const int64_t gr = rank("ssm_g_a.weight");
            gate_rank_kda_ = std::max(gate_rank_kda_, gr);
            B.g_a = mat("ssm_g_a.weight", n_embd_, gr);
            B.g_b = mat("ssm_g_b.weight", gr, d_inner_);
        } else {
            B.g_a = mat("ssm_g_a.weight", n_embd_, d_inner_);
        }
        B.o_norm = f32("ssm_norm.weight", kda_dim_);
        if (runs(il)) n_kda_slots_ += B.n_slots;
    }

    if (in_core && n_passes_run_ > 1) {
        B.has_loop_ctrl = true;
        B.loop_msg_query = f32("loop_msg_query.weight", n_embd_, 2);
        B.loop_attn_down = f32("loop_attn_ctrl_down.weight", (int64_t) 2 * n_embd_, gate_rank_);
        B.loop_attn_gain = f32("loop_attn_ctrl_gain.weight", gate_rank_, n_embd_);
        B.loop_attn_forget = f32("loop_attn_ctrl_forget.weight", gate_rank_, n_embd_);
        B.loop_ffn_down = f32("loop_ffn_ctrl_down.weight", (int64_t) 2 * n_embd_, gate_rank_);
        B.loop_ffn_gain = f32("loop_ffn_ctrl_gain.weight", gate_rank_, n_embd_);
        B.loop_ffn_forget = f32("loop_ffn_ctrl_forget.weight", gate_rank_, n_embd_);
    }

    if (il < n_dense_lead_ || !has("ffn_gate_inp.weight")) {
        B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
        return;
    }
    load_moe(il);
    B.probs_b.assign((size_t) n_expert_, 0.f);
    if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
        if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
            throw std::runtime_error(b->name + " is " + shape_of(*b) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
        home(*b).payload(*b);
        std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
    }
}

size_t BailingMoe3::recurrent_floats() const {
    return (size_t) n_kda_slots_ * (size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_);
}

int BailingMoe3::widest() const {
    const int d_wide = dflash_ ? std::max({d_n_taps_ * n_embd_, d_n_head_ * d_head_dim_, d_ff_}) : 0;
    return std::max({d_inner_, n_head_ * mla_k_, n_head_ * mla_v_, q_rank_, mla_k_cache_, (int) gate_rank_kda_,
                     looped_ ? 2 * n_embd_ : n_embd_, d_wide});
}

void BailingMoe3::alloc_caches() {
    const size_t conv_n = size_t(3) * d_inner_ * (kConv - 1);
    const size_t s_n = size_t(n_head_) * kda_dim_ * kda_dim_;
    const bool qkv = kv_is_quant(opt_.kv_format);
    const size_t lat_row = (size_t) mla_k_cache_ * sizeof(uint16_t);
    const size_t lat_crow = kv_codes_bytes(opt_.kv_format, (size_t) mla_k_cache_);
    const size_t lat_srow = (size_t) (mla_k_cache_ / 32) * sizeof(uint16_t);
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.mla) {
            if (qkv) {
                B.lat_codes.resize((size_t) B.n_slots, nullptr);
                B.lat_scales.resize((size_t) B.n_slots, nullptr);
                for (int p = 0; p < B.n_slots; ++p) {
                    B.lat_codes[(size_t) p] = (int8_t*) kv_alloc(lat_crow, 1);
                    B.lat_scales[(size_t) p] = (uint16_t*) kv_alloc(lat_srow, 1);
                }
            } else {
                B.lat.resize((size_t) B.n_slots, nullptr);
                for (int p = 0; p < B.n_slots; ++p) B.lat[(size_t) p] = (uint16_t*) kv_alloc(lat_row, 1);
            }
        } else {
            B.conv.resize((size_t) B.n_slots, nullptr);
            B.s.resize((size_t) B.n_slots, nullptr);
            for (int p = 0; p < B.n_slots; ++p) {
                B.conv[(size_t) p] = st;
                st += conv_n;
                B.s[(size_t) p] = st;
                st += s_n;
            }
        }
    }
    if (dflash_ && !next_) {
        const size_t d_elems = (size_t) d_n_kv_ * d_head_dim_;
        const size_t d_row = d_elems * sizeof(uint16_t);
        const size_t d_crow = kv_codes_bytes(opt_.kv_format, d_elems);
        const size_t d_srow = (d_elems / 32) * sizeof(uint16_t);
        for (DFlashBlock& D : dblocks_) {
            if (qkv) {
                D.k_codes = (int8_t*) kv_alloc(d_crow, 1);
                D.k_scales = (uint16_t*) kv_alloc(d_srow, 1);
                D.v_codes = (int8_t*) kv_alloc(d_crow, 1);
                D.v_scales = (uint16_t*) kv_alloc(d_srow, 1);
            } else {
                D.k = (uint16_t*) kv_alloc(d_row, 1);
                D.v = (uint16_t*) kv_alloc(d_row, 1);
            }
        }
    }
}

void BailingMoe3::assign_scratch() {
    const size_t n = (size_t) rows_;
    const size_t d = n * d_inner_;

    // KDA scratch
    proj_ = fbuf(3 * d);
    qkv_ = fbuf(3 * d);
    if (gate_rank_kda_ > 0) {
        fa_ = fbuf(n * (size_t) gate_rank_kda_);
        ga_ = fbuf(n * (size_t) gate_rank_kda_);
    }
    g1_ = fbuf(d);
    g2_ = fbuf(d);
    beta_ = fbuf(n * n_head_);
    gated_ = fbuf(d);

    // MLA scratch
    if (q_rank_ > 0) {
        q_t1_ = fbuf(n * q_rank_);
        q_qr_ = fbuf(n * q_rank_);
    }
    q_all_ = fbuf(n * n_head_ * mla_k_);
    q_nope_ = fbuf(n * n_head_ * qk_nope_);
    q_abs_ = fbuf(n * n_head_ * kv_rank_);
    q_mla_ = fbuf(n * n_head_ * mla_k_cache_);
    kv_all_ = fbuf(n * mla_k_cache_);
    kv_mla_ = fbuf(n * mla_k_cache_);
    mla_tmp_ = fbuf(mla_work_floats(kMlaSplits, kMlaSplitMaxRows, n_head_, mla_k_cache_, kv_rank_));
    kqv_ = fbuf(n * n_head_ * kv_rank_);
    vout_ = fbuf(n * n_head_ * mla_v_);
    attn_gate_ = fbuf(n * n_head_);

    // Loop scratch
    if (has_loop()) {
        const size_t n_core = (size_t) (core_end_ - core_start_);
        h_prelude_ = fbuf(n * n_embd_);
        const int n_bufs = n_passes_run_ > 2 ? 2 : 1;
        for (int b = 0; b < n_bufs; ++b) {
            raw_stack_[b] = fbuf(n * n_core * n_embd_);
            key_stack_[b] = fbuf(n * n_core * n_embd_);
        }
        m_attn_ = fbuf(n * n_embd_);
        m_ffn_ = fbuf(n * n_embd_);
        loop_cat_ = fbuf(n * 2 * n_embd_);
        loop_r_ = fbuf(n * gate_rank_);
        loop_f_ = fbuf(n * n_embd_);
        loop_g_ = fbuf(n * n_embd_);
    }

    // DFlash scratch
    if (dflash_ && !next_) {
        const size_t b = (size_t) d_block_size_;
        const size_t nw = (size_t) std::max(1, opt_.window);
        const size_t kv_rows = std::max(n, b);
        d_aux_ = fbuf(n * (size_t) d_n_taps_ * n_embd_);
        d_aux_win_ = fbuf(nw * (size_t) d_n_taps_ * n_embd_);
        d_ctx_ = fbuf(n * n_embd_);
        d_h_ = fbuf(b * n_embd_);
        d_out_ = fbuf(b * n_embd_);
        d_xn_ = fbuf(b * n_embd_);
        d_cur_ = fbuf(b * n_embd_);
        d_q_ = fbuf(b * (size_t) d_n_head_ * d_head_dim_);
        d_k_ = fbuf(kv_rows * (size_t) d_n_kv_ * d_head_dim_);
        d_v_ = fbuf(kv_rows * (size_t) d_n_kv_ * d_head_dim_);
        d_ao_ = fbuf(b * (size_t) d_n_head_ * d_head_dim_);
        d_g_ = fbuf(b * (size_t) d_ff_);
        d_u_ = fbuf(b * (size_t) d_ff_);
        d_f_ = fbuf(b * (size_t) d_ff_);
        d_score_chunk_ = std::min(4, d_block_size_);
        d_score_ = fbuf((size_t) d_score_chunk_ * (size_t) d_n_head_ * (size_t) opt_.max_context);
        if (!d_h_guesses_) {
            ck(cudaMallocHost(&d_h_guesses_, 32 * sizeof(Likeliest)), "dflash pinned guesses");
        }
    }
}

void BailingMoe3::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.mla) return;
    const size_t slot_n = size_t(3) * d_inner_ * (kConv - 1) + size_t(n_head_) * kda_dim_ * kda_dim_;
    for (int p = 0; p < B.n_slots; ++p) {
        ck(cudaMemcpy(dst + (size_t) (B.conv[(size_t) p] - state_) * sizeof(float), B.conv[(size_t) p],
                      slot_n * sizeof(float), cudaMemcpyDeviceToHost),
           "save state");
    }
}

size_t BailingMoe3::card_row_bytes() const {
    const size_t per_slot = kv_is_quant(opt_.kv_format)
                                ? (kv_codes_bytes(opt_.kv_format, (size_t) mla_k_cache_) +
                                   (size_t) (mla_k_cache_ / 32) * sizeof(uint16_t))
                                : (size_t) mla_k_cache_ * sizeof(uint16_t);
    size_t total = (size_t) n_mla_slots_ * per_slot;
    if (dflash_ && !next_) {
        const size_t d_elems = (size_t) d_n_kv_ * d_head_dim_;
        const size_t d_per = kv_is_quant(opt_.kv_format)
                                 ? 2 * (kv_codes_bytes(opt_.kv_format, d_elems) + (d_elems / 32) * sizeof(uint16_t))
                                 : 2 * d_elems * sizeof(uint16_t);
        total += (size_t) d_n_layer_ * d_per;
    }
    return total;
}

void BailingMoe3::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const bool qkv = kv_is_quant(opt_.kv_format);
    const size_t row = (size_t) mla_k_cache_ * sizeof(uint16_t);
    const size_t crow = kv_codes_bytes(opt_.kv_format, (size_t) mla_k_cache_);
    const size_t srow = (size_t) (mla_k_cache_ / 32) * sizeof(uint16_t);
    const size_t at = (size_t) first, rows = (size_t) n;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.mla || rows == 0) continue;
        for (int p = 0; p < B.n_slots; ++p) {
            if (qkv) {
                ck(cudaMemcpy(dst, (const uint8_t*) B.lat_codes[(size_t) p] + at * crow, rows * crow,
                              cudaMemcpyDeviceToHost),
                   "save rows");
                dst += rows * crow;
                ck(cudaMemcpy(dst, (const uint8_t*) B.lat_scales[(size_t) p] + at * srow, rows * srow,
                              cudaMemcpyDeviceToHost),
                   "save rows");
                dst += rows * srow;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) B.lat[(size_t) p] + at * row, rows * row, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += rows * row;
            }
        }
    }
    if (dflash_ && !next_ && rows > 0) {
        const size_t d_elems = (size_t) d_n_kv_ * d_head_dim_;
        const size_t drow = d_elems * sizeof(uint16_t);
        const size_t dcrow = kv_codes_bytes(opt_.kv_format, d_elems);
        const size_t dsrow = (d_elems / 32) * sizeof(uint16_t);
        for (const DFlashBlock& D : dblocks_) {
            if (qkv) {
                ck(cudaMemcpy(dst, (const uint8_t*) D.k_codes + at * dcrow, rows * dcrow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * dcrow;
                ck(cudaMemcpy(dst, (const uint8_t*) D.k_scales + at * dsrow, rows * dsrow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * dsrow;
                ck(cudaMemcpy(dst, (const uint8_t*) D.v_codes + at * dcrow, rows * dcrow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * dcrow;
                ck(cudaMemcpy(dst, (const uint8_t*) D.v_scales + at * dsrow, rows * dsrow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * dsrow;
            } else {
                ck(cudaMemcpy(dst, (const uint8_t*) D.k + at * drow, rows * drow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * drow;
                ck(cudaMemcpy(dst, (const uint8_t*) D.v + at * drow, rows * drow, cudaMemcpyDeviceToHost), "save rows");
                dst += rows * drow;
            }
        }
    }
}

void BailingMoe3::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const bool qkv = kv_is_quant(opt_.kv_format);
    const size_t row = (size_t) mla_k_cache_ * sizeof(uint16_t);
    const size_t crow = kv_codes_bytes(opt_.kv_format, (size_t) mla_k_cache_);
    const size_t srow = (size_t) (mla_k_cache_ / 32) * sizeof(uint16_t);
    const size_t at = (size_t) first, rows = (size_t) n, skip = (size_t) (first - from), all = (size_t) count;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.mla || rows == 0) continue;
        for (int p = 0; p < B.n_slots; ++p) {
            if (qkv) {
                ck(cudaMemcpy((uint8_t*) B.lat_codes[(size_t) p] + at * crow, src + skip * crow, rows * crow,
                              cudaMemcpyHostToDevice),
                   "load rows");
                src += all * crow;
                ck(cudaMemcpy((uint8_t*) B.lat_scales[(size_t) p] + at * srow, src + skip * srow, rows * srow,
                              cudaMemcpyHostToDevice),
                   "load rows");
                src += all * srow;
            } else {
                ck(cudaMemcpy((uint8_t*) B.lat[(size_t) p] + at * row, src + skip * row, rows * row,
                              cudaMemcpyHostToDevice),
                   "load rows");
                src += all * row;
            }
        }
    }
    if (dflash_ && !next_ && rows > 0) {
        const size_t d_elems = (size_t) d_n_kv_ * d_head_dim_;
        const size_t drow = d_elems * sizeof(uint16_t);
        const size_t dcrow = kv_codes_bytes(opt_.kv_format, d_elems);
        const size_t dsrow = (d_elems / 32) * sizeof(uint16_t);
        for (DFlashBlock& D : dblocks_) {
            if (qkv) {
                ck(cudaMemcpy((uint8_t*) D.k_codes + at * dcrow, src + skip * dcrow, rows * dcrow, cudaMemcpyHostToDevice), "load rows");
                src += all * dcrow;
                ck(cudaMemcpy((uint8_t*) D.k_scales + at * dsrow, src + skip * dsrow, rows * dsrow, cudaMemcpyHostToDevice), "load rows");
                src += all * dsrow;
                ck(cudaMemcpy((uint8_t*) D.v_codes + at * dcrow, src + skip * dcrow, rows * dcrow, cudaMemcpyHostToDevice), "load rows");
                src += all * dcrow;
                ck(cudaMemcpy((uint8_t*) D.v_scales + at * dsrow, src + skip * dsrow, rows * dsrow, cudaMemcpyHostToDevice), "load rows");
                src += all * dsrow;
            } else {
                ck(cudaMemcpy((uint8_t*) D.k + at * drow, src + skip * drow, rows * drow, cudaMemcpyHostToDevice), "load rows");
                src += all * drow;
                ck(cudaMemcpy((uint8_t*) D.v + at * drow, src + skip * drow, rows * drow, cudaMemcpyHostToDevice), "load rows");
                src += all * drow;
            }
        }
    }
}

void BailingMoe3::on_loop_pass(int pass, int n) {
    const size_t bytes = (size_t) n * n_embd_ * sizeof(float);
    if (pass == 0) {
        ck(cudaMemcpyAsync(h_prelude_, r_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "loop save prelude");
        stack_prev_ = 0;
        stack_cur_ = 0;
    } else {
        ck(cudaMemcpyAsync(r_, h_prelude_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "loop restore prelude");
        stack_prev_ = (pass - 1) & (n_passes_run_ > 2 ? 1 : 0);
        stack_cur_ = pass & (n_passes_run_ > 2 ? 1 : 0);
    }
}

void BailingMoe3::on_loop_layer_done(int il, int pass, int n) {
    if (pass + 1 >= n_passes_run_) return;
    loop_store_state(r_, raw_stack_[stack_cur_], key_stack_[stack_cur_], core_end_ - core_start_, il - core_start_,
                     n_embd_, n, kLoopNormEps, st_);
}

void BailingMoe3::apply_loop_ctrl(const Dev& down, const Dev& forget, const Dev& gain,
                                  const float* cur, const float* msg, float* out, int n) {
    loop_cat_rms_norm(cur, msg, loop_cat_, n_embd_, n, kLoopNormEps, st_);
    lin(down, loop_cat_, loop_r_, n);
    lin(forget, loop_r_, loop_f_, n);
    lin(gain, loop_r_, loop_g_, n);
    loop_gate_apply(cur, msg, loop_f_, loop_g_, out, (size_t) n * n_embd_, st_);
}

void BailingMoe3::kda(Block& B, int slot, int n) {
    const size_t d = (size_t) n * d_inner_;
    float* conv_st = B.conv[(size_t) slot];
    float* s_st = B.s[(size_t) slot];

    lin(B.wq, xn_, proj_, n, xq_);
    lin(B.wk, xn_, proj_ + d, n, xq_);
    lin(B.wv, xn_, proj_ + 2 * d, n, xq_);
    kda_conv(proj_, conv_st, fp(B.conv_q), fp(B.conv_k), fp(B.conv_v), qkv_, d_inner_, n, st_,
             snap_bits_ ? snap_at_ + (conv_st - state_) : nullptr, rec_n_, std::popcount(snap_bits_));

    if (B.has_f_b) {
        lin(B.f_a, xn_, fa_, n, xq_);
        lin(B.f_b, fa_, g1_, n);
    } else {
        lin(B.f_a, xn_, g1_, n, xq_);
    }
    add_bias(fp(B.dt_b), g1_, d_inner_, n, st_);
    lin(B.beta, xn_, beta_, n, xq_);
    if (B.has_g_b) {
        lin(B.g_a, xn_, ga_, n, xq_);
        lin(B.g_b, ga_, g2_, n);
    } else {
        lin(B.g_a, xn_, g2_, n, xq_);
    }
    kda_step(qkv_, g1_, fp(B.a), beta_, s_st, g2_, fp(B.o_norm), gated_, kda_dim_, n_head_, n, kda_lb_, rms_eps_, st_,
             snap_bits_ ? snap_at_ + (s_st - state_) : nullptr, rec_n_, std::popcount(snap_bits_));
    lin(B.wo, gated_, ao_, n);
}

void BailingMoe3::mla(Block& B, int slot, int64_t pos, int n) {
    const long long* at = recording_ ? at_ : nullptr;
    const bool qkv = kv_is_quant(opt_.kv_format);
    const int kkind = kv_kind(opt_.kv_format);
    uint16_t* lat = qkv ? nullptr : B.lat[(size_t) slot];
    const Kvq8 lat_q = qkv ? Kvq8{B.lat_codes[(size_t) slot], B.lat_scales[(size_t) slot], kkind} : Kvq8{};

    if (q_rank_ > 0) {
        lin(B.q_a, xn_, q_t1_, n, xq_);
        rms_norm(q_t1_, fp(B.q_a_norm), q_qr_, q_rank_, n, rms_eps_, st_);
        lin(B.q_b, q_qr_, q_all_, n);
    } else {
        lin(B.wq_direct, xn_, q_all_, n, xq_);
    }
    // Rotate q_pe in place (interleaved pairs)
    dsv4_rope(q_all_, q_all_, mla_k_, n_head_, qk_nope_, qk_rope_, rope_, pos, 1, n, false, 0.f, false, st_, at);
    bailing_split_nope(q_all_, q_nope_, mla_k_, qk_nope_, n_head_ * n, st_);
    lin(B.k_b, q_nope_, q_abs_, n, nullptr, kv_rank_);
    bailing_concat_q(q_abs_, q_all_, q_mla_, kv_rank_, qk_nope_, qk_rope_, n_head_ * n, st_);

    lin(B.kv_a, xn_, kv_all_, n, xq_);
    // Rotate k_pe in place (interleaved pairs), RMSNorm kv prefix, store [kv, k_pe] to fp16 or quantized cache
    dsv4_rope(kv_all_, kv_all_, mla_k_cache_, 1, kv_rank_, qk_rope_, rope_, pos, 1, n, false, 0.f, false, st_, at);
    bailing_norm_kv_prefix(kv_all_, fp(B.kv_a_norm), kv_mla_, kv_rank_, qk_rope_, n, rms_eps_, st_);
    if (qkv) {
        if (at) store_kv_q_at(kv_mla_, B.lat_codes[(size_t) slot], B.lat_scales[(size_t) slot], mla_k_cache_, at, n, 0,
                              kkind, st_);
        else store_kv_q(kv_mla_, B.lat_codes[(size_t) slot], B.lat_scales[(size_t) slot], mla_k_cache_, pos, n, kkind,
                        st_);
    } else {
        if (at) store_f16_at(kv_mla_, lat, mla_k_cache_, at, n, 0, st_);
        else store_f16(kv_mla_, lat, mla_k_cache_, pos, n, st_);
    }

    const float kq_scale = 1.f / std::sqrt((float) mla_k_);
    mla_attend(q_mla_, lat, pos, n, mla_tmp_, kMlaSplits, kMlaSplitMaxRows, kqv_, mla_k_cache_, kv_rank_, n_head_,
               kq_scale, st_, at, blas_, lat_q);

    lin(B.v_b, kqv_, vout_, n, nullptr, mla_v_);
    if (B.attn_gate.p) {
        lin(B.attn_gate, xn_, attn_gate_, n, xq_);
        mul_sigmoid(vout_, attn_gate_, mla_v_, n * n_head_, 1, true, st_);
    }
    lin(B.wo, vout_, ao_, n);
}

void BailingMoe3::dense_ffn(Block& B, int il, int n) {
    lin(B.ffn_gate, xn_, g_, n, xq_);
    lin(B.ffn_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_, clamp_shexp_[(size_t) il], st_);
    lin(B.ffn_down, h_, fo_, n);
}

void BailingMoe3::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int slot = (B.n_slots > 1) ? active_pass_ : 0;
    const bool use_loop = B.has_loop_ctrl && active_pass_ > 0;

    if (use_loop) {
        loop_mix(key_stack_[stack_prev_], raw_stack_[stack_prev_], fp(B.loop_msg_query), m_attn_, m_ffn_,
                 core_end_ - core_start_, n_embd_, n, st_);
        apply_loop_ctrl(B.loop_attn_down, B.loop_attn_forget, B.loop_attn_gain, r_, m_attn_, cur_, n);
        rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    } else {
        rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    }
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.mla) mla(B, slot, pos_, n);
    else kda(B, slot, n);
    dbg("attn", il, ao_, n_embd_);
    axpy(ao_, 1.f, r_, n * n_embd_, true, st_);

    if (use_loop) {
        apply_loop_ctrl(B.loop_ffn_down, B.loop_ffn_forget, B.loop_ffn_gain, r_, m_ffn_, cur_, n);
        rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    } else {
        rms_norm(r_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    }
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!L.moe) {
        dense_ffn(B, il, n);
        dbg("ffn", il, fo_, n_embd_);
        axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
        maybe_tap_dflash(il, n);
    } else if (!batched(L, n)) {
        moe_router(L, n);
    }
}

void BailingMoe3::layer_tail(Layer&, int il, int n) {
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
    maybe_tap_dflash(il, n);
}

void BailingMoe3::maybe_tap_dflash(int il, int n) {
    if (!dflash_ || next_ || il < 0 || il >= (int) d_tap_idx_.size()) return;
    const int tap = d_tap_idx_[(size_t) il];
    if (tap < 0) return;
    const bool in_core = has_loop() && il >= core_start_ && il < core_end_;
    if (in_core && active_pass_ != d_tap_pass_) return;
    dflash_scatter_aux(r_, windowed_ ? d_aux_win_ : d_aux_, n_embd_, d_n_taps_, tap, n, st_);
}

void BailingMoe3::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    if (has_loop()) {
        const ptrdiff_t core_stride = (ptrdiff_t) (core_end_ - core_start_) * n_embd_;
        if (h_prelude_) h_prelude_ += by * n_embd_;
        for (int b = 0; b < 2; ++b) {
            if (raw_stack_[b]) raw_stack_[b] += by * core_stride;
            if (key_stack_[b]) key_stack_[b] += by * core_stride;
        }
    }
    if (dflash_ && !next_) {
        const ptrdiff_t aux_stride = (ptrdiff_t) d_n_taps_ * n_embd_;
        if (d_aux_) d_aux_ += by * aux_stride;
        if (d_aux_win_) d_aux_win_ += by * aux_stride;
    }
}

void BailingMoe3::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void BailingMoe3::draft_rows(const int32_t*, int, int n) {
    ahead_pos_ = -1;
    if (!dflash_ || next_ || n <= 0) return;
    // Commit all n target context rows (ignoring `first`: DFlash draft_step only writes ephemeral block KVs).
    // When called from keep(), win_ > 0 so d_aux_win_ holds the window's tapped target features untouched by any re-run.
    const float* aux_src = (win_ > 0) ? d_aux_win_ : d_aux_;
    const bool qkv = kv_is_quant(opt_.kv_format);
    const int kkind = kv_kind(opt_.kv_format);
    const int kv_width = d_n_kv_ * d_head_dim_;

    lin(d_fc_, aux_src, d_ctx_, n);
    rms_norm(d_ctx_, fp(d_hnorm_), d_ctx_, n_embd_, n, d_eps_, st_);
    const void* ctx_q = nullptr;
    if (n < kStageRows) {
        kernels::native_quantize_q8_1(d_ctx_, xq_, n_embd_ * n, 1, st_);
        ctx_q = xq_;
    }
    for (int l = 0; l < d_n_layer_; ++l) {
        DFlashBlock& D = dblocks_[(size_t) l];
        lin(D.wk, d_ctx_, d_k_, n, ctx_q);
        lin(D.wv, d_ctx_, d_v_, n, ctx_q);
        head_norm_rope(d_k_, d_head_dim_, fp(D.k_norm), d_k_, d_head_dim_, d_n_kv_, d_head_dim_, d_rope_scale_, pos_,
                       n, d_eps_, st_);
        if (qkv) {
            store_kv_q(d_k_, D.k_codes, D.k_scales, kv_width, pos_, n, kkind, st_);
            store_kv_q(d_v_, D.v_codes, D.v_scales, kv_width, pos_, n, kkind, st_);
        } else {
            store_f16(d_k_, D.k, kv_width, pos_, n, st_);
            store_f16(d_v_, D.v, kv_width, pos_, n, st_);
        }
    }
}

void BailingMoe3::draft_step(int32_t token, int i) {
    int32_t tok = 0;
    float p = 0.f;
    draft_cached(token, i, &tok, &p);
}

bool BailingMoe3::draft_cached(int32_t token, int i, int32_t* out_tok, float* out_prob) {
    if (!dflash_ || next_) return false;
    if (i > 0 && i < d_cached_n_) {
        *out_tok = d_h_guesses_[i].token;
        *out_prob = d_h_guesses_[i].prob;
        return true;
    }
    ck(cudaStreamSynchronize(cs(st_)), "dflash draft");
    const int B = (int) std::min<int64_t>((int64_t) d_block_size_, opt_.max_context - pos_);
    d_block_valid_ = B;
    const int n_pred = std::min({B - 1, std::max(0, opt_.window - 1), 32});
    d_cached_n_ = n_pred;
    if (n_pred <= 0) {
        *out_tok = 0;
        *out_prob = 0.f;
        return true;
    }
    cover(pos_ + B);
    // Embed anchor token at slot 0 and mask_token_id at slots 1..B-1 using the target embedding table.
    for (int off = 0; off < B; off += rows_) {
        const int m = std::min(rows_, B - off);
        if (off > 0) ck(cudaStreamSynchronize(cs(st_)), "dflash embed");
        for (int b = 0; b < m; ++b) {
            const int32_t tok = (off + b == 0) ? token : d_mask_tok_;
            input(tok, pos_ + off + b, h_r_ + (size_t) b * n_embd_);
        }
        copy2(h_r_, d_h_ + (size_t) off * n_embd_, m * n_embd_, nullptr, nullptr, 0, st_);
    }

    const bool qkv = kv_is_quant(opt_.kv_format);
    const int kkind = kv_kind(opt_.kv_format);
    const int kv_width = d_n_kv_ * d_head_dim_;
    const float scale = 1.f / std::sqrt((float) d_head_dim_);

    for (int l = 0; l < d_n_layer_; ++l) {
        DFlashBlock& D = dblocks_[(size_t) l];
        rms_norm(d_h_, fp(D.attn_norm), d_xn_, n_embd_, B, d_eps_, st_);
        kernels::native_quantize_q8_1(d_xn_, xq_, n_embd_ * B, 1, st_);
        lin(D.wq, d_xn_, d_q_, B, xq_);
        lin(D.wk, d_xn_, d_k_, B, xq_);
        lin(D.wv, d_xn_, d_v_, B, xq_);
        head_norm_rope(d_q_, d_head_dim_, fp(D.q_norm), d_q_, d_head_dim_, d_n_head_, d_head_dim_, d_rope_scale_,
                       pos_, B, d_eps_, st_);
        head_norm_rope(d_k_, d_head_dim_, fp(D.k_norm), d_k_, d_head_dim_, d_n_kv_, d_head_dim_, d_rope_scale_,
                       pos_, B, d_eps_, st_);
        if (qkv) {
            store_kv_q(d_k_, D.k_codes, D.k_scales, kv_width, pos_, B, kkind, st_);
            store_kv_q(d_v_, D.v_codes, D.v_scales, kv_width, pos_, B, kkind, st_);
        } else {
            store_f16(d_k_, D.k, kv_width, pos_, B, st_);
            store_f16(d_v_, D.v, kv_width, pos_, B, st_);
        }
        const Kvq8 kq = qkv ? Kvq8{D.k_codes, D.k_scales, kkind} : Kvq8{};
        const Kvq8 vq = qkv ? Kvq8{D.v_codes, D.v_scales, kkind} : Kvq8{};
        attend(d_q_, qkv ? nullptr : D.k, qkv ? nullptr : D.v, pos_, B, d_score_, d_score_chunk_, d_ao_,
               d_head_dim_, d_n_head_, d_n_kv_, scale, st_, 0, 0, true, nullptr, 0, 0, kq, vq);
        lin(D.wo, d_ao_, d_cur_, B);
        axpy(d_cur_, 1.f, d_h_, B * n_embd_, true, st_);

        rms_norm(d_h_, fp(D.ffn_norm), d_xn_, n_embd_, B, d_eps_, st_);
        kernels::native_quantize_q8_1(d_xn_, xq_, n_embd_ * B, 1, st_);
        lin(D.ffn_gate, d_xn_, d_g_, B, xq_);
        lin(D.ffn_up, d_xn_, d_u_, B, xq_);
        swiglu_clamp(d_g_, d_u_, d_f_, B * d_ff_, INFINITY, st_);
        lin(D.ffn_down, d_f_, d_cur_, B);
        axpy(d_cur_, 1.f, d_h_, B * n_embd_, true, st_);
    }
    rms_norm(d_h_, fp(d_norm_), d_out_, n_embd_, B, d_eps_, st_);

    // Batched lm_head across all n_pred draft slots in one weight pass (reads output.weight once instead of n_pred times).
    Dev head = output_;
    const int d_rows = Engine::draft_rows();
    head.n_out = d_rows;
    lin(head, d_out_ + (size_t) n_embd_, wlogits_, n_pred);
    for (int k = 0; k < n_pred; ++k) {
        likeliest(wlogits_ + (size_t) k * d_rows, d_rows, d_h_guesses_ + k, st_);
    }
    ck(cudaStreamSynchronize(cs(st_)), "dflash guesses");
    *out_tok = d_h_guesses_[0].token;
    *out_prob = d_h_guesses_[0].prob;
    return true;
}

void BailingMoe3::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const std::vector<float>& bias = blocks_[(size_t) il].probs_b;
    float* pick = probs + n_expert_;
    if (gating_func_ == 2) {
        for (int e = 0; e < n_expert_; ++e) {
            probs[e] = 1.f / (1.f + std::exp(-logits[e]));
            pick[e] = probs[e] + bias[(size_t) e];
        }
    } else {
        float mx = logits[0];
        for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
        float s = 0.f;
        for (int e = 0; e < n_expert_; ++e) s += probs[e] = std::exp(logits[e] - mx);
        for (int e = 0; e < n_expert_; ++e) {
            probs[e] /= s;
            pick[e] = probs[e] + bias[(size_t) e];
        }
    }
    if (n_expert_groups_ > 1 && n_group_used_ < n_expert_groups_) {
        const int per_grp = n_expert_ / n_expert_groups_;
        float gscore[64];
        for (int g = 0; g < n_expert_groups_; ++g) {
            const int base = g * per_grp;
            float m1 = -INFINITY, m2 = -INFINITY;
            for (int i = 0; i < per_grp; ++i) {
                const float v = pick[base + i];
                if (v > m1) {
                    m2 = m1;
                    m1 = v;
                } else if (v > m2) {
                    m2 = v;
                }
            }
            gscore[g] = per_grp > 1 ? (m1 + m2) : m1;
        }
        uint64_t keep_mask = 0;
        for (int k = 0; k < n_group_used_; ++k) {
            int best = 0;
            for (int g = 1; g < n_expert_groups_; ++g)
                if (gscore[g] > gscore[best]) best = g;
            gscore[best] = -INFINITY;
            keep_mask |= (uint64_t(1) << best);
        }
        for (int e = 0; e < n_expert_; ++e)
            if (!((keep_mask >> (e / per_grp)) & 1ull)) pick[e] = -INFINITY;
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool BailingMoe3::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    const int gate = (gating_func_ == 2) ? 1 : 0;
    if (n_expert_groups_ > 1 && n_group_used_ < n_expert_groups_) {
        bailing_route_grouped(rl_, n_expert_, n_used_, n_expert_groups_, n_group_used_, n, gate, fp(B.probs_b_dev),
                              w_norm_, w_scale_, ids, w, st_);
    } else {
        route_rows(rl_, n_expert_, n_used_, n, gate, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    }
    return true;
}

void BailingMoe3::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
}

}  // namespace strata::poly
