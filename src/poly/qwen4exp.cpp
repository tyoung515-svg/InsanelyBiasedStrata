// src/poly/qwen4exp.cpp - Qwen4-35B-A3B ("qwen4exp") & En-Sane looped-depth ("qwen4exp_loop") layers.
// Reference math: llama.cpp src/models/qwen4exp.cpp and qwen4exp-loop.cpp.
#include "qwen4exp.hpp"

#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kHc = 4;
constexpr int kConv = 4;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr float kLoopNormEps = 1e-6f;
constexpr size_t kAttnScoreFloats = size_t(16) << 20;
constexpr size_t kIdxScoreBytes = size_t(16) << 20;

int64_t read_int_meta(const MetaValue& v) { return static_cast<int64_t>(v.u); }
uint64_t read_u64_meta(const MetaValue& v) { return v.u; }

}  // namespace

void Qwen4Exp::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_slots_ = n_qsa_slots_ = n_ple_layers_ = 0;
    active_pass_ = 0;
}

int Qwen4Exp::streams() const { return hc_; }

void Qwen4Exp::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };

    // Stock qwen4exp block_count excludes nextn (unlike qwen35moe where nextn_predict_layers is counted in block_count).
    const int bc = shape_i("block_count");
    if (n_layer_ < bc && tensor(n_layer_, "hc_attn_norm.weight") != nullptr &&
        tensor(n_layer_, "nextn.eh_proj.weight") == nullptr) {
        n_layer_ = bc;
        // Re-check draft block at the corrected n_layer_ index (explicit --draft-model wins over embedded blk.N)
        if (opt_.draft && opt_.window != 1) {
            const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
            if (dg_ && dg_->find(probe)) block_ = dg_.get();
            else if (gg_->find(probe)) block_ = gg_.get();
            draft_ = block_ != nullptr;
            block_layer_ = draft_;
        }
    }

    hc_ = shape_i("hyper_connection.count");
    hc_lr_ = shape_i("hyper_connection.low_rank");
    hc_dim_ = hc_ * n_embd_;
    need(hc_ == kHc, "hyper_connection.count is not 4");
    need(hc_lr_ > 0 && hc_lr_ % 32 == 0, "bad hyper_connection.low_rank");

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count");
    need(head_dim_ > 0 && head_dim_ <= 256 && head_dim_ % 32 == 0 && shape_i("attention.value_length") == head_dim_,
         "bad attention key/value length");

    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? static_cast<int>(read_int_meta(*rot)) : head_dim_;
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");

    const MetaValue* sec = find("rope.dimension_sections");
    if (sec && sec->type == MetaType::ARRAY && sec->items.size() >= 3) {
        int sections[4] = {}, covered = 0;
        for (size_t i = 0; i < 4 && i < sec->items.size(); ++i)
            covered += sections[i] = static_cast<int>(read_int_meta(sec->items[i]));
        need(covered > 0, "empty rope.dimension_sections");
        sections_ = covered;
    } else {
        sections_ = 1;
    }
    theta_scale_ = std::pow(shape_f("rope.freq_base"), -2.f / float(n_rot_));

    // Gated DeltaNet geometry
    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    need(shape_i("ssm.conv_kernel") == kConv, "ssm.conv_kernel is not 4");
    need(s_dim_ > 0 && s_dim_ % 32 == 0 && s_dim_ <= 256, "ssm.state_size is not a multiple of 32 up to 256");
    need(k_heads_ > 0 && v_heads_ % k_heads_ == 0 && d_inner_ == v_heads_ * s_dim_, "bad ssm head counts");

    // Recurrent vs full attention layer schedule (+1 slot for optional MTP QSA draft block)
    is_recr_.assign(static_cast<size_t>(n_layer_) + 1, 0);
    if (const MetaValue* rl = find("attention.recurrent_layers"); rl && rl->type == MetaType::ARRAY) {
        need(static_cast<int>(rl->items.size()) >= n_layer_, "attention.recurrent_layers too short");
        for (int il = 0; il < n_layer_; ++il) {
            is_recr_[static_cast<size_t>(il)] = (rl->items[static_cast<size_t>(il)].u != 0) ? 1 : 0;
        }
    } else {
        const MetaValue* fai = find("full_attention_interval");
        const int interval = fai ? static_cast<int>(read_int_meta(*fai)) : 4;
        need(interval > 0, "bad full_attention_interval");
        for (int il = 0; il < n_layer_; ++il) {
            is_recr_[static_cast<size_t>(il)] = ((il + 1) % interval != 0) ? 1 : 0;
        }
    }

    // QSA sparse indexer geometry
    const MetaValue* ih = find("attention.indexer.head_count");
    const MetaValue* id = find("attention.indexer.key_length");
    const MetaValue* it = find("attention.indexer.top_k");
    idx_heads_ = ih ? static_cast<int>(read_int_meta(*ih)) : 0;
    idx_dim_ = id ? static_cast<int>(read_int_meta(*id)) : 0;
    idx_top_k_ = it ? static_cast<int>(read_int_meta(*it)) : 0;

    compress_ratios_.assign(static_cast<size_t>(n_layer_) + 1, 0);
    if (const MetaValue* cr = find("attention.compress_ratios"); cr && cr->type == MetaType::ARRAY) {
        for (int il = 0; il < n_layer_ && il < static_cast<int>(cr->items.size()); ++il) {
            const int r = static_cast<int>(read_int_meta(cr->items[static_cast<size_t>(il)]));
            compress_ratios_[static_cast<size_t>(il)] = r;
            if (r > 0) {
                if (kpool_ == 0) kpool_ = r;
                need(kpool_ == r, "qwen4exp: varying attention.compress_ratios across layers is not supported");
            }
        }
    }
    compress_ratios_[static_cast<size_t>(n_layer_)] = kpool_;
    if (kpool_ > 0) {
        need(idx_heads_ > 0 && idx_dim_ > 0 && idx_dim_ <= 256 && idx_dim_ % 32 == 0, "bad QSA indexer geometry");
        need(n_rot_ <= idx_dim_, "rope.dimension_count exceeds indexer.key_length");
        need(idx_top_k_ > 0 && idx_top_k_ % kpool_ == 0, "indexer.top_k is not a multiple of kpool");
    }

    // PLE (Engram) geometry
    is_ple_.assign(static_cast<size_t>(n_layer_) + 1, 0);
    if (const MetaValue* pl = find("ple.layers"); pl && pl->type == MetaType::ARRAY && !pl->items.empty()) {
        for (const MetaValue& itv : pl->items) {
            const int il = static_cast<int>(read_int_meta(itv));
            need(il >= 0 && il < n_layer_, "ple.layers out of range");
            need(is_recr_[static_cast<size_t>(il)] != 0, "PLE layer must be a recurrent layer");
            is_ple_[static_cast<size_t>(il)] = 1;
        }
        ple_ngram_ = shape_i("ple.ngram_size");
        ple_heads_per_ngram_ = shape_i("ple.heads_per_ngram");
        ple_n_heads_ = (ple_ngram_ - 1) * ple_heads_per_ngram_;
        ple_head_dim_ = shape_i("embedding_length_per_layer_input");
        ple_conv_k_ = shape_i("ple.conv_kernel");
        ple_hist_ = (ple_conv_k_ - 1) * ple_ngram_;
        ple_eos_ = shape_i("ple.eos_token_id");
        const MetaValue* img = find("ple.image_token_id");
        ple_image_tok_ = img ? static_cast<int32_t>(read_int_meta(*img)) : ple_eos_;

        need(ple_ngram_ >= 2 && ple_ngram_ <= 8, "ple.ngram_size out of range");
        need(ple_n_heads_ > 0 && ple_head_dim_ * ple_n_heads_ == n_embd_,
             "ple_head_dim * ple_n_heads must equal embedding_length");
        need(ple_conv_k_ >= 2 && ple_hist_ <= 24, "ple.conv_kernel / ngram_size history too large");

        auto read_u64_arr = [&](const char* key, size_t want, std::vector<uint64_t>& out) {
            const MetaValue* mv = find(key);
            need(mv && mv->type == MetaType::ARRAY && mv->items.size() == want, key);
            out.resize(want);
            for (size_t i = 0; i < want; ++i) out[i] = read_u64_meta(mv->items[i]);
        };
        read_u64_arr("ple.layer_multipliers", static_cast<size_t>(ple_ngram_), ple_mult_);
        read_u64_arr("ple.head_offsets", static_cast<size_t>(ple_n_heads_), ple_head_off_);
        read_u64_arr("ple.head_vocab_sizes", static_cast<size_t>(ple_n_heads_), ple_head_vocab_);

        const TensorInfo* pt = gg_->find("per_layer_token_embd.weight");
        need(pt && pt->shape.size() == 2 && static_cast<int>(pt->shape[0]) == ple_head_dim_,
             "per_layer_token_embd.weight missing or bad shape");
        ple_table_rows_ = static_cast<int64_t>(pt->shape[1]);
        for (int h = 0; h < ple_n_heads_; ++h) {
            need(ple_head_vocab_[static_cast<size_t>(h)] > 0 &&
                     static_cast<int64_t>(ple_head_off_[static_cast<size_t>(h)] +
                                          ple_head_vocab_[static_cast<size_t>(h)]) <= ple_table_rows_,
                 "PLE head range exceeds per_layer_token_embd rows");
        }
        const ggml_type_traits* tt = ggml_get_type_traits(static_cast<ggml_type>(pt->type));
        need(tt && tt->blck_size > 0 && ple_head_dim_ % tt->blck_size == 0 &&
                 (pt->type == kTypeF32 || tt->to_float != nullptr),
             "per_layer_token_embd.weight type unsupported");
        ple_table_type_ = pt->type;
        ple_table_row_ = gg_->payload(*pt) / static_cast<size_t>(ple_table_rows_);
        ple_table_ = gg_->data(*pt);

        if (const TensorInfo* ps = gg_->find("per_layer_token_embd.scale")) {
            need(ps->type == kTypeF32 && ps->elements() == 1, "per_layer_token_embd.scale must be F32[1]");
            home(*ps).payload(*ps);
            std::memcpy(&ple_table_scale_, home(*ps).data(*ps), sizeof(float));
        }
    }

    // SwiGLU clamps (unbounded on Qwen4Exp)
    clamp_exp_.assign(static_cast<size_t>(n_layer_) + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;

    if (looped_) {
        core_start_ = shape_i("loop.start");
        core_end_ = shape_i("loop.end");
        n_passes_file_ = shape_i("loop.count");
        gate_rank_ = shape_i("loop.gate_rank");
        need(n_passes_file_ >= 1 && gate_rank_ > 0 && core_start_ >= 0 && core_start_ < core_end_ &&
                 core_end_ <= n_layer_,
             "invalid loop.{start,end,count,gate_rank}");
        for (int il = core_start_; il < n_layer_; ++il) {
            need(is_ple_[static_cast<size_t>(il)] == 0, "qwen4exp_loop: PLE layer must sit before the loop core");
        }
        n_passes_run_ = n_passes_file_;
        int req = opt_.loop_count;
        if (req <= 0) {
            if (const char* env = std::getenv("STRATA_LOOP_COUNT")) req = std::atoi(env);
            else if (const char* env2 = std::getenv("LLAMA_LOOP_COUNT")) req = std::atoi(env2);
        }
        if (req > 0) {
            if (req <= n_passes_file_) {
                n_passes_run_ = req;
                if (n_passes_run_ != n_passes_file_) {
                    std::fprintf(stderr, "strata-poly: qwen4exp_loop: loop count override %d (file has %d)\n",
                                 n_passes_run_, n_passes_file_);
                }
            } else {
                std::fprintf(stderr, "strata-poly: qwen4exp_loop: ignoring loop_count=%d > file loop.count=%d\n",
                             req, n_passes_file_);
            }
        }
    }
}

void Qwen4Exp::load_head() {
    auto f32_top = [&](const char* name, int64_t a, int64_t b = 1) {
        return upload(gg_->find(name), name, a, b, kF32);
    };
    auto mat_top = [&](const char* name, int64_t a, int64_t b) {
        return upload(gg_->find(name), name, a, b, kAnyMat);
    };
    hc_head_norm_ = f32_top("output_hc_norm.weight", hc_dim_);
    hc_head_down_ = mat_top("output_hc_down.weight", hc_dim_, hc_lr_);
    hc_head_up_ = mat_top("output_hc_up.weight", hc_lr_, hc_dim_);
}

void Qwen4Exp::check_draft_block() {
    if (blocks_[static_cast<size_t>(n_layer_)].gdn) {
        throw std::runtime_error("qwen4exp: MTP draft block must be a QSA full-attention layer");
    }
}

void Qwen4Exp::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", static_cast<int64_t>(2) * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", hc_dim_, 1, kF32);
    d_hc_head_norm_ = part("nextn.hc_head_norm.weight", hc_dim_, 1, kF32);
    d_hc_head_down_ = part("nextn.hc_head_down.weight", hc_dim_, hc_lr_, kAnyMat);
    d_hc_head_up_ = part("nextn.hc_head_up.weight", hc_lr_, hc_dim_, kAnyMat);
}

void Qwen4Exp::load_layer(int il) {
    Layer& L = layers_[static_cast<size_t>(il)];
    Block& B = blocks_[static_cast<size_t>(il)];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b, Want w = kAnyMat) {
        return upload(tensor(il, n), blk(il, n), a, b, w);
    };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };

    const bool in_core = looped_ && il >= core_start_ && il < core_end_;
    B.n_slots = (in_core && n_passes_run_ > 1) ? n_passes_run_ : 1;

    // Low-rank 4-stream HC modules (replaces attn_norm / ffn_norm)
    B.hc_attn_norm = f32("hc_attn_norm.weight", hc_dim_);
    B.hc_attn_up = mat("hc_attn_up.weight", hc_lr_, hc_dim_);
    if (has("hc_attn_down_inject.weight")) {
        B.hc_attn_down_inject = mat("hc_attn_down_inject.weight", hc_dim_, hc_lr_ + hc_);
    } else {
        B.hc_attn_down = mat("hc_attn_down.weight", hc_dim_, hc_lr_);
        B.hc_attn_inject = mat("hc_attn_inject.weight", hc_dim_, hc_);
    }

    B.hc_ffn_norm = f32("hc_ffn_norm.weight", hc_dim_);
    B.hc_ffn_up = mat("hc_ffn_up.weight", hc_lr_, hc_dim_);
    if (has("hc_ffn_down_inject.weight")) {
        B.hc_ffn_down_inject = mat("hc_ffn_down_inject.weight", hc_dim_, hc_lr_ + hc_);
    } else {
        B.hc_ffn_down = mat("hc_ffn_down.weight", hc_dim_, hc_lr_);
        B.hc_ffn_inject = mat("hc_ffn_inject.weight", hc_dim_, hc_);
    }

    B.is_ple = (is_ple_[static_cast<size_t>(il)] != 0);
    if (B.is_ple) {
        B.ple_key = mat("ple_key.weight", n_embd_, hc_dim_);
        B.ple_value = mat("ple_value.weight", n_embd_, n_embd_);
        B.ple_norm_key = f32("ple_norm_key.weight", hc_dim_);
        B.ple_norm_query = f32("ple_norm_query.weight", hc_dim_);
        B.ple_norm_conv = f32("ple_norm_conv.weight", hc_dim_);
        B.ple_conv1d = f32("ple_conv1d.weight", ple_conv_k_, hc_dim_);
        if (runs(il)) ++n_ple_layers_;
    }

    B.gdn = (is_recr_[static_cast<size_t>(il)] != 0);
    // Both GDN and QSA layers read positions via at_ when recording, so all layers support CUDA graphs.
    L.fixed = true;
    if (B.gdn) {
        if (has("attn_qkv_gate.weight")) {
            B.wqkv_z = mat("attn_qkv_gate.weight", n_embd_, conv_dim_ + d_inner_);
        } else {
            B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        if (has("ssm_beta_alpha.weight")) {
            B.beta_alpha = mat("ssm_beta_alpha.weight", n_embd_, 2 * v_heads_);
        } else {
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
        }
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        if (runs(il)) n_gdn_slots_ += B.n_slots;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, static_cast<int64_t>(2) * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, static_cast<int64_t>(n_kv_) * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, static_cast<int64_t>(n_kv_) * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = mat("attn_output.weight", static_cast<int64_t>(n_head_) * head_dim_, n_embd_);
        B.has_idx = (compress_ratios_[static_cast<size_t>(il)] > 0 && has("indexer.q_proj.weight"));
        if (B.has_idx) {
            B.idx_q = mat("indexer.q_proj.weight", n_embd_, static_cast<int64_t>(idx_heads_) * idx_dim_);
            B.idx_k = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
            B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
        }
        if (runs(il)) n_qsa_slots_ += B.n_slots;
    }

    if (in_core && n_passes_run_ > 1) {
        B.has_loop_ctrl = true;
        B.loop_msg_query = f32("loop_msg_query.weight", n_embd_, 2);
        B.loop_attn_down = f32("loop_attn_ctrl_down.weight", static_cast<int64_t>(2) * n_embd_, gate_rank_);
        B.loop_attn_gain = f32("loop_attn_ctrl_gain.weight", gate_rank_, n_embd_);
        B.loop_attn_forget = f32("loop_attn_ctrl_forget.weight", gate_rank_, n_embd_);
        B.loop_ffn_down = f32("loop_ffn_ctrl_down.weight", static_cast<int64_t>(2) * n_embd_, gate_rank_);
        B.loop_ffn_gain = f32("loop_ffn_ctrl_gain.weight", gate_rank_, n_embd_);
        B.loop_ffn_forget = f32("loop_ffn_ctrl_forget.weight", gate_rank_, n_embd_);
    }

    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
}

size_t Qwen4Exp::recurrent_floats() const {
    const size_t gdn_n = static_cast<size_t>(n_gdn_slots_) *
                         (size_t(3) * conv_dim_ + static_cast<size_t>(v_heads_) * s_dim_ * s_dim_);
    const size_t ple_n = static_cast<size_t>(n_ple_layers_) * static_cast<size_t>(ple_hist_) * hc_dim_;
    return gdn_n + ple_n;
}

int Qwen4Exp::widest() const {
    return std::max({hc_dim_, d_inner_, n_head_ * head_dim_, 2 * n_embd_});
}

void Qwen4Exp::alloc_caches() {
    const size_t past_n = size_t(3) * conv_dim_;
    const size_t s_n = static_cast<size_t>(v_heads_) * s_dim_ * s_dim_;
    const size_t ple_n = static_cast<size_t>(ple_hist_) * hc_dim_;
    const size_t kv_row = static_cast<size_t>(n_kv_) * head_dim_ * sizeof(uint16_t);

    ring_ = (kpool_ > 0) ? (rows_ + kpool_) : 0;
    int n_idx_slots = 0;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        if (runs(il) && blocks_[static_cast<size_t>(il)].has_idx) n_idx_slots += blocks_[static_cast<size_t>(il)].n_slots;
    }
    const size_t ring_n = static_cast<size_t>(ring_) * static_cast<size_t>(idx_dim_);
    float* ring = (n_idx_slots > 0 && ring_n > 0)
                      ? static_cast<float*>(seq_alloc(static_cast<size_t>(n_idx_slots) * ring_n * sizeof(float),
                                                      "QSA indexer ring"))
                      : nullptr;

    float* st = state_;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        Block& B = blocks_[static_cast<size_t>(il)];
        if (!runs(il)) continue;
        if (B.is_ple) {
            B.ple_past = st;
            st += ple_n;
        }
        if (B.gdn) {
            B.past.resize(static_cast<size_t>(B.n_slots), nullptr);
            B.s.resize(static_cast<size_t>(B.n_slots), nullptr);
            for (int p = 0; p < B.n_slots; ++p) {
                B.past[static_cast<size_t>(p)] = st;
                st += past_n;
                B.s[static_cast<size_t>(p)] = st;
                st += s_n;
            }
        } else {
            const bool qkv = kv_is_quant(opt_.kv_format);
            const size_t kv_elems = static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_);
            const size_t codes_row = kv_codes_bytes(opt_.kv_format, kv_elems);
            const size_t scales_row = (kv_elems / 32) * sizeof(uint16_t);
            if (qkv) {
                B.k_codes.resize(static_cast<size_t>(B.n_slots), nullptr);
                B.k_scales.resize(static_cast<size_t>(B.n_slots), nullptr);
                B.v_codes.resize(static_cast<size_t>(B.n_slots), nullptr);
                B.v_scales.resize(static_cast<size_t>(B.n_slots), nullptr);
            } else {
                B.keys.resize(static_cast<size_t>(B.n_slots), nullptr);
                B.vals.resize(static_cast<size_t>(B.n_slots), nullptr);
            }
            if (B.has_idx) {
                B.idx_pool.resize(static_cast<size_t>(B.n_slots), nullptr);
                B.idx_ring.resize(static_cast<size_t>(B.n_slots), nullptr);
            }
            for (int p = 0; p < B.n_slots; ++p) {
                if (qkv) {
                    B.k_codes[static_cast<size_t>(p)] = static_cast<int8_t*>(kv_alloc(codes_row, 1));
                    B.k_scales[static_cast<size_t>(p)] = static_cast<uint16_t*>(kv_alloc(scales_row, 1));
                    B.v_codes[static_cast<size_t>(p)] = static_cast<int8_t*>(kv_alloc(codes_row, 1));
                    B.v_scales[static_cast<size_t>(p)] = static_cast<uint16_t*>(kv_alloc(scales_row, 1));
                } else {
                    B.keys[static_cast<size_t>(p)] = static_cast<uint16_t*>(kv_alloc(kv_row, 1));
                    B.vals[static_cast<size_t>(p)] = static_cast<uint16_t*>(kv_alloc(kv_row, 1));
                }
                if (B.has_idx) {
                    B.idx_pool[static_cast<size_t>(p)] =
                        static_cast<float*>(kv_alloc(static_cast<size_t>(idx_dim_) * sizeof(float), kpool_));
                    B.idx_ring[static_cast<size_t>(p)] = ring;
                    ring += ring_n;
                }
            }
        }
    }

    // Check if any QSA layer lacks an indexer (dense fallback needs full max_context score buffer).
    bool any_dense_only = false;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        if (runs(il) && !blocks_[static_cast<size_t>(il)].gdn && !blocks_[static_cast<size_t>(il)].has_idx)
            any_dense_only = true;
    }
    dense_max_kv_ = (kpool_ > 0 && !any_dense_only) ? std::min(opt_.max_context, idx_top_k_ + kpool_) : opt_.max_context;
    chunk_ = static_cast<int>(
        std::clamp<size_t>(kAttnScoreFloats / (static_cast<size_t>(n_head_) * static_cast<size_t>(dense_max_kv_)), 1,
                           static_cast<size_t>(rows_)));

    if (kpool_ > 0) {
        idx_score_stride_ = opt_.max_context / kpool_ + 1;
        idx_score_rows_ = static_cast<int>(std::clamp<size_t>(
            kIdxScoreBytes / (static_cast<size_t>(idx_score_stride_) * sizeof(float)), 1, static_cast<size_t>(rows_)));
        sel_stride_ = idx_top_k_ + kpool_;
        if (!sel_) {
            sel_ = static_cast<int32_t*>(
                dmalloc(static_cast<size_t>(rows_) * static_cast<size_t>(sel_stride_) * sizeof(int32_t), "QSA sel"));
        }
    }

    if (ple_n_heads_ > 0) {
        if (!h_ple_emb_) {
            h_ple_emb_ = static_cast<float*>(
                hmalloc(static_cast<size_t>(rows_) * static_cast<size_t>(n_embd_) * sizeof(float), "PLE host emb"));
        }
        if (seq_toks_.empty()) {
            const int n_seq = std::max(1, opt_.batch + 1);
            seq_toks_.assign(static_cast<size_t>(n_seq), std::vector<int32_t>(static_cast<size_t>(opt_.max_context), -1));
        }
    }
}

void Qwen4Exp::assign_scratch() {
    const size_t n = static_cast<size_t>(rows_);
    const size_t heads = n * static_cast<size_t>(n_head_) * static_cast<size_t>(head_dim_);
    const size_t kv = n * static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_);

    // HC scratch
    hc_xn_ = fbuf(n * static_cast<size_t>(hc_dim_));
    hc_lo_inj_ = fbuf(n * static_cast<size_t>(hc_lr_ + hc_));
    hc_lo_ = fbuf(n * static_cast<size_t>(hc_lr_));
    hc_gate_ = fbuf(n * static_cast<size_t>(hc_dim_));
    inj_attn_ = fbuf(n * static_cast<size_t>(hc_));
    inj_ffn_ = fbuf(n * static_cast<size_t>(hc_));

    // PLE scratch
    if (ple_n_heads_ > 0) {
        d_ple_emb_ = fbuf(n * static_cast<size_t>(n_embd_));
        ple_k_ = fbuf(n * static_cast<size_t>(hc_dim_));
        ple_v_ = fbuf(n * static_cast<size_t>(n_embd_));
        ple_kn_ = fbuf(n * static_cast<size_t>(hc_dim_));
        ple_qn_ = fbuf(n * static_cast<size_t>(hc_dim_));
        ple_gated_ = fbuf(n * static_cast<size_t>(hc_dim_));
        ple_normed_ = fbuf(n * static_cast<size_t>(hc_dim_));
    }

    // GDN scratch
    qkvz_ = fbuf(n * static_cast<size_t>(conv_dim_ + d_inner_));
    proj_ = fbuf(n * static_cast<size_t>(conv_dim_));
    qkv_ = fbuf(n * static_cast<size_t>(conv_dim_));
    z_ = fbuf(n * static_cast<size_t>(d_inner_));
    ba_ = fbuf(n * static_cast<size_t>(2 * v_heads_));
    alpha_ = fbuf(n * static_cast<size_t>(v_heads_));
    beta_ = fbuf(n * static_cast<size_t>(v_heads_));
    gated_ = fbuf(n * static_cast<size_t>(d_inner_));

    // QSA scratch
    qg_ = fbuf(2 * heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    attn_score_ = fbuf(static_cast<size_t>(chunk_) * static_cast<size_t>(n_head_) * static_cast<size_t>(dense_max_kv_));
    if (rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * static_cast<size_t>(n_head_));
    if (rows_ >= kStageRows && kv_is_quant(opt_.kv_format)) {
        work_halves_ = static_cast<size_t>(std::min(1024, dense_max_kv_)) * static_cast<size_t>(n_kv_) *
                       static_cast<size_t>(head_dim_);
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (kpool_ > 0) {
        ikr_ = fbuf(n * static_cast<size_t>(idx_dim_));
        iqr_ = fbuf(n * static_cast<size_t>(idx_heads_) * static_cast<size_t>(idx_dim_));
        iq_ = fbuf(n * static_cast<size_t>(idx_heads_) * static_cast<size_t>(idx_dim_));
        idx_score_ = fbuf(static_cast<size_t>(idx_score_rows_) * static_cast<size_t>(idx_score_stride_));
        sparse_tmp_ = fbuf(qwen4_sparse_work_floats(n_head_, head_dim_));
    }
    sg_ = fbuf(n);
    axes_ = reinterpret_cast<int32_t*>(fbuf(n * 3));
    if (scratch_) h_axes_.resize(n * 3);

    // Loop cross-pass scratch
    if (looped_ && n_passes_run_ > 1) {
        const size_t n_core = static_cast<size_t>(core_end_ - core_start_);
        r_prelude_ = fbuf(n * static_cast<size_t>(hc_dim_));
        key_stack_[0] = fbuf(n * n_core * static_cast<size_t>(n_embd_));
        key_stack_[1] = fbuf(n * n_core * static_cast<size_t>(n_embd_));
        m_attn_ = fbuf(n * static_cast<size_t>(n_embd_));
        m_ffn_ = fbuf(n * static_cast<size_t>(n_embd_));
        loop_cat_ = fbuf(n * 2 * static_cast<size_t>(n_embd_));
        loop_r_ = fbuf(n * static_cast<size_t>(gate_rank_));
        loop_f_ = fbuf(n * static_cast<size_t>(n_embd_));
        loop_g_ = fbuf(n * static_cast<size_t>(n_embd_));
    }

    // MTP draft block scratch (chunked at max rows_ / hc_ tokens so lin(d_proj_) stays <= rows_ rows)
    if (draft_) {
        const size_t chunk_m = std::max<size_t>(1, n / static_cast<size_t>(hc_));
        mtp_en_ = fbuf(chunk_m * static_cast<size_t>(n_embd_));
        mtp_hn_ = fbuf(chunk_m * static_cast<size_t>(hc_dim_));
        mtp_cat_ = fbuf(chunk_m * static_cast<size_t>(hc_) * 2 * static_cast<size_t>(n_embd_));
        mtp_r_ = fbuf(chunk_m * static_cast<size_t>(hc_dim_));
    }
}

void Qwen4Exp::on_reset() {
    if (!seq_toks_.empty()) {
        auto& h = seq_toks_[static_cast<size_t>(bound_)];
        std::fill(h.begin(), h.end(), -1);
    }
}

void Qwen4Exp::on_copy_seq(int from, int to) {
    if (!seq_toks_.empty() && from != to) {
        seq_toks_[static_cast<size_t>(to)] = seq_toks_[static_cast<size_t>(from)];
    }
}

void Qwen4Exp::gather_ple_row(int64_t row_idx, float* dst) const {
    const uint8_t* src = ple_table_ + static_cast<size_t>(row_idx) * ple_table_row_;
    if (ple_table_type_ == kTypeF32) {
        std::memcpy(dst, src, static_cast<size_t>(ple_head_dim_) * sizeof(float));
    } else {
        ggml_get_type_traits(static_cast<ggml_type>(ple_table_type_))->to_float(src, dst, ple_head_dim_);
    }
    if (ple_table_scale_ != 1.f) {
        for (int i = 0; i < ple_head_dim_; ++i) dst[i] *= ple_table_scale_;
    }
}

void Qwen4Exp::on_run_tokens(const int32_t* tokens, int64_t pos, int n) {
    if (ple_n_heads_ <= 0 || n <= 0) return;
    auto& hist = seq_toks_[static_cast<size_t>(bound_)];
    const int32_t img_tok = ple_image_tok_ != 0 ? ple_image_tok_ : ple_eos_;

    // Record tokens for this call first so intra-batch predecessors are immediately available.
    for (int i = 0; i < n; ++i) {
        const int64_t p = pos + i;
        const int32_t tok = image_at(p) ? img_tok : tokens[i];
        hist[static_cast<size_t>(p)] = tok;
    }

    int64_t ctx[8];
    for (int i = 0; i < n; ++i) {
        const int64_t p = pos + i;
        ctx[0] = hist[static_cast<size_t>(p)];
        bool cut = false;
        for (int s = 1; s < ple_ngram_; ++s) {
            const int32_t t = (!cut && p - s >= 0) ? hist[static_cast<size_t>(p - s)] : -1;
            cut = cut || t < 0 || t == ple_eos_;
            ctx[s] = cut ? ple_eos_ : t;
        }
        float* row_out = h_ple_emb_ + static_cast<size_t>(i) * static_cast<size_t>(n_embd_);
        for (int ng = 2; ng <= ple_ngram_; ++ng) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * ple_mult_[0];
            for (int j = 1; j < ng; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * ple_mult_[static_cast<size_t>(j)];
            const int base = (ng - 2) * ple_heads_per_ngram_;
            for (int g = 0; g < ple_heads_per_ngram_; ++g) {
                const int h_i = base + g;
                const int64_t tbl_row =
                    static_cast<int64_t>(mixed % ple_head_vocab_[static_cast<size_t>(h_i)] +
                                         ple_head_off_[static_cast<size_t>(h_i)]);
                gather_ple_row(tbl_row, row_out + static_cast<size_t>(h_i) * static_cast<size_t>(ple_head_dim_));
            }
        }
    }

    const int total_f = n * n_embd_;
    if (n < kStageRows) {
        copy2(h_ple_emb_, d_ple_emb_, total_f, nullptr, nullptr, 0, st_);
    } else {
        ck(cudaMemcpyAsync(d_ple_emb_, h_ple_emb_, static_cast<size_t>(total_f) * sizeof(float),
                           cudaMemcpyHostToDevice, cs(st_)),
           "PLE emb upload");
    }
}

size_t Qwen4Exp::extra_bytes() const {
    size_t idx_b = 0;
    if (kpool_ > 0) {
        int n_idx_slots = 0;
        for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
            if (runs(il) && blocks_[static_cast<size_t>(il)].has_idx) n_idx_slots += blocks_[static_cast<size_t>(il)].n_slots;
        }
        idx_b = static_cast<size_t>(n_idx_slots) * static_cast<size_t>(kpool_ - 1) * static_cast<size_t>(idx_dim_) *
                sizeof(float);
    }
    const size_t ple_b = (ple_n_heads_ > 0) ? static_cast<size_t>(ple_ngram_ - 1) * sizeof(int32_t) : 0;
    return idx_b + ple_b;
}

void Qwen4Exp::load_extra(const uint8_t* src, int64_t pos) {
    if (kpool_ > 0) {
        const size_t row_b = static_cast<size_t>(idx_dim_) * sizeof(float);
        for (const Block& B : blocks_) {
            if (!B.has_idx) continue;
            for (int p = 0; p < B.n_slots; ++p) {
                for (int64_t k = pos - pos % kpool_; k < pos; ++k) {
                    ck(cudaMemcpy(B.idx_ring[static_cast<size_t>(p)] +
                                      static_cast<size_t>(k % ring_) * static_cast<size_t>(idx_dim_),
                                  src + static_cast<size_t>(k % kpool_) * row_b, row_b, cudaMemcpyHostToDevice),
                       "load QSA ring");
                }
                src += static_cast<size_t>(kpool_ - 1) * row_b;
            }
        }
    }
    if (ple_n_heads_ > 0) {
        auto& hist = seq_toks_[static_cast<size_t>(bound_)];
        const int n_prev = ple_ngram_ - 1;
        for (int s = 0; s < n_prev; ++s) {
            int32_t tok = -1;
            std::memcpy(&tok, src + static_cast<size_t>(s) * sizeof(int32_t), sizeof(int32_t));
            const int64_t at = pos - n_prev + s;
            if (at >= 0 && at < opt_.max_context) hist[static_cast<size_t>(at)] = tok;
        }
    }
}

void Qwen4Exp::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[static_cast<size_t>(il)];
    if (B.is_ple && B.ple_past) {
        const size_t n = static_cast<size_t>(ple_hist_) * static_cast<size_t>(hc_dim_);
        ck(cudaMemcpy(dst + static_cast<size_t>(B.ple_past - state_) * sizeof(float), B.ple_past, n * sizeof(float),
                      cudaMemcpyDeviceToHost),
           "save PLE state");
        // Save the last (ple_ngram_ - 1) tokens right at the end of extra_bytes()
        size_t idx_off = state_n_ * sizeof(float);
        if (kpool_ > 0) {
            int n_idx_slots = 0;
            for (int j = 0; j < static_cast<int>(blocks_.size()); ++j) {
                if (runs(j) && blocks_[static_cast<size_t>(j)].has_idx)
                    n_idx_slots += blocks_[static_cast<size_t>(j)].n_slots;
            }
            idx_off += static_cast<size_t>(n_idx_slots) * static_cast<size_t>(kpool_ - 1) *
                       static_cast<size_t>(idx_dim_) * sizeof(float);
        }
        const auto& hist = seq_toks_[static_cast<size_t>(bound_)];
        const int n_prev = ple_ngram_ - 1;
        for (int s = 0; s < n_prev; ++s) {
            const int64_t at = pos - n_prev + s;
            const int32_t tok = (at >= 0 && at < opt_.max_context) ? hist[static_cast<size_t>(at)] : -1;
            std::memcpy(dst + idx_off + static_cast<size_t>(s) * sizeof(int32_t), &tok, sizeof(int32_t));
        }
    }
    if (B.gdn) {
        const size_t slot_n = size_t(3) * conv_dim_ + static_cast<size_t>(v_heads_) * s_dim_ * s_dim_;
        for (int p = 0; p < B.n_slots; ++p) {
            if (!B.past[static_cast<size_t>(p)]) continue;
            ck(cudaMemcpy(dst + static_cast<size_t>(B.past[static_cast<size_t>(p)] - state_) * sizeof(float),
                          B.past[static_cast<size_t>(p)], slot_n * sizeof(float), cudaMemcpyDeviceToHost),
               "save GDN state");
        }
    } else if (B.has_idx && kpool_ > 0) {
        const size_t row_b = static_cast<size_t>(idx_dim_) * sizeof(float);
        const size_t part = static_cast<size_t>(kpool_ - 1) * row_b;
        size_t off = state_n_ * sizeof(float);
        for (int j = 0; j < il; ++j) {
            if (runs(j) && blocks_[static_cast<size_t>(j)].has_idx)
                off += static_cast<size_t>(blocks_[static_cast<size_t>(j)].n_slots) * part;
        }
        for (int p = 0; p < B.n_slots; ++p) {
            uint8_t* slot_dst = dst + off + static_cast<size_t>(p) * part;
            std::memset(slot_dst, 0, part);
            for (int64_t k = pos - pos % kpool_; k < pos; ++k) {
                ck(cudaMemcpy(slot_dst + static_cast<size_t>(k % kpool_) * row_b,
                              B.idx_ring[static_cast<size_t>(p)] +
                                  static_cast<size_t>(k % ring_) * static_cast<size_t>(idx_dim_),
                              row_b, cudaMemcpyDeviceToHost),
                   "save QSA ring");
            }
        }
    }
}

size_t Qwen4Exp::card_row_bytes() const {
    size_t total = 0;
    const size_t kv_elems = static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_);
    const size_t kv_b = kv_is_quant(opt_.kv_format)
                            ? 2 * (kv_codes_bytes(opt_.kv_format, kv_elems) + (kv_elems / 32) * sizeof(uint16_t))
                            : 2 * kv_elems * sizeof(uint16_t);
    const size_t idx_b = static_cast<size_t>(idx_dim_) * sizeof(float);
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        const Block& B = blocks_[static_cast<size_t>(il)];
        if (!runs(il) || B.gdn) continue;
        total += static_cast<size_t>(B.n_slots) * (kv_b + (B.has_idx ? idx_b : 0));
    }
    return total;
}

void Qwen4Exp::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (n == 0) return;
    const bool qkv = kv_is_quant(opt_.kv_format);
    const size_t kv_elems = static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_);
    const size_t row = kv_elems * sizeof(uint16_t);
    const size_t at = static_cast<size_t>(first) * row, bytes = static_cast<size_t>(n) * row;
    const size_t crow = kv_codes_bytes(opt_.kv_format, kv_elems);
    const size_t srow = (kv_elems / 32) * sizeof(uint16_t);
    const size_t at_c = static_cast<size_t>(first) * crow, n_c = static_cast<size_t>(n) * crow;
    const size_t at_s = static_cast<size_t>(first) * srow, n_s = static_cast<size_t>(n) * srow;
    const size_t key = static_cast<size_t>(idx_dim_) * sizeof(float);
    const int64_t p0 = kpool_ > 0 ? first / kpool_ : 0;
    const int64_t p1 = kpool_ > 0 ? (first + n) / kpool_ : 0;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        const Block& B = blocks_[static_cast<size_t>(il)];
        if (!runs(il) || B.gdn) continue;
        for (int s = 0; s < B.n_slots; ++s) {
            const size_t si = static_cast<size_t>(s);
            if (qkv) {
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.k_codes[si]) + at_c, n_c, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += n_c;
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.k_scales[si]) + at_s, n_s, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += n_s;
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.v_codes[si]) + at_c, n_c, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += n_c;
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.v_scales[si]) + at_s, n_s, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += n_s;
            } else {
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.keys[si]) + at, bytes, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += bytes;
                ck(cudaMemcpy(dst, reinterpret_cast<const uint8_t*>(B.vals[si]) + at, bytes, cudaMemcpyDeviceToHost),
                   "save rows");
                dst += bytes;
            }
            if (B.has_idx) {
                std::memset(dst, 0, static_cast<size_t>(n) * key);
                if (p1 > p0) {
                    ck(cudaMemcpy2D(dst + static_cast<size_t>(p0 * kpool_ + kpool_ - 1 - first) * key,
                                    static_cast<size_t>(kpool_) * key,
                                    B.idx_pool[si] + static_cast<size_t>(p0) * idx_dim_, key, key,
                                    static_cast<size_t>(p1 - p0), cudaMemcpyDeviceToHost),
                       "save rows");
                }
                dst += static_cast<size_t>(n) * key;
            }
        }
    }
}

void Qwen4Exp::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    if (n == 0) return;
    const bool qkv = kv_is_quant(opt_.kv_format);
    const size_t kv_elems = static_cast<size_t>(n_kv_) * static_cast<size_t>(head_dim_);
    const size_t row = kv_elems * sizeof(uint16_t);
    const size_t at = static_cast<size_t>(first) * row, bytes = static_cast<size_t>(n) * row;
    const size_t skip = static_cast<size_t>(first - from) * row, all = static_cast<size_t>(count) * row;
    const size_t crow = kv_codes_bytes(opt_.kv_format, kv_elems);
    const size_t srow = (kv_elems / 32) * sizeof(uint16_t);
    const size_t at_c = static_cast<size_t>(first) * crow, n_c = static_cast<size_t>(n) * crow;
    const size_t sk_c = static_cast<size_t>(first - from) * crow, all_c = static_cast<size_t>(count) * crow;
    const size_t at_s = static_cast<size_t>(first) * srow, n_s = static_cast<size_t>(n) * srow;
    const size_t sk_s = static_cast<size_t>(first - from) * srow, all_s = static_cast<size_t>(count) * srow;
    const size_t key = static_cast<size_t>(idx_dim_) * sizeof(float);
    const int64_t p0 = kpool_ > 0 ? first / kpool_ : 0;
    const int64_t p1 = kpool_ > 0 ? (first + n) / kpool_ : 0;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il) {
        Block& B = blocks_[static_cast<size_t>(il)];
        if (!runs(il) || B.gdn) continue;
        for (int s = 0; s < B.n_slots; ++s) {
            const size_t si = static_cast<size_t>(s);
            if (qkv) {
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.k_codes[si]) + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice),
                   "load rows");
                src += all_c;
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.k_scales[si]) + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice),
                   "load rows");
                src += all_s;
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.v_codes[si]) + at_c, src + sk_c, n_c, cudaMemcpyHostToDevice),
                   "load rows");
                src += all_c;
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.v_scales[si]) + at_s, src + sk_s, n_s, cudaMemcpyHostToDevice),
                   "load rows");
                src += all_s;
            } else {
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.keys[si]) + at, src + skip, bytes, cudaMemcpyHostToDevice),
                   "load rows");
                src += all;
                ck(cudaMemcpy(reinterpret_cast<uint8_t*>(B.vals[si]) + at, src + skip, bytes, cudaMemcpyHostToDevice),
                   "load rows");
                src += all;
            }
            if (B.has_idx) {
                if (p1 > p0) {
                    ck(cudaMemcpy2D(B.idx_pool[si] + static_cast<size_t>(p0) * idx_dim_, key,
                                    src + static_cast<size_t>(p0 * kpool_ + kpool_ - 1 - from) * key,
                                    static_cast<size_t>(kpool_) * key, key, static_cast<size_t>(p1 - p0),
                                    cudaMemcpyHostToDevice),
                       "load rows");
                }
                src += static_cast<size_t>(count) * key;
            }
        }
    }
}

void Qwen4Exp::hc_mix(const float* r, const Dev& w_norm, const Dev& w_down_inj, const Dev& w_down, const Dev& w_up,
                      const Dev& w_inj, float* mixed_out, float* inj_out, int n) {
    qwen4_grouped_rms_norm(r, fp(w_norm), hc_xn_, n_embd_, hc_, n, rms_eps_, st_);
    if (w_down_inj.p) {
        lin(w_down_inj, hc_xn_, hc_lo_inj_, n);
        qwen4_hc_scale_silu_split(hc_lo_inj_, hc_lo_, inj_out, hc_lr_, hc_, n, st_);
    } else {
        lin(w_down, hc_xn_, hc_lo_inj_, n);
        qwen4_hc_scale_silu_split(hc_lo_inj_, hc_lo_, nullptr, hc_lr_, hc_, n, st_);
        if (w_inj.p && inj_out) {
            lin(w_inj, hc_xn_, inj_out, n);
            axpy(inj_out, 1.f / float(hc_), inj_out, n * hc_, false, st_);
        }
    }
    lin(w_up, hc_lo_, hc_gate_, n);
    qwen4_hc_mix(hc_xn_, hc_gate_, mixed_out, n_embd_, hc_, n, st_);
}

void Qwen4Exp::run_ple(Block& B, int n) {
    lin(B.ple_key, d_ple_emb_, ple_k_, n);
    lin(B.ple_value, d_ple_emb_, ple_v_, n);
    qwen4_grouped_rms_norm(ple_k_, fp(B.ple_norm_key), ple_kn_, n_embd_, hc_, n, rms_eps_, st_);
    qwen4_grouped_rms_norm(r_, fp(B.ple_norm_query), ple_qn_, n_embd_, hc_, n, rms_eps_, st_);
    qwen4_ple_gate_value(ple_kn_, ple_qn_, ple_v_, ple_gated_, n_embd_, hc_, n, st_);
    qwen4_grouped_rms_norm(ple_gated_, fp(B.ple_norm_conv), ple_normed_, n_embd_, hc_, n, rms_eps_, st_);
    qwen4_ple_dilated_conv_silu_add(ple_normed_, B.ple_past, fp(B.ple_conv1d), ple_gated_, r_, hc_dim_, ple_conv_k_,
                                    ple_ngram_, n, st_, snap_bits_ ? snap_at_ + (B.ple_past - state_) : nullptr, rec_n_,
                                    snap_bits_);
}

void Qwen4Exp::run_gdn(Block& B, int slot, int n) {
    if (B.wqkv_z.p) {
        lin(B.wqkv_z, xn_, qkvz_, n, xq_);
        qwen4_split_2(qkvz_, proj_, z_, conv_dim_, d_inner_, n, st_);
    } else {
        lin(B.wqkv, xn_, proj_, n, xq_);
        lin(B.wz, xn_, z_, n, xq_);
    }
    if (B.beta_alpha.p) {
        lin(B.beta_alpha, xn_, ba_, n, xq_);
        qwen4_split_2(ba_, beta_, alpha_, v_heads_, v_heads_, n, st_);
    } else {
        lin(B.beta, xn_, beta_, n, xq_);
        lin(B.alpha, xn_, alpha_, n, xq_);
    }
    float* past = B.past[static_cast<size_t>(slot)];
    float* s = B.s[static_cast<size_t>(slot)];
    conv4_silu(proj_, past, fp(B.conv), qkv_, conv_dim_, n, st_, snap_bits_ ? snap_at_ + (past - state_) : nullptr,
               rec_n_, snap_bits_);
    gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), s, z_, fp(B.o_norm), gated_, s_dim_, v_heads_, k_heads_, n,
             rms_eps_, st_, snap_bits_ ? snap_at_ + (s - state_) : nullptr, rec_n_, snap_bits_,
             /*sigmoid_gate=*/true);
    lin(B.wo, gated_, ao_, n);
}

int Qwen4Exp::head_key(int il, int n) const {
    const Block& B = blocks_[static_cast<size_t>(il)];
    if (B.gdn) return 0;
    if (!B.has_idx) return room_key(n);
    const int64_t thresh = static_cast<int64_t>(idx_top_k_ + kpool_ - 1);
    if (pos_ + n <= thresh) return room_key(n);
    if (pos_ >= thresh) return 32 + room_key(n);
    return 64 + static_cast<int>(thresh - pos_);
}

void Qwen4Exp::turn_of(int64_t row, int32_t* thw) const {
    int64_t skipped = 0;
    for (const Image& im : images_) {
        if (row < im.at) break;
        if (row < im.at + im.n) {
            const int64_t p = im.at - skipped, j = row - im.at;
            thw[0] = static_cast<int32_t>(p);
            thw[1] = static_cast<int32_t>(p + j / im.nx);
            thw[2] = static_cast<int32_t>(p + j % im.nx);
            return;
        }
        skipped += im.n - std::max(im.nx, im.n / im.nx);
    }
    thw[0] = thw[1] = thw[2] = static_cast<int32_t>(row - skipped);
}

int64_t Qwen4Exp::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

const int32_t* Qwen4Exp::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + static_cast<size_t>(t) * 3);
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), static_cast<size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

void Qwen4Exp::qsa_store(Block& B, int slot, int64_t pos, int n) {
    const size_t si = static_cast<size_t>(slot);
    const bool qkv = kv_is_quant(opt_.kv_format);
    const int kkind = kv_kind(opt_.kv_format);
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                   nullptr, axes, sections_, at ? at + 1 : nullptr);
    lin(B.wv, xn_, v_, n, xq_);
    if (qkv) {
        if (at) {
            store_kv_q_at(k_, B.k_codes[si], B.k_scales[si], n_kv_ * head_dim_, at, n, 0, kkind, st_);
            store_kv_q_at(v_, B.v_codes[si], B.v_scales[si], n_kv_ * head_dim_, at, n, 0, kkind, st_);
        } else {
            store_kv_q(k_, B.k_codes[si], B.k_scales[si], n_kv_ * head_dim_, pos, n, kkind, st_);
            store_kv_q(v_, B.v_codes[si], B.v_scales[si], n_kv_ * head_dim_, pos, n, kkind, st_);
        }
    } else if (at) {
        store_f16_at(k_, B.keys[si], n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals[si], n_kv_ * head_dim_, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys[si], n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals[si], n_kv_ * head_dim_, pos, n, st_);
    }
    if (B.has_idx) {
        float* ring = B.idx_ring[si];
        float* pool = B.idx_pool[si];
        lin(B.idx_k, xn_, ikr_, n, xq_);
        qwen4_idx_store_raw(ikr_, ring, ring_, idx_dim_, pos, n, st_, at);
        qwen4_idx_pool(ring, ring_, pool, fp(B.idx_k_norm), idx_dim_, n_rot_, theta_scale_, kpool_, pos, n, rms_eps_,
                       st_, at);
    }
}

void Qwen4Exp::run_qsa(Block& B, int slot, int64_t pos, int n) {
    const size_t si = static_cast<size_t>(slot);
    const bool qkv = kv_is_quant(opt_.kv_format);
    const int kkind = kv_kind(opt_.kv_format);
    const uint16_t* keys = qkv ? nullptr : B.keys[si];
    const uint16_t* vals = qkv ? nullptr : B.vals[si];
    const Kvq8 kq = qkv ? Kvq8{B.k_codes[si], B.k_scales[si], kkind} : Kvq8{};
    const Kvq8 vq = qkv ? Kvq8{B.v_codes[si], B.v_scales[si], kkind} : Kvq8{};
    int64_t first_rot;
    const int32_t* axes = turns(pos, n, &first_rot);
    const long long* at = recording_ ? at_ : nullptr;

    // Q + output gate (interleaved per head), then K, V, and QSA indexer store
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first_rot, n,
                   rms_eps_, st_, nullptr, axes, sections_, at ? at + 1 : nullptr);
    qsa_store(B, slot, pos, n);

    const float scale = 1.f / std::sqrt(float(head_dim_));
    // Tokens at pos < idx_top_k + kpool - 1 see all KV rows -> exact dense causal attention!
    const int dense_rows = B.has_idx ? static_cast<int>(std::clamp<int64_t>(idx_top_k_ + kpool_ - 1 - pos, 0, n)) : n;

    if (dense_rows > 0) {
        if (dense_rows >= kStageRows) {
            uint16_t* kw = qkv ? reinterpret_cast<uint16_t*>(q8w_) : nullptr;
            uint16_t* vw = qkv ? kw + work_halves_ : nullptr;
            attend_batch(blas_, q_, keys, vals, pos, dense_rows, attn_score_,
                         static_cast<size_t>(chunk_) * static_cast<size_t>(n_head_) * static_cast<size_t>(dense_max_kv_),
                         awork_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, kq, vq, kw, vw,
                         qkv ? work_halves_ : 0);
        } else {
            attend(q_, keys, vals, pos, dense_rows, attn_score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_,
                   0, 0, false, at, at ? std::min(room(dense_rows), dense_max_kv_) : 0, 0, kq, vq);
        }
    }

    if (dense_rows < n) {
        const int first = dense_rows;
        const int m = n - first;
        const int n_top = idx_top_k_ / kpool_;
        const long long* at_tail = at ? at + 2 * first : nullptr;
        float* pool = B.idx_pool[si];
        const size_t q8_row = kernels::native_q8_1_bytes(n_embd_);
        lin(B.idx_q, xn_ + static_cast<size_t>(first) * static_cast<size_t>(n_embd_), iqr_, m,
            static_cast<const uint8_t*>(xq_) + static_cast<size_t>(first) * q8_row);
        int64_t idx_first;
        const int32_t* idx_axes = turns(pos + first, m, &idx_first);
        head_norm_rope(iqr_, idx_dim_, fp(B.idx_q_norm), iq_, idx_dim_, idx_heads_, n_rot_, theta_scale_, idx_first,
                       m, rms_eps_, st_, nullptr, idx_axes, sections_, at_tail ? at_tail + 1 : nullptr);

        for (int t = 0, c = 0; t < m; t += c) {
            c = std::min(idx_score_rows_, m - t);
            const float* qt = iq_ + static_cast<size_t>(t) * static_cast<size_t>(idx_heads_) * static_cast<size_t>(idx_dim_);
            const long long* at_c = at_tail ? at_tail + 2 * t : nullptr;
            qwen4_idx_score(qt, pool, idx_score_, idx_score_stride_, idx_dim_, idx_heads_, kpool_, pos + first + t, c,
                            st_, at_c, at_c ? room(n) : 0);
            idx_select(idx_score_, idx_score_stride_, sel_ + static_cast<size_t>(t) * static_cast<size_t>(sel_stride_),
                       sel_stride_, n_top, kpool_, pos + first + t, c, st_, at_c);
        }
        const size_t q_off = static_cast<size_t>(first) * static_cast<size_t>(n_head_) * static_cast<size_t>(head_dim_);
        qwen4_attend_sparse(q_ + q_off, keys, vals, sel_, sel_stride_, n_top, kpool_, pos + first, m, att_ + q_off,
                            head_dim_, n_head_, n_kv_, scale, st_, sparse_tmp_, at_tail, kq, vq);
    }

    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo, att_, ao_, n);
}

void Qwen4Exp::apply_loop_ctrl(const Dev& down, const Dev& forget, const Dev& gain,
                               const float* cur, const float* msg, float* out, int n) {
    loop_cat_rms_norm(cur, msg, loop_cat_, n_embd_, n, kLoopNormEps, st_);
    lin(down, loop_cat_, loop_r_, n);
    lin(forget, loop_r_, loop_f_, n);
    lin(gain, loop_r_, loop_g_, n);
    loop_gate_apply(cur, msg, loop_f_, loop_g_, out, static_cast<size_t>(n) * static_cast<size_t>(n_embd_), st_);
}

void Qwen4Exp::on_loop_pass(int pass, int n) {
    const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(hc_dim_) * sizeof(float);
    stack_cur_ = pass & 1;
    stack_prev_ = (pass - 1) & 1;
    if (pass == 0) {
        ck(cudaMemcpyAsync(r_prelude_, r_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "loop save prelude");
    } else {
        ck(cudaMemcpyAsync(r_, r_prelude_, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "loop restore prelude");
    }
}

void Qwen4Exp::on_loop_layer_done(int il, int pass, int n) {
    if (pass + 1 >= n_passes_run_) return;
    const int n_core = core_end_ - core_start_;
    const int core_idx = il - core_start_;
    qwen4_loop_store_summary(r_, key_stack_[stack_cur_], n_embd_, hc_, n_core, core_idx, n, kLoopNormEps, st_);
}

void Qwen4Exp::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[static_cast<size_t>(il)];
    const int slot = (B.n_slots > 1) ? active_pass_ : 0;
    const bool use_loop = (active_pass_ > 0 && B.has_loop_ctrl);

    if (B.is_ple) run_ple(B, n);

    if (use_loop) {
        const int n_core = core_end_ - core_start_;
        // Keys and values are the same normalized summaries in qwen4exp_loop.
        loop_mix(key_stack_[stack_prev_], key_stack_[stack_prev_], fp(B.loop_msg_query), m_attn_, m_ffn_, n_core,
                 n_embd_, n, st_);
    }

    // 1. Attention HC mix (+ optional cross-pass loop gate)
    hc_mix(r_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_down, B.hc_attn_up, B.hc_attn_inject, xn_, inj_attn_,
           n);
    if (use_loop) {
        apply_loop_ctrl(B.loop_attn_down, B.loop_attn_forget, B.loop_attn_gain, xn_, m_attn_, xn_, n);
    }
    if (n < kStageRows) kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);

    if (B.gdn) run_gdn(B, slot, n);
    else run_qsa(B, slot, pos_, n);
    dbg("attn", il, ao_, n_embd_);

    qwen4_hc_combine(r_, ao_, inj_attn_, n_embd_, hc_, n, st_);

    // 2. FFN HC mix (+ optional cross-pass loop gate)
    hc_mix(r_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_down, B.hc_ffn_up, B.hc_ffn_inject, xn_, inj_ffn_, n);
    if (use_loop) {
        apply_loop_ctrl(B.loop_ffn_down, B.loop_ffn_forget, B.loop_ffn_gain, xn_, m_ffn_, xn_, n);
    }
    if (n < kStageRows) kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen4Exp::layer_tail(Layer&, int, int n) {
    qwen4_hc_combine(r_, fo_, inj_ffn_, n_embd_, hc_, n, st_);
}

void Qwen4Exp::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    inj_ffn_ += by * hc_;
    if (d_ple_emb_) d_ple_emb_ += by * n_embd_;
    if (has_loop()) {
        const ptrdiff_t core_stride = static_cast<ptrdiff_t>(core_end_ - core_start_) * n_embd_;
        if (r_prelude_) r_prelude_ += by * hc_dim_;
        if (key_stack_[0]) key_stack_[0] += by * core_stride;
        if (key_stack_[1]) key_stack_[1] += by * core_stride;
        if (m_attn_) m_attn_ += by * n_embd_;
        if (m_ffn_) m_ffn_ += by * n_embd_;
    }
}

void Qwen4Exp::output_rows(int first, int rows, float* h) {
    const float* r_src = r_ + static_cast<size_t>(first) * static_cast<size_t>(hc_dim_);
    if (draft_) {
        // Save the pre-head 4-stream residual for MTP drafting (hn_[1..rows])
        copy2(r_src, hn_ + static_cast<size_t>(hc_dim_), rows * hc_dim_, nullptr, nullptr, 0, st_);
    }
    hc_mix(r_src, hc_head_norm_, Dev{}, hc_head_down_, hc_head_up_, Dev{}, h, nullptr, rows);
}

void Qwen4Exp::mtp_project(const int32_t* tokens, int64_t pos, const float* h_in, int m) {
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize(static_cast<cudaEvent_t>(ev_hr_)), "mtp embed");
    }
    for (int t = 0; t < m; ++t) {
        input(tokens[t], pos + t, h_r_ + static_cast<size_t>(t) * static_cast<size_t>(n_embd_));
    }
    if (m < kStageRows) {
        copy2(h_r_, cur_, m * n_embd_, nullptr, nullptr, 0, st_);
    } else {
        ck(cudaMemcpyAsync(cur_, h_r_, static_cast<size_t>(m) * static_cast<size_t>(n_embd_) * sizeof(float),
                           cudaMemcpyHostToDevice, cs(st_)),
           "mtp embed");
    }
    ck(cudaEventRecord(static_cast<cudaEvent_t>(ev_hr_), cs(st_)), "mtp embed");
    rms_norm(cur_, fp(d_enorm_), mtp_en_, n_embd_, m, rms_eps_, st_);
    qwen4_grouped_rms_norm(h_in, fp(d_hnorm_), mtp_hn_, n_embd_, hc_, m, rms_eps_, st_);
    qwen4_mtp_concat(mtp_en_, mtp_hn_, mtp_cat_, n_embd_, hc_, m, st_);
    lin(d_proj_, mtp_cat_, mtp_r_, m * hc_);
}

void Qwen4Exp::draft_rows(const int32_t* tokens, int first, int n) {
    if (block_layer_ && first < n) {
        Block& B = blocks_[static_cast<size_t>(n_layer_)];
        const int max_m = std::max(1, rows_ / hc_);
        for (int off = first; off < n; off += max_m) {
            const int m = std::min(max_m, n - off);
            mtp_project(tokens + off, pos_ + off, hn_ + static_cast<size_t>(off) * static_cast<size_t>(hc_dim_), m);
            hc_mix(mtp_r_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_down, B.hc_attn_up, B.hc_attn_inject, xn_,
                   inj_attn_, m);
            if (m < kStageRows) kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * m, 1, st_);
            qsa_store(B, 0, pos_ + off, m);
        }
    }
    copy2(hn_ + static_cast<size_t>(n) * static_cast<size_t>(hc_dim_), hn_, hc_dim_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

void Qwen4Exp::draft_step(int32_t token, int i) {
    Layer& L = layers_[static_cast<size_t>(n_layer_)];
    Block& B = blocks_[static_cast<size_t>(n_layer_)];
    float* own = hn_ + static_cast<size_t>(hc_dim_);
    const int64_t row = pos_ + i;

    const bool use_card = card_moe(1) && L.full_cached && L.card != 0;
    const bool replay = opt_.graphs && !opt_.dump && use_card && L.card == 1;
    if (replay) {
        if (!ev_hr_) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            ev_hr_ = ev;
        } else {
            ck(cudaEventSynchronize(static_cast<cudaEvent_t>(ev_hr_)), "mtp embed");
        }
        input(token, row, h_r_);
        copy2(h_r_, cur_, n_embd_, nullptr, nullptr, 0, st_);
        ck(cudaEventRecord(static_cast<cudaEvent_t>(ev_hr_), cs(st_)), "mtp embed");
        h_at_[0] = row;
        h_at_[1] = turn(row);
        copy2(h_at_, at_, 2 * static_cast<int>(sizeof(long long) / 4), nullptr, nullptr, 0, st_);

        const int64_t saved_pos = pos_;
        pos_ = row;
        const int hk = head_key(n_layer_, 1);
        const int gkey = bound_ * 256 + (i == 0 ? 0 : 1) * 128 + hk;
        void*& g = draft_graphs_[gkey];
        if (!g) {
            const float* h_in = (i == 0) ? hn_ : own;
            g = record_fn([&] {
                rms_norm(cur_, fp(d_enorm_), mtp_en_, n_embd_, 1, rms_eps_, st_);
                qwen4_grouped_rms_norm(h_in, fp(d_hnorm_), mtp_hn_, n_embd_, hc_, 1, rms_eps_, st_);
                qwen4_mtp_concat(mtp_en_, mtp_hn_, mtp_cat_, n_embd_, hc_, 1, st_);
                lin(d_proj_, mtp_cat_, mtp_r_, hc_);

                hc_mix(mtp_r_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_down, B.hc_attn_up, B.hc_attn_inject,
                       xn_, inj_attn_, 1);
                kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
                run_qsa(B, 0, row, 1);
                qwen4_hc_combine(mtp_r_, ao_, inj_attn_, n_embd_, hc_, 1, st_);

                hc_mix(mtp_r_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_down, B.hc_ffn_up, B.hc_ffn_inject, xn_,
                       inj_ffn_, 1);
                kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
                router_scores(L, 1);
                moe_shared(L, n_layer_, 1);
                moe_card(L, n_layer_, 1);
                qwen4_hc_combine(mtp_r_, fo_, inj_ffn_, n_embd_, hc_, 1, st_);

                copy2(mtp_r_, own, hc_dim_, nullptr, nullptr, 0, st_);
                hc_mix(mtp_r_, d_hc_head_norm_, Dev{}, d_hc_head_down_, d_hc_head_up_, Dev{}, xn_, nullptr, 1);
                Dev head = output_;
                head.n_out = Engine::draft_rows();
                lin(head, xn_, logits_, 1);
                finish_logits(logits_, 1);
            });
        }
        pos_ = saved_pos;
        ck(cudaGraphLaunch(static_cast<cudaGraphExec_t>(g), cs(st_)), "draft graph");
        stats_.gpu_experts += n_used_;
        return;
    }

    mtp_project(&token, row, i == 0 ? hn_ : own, 1);

    hc_mix(mtp_r_, B.hc_attn_norm, B.hc_attn_down_inject, B.hc_attn_down, B.hc_attn_up, B.hc_attn_inject, xn_,
           inj_attn_, 1);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    run_qsa(B, 0, row, 1);
    qwen4_hc_combine(mtp_r_, ao_, inj_attn_, n_embd_, hc_, 1, st_);

    hc_mix(mtp_r_, B.hc_ffn_norm, B.hc_ffn_down_inject, B.hc_ffn_down, B.hc_ffn_up, B.hc_ffn_inject, xn_, inj_ffn_, 1);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    moe_router(L, 1);
    ck(cudaEventRecord(static_cast<cudaEvent_t>(ev_), cs(st_)), "router");
    moe_shared(L, n_layer_, 1);
    tok_ = nullptr;
    if (use_card && moe_card(L, n_layer_, 1)) {
        stats_.gpu_experts += n_used_;
    } else if (moe(L, n_layer_, 1)) {
        moe_add(1);
    }
    qwen4_hc_combine(mtp_r_, fo_, inj_ffn_, n_embd_, hc_, 1, st_);

    // Next draft step reads this 4-stream residual as its h
    copy2(mtp_r_, own, hc_dim_, nullptr, nullptr, 0, st_);
    hc_mix(mtp_r_, d_hc_head_norm_, Dev{}, d_hc_head_down_, d_hc_head_up_, Dev{}, xn_, nullptr, 1);
    Dev head = output_;
    head.n_out = Engine::draft_rows();
    lin(head, xn_, logits_, 1);
    finish_logits(logits_, 1);
}

void Qwen4Exp::route(int, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    float mx = logits[0];
    for (int i = 1; i < n_expert_; ++i) mx = std::max(mx, logits[i]);
    float sum = 0.f;
    for (int i = 0; i < n_expert_; ++i) sum += tmp[i] = std::exp(logits[i] - mx);
    const float inv = 1.f / sum;
    for (int i = 0; i < n_expert_; ++i) tmp[i] *= inv;

    int* ord = reinterpret_cast<int*>(tmp + n_expert_);
    for (int i = 0; i < n_expert_; ++i) ord[i] = i;
    auto better = [&](int a, int b) { return tmp[a] != tmp[b] ? tmp[a] > tmp[b] : a < b; };
    std::partial_sort(ord, ord + n_used_, ord + n_expert_, better);

    float wsum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        ids[k] = ord[k];
        wsum += w[k] = tmp[ord[k]];
    }
    const float norm = 1.f / std::max(wsum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] *= norm;
}

bool Qwen4Exp::route_card(int, int n, int32_t* ids, float* w) {
    route_rows(rl_, n_expert_, n_used_, n, /*gate=softmax*/ 0, 1.f, nullptr, nullptr, /*norm*/ true, 0.f, ids, w, st_);
    return true;
}

void Qwen4Exp::moe_shared(const Layer& L, int il, int n) {
    const void* xq = n < kStageRows ? xq_ : nullptr;
    lin(L.sh_gate, xn_, g_, n, xq);
    lin(L.sh_up, xn_, u_, n, xq);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[static_cast<size_t>(il)], st_);
    lin(L.sh_down, h_, fo_, n);
    lin(blocks_[static_cast<size_t>(il)].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

}  // namespace strata::poly
