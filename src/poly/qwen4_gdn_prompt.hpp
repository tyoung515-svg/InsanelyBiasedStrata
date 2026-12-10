// Copyright (c) 2026 VecSzn and the PolyStrata contributors (MIT License).
// src/poly/qwen4_gdn_prompt.hpp - Opt-in (STRATA_POLY_GDN_PROMPT=1, default OFF) NInfer-style fused chunk-16
// GDN prompt recurrence for Qwen4 (s_dim=128, k_heads=16, v_heads=32 or 48, conv_k=4, CUDA SM80+).
//
// Adapted from Infernix / NInfer (Ian Ranson, Neroued, and contributors) and Basalt under the Apache-2.0 license.
#pragma once

#include <cstddef>

namespace strata::poly {

/// Returns true when STRATA_POLY_GDN_PROMPT is enabled (default OFF).
bool q4_gdn_prompt_enabled();

/// Test override for STRATA_POLY_GDN_PROMPT: -1 = read env, 0 = force off, 1 = force on.
void q4_gdn_prompt_override(int mode);

/// Scratch workspace bytes required by q4_gdn_prompt_fused() for `rows` tokens and `v_heads` value heads.
size_t q4_gdn_prompt_work_bytes(int rows, int v_heads);

/// Fused chunk-16 GDN prompt recurrence. Reads strided qkv/z/alpha/beta directly (skipping split_2)
/// and updates state[v_heads, s_dim, s_dim] + conv hist in place. Returns true if launched, false to fall back.
bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream);

}  // namespace strata::poly
