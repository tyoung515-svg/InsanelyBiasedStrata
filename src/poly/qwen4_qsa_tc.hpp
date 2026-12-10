// Copyright (c) 2026 VecSzn and the PolyStrata contributors (MIT License).
// src/poly/qwen4_qsa_tc.hpp - Opt-in (STRATA_QSA_V3=1, default OFF) QSA v3 warp-specialized Tensor Core
// prompt attention, split-K attn_chunk_v2, and Tensor Core verify_attn (G=8, HD=256).
//
// Portions adapted from Basalt (jesdga95) and Infernix / NInfer under the Apache-2.0 license.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Returns true when STRATA_QSA_V3 is enabled (default OFF).
bool q4_qsa_v3_enabled();

/// Test override for STRATA_QSA_V3: -1 = read env, 0 = force off, 1 = on (verify_attn + prompt warp), 2 = attn_chunk_v2.
void q4_qsa_v3_override(int mode);

/// Opt-in v3 sparse QSA attention over FP16, Q8_0 (Kvq8 kind=0/1), or unrotated NVFP4-G16 pools with optional fused
/// sigmoid gate (`qg != nullptr`) and fused Q8_1 quantization (`q8_out != nullptr`). Returns true if launched.
bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg = nullptr, void* q8_out = nullptr);

/// Opt-in v3 warp-specialized TC dense causal prompt attention directly over unrotated NVFP4-G16 K/V pools.
bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg = nullptr, void* q8_out = nullptr);

}  // namespace strata::poly
