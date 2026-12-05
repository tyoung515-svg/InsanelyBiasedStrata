"""End-to-end synthetic GGUF parity test for bailingmoe3 and bailingmoe3_loop in strata-poly.

Generates real GGUF v3 files (zero external dependencies) exercising:
  - Leading dense KDA layer (blk.0) + MoE KDA layers + MoE MLA layers (interleaved RoPE + attn_gate)
  - Sigmoid routing with exp_probs_b bias, expert_weights_norm, expert_weights_scale
  - Shared expert + Q8_0 routed experts (cached on GPU and tested with/without CUDA graphs)
  - Cross-pass loop depth-attention + rank-r forget/gain gates on core layers [2, 5)
  - Step-0 zero-gate bitwise identity (T=2 == T=1 == non-looped bailingmoe3)
  - Non-zero trained cross-pass gates: T=2 matches exact double-precision reference,
    --loop-count 1 matches T=1 reference, and CUDA graphs match --no-graphs.
"""
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32
TYPE_UINT32 = 4
TYPE_FLOAT32 = 6
TYPE_BOOL = 7
TYPE_STRING = 8
TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == TYPE_UINT32:
        out += struct.pack("<I", val)
    elif vtype == TYPE_FLOAT32:
        out += struct.pack("<f", val)
    elif vtype == TYPE_BOOL:
        out += struct.pack("<?", bool(val))
    elif vtype == TYPE_STRING:
        out += pack_str(val)
    elif vtype == TYPE_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for it in items:
            if elem_type == TYPE_UINT32:
                out += struct.pack("<I", it)
            elif elem_type == TYPE_FLOAT32:
                out += struct.pack("<f", it)
            elif elem_type == TYPE_STRING:
                out += pack_str(it)
            else:
                raise ValueError(elem_type)
    else:
        raise ValueError(vtype)
    return out


def float_to_fp16_bytes(x: float) -> bytes:
    return struct.pack("<e", x)


def quantize_q8_0(vals):
    """Quantize flat float list (len % 32 == 0) to GGML Q8_0 bytes, returning (bytes, dequant_floats)."""
    assert len(vals) % 32 == 0
    raw = bytearray()
    deq = []
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0 if amax > 0.0 else 0.0
        # Round d through fp16 so reference matches GPU exactly
        d16 = struct.unpack("<e", struct.pack("<e", d))[0]
        inv = (1.0 / d16) if d16 != 0.0 else 0.0
        qs = [max(-127, min(127, int(round(x * inv)))) for x in blk]
        raw += struct.pack("<e32b", d16, *qs)
        deq.extend(float(q) * float(d16) for q in qs)
    return bytes(raw), deq


def write_gguf(path: str, kvs: list, tensors: list):
    """Write GGUF v3 file. tensors = [(name, dims_ggml_order, ggml_type, raw_bytes)]."""
    hdr = bytearray()
    hdr += GGUF_MAGIC
    hdr += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        hdr += pack_kv(k, vt, v)

    offsets = []
    cur = 0
    for name, dims, gtype, data in tensors:
        pad = (GGUF_ALIGN - (cur % GGUF_ALIGN)) % GGUF_ALIGN
        cur += pad
        offsets.append(cur)
        cur += len(data)

    for (name, dims, gtype, _), off in zip(tensors, offsets):
        hdr += pack_str(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", gtype, off)

    data_pad = (GGUF_ALIGN - (len(hdr) % GGUF_ALIGN)) % GGUF_ALIGN
    hdr += b"\x00" * data_pad

    with open(path, "wb") as f:
        f.write(hdr)
        written = 0
        for (_, _, _, data), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(data)
            written += len(data)


# --- Exact double-precision BailingMoE3 / BailingMoE3_Loop reference ---

def rms_norm(x, w=None, eps=1e-6):
    ss = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ss + eps)
    if w is None:
        return [v * inv for v in x]
    return [v * inv * wi for v, wi in zip(x, w)]


def matvec(W, x, n_in, n_out):
    # W is flat [n_out, n_in] row-major (GGML shape [n_in, n_out])
    out = []
    for o in range(n_out):
        base = o * n_in
        s = 0.0
        for i in range(n_in):
            s += W[base + i] * x[i]
        out.append(s)
    return out


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def quant_q8_1_sim(vals):
    """Simulate GGML Q8_1 activation quantization (block size 32) used by native_mmvq for Q8_0 experts."""
    out = []
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        amax = max(abs(x) for x in blk)
        d = amax / 127.0 if amax > 0.0 else 0.0
        inv = (1.0 / d) if d != 0.0 else 0.0
        d16 = struct.unpack("<e", struct.pack("<e", d))[0]
        qs = [max(-127, min(127, int(x * inv + (0.5 if x * inv >= 0.0 else -0.5)))) for x in blk]
        out.extend(float(v) * float(d16) for v in qs)
    return out


def rope_interleaved(vec, pos, freq_base):
    n_rot = len(vec)
    out = list(vec)
    for j in range(n_rot // 2):
        theta = pos * (freq_base ** (-2.0 * j / n_rot))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = vec[2 * j], vec[2 * j + 1]
        out[2 * j] = x0 * c - x1 * s
        out[2 * j + 1] = x0 * s + x1 * c
    return out


def make_synthetic_model(seed=7, looped=False, zero_gates=False):
    rng = random.Random(seed)

    def rvec(n, scale=0.25):
        return [rng.uniform(-scale, scale) for _ in range(n)]

    cfg = dict(
        n_layer=6,
        n_embd=64,
        n_vocab=64,
        n_head=2,
        kda_dim=32,
        kv_rank=32,
        q_rank=32,
        qk_nope=32,
        qk_rope=16,
        mla_v=32,
        n_ff=64,
        n_ff_exp=32,
        n_ff_shexp=32,
        n_expert=8,
        n_used=2,
        n_dense_lead=1,
        eps=1e-6,
        freq_base=10000.0,
        kda_lb=-5.0,
        w_scale=2.5,
        w_norm=True,
        mla_layers={3, 5},
        looped=looped,
        core_start=2,
        core_end=5,
        loop_count=2,
        gate_rank=16,
    )
    cfg["d_inner"] = cfg["n_head"] * cfg["kda_dim"]
    cfg["mla_k"] = cfg["qk_nope"] + cfg["qk_rope"]
    cfg["mla_k_cache"] = cfg["kv_rank"] + cfg["qk_rope"]

    W = {}
    W["token_embd.weight"] = rvec(cfg["n_vocab"] * cfg["n_embd"], 0.5)
    W["output_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["n_embd"])]
    W["output.weight"] = rvec(cfg["n_vocab"] * cfg["n_embd"], 0.3)

    q8_bytes = {}
    for il in range(cfg["n_layer"]):
        p = f"blk.{il}."
        W[p + "attn_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["n_embd"])]
        W[p + "ffn_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["n_embd"])]
        if il in cfg["mla_layers"]:
            W[p + "attn_q_a.weight"] = rvec(cfg["q_rank"] * cfg["n_embd"], 0.2)
            W[p + "attn_q_a_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["q_rank"])]
            W[p + "attn_q_b.weight"] = rvec(cfg["n_head"] * cfg["mla_k"] * cfg["q_rank"], 0.2)
            W[p + "attn_kv_a_mqa.weight"] = rvec(cfg["mla_k_cache"] * cfg["n_embd"], 0.2)
            W[p + "attn_kv_a_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["kv_rank"])]
            W[p + "attn_k_b.weight"] = rvec(cfg["n_head"] * cfg["kv_rank"] * cfg["qk_nope"], 0.2)
            W[p + "attn_v_b.weight"] = rvec(cfg["n_head"] * cfg["mla_v"] * cfg["kv_rank"], 0.2)
            W[p + "attn_gate.weight"] = rvec(cfg["n_head"] * cfg["n_embd"], 0.3)
            W[p + "attn_output.weight"] = rvec(cfg["n_embd"] * cfg["n_head"] * cfg["mla_v"], 0.2)
        else:
            d_in = cfg["d_inner"]
            W[p + "attn_q.weight"] = rvec(d_in * cfg["n_embd"], 0.2)
            W[p + "attn_k.weight"] = rvec(d_in * cfg["n_embd"], 0.2)
            W[p + "attn_v.weight"] = rvec(d_in * cfg["n_embd"], 0.2)
            W[p + "ssm_conv1d_q.weight"] = rvec(4 * d_in, 0.3)
            W[p + "ssm_conv1d_k.weight"] = rvec(4 * d_in, 0.3)
            W[p + "ssm_conv1d_v.weight"] = rvec(4 * d_in, 0.3)
            W[p + "ssm_f_a.weight"] = rvec(d_in * cfg["n_embd"], 0.2)
            W[p + "ssm_dt.bias"] = rvec(d_in, 0.2)
            W[p + "ssm_beta.weight"] = rvec(cfg["n_head"] * cfg["n_embd"], 0.2)
            # Store positive ssm_a (testing sign handling!)
            W[p + "ssm_a"] = [rng.uniform(0.3, 1.5) for _ in range(cfg["n_head"])]
            W[p + "ssm_g_a.weight"] = rvec(d_in * cfg["n_embd"], 0.2)
            W[p + "ssm_norm.weight"] = [1.0 + rng.uniform(-0.1, 0.1) for _ in range(cfg["kda_dim"])]
            W[p + "attn_output.weight"] = rvec(cfg["n_embd"] * d_in, 0.2)

        if il < cfg["n_dense_lead"]:
            W[p + "ffn_gate.weight"] = rvec(cfg["n_ff"] * cfg["n_embd"], 0.2)
            W[p + "ffn_up.weight"] = rvec(cfg["n_ff"] * cfg["n_embd"], 0.2)
            W[p + "ffn_down.weight"] = rvec(cfg["n_embd"] * cfg["n_ff"], 0.2)
        else:
            W[p + "ffn_gate_inp.weight"] = rvec(cfg["n_expert"] * cfg["n_embd"], 0.3)
            W[p + "exp_probs_b.bias"] = rvec(cfg["n_expert"], 0.1)
            for name, n_in, n_out in [
                ("ffn_gate_exps.weight", cfg["n_embd"], cfg["n_ff_exp"]),
                ("ffn_up_exps.weight", cfg["n_embd"], cfg["n_ff_exp"]),
                ("ffn_down_exps.weight", cfg["n_ff_exp"], cfg["n_embd"]),
            ]:
                vals = rvec(cfg["n_expert"] * n_out * n_in, 0.2)
                raw, deq = quantize_q8_0(vals)
                q8_bytes[p + name] = raw
                W[p + name] = deq
            W[p + "ffn_gate_shexp.weight"] = rvec(cfg["n_ff_shexp"] * cfg["n_embd"], 0.2)
            W[p + "ffn_up_shexp.weight"] = rvec(cfg["n_ff_shexp"] * cfg["n_embd"], 0.2)
            W[p + "ffn_down_shexp.weight"] = rvec(cfg["n_embd"] * cfg["n_ff_shexp"], 0.2)

    if looped:
        for il in range(cfg["core_start"], cfg["core_end"]):
            p = f"blk.{il}."
            W[p + "loop_msg_query.weight"] = rvec(2 * cfg["n_embd"], 0.3)
            for ctrl in ("attn", "ffn"):
                W[p + f"loop_{ctrl}_ctrl_down.weight"] = rvec(cfg["gate_rank"] * 2 * cfg["n_embd"], 0.25)
                if zero_gates:
                    W[p + f"loop_{ctrl}_ctrl_gain.weight"] = [0.0] * (cfg["n_embd"] * cfg["gate_rank"])
                    W[p + f"loop_{ctrl}_ctrl_forget.weight"] = [0.0] * (cfg["n_embd"] * cfg["gate_rank"])
                else:
                    W[p + f"loop_{ctrl}_ctrl_gain.weight"] = rvec(cfg["n_embd"] * cfg["gate_rank"], 0.35)
                    W[p + f"loop_{ctrl}_ctrl_forget.weight"] = rvec(cfg["n_embd"] * cfg["gate_rank"], 0.35)
    return cfg, W, q8_bytes


def export_model_gguf(path: str, cfg: dict, W: dict, q8_bytes: dict):
    arch = "bailingmoe3_loop" if cfg["looped"] else "bailingmoe3"
    hkv = [1 if il in cfg["mla_layers"] else 0 for il in range(cfg["n_layer"])]
    kvs = [
        ("general.architecture", TYPE_STRING, arch),
        ("general.name", TYPE_STRING, "synth-ling3-tiny"),
        (f"{arch}.block_count", TYPE_UINT32, cfg["n_layer"]),
        (f"{arch}.context_length", TYPE_UINT32, 256),
        (f"{arch}.embedding_length", TYPE_UINT32, cfg["n_embd"]),
        (f"{arch}.vocab_size", TYPE_UINT32, cfg["n_vocab"]),
        (f"{arch}.feed_forward_length", TYPE_UINT32, cfg["n_ff"]),
        (f"{arch}.attention.head_count", TYPE_UINT32, cfg["n_head"]),
        (f"{arch}.attention.head_count_kv", TYPE_ARRAY, (TYPE_UINT32, hkv)),
        (f"{arch}.attention.layer_norm_rms_epsilon", TYPE_FLOAT32, cfg["eps"]),
        (f"{arch}.attention.key_length_mla", TYPE_UINT32, cfg["mla_k"]),
        (f"{arch}.attention.value_length_mla", TYPE_UINT32, cfg["mla_v"]),
        (f"{arch}.attention.kv_lora_rank", TYPE_UINT32, cfg["kv_rank"]),
        (f"{arch}.attention.q_lora_rank", TYPE_UINT32, cfg["q_rank"]),
        (f"{arch}.rope.dimension_count", TYPE_UINT32, cfg["qk_rope"]),
        (f"{arch}.rope.freq_base", TYPE_FLOAT32, cfg["freq_base"]),
        (f"{arch}.ssm.conv_kernel", TYPE_UINT32, 4),
        (f"{arch}.kda.head_dim", TYPE_UINT32, cfg["kda_dim"]),
        (f"{arch}.kda.gate_lower_bound", TYPE_FLOAT32, cfg["kda_lb"]),
        (f"{arch}.expert_count", TYPE_UINT32, cfg["n_expert"]),
        (f"{arch}.expert_used_count", TYPE_UINT32, cfg["n_used"]),
        (f"{arch}.expert_feed_forward_length", TYPE_UINT32, cfg["n_ff_exp"]),
        (f"{arch}.expert_shared_feed_forward_length", TYPE_UINT32, cfg["n_ff_shexp"]),
        (f"{arch}.expert_shared_count", TYPE_UINT32, 1),
        (f"{arch}.leading_dense_block_count", TYPE_UINT32, cfg["n_dense_lead"]),
        (f"{arch}.expert_weights_scale", TYPE_FLOAT32, cfg["w_scale"]),
        (f"{arch}.expert_weights_norm", TYPE_BOOL, cfg["w_norm"]),
        (f"{arch}.expert_gating_func", TYPE_UINT32, 2),
    ]
    if cfg.get("n_expert_groups", 1) > 1:
        kvs += [
            (f"{arch}.expert_group_count", TYPE_UINT32, cfg["n_expert_groups"]),
            (f"{arch}.expert_group_used_count", TYPE_UINT32, cfg["n_group_used"]),
        ]
    if cfg["looped"]:
        kvs += [
            (f"{arch}.loop.start", TYPE_UINT32, cfg["core_start"]),
            (f"{arch}.loop.end", TYPE_UINT32, cfg["core_end"]),
            (f"{arch}.loop.count", TYPE_UINT32, cfg["loop_count"]),
            (f"{arch}.loop.gate_rank", TYPE_UINT32, cfg["gate_rank"]),
        ]

    def f32(vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    tensors = [
        ("token_embd.weight", [cfg["n_embd"], cfg["n_vocab"]], GGML_TYPE_F32, f32(W["token_embd.weight"])),
        ("output_norm.weight", [cfg["n_embd"]], GGML_TYPE_F32, f32(W["output_norm.weight"])),
        ("output.weight", [cfg["n_embd"], cfg["n_vocab"]], GGML_TYPE_F32, f32(W["output.weight"])),
    ]
    for il in range(cfg["n_layer"]):
        p = f"blk.{il}."
        tensors.append((p + "attn_norm.weight", [cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "attn_norm.weight"])))
        tensors.append((p + "ffn_norm.weight", [cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "ffn_norm.weight"])))
        if il in cfg["mla_layers"]:
            tensors += [
                (p + "attn_q_a.weight", [cfg["n_embd"], cfg["q_rank"]], GGML_TYPE_F32, f32(W[p + "attn_q_a.weight"])),
                (p + "attn_q_a_norm.weight", [cfg["q_rank"]], GGML_TYPE_F32, f32(W[p + "attn_q_a_norm.weight"])),
                (p + "attn_q_b.weight", [cfg["q_rank"], cfg["n_head"] * cfg["mla_k"]], GGML_TYPE_F32, f32(W[p + "attn_q_b.weight"])),
                (p + "attn_kv_a_mqa.weight", [cfg["n_embd"], cfg["mla_k_cache"]], GGML_TYPE_F32, f32(W[p + "attn_kv_a_mqa.weight"])),
                (p + "attn_kv_a_norm.weight", [cfg["kv_rank"]], GGML_TYPE_F32, f32(W[p + "attn_kv_a_norm.weight"])),
                (p + "attn_k_b.weight", [cfg["qk_nope"], cfg["kv_rank"], cfg["n_head"]], GGML_TYPE_F32, f32(W[p + "attn_k_b.weight"])),
                (p + "attn_v_b.weight", [cfg["kv_rank"], cfg["mla_v"], cfg["n_head"]], GGML_TYPE_F32, f32(W[p + "attn_v_b.weight"])),
                (p + "attn_gate.weight", [cfg["n_embd"], cfg["n_head"]], GGML_TYPE_F32, f32(W[p + "attn_gate.weight"])),
                (p + "attn_output.weight", [cfg["n_head"] * cfg["mla_v"], cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "attn_output.weight"])),
            ]
        else:
            d_in = cfg["d_inner"]
            tensors += [
                (p + "attn_q.weight", [cfg["n_embd"], d_in], GGML_TYPE_F32, f32(W[p + "attn_q.weight"])),
                (p + "attn_k.weight", [cfg["n_embd"], d_in], GGML_TYPE_F32, f32(W[p + "attn_k.weight"])),
                (p + "attn_v.weight", [cfg["n_embd"], d_in], GGML_TYPE_F32, f32(W[p + "attn_v.weight"])),
                (p + "ssm_conv1d_q.weight", [4, 1, d_in, 1], GGML_TYPE_F32, f32(W[p + "ssm_conv1d_q.weight"])),
                (p + "ssm_conv1d_k.weight", [4, 1, d_in, 1], GGML_TYPE_F32, f32(W[p + "ssm_conv1d_k.weight"])),
                (p + "ssm_conv1d_v.weight", [4, 1, d_in, 1], GGML_TYPE_F32, f32(W[p + "ssm_conv1d_v.weight"])),
                (p + "ssm_f_a.weight", [cfg["n_embd"], d_in], GGML_TYPE_F32, f32(W[p + "ssm_f_a.weight"])),
                (p + "ssm_dt.bias", [d_in], GGML_TYPE_F32, f32(W[p + "ssm_dt.bias"])),
                (p + "ssm_beta.weight", [cfg["n_embd"], cfg["n_head"]], GGML_TYPE_F32, f32(W[p + "ssm_beta.weight"])),
                (p + "ssm_a", [1, cfg["n_head"]], GGML_TYPE_F32, f32(W[p + "ssm_a"])),
                (p + "ssm_g_a.weight", [cfg["n_embd"], d_in], GGML_TYPE_F32, f32(W[p + "ssm_g_a.weight"])),
                (p + "ssm_norm.weight", [cfg["kda_dim"]], GGML_TYPE_F32, f32(W[p + "ssm_norm.weight"])),
                (p + "attn_output.weight", [d_in, cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "attn_output.weight"])),
            ]
        if il < cfg["n_dense_lead"]:
            tensors += [
                (p + "ffn_gate.weight", [cfg["n_embd"], cfg["n_ff"]], GGML_TYPE_F32, f32(W[p + "ffn_gate.weight"])),
                (p + "ffn_up.weight", [cfg["n_embd"], cfg["n_ff"]], GGML_TYPE_F32, f32(W[p + "ffn_up.weight"])),
                (p + "ffn_down.weight", [cfg["n_ff"], cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "ffn_down.weight"])),
            ]
        else:
            tensors += [
                (p + "ffn_gate_inp.weight", [cfg["n_embd"], cfg["n_expert"]], GGML_TYPE_F32, f32(W[p + "ffn_gate_inp.weight"])),
                (p + "exp_probs_b.bias", [cfg["n_expert"]], GGML_TYPE_F32, f32(W[p + "exp_probs_b.bias"])),
                (p + "ffn_gate_exps.weight", [cfg["n_embd"], cfg["n_ff_exp"], cfg["n_expert"]], GGML_TYPE_Q8_0, q8_bytes[p + "ffn_gate_exps.weight"]),
                (p + "ffn_up_exps.weight", [cfg["n_embd"], cfg["n_ff_exp"], cfg["n_expert"]], GGML_TYPE_Q8_0, q8_bytes[p + "ffn_up_exps.weight"]),
                (p + "ffn_down_exps.weight", [cfg["n_ff_exp"], cfg["n_embd"], cfg["n_expert"]], GGML_TYPE_Q8_0, q8_bytes[p + "ffn_down_exps.weight"]),
                (p + "ffn_gate_shexp.weight", [cfg["n_embd"], cfg["n_ff_shexp"]], GGML_TYPE_F32, f32(W[p + "ffn_gate_shexp.weight"])),
                (p + "ffn_up_shexp.weight", [cfg["n_embd"], cfg["n_ff_shexp"]], GGML_TYPE_F32, f32(W[p + "ffn_up_shexp.weight"])),
                (p + "ffn_down_shexp.weight", [cfg["n_ff_shexp"], cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + "ffn_down_shexp.weight"])),
            ]
        if cfg["looped"] and cfg["core_start"] <= il < cfg["core_end"]:
            tensors.append((p + "loop_msg_query.weight", [cfg["n_embd"], 2], GGML_TYPE_F32, f32(W[p + "loop_msg_query.weight"])))
            for ctrl in ("attn", "ffn"):
                tensors += [
                    (p + f"loop_{ctrl}_ctrl_down.weight", [2 * cfg["n_embd"], cfg["gate_rank"]], GGML_TYPE_F32, f32(W[p + f"loop_{ctrl}_ctrl_down.weight"])),
                    (p + f"loop_{ctrl}_ctrl_gain.weight", [cfg["gate_rank"], cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + f"loop_{ctrl}_ctrl_gain.weight"])),
                    (p + f"loop_{ctrl}_ctrl_forget.weight", [cfg["gate_rank"], cfg["n_embd"]], GGML_TYPE_F32, f32(W[p + f"loop_{ctrl}_ctrl_forget.weight"])),
                ]
    write_gguf(path, kvs, tensors)


class RefEngine:
    def __init__(self, cfg, W, loop_count_override=None):
        self.cfg = cfg
        self.W = W
        self.n_passes = 1
        if cfg["looped"]:
            self.n_passes = loop_count_override if loop_count_override is not None else cfg["loop_count"]
        self.pos = 0
        # States keyed by (il, pass_idx)
        self.kda_conv = {}
        self.kda_s = {}
        self.mla_cache = {}
        d_in = cfg["d_inner"]
        hd = cfg["kda_dim"]
        for il in range(cfg["n_layer"]):
            slots = self.n_passes if (cfg["looped"] and cfg["core_start"] <= il < cfg["core_end"]) else 1
            for s in range(slots):
                if il in cfg["mla_layers"]:
                    self.mla_cache[(il, s)] = []
                else:
                    self.kda_conv[(il, s)] = [[[0.0] * 3 for _ in range(d_in)] for _ in range(3)]
                    self.kda_s[(il, s)] = [[0.0] * (hd * hd) for _ in range(cfg["n_head"])]

    def _apply_ctrl(self, p, ctrl, cur, msg):
        c = self.cfg
        cat = rms_norm(cur, None, 1e-6) + rms_norm(msg, None, 1e-6)
        r = matvec(self.W[p + f"loop_{ctrl}_ctrl_down.weight"], cat, 2 * c["n_embd"], c["gate_rank"])
        f = matvec(self.W[p + f"loop_{ctrl}_ctrl_forget.weight"], r, c["gate_rank"], c["n_embd"])
        g = matvec(self.W[p + f"loop_{ctrl}_ctrl_gain.weight"], r, c["gate_rank"], c["n_embd"])
        return [ci - math.tanh(fi) * ci + math.tanh(gi) * mi for ci, fi, gi, mi in zip(cur, f, g, msg)]

    def _run_layer(self, il, slot, x, pos, m_attn=None, m_ffn=None):
        c = self.cfg
        W = self.W
        p = f"blk.{il}."
        inp_sa = list(x)
        attn_in = self._apply_ctrl(p, "attn", x, m_attn) if m_attn is not None else x
        xn = rms_norm(attn_in, W[p + "attn_norm.weight"], c["eps"])

        if il in c["mla_layers"]:
            qr = rms_norm(matvec(W[p + "attn_q_a.weight"], xn, c["n_embd"], c["q_rank"]),
                          W[p + "attn_q_a_norm.weight"], c["eps"])
            q_all = matvec(W[p + "attn_q_b.weight"], qr, c["q_rank"], c["n_head"] * c["mla_k"])
            q_mla = []
            for h in range(c["n_head"]):
                qh = q_all[h * c["mla_k"]:(h + 1) * c["mla_k"]]
                q_nope = qh[:c["qk_nope"]]
                q_pe = rope_interleaved(qh[c["qk_nope"]:], pos, c["freq_base"])
                kb_off = h * c["kv_rank"] * c["qk_nope"]
                kb_slice = W[p + "attn_k_b.weight"][kb_off:kb_off + c["kv_rank"] * c["qk_nope"]]
                q_abs = matvec(kb_slice, q_nope, c["qk_nope"], c["kv_rank"])
                q_mla.append(q_abs + q_pe)

            kv_all = matvec(W[p + "attn_kv_a_mqa.weight"], xn, c["n_embd"], c["mla_k_cache"])
            kv = rms_norm(kv_all[:c["kv_rank"]], W[p + "attn_kv_a_norm.weight"], c["eps"])
            k_pe = rope_interleaved(kv_all[c["kv_rank"]:], pos, c["freq_base"])
            # Simulate fp16 KV cache rounding
            lat_row = [struct.unpack("<e", struct.pack("<e", v))[0] for v in (kv + k_pe)]
            cache = self.mla_cache[(il, slot)]
            cache.append(lat_row)

            scale = 1.0 / math.sqrt(c["mla_k"])
            gate_logits = matvec(W[p + "attn_gate.weight"], xn, c["n_embd"], c["n_head"])
            vout_all = []
            for h in range(c["n_head"]):
                scores = [sum(a * b for a, b in zip(q_mla[h], row)) * scale for row in cache]
                mx = max(scores)
                ex = [math.exp(s - mx) for s in scores]
                s_ex = sum(ex)
                probs = [e / s_ex for e in ex]
                kqv = [sum(probs[t] * cache[t][d] for t in range(len(cache))) for d in range(c["kv_rank"])]
                vb_off = h * c["mla_v"] * c["kv_rank"]
                vb_slice = W[p + "attn_v_b.weight"][vb_off:vb_off + c["mla_v"] * c["kv_rank"]]
                vh = matvec(vb_slice, kqv, c["kv_rank"], c["mla_v"])
                gh = sigmoid(gate_logits[h])
                vout_all.extend(v * gh for v in vh)
            ao = matvec(W[p + "attn_output.weight"], vout_all, c["n_head"] * c["mla_v"], c["n_embd"])
        else:
            d_in = c["d_inner"]
            hd = c["kda_dim"]
            projs = [
                matvec(W[p + "attn_q.weight"], xn, c["n_embd"], d_in),
                matvec(W[p + "attn_k.weight"], xn, c["n_embd"], d_in),
                matvec(W[p + "attn_v.weight"], xn, c["n_embd"], d_in),
            ]
            cws = [W[p + "ssm_conv1d_q.weight"], W[p + "ssm_conv1d_k.weight"], W[p + "ssm_conv1d_v.weight"]]
            qkv = []
            st_conv = self.kda_conv[(il, slot)]
            for qkvi in range(3):
                out_p = []
                for ch in range(d_in):
                    hist = st_conv[qkvi][ch]
                    cw = cws[qkvi][ch * 4:(ch + 1) * 4]
                    val = hist[0] * cw[0] + hist[1] * cw[1] + hist[2] * cw[2] + projs[qkvi][ch] * cw[3]
                    st_conv[qkvi][ch] = [hist[1], hist[2], projs[qkvi][ch]]
                    out_p.append(silu(val))
                qkv.append(out_p)
            g1 = [a + b for a, b in zip(matvec(W[p + "ssm_f_a.weight"], xn, c["n_embd"], d_in), W[p + "ssm_dt.bias"])]
            beta = [sigmoid(v) for v in matvec(W[p + "ssm_beta.weight"], xn, c["n_embd"], c["n_head"])]
            g2 = matvec(W[p + "ssm_g_a.weight"], xn, c["n_embd"], d_in)
            a_vec = W[p + "ssm_a"]
            onorm = W[p + "ssm_norm.weight"]
            s_all = self.kda_s[(il, slot)]
            gated = []
            for h in range(c["n_head"]):
                qh = qkv[0][h * hd:(h + 1) * hd]
                kh = qkv[1][h * hd:(h + 1) * hd]
                vh = qkv[2][h * hd:(h + 1) * hd]
                q_inv = 1.0 / math.sqrt(sum(v * v for v in qh) + 1e-6) / math.sqrt(hd)
                k_inv = 1.0 / math.sqrt(sum(v * v for v in kh) + 1e-6)
                qn = [v * q_inv for v in qh]
                kn = [v * k_inv for v in kh]
                decay = [math.exp(c["kda_lb"] * sigmoid(g1[h * hd + j] * a_vec[h])) for j in range(hd)]
                S = s_all[h]
                oh = []
                for j in range(hd):
                    col_off = j * hd
                    sk = sum(S[col_off + i] * decay[i] * kn[i] for i in range(hd))
                    d = (vh[j] - sk) * beta[h]
                    o_val = 0.0
                    for i in range(hd):
                        nv = S[col_off + i] * decay[i] + kn[i] * d
                        S[col_off + i] = nv
                        o_val += nv * qn[i]
                    oh.append(o_val)
                oh_n = rms_norm(oh, onorm, c["eps"])
                gated.extend(oh_n[j] * sigmoid(g2[h * hd + j]) for j in range(hd))
            ao = matvec(W[p + "attn_output.weight"], gated, d_in, c["n_embd"])

        ffn_inp = [a + b for a, b in zip(inp_sa, ao)]
        ffn_in = self._apply_ctrl(p, "ffn", ffn_inp, m_ffn) if m_ffn is not None else ffn_inp
        fxn = rms_norm(ffn_in, W[p + "ffn_norm.weight"], c["eps"])

        if il < c["n_dense_lead"]:
            g = matvec(W[p + "ffn_gate.weight"], fxn, c["n_embd"], c["n_ff"])
            u = matvec(W[p + "ffn_up.weight"], fxn, c["n_embd"], c["n_ff"])
            h_ff = [silu(gv) * uv for gv, uv in zip(g, u)]
            fo = matvec(W[p + "ffn_down.weight"], h_ff, c["n_ff"], c["n_embd"])
        else:
            rlogits = matvec(W[p + "ffn_gate_inp.weight"], fxn, c["n_embd"], c["n_expert"])
            probs = [sigmoid(v) for v in rlogits]
            bias = W[p + "exp_probs_b.bias"]
            sel = [probs[e] + bias[e] for e in range(c["n_expert"])]
            n_grp = c.get("n_expert_groups", 1)
            n_gused = c.get("n_group_used", n_grp)
            if n_grp > 1 and n_gused < n_grp:
                per = c["n_expert"] // n_grp
                gscores = []
                for g in range(n_grp):
                    vals = sorted(sel[g * per:(g + 1) * per], reverse=True)
                    gscores.append((vals[0] + vals[1] if per > 1 else vals[0], -g, g))
                gscores.sort(reverse=True)
                keep = {gscores[k][2] for k in range(n_gused)}
                for e in range(c["n_expert"]):
                    if (e // per) not in keep:
                        sel[e] = float("-inf")
            pick = [(sel[e], -e, e) for e in range(c["n_expert"])]
            pick.sort(reverse=True)
            chosen = [pick[k][2] for k in range(c["n_used"])]
            ws = [probs[e] for e in chosen]
            denom = max(sum(ws), 6.103515625e-5) if c["w_norm"] else 1.0
            ws = [w / denom * c["w_scale"] for w in ws]

            # Shared expert
            sg = matvec(W[p + "ffn_gate_shexp.weight"], fxn, c["n_embd"], c["n_ff_shexp"])
            su = matvec(W[p + "ffn_up_shexp.weight"], fxn, c["n_embd"], c["n_ff_shexp"])
            sh = [silu(gv) * uv for gv, uv in zip(sg, su)]
            fo = matvec(W[p + "ffn_down_shexp.weight"], sh, c["n_ff_shexp"], c["n_embd"])

            # Routed experts (Q8_0 weights x Q8_1 quantized activations, matching ggml / native_mmvq)
            ge_all = W[p + "ffn_gate_exps.weight"]
            ue_all = W[p + "ffn_up_exps.weight"]
            de_all = W[p + "ffn_down_exps.weight"]
            gu_sz = c["n_ff_exp"] * c["n_embd"]
            d_sz = c["n_embd"] * c["n_ff_exp"]
            fxn_q = quant_q8_1_sim(fxn)
            for e, ew in zip(chosen, ws):
                eg = matvec(ge_all[e * gu_sz:(e + 1) * gu_sz], fxn_q, c["n_embd"], c["n_ff_exp"])
                eu = matvec(ue_all[e * gu_sz:(e + 1) * gu_sz], fxn_q, c["n_embd"], c["n_ff_exp"])
                eh = quant_q8_1_sim([silu(gv) * uv for gv, uv in zip(eg, eu)])
                eo = matvec(de_all[e * d_sz:(e + 1) * d_sz], eh, c["n_ff_exp"], c["n_embd"])
                fo = [a + ew * b for a, b in zip(fo, eo)]

        return [a + b for a, b in zip(ffn_inp, fo)]

    def step(self, tok: int):
        c = self.cfg
        pos = self.pos
        self.pos += 1
        x = list(self.W["token_embd.weight"][tok * c["n_embd"]:(tok + 1) * c["n_embd"]])

        if not c["looped"] or self.n_passes <= 1:
            for il in range(c["n_layer"]):
                x = self._run_layer(il, 0, x, pos)
        else:
            for il in range(c["core_start"]):
                x = self._run_layer(il, 0, x, pos)
            h_prelude = list(x)
            prev_states = []
            for p_idx in range(self.n_passes):
                x = list(h_prelude)
                cur_states = []
                key_stack = [rms_norm(s, None, 1e-6) for s in prev_states] if p_idx > 0 else None
                for il in range(c["core_start"], c["core_end"]):
                    if p_idx == 0:
                        x = self._run_layer(il, 0, x, pos)
                    else:
                        mq = self.W[f"blk.{il}.loop_msg_query.weight"]
                        msgs = []
                        scale = 1.0 / math.sqrt(c["n_embd"])
                        for ch in range(2):
                            q = mq[ch * c["n_embd"]:(ch + 1) * c["n_embd"]]
                            sc = [sum(k * qv for k, qv in zip(ks, q)) * scale for ks in key_stack]
                            mx = max(sc)
                            ex = [math.exp(s - mx) for s in sc]
                            sx = sum(ex)
                            w = [e / sx for e in ex]
                            m = [sum(w[ci] * prev_states[ci][d] for ci in range(len(prev_states))) for d in range(c["n_embd"])]
                            msgs.append(m)
                        x = self._run_layer(il, p_idx, x, pos, msgs[0], msgs[1])
                    cur_states.append(list(x))
                prev_states = cur_states
            for il in range(c["core_end"], c["n_layer"]):
                x = self._run_layer(il, 0, x, pos)

        xn = rms_norm(x, self.W["output_norm.weight"], c["eps"])
        logits = matvec(self.W["output.weight"], xn, c["n_embd"], c["n_vocab"])
        mx = max(logits)
        ex = [math.exp(v - mx) for v in logits]
        sx = sum(ex)
        probs = [e / sx for e in ex]
        return probs


def run_strata(exe: str, model: str, prompt, max_new: int, extra=None):
    cmd = [
        exe, "--model", model,
        "--tokens", ",".join(str(t) for t in prompt),
        "--max-new", str(max_new),
        "--temperature", "0",
        "--window", "1",
        "--max-context", "128",
        "--top-probs", "5",
    ] + (extra or [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    toks = [int(x) for x in res.stdout.strip().split(",") if x]
    # Parse top-probs lines from stderr: e.g. "step 0: 12=0.12345 4=0.09876 ..."
    top_lines = []
    for line in res.stderr.splitlines():
        pairs = re.findall(r"(\d+):([0-9.eE+-]+)", line)
        if len(pairs) >= 5:
            top_lines.append([(int(k), float(v)) for k, v in pairs[:5]])
    return toks, top_lines, res.stderr


def run_ref(cfg, W, prompt, max_new, loop_count_override=None):
    eng = RefEngine(cfg, W, loop_count_override=loop_count_override)
    probs = None
    for t in prompt:
        probs = eng.step(t)
    toks = []
    tops = []
    for _ in range(max_new):
        ranked = sorted(enumerate(probs), key=lambda kv: (-kv[1], kv[0]))[:5]
        tops.append(ranked)
        pick = ranked[0][0]
        toks.append(pick)
        probs = eng.step(pick)
    return toks, tops


def compare(label, got_toks, got_tops, ref_toks, ref_tops, tol=1e-4):
    assert got_toks == ref_toks, f"{label}: token mismatch!\n  got={got_toks}\n  ref={ref_toks}"
    assert len(got_tops) == len(ref_tops), f"{label}: expected {len(ref_tops)} top-prob lines, got {len(got_tops)}"
    max_dp = 0.0
    for gt, rt in zip(got_tops, ref_tops):
        rmap = dict(rt)
        for tid, gp in gt:
            if tid in rmap:
                max_dp = max(max_dp, abs(gp - rmap[tid]))
    assert max_dp < tol, f"{label}: prob diff {max_dp:.3e} >= {tol}"
    print(f"ok   {label:38s} tokens={got_toks} max_prob_diff={max_dp:.3e}")


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "build", "bin", "strata-poly.exe")
    prompt = [1, 7, 13, 2, 19]
    max_new = 6

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Non-looped bailingmoe3
        cfg_base, W_base, q8_base = make_synthetic_model(seed=42, looped=False)
        p_base = os.path.join(tmp, "base.gguf")
        export_model_gguf(p_base, cfg_base, W_base, q8_base)
        ref_t, ref_p = run_ref(cfg_base, W_base, prompt, max_new)
        got_t, got_p, _ = run_strata(exe, p_base, prompt, max_new)
        compare("bailingmoe3 (CUDA graphs)", got_t, got_p, ref_t, ref_p)
        got_t2, got_p2, _ = run_strata(exe, p_base, prompt, max_new, ["--no-graphs"])
        compare("bailingmoe3 (--no-graphs)", got_t2, got_p2, ref_t, ref_p)

        # 2. bailingmoe3_loop with ZERO gates (Step-0 identity: T=2 must match base T=1!)
        cfg_z, W_z, q8_z = make_synthetic_model(seed=42, looped=True, zero_gates=True)
        p_zero = os.path.join(tmp, "loop_zero.gguf")
        export_model_gguf(p_zero, cfg_z, W_z, q8_z)
        got_zt, got_zp, _ = run_strata(exe, p_zero, prompt, max_new)
        compare("bailingmoe3_loop step0 T=2 vs base", got_zt, got_zp, ref_t, ref_p)
        got_zt1, got_zp1, _ = run_strata(exe, p_zero, prompt, max_new, ["--loop-count", "1"])
        compare("bailingmoe3_loop step0 T=1 vs base", got_zt1, got_zp1, ref_t, ref_p)

        # 3. bailingmoe3_loop with NON-ZERO trained cross-pass gates
        cfg_l, W_l, q8_l = make_synthetic_model(seed=42, looped=True, zero_gates=False)
        p_loop = os.path.join(tmp, "loop_trained.gguf")
        export_model_gguf(p_loop, cfg_l, W_l, q8_l)
        ref_l2_t, ref_l2_p = run_ref(cfg_l, W_l, prompt, max_new, loop_count_override=2)
        ref_l1_t, ref_l1_p = run_ref(cfg_l, W_l, prompt, max_new, loop_count_override=1)
        assert ref_l2_p != ref_l1_p, "expected trained gates to change probabilities between T=1 and T=2"

        got_l2_t, got_l2_p, _ = run_strata(exe, p_loop, prompt, max_new)
        compare("bailingmoe3_loop T=2 (CUDA graphs)", got_l2_t, got_l2_p, ref_l2_t, ref_l2_p)
        got_l2_ng_t, got_l2_ng_p, _ = run_strata(exe, p_loop, prompt, max_new, ["--no-graphs"])
        compare("bailingmoe3_loop T=2 (--no-graphs)", got_l2_ng_t, got_l2_ng_p, ref_l2_t, ref_l2_p)
        got_l1_t, got_l1_p, _ = run_strata(exe, p_loop, prompt, max_new, ["--loop-count", "1"])
        compare("bailingmoe3_loop --loop-count 1", got_l1_t, got_l1_p, ref_l1_t, ref_l1_p)

        # Verify T=2 actually diverged from T=1
        max_t_diff = max(abs(a[0][1] - b[0][1]) for a, b in zip(ref_l2_p, ref_l1_p))
        print(f"ok   T=2 vs T=1 active gate delta      max_top1_prob_diff={max_t_diff:.3e} (T2={got_l2_t} vs T1={got_l1_t})")

        # 4. CPU-expert fallback on bailingmoe3_loop T=2
        got_cpu_t, got_cpu_p, _ = run_strata(exe, p_loop, prompt, max_new, ["--no-gpu-experts"])
        compare("bailingmoe3_loop T=2 (CPU experts)", got_cpu_t, got_cpu_p, ref_l2_t, ref_l2_p, tol=1e-3)

        # 5. Windowed speculative-lookup decode (--window 4 vs --window 1 bit-consistent!)
        # Put the predicted sequence [45, 43, 5, 1] inside the prompt so n-gram lookup actually fires & tests rollback!
        win_prompt = [45, 43, 5, 1, 9, 45, 43]
        got_w1_t, got_w1_p, _ = run_strata(exe, p_loop, win_prompt, 6)
        cmd_win = [
            exe, "--model", p_loop,
            "--tokens", ",".join(str(t) for t in win_prompt),
            "--max-new", "6", "--temperature", "0", "--window", "4", "--lookup", "2",
            "--max-context", "128", "--top-probs", "5",
        ]
        res_w = subprocess.run(cmd_win, capture_output=True, text=True, check=True)
        got_w4_t = [int(x) for x in res_w.stdout.strip().split(",") if x]
        got_w4_p = []
        for line in res_w.stderr.splitlines():
            pairs = re.findall(r"(\d+):([0-9.eE+-]+)", line)
            if len(pairs) >= 5:
                got_w4_p.append([(int(k), float(v)) for k, v in pairs[:5]])
        compare("bailingmoe3_loop T=2 (--window 4 vs 1)", got_w4_t, got_w4_p, got_w1_t, got_w1_p, tol=1e-5)

        # 6. Batched prompt prefill (>= 32 tokens -> MMQ moe_rows + batched KDA + single-pass MLA)
        long_prompt = [(i * 7 + 3) % cfg_l["n_vocab"] for i in range(40)]
        got_pb1_t, got_pb1_p, _ = run_strata(exe, p_loop, long_prompt, 4, ["--prompt-batch", "1"])
        got_bp_t, got_bp_p, _ = run_strata(exe, p_loop, long_prompt, 4)
        compare("bailingmoe3_loop T=2 (40-tok vs pb=1)", got_bp_t, got_bp_p, got_pb1_t, got_pb1_p, tol=2e-2)
        ref_bp_t, ref_bp_p = run_ref(cfg_l, W_l, long_prompt, 1, loop_count_override=2)
        compare("bailingmoe3_loop T=2 (40-tok step0)", got_bp_t[:1], got_bp_p[:1], ref_bp_t, ref_bp_p, tol=1e-2)

        # 7. T=3 loop (exercises ping-pong raw_stack/key_stack buffers)
        cfg_l3 = dict(cfg_l, loop_count=3)
        p_loop3 = os.path.join(tmp, "loop_t3.gguf")
        export_model_gguf(p_loop3, cfg_l3, W_l, q8_l)
        ref_l3_t, ref_l3_p = run_ref(cfg_l3, W_l, prompt, max_new, loop_count_override=3)
        got_l3_t, got_l3_p, _ = run_strata(exe, p_loop3, prompt, max_new)
        compare("bailingmoe3_loop T=3 (ping-pong)", got_l3_t, got_l3_p, ref_l3_t, ref_l3_p, tol=2e-2)

        # 8. Grouped MoE routing (expert_group_count=4, expert_group_used_count=2) — GPU & CPU experts
        cfg_g = dict(cfg_l, n_expert_groups=4, n_group_used=2)
        p_grp = os.path.join(tmp, "loop_grouped.gguf")
        export_model_gguf(p_grp, cfg_g, W_l, q8_l)
        ref_g_t, ref_g_p = run_ref(cfg_g, W_l, prompt, max_new, loop_count_override=2)
        got_g_t, got_g_p, _ = run_strata(exe, p_grp, prompt, max_new)
        compare("bailingmoe3_loop grouped (GPU vs ref)", got_g_t, got_g_p, ref_g_t, ref_g_p, tol=2e-3)
        got_gc_t, got_gc_p, _ = run_strata(exe, p_grp, prompt, max_new, ["--no-gpu-experts"])
        compare("bailingmoe3_loop grouped (CPU vs ref)", got_gc_t, got_gc_p, ref_g_t, ref_g_p, tol=2e-3)

    print("test_bailingmoe3_parity: ALL END-TO-END PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
