#!/usr/bin/env python3
"""Convert a HuggingFace DFlash / UBTree safetensors checkpoint into a standalone strata-poly GGUF drafter."""

import argparse
import json
import os
import struct
import sys

import numpy as np

# Use vendored gguf-py from third_party/llama.cpp
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "llama.cpp", "gguf-py"))
from gguf import GGUFWriter  # noqa: E402


def load_safetensors(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        data_off = 8 + hdr_len
        tensors = {}
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_off + start)
            raw = f.read(end - start)
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
            tensors[name] = arr
    return tensors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Directory with config.json and model.safetensors")
    ap.add_argument("--out", required=True, help="Output GGUF path")
    args = ap.parse_args()

    cfg_path = os.path.join(args.src, "config.json")
    st_path = os.path.join(args.src, "model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    dcfg = cfg.get("dflash_config", {})
    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads", n_head))
    head_dim = int(cfg.get("head_dim", n_embd // n_head))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", cfg.get("rope_parameters", {}).get("rope_theta", 10000.0)))
    block_size = int(dcfg.get("block_size", cfg.get("block_size", 16)))
    mask_token_id = int(dcfg.get("mask_token_id", cfg.get("mask_token_id", 0)))
    target_layer_ids = [int(x) for x in dcfg.get("target_layer_ids", cfg.get("target_layer_ids", []))]
    if not target_layer_ids:
        raise ValueError("Missing target_layer_ids in config.json")

    tensors = load_safetensors(st_path)

    # Strip optional leading "model." prefix
    def get_t(name: str) -> np.ndarray:
        if name in tensors:
            return tensors[name]
        if f"model.{name}" in tensors:
            return tensors[f"model.{name}"]
        raise KeyError(f"Missing tensor {name} in {st_path}")

    writer = GGUFWriter(args.out, arch="dflash")
    writer.add_name(os.path.basename(os.path.normpath(args.src)))
    writer.add_uint32("dflash.block_count", n_layer)
    writer.add_uint32("dflash.embedding_length", n_embd)
    writer.add_uint32("dflash.feed_forward_length", n_ff)
    writer.add_uint32("dflash.attention.head_count", n_head)
    writer.add_uint32("dflash.attention.head_count_kv", n_kv)
    writer.add_uint32("dflash.attention.key_length", head_dim)
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", eps)
    writer.add_float32("dflash.rope.freq_base", rope_theta)
    writer.add_uint32("dflash.block_size", block_size)
    writer.add_uint32("dflash.mask_token_id", mask_token_id)
    writer.add_array("dflash.target_layer_ids", target_layer_ids)

    # Matrices saved as FP16 (gguf reverses numpy shape [out, in] -> gguf [in, out] automatically);
    # 1D norms saved as FP32.
    def add_mat(gguf_name: str, src_name: str):
        arr = np.ascontiguousarray(get_t(src_name).astype(np.float16))
        writer.add_tensor(gguf_name, arr)

    def add_norm(gguf_name: str, src_name: str):
        arr = np.ascontiguousarray(get_t(src_name).astype(np.float32))
        writer.add_tensor(gguf_name, arr)

    add_mat("dflash.fc.weight", "fc.weight")
    add_norm("dflash.hidden_norm.weight", "hidden_norm.weight")
    add_norm("dflash.output_norm.weight", "norm.weight")

    for l in range(n_layer):
        p = f"layers.{l}"
        gp = f"dflash.blk.{l}"
        add_norm(f"{gp}.attn_norm.weight", f"{p}.input_layernorm.weight")
        add_mat(f"{gp}.attn_q.weight", f"{p}.self_attn.q_proj.weight")
        add_mat(f"{gp}.attn_k.weight", f"{p}.self_attn.k_proj.weight")
        add_mat(f"{gp}.attn_v.weight", f"{p}.self_attn.v_proj.weight")
        add_norm(f"{gp}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight")
        add_norm(f"{gp}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight")
        add_mat(f"{gp}.attn_output.weight", f"{p}.self_attn.o_proj.weight")
        add_norm(f"{gp}.ffn_norm.weight", f"{p}.post_attention_layernorm.weight")
        add_mat(f"{gp}.ffn_gate.weight", f"{p}.mlp.gate_proj.weight")
        add_mat(f"{gp}.ffn_up.weight", f"{p}.mlp.up_proj.weight")
        add_mat(f"{gp}.ffn_down.weight", f"{p}.mlp.down_proj.weight")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {args.out} ({os.path.getsize(args.out) / (1024 * 1024):.1f} MiB, {n_layer} layers, taps={target_layer_ids})")


if __name__ == "__main__":
    main()
