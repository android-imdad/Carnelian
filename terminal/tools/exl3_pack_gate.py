#!/usr/bin/env python3
"""exl3_pack_gate.py - bit-exact gate for exl3_pack.py output.

For sample (layer, expert) pairs spanning both K2 values, slice each role out of
experts.bin using the engine's layout (exl3_cpu.cpp role(): blob = [gate | up | down],
each role [trellis | suh | svh]) and check two things:

  1. byte identity: the sliced bytes equal the HF safetensors tensors exactly;
  2. reconstruction identity: reconstruct_weight (the fork's numpy reference,
     strata-exl3/tools/exl3) on the sliced arrays equals the reconstruction from the
     HF tensors, bit for bit.

A pass means the pack carries the same weights the fork's loader would stage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.expanduser("~/strata-exl3"))
from tools.exl3.reconstruct import reconstruct_weight  # noqa: E402
from tools.exl3.codebook import CB_MUL1  # noqa: E402


def role_bytes(k, n, k2):
    return (k // 16) * (n // 16) * 16 * k2 + 2 * (k + n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/Strata-data/models/Qwen4-35B-A3B-EXL3-4.5bpw"))
    ap.add_argument("--pack", default=os.path.expanduser("~/Strata-data/packs/pack-exl3-45bpw"))
    ap.add_argument("--per-k2", type=int, default=3, help="(layer, expert) pairs per K2 value")
    args = ap.parse_args()

    qcfg = json.load(open(os.path.join(args.model_dir, "quantization_config.json")))
    ts = qcfg["tensor_storage"]
    index = json.load(open(os.path.join(args.model_dir, "model.safetensors.index.json")))["weight_map"]
    shards = {}

    def tensor(name):
        s = index[name]
        if s not in shards:
            shards[s] = safe_open(os.path.join(args.model_dir, s), framework="np")
        return shards[s].get_tensor(name)

    layers = {}
    for line in open(os.path.join(args.pack, "native_experts.txt")):
        if line.startswith("#"):
            continue
        l, gt, dt, off, blob = map(int, line.split())
        layers[l] = (gt, dt, off, blob)

    shape_re = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$")
    k2_of = {}
    for name, t in ts.items():
        m = shape_re.search(name)
        if m:
            st = t["stored_tensors"]
            tr = next(v for k, v in st.items() if k.endswith(".trellis"))
            k2_of[int(m.group(1))] = tr["shape"][-1] // 8

    picks = []
    for k2 in sorted(set(k2_of.values())):
        ls = [l for l in sorted(k2_of) if k2_of[l] == k2]
        step = max(1, len(ls) // args.per_k2)
        for l in ls[::step][: args.per_k2]:
            picks += [(l, 0), (l, 128), (l, 255)]
    print(f"gate: {len(picks)} (layer, expert) pairs across K2 {sorted(set(k2_of.values()))}")

    prefix = "model.language_model.layers"
    roles_checked = 0
    half_checked = 0
    for l, e in picks:
        gt, dt, off, blob = layers[l]
        k2 = k2_of[l]
        assert gt == 160 + k2 and dt == 160 + k2, f"L{l}: types {gt}/{dt} != 160+{k2}"
        with open(os.path.join(args.pack, "experts.bin"), "rb") as f:
            f.seek(off + e * blob)
            data = f.read(blob)
        assert len(data) == blob
        at = 0
        for r, role in enumerate(("gate", "up", "down")):
            k, n = (2048, 512) if r < 2 else (512, 2048)
            tb = (k // 16) * (n // 16) * 16 * k2
            trellis = np.frombuffer(data[at : at + tb], dtype=np.int16).reshape(k // 16, n // 16, tb // 2 // ((k // 16) * (n // 16)))
            at += tb
            suh = np.frombuffer(data[at : at + 2 * k], dtype=np.float16); at += 2 * k
            svh = np.frombuffer(data[at : at + 2 * n], dtype=np.float16); at += 2 * n
            base = f"{prefix}.{l}.mlp.experts.{e}.{role}_proj"
            tr_hf = np.ascontiguousarray(tensor(base + ".trellis"))
            suh_hf = tensor(base + ".suh")
            svh_hf = tensor(base + ".svh")
            assert trellis.tobytes() == tr_hf.tobytes(), f"L{l} E{e} {role}: trellis bytes differ"
            assert suh.tobytes() == suh_hf.tobytes(), f"L{l} E{e} {role}: suh bytes differ"
            assert svh.tobytes() == svh_hf.tobytes(), f"L{l} E{e} {role}: svh bytes differ"
            # reconstruct identity needs integer bits (words == 16*K); half-bit K2=7 (K=3.5) is
            # engine-supported (exl3_cpu.cpp step_end odd path, GPU v3 case 7) but the fork's
            # numpy reference rejects it, so those roles gate on byte identity only.
            words = trellis.shape[-1]
            if words % 16 == 0:
                w_pack = reconstruct_weight(trellis, suh, svh, CB_MUL1)
                w_hf = reconstruct_weight(tr_hf, suh_hf, svh_hf, CB_MUL1)
                assert w_pack.tobytes() == w_hf.tobytes(), f"L{l} E{e} {role}: reconstruction differs"
            roles_checked += 1
            if words % 16: 
                half_checked += 1
        assert at == blob, f"L{l} E{e}: role walk ended at {at}, blob is {blob}"
    print(f"PASS: {roles_checked} roles byte-identical (bit-exact reconstruction where the reference supports it)"
          f"{f'; {half_checked} half-bit roles byte-identical only' if half_checked else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())