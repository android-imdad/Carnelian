#!/usr/bin/env python3
"""exl3_pack.py - build a Carnelian expert pack from an EXL3 (exllamav3) HF model directory.

Writes, into --out:
  experts.bin          per layer, n_expert blobs of [gate | up | down] roles, each role
                       [trellis | suh | svh] (exl3_cpu.hpp: "Role r (0 gate, 1 up, 2 down)
                       of an expert blob [trellis | suh | svh] x 3").  The trellis tiles are
                       copied byte for byte: HF stores (k/16, n/16, 8*K2) int16 row-major,
                       the engine indexes tile (tk, tn) at (tk*tn_per + tn) * 16*K2 bytes,
                       the same order.  suh/svh are the fp16 rotation vectors as stored.
  native_experts.txt   the 5-column table (layer gu_type d_type offset blob_bytes) for a
                       pack whose experts live in experts.bin, as tools/iq_pack.py writes
                       for --experts-bin.  gu_type = d_type = 160 + K2 (exl3_expert.hpp
                       kTypeBase + K2).

The rest of the pack (dense.bin, index.txt, tokenizer, ...) is symlinked from --link, an
IQ3_S pack of the same geometry: only the routed experts differ.

The mul1 codebook multiplier is not stored: the engine hardcodes kMul1 = 0x83DCD12D
(2212286765), and this script verifies every tensor's mul1_multiplier equals it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from safetensors import safe_open

K_TYPE_BASE = 160
MUL1 = 0x83DCD12D  # exl3_expert.hpp kMul1, the mul1 codebook the engine decodes with


def role_bytes(k: int, n: int, k2: int) -> int:
    return (k // 16) * (n // 16) * 16 * k2 + 2 * (k + n)


def main() -> int:
    ap = argparse.ArgumentParser(description="build an expert pack from an EXL3 HF model dir")
    ap.add_argument("--model-dir", required=True, help="the EXL3 HF model directory")
    ap.add_argument("--out", required=True, help="output pack directory (created)")
    ap.add_argument("--link", default=None, help="an IQ3_S pack dir to symlink dense.bin/index.txt/tokenizer from")
    args = ap.parse_args()

    mdir, out = args.model_dir, args.out
    qcfg = json.load(open(os.path.join(mdir, "quantization_config.json")))
    if qcfg.get("quant_method") != "exl3":
        print(f"error: {mdir} is not an exl3 quant (quant_method={qcfg.get('quant_method')!r})", file=sys.stderr)
        return 1

    ts = qcfg["tensor_storage"]
    shape_re = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$")

    # plan: per layer/role the widths, K2 from the trellis words dim, uniformity checks
    widths: dict[tuple[int, str], tuple[int, int]] = {}
    k2: dict[tuple[int, str], int] = {}
    for name, t in ts.items():
        m = shape_re.search(name)
        if not m:
            continue
        l, role = int(m.group(1)), m.group(3)
        st = t["stored_tensors"]
        trellis = next(v for k, v in st.items() if k.endswith(".trellis"))
        suh = next(v for k, v in st.items() if k.endswith(".suh"))
        svh = next(v for k, v in st.items() if k.endswith(".svh"))
        words = trellis["shape"][-1]
        if words % 8:
            print(f"error: layer {l} {role}: trellis words {words} is not 8*K2", file=sys.stderr)
            return 1
        k2[(l, role)] = words // 8
        widths[(l, role)] = (suh["shape"][0], svh["shape"][0])

    layers = sorted({l for l, _ in widths})
    if not layers:
        print("error: no expert tensors found", file=sys.stderr)
        return 1
    for l in layers:
        vals = {k2[(l, r)] for r in ("gate", "up", "down") if (l, r) in k2}
        if len(vals) != 1:
            print(f"error: layer {l}: roles disagree on K2 {vals}", file=sys.stderr)
            return 1

    # the engine takes one (n_embd, n_ff) pair from the geometry for all layers
    pairs = {widths[(l, r)] for (l, r) in widths}
    gu = next((p for p in pairs if p[0] > p[1]), None)   # gate/up: (n_embd, n_ff)
    dn = next((p for p in pairs if p[1] > p[0]), None)   # down: (n_ff, n_embd)
    if gu is None or dn is None or gu != dn[::-1]:
        print(f"error: expected mirrored gate/up and down widths, got {pairs}", file=sys.stderr)
        return 1
    n_embd, n_ff = gu

    n_expert = max(int(m.group(2)) for name in ts for m in [shape_re.search(name)] if m) + 1
    for l in layers:
        have = {int(m.group(2)) for name in ts for m in [shape_re.search(name)] if m and int(m.group(1)) == l}
        if have != set(range(n_expert)):
            print(f"error: layer {l}: experts {sorted(have)[:3]}..{sorted(have)[-1]} "
                  f"({len(have)}), expected 0..{n_expert - 1}", file=sys.stderr)
            return 1

    k2_of = {l: k2[(l, "gate")] for l in layers}
    blob_of = {l: 3 * role_bytes(n_embd, n_ff, k2_of[l]) for l in layers}
    total = sum(blob_of[l] * n_expert for l in layers)
    print(f"plan: {len(layers)} layers x {n_expert} experts, {n_embd}x{n_ff}, "
          f"K2 set {sorted(set(k2_of.values()))}, experts.bin {total} bytes ({total / 2**30:.2f} GiB)")

    index = json.load(open(os.path.join(mdir, "model.safetensors.index.json")))["weight_map"]
    shards: dict[str, object] = {}

    def tensor(name: str) -> np.ndarray:
        shard = index[name]
        if shard not in shards:
            shards[shard] = safe_open(os.path.join(mdir, shard), framework="np")
        return shards[shard].get_tensor(name)

    prefix = "model.language_model.layers"
    os.makedirs(out, exist_ok=True)
    bin_path = os.path.join(out, "experts.bin")
    lines = []
    off = 0
    with open(bin_path, "wb") as f:
        for l in layers:
            gt = K_TYPE_BASE + k2_of[l]
            for e in range(n_expert):
                blob = bytearray()
                for role in ("gate", "up", "down"):
                    base = f"{prefix}.{l}.mlp.experts.{e}.{role}_proj"
                    m1 = int(tensor(base + ".mul1").reshape(-1)[0]) & 0xFFFFFFFF  # HF stores it signed
                    if m1 != MUL1:
                        print(f"error: {base}.mul1 = {m1}, engine codebook is {MUL1}", file=sys.stderr)
                        return 1
                    blob += tensor(base + ".trellis").tobytes()
                    blob += tensor(base + ".suh").tobytes()
                    blob += tensor(base + ".svh").tobytes()
                if len(blob) != blob_of[l]:
                    print(f"error: layer {l} expert {e}: blob {len(blob)} != planned {blob_of[l]}", file=sys.stderr)
                    return 1
                f.write(blob)
            lines.append(f"{l} {gt} {gt} {off} {blob_of[l]}")
            off += blob_of[l] * n_expert

    head = (f"# strata native experts v3: layer gu_type d_type offset blob_bytes "
            f"(n_expert {n_expert}, total {off}; experts in experts.bin beside this file)\n")
    with open(os.path.join(out, "native_experts.txt"), "w") as f:
        f.write(head + "".join(line + "\n" for line in lines))

    if args.link:
        for name in ("dense.bin", "index.txt", "compat-bf16.json", "conversions.json", "tokenizer"):
            src = os.path.join(args.link, name)
            dst = os.path.join(out, name)
            if os.path.exists(src) and not os.path.exists(dst):
                os.symlink(src, dst)
                print(f"linked {name}")

    size = os.path.getsize(bin_path)
    print(f"wrote {bin_path}: {size} bytes ({size / 2**30:.2f} GiB), native_experts.txt {len(lines)} layers")
    if size != total:
        print("error: size mismatch", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())