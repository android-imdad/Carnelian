# AI Agent Setup Guide — Carnelian (RX 7900 XTX)

Use this runbook when a user asks an AI coding agent (Claude Code, Codex, Antigravity, Cursor, OpenCode, etc.) to install, build, download models for, and launch **Carnelian** on a Linux machine with an **AMD Radeon RX 7900 XTX (`gfx1100`, 24 GB)**.

> **Recommended default stack:** **Qwen4-35B-A3B (`UD-IQ4_XS`) + DFlash2 Q8** (`100%` of the `10,240` experts VRAM-resident, `270–435 tok/s` decode, `6.4K tok/s` prefill, 128K context, `1.7 GiB` free VRAM). Keep Loop Transformer (`--loop on`) **off by default** unless the user asks for it.

---

## 0. Preflight Checks

Before downloading large files (~31–33 GB) or compiling, check the target machine:

```bash
# 1. Confirm GPU is gfx1100 (RX 7900 XTX) and check free disk + RAM
lspci | grep -iE 'vga|3d|display'
rocminfo 2>/dev/null | grep -m2 -E 'Name:|gfx1100' || true
free -h
df -h

# 2. Check build & runtime tools
command -v git cmake ninja hipcc python3 curl
```

- **Disk space:** Qwen4-35B-A3B (`UD-IQ4_XS`) needs **~55 GB free** during setup (~30.5 GB source GGUF shards + ~20 GB split trunk40 GGUF + ~1.5 GB packs & drafters). If `/` or `$HOME` is tight, ask the user for a data directory on another drive and export `DATA_DIR=/path/to/carnelian-data` (keep `CARNELIAN_DIR` on a fast SSD).
- **ROCm toolchain:** Requires ROCm with `gfx1100` support (tested on ROCm 10.2 / TheRock nightly; system ROCm 6.x/7.x also works). If `hipcc` is inside a Python venv (TheRock pip install), export `PATH` to include its `bin` and `lib/llvm/bin`, and populate `"lib_dirs"` in the run config JSON (Step 5).
- **Network safety:** Bind `127.0.0.1` by default. Only bind `0.0.0.0` (LAN) when the user explicitly asks, and **always** require an API key (`STRATA_API_KEY` from `~/.config/strata/api_key`) on LAN.

---

## 1. Clone Carnelian & Set Up Python Environment

```bash
git clone https://github.com/android-imdad/Carnelian.git
cd Carnelian
CARNELIAN_DIR="$(pwd)"

# Create a lightweight Python venv for packing tools and the HTTP server (only numpy is required)
python3 -m venv .venv
.venv/bin/pip install --upgrade pip numpy
```

Choose where model files will live (default `$HOME/carnelian-models`, or another drive with >= 55 GB free):

```bash
export DATA_DIR="${DATA_DIR:-$HOME/carnelian-models}"
mkdir -p "$DATA_DIR/UD-IQ4_XS" "$DATA_DIR/dflash2-hf"
```

---

## 2. Build the RX 7900 XTX Engine (`gfx1100`)

### Qwen4-35B-A3B (`q4_lite` geometry — compiles DFlash2 & `STRATA_WITH_LOOP` automatically)

```bash
cmake -S engine -B build-q4-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata -j"$(nproc)"

# Confirm version (0.1.75.0+)
./build-q4-hip/strata --version
```

*(Optional — only if the user also wants **Qwen3.8-Flash-Next 125B**, build `build-hip` without `-DSTRATA_GEOMETRY=q4_lite`; add `-DSTRATA_SWIGLU_SEXP` in `build-sexp` for the optional placement-parity build.)*

---

## 3. Download Required Model & Drafter Files

All files are public on Hugging Face (`curl -fLC -` resumes interrupted downloads automatically). Inform the user of total download sizes before starting.

### 3a. Qwen4-35B-A3B `UD-IQ4_XS` (required, ~30.5 GB total)

```bash
BASE_HF="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS"

# Shard 1 (~20 GB: trunk weights, routed experts, and blk.40 MTP layer)
curl -fLC - --progress-bar \
  "$BASE_HF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
  -o "$DATA_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

# Shard 2 (~10.5 GB: PLE n-gram embedding table)
curl -fLC - --progress-bar \
  "$BASE_HF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
  -o "$DATA_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
```

### 3b. DFlash2 Drafter — Recommended (754 MB download)

```bash
DF2_HF="https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main"

curl -fLC - --progress-bar "$DF2_HF/config.json" \
  -o "$DATA_DIR/dflash2-hf/config.json"
curl -fLC - --progress-bar "$DF2_HF/model.safetensors" \
  -o "$DATA_DIR/dflash2-hf/model.safetensors"
```

### 3c. Optional: Loop Transformer Adapter (147 MB — only if user asks for `--loop on`)

```bash
curl -fLC - --progress-bar \
  "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Loop.safetensors" \
  -o "$DATA_DIR/Qwen4-35B-A3B-Loop.safetensors"

# Verify pinned SHA-256
echo "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2  $DATA_DIR/Qwen4-35B-A3B-Loop.safetensors" | sha256sum -c -
```

---

## 4. Prepare & Pack Runtime Files

Run all packing steps from `$CARNELIAN_DIR` using `.venv/bin/python`:

```bash
PY="$CARNELIAN_DIR/.venv/bin/python"
SHARD1="$DATA_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2="$DATA_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

# 1. Split the 40-layer trunk from shard 1 (byte-exact slice, no re-quantization)
"$PY" terminal/tools/qwen4_split_gguf.py \
  --gguf "$SHARD1" \
  --out "$DATA_DIR/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf"

# 2. Build dense pack, native expert index, and tokenizer/chat_template
"$PY" terminal/tools/iq_pack.py \
  --gguf "$DATA_DIR/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf" \
  --compat-bf16 \
  --out "$DATA_DIR/pack-ud-iq4xs"

# 3. Generate neutral 40x256 expert profile (all 10,240 experts fit in 24 GB VRAM)
"$PY" terminal/tools/qwen4_neutral_profile.py \
  "$DATA_DIR/expert-profile-40x256.bin"

# 4. Pack DFlash2 Q8_0 runtime file (539 MB, best speed & acceptance)
#    (Optional low-VRAM Q4 variant: add --q4_0 --q4_0-selector -> 223 MB)
"$PY" terminal/tools/dflash2_pack.py \
  "$DATA_DIR/dflash2-hf/model.safetensors" \
  "$DATA_DIR/dflash2-hf/config.json" \
  "$DATA_DIR/dflash2-qwen4-q8.pack"
```

*(Optional — only if the user prefers **MTP** over DFlash2: extract the in-file `blk.40` MTP drafter directly from `SHARD1` with zero extra download:)*

```bash
"$PY" terminal/tools/qwen4_mtp_rt.py \
  --gguf "$SHARD1" \
  --out "$DATA_DIR/mtp-rt-iq4nl" \
  --experts iq4_nl
```

---

## 5. Write the Run Config JSON

Generate `$DATA_DIR/carnelian-qwen4-df2.json` substituting the real absolute paths for `$CARNELIAN_DIR`, `$DATA_DIR`, and any custom ROCm `lib_dirs` (leave `"lib_dirs": []` if using system ROCm in `/opt/rocm/lib`):

> **CRITICAL for `server.py`:** Always include top-level `"drafting": "dflash2"`, `"dflash2": {...}`, and `"user_args": [...]`. Without those top-level keys, `strata_control.drafting.apply()` strips `--draft dflash2` from `"args"` at server startup.

```json
{
 "exe": "/ABS/PATH/TO/Carnelian/build-q4-hip/strata",
 "args": [
  "--pack", "/ABS/PATH/TO/DATA_DIR/pack-ud-iq4xs",
  "--native", "/ABS/PATH/TO/DATA_DIR/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf",
  "--native-dense-gguf", "/ABS/PATH/TO/DATA_DIR/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf",
  "--ple-gguf", "/ABS/PATH/TO/DATA_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
  "--expert-profile", "/ABS/PATH/TO/DATA_DIR/expert-profile-40x256.bin",
  "--expert-cache", "auto",
  "--prefill", "auto",
  "--max-context", "131072",
  "--kv", "int8",
  "--vram-reserve-mib", "768",
  "--conversation-cache-mib", "4096",
  "--conversation-cache-slots", "4",
  "--conversation-cache-min-free-mib", "3072",
  "--draft", "dflash2",
  "--draft-model", "/ABS/PATH/TO/DATA_DIR/dflash2-qwen4-q8.pack",
  "--draft-tap", "block-input",
  "--draft-fallback", "none",
  "--spec", "6",
  "--draft-cap", "6",
  "--spec-min-p", "0",
  "--draft-conf", "0.2",
  "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin"
 ],
 "cwd": "/ABS/PATH/TO/Carnelian",
 "tokenizer": "/ABS/PATH/TO/DATA_DIR/pack-ud-iq4xs/tokenizer",
 "model_name": "qwen4-35b-a3b-ud-iq4_xs",
 "log": "/ABS/PATH/TO/DATA_DIR/carnelian-engine.log",
 "lib_dirs": [],
 "port": 8080,
 "backend": "hip",
 "env": {
  "HIP_VISIBLE_DEVICES": "0",
  "ROCR_VISIBLE_DEVICES": "0",
  "STRATA_HIPBLASLT_TUNING": "/ABS/PATH/TO/Carnelian/terminal/tools/hip/gfx1100-hipblaslt-100500.txt"
 },
 "gpu": 0,
 "gpus_asked": true,
 "host": "127.0.0.1",
 "effort_position": "end",
 "drafting": "dflash2",
 "dflash2": {
  "pack": "/ABS/PATH/TO/DATA_DIR/dflash2-qwen4-q8.pack",
  "family": "qwen4",
  "tap": "block-input"
 },
 "user_args": [
  "--spec", "6",
  "--draft-conf", "0.2",
  "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin"
 ]
}
```

### Optional Config Variations
- **Opt-in Loop Transformer (`--loop on`, off by default):** Add `"--loop-adapter", "/ABS/PATH/TO/DATA_DIR/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal"` to `"args"`, lower `"--vram-reserve-mib"` from `"768"` to `"512"` (keeps all `10,240/10,240` experts VRAM-resident alongside Loop + DFlash2), and add top-level `"loop_direct_t1": true` so `effort=off` requests bypass to `T=1` at `296 tok/s`.
- **MTP instead of DFlash2:** Omit `"drafting"`, `"dflash2"`, `"user_args"`, and `--draft*` flags; add `"--spec", "5", "--spec-min-p", "0.5", "--mtp", "/ABS/PATH/TO/DATA_DIR/mtp-rt-iq4nl", "--mtp-draft-vocab", "/ABS/PATH/TO/Carnelian/terminal/data/draft_vocab_en.bin", "--mtp-q4", "all"` to `"args"` and `"STRATA_SPEC_CUM": "0.5"` to `"env"`.

---

## 6. Start the Server

### Localhost (default)

```bash
cd "$CARNELIAN_DIR/terminal"
"$CARNELIAN_DIR/.venv/bin/python" serve/server.py \
  --engine strata \
  --config "$DATA_DIR/carnelian-qwen4-df2.json" \
  --host 127.0.0.1 --port 8080
```

### LAN Access (only when the user requests it — always with an API key)

```bash
KEYFILE="$HOME/.config/strata/api_key"
if [ ! -s "$KEYFILE" ]; then
  mkdir -p "$(dirname "$KEYFILE")"
  (umask 077 && "$CARNELIAN_DIR/.venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(32))' > "$KEYFILE")
fi
export STRATA_API_KEY="$(tr -d '\r\n' < "$KEYFILE")"

cd "$CARNELIAN_DIR/terminal"
"$CARNELIAN_DIR/.venv/bin/python" serve/server.py \
  --engine strata \
  --config "$DATA_DIR/carnelian-qwen4-df2.json" \
  --host 0.0.0.0 --port 8080
```

*(Never print `STRATA_API_KEY` into logs; tell the user they can read it locally via `cat ~/.config/strata/api_key`.)*

---

## 7. Verify the Live Service

```bash
# 1. Health check (confirm loaded=true, family="qwen4", max_context=131072)
curl -fsS http://127.0.0.1:8080/health

# 2. Live completion smoke test (add -H "Authorization: Bearer $STRATA_API_KEY" on LAN)
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","messages":[{"role":"user","content":"What is 17 * 23? Reply in one sentence."}],"max_tokens":128,"reasoning_effort":"low"}'

# 3. Verify 100% resident experts & DFlash2 active in the engine log
grep -E "expert cache 10240|strata dflash2:|drafts accepted" "$DATA_DIR/carnelian-engine.log"
```

Expected log confirmation:
- `expert cache 10240 slots, 16.25 GiB of VRAM`
- `strata dflash2: 40525-token draft head (64.9 MiB), drafter 604 MiB of VRAM (Q8_0 weights)`
- `drafts accepted` > 0 and decode throughput ~`210–380+ tok/s`.

---

## Agent Guardrails (RX 7900 XTX / ROCm)

- **Do not** set `STRATA_FUSE_HEAD_GR=1` (breaks output quality on `gfx1100`, PPL ~15).
- **Do not** set `STRATA_COPY_HIP_PRIO=1` (can hang the engine on `gfx1100`).
- **Do not** omit `"drafting": "dflash2"` / `"dflash2": {...}` / `"user_args": [...]` when using `server.py` with DFlash2, or DFlash2 flags will be silently stripped.
- **Do** use `--vram-reserve-mib 512` when combining Loop Transformer (`--loop-adapter`) + DFlash2/MTP so all `10,240/10,240` experts stay GPU-resident.
- **Note on upstream Qwen3.8-Flash-Next (125B):** For the 125B model instead of Qwen4-35B-A3B, see [README.md](../README.md#install) and [docs/RX7900XTX.md](RX7900XTX.md) (and [docs/AI_SETUP.md](AI_SETUP.md) for upstream's prebuilt-binary Terminal flow).
