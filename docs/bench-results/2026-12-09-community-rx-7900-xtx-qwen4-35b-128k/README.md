# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-08 and 2026-12-09 by @sonkyhaner. Qwen4-35B-A3B (UD-IQ4_XS) at 128K context
with DFlash2 drafting, on a Ryzen 7 5800X3D desktop. Speed only — no output-quality or correctness checks;
main limitation stated at the end.

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX, 24 GiB (24560 MiB visible to the suite). GPU PCIe link not measured
  (Gigabyte B450 AORUS ELITE board).
- CPU: AMD Ryzen 7 5800X3D, 8 cores / 16 threads, AVX-512 capable.
- RAM: 32 GiB DDR4 (31.3 GiB visible to the suite).
- Storage: Kingston NV3 1 TB NVMe (DRAM-less), PCIe 3.0 x4 (8 GT/s measured), holds the system and the
  model partition. Model load was not timed by the suite.
- OS: Linux 7.0.0-44-generic (x86_64), Kubuntu desktop.
- ROCm: 10.0.0-4 for the Dec 8 run; 10.2.0-2 for the Dec 9 run (upgraded 2026-12-08 23:41, engine
  restarted 23:46, same engine binary both evenings). In-kernel amdgpu driver; driver version not
  captured by the suite.
- Repo commit `5c573dd23` (branch `rx7900xtx`); engine 0.1.75.0; source build (HIP, CMake) of 2026-12-08
  18:40 from that commit plus two local CPU-side patches (see "Build and local patches").
- Background workloads: daily-desktop machine; a home-automation health check pings `/health` on the same
  port during the runs. No power limits changed (stock).

## Model and configuration

- Model: Qwen4-35B-A3B, local `UD-IQ4_XS` quantization (files pre-existing on the model partition; no
  upstream revision captured). GGUF files: `qwen4-35b-a3b-ud-iq4xs-trunk40.gguf` (native + native-dense),
  `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` (PLE).
- Vision encoder: not enabled (no vision flag on the launch line). Custom packs/profiles:
  `pack-ud-iq4xs`, `expert-profile-40x256.bin`.
- Context 131072; KV int8; conversation cache 4096 MiB, 4 slots (min-free 3072 MiB, min-tokens 1024);
  prefill auto; expert cache auto; no low-RAM mode.
- Drafting: DFlash2 Q8 (`dflash2-qwen4-q8.pack`), `--spec 6`, `--draft-conf 0.2`, block-input tap, no
  fallback; MTP draft vocab `draft_vocab_en.bin`; `--tail-role-token 8678`.
- Reasoning/thinking: off. Sampling: temperature 0 (hardcoded by the suite). Calibration: none beyond the
  expert profile. Experimental speed projection: none.

```text
<MODELS>/carnelian/build-q4-hip/strata --serve --pack <MODELS>/models/pack-ud-iq4xs \
  --native <MODELS>/models/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf \
  --native-dense-gguf <MODELS>/models/qwen4-35b-a3b-ud-iq4xs-trunk40.gguf \
  --ple-gguf <MODELS>/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --expert-profile <MODELS>/models/expert-profile-40x256.bin \
  --expert-cache auto --prefill auto \
  --max-context 131072 --kv int8 \
  --vram-reserve-mib 768 \
  --conversation-cache-mib 4096 --conversation-cache-slots 4 \
  --conversation-cache-min-free-mib 3072 \
  --spec 6 --draft dflash2 \
  --draft-model <MODELS>/models/dflash2-qwen4-q8.pack \
  --draft-fallback none \
  --mtp-draft-vocab <MODELS>/carnelian/terminal/data/draft_vocab_en.bin \
  --draft-conf 0.2 --draft-tap block-input \
  --conversation-cache-min-tokens 1024 \
  --tail-role-token 8678
```

Single GPU, port 8080, 1 slot; server pre-loaded before each run set (`started_server: false` in the JSON).
Paths sanitized; no credentials in the launch line.

## Build and local patches

Two uncommitted CPU-side patches were present in the source tree the engine binary was built from (the
working tree and the build tree hold byte-identical copies of both files):

1. `engine/src/kernels/cpu/replica_avx512.cpp` — the index table becomes `constexpr` (constant-initialized,
   `.rodata`) instead of a namespace-scope AVX-512 dynamic initializer, which would SIGILL on CPUs without
   AVX-512 before the runtime dispatch could steer around it. Same bug class as PR #3, different fix. This
   machine has AVX-512, so the patch is inert here; it changes no hot-path code.
2. `engine/src/program/generate.cpp` — one-character fix to the `usage()` help text (`3%` → `3%%`, a
   printf-format escape). No runtime effect.

Neither patch touches GPU code, and neither changes behavior on this machine.

## Method

- Suite: `tools/strata_bench.py` from the repo (Dec 8: standard set; Dec 9: `--long`, adds the 32K phase).
  Command recorded in the JSON: `python tools/strata_bench.py --long`.
- Repetitions: 3 runs per phase (chat: 3 distinct prompts × 3 runs = 9 requests). Output caps: 100
  generated tokens for chat, 24 for the fill phases; agent turns generated 14–64 tokens (scenario-driven).
- Warm-up: none declared by the suite; the server was pre-loaded, so model load is outside all timings.
  The one low 4K outlier (2634.7 tok/s, run 0) is consistent with a cold first pass.
- Prompt reuse: fill phases send fresh prompts each run (`reused_tokens: 0`). The agent scenario reuses a
  growing conversation through the conversation cache: 70.7% of turn 2–6 prompt tokens served from cache
  (80.3% on the final turn), 5 tokens re-read per turn beyond the cache.
- Expert-cache state: `--expert-cache auto` (engine-managed); state not captured per run.
- Timing boundaries: TTFT = time to first token; decode tok/s and prompt tok/s are engine-reported
  (`prompt_tps_source`/`decode_tps_source: engine`); `total_s` covers the whole request.
- Memory: not measured per phase. The JSON records only the one-shot 24560 MiB total VRAM.
- Corpus: `repo_docs` (5 files, sha `7b2e5b522372`); agent scenario = 6 turns per session over that corpus.

## Results

`median (min–max)` over the recorded runs. Zero failed requests in every run of both evenings.

### 2026-12-09 baseline (`--long`, ROCm 10.2.0-2) — `results-2026-12-09.json`

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
|---|---:|---:|---:|---:|---|---|---|
| chat (3 prompts × 3 runs) | 54–62 | 0 | 100 | 3 | 442.9 (395.2–466.9) † | 179.1 (159.5–353.4) | 0.138 (0.129–0.167) |
| 4K fill | 4020 | 0 | 24 | 3 | 4904.8 (2634.7–5097.6) ‡ | 152.0 (147.1–154.1) | 0.83 (0.80–1.54) |
| 16K fill | 16058 | 0 | 24 | 3 | 5529.4 (4403.7–5531.9) | 165.9 (149.0–174.8) | 2.93 (2.92–3.67) |
| 32K fill | 32049 | 0 | 24 | 3 | 5466.2 (4392.0–5507.6) | 155.6 (143.1–156.8) | 5.90 (5.85–7.33) |
| agent (6 turns/session, final turn ~14.9K) | 546 first → 14868 last | 70.7% of turns 2–6 | 14–64 / turn | 3 sessions | 1068.7 first turn (1046.6–1075.9, 546 tok) † | 187.8 (157.3–213.2), turns 2–6 | 1.488 (0.928–2.126), turns 2–6; first turn 0.523 (0.519–0.533) |

† Small prompts (54–62 tokens chat; 546-token first agent turn): engine-measured, but not steady-state
prefill figures.
‡ One warm-up outlier of three runs; the other two are 4904.8 and 5097.6.

Draft acceptance (DFlash2, all requests): 1158 / 2526 = 45.8% (chat-only: 48.6%).

### 2026-12-08 reference run (standard set, ROCm 10.0.0-4) — `results-2026-12-08.json`

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median (range) | Decode tok/s median (range) | TTFT s median (range) |
|---|---:|---:|---:|---:|---|---|---|
| chat (3 prompts × 3 runs) | 54–62 | 0 | 100 | 3 | 455.3 (381.1–465.3) † | 174.6 (157.9–348.8) | 0.133 (0.128–0.173) |
| 4K fill | 4020 | 0 | 24 | 3 | 4399.2 (3972.3–4869.2) | 138.3 (132.5–150.8) | 0.93 (0.84–1.02) |
| 16K fill | 16058 | 0 | 24 | 3 | 5473.1 (4829.6–5473.6) | 167.9 (167.1–187.4) | 2.96 (2.96–3.35) |
| agent (6 turns/session, final turn ~14.9K) | 546 first → 14903 last | 70.7% of turns 2–6 | 14–64 / turn | 3 sessions | 1791.3–1962.6 first turn (546 tok) † | 175.2 (152.2–220.7), turns 2–6 | 0.696 (0.373–1.227), turns 2–6; first turn 0.291 (0.290–0.316) |

Cross-check: the two evenings agree within run-to-run spread on every shared metric (chat decode 174.6 vs
179.1, agent decode 175.2 vs 187.8, draft acceptance 46.0% vs 45.8%, cache hit ~70.7% both), across the
ROCm upgrade (10.0 → 10.2). No regression, no uplift attributable to the ROCm switch at this resolution.

## Correctness and limitations

- Speed only. No output-quality, needle, or correctness checks were run; thinking off, temperature 0.
- Model load not timed; no per-phase VRAM or power measurements.
- The two evenings ran on different ROCm versions (stated per table); the engine binary is the same.
- Chat and first-agent-turn prompt tok/s come from tiny prompts and overstate steady-state prefill; use
  the 4K/16K/32K fill rows for prefill.
- Single machine, no replication elsewhere; run-to-run spread is wide on decode (e.g. chat max 353.4).
- The suite hardcodes temperature 0 and the output caps above; prompts are the suite's fixed set.

## Files

- `results-2026-12-09.json` — baseline, `--long`, ROCm 10.2.0-2 (primary)
- `results-2026-12-08.json` — reference run, ROCm 10.0.0-4 (cross-check)

Both JSONs contain the full per-request records (including draft counts and the outlier cells quoted
above), the params block, and the machine block.