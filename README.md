<h1 align="center">Carnelian</h1>

<p align="center"><b>High-speed AMD RX 7900 XTX fork of <a href="https://github.com/Niko1221/Strata">Strata</a> (synced to v0.2.28): output
bit-identical to upstream by default, Qwen4-35B-A3B + DFlash2 + optional Loop Transformer, and smaller, faster EXL3 experts</b><br>
RX 7900 XTX (gfx1100) · Linux · ROCm · free and open source</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-v0.2.28-benchmarks.svg" alt="Carnelian RX 7900 XTX v0.2.28 + Qwen4-35B-A3B, DFlash2 and Optional Loop Transformer Benchmark Dashboard" width="100%" />
</p>

[Strata](https://github.com/Niko1221/Strata) runs **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**,
a 125-billion-parameter model, on one gaming PC. This fork tunes it for the RX 7900 XTX. Every speedup keeps the output
**bit-identical** to upstream (the same log-probabilities and the same token at every position, so the same perplexity): faster, with nothing traded
for quality. The exceptions are opt-in: a parity build, described under [Install](#install), and the
[EXL3 experts](#exl3-experts-smaller-faster-similar-quality), a smaller quantization of the model's experts.

Upstream Strata **v0.2.27** (`f73230db`, out-of-the-box `gfx1100` defaults) against this fork synced to v0.2.27, same PC, same day (5 December 2026), 3 alternating rounds, medians (RX 7900 XTX 24 GB, Ryzen 7 9800X3D, 62.4 GiB RAM, Linux, ROCm 10.2, Qwen3.8-Flash-Next):

| | Upstream v0.2.27 (IQ3_S) | Synced Fork (IQ3_S) | vs Upstream | Synced Fork (EXL3 2.68) | EXL3 vs Upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writes answers (short chat) | 89.6 tokens/s | **111.3 tokens/s** | **+24.2%** | **114.5 tokens/s** | **+27.8%** |
| First token (short chat) | 0.40 s | **0.29 s** | **-27.5%** | 0.46 s | +15.0% |
| Reads a 4K prompt | 1,844.5 tokens/s | **2,174.8 tokens/s** | **+17.9%** | 1,815.2 tokens/s | -1.6% |
| Reads a 16K prompt | 3,421.5 tokens/s | **3,572.7 tokens/s** | **+4.4%** | 2,649.4 tokens/s | -22.6% |
| Reads a 32K prompt | 3,754.3 tokens/s | 3,703.0 tokens/s | -1.4% | 2,871.7 tokens/s | -23.5% |
| Agent turn, first token | 1.70 s | **1.44 s** | **-15.3%** | 2.07 s | +21.8% |
| Agent session, writes answers | 100.2 tokens/s | **112.2 tokens/s** | **+12.0%** | **113.7 tokens/s** | **+13.5%** |

Upstream v0.2.27 now turns on its discrete RDNA3 WMMA/FP16 prompt & fast-decode switches by default (`STRATA_GFX11_WMMA_DEFAULTS`, `STRATA_HC_Q8`, `STRATA_PREFILL_CPU_SHARE`), more than doubling 16K/32K IQ3_S prompt reading speed over v0.2.4.1. Layering this fork's RX 7900 XTX decode, drafting, KV-streaming, and PCIe switches on top of v0.2.27 adds another **+24.2%** short-chat decode, **-27.5%** short-chat TTFT, **+17.9%** 4K prefill, **-15.3%** agent TTFT, and **+12.0%** agent decode on IQ3_S (every round of the fork beat every round of upstream in 6 of 7 rows). EXL3 2.68 gives the fastest decode (**114.5** / **113.7** tokens/s) with 10.8 GB less RAM (adding `STRATA_PREFILL_RING=512` raises EXL3 4K/16K/32K prompt reading to ~2,200 / 2,880 / 3,025 tokens/s by enabling direct ring grouping). For strict bit-exact mode matching rocBLAS/non-WMMA arithmetic, set `STRATA_GFX11_WMMA_DEFAULTS=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0` with `STRATA_PF_GU_EXACT=1` and `STRATA_PF_PIECE=8192`.
Report: [docs/bench-results/2026-12-05-...-0.2.27](docs/bench-results/2026-12-05-community-rx-7900-xtx-gfx1100-0.2.27/).

**Qwen4-35B-A3B (`q4_lite`, UD-IQ4_XS, 100% VRAM resident, synced to upstream v0.2.28 / engine `0.1.75.0`)** — upstream v0.2.27 `q4_lite` HIP vs this fork (`-DSTRATA_GEOMETRY=q4_lite`, stock 327 W TDP; PPL `3.1395 -> 3.1399` `+0.012%` across 1,536 tokens, 12/12 top-1 match, 64K needle PASS/PASS; details in [docs/RX7900XTX.md](docs/RX7900XTX.md#qwen4-35b-a3b-q4_lite-ud-iq4_xs-on-rx-7900-xtx-5-december-2026)):

| | Upstream (`--spec 2`) | Fork + IQ4_NL MTP (`v0.2.28`, `--spec 5`) | Fork + **DFlash2 Q8** (`v0.2.28`, `block-input`) | Fork + **Loop (T=2)** Plain | Fork + **Loop (T=2) + MTP** | Fork + **Loop (T=2) + DFlash2 Q8** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Writes answers (short chat, sampled) | 127.4 tok/s | **214.8 tok/s** (peak 292.3) | 210.3 tok/s (peak **416.5–435.0**) | 90.4 tok/s (peak 94.5) | **139.8 tok/s** (peak 191.1) | **139.0 tok/s** (peak **267.5**) |
| Fixed 6-prompt greedy panel (median) | — | 241.8 tok/s (`<think>` 255.3) | **270.7 tok/s** (`<think>` **310.9**) | 91.1 tok/s (`<think>` 99.1) | **156.3 tok/s** (`<think>` 161.5) | **163.8 tok/s** (`<think>` **214.4**) |
| Per-request `loop_passes=1` bypass | — | — | — | 148.5 tok/s | **249.0 tok/s** | **296.1 tok/s** |
| First token (short chat) | 0.24 s | **0.12 s** (-50%) | **0.12 s** (-50%) | 0.23 s | 0.20 s | **0.17 s** |
| Reads 4K / 16K / 32K prompt | 2.77K / 4.00K / 4.29K | **6.02K / 6.38K / 6.30K** | **5.93K / 6.39K / 6.35K** (64K **6.46K**) | 3.48K / 3.66K / 3.62K | 3.50K / 3.63K / 3.59K | 3.43K / 3.64K / 3.61K (64K **3.67K**) |
| Agent session, decode (TTFT) | 118.9 tok/s (1.59 s) | **220.6 tok/s** (**0.53 s**) | 209.5–217.7 tok/s (0.54–0.55 s) | 90.9 tok/s (0.91 s) | 140.2 tok/s (0.91 s) | **142.3 tok/s** (0.92 s) |
| Free VRAM (100% experts resident) | — | 1,660 MiB | **1,672 MiB** (Q4: **2,006 MiB**) | 1,586 MiB | 832 MiB | 822 MiB (Q4: **1,146 MiB**) |

- **DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`):** runs at **270.7 tok/s** median on our 6-prompt greedy panel (`+12.0%` over Sybil MTP, `310.9 tok/s` on `<think>` reasoning), **333–353 tok/s** decode at 64K context (needle PASS/PASS), and **416–435 tok/s** bursts on structured code/chat generation.
- **Optional Loop Transformer (`--loop on` / `--loop-adapter Qwen4-35B-A3B-Loop.safetensors`, off by default, `T=2` / 56 effective layers):** upstream v0.2.28 disables Loop on AMD HIP GGUF (`("gguf", "hip"): False`) and turns drafting off when Loop is enabled. This fork enables `("gguf", "hip"): True` as an **opt-in flag** (`DEFAULT_LOOP = False`), keeps `STRATA_SIDE_MIXER=2` active for `dual_coda` LoRAs (`+6.9%` bit-exact), keeps HIP graph capture zero-alloc up to `n<=16`, and pairs `T=2` Loop with **MTP** (`156.3 tok/s`, **+71.6%** over plain Loop) or **DFlash2** (**163.8 tok/s** direct, **214.4 tok/s** `<think>` median, **267.5 tok/s** peak, **225.7 tok/s** at 64K needle PASS/PASS — **2.2×** faster than plain Loop). Use `--vram-reserve-mib 512` to keep all 10,240/10,240 experts resident (`1,146 MiB` free with DFlash2 Q4, `822 MiB` with Q8); per-request `loop_passes=1` (or `"loop_direct_t1": true`) switches instantaneously to bit-exact stock single-pass decode (**296.1 tok/s** with DFlash2) with zero reload.
- **Measured Loop quality eval (30 hard math/logic/executed-code problems + 36 sampled trials, [docs/RX7900XTX.md](docs/RX7900XTX.md#loop-transformer-quality--thinking-efficiency-evaluation)):** Loop improves `<think>` PPL by **-0.78%** (neutral `+0.11%` on plain unprompted text) and lifts **`effort=low`** accuracy (**22/30 vs 21/30** greedy; **24/36 = 66.7% vs 22/36 = 61.1%** `+5.6 pp` 3-seed sampled `pass@1`) while using **-22.4% fewer math thinking tokens** (`1,453` vs `1,873`). At **`effort=high`**, Stock (`T=1`) already matches/beats Loop (`23/30` in `243s` vs `21/30` in `380s`, though Loop won coding `6/10` vs `5/10`). Keep Loop **off by default** (Stock + DFlash2 at `effort=high` gives the best quality-per-second) and opt in with `--loop on` / `--loop-adapter` when you want shorter `effort=low` chains of thought.

<details>
<summary><b>Earlier v0.2.4.1 comparison (24-25 October 2026, strict non-WMMA baseline)</b></summary>

Upstream Strata v0.2.4.1 against this fork (merged with v0.2.4.1), same PC, same day, alternating rounds, medians of 3
(RX 7900 XTX 24 GB, Ryzen 7 9800X3D, 62 GiB RAM, Linux, ROCm 10.2, IQ3_S):

| | Upstream v0.2.4.1 | RX 7900 XTX edition | |
| --- | ---: | ---: | ---: |
| Writes answers (short chat) | 82.6 tokens/s | 97.5 tokens/s | **+18%** |
| First token (short chat) | 1.20 s | 0.84 s | **-30%** |
| Reads a 4K prompt | 1,021 tokens/s | 1,365 tokens/s | **+34%** |
| Reads a 16K prompt | 1,341 tokens/s | 1,868 tokens/s | **+39%** |
| Reads a 32K prompt | 1,359 tokens/s | 1,928 tokens/s | **+42%** |
| Agent turn, first token | 3.98 s | 2.99 s | **-25%** |
| Agent session, writes answers | 90.3 tokens/s | 95.3 tokens/s | +5.5% |

Report: [docs/bench-results/2026-10-24-...-0.2.4](docs/bench-results/2026-10-24-community-rx-7900-xtx-gfx1100-0.2.4/)
(earlier 0.1.44.1 comparison:
[2026-10-14-...-0.1.44-cum](docs/bench-results/2026-10-14-community-rx-7900-xtx-gfx1100-0.1.44-cum/),
three extra exact switches `89ef4423`:
[2026-10-24-...-speed](docs/bench-results/2026-10-24-community-rx-7900-xtx-gfx1100-speed/),
and EXL3 2.68 vs v0.2.4.1:
[2026-10-25-...-exl3](docs/bench-results/2026-10-25-community-rx-7900-xtx-gfx1100-exl3/)).

</details>

Decode is also deterministic: the same question gives the same answer whatever the drafter does (and, with an opt-in
build, whatever the expert placement).

<details>
<summary><b>Read more:</b> how it works</summary>

Faster decode kernels (first opened as [PR #2231](https://github.com/Niko1221/Strata/pull/2231)), and the prompt's expert
products computed in exactly rocBLAS's summation order, but grouped and on a Tensile-generated kernel for this card
(`STRATA_PF_GU_EXACT=1`), about 2x faster for that step. With `STRATA_IQ_MT_MIN=1` decode is also **deterministic**:
every token equals one-token-at-a-time decoding whatever the drafter guesses (for a given expert placement), so faster draft policies (prompt lookup
for code rewrites, +8%) change only the speed. An opt-in build (`-DSTRATA_SWIGLU_SEXP` + `STRATA_CPU_PARITY=1`) makes
the CPU's expert rows bit-identical to the GPU's, so the output no longer depends on expert placement either; that
shifts the output once (perplexity 4.425 -> 4.469) and lets `--kv-resident 32768` free VRAM for agent sessions with
identical output (+8% agent decode). `STRATA_SPEC_CUM=0.5` keeps drafts while the whole chain is likely to hold
(+6.4% short chat, +2.1% agent decode, same output). Details, flags and how it was checked:
**[docs/RX7900XTX.md](docs/RX7900XTX.md)**.

</details>

## What you need

| | |
| --- | --- |
| **Graphics card** | AMD Radeon **RX 7900 XTX** (gfx1100, 24 GB). Other cards: use [upstream Strata](https://github.com/Niko1221/Strata). |
| **RAM** | 64 GB for the IQ3_S model measured here (it was tested with 62 GiB usable). The EXL3 experts take about 11 GB less. |
| **Processor** | Any x86-64 with AVX2. The optional placement parity build (below) and the EXL3 experts need **AVX-512** (Zen 4 / Zen 5). |
| **System** | Linux with ROCm. Measured with ROCm 10.2 (TheRock nightly 10.2.0a20260930). |
| **Disk** | About 80 GB free, on an SSD. The EXL3 experts need 40 GB more, and 47 GB for the download while packing. |

## Quick setup with an AI agent

Using Claude Code, Codex, Antigravity, Cursor, or OpenCode on a Linux RX 7900 XTX machine? Paste this prompt and your agent will clone Carnelian, build the `gfx1100` engine, download and pack Qwen4-35B-A3B (`UD-IQ4_XS`) + DFlash2 Q8, write the config, and verify the running server:

```text
Clone https://github.com/android-imdad/Carnelian.git and follow docs/AGENT_SETUP.md to build Carnelian for my RX 7900 XTX, download and prepare Qwen4-35B-A3B (UD-IQ4_XS) with DFlash2 Q8, and start + verify the server on port 8080.
```

Optional add-ons you can append to the prompt:
- *"Also download the optional Loop Transformer (`Qwen4-35B-A3B-Loop.safetensors`) and create a second config with it enabled (`loop_direct_t1: true`)."*
- *"Use MTP (`blk.40` IQ4_NL) instead of DFlash2."*
- *"Serve on my LAN (`0.0.0.0:8080`) with an API key in `~/.config/strata/api_key`."*

Full step-by-step agent runbook (all Hugging Face URLs, packing commands, JSON config templates, and RX 7900 XTX guardrails): **[docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)**.

## Install

**1. Model and config.** Clone this repository and run upstream's installer, which downloads the model and writes a
`strata-<model>.json` config:

```bash
git clone https://github.com/android-imdad/Carnelian.git
cd Carnelian
./setup.sh
```

The installer may set up upstream's engine; the next step replaces it.

**2. Build this fork's engine** for gfx1100:

```bash
# Qwen3.8-Flash-Next (default geometry)
cmake -S engine -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
      "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-hip --target strata

# Qwen4-35B-A3B (q4_lite geometry — compiles STRATA_WITH_LOOP and DFlash2 support automatically)
cmake -S engine -B build-q4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
      "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata
```

**Optional Loop Transformer (`--loop on`, off by default):** To opt in to the 2-step Loop Transformer (`Qwen4-35B-A3B-Loop.safetensors`, 147 MB from `strata-engine/Qwen4-35B-A3B-Strata`) on Qwen4-35B-A3B, use `strata launch --loop on` (enabled for AMD HIP GGUF in this fork, off by default) or add to `args`:

```json
"--loop-adapter", "/path/to/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal", "--vram-reserve-mib", "512"
```

Add `"loop_direct_t1": true` in your run config to bypass to bit-exact single-pass decode (`loop_passes=1`) automatically when thinking is off, and keep `--mtp ...` or `--draft dflash2 ...` to run 2-step looped inference at **156–214+ tok/s** (up to **267.5 tok/s** peak).

For the placement parity build, add `-DSTRATA_SWIGLU_SEXP` to `CMAKE_HIP_FLAGS` and use another build directory (for
example `build-sexp`). It shifts the output once against the other builds (perplexity 4.425 -> 4.469), so
keep both if you want to compare.

**3. Point the config at it.** In `strata-<model>.json`, set `"exe"` to the engine you built
(`build-hip/strata` or `build-sexp/strata`) and add the settings below. `./setup.sh --setup` and `./update.sh` can
write upstream's engine back into the config, so check `"exe"` after running them.

## Settings

Add to `env`:

```json
"STRATA_WAIT_FUSE": "1", "STRATA_MMVQ_IL_PLAIN": "1", "STRATA_COMBINE_HITS": "1", "STRATA_ROUTE_PUB": "1",
"STRATA_WAIT_COMBINE": "1", "STRATA_PF_LEAN_ISSUE": "1", "STRATA_PF_COPY2": "1", "STRATA_IO_THREADS": "64",
"STRATA_IQ_MT_MIN": "1", "STRATA_SPEC_CUM": "0.5", "STRATA_PCIE_USAGE": "1", "STRATA_PCIE_KEEP": "96",
"STRATA_GFX11_CHUNK": "1"
```

Do **not** set `STRATA_SH_STREAM=1` or `STRATA_DF_BRANCH=1` on v0.2.27 (they can hang the 1-token window warm-up on Linux/ROCm). With the EXL3 2.68 pack, also add `"STRATA_PREFILL_RING": "512"` so its fused prompt kernels use direct ring grouping (`px_direct`). For strict bit-exact non-WMMA mode (matching rocBLAS), add `"STRATA_GFX11_WMMA_DEFAULTS": "0", "STRATA_HC_Q8": "0", "STRATA_PREFILL_CPU_SHARE": "0", "STRATA_PF_GU_EXACT": "1", "STRATA_PF_PIECE": "8192", "STRATA_PF_DOWN_STREAMS": "4"`.

and to `args`, for deterministic decode with faster drafting:

```json
"--spec", "6", "--spec-min-p", "0.5", "--lookup-chain", "3"
```

With the parity build, also add `"STRATA_CPU_PARITY": "1"` to `env` and `"--kv-resident", "32768"` to `args`
(+8% decode in agent sessions).

Faster drafting with the same output: add `"STRATA_SPEC_CUM": "0.5"` to `env`. Drafts are kept while the chance that
the whole chain of drafts holds stays at 0.5 or more, instead of judging each draft on its own: short chat **+6.4%**,
agent sessions **+2.1%** writing answers (official benchmark, 3 alternating rounds, every round faster).

Optional, from upstream 0.1.44: `"STRATA_MTP_HIP_PRIO": "1"` gives the drafter its own GPU queue (agent decode +3% in one
benchmark, short chat within noise - inside the run-to-run spread, so not a proven gain; the output does not change). Do not set `STRATA_COPY_HIP_PRIO=1` on this card: it
hangs the engine.

Faster long prompts with the same output: add `"STRATA_PF_PIECE": "8192"` to `env` and change `"--prefill", "auto"` to
`"--prefill", "auto:32768"` in `args`. Prompts are read in 32K chunks but computed exactly as 8K chunks, so the output
and the conversation checkpoints are bit-identical: a fresh 32K prompt +13-16%, long documents +10-12%.

Newest, same output (engine `89ef4423`; KL 0.0000 and the same tokens): add
`"STRATA_PF_DOWN_STREAMS": "4", "STRATA_PCIE_USAGE": "1", "STRATA_PCIE_KEEP": "96"` to `env`. The first spreads the
prompt's expert down products over 4 GPU streams (prompts +2-3%). The other two send the experts the adaptive VRAM tier
is about to swap in over PCIe in the window before and keep them in a 96-blob ring (about 130 MB of VRAM), so most
swaps become a copy inside VRAM (decode +4.1% with the drafts held fixed). The CPU's IQ3_XXS expert rows are also
faster (+0.7%, on by default). Details: [docs/RX7900XTX.md, part 7](docs/RX7900XTX.md#7-faster-prompt-experts-and-adaptive-swaps-from-the-pcie-fetches).

The engine's log (`strata-<model>.log`) shows that they are on:

```
strata prefill: STRATA_PF_GU_EXACT: the experts' gate/up products from 2 tokens, 16 experts a launch (checked bit for bit against rocBLAS at 25 token counts); from 65 tokens on the Tensile kernel
strata generate: STRATA_CPU_PARITY: on (the CPU expert rows in the GPU's arithmetic, bit for bit)
```

If a check fails at start-up (another ROCm, another GPU), the feature turns itself off and the log says why. Every
switch, how each one was checked and its limits: **[docs/RX7900XTX.md](docs/RX7900XTX.md)**.

## EXL3 experts: smaller, faster, similar quality

An opt-in pack that swaps the model's **routed experts** (the 48 layers x 512 experts that hold most of its weights)
from the GSQ-RCO IQ3_S GGUF for turboderp's [EXL3](https://github.com/turboderp-org/exllamav3) quant of the same model
at 2.68 bits a weight ([`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3),
revision `2.68bpw_h6_ng8`). Everything else (attention, the shared expert, the router, the n-gram table, the drafter)
still comes from the IQ3_S GGUF, so the comparisons below measure the experts alone. The engine computes EXL3 experts
with its own kernels on the GPU and the CPU, bit for bit the same on both
([docs/RX7900XTX.md, part 8](docs/RX7900XTX.md#8-exl3-experts-the-routed-experts-in-exllamav3s-format-opt-in-pack)).
The output differs from IQ3_S's, since the weights do.

**Sizes**

| Routed experts | IQ3_S | EXL3 2.68 |
| --- | ---: | ---: |
| Size of all 24,576 experts (each one 22% smaller in RAM and VRAM too) | 50.3 GB | **39.5 GB** (-22%) |
| Bits a weight (scales included) | 3.33 | 2.61 |
| Experts that fit in the VRAM cache (24 GB card, same settings) | 8,796 | 11,150 |

The IQ3_S GGUF stays on disk for the rest of the model (54.8 GB + 28.8 GB, IQ3_S experts included), so the pack
adds 39.5 GB of disk.

**Quality: perplexity (lower is better)**

| | Chat (turboderp's trace, 45,588 tokens) | Code and docs after long prompts (2,557 tokens) |
| --- | ---: | ---: |
| The uncompressed model (BF16, turboderp's chart) | 1.3847 | - |
| Upstream v0.2.4.1, IQ3_S experts (the reference) | 1.4187 | 4.4438 |
| This fork, **EXL3 2.68 experts** | 1.4218: 0.22% worse (95% CI 0.02% .. 0.42%) | 4.2122: **5.2% better** (95% CI 2.6% .. 7.8%) |
| exllamav3 2.68, its own engine (for reference) | 1.4166 | 4.2176 |
| exllamav3 3.18, its own engine (for reference) | 1.4026 | 4.2213 |

On chat EXL3 is 0.22% worse than upstream's IQ3_S, a small difference just outside the noise; on long code and
documentation it is 5.2% better, at 22% less memory. The percentages and their 95% confidence intervals compare EXL3 with upstream's IQ3_S token by token
on the same text (this fork's own IQ3_S scores the same as upstream's within noise: 4.4465 and 1.4191). The
exllamav3 rows use exllamav3's own weights for the rest of the model too (attention at 6-7 bits, an 8-bit n-gram
table), so they are a reference point, not a like-for-like comparison.

> **What perplexity means:** how well the model predicts real text - roughly, how many equally likely tokens it is
> choosing between at each step. Lower is better and 1.0 would be perfect. Compressing the model raises it a little, so
> the smaller the gap to the uncompressed model, the less quality was lost. Compare rows within a column (the two
> texts differ in difficulty), and treat differences inside the confidence interval as noise. More:
> **[docs/PERPLEXITY.md](docs/PERPLEXITY.md)**.

**Speed:** the table at the top. Against upstream, writing answers is +14-32%, reading prompts +63-76%, and first
tokens arrive 56-66% sooner; against this fork's own IQ3_S, +9-12%, +13-30% and 41-53% sooner. Most of the prompt
gain comes from decoding the EXL3 experts inside the matrix kernels instead of first expanding each expert to 16-bit
weights.

**Set it up**

```bash
# 1. The EXL3 quant (46.6 GB; Strata does not use its n-gram table, so skip it)
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 2.68bpw_h6_ng8 --exclude ngram_embedding.safetensors \
    --local-dir models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8
# 2. A pack with its experts, linking everything else from your IQ3_S pack (the directory your config's --pack
#    points at; needs numpy; --check re-reads every part)
python tools/exl3_pack.py --exl3 models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8 --base <your IQ3_S pack> \
    --out <new pack> --check
```

3. Use the parity build (`build-sexp`, see [Install](#install)) with `"STRATA_CPU_PARITY": "1"`, and in `args` point
   `--pack` at the new pack. Keep `--native` and `--ple-gguf` on the IQ3_S GGUF. The log then says
   `native pack: <new pack> experts (largest blob 1.86 MB)`. The download can be deleted after packing.

Limits: the fast GPU paths are built for this model's shapes and for 2.5- and 3-bit layers (other EXL3 quants fall
back to slower kernels); the CPU path needs AVX-512; the 3.18-bit quant (1.2% lower perplexity in exllamav3, more
memory) is not packed or measured in Strata yet. Measured on one PC like everything here.

## More speed, if you accept a small change in output

The settings above are all exact. The switches below change the output slightly, so it is no longer bit-identical to
upstream. Each was turned on alone against the exact setup (parity build, `--kv-resident 32768`, the expert cache
pinned at 8,600 slots): perplexity over 2,557 positions of code and docs after 16K, 16K and 64K prompts (lower is
better; the exact setup scores **4.447**), and prompt reading speed from the same runs (one run each, so about +/-3%).
For scale: before the parity build, shifting only 200 expert slots moved perplexity between 4.419 and 4.461.

| Switch | Perplexity | Same top token | 16K prompt read | 48K prompt read |
| --- | ---: | ---: | ---: | ---: |
| exact (the settings above) | 4.447 | 100% | - | - |
| `--prefill auto:32768` (`args`): 32K prompt chunks instead of 8K (with `STRATA_PF_PIECE=8192`: 4.447, exact, about half the gain) | 4.469 | 96.2% | **+13%** | **+21%** |
| `STRATA_HIP_WMMA=1` + `STRATA_SELECT_WMMA=1` + `STRATA_PA_FAST=1` (`env`): prompt attention on the matrix cores | 4.492 | 95.9% | **+11%** | **+16%** |
| `STRATA_HC_UPMIX=1` + `STRATA_PF_SWITCH_MIN_T=4096` (`env`) | 4.501 | 94.7% | +2% | -1% |
| `STRATA_PF_GEMM=1` + `STRATA_PF_SWITCH_MIN_T=4096` (`env`) | 4.508 | 94.2% | **-21%** | **-21%** |

- **`--prefill auto:32768`** is the best trade: the smallest change in perplexity and the largest gain on long prompts.
  Prompt attention on the matrix cores (WMMA) is next. Both speed up reading prompts only; writing answers is unchanged.
- **Do not use `STRATA_PF_GEMM`** on this fork: it takes the experts' products off rocBLAS, which turns
  `STRATA_PF_GU_EXACT` off (the log says so), and the prompt path ends up 21% slower. All the switches together
  (perplexity 4.502) were slower than `--prefill auto:32768` alone for the same reason.
- **No effect here:** `STRATA_HC_Q8` converts nothing on this build (the log reports 0.00 GiB), and `STRATA_PF_FUSED`
  changed neither the output nor the speed. `STRATA_PREFILL_CPU_SHARE=auto` acts only on short prompt chunks (agent
  tool results), which this test does not read, so it is not measured here.

Each switch is a single `env` or `args` entry; remove it to go back to exact output.

Never set `STRATA_FUSE_HEAD_GR=1`. On this card it breaks the model (perplexity 15).

## Run and measure

Start it with `./setup.sh` as usual. The app opens at `http://127.0.0.1:8080`, and apps and coding agents connect to
`http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic). Everything about using it is the same as upstream:
[upstream README](https://github.com/Niko1221/Strata#using-it), [docs/INSTALL.md](docs/INSTALL.md),
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

To measure your own card, run `./bench.sh` (5-10 minutes: chat, 4K / 16K prompts and an agent-style session). The
numbers above come from this benchmark.

Problems with Carnelian's changes: open an [issue here](https://github.com/android-imdad/Carnelian/issues). For
everything else, see [upstream's issues](https://github.com/Niko1221/Strata/issues).

## Why a fork and not merged upstream

- **The fastest part is specific to this card.** The prompt speedup comes from a Tensile-generated gfx1100 assembly
  kernel, tuned and checked on one RX 7900 XTX with one ROCm build. On other GPUs it stays off, and its fallback
  kernels were checked only here. It is bit-exact because it copies the summation order inside rocBLAS's fallback
  kernels, and nothing guarantees that order: a ROCm update can change it (a check at start-up then turns the feature
  off). Upstream would carry a kernel that its maintainers cannot test or regenerate without this card and a patched
  Tensile setup.
- **Part of it changes the output on purpose.** CPU/GPU expert parity shifts the output once (perplexity 4.425 -> 4.469) for every build
  that uses it and needs AVX-512. Its CPU replica copies the GPU expert kernels' arithmetic exactly, so every future
  change to those kernels would have to be checked against it again. That cost belongs in an opt-in fork, not in
  every upstream change.
- **Upstream merges slowly compared with how much it receives.** On 2026-10-14 Strata had 525 open pull requests
  (the oldest from 2026-10-06) and 30 merged through GitHub in total, none in the past week, while 655 new ones were
  opened. Exact-speed work goes stale quickly while it waits, since every upstream kernel change needs the exactness checks
  again. A fork can ship it now and merge upstream on its own schedule. The decode kernels were opened as
  [PR #2231](https://github.com/Niko1221/Strata/pull/2231), later withdrawn; they live here instead.
- **It is measured on one PC.** Upstream serves NVIDIA and AMD cards on Windows and Linux. Everything here was tuned
  and checked on a single RX 7900 XTX under Linux and ROCm 10.2, and it should be judged as that.

This branch follows upstream and takes in its changes from time to time. Everything here is MIT licensed, like Strata,
so upstream or anyone else is welcome to take any part of it.

## Thanks

To **[Niko](https://github.com/Niko1221)** and **[Strata](https://github.com/Niko1221/Strata)**. Strata is what makes a
125-billion-parameter model usable on one gaming PC at all, and everything in this fork builds on it: the engine, the
expert packs, the multi-token drafting and the official benchmark used for every number here. Deterministic
decode is upstream's own `STRATA_IQ_MT_MIN` switch. Thanks also to Strata's contributors, to AMD's ROCm, rocBLAS
and Tensile, which generated the prompt kernel, and to **[turboderp](https://github.com/turboderp)** for
[exllamav3](https://github.com/turboderp-org/exllamav3), its EXL3 format and the EXL3 quant of this model that the
EXL3 experts use (and the chat trace and BF16 numbers they are measured against).

## Credits and license

Strata is by [Niko](https://github.com/Niko1221) and its contributors. The model is
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team, compressed by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI (Swift 1.5) and Unsloth; the
EXL3 experts are [turboderp's EXL3 quant](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) in
[exllamav3](https://github.com/turboderp-org/exllamav3)'s format (MIT).
Strata uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). All credits:
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#credits). Open source under the [MIT License](LICENSE); a few parts and
every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).
