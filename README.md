<p align="center">
  <img src="docs/assets/carnelian-hero-v2026.12.15.svg" alt="Carnelian v2026.12.15 — AMD RX 7900 XTX (gfx1100) fork of Strata v0.2.43" width="100%" />
</p>

<details>
<summary><b>Qwen4-35B-A3B</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-qwen4-35b-gsqrco-iq3s-card.svg" alt="Qwen4-35B-A3B GSQ-RCO-IQ3_S on AMD RX 7900 XTX — DFlash2 Q8 peak decode, MTP think decode, 16K NH_IQD cold prefill, and B=16 concurrent batching card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-qwen4-35b-ud-iq4xs-card.svg" alt="Qwen4-35B-A3B UD-IQ4_XS on AMD RX 7900 XTX — DFlash2 Q8 peak and think decode, 16K cold prefill, and Loop T=2 transformer card" width="100%" />
</p>

</details>

<details>
<summary><b>NemoChonk-Nano-95B-A7B</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-nemochonk-abiray-iq3xxs-card.svg" alt="NemoChonk-Nano-95B-A7B Uncensored GSQ-RCO-IQ3_XXS on AMD RX 7900 XTX — Tree DMTP-5 decode, 16K prefill, and B=16 continuous batching card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-nemochonk-gsqrco-card.svg" alt="NemoChonk-Nano-95B-A7B GSQ-RCO-IQ3_S on AMD RX 7900 XTX — Tree DMTP-5 decode, 16K prefill, and B=16 continuous batching card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-nemochonk-ultra-card.svg" alt="NemoChonk-Nano-95B-A7B-Ultra on AMD RX 7900 XTX — DMTP-5 decode, 4K and 16K cold prefill, and bit-exact quality card" width="100%" />
</p>

</details>

<details>
<summary><b>Muse-Glimmer 1.5 30B</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-muse-glimmer-ora-3.1bpw-card.svg" alt="Muse-Glimmer 1.5 30B Ora-3.1bpw on AMD RX 7900 XTX — DFlash-2 peak and median decode, 4K and 16K cold prefill, and C=64 paged continuous batching card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-muse-glimmer-ud-q4kxl-card.svg" alt="Muse-Glimmer 1.5 30B UD-Q4_K_XL on AMD RX 7900 XTX — 0-ULP K2 WMMA DFlash-2 decode, 4K and 16K cold prefill, and VRAM card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-muse-glimmer-gsqrco-iq3s-card.svg" alt="Muse-Glimmer 1.5 30B GSQ-RCO-IQ3_S on AMD RX 7900 XTX — 0-ULP K2 WMMA DFlash-2 decode, NVFP4/FP16 prefill, and C=64 GPU batching card" width="100%" />
</p>

</details>

<details>
<summary><b>Qwen3.8-Flash-Next 125B</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-flash-next-exl3-card.svg" alt="Qwen3.8-Flash-Next 125B EXL3 2.68 on AMD RX 7900 XTX — DFlash2 Q4 peak and direct decode, 16K and 4K cold prefill, and VRAM expert tier card" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/rx7900xtx-flash-next-gsqrco-iq3s-card.svg" alt="Qwen3.8-Flash-Next 125B GSQ-RCO-IQ3_S on AMD RX 7900 XTX — DFlash2 Q4 and MTP decode, 16K cold prefill, and VRAM expert tier card" width="100%" />
</p>

</details>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#nemochonk-nano-95b-a7b-ultra">NemoChonk Ultra</a> ·
  <a href="#nemochonk-nano-95b-a7b-gsq-rco-iq3_s">NemoChonk GSQ-RCO</a> ·
  <a href="#nemochonk-nano-95b-a7b-uncensored-gsq-rco-iq3_xxs">Uncensored IQ3_XXS</a> ·
  <a href="#muse-glimmer-15-30b">Muse-Glimmer 30B</a> ·
  <a href="#where-the-time-goes">Bottlenecks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#recommended-settings">Settings</a> ·
  <a href="docs/RX7900XTX.md">Deep Dive</a> ·
  <a href="docs/PERFORMANCE_AUDIT.md">Perf Audit</a> ·
  <a href="docs/AGENT_SETUP.md">Agent Guide</a> ·
  <a href="docs/VERSIONING.md">Versioning</a>
</p>

> **Carnelian** (`2026.12.15`) tunes [Strata](https://github.com/Niko1221/Strata) (`v0.2.43` / engine `0.1.95`) specifically for a single **AMD Radeon RX 7900 XTX** (`gfx1100`, 24 GB) on Linux + ROCm — adding fused `IQ2/IQ3/IQ4_XS` WMMA prefill (`STRATA_NH_IQD`), smart Wave32 DPP `Q6_K` output-head dispatch (`STRATA_Q6_RDNA_WIDE`), Wave32 `IQ2/IQ3` DPP + non-temporal MoE decode (`STRATA_HIP_WAVE32_GFX1100` + `STRATA_IQ_NT`), `T=4..16` wide-batch Qwen4 decode + Wave32 INT8 WMMA dense kernels (**`755.0 tok/s`** at `B=16`, **`+56.8%`**), **DFlash2** speculative decoding (+ `gfx1100` Wave32 INT8 WMMA GEMM &amp; resident-card `DraftPolicy`), **Muse-Glimmer 1.5 30B** (`strata-glimmer` + Split-K / M1 / K2 WMMA + concurrent `aux_streams` DAGs + fused SwiGLU/GQA/Norm kernels at **`110.1 tok/s`** `Ora-3.1bpw` (`193.4` peak) / **`95.7 tok/s`** `Q4_K_XL` / **`83.1 tok/s`** `IQ3_S` + **`955.5–1,013.4 tok/s`** `C=64` paged continuous batching + `0/1,475` VGPR spills + chunked prefill yield + `NVFP4` KV WMMA prefill + `1.36s` load), **NemoChonk-Nano-95B-A7B** (`Ultra`, `GSQ-RCO-IQ3_S` &amp; `Uncensored GSQ-RCO-IQ3_XXS` via `strata-nemochonk` + **multi-branch Tree DMTP-5** greedy &amp; `TV=0` lossless sampled + **`--parallel 1..16` bit-exact continuous batching up to `436.4–455.2 tok/s`** + `gfx1100` IQ/BF16/wide-step kernels + `O(L log L)` Tekken BPE), **Hy4.1-Flash** (`strata-hy4` + `19.7×` Q8-KV Wave32 WMMA attention), **stackable PEFT &amp; GGUF LoRA adapters** (including 3D routed-expert `down_proj`), **opt-in Loop Transformer** (`T=2`), and **EXL3 2.68 bpw** expert packs (+ `55×` Zen 5 AVX-512 `K2=9..16`).

<details>
<summary><b>What's New in Carnelian 2026.12.15</b> — 193 tok/s Muse-Glimmer Ora-3.1bpw, 955–1,013 tok/s C=64 Batching &amp; 755 tok/s Qwen4 B=16</summary>

- **`2026.12.15` (28 Dec 2026) — `strata-glimmer` Solo (+9.1%) &amp; `C=1..64` Concurrency (+28–78%) Hill-Climb + Qwen4 `T=4..16` Wide-Batch WMMA (+49–59%):**
  - **`strata-glimmer` HIP Solo DFlash-15 &amp; `C=1..64` Concurrency Hill-Climb (`d9aee3267`; `glimmer_hip_engine.cu`, `glimmer_hip_kernels.cuh`, `glimmer_hip_quant.cu`, `glimmer_hip_wmma.cuh`, `0` VGPR spills across all `1,475` kernels):**
    - **Solo &amp; Prefill:** HIP-Graph-safe `aux_streams[3]` concurrent `Q || K || V || Gate` DAG + GPU `attn_k/v` IQ repack (`297/297` mats), wave-private `s_w` fused FFN SwiGLU→Q8_1 (`BN=32`, `9,216 B` LDS fitting `7–8` CTAs/CU), high-occupancy `k1_multi_t16`, 4-wave split GQA + fused `k_gqa_split_reduce_gate_q8_1`, deferred Split-K `k_residual_rmsnorm_q8_1_splitk_vec4`, dead `x_norm` write elision (`-44.7 MB/r`), `float4` Split-K reduction, LDS-coalesced superblock GPU embedding gather, and vectorized repacked BF16 dequant.
    - **Concurrency `C=1..64`:** single-unpack `k_hip_wmma_q256_m1` (`MWAVES=1, NWAVES=4`, `128`-bit `s_xq` LDS on `gfx11`, `U2A4` `global_load_b64` for `108 B` `RP_Q3`) + Split-K on `wo`/`ffn_dn`/`Q`/`K`/`V`/`Gate`/`Q6_K`, fused `k_hip_wmma_ffn_swiglu_q8_m1` (`T=17..32`), concurrent `ffn_gate || ffn_up` (`T=33..64`), and double-buffered software-pipelined `k_gqa16_paged_batched_decode_hs` (exact `16 KiB` LDS, tile-uniform page lookup, fused `attn_gate` + direct `Q8_1` epilogue, zero `k_interleave_kv_rows`).
    - **Live RX 7900 XTX (`Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf`, `10.00 GiB` + `+2.68 GiB` repacked):** DFlash-15 `chat8` **`100.87 → 110.05 tok/s` (`+9.1%`, peak `193.38`, `tau 3.636`, `tgt 28.35 ms/r`)**, plain `T=1` **`53.16 → 57.71 tok/s` (`+8.6%`)**, `pp4k`/`pp16k` **`1,606.3 / 1,587.1 tok/s`** (`1/1` exact); paged continuous batching (`--ctx 8192`) scales to **`C=16: 561.5` (`+9.8%`)**, **`C=32: 791.5` (`+28.0%`)**, and **`C=64: 955.5 tok/s` (`+41.5%`, `p95 68.3 ms`; `T=0.7: 944.4` `+50.7%`; parity `1,013.4` `+41.9%`, `64/64` identical; `ctx512 C=64: 826.0` `+35.8%`)**. Cross-quant `C=64` also jumps to **`881.8 tok/s`** on `GSQ-RCO-IQ3_S` (`+38.0%`) and **`847.6 tok/s`** on `UD-Q4_K_XL` (`+77.8%`).
    - **Verification:** `0/1,475` VGPR spills (`562` engine + `913` quant), 4-arch HIP compile (`gfx1031;gfx1100;gfx1151;gfx1201`) PASS, HIP Graph `CAPTURED ok (upload=0)` on `C=16/32/64`, `glimmer_protocol_tests` 4/4 PASS, `check_no_ggml.py --sources` `0` issues, `check_no_mmq.py` CLEAN.
  - **`gfx1100` Wide-Batch (`T=4..16`) Concurrent Decode &amp; Wave32 INT8 WMMA Dense Kernels (`bec051814`; `gfx11_extra.hpp`, `verify.cpp`, `rdna_mmvq.cu`, `native_mmvq.cu`, `shared_expert.cu`, `fused_gr.cu`):**
    - Unlocked discrete RDNA3 wide-batch (`T=9..16`) grouped QSA attention (`STRATA_ATTN_PRE75_SLOTS=1`), grouped GDN conv/recurrence &amp; KV/indexer append (`STRATA_GFX11_BATCH_WIDE=1`), single-pass wide MMVQ / shared-expert gate+up fusion, and 0-ULP `fused_gr_q8_r97_exact` hyper-connections (scoped to `--batch >= 2`; zero impact on solo `B=1`).
    - Added 0-spill (`<= 96 VGPRs`, `PRIV=0`) 16-row/CTA K-split Wave32 INT8 WMMA dense kernels with half-wave de-duplicated loads (`__shfl_xor_sync(..., 16)`) and 2D Split-K (`blocks <= 128`) covering **`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, and `Q8_0`** (single &amp; pair) for `ncols = 4..16` (disabled by `STRATA_GFX11_WMMA_DEFAULTS=0` or `STRATA_GFX11_DENSE_WMMA=0`).
    - **Live RX 7900 XTX (`Qwen4-35B-A3B GSQ-RCO IQ3_S`, `--max-context 32768 --kv int8`, `--co` 128 tok/slot):** **`B=10`** `23.03 → 15.49 ms/window` (**`406 → 645.7 tok/s`** pure batch / **`657.3 tok/s`** from first batch token, **`64.6 tok/s/user`**, **`+48.7%` window / `+59%` batch**; bit-exact `WMMA_DEFAULTS=0`: `20.91 ms` / `467 tok/s`), **`B=16`** `33.22 → 21.19 ms/window` (**`481.6 → 755.0 tok/s`** pure batch / **`768.3 tok/s`** from first batch token, **`+56.8%`**), **`B=8`** `17.22 → 14.27 ms` (`+20.7%`), **`B=4`** `11.45 → 10.68 ms` (`+7.2%`), solo **`B=1`** untouched (`153.3 tok/s`).
  - **README Per-Quant Model Cards (`406d317b7`, `0984dca2f`):** Collapsed per-quant SVG cards under each model header and added the `Muse-Glimmer 1.5 30B Ora-3.1bpw` card.

- **`2026.12.14` (27 Dec 2026) — Three Big Architectural &amp; Bandwidth Unlocks (2-pass multi-challenger adversarial AGY CVF verified; full tracker: [docs/PERFORMANCE_AUDIT.md](docs/PERFORMANCE_AUDIT.md)):**
  - **Track 1 — `strata-glimmer` 0-ULP `T=4..16` Decode Bandwidth Unlock (`glimmer_hip_wmma.cuh`, `glimmer_hip_engine.cu`):**
    - Added `K_STEP=2` contiguous-pair `uint4` Wave32 WMMA (`k_hip_wmma_q256_k2_t16`), grid-partitioned single-launch Multi-Output Q+K+V+Gate / Q+Gate / Draft Q+K+V with exact Split-K (`k_hip_wmma_q256_k2_multi_t16` + `k_hip_splitk_reduce_multi`), single-launch Fused FFN Gate+Up→SwiGLU→Q8_1 (`k_hip_wmma_ffn_swiglu_q8_k2_t16`, `k1_t16`, and generic mixed-qtype `k_hip_wmma_up_swiglu_q8_t16`), and branch-free double-buffered dense BF16/FP16 small-M WMMA (`k_hip_wmma_dense_smallm_pipe`, `580+ GB/s`, `6.3×` faster on DFlash-2 `conv_proj` with sequential K!).
    - **Live RX 7900 XTX (`chat8 × 200`, `--ctx 32768 --temp 0 --draft-k 15`, `0` VGPR spills):** lifts `UD-Q4_K_XL` from **`85.70 → 95.70 tok/s` (`+11.7%`, `max 176.67`, `tau 3.563`, `pp4k 1,569.9`, `pp16k 1,570.8`)** and `GSQ-RCO-IQ3_S` from **`79.99 → 83.07 tok/s` (`+3.9%`, `max 170.13`, `tau 3.419`, `pp4k 1,589.9`, `--kv nvfp4 1,574.2`, `pp16k 1,578.7`)** with **`8/8` 0-ULP bit-exact parity** on BOTH models (exact `449` and `468` rounds vs `v2026.12.13` / `v2026.12.8`) and zero `C=64 temp=0.7` regression (`693.8 tok/s`).
  - **Track 2 — `strata-nemochonk` Multi-Branch Tree DMTP-5 Drafting (`ncx_tree_plan.hpp`, `ncx_gdp_prefill.cuh`, `ncx_dsa_prefill.cuh`, `ncx_dmtp.inc`, `ncx_spec2.inc`, `ncx_serve.inc`):**
    - Upgrades DMTP-5 from linear chains to zero-extra-VRAM multi-branch draft trees (`T <= 8`, free sibling leaves from DMTP-5 top-8 exact logits) across all 32 GDP layers (`k_gdp_verify_ro_tree` + `k_gdp_commit(path_packed)`) and 8 DSA layers (`nc_mqa_attention(..., &tree)` + `launch_tree_compact_scores_and_topk` + `nc_dsa_compact_kv_path`), plus mathematically exact `TV == 0` multi-branch SpecInfer verification for `T > 0`.
    - **Live RX 7900 XTX (`--vram-gib 22.5 --ram-gib 26.0 --ctx 32768`):** `IQ3_XXS` greedy **`184.4 tok/s`** (`8/8` identical, `1.58×` vs `116.9` plain, `26` tree cyc / `10` wins / `27` extra nodes) and `T=0.7 top_p=0.95` **`165.9 tok/s`** (`max 209.3`, **`1.44×`** vs `115.1` plain, `seed`-exact); `IQ3_S` greedy **`163.8 tok/s`** (`8/8` identical) and `T=0.7` **`149.1 tok/s`** (`max 186.6`). Unit-verified across `5,914/5,914` rooted trees, `0` dense/sparse-2048 DSA diffs across BF16/Q8_0/Q4_0, and `TV = 3.33e-16` analytical / `0.00175` Monte Carlo.
  - **Track 3 — `strata-nemochonk` Bit-Exact Continuous Batching (`--parallel 1..16`; `ncx_main.cu`, `ncx_serve.inc`, `nc_kernels.{cuh,cu}`, `nemochonk_kind.py`, `engines.py`, `server.py`):**
    - Adds per-slot 32-layer GDP conv/SSM state pools (~28.4 MiB/slot), partitioned 8-layer DSA KV (`slot_ctx = max_ctx / N`), batched `forward_batch(slot_ids[], slot_pos[], tok_ids[], B)` executing up to `B = 16` independent slots in one trunk pass, chunked prefill decode-yield, full `BGEN`/`BADM`/`BT`/`BDONE`/`BSTOP`/`BYIELD` serve protocol, `bench-batch` CLI, and Control/Serve `--parallel 1..16` wiring.
    - **Live RX 7900 XTX (`bench-batch --gen 128`, `23.22G` VRAM / `0.10G` GTT, `0` SSD reads):** `IQ3_XXS` scales from `B=1: 118.1` → `B=4: 246.0` → `B=8: 338.2` (`T=0.7: 340.8`) → **`B=16: 436.4 tok/s`** (**`3.70×`**, `p95 40.0 ms`; `gen=64` verify **`455.2 tok/s`**, **`16/16` bit-exact** vs serial `B=1`!); `IQ3_S` scales to `B=4: 244.3` → `B=8: 303.6` (`gen=64` verify `334.1`, **`8/8` bit-exact**) → **`B=16: 372.7 tok/s`** (**`3.42×`**).
  - **Verification:** 2-pass multi-challenger adversarial AGY CVF across all 3 tracks (`0` open P0/P1/P2); `nc_unit_test` &amp; `glimmer_protocol_tests` PASS; live `--serve --parallel 8` `BGEN`/`BADM`/`BSTOP`/`BYIELD` vs solo `GEN` 100% bit-exact (greedy &amp; `T=0.7 seed=101`); `check_no_ggml.py --sources` `0` problems; `check_no_mmq.py` CLEAN; `0` VGPR spills.

- **`2026.12.13` (27 Dec 2026) — Full Roofline Audit Waves 1–2 &amp; Krater-Inspired Cleanroom Tier-1 Wins (2-pass adversarial CVF verified; full tracker: [docs/PERFORMANCE_AUDIT.md](docs/PERFORMANCE_AUDIT.md)):**
  - **Wave 1 — Bit-exact `7×–278×` bottleneck eliminations (`ee2bdac13`):**
    - **`strata-glimmer` GPU sampled continuous batching (`glimmer_hip_kernels.cuh`, `glimmer_hip_engine.cu`):** moved batched sampling (`temp > 0`, `top_k`, `top_p`, `min_p`, sparse repeat/freq/presence penalties) fully onto the GPU — lifting `Muse-Glimmer 30B IQ3_S` at `C=64 temp=0.7` from **`75.5 → 697.6 tok/s` (`9.24×`)**, `C=32` from **`74.5 → 664.1 tok/s` (`8.91×`)**, and solo `B=1` sampled from `31.9 → 50.6 tok/s` (`+58.5%`), **100% bit-exact** (`320/320` solo + `372/372` 12-slot heterogeneous batch).
    - **`nc_tekken.hpp` `O(L²) → O(L log L)` BPE heap + flat rank table:** up to **`278.3×`** faster on long Tekken pieces (`16K CJK: 701.2 → 2.52 ms`, `32K repeats: 348.8 → 3.54 ms`, 100% bit-exact across `139,819` tokens); plus `PromptEncoder` parallel slot sizing (`keep=4 → 32`, **`43.5×`** faster on 16 concurrent 32K chats) &amp; `str.translate` GPT-2 byte map (`4.14×`).
    - **EXL3 CPU AVX-512 extended to `K2=9..16` (4.5–8.0 bpw):** **`39×–55×`** faster vs scalar on Ryzen 7 9800X3D (`0`-bit diff across `245,760` floats); **`nc_mmproj.hpp` GPU-resident Pixtral ViT (`7.34×` faster `728×728`, `0`-bit diff)**; pinned `h_tab_all` in `ncx_main.cu`; opt-in `vhead_bitplane` 0-ULP WMMA unlocked on `gfx1100`.
  - **Wave 2 — Serving latency, startup, vision &amp; Hy4 Q8-KV WMMA (`0745c93db`):**
    - **`strata-glimmer` chunked prefill interleaving (`set_batch_prefill_yield`):** cuts `p99 ITL` during 4K prompt admission with 4 active decode slots by **`10.56×` (`6,012.5 → 569.1 ms`, 100% bit-exact `395/395` tokens)**.
    - **`glimmer_model.hpp` pipelined pinned-ring upload + Linux `pread`/`madvise`:** cuts `14.5 GiB` warm load-to-`READY` **`2.00×` (`2.72 → 1.36 s`, `10.7 GB/s` E2E)** with `0` permanent RAM/VRAM.
    - **`glimmer_vision_hip.cu` (&amp; CUDA) LDS-tiled ViT attention:** **`2.72×–3.84×`** faster (`0`-bit diff, `0` spills); **`hy4flash` Q8-KV HIP Wave32 WMMA + RDNA2 Split-K (`mla_attn.hip.cpp`):** **`7.7×–19.7×`** faster attention up to `32K` (`0` spills across `gfx1030;gfx1100;gfx1151;gfx1201`).
  - **Wave 3 — Krater-inspired cleanroom Tier-1 wins (inspired by [`syntstar/krater`](https://github.com/syntstar/krater), MIT; implemented 100% cleanroom):**
    - **Lossless pre-draw stochastic top-8 MTP drafting (`ncx_mtp_kernels.cuh`, `ncx_spec2.inc`, `ncx_serve.inc`, `NCX_SPEC_SAMPLED=1` default ON):** warp-parallel `0`-spill top-8 rescore (`0.00 ms` draft overhead vs `v2026.12.12`) + exact Leviathan/Chen pre-draw verification (`worst_TV=0.00245`, `eos_TV=0.00245`, zero post-selection bias) + fresh `fixed_deterministic` `Spec2` for **100% `seed=` repeatability** — lifting 8-prompt `chat8` `T=0.7 top_p=0.95` decode to **`163.6 tok/s` (`max 209.8`, `1.42×` vs `115.1` plain)** on `IQ3_XXS` and **`151.7 tok/s` (`max 186.5`, `1.35×` vs `112.1` plain)** on `IQ3_S`.
    - **Accepted-only expert hotness (`defer_spec_heat` / `commit_spec_heat`):** stops rejected speculative rows from polluting `tier.heat`, raising 2K-prefill VRAM hit rate **`+1.20%` (`88.24% → 89.44%`)** and lifting greedy DMTP-5 to **`183.8 tok/s` (`D=4: 185.6 tok/s`)** on `IQ3_XXS` and **`164.1 tok/s`** on `IQ3_S` (`8/8` bit-exact). *(Compute `NCX_GPU_CARRY=1` &amp; column-major `NCX_MX_COL=1` wired as opt-in flags after live 8-prompt `spec2` testing.)*
    - **`strata-glimmer` `NVFP4` KV (`case 5:`) Wave32 FP16 WMMA FlashPrefill + 8-split unrolled `k_gqa_split_reduce`:** lifts `--kv nvfp4` 4K prefill to **`1,570 tok/s` (`99.2%` of FP16 KV `1,583 tok/s`, `+9.9%` on 2K)** and `UD-Q4_K_XL` `chat8` decode to **`85.7 tok/s`**.
    - **`DraftPolicy` resident-card cold-start prior (`kResidentRow=0.098`, `STRATA_SPEC_RESIDENT_ROW`) &amp; `gfx1100` Wave32 INT8 WMMA DFlash2 GEMM (`ncols > 8`):** boosts resident `Qwen4-35B` cold-start MTP up to **`+25.8%`** (`433.6 → 344.6 ms`) and `4k` decode **`+6.0%–8.2%`** with `100%` target-verified parity.
  - **Verification:** 2-pass adversarial AGY CVF across all modified files (`0` P0/P1/P2 open); all 5 HIP binaries (`strata-nemochonk`, `strata-glimmer`, `build-q4-hip/strata`, `build-sexp/strata`, `build-hy4/strata-hy4`) `check_no_mmq.py` 5/5 CLEAN; `check_no_ggml.py --sources` `0` problems; `nc_unit_test` &amp; `glimmer_protocol_tests` PASS.

- **`2026.12.12` (26 Dec 2026) — Bit-exact `IQ2_*` LDS LUT caching, vectorized GGUF trunk decoder &amp; `NemoChonk-Nano-95B-A7B Uncensored GSQ-RCO-IQ3_XXS` tuning (`ncx_hip_iq.cuh`):**
  - **K8 — `IQ2_*` LDS LUT caching &amp; `DC_IQ2_XS` WMMA header hoisting (`0` VGPR spills, 100% bit-exact):** extended LDS grid table caching (`s_grid`, 64-bit loads) to `DC_IQ2_XXS` (`2 KiB`), `DC_IQ2_XS` (`4 KiB`), and `DC_IQ2_S` (`8 KiB`) across routed-expert DP4A (`k_expert_iq_w1/w2_hip`), grouped WMMA prefill (`k_expert_iq_w1/w2_wmma_hip`), and `k_gemv_iq_fullk_hip`, and added missing `DC_IQ2_XS` superblock-header hoisting in `load_sb_d` / `load_ib_hdr` / `load_iq_ifrag_ib` — cutting routed-expert `x_w2` GPU time by **`-8.0%`** on `IQ3_XXS` (`57.1%` `IQ2_*` in `W2`).
  - **K9A — Vectorized template-specialized GGUF trunk decoder (`k_decode_iq_mat_hip<CODE, OutT>`, `27` VGPRs, `0` spills, 100% bit-exact):** replaced `k_decode_iq_mat`'s runtime `switch (code)` + scalar 16-bit BF16 stores across all 16 GGUF IQ/K/Q8/R4 codecs on HIP with compile-time `dec8_i8<CODE>` + 128-bit `uint4` BF16 stores (`+4.5%` opt-in `4K` prefill).
  - **Qualified RX 7900 XTX (`gfx1100`, ROCm 10.2, `n=3` paired interleaved @ `--vram-gib 22.5 --ram-gib 26.0 --ctx 32768`, `0` SSD reads):**
    - **`Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf` (`34.66 GiB`, `3.00 bpw`, `72` `Q8_0` dense residual writers):** built-in bit-exact defaults hit `spec2` **`116.7` plain / `183.4 tok/s` DMTP-5** (`+27.5% / +17.9%` vs stock `v0.2.43`, `+1.55%` vs `v2026.12.11`, `8/8` id; **`184.7 tok/s`** with bit-exact `NCX_MTP_DEPTH=4`, `tau 2.30`; live `auto` VRAM **`182.8` / `184.0 tok/s`**), `bench` **`1,904.6 / 2,033.0 / 116.16 tok/s`** (`+28.2%` decode vs stock; opt-in WMMA prefill **`2,466.9 / 2,881.4 tok/s`**, `+53.0%` vs stock; live `auto` VRAM **`2,514.8 / 2,868.8 tok/s`**).
    - **Verification:** **`1,600 / 1,600`** greedy tokens identical to both stock `v0.2.43` and `v2026.12.11` across `prompts_chat8`; 32K needle gate (`29,648` tokens, live `auto` VRAM, `0` SSD reads) PASS on exact (`15.20s` / `1,950 tok/s`) and opt-in (`10.61s` / `2,794 tok/s`); cross-quant `IQ3_S` C–X–C also improved (`spec2 161.4 → 163.8 tok/s`, `bench dec 112.3 → 113.4 tok/s`); `nc_unit_test` PASS, `check_no_mmq.py` CLEAN, `check_no_ggml.py --sources` `0` problems.

- **`2026.12.11` (26 Dec 2026) — NemoChonk GGUF picture reader HIP fixes (`3f89c337e`, closes `#21`, porting upstream `Niko1221/Strata#11041–#11043` by `@iojeda`):**
  - **HIP GPU softmax (`nc_mmproj.hpp`, `hip/CMakeLists.txt`):** switched `k_mmproj_softmax_rows` and its launch guard from `#ifdef __CUDACC__` to `#if defined(__CUDACC__) || defined(__HIP__)` (eliminating per-head/per-layer `N×N` D2H -> single-thread CPU softmax -> H2D bounces on AMD), made the kernel `static __global__` with single-lane shared reduction writes, and compiled `nc_unit_test.cpp` as `LANGUAGE HIP` in `hip/CMakeLists.txt`.
  - **Bounded temporary VRAM (`nc_mmproj.hpp`):** tiled linear layers and per-head attention over blocks of up to `1024` queries/rows instead of allocating full `N×N` score matrices and full `Q/K/V/O`/activation buffers, keeping peak temporary VRAM well inside default `--vram-reserve-gb` on large pictures (`1540×1176`+).
  - **GPU F32 patch embedding &amp; patch merger (`nc_mmproj.hpp`):** moved `v.patch_embd.weight` and `mm.patch_merger.weight` off scalar CPU loops onto `gpu_linear` in F32 (removing their host-RAM preloads in `NcMmprojEncoder::load()`), with exact byte sizing for `d_w`/`d_a`/`d_b` (guaranteeing small-`N` / `projection_dim > ffn_size` safety) and full `cudaMemcpy`/`cublasGemmEx`/`cudaGetLastError` checks.
  - **Verification (`RX 7900 XTX`, ROCm 10.2):** `nm` confirms `k_mmproj_softmax_rows` device stubs in both `strata-nemochonk-pr` and `nc_unit_test`; `nc_unit_test` PASS including `test_mmproj_softmax` (`N=1..9240`, `worst=5.96e-08`), `test_mmproj_synthetic_parity` (`N=4` &amp; `N=2560` multi-block tiled, `min_cos=0.999980`, `0` NaNs), and the 512 MiB free-VRAM ballast guard in `test_mmproj_gguf`; `check_no_mmq.py` 3/3 CLEAN and `check_no_ggml.py --sources` 0 problems.

- **`2026.12.10` (26 Dec 2026) — `NemoChonk-Nano-95B-A7B GSQ-RCO-IQ3_S` bit-exact `gfx1100` HIP kernels &amp; Linux RDNA3 `auto`-VRAM reserve (`92d8abfcd`, `05501acec`):**
  - **Bit-exact HIP IQ, BF16 &amp; wide-step optimizations (`0` VGPR spills across all modified kernels; `1,600 / 1,600` greedy tokens identical to stock across `prompts_chat8`, `8/8` `spec2` identical):**
    - `ncx_hip_iq.cuh`: Wave32 half-wave `load_iq_ifrag` split (`hh=0/1` + `__shfl_xor_sync(..., 16)`), 3-bucket `NT_M ∈ {1,2,4}` + `RPT` (`0` W2 WMMA private-stack spills), superblock header hoisting, aligned `uint2`/`uint16` loads + `Q4_K` `sa` hoist, 1-barrier full-K LDS activation staging (`k_gemv_iq_fullk_hip` &amp; `k_gdp_in_iq6_fullk_hip`), and LDS LUT caching for `iq3s_grid` / `iq3xxs_grid` across expert `W1`/`W2` decode and WMMA prefill.
    - `ncx_kernels.{hpp,cu}` &amp; `ncx_main.cu`: enabled fused 6-way HIP GDP `w_in` (`NCX_HIP_IQ6`, collapsing 192–224 launches to 32) and `prebaked` `use_wstep` for GGUF (`ws_div_add` preserving single-`fdiv` + `fadd` parity across `NREADS==2` on AMDGPU), plus `Spec2::measured()` EMA outlier clamping in `ncx_spec2.inc`.
    - `nc_kernels.{cuh,cu}` &amp; `nc_trunk_fused.inc`: bit-exact fused multi-output BF16 GEMVs (`nc_bf16_gate_down`, `22` VGPRs; `nc_bf16_linear_multi`, `24` VGPRs) and `M=1..8` `nc_rmsnorm_up_fused_m` (`29–59` VGPRs for `M=1..4`, `rnu_exact_div_add`), backed by permanent `test_bf16_fused_bit_exact` (`byte_diff=(0,0,0)`) in `nc_unit_test.cpp`.
  - **Linux RDNA3 `auto`-VRAM reserve fix (`ncx_main.cu`):** added a `1.05 GiB` Linux discrete HIP `auto`-VRAM reserve floor (`>= 16 GiB` cards; `0.65 GiB` below; `NCX_HIP_RESERVE_MIB` overrideable; never alters explicit `--vram-gib` or `--vram-reserve-mib`) to keep `amdgpu` TTM out of PCIe GTT spill during post-READY `rocBLAS`/`hipBLASLt` + GGUF scratch allocation.
  - **Qualified RX 7900 XTX (`gfx1100`, ROCm 10.2, `n=3` paired interleaved @ `--vram-gib 22.5 --ram-gib 26.0 --ctx 32768`, `0` SSD reads, `0.09G` GTT):**
    - **Built-in bit-exact defaults:** `spec2` plain `86.2 → 108.2 tok/s` (**`+25.5%`**), DMTP-5 `140.4 → 164.0 tok/s` (**`+16.8%`**, `8/8` id; live `auto` VRAM **`164.6 tok/s`**), `bench` `pp4k` `1,780 → 1,906 tok/s` (**`+7.1%`**), `pp16k` `1,857 → 2,022 tok/s` (**`+8.8%`**), `decode 200` `88.14 → 112.42 tok/s` (**`+27.5%`**; live `auto` VRAM **`1,898 / 2,010 / 112.28 tok/s`**).
    - **Opt-in prefill stack** (`NCX_HIP_GDP_WY=1 NCX_HIP_WY_FUSE=1 NCX_HIP_MQA_WMMA=1 NCX_PP_CHUNK=8192`): `pp4k` **`2,441 tok/s`** (`+37.1%`), `pp16k` **`2,841 tok/s`** (`+53.0%`; live `auto` VRAM **`2,907 tok/s`**), `spec2` **`165.7 tok/s`**, `decode 200` **`113.37 tok/s`**.
    - **32K needle retrieval gate (`29,648` tokens inside `--ctx 32768`, passkey at ~15K depth):** exact recall PASS on stock, bit-exact default (`auto` VRAM, **100% bit-exact with stock**), and opt-in stack (`2,824 tok/s`, `0` swap delta).

- **`2026.12.9` (26 Dec 2026) — Upstream Strata `v0.2.43` sync (engine `0.1.95`), `strata-glimmer` `gfx1100` prefill kernels, and 3-pass adversarial CVF hardening:**
  - **Muse-Glimmer `gfx1100` prefill kernels committed (`7228caa29`):** landed the bit-exact `128×256` / `128×128` Wave32 BF16 WMMA GEMMs, `256 MiB` tile dequant panel, vectorized SWA/global FA2, and `chunk=4096` planner (0 VGPR spills across `gfx1031;gfx1100;gfx1151;gfx1201`).
  - **Upstream `v0.2.43` merge (`878ace71b`):** synced `5a390ff9c` (engine `0.1.95`, product `0.2.43`), bringing `strata-hy4` (Hy4.1-Flash GGUF), DeepSeek-V4.1-Flash `--parallel N`, EXL3 CPU/GPU prompt & verify upgrades, unified startup pass, raw `/v1/completions`, opt-in OpenCC streaming filter, Web UI redesign, Kujirachan CHiPS-Abliterated catalog support, and ROCm 10.x / SYCL / Metal improvements while preserving Carnelian `gfx1100` defaults and 107-row Qwen4 `gfx1100` hipBLASLt tuning table.
  - **3-pass adversarial CVF hardening (`1501a4dac`, `a4b546e71`, `a150ea1a3`) & ROCm 10.2 early-exit deadlock fix (`5bdd64306`):**
    - **ROCm 10.2 early-exit deadlock fix:** added a local `WarmJoin` RAII guard in `generate.cpp`'s `main()` and moved `g_warm_thr.join()` unconditionally before expert-cache allocation (early startup error exit dropped from infinite `__futex_wait` hang to `1s`).
    - **GPU & kernel safety:** fixed `ncx_iq_codec.cuh` (`__HIPCC__`), `ncx_hip_iq_repack.cuh` (`constexpr is_r4_code`), `glimmer_hip_engine.cu` paged-KV `tile_reserve` & headroom-safe step-down `tile_deq_buf` fallback, `glimmer_planner.hpp` `final_swa_slack` / `* n_gpus`, `ncx_main.cu` Linux RDNA3 sysfs `ext_unreported_bytes` deduction (preserving `base_reserve_gib` and `--vram-reserve-mib` across `load()`, `setup_experts()`, vision, and DMTP budgets), `prefill.cpp` `m.dq_st` stream sync (`pf_piece`/`sparse_copied` guards + `px_flush` `dq_free` events) and EXL3/R9700 guards, `exl3_kernels.cu` runtime `gfx11` check & per-device symbol cache, `verify.cpp` `[lb_, le_)` EXL3 scratch init & non-recursive `drop_window`, and `exl3_cpu.cpp`/`exl3_avx512.cpp` `std::call_once` + `K2 <= 8` bounds.
    - **Cross-backend & control/serve/packaging:** fixed CUDA Hy4 (`hipGetDevice`), Metal (`stubs.cpp` + `stubs_0243.cpp`), SYCL (`native_bf16.dp.cpp`, `fused_gr.dp.cpp`, `sycl/CMakeLists.txt`), ARM64/non-x86 `replica` stubs in `expert_layout.cpp`, Windows `clang-cl` AVX-512 flags in `cpu.cmake`, `drafting.py` SYCL backend expand & HIP explicit `--draft-model` arch/vocab/tap guards, `serve/server.py` bracket `think_open` (`[/THINK]`) & `dsv41_multi` stats cleanup, `opencc_filter.py` `OPENCC_DATA_DIR` & preset fallback order, and Linux HIP `patchelf` check in `nemochonk/build.py`.
  - **Verification (AMD RX 7900 XTX `gfx1100`, ROCm 10.2, `MemoryMax=40G`):** all 5 HIP engines (`strata-glimmer`, `strata-nemochonk`, `build-q4-hip/strata`, `build-sexp/strata`, `build-hy4/strata-hy4`) built cleanly with `check_no_mmq.py` 5/5 CLEAN; `check_no_ggml.py --sources` 0 problems; `tools/check --only cmake-cpu` **285/285 passed**; `glimmer_protocol_tests` & `nc_unit_test` PASS; live RX 7900 XTX smoke & parity confirmed on `strata-glimmer` (**64/64 exact** plain vs DFlash-2 `k=15` on both `GSQ-RCO-IQ3_S` and `UD-Q4_K_XL`), `build-q4-hip/strata` (`Qwen4-35B-A3B GSQ-RCO IQ3_S`), `build-sexp/strata` (`Flash-Next 125B EXL3 2.68`), and `build-nc-hip/strata-nemochonk` (`NemoChonk-Nano-95B-A7B-Ultra` + `DMTP-5` with live sysfs `0.73 GiB` external-VRAM auto-deduction).

- **`2026.12.8` (23 Dec 2026) — Upstream Strata `v0.2.40` sync (engine `0.1.92`), `strata-glimmer` Wave32 WMMA & bit-exact prefill kernels, and Muse-Glimmer 1.5 30B benchmarks:**
  - **Upstream `v0.2.40` merge (`bfb8ad9fb`):** synced `715c2c3b1` (engine `0.1.92`, Control `0.1.92`), bringing native `strata-glimmer` (Muse-Glimmer 1.5 30B + DFlash-2, zero BLAS), DeepSeek-V4.1-Flash-1214 catalog/engine updates, `bp_state_` refactor, and ROCm/SYCL updates while preserving Carnelian HIP defaults (`IQ_NT`, wave32 router/plan, explicit `--draft-model`, and 13 extra Qwen4 `gfx1100` hipBLASLt tuning rows).
  - **Merge/compile/test fixes:** deduplicated `STRATA_PF_HCDOWN` in `gfx11_extra.hpp` and `STRATA_DQ_FAST` in `dequant_bf16.cu`; fixed duplicate `n` in `kv_stream.cu`, `#endif` / HIP router stubs in `verify_kernels.cu`, duplicate `cu_items` append in `mtp.cpp`, stray `#ifdef` / `sh_q8_ready` / stale `bitplane` lines / `latch_batch_head_flags` in `verify.cpp`, and updated `gfx11_extra_test.cpp`, `arch_defaults_test.cpp` (`gfx1201` `STRATA_PF_FUSED=1`), Qwen4 terminal tests (`189/189 OK`), and `docs/bench-results/README.md`.
  - **`strata-glimmer` `gfx1100` Wave32 WMMA vectorized weight loads:** specialized `prefetch_wave_weights` / `commit_wave_weights` in `glimmer_hip_wmma.cuh` with `uint4` (128-bit) loads for 144 B `Q4_K` superblocks and `uint2` (64-bit) loads for 136 B `RP_Q4_IQ3S` / `RP_Q4_IQ3XXS` / `IQ4_XS` superblocks (bit-exact `8/8` parity on both models: `IQ3_S` `79.60 → 80.06 tok/s`, `max 163.72`; `UD-Q4_K_XL` `83.85 → 84.31 tok/s`, `max 159.40`).
  - **`strata-glimmer` `gfx1100` bit-exact prefill kernels (`12/12` SHA-256 identical logits):** added `128×256` (`BK=32`, 2 WGs/CU, `98.4–99.2 TFLOPS`) and `128×128` (`BK=64`) Wave32 BF16 WMMA GEMMs with 2D tile swizzling, a single-buffer `256 MiB` FFN dequant panel, 0-bit-diff `K_TILE=16` FA2 (double-buffered `Q_WAVES=8` global + vectorized zero-modulo `Q_WAVES=4` SWA), lossless fused BF16 norm/SwiGLU/attn-gate epilogues, and auto `chunk=4096` planner headroom — lifting DFlash-2 `pp4k`/`pp16k` by **`+23–36%`** (`86–88%` of the 327 W BF16 ceiling, 0 VGPR spills) and Wide-64 suffix decode by **`+17–46%`**.
  - **Muse-Glimmer 1.5 30B RX 7900 XTX (`gfx1100`, `ctx=32768`, `temp=0`, `chat8` × 200 gen):**
    - `GSQ-RCO-IQ3_S` (`12.51 GiB`, `+2.13 GiB` repacked): plain **`51.34 tok/s`** (`15.54 GiB`; solo `pp4k/16k` **`1,599.4 / 1,574.7 tok/s`** at `15.61 GiB`), DFlash-2 `Q4_K` `--draft-k 15` **`80.06 tok/s`** median (`max 163.72`, `tau=3.419`, `18.09 GiB`), `pp4k` **`1,584.4 tok/s`** (`+23.3%`), `pp16k` **`1,576.1 tok/s`** (`+27.6%`).
    - `UD-Q4_K_XL` (`14.60 GiB`, pure `Q4_K`): plain **`49.57 tok/s`** (`16.69 GiB`; solo `pp4k/16k` **`1,575.6 / 1,562.8 tok/s`** at `17.42 GiB`), DFlash-2 `Q4_K` `--draft-k 15` **`84.31 tok/s`** median (`max 159.40`, `tau=3.563`, `19.85 GiB`), `pp4k` **`1,561.5 tok/s`** (`+29.6%`), `pp16k` **`1,566.2 tok/s`** (`+36.2%`).

- **`2026.12.7` (22 Dec 2026) — HIP build, full-ninja link, and NemoChonk SONAME packaging fixes (`#18`, `#19`, `#20`):**
  - **HIP prefill compile fix (`aacd0a043`, `#18`):** carried `nvfp4_lora_block` on `FusedLayerPlan` and unpacked it in the layer loop so HIP builds compile cleanly on `q4_lite` and `flash_next`.
  - **Full ninja link fix (`e479dbcae`, `#19`):** linked `strata_kernels_cpu` on `strata_core` (`PRIVATE $<LINK_ONLY:strata_kernels_cpu>`) and `strata-device` so `strata-device` and sibling `strata_kernels` targets link cleanly in full ninja builds, and guarded `native_expert_down_ref_test` behind the `ggml-base` condition when `STRATA_BUILD_TESTS=OFF`.
  - **Linux packaging `DT_SONAME` & `is_system()` fixes (`f26c68ded`, `8270aa80b`, `#20`):** read ELF `DT_SONAME` directly in Python (`elf_check.soname()`) instead of locale-sensitive `readelf -d` parsing, resolved `DT_SONAME` before deduplicating `--also` matches (bundling `libamd_comgr.so.3` instead of `libamd_comgr.so`), normalized `ldd` paths in `collect_libs.is_system()`, and enforced `elf_check.soname_problems()` in `package_engine.py` (`build` and `--verify`) and `nemochonk/verify_pkg.py`.

- **`2026.12.6` (21 Dec 2026) — Upstream Strata `v0.2.36.1` sync (engine `0.1.88`) & `NemoChonk-Nano-95B-A7B-Ultra` RX 7900 XTX tuning:**
  - **Upstream `v0.2.36.1` merge (`9c28ae3ee`), TTM cap & CVF hardening (`51c23bb91`, `d8e09bbbf`):** synced `69332f62e` (engine `0.1.88`), bringing native `strata-nemochonk` support and `pp-pool` staging fixes, capping Q4S page-locked tier to 85% of Linux TTM `pages_limit`, hardening `moe_fused_iq.cu` / `prefill.cpp` / `verify.cpp` / `mtp.cpp` / `generate.cpp`, and restoring AMD HIP explicit `--draft-model` Qwen4 pack support.
  - **`NemoChonk-Nano-95B-A7B-Ultra` bit-exact `gfx1100` defaults & auto VRAM cap (`ffdc6b163`):** promoted `NCX_EARLY=1`, `NCX_HIP_DEDUP=0`, `NCX_HIP_ACT_SKIP=1` *(all HIP)*, `NCX_HIP_BUCKET=0`, `NCX_HIP_W1_RPT=8`, `NCX_PP_STAGE=128`, and `NCX_MTP_DUAL=1` (`0.0` `max_dv` / `max_dl` across `12,666` `golden` positions, `8/8` `gen` exact match), plus Linux sysfs free-VRAM auto-cap (falls back to `23.5 GiB` on 24 GiB cards) — reaching **`95.6 tok/s`** DMTP-5 / `1,829.8` / `2,032.9` prefill at `22.5G` (`+9.3% / +15.1% / +14.9%` vs stock) and **`100.5 tok/s`** DMTP-5 / `1,868.2` / `2,050.5` at `23.5G` (`auto` `23.45G` bench: `1,875.2` / `2,050.6` / `71.25 dec`).
  - **Opt-in non-bit-exact `strata-nemochonk` kernels (`ffdc6b163`):** added `NCX_HIP_MX_U4=3` (128-bit `uint4` MXFP4 `int32` dp4a), `NCX_HIP_GDP_WY=1` + `NCX_HIP_WY_FUSE=1` (Wave32 BF16 WMMA chunked WY), and `NCX_HIP_MQA_WMMA=1` (Wave32 BF16 WMMA 4-warp MQA) — lifting `22.5G` `n=3` prefill to **`2,300.1 / 2,865.7 tok/s`** (`+44.7% / +61.9%`; `23.0G` `n=1`: `2,336.2 / 2,881.2`) and `23.5G` decode-only DMTP-5 peak to **`103.4 tok/s`** (`PG=0`, `n=1`). ([Section](#nemochonk-nano-95b-a7b-ultra))

- **`2026.12.5` (17 Dec 2026) — Sync to upstream Strata `v0.2.33` (engine `0.1.83`), Issue #16 fixes & adversarial hardening:**
  - **Upstream `v0.2.33` merge (`3496df802`):** synced `4f07a6b18` (engine `0.1.83`), bringing upstream AMD one-engine main route (`QWEN4_HIP_MAIN_CLASSES`), per-class AMD DFlash2 support (`--spec 5` managed default on `gfx11`; custom `--spec 6` preserved via `user_args`), `--kv-grow`, and server/control improvements.
  - **Issue #16 static-audit fixes & discrete `KFD_QUIET` (`5b98708e0`):** fixed `moe_fused_iq.cu` `nw_capped` host/device `nh_wpe` guard, `qsa_prompt_attn.cu` `S.alpha` / `prow` / `!GATE` UB, `verify_kernels.cu` blob fetch `cap` & null-guard clamping, `rdna_gr.cu` null-guarded `w4` loads, `prefill.cpp` `p1a_input` cleanup + `cudaStreamSynchronize` + `fz_staged` `rows_local`, `expert_source.cpp` `xstage_dev_` reset, `kv_stream.cu` miss-buffer bounds checks, opt-in Linux discrete `gfx11` `STRATA_KFD_QUIET=1`, and an RX 7900 XTX `OD_SCLK` / `sq_intr` troubleshooting note in `docs/RX7900XTX.md`.
  - **Challenger hardening (`e1f097235`) & Issue #12 closure:** hardened `kv_stream.cu` (`atomicExch`), `generate.cpp` (CLI `q4s_wmma_share_auto_off` & multi-GPU `kfdq_exit` drain), `verify.cpp` (`WAIT_FUSE` `device_plan_` deadlock guard), `qsa_prompt_attn.cu` (`halo_kv`), `prefill.cpp` (RAII `FusedTlsGuard` & `lm_prepare` Loop guard), `moe_fused_iq.cu` (`STRATA_NH_Q4K=0` bisect switch), `rdna_mmvq.cu` (`aligned(2)` `ld32u`), and Qwen4 Control/Serve (`archs` / saved `strata_tier` propagation & CLI `--lora-scale` vs `user_args`). Live `UD-IQ4_XS` frozen-routing verification confirmed zero kernel error (`L39 rel_rms = 8.90e-3`). ([Details](docs/RX7900XTX.md#carnelian-2026125--sync-to-upstream-v0233-issue-16-fixes--hardening-17-december-2026))

- **`2026.12.4` (16 Dec 2026) — Issue #12 `UD-IQ4_XS` NaN fix, upstream parity & adversarial hardening:**
  - **Issue #12 fixes (`56484b7ac`):** fixed `rdna_gr.cu` `q8_il` interleave write corruption causing `NaN` logits on `UD-IQ4_XS` / K-quants under `STRATA_HC_Q8=0` with `-DSTRATA_HIP_MMVQ_IL` (`0` differing words across `54.8M` verify entries, **0% speed impact**), made `STRATA_GFX11_DEFAULTS=0` & `STRATA_GFX11_WMMA_DEFAULTS=0` strictly match upstream `0.1.82` (**`max|Δ|=0.0000000`**), fixed `STRATA_PF_PIECE=8192` `kFF2`/`kFF` strides on `q4_lite`, and kept discrete RDNA3 `Q4_K` `down` out of lossy INT8 `native_expert_i8`.
  - **Two-round kernel & LoRA hardening (`2a8d30fef`):** scoped the Wave32 IQ default to device-only `STRATA_HIP_WAVE32_GFX1100` (keeping multi-arch fat binaries clean), fixed Flash-Next `row_dot2_80_sub16` `HIP_NT` LDS offsets (`STRATA_IQ_W32=0`), R9700 `q8_il` & WMMA router gating, coherent host-mapped `rdna_gr` stall latch + barrier poison, `gu_exact` `q4_lite` VRAM gating (`~204–816 MiB` saved), Hadamard `had_d` / NVFP4 MMQ / peer / remote / CPU-share 3D MoE LoRA correctness, and strict loader / fingerprint / `server.py` CLI validation.
  - **Community RX 7900 XTX benchmarks:** merged PR #13 (`@domgom`) and PR #15 (`@abernicht`, 194 indexed result folders). ([Details](docs/RX7900XTX.md#carnelian-2026124--issue-12-fixes-upstream-parity--hardening-16-december-2026))
- **`2026.12.3` (16 Dec 2026) — Stackable PEFT & GGUF LoRAs (`--lora`):**
  - First-class single-pass (`T=1`) LoRA support for **Hugging Face PEFT** (`.safetensors` + `adapter_config.json`) and **llama.cpp `.gguf`** adapters across all 13 dense projections, **3D routed-expert `down_proj`**, and `lm_head` — with rank-axis stacking (`--lora A --lora B:0.8`), automatic GDN splitting & V-head permutation, exact-zero pruning, DFlash2/MTP compatibility, CPU partial-residency fallback, and session-cache fingerprinting (**zero overhead & bit-identical when unloaded**).
  - **Custom `gfx1100` LoRA runtime (zero `hipBLAS` / FP16 staging):** transposed `[rank, out_dim]` / `[E, rank, n_embd]` coalesced layouts, `STRATA_SIDE_MIXER=2` + `STRATA_SH_STREAM=1` kept active for all static LoRAs via 3 per-stream scratch slots (~96 KiB), single-launch `lora_gdn_ab_add_epilogue` & paired `lora_add_pair`, wave-portable BF16/FP16 prefill kernels restoring all 7 cat/BF16 GEMM fusions + FP16 `dm` (`want_dm_f16`), and a `kGdnQkv` prefill stride fix.
  - **Measured RX 7900 XTX impact:** cuts 310-hook decode verify overhead **4.7×** (`+29.7% → +6.4%`) and 16K cold prefill overhead **4.4–5.1×** while freeing `14–58 MiB` VRAM — Pi-Agent v5 **`264.0 tok/s` / `5,912 pf16k`**, Pi-Agent + rockerBOO **`279.3 tok/s` / `5,887 pf16k`**, Pi-Agent + nchapman 3D MoE **`269.6 tok/s` / `5,821 pf16k`**, rockerBOO Heretic **`281.1 tok/s` / `6,223 pf16k`**. ([Details & full table](docs/RX7900XTX.md#carnelian-2026123--stackable-peft--gguf-lora-adapters-16-december-2026))
- **`2026.12.2` (16 Dec 2026) — Sync to upstream Strata `v0.2.32` & Wave32 DPP default:**
  - Merged 577 upstream commits (engine `0.1.82`), PR #8's 62-row Qwen4 `gfx1100` hipBLASLt tuning table (`5.71K` steady 4K cold prefill), and promoted `-DSTRATA_HIP_WAVE32_KERNELS=ON` to default on `gfx1100` (`+0.8–1.3%` bit-exact: Qwen4 MTP `<think>` **`311.7 tok/s`**, DFlash2 **`301.9 tok/s`** peak `351.4`, Flash-Next EXL3 **`149.1 tok/s`**). ([Details](docs/RX7900XTX.md#carnelian-2026122--sync-to-upstream-v0232-gsq-rco-iq3_s--exl3-268-16-december-2026))
- **`2026.12.1` (8–9 Dec 2026) — `GSQ-RCO IQ3_S`, `STRATA_IQ_NT=2`, `STRATA_NH_IQD=1` & `STRATA_Q6_RDNA_WIDE=1`:**
  - Initial CalVer Carnelian release synced to `v0.2.29` with fused `IQ2/IQ3/IQ4_XS` WMMA prefill (`6.4×` faster 4K MoE), Wave32 DPP `Q6_K` output head (`758 GB/s`, `−398 MiB` VRAM), non-temporal `IQ2/IQ3` + DFlash2 loads (`+2.0–2.3%` bit-exact), DFlash2, Loop `T=2`, and EXL3 2.68 experts. ([Details](docs/RX7900XTX.md#sync-to-upstream-v0229--gsq-rco-iq3_s-8-december-2026))

</details>

---

## Benchmarks

<p align="center">
  <img src="docs/assets/rx7900xtx-v2026.12.14-benchmarks.svg" alt="Carnelian RX 7900 XTX v2026.12.14 Benchmark Dashboard" width="100%" />
</p>

*Idle host · RX 7900 XTX (stock 327 W TDP, `940.3 GB/s` RO VRAM BW `nt` / `919 GB/s` cached) · Ryzen 7 9800X3D · 62.4 GiB DDR5 · ROCm 10.2 · `N=6` fixed greedy panel (256 tok), cold prefill (`--prompt-cache 0`).*

| Model (`GSQ-RCO IQ3_S` / `EXL3`) | Mode | Direct Decode | `<think>` Decode | Cold Prefill (4K / 16K) | VRAM Experts / Free | Long-Context Needle |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | Baseline (`v0.2.29`, `--spec 3`) | 248.2 tok/s | 263.8 tok/s | 2.67K / 4.76K tok/s | 10,240/10,240 · 4.5 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **MTP** (`blk.40`, `--spec 5`) | 292.5 tok/s *(pk 346.7)* | **311.7 tok/s** *(pk 334.8)* | **5.00K** *(5.71K‡)* / 6.21K tok/s | 10,240/10,240 · 5.1 GiB | — |
| **Qwen4-35B-A3B** + `Q8_0` n-gram | **DFlash2 Q8** (`--spec 6`) | **301.9 tok/s** *(pk **351.4**)* | **302.3 tok/s** *(pk 349.4)* | 4.90K *(5.71K‡)* / **6.24K** tok/s* | 10,240/10,240 · **5.3 GiB** | **64K & 250K PASS** |
| **Qwen4-35B-A3B** (`32K int8 KV`) | **Concurrent** (`--batch 10` / `16`) | **645.7 tok/s** *(B=10, 64.6/usr)* | **755.0 tok/s** *(B=16, 47.2/usr)* | `15.49 ms` / `21.19 ms` window | 100% / 99.9% VRAM | **+49–57%** vs stock |
| **Flash-Next 125B** (`IQ3_S`) | Baseline (`v0.2.29`, `--spec 6`) | 122.4 tok/s | — | 2.18K / 3.52K tok/s | 8,600/24,576 · 0.67 GiB | — |
| **Flash-Next 125B** (`IQ3_S`) | **MTP** (`--spec 5`) | 134.4 tok/s *(pk 147.3)* | 128.0 tok/s *(pk 149.9)* | **2.10K / 3.40K** tok/s* | 8,925/24,576 · 0.81 GiB | — |
| **Flash-Next 125B** (`IQ3_S`) | **DFlash2 Q4** (`--spec 6`) | **143.5 tok/s** *(pk 155.4)* | **133.3 tok/s** *(pk **166.3**)* | 1.95K / 3.10K tok/s | **9,194**/24,576 · 0.65 GiB | **64K PASS** |
| **Flash-Next 125B** (`EXL3 2.68`) | **DFlash2 Q4** (`--spec 6`) | **149.1 tok/s** *(pk **166.9**)* | — | **2.32K** / 2.87K tok/s | **11,641**/24,576 · 0.76 GiB | — |

*\*Opt-in `STRATA_GDN_CHUNKED=1` lifts Qwen4-35B prefill to **5.31K / 6.74K tok/s** (**99.0%** of the 6.81K practical ceiling) and Flash-Next MTP to **2.17K / 3.57K tok/s** (kept opt-in to hold default 4K KLD low). ‡Qwen4 4K first prompt pays a one-time ~70 ms lazy Tensile code-object load for PR #8's 62-row hipBLASLt table; every subsequent unique cold 4K prompt (`--prompt-cache 0`) hits **5.71K tok/s**.*

**Quality gates** (vs untouched `v0.2.29` baseline):
- **Qwen4-35B:** bit-identical first-token logits on all 12 Phase C prompts vs pre-sync `v0.2.29` · PPL `3.780 → 3.764` (`-0.42%`, 97.1% top-1) · 64K needle `6,286 pf / 387.7 dec` & 250K `int8` KV needle `5,592 pf / 322.0 dec` (both 2/2 PASS).
- **Flash-Next 125B:** `12/12` (100%) full-vocab top-1 match · short mean KLD `0.00010` · PPL `3.825 → 3.837` (`+0.31%`, 95% CI `[-1.22%, +1.87%]`) · **48/48 bit-exact** `STRATA_CPU_PARITY=1` placement parity (`8000` vs `2000` slots) on both `IQ3_S` and `EXL3 2.68` · 64K KV-streaming needle `3,587 pf / 116.8 dec` (2/2 PASS).

---

## NemoChonk-Nano-95B-A7B-Ultra

*RX 7900 XTX (`gfx1100`, 24 GiB) · Ryzen 7 9800X3D · 62 GiB DDR5 · `NemoChonk-Nano-95B-A7B-Ultra.strata` (`47.22 GiB`, `42.20 GiB` routed experts) + `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.09 GiB` VRAM loaded) · `build-nc-hip/strata-nemochonk` (`--ctx 32768 --ram-gib 26.0`, `NCX_PAGEABLE_RAM_GIB=4`, `MemoryMax=40G MemorySwapMax=0`).*

| Profile | VRAM Cap | `spec2` Plain / DMTP-5 (`8/8` id) | Cold Prefill (`4K` / `16K`) | Decode `200` (`ssd` reads) | Peak Card VRAM / GTT |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Stock baseline** *(paired)* | `22.5 GiB` | `66.2` / `87.5 tok/s` *(`n=10`, `85.3–89.5`)* | `1,589.2` / `1,769.7 tok/s` *(`n=3`)* | `69.28 tok/s` *(`1,336`)* | `22.84–22.87G` / — |
| **Stock baseline** *(`23.5G`)* | `23.5 GiB` | `67.9` / `93.3 tok/s` *(`n=2`)* | `1,609.0` / `1,782.1 tok/s` *(`n=2`)* | `69.87 tok/s` *(`1,092`)* | `23.78–23.79G` / `0.22–0.23G` |
| **Built-in bit-exact defaults** *(zero perf env)* | `22.5 GiB` | **`69.2` / `95.6 tok/s`** *(`+9.3%`, `n=1`)* | **`1,829.8`** *(`+15.1%`)* / **`2,032.9`** *(`+14.9%`)* | **`70.58 tok/s`** *(`861`, `-35.6%`)* | `22.80–22.85G` / `0.21G` |
| **Built-in bit-exact defaults** *(zero perf env)* | `23.5 GiB` | **`68.3` / `100.5 tok/s`** *(`+7.7%`, `n=1`)* | **`1,868.2`** *(`+16.1%`)* / **`2,050.5`** *(`+15.1%`)* | **`71.67 tok/s`** *(`692`)* | `23.75–23.79G` / `0.22–0.23G` |
| **Built-in bit-exact defaults** *(sysfs auto cap)* | `auto` (`23.45`) | `61.0` / `82.4 tok/s` *(cold load `28.1s`, `n=1`)* | **`1,875.2`** / **`2,050.6 tok/s`** | **`71.25 tok/s`** *(`693`)* | `23.74–23.77G` / `0.22–0.23G` |
| *Opt-in non-bit-exact* (`MX_U4=3`, decode-only) | `23.5 GiB` | `70.8` / `99.8` *(`n=3`*, pk `103.1`) · `PG=0`: **`71.8` / `103.4`** *(`n=1`)* | `1,611.8` / `1,781.8 tok/s` *(`n=2`)* | `71.61 tok/s` *(`783`)* | `23.75–23.84G` / `0.22–0.23G` |
| *Opt-in non-bit-exact* (full prefill + decode) | `22.5 GiB` | `70.0` / `97.1 tok/s` *(recheck, `n=1`)* | **`2,300.1`** *(`+44.7%`)* / **`2,865.7`** *(`+61.9%`, `n=3`)* | `70.34 tok/s` *(`1,011`)* | `22.95–22.98G` / — |
| *Opt-in non-bit-exact* (`STAGE=192`, `n=1`) | `22.5 GiB` | — | **`2,427.6`** *(`+52.8%`)* / `2,845.3 tok/s` *(`+60.8%`)* | `69.90 tok/s` *(`1,019`)* | `22.95G` / — |
| *Opt-in non-bit-exact* (full prefill + decode) | `23.0 GiB` | `70.5` / `98.2 tok/s` *(recheck, `n=1`)* | **`2,336.2`** *(`+47.0%`)* / **`2,881.2`** *(`+62.8%`, `n=1`)* | `71.37 tok/s` *(`885`)* | `23.37G` / — |

- **Built-in bit-exact defaults** (discrete RDNA3 `gfx110*`; `NCX_HIP_ACT_SKIP=1` on all HIP; `0.0` `max_dv` / `max_dl` across `12,666` `golden` positions, `8/8` `gen` exact match, env overrides preserved): `NCX_EARLY=1`, `NCX_HIP_DEDUP=0`, `NCX_HIP_ACT_SKIP=1`, `NCX_HIP_BUCKET=0`, `NCX_HIP_W1_RPT=8`, `NCX_PP_STAGE=128` *(borrows from hot pool, 0 extra VRAM)*, and `NCX_MTP_DUAL=1` *(`draft 0.97 → 0.82 ms`, `8/8` greedy identical)*.
- **Automatic VRAM cap (Linux discrete `gfx110*`):** When `--vram-gib` is omitted, `strata-nemochonk` matches `PCI_SLOT_NAME` in `/sys/class/drm/card*/device/mem_info_vram_{used,total}` (since `hipMemGetInfo` ignores desktop VRAM on `amdgpu`) and caps to real free VRAM (falling back to `23.5 GiB` on 24 GiB cards if sysfs is unavailable). Explicit `--vram-gib` always overrides.
- **Opt-in non-bit-exact flags** (off by default — alter logits): `NCX_HIP_MX_U4=3` *(128-bit `uint4` MXFP4 `int32` dp4a, `top1_mis=1`, `max_dv=1.039`)*, `NCX_PP_CHUNK=8192` *(`top1_mis=183`)*, `NCX_HIP_GDP_WY=1 NCX_HIP_GDP_WY_CH=64 NCX_HIP_WY_FUSE=1` *(Wave32 BF16 WMMA chunked WY, `+56.6 MiB` lazy workspace, `top1_mis=296`)*, and `NCX_HIP_MQA_WMMA=1` *(Wave32 BF16 WMMA 4-warp MQA, `top1_mis=291`)*. At `23.5 GiB` with a desktop open, pass `NCX_HIP_GDP_WY_CH=32` (`+28.3 MiB`) or `--vram-gib 23.0`.

<details>
<summary><b>NemoChonk-Nano-95B-A7B-Ultra run notes, memory safety &amp; caveats</b></summary>

- **Run with a systemd memory cap on 62 GiB hosts** (prevents zram thrash / desktop OOM; keep host RAM + GTT ≤ ~45 GiB):
  ```bash
  NCX_PAGEABLE_RAM_GIB=4 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve \
    --model /path/to/NemoChonk-Nano-95B-A7B-Ultra.strata \
    --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
    --ctx 32768 --ram-gib 26.0
  ```
- **Variance & outliers:** `spec2` (`prompts_chat8.json`) and `bench` (`prompts_bench.json`) are local Tekken v15 prompt suites; occasional host/NVMe stalls occur on this 62 GiB machine (included in `n=3` `v235_best_pg4` median `99.8`, which has a `53.2 / 70.9` outlier, and the `61.0 / 82.4` cold-load `auto` run). Wait ~2 s between back-to-back runs so `amdgpu` finishes freeing VRAM before the next sysfs auto-cap probe.
- **Desktop launcher note:** Strata's model catalog enables `NemoChonk-Nano-95B-A7B-Ultra` + `DMTP-5` on Linux HIP `gfx1100`, but the launcher resolves the signed `component:strata-nemochonk` binary and passes `--vram-gib` = `card_gib - 0.35` — invoke your local `build-nc-hip/strata-nemochonk` directly until these changes are packaged.
- **Full architecture & CUDA/multi-GPU reference:** [docs/NEMOCHONK.md](docs/NEMOCHONK.md).

</details>

---

## NemoChonk-Nano-95B-A7B GSQ-RCO-IQ3_S

*RX 7900 XTX (`gfx1100`, 24 GiB) · Ryzen 7 9800X3D · 62 GiB DDR5 · `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (`37.22 GiB`, `3.25 bpw`, `33.16 GiB` IQ3/IQ2 routed experts, `0` SSD reads inside `--ram-gib 26.0`) + `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.09 GiB` VRAM loaded) · `build-nc-hip/strata-nemochonk` (`--ctx 32768 --ram-gib 26.0`, `NCX_PAGEABLE_RAM_GIB=0`, `MemoryMax=40G MemorySwapMax=0`).*

| Profile | VRAM Cap | `spec2` Plain / DMTP-5 (`8/8` id) | Cold Prefill (`4K` / `16K`) | Decode `200` (`hit` / `ssd`) | Peak Card VRAM / GTT |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Stock baseline** *(paired `n=3` med)* | `22.5 GiB` | `86.2` / `140.4 tok/s` *(`138.4–141.1`)* | `1,779.9` / `1,857.3 tok/s` | `88.14 tok/s` *(`93.6%` / `0`)* | `23.26G` / `0.09G` |
| **Stock baseline** *(pre-fix auto)* | `auto` | `87.0` / `140.0 tok/s` | `1,401.4` / `1,129.4 tok/s` *(GTT spill)* | `84.50 tok/s` *(`95.0%` / `0`)* | `23.59G` / `0.34G` |
| **Built-in bit-exact defaults** *(`v2026.12.14`, Tree DMTP-5)* | `22.5 GiB` | **`108.9` / `163.8 tok/s`** *(`+16.7%`, `8/8` id, `19` tree cyc)* | **`1,906.3`** *(`+7.1%`)* / **`2,021.6`** *(`+8.8%`)* | **`112.42 tok/s`** *(`+27.5%`, `93.6%` / `0`)* | `23.23G` / `0.10G` |
| **Lossless Tree DMTP-5 `T=0.7 top_p=0.95`** *(`v2026.12.14`)* | `22.5 GiB` | `112.1` plain → **`149.1 tok/s`** *(`max 186.6`, **`1.33×`**, `TV=0`)* | — | — | `23.23G` / `0.10G` |
| **Continuous Batching `--parallel 4 / 8 / 16`** *(`v2026.12.14`, `gen=128`)* | `22.5 GiB` | `B=4: 244.3` · `B=8: 303.6` *(`g64: 334.1`, `8/8` exact)* · **`B=16: 372.7 tok/s`** | — | `p95 20.6 / 32.6 / 50.0 ms` *(`92.9%` hit)* | `23.22G` / `0.10G` |
| **Built-in bit-exact defaults** *(auto reserve fix)* | `auto` | **`108.5` / `164.6 tok/s`** *(`+17.6%`, `7,494` slots)* | **`1,898.1`** *(`+35.4%`)* / **`2,010.1`** *(`+78.0%`)* | **`112.28 tok/s`** *(`+32.9%`, `94.1%` / `0`)* | `23.25G` / `0.19G` |
| *Opt-in non-bit-exact* (`WY + MQA + PP8K`, `n=3`) | `22.5 GiB` | **`109.6` / `165.7 tok/s`** *(`+27.1%` / `+18.0%`)* | **`2,440.9`** *(`+37.1%`)* / **`2,841.2`** *(`+53.0%`)* | **`113.37 tok/s`** *(`+28.6%`, `94.6%` / `0`)* | `23.31G` / `0.09G` |
| *Opt-in non-bit-exact* (`WY + MQA + PP8K`, `n=1`) | `auto` | — | **`2,445.0`** / **`2,906.8 tok/s`** | **`112.57 tok/s`** *(`94.0%` / `0`)* | `23.28G` / `0.18G` |

- **Built-in bit-exact `gfx1100` kernels (`1,600 / 1,600` greedy tokens identical to stock across `prompts_chat8`, `8/8` `spec2` identical, `0` register spills across all modified kernels):**
  - `ncx_hip_iq.cuh`: Wave32 half-wave `load_iq_ifrag` split (`hh=0/1` + `__shfl_xor_sync(..., 16)`), 3-bucket `NT_M ∈ {1,2,4}` + `RPT` (`0` W2 WMMA stack spills), superblock header hoisting, aligned `uint2`/`uint16` loads + `Q4_K` `sa` hoist, 1-barrier full-K LDS staging (`k_gemv_iq_fullk_hip` & `k_gdp_in_iq6_fullk_hip`), and `iq3s_grid` / `iq3xxs_grid` LDS LUT caching across expert `W1`/`W2` decode & prefill.
  - `ncx_kernels.{hpp,cu}` & `ncx_main.cu`: fused 6-way HIP GDP `w_in` (`NCX_HIP_IQ6`, collapsing 192–224 launches to 32), `prebaked` `use_wstep` for GGUF (`ws_div_add` preserving single-`fdiv` + `fadd` parity across `NREADS==2`), `Spec2::measured()` EMA spike clamp, and a Linux discrete HIP `1.05 GiB` `auto`-VRAM reserve floor (`NCX_HIP_RESERVE_MIB` override) eliminating `amdgpu` TTM GTT spill.
  - `nc_kernels.{cuh,cu}` & `nc_trunk_fused.inc`: bit-exact fused `nc_bf16_gate_down` (`22` VGPRs), `nc_bf16_linear_multi` (`24` VGPRs), and `M=1..8` `nc_rmsnorm_up_fused_m` (`29–59` VGPRs for `M=1..4`, regression-tested in `nc_unit_test` with `byte_diff=(0,0,0)`).
- **32K Long-Context Needle Gate (`29,648` tokens inside `--ctx 32768`, passkey `AMBER-FALCON-73914` at ~15K depth):** **PASS** on all three — `stock` `16.36s` (`1,812 tok/s`), bit-exact default at `auto` VRAM `15.27s` (`1,941 tok/s`, **100% bit-exact with stock**, `23.22G` VRAM / `0.18G` GTT), and opt-in stack at `auto` VRAM `10.50s` (`2,824 tok/s`, `+55.8%`, `23.28G` VRAM / `0.18G` GTT), all recalling `AMBER-FALCON-73914` cleanly with `0` swap increase.

<details>
<summary><b>NemoChonk-Nano-95B-A7B GSQ-RCO-IQ3_S run commands &amp; opt-in prefill flags</b></summary>

- **Bit-exact default (live `auto` VRAM cap, zero GTT spill, zero SSD reads):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
    --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
    --ctx 32768 --ram-gib 26.0
  ```
- **Bit-exact continuous batching (`--parallel 1..16`, `B=8: 303.6` / `B=16: 372.7 tok/s`, 100% per-slot exact vs serial `B=1`):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve --parallel 8 \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
    --ctx 32768 --ram-gib 26.0
  ```
- **Opt-in max-prefill stack (non-bit-exact BF16 WMMA — `2,445 / 2,907 tok/s` `4K / 16K` at `auto` VRAM, `8/8` `spec2` self-identical, 32K needle PASS):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 NCX_HIP_GDP_WY=1 NCX_HIP_WY_FUSE=1 NCX_HIP_MQA_WMMA=1 NCX_PP_CHUNK=8192 \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
    --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
    --ctx 32768 --ram-gib 26.0
  ```

</details>

---

## NemoChonk-Nano-95B-A7B Uncensored GSQ-RCO-IQ3_XXS

*RX 7900 XTX (`gfx1100`, 24 GiB) · Ryzen 7 9800X3D · 62 GiB DDR5 · `Abiray/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf` (`34.66 GiB`, `3.00 bpw`, `30.49 GiB` IQ3/IQ2 routed experts with `39.3%` `IQ2_*` and `72` `Q8_0` dense residual writers, `0` SSD reads inside `--ram-gib 26.0`) + `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.10 GiB` VRAM loaded) · `build-nc-hip/strata-nemochonk` (`--ctx 32768 --ram-gib 26.0`, `NCX_PAGEABLE_RAM_GIB=0`, `MemoryMax=40G MemorySwapMax=0`).*

| Profile | VRAM Cap | `spec2` Plain / DMTP-5 (`8/8` id) | Cold Prefill (`4K` / `16K`) | Decode `200` (`hit` / `ssd`) | Peak Card VRAM / GTT |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Stock upstream `v0.2.43`** | `22.5 GiB` | `91.5` / `155.5 tok/s` *(`tau 2.28`)* | `1,776.2` / `1,883.7 tok/s` | `90.60 tok/s` *(`96.6%` / `0`)* | `23.50G` / `0.11G` |
| **Carnelian `v2026.12.11`** *(paired `n=3` med)* | `22.5 GiB` | `115.5` / `180.6 tok/s` *(`tau 2.25`)* | `1,898.8` / `2,020.9 tok/s` | `114.89 tok/s` *(`96.6%` / `0`)* | `23.41G` / `0.23G` |
| **Built-in bit-exact defaults** *(`v2026.12.14`, Tree DMTP-5)* | `22.5 GiB` | **`116.9` / `184.4 tok/s`** *(`+27.8%` / `+18.6%`, `8/8` id, `26` tree cyc)* | **`1,913.1`** *(`+7.7%`)* / **`2,033.0`** *(`+7.9%`)* | **`116.16 tok/s`** *(`+28.2%`, `96.6%` / `0`)* | `23.26G` / `0.10G` |
| **Lossless Tree DMTP-5 `T=0.7 top_p=0.95`** *(`v2026.12.14`)* | `22.5 GiB` | `115.1` plain → **`165.9 tok/s`** *(`max 209.3`, **`1.44×`**, `TV=0`, `seed`-exact)* | — | — | `23.26G` / `0.10G` |
| **Continuous Batching `--parallel 4 / 8 / 16`** *(`v2026.12.14`, `gen=128`)* | `22.5 GiB` | `B=4: 246.0` · `B=8: 338.2` *(`T=0.7: 340.8`)* · **`B=16: 436.4 tok/s`** *(`g64: 455.2`, `16/16` exact)* | — | `p95 19.2 / 28.9 / 40.0 ms` *(`94.4%` hit)* | `23.22G` / `0.10G` |
| **Built-in bit-exact defaults** *(live `auto` VRAM)* | `auto` | **`116.4` / `182.8 tok/s`** *(`D=4: 184.0`, `7,996` slots)* | **`1,904.1`** / **`2,033.8 tok/s`** | **`115.99 tok/s`** *(`96.5%` / `0`)* | `23.25G` / `0.23G` |
| *Opt-in non-bit-exact* (`WY + MQA + PP8K`, `n=3`) | `22.5 GiB` | — | **`2,466.9`** *(`+38.9%`)* / **`2,881.4`** *(`+53.0%`)* | `115.70 tok/s` *(`96.3%` / `0`)* | `23.48G` / `0.23G` |
| *Opt-in non-bit-exact* (`WY + MQA + PP8K`, `n=1`) | `auto` | — | **`2,514.8`** / **`2,868.8 tok/s`** | `115.42 tok/s` *(`96.2%` / `0`)* | `23.28G` / `0.23G` |

- **Bit-exact `gfx1100` kernels added in `v2026.12.12` (`1,600 / 1,600` greedy tokens identical to both stock `v0.2.43` and `v2026.12.11` across `prompts_chat8`, `8/8` `spec2` identical, `0` VGPR spills):**
  - `ncx_hip_iq.cuh`: LDS LUT caching (`s_grid`, 64-bit loads) for `DC_IQ2_XXS` (`2 KiB`), `DC_IQ2_XS` (`4 KiB`), and `DC_IQ2_S` (`8 KiB`) across routed-expert DP4A (`w1`/`w2`), WMMA prefill (`w1_wmma`/`w2_wmma`), and `k_gemv_iq_fullk_hip` + `DC_IQ2_XS` WMMA superblock-header hoisting (`x_w2` **`-8.0%`** GPU time); plus template-specialized vectorized `k_decode_iq_mat_hip<CODE, OutT>` (`27` VGPRs, 128-bit `uint4` BF16 stores across all 16 codecs, **`+4.5%`** opt-in 4K prefill). Also improves `IQ3_S` (`spec2 161.4 → 163.8 tok/s`, `bench dec 112.3 → 113.4 tok/s`).
- **32K Long-Context Needle Gate (`29,648` tokens inside `--ctx 32768`, passkey `AMBER-FALCON-73914` at ~15K depth, live `auto` VRAM, `0` SSD reads):** **PASS** on both bit-exact default (`15.20s` / `1,950.3 tok/s`, `22.32G` READY) and opt-in WMMA prefill (`10.61s` / `2,793.6 tok/s`, `1.43×` faster), recalling `AMBER-FALCON-73914` cleanly.

<details>
<summary><b>NemoChonk-Nano-95B-A7B Uncensored GSQ-RCO-IQ3_XXS run commands &amp; opt-in flags</b></summary>

- **Bit-exact default (live `auto` VRAM cap, `0` SSD reads; add `NCX_MTP_DEPTH=4` for `184.0–184.7 tok/s` bit-exact DMTP-5):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 NCX_MTP_DEPTH=4 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
    --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
    --ctx 32768 --ram-gib 26.0
  ```
- **Bit-exact continuous batching (`--parallel 1..16`, `B=8: 338.2` / `B=16: 436.4–455.2 tok/s`, `16/16` bit-exact vs serial `B=1`):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve --parallel 16 \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
    --ctx 32768 --ram-gib 26.0
  ```
- **Opt-in max-prefill stack (non-bit-exact BF16 WMMA — `2,515 / 2,869 tok/s` `4K / 16K` at `auto` VRAM, 32K needle PASS):**
  ```bash
  NCX_PAGEABLE_RAM_GIB=0 NCX_MTP_DEPTH=4 NCX_HIP_GDP_WY=1 NCX_HIP_WY_FUSE=1 NCX_HIP_MQA_WMMA=1 NCX_PP_CHUNK=8192 \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 -- \
    ./build-nc-hip/strata-nemochonk --serve \
    --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-IQ3_XXS.gguf \
    --dmtp5 /path/to/NemoChonk-Nano-95B-A7B-DMTP5.strata \
    --ctx 32768 --ram-gib 26.0
  ```

</details>

---

## Muse-Glimmer 1.5 30B

*RX 7900 XTX (`gfx1100`, 24 GiB) · Ryzen 7 9800X3D · 62 GiB DDR5 · `build-glimmer-hip/strata-glimmer` (zero BLAS) + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (`1.74 GiB`) · `--ctx 32768 --temp 0` (`chat8` × 200 gen, `MemoryMax=40G MemorySwapMax=0`).*

| Model | Mode | `chat8` Dec Med (Max) | `tau` | `pp4k` | `pp16k` | Peak Card VRAM / GTT | Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Ora-3.1bpw` (`10.00 GiB`, `+2.68G` repacked) | Plain (`T=1`, `bec051814` → `v2026.12.15`) | `53.16` → **`57.71`** (`66.17`) tok/s *(`+8.6%`)* | `1.088` | `1,550.5` → **`1,606.3`** | `1,568.0` → **`1,587.1`** | `15.73G` / `0.07G` | `1/1` pp exact |
| `Ora-3.1bpw` + DFlash-2 `Q4_K` (`k=15`) | Baseline (`bec051814`) | `100.87` (`183.70`) tok/s | `3.571` | — | — | `17.96G` / `0.07G` | ref |
| `Ora-3.1bpw` + DFlash-2 `Q4_K` (`k=15`) | **v2026.12.15** *(Aux DAG + K1/M1 + Split-K + Fused Attn/Norm)* | **`110.05`** (`193.38`) tok/s *(`+9.1%`)* | `3.636` | `pp 665.7` *(+42%)* | `tgt 28.35 ms/r` | `18.10G` / `0.09G` | `0` NaN · `0` spills |
| `Ora-3.1bpw` (`--ctx 8192`, paged `C=1..64`) | **v2026.12.15** *(Paged continuous batching, `HIP Graph`)* | **`955.5`** *(C=32: `791.5`, C=16: `561.5`)* tok/s *(`+41.5%`)* | — | `T=0.7: 944.4` *(`+50.7%`)* | `par: 1,013.4` *(`+41.9%`)* | `18.72G` / `0.06G` | `64/64` par exact |
| `UD-Q4_K_XL` (`14.60 GiB`, pure `Q4_K`) | Plain (`T=1`) | `49.57` (`52.02`) tok/s | `1.078` | — | — | `16.69G` / `0.09G` | ref |
| `UD-Q4_K_XL` + DFlash-2 `Q4_K` (`k=15`) | Baseline | `83.85` (`158.91`) tok/s | `3.563` | `1,204.9` | `1,149.7` | `18.74G` / `0.07G` | ref |
| `UD-Q4_K_XL` + DFlash-2 `Q4_K` (`k=15`) | `v2026.12.13` *(prefill + `uint4` + split-8)* | `85.70` (`160.28`) tok/s | `3.563` | `1,567.1` | `1,566.2` | `19.47G` / `0.10G` | `8/8` · 0-bit |
| `UD-Q4_K_XL` + DFlash-2 `Q4_K` (`k=15`) | **v2026.12.14** *(K2 + Multi + Fused FFN + Pipe BF16)* | **`95.70`** (`176.67`) tok/s *(`+11.7%`)* | `3.563` | **`1,569.9`** *(`+30.3%`)* | **`1,570.8`** *(`+36.6%`)* | `19.47G` / `0.12G` | **`8/8` · 0-ULP** |
| `GSQ-RCO-IQ3_S` (`12.51 GiB`, `+2.13G` repacked) | Plain (`T=1`) | `51.34` (`56.53`) tok/s | `1.065` | — | — | `15.54G` / `0.08G` | ref |
| `GSQ-RCO-IQ3_S` + DFlash-2 `Q4_K` (`k=15`) | Baseline | `79.60` (`163.12`) tok/s | `3.419` | `1,284.9` | `1,235.2` | `17.86G` / `0.06G` | ref |
| `GSQ-RCO-IQ3_S` + DFlash-2 `Q4_K` (`k=15`) | `v2026.12.13` *(FP16 KV / `--kv nvfp4`)* | `79.99` (`163.50`) tok/s | `3.419` | `1,583.1` *(NVFP4: `1,569.8`)* | `1,576.1` | `17.64G` / `0.10G` | `8/8` · 0-bit |
| `GSQ-RCO-IQ3_S` + DFlash-2 `Q4_K` (`k=15`) | **v2026.12.14** *(K2 + Multi + Fused FFN + Pipe BF16)* | **`83.07`** (`170.13`) tok/s *(`+3.9%`)* | `3.419` | **`1,589.9`** *(NVFP4: **`1,574.2`**)* | **`1,578.7`** *(`+27.8%`)* | `17.61G` / `0.10G` | **`8/8` · 0-ULP** |
| `GSQ-RCO-IQ3_S` (`--serve --parallel 64`) | **v2026.12.14** *(GPU sampled `C=64, T=0.7`)* | **`697.6`** *(C=32: `664.1`)* tok/s | — | `p99 ITL 569.1 ms` *(10.6×)* | `load 1.36 s` *(2.0×)* | `100% VRAM` | **100% bit-exact** |

- **Notes:** All three quantizations fit 100% in VRAM on a single 24 GiB RX 7900 XTX (`GLIMMER_IQ_REPACK=1` adds `+2.68 GiB` on `Ora-3.1bpw` (`297/297` mats) and `+2.13 GiB` on `IQ3_S`, speeding up DFlash-2 verify vs `REPACK=0`). In `v2026.12.15` (`d9aee3267`), concurrent `aux_streams` `Q || K || V || Gate` and `ffn_gate || ffn_up` DAGs, single-unpack `k_hip_wmma_q256_m1` + Split-K (`N <= 6656`), fused GQA split-reduce→gate→Q8_1 and deferred Split-K residual-RMSNorm, zero-copy GPU superblock embedding gather, and double-buffered paged GQA lift `Ora-3.1bpw` to **`110.05 tok/s`** DFlash-15 median (**`193.38`** peak, `+9.1%`), **`57.71 tok/s`** plain `T=1` (`+8.6%`), and **`955.5 tok/s`** `C=64` diverse `chat8` (**`944.4`** at `T=0.7`, **`1,013.4`** parity, **`+41.5%`**, `p95 68.3 ms`, `0` VGPR spills across all `1,475` kernels), while also boosting cross-quant `C=64` concurrency to **`881.8 tok/s`** on `GSQ-RCO-IQ3_S` (`+38.0%`) and **`847.6 tok/s`** on `UD-Q4_K_XL` (`+77.8%`). In `v2026.12.14`, `K_STEP=2` contiguous-pair `uint4` WMMA (`k_hip_wmma_q256_k2_t16`), single-launch Multi-Output Q+K+V+Gate / Draft Q+K+V (`k_hip_wmma_q256_k2_multi_t16`), single-launch Fused FFN Gate+Up→SwiGLU→Q8_1 (`k_hip_wmma_ffn_swiglu_q8_*` / `up_swiglu_q8`), and branch-free double-buffered `k_hip_wmma_dense_smallm_pipe` (`580+ GB/s`, `6.3×` on DFlash-2 `conv_proj`) lift `UD-Q4_K_XL` DFlash-2 decode by **`+11.7%` (`85.70 → 95.70 tok/s`)** and `IQ3_S` by **`+3.9%` (`79.99 → 83.07 tok/s`)** with **0-ULP bit-exact `8/8` parity** (`449` and `468` rounds exact) and **0 VGPR spills**. Without a drafter (paired solo C-C-C), `pp4k` / `pp16k` hit **`1,599.4 / 1,574.7 tok/s`** on `IQ3_S` (`+22.5% / +22.9%`) and **`1,575.6 / 1,562.8 tok/s`** on `UD-Q4_K_XL` (`+24.7% / +26.4%`) — **86–88%** of the 327 W BF16 ceiling, with **12/12 SHA-256 byte-exact** teacher-forced logits. `pp4k` / `pp16k` benchmarks use repeating prose (`suffix 126/126`, lifting Wide-64 suffix decode to `554.6 / 461.9` on `IQ3_S` and `425.2 / 367.4 tok/s` on `UD-Q4_K_XL`).

---

## Where the Time Goes

<p align="center">
  <img src="docs/assets/rx7900xtx-bottleneck-anatomy.svg" alt="Carnelian Per-Stage VRAM Bandwidth and Flash-Next Window Anatomy" width="100%" />
</p>

| What Carnelian enables by default on `gfx1100` | Scope | Effect |
| --- | --- | --- |
| `STRATA_NH_IQD=1` | `q4_lite` | Fuses `IQ2/IQ3/IQ4_XS` 256-superblock `down` in `native_h11p_kernel` (**39/40 layers**, 4K MoE **6.4×** faster) |
| `STRATA_Q6_RDNA_WIDE=1` | Both | Routes ≥100K `Q6_K` heads to Wave32 DPP `rdna_q6k_mmvq` (`0.81 → 0.55 ms` = `758 GB/s`, **80.6% BW**, **−398 MiB** VRAM); keeps small MTP heads packed |
| `STRATA_HIP_WAVE32_KERNELS=ON` *(build default on `gfx1100`)* | Both | RDNA3 DPP butterflies (`permlanex16` + `update_dpp`), 1-cycle `v_perm_b32`/`v_mul_i32_i24` sign & scale math, and LDS-only staging barriers (`+0.8–1.3%` bit-exact across Qwen4 & Flash-Next, `48/48` CPU/GPU parity) |
| `STRATA_IQ_NT=2` + `STRATA_DF2_NT=1` | `q4_lite` | Wide unaligned non-temporal loads + SWAR sign negation (`iq2_swar_neg`, halves `IQ3_S`/`IQ3_XXS` LDS grids) for `IQ2/IQ3` MoE decode + non-temporal DFlash2 Q8 weight loads (**+2.0–2.3%**, 24/24 bit-exact) |
| `STRATA_SH_STREAM=1` + `STRATA_SIDE_MIXER=2` | `q4_lite` | Overlaps shared expert & mixer side branches across all 96 CUs (`+8.3%` bit-exact; kept off on partial-residency Flash-Next) |
| `STRATA_ATTN_PRE75=1` + `STRATA_DF_PLE=1` + `STRATA_PF_LEAN_ISSUE=1` + `STRATA_ONE_TOKEN_COMMIT=1` | `q4_lite` | Bit-exact decode & `Q8_0` n-gram PLE overlap (`+1.5%` stacked) |
| `STRATA_QFUSE_HC_LOCAL=0` + `STRATA_ATTN_LANECELL=0` + `STRATA_PF_HCDOWN=1` | `flash_next` | 160-block wide HC kernel across 96 CUs (`+2.3%` bit-exact decode, `+1.8%` 16K prefill) |

*Disable all matrix-core/fast defaults with `STRATA_GFX11_WMMA_DEFAULTS=0` or every RDNA3 switch with `STRATA_GFX11_DEFAULTS=0`.*

---

## Quick Start

### Requirements

| Component | Recommended |
| --- | --- |
| **GPU** | AMD Radeon **RX 7900 XTX** (`gfx1100`, 24 GB) — other GPUs should use [upstream Strata](https://github.com/Niko1221/Strata) |
| **RAM** | 64 GB DDR5 for `IQ3_S` (~11 GB less with EXL3 experts; Qwen4-35B fits 100% in VRAM + 21 GB RAM for `Q8_0` n-gram) |
| **CPU** | x86-64 with AVX2 (**AVX-512** on Zen 4/5 for CPU parity build & EXL3) |
| **OS / Stack** | Linux · ROCm 10.2 · ~80 GB free SSD space |

### Option A — Automated setup with an AI coding agent

Paste into Claude Code, Codex, Antigravity, Cursor, or OpenCode (full runbook: **[docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)**):

```text
Clone https://github.com/android-imdad/Carnelian.git and follow docs/AGENT_SETUP.md to build Carnelian for my RX 7900 XTX, download and prepare Qwen4-35B-A3B with DFlash2 Q8, and start + verify the server on port 8080.
```

### Option B — Build from source

```bash
git clone https://github.com/android-imdad/Carnelian.git && cd Carnelian
./setup.sh   # downloads model & base config

# Qwen4-35B-A3B (q4_lite — includes DFlash2 & optional Loop support)
cmake -S engine -B build-q4-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-q4-hip --target strata -j$(nproc)

# Qwen3.8-Flash-Next 125B (add -DSTRATA_SWIGLU_SEXP to CMAKE_HIP_FLAGS for CPU/GPU parity)
cmake -S engine -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  "-DCMAKE_HIP_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
cmake --build build-hip --target strata -j$(nproc)
```

Serve via `./setup.sh` (OpenAI API at `/v1`, Anthropic API at `/v1/messages` on `127.0.0.1:8080`), or run `./bench.sh` to measure your card.

---

## Recommended Settings

All core `gfx1100` kernel flags are **on by default**. Point `"exe"` in your `strata-*.json` config at your built binary and add the drafting args below:

| Model / Profile | Key `args` | Key extra `env` |
| --- | --- | --- |
| **Qwen4-35B** · DFlash2 *(best direct)* | `--kv int8 --max-context 262144 --draft dflash2 --draft-model dflash2-qwen4-q8.pack --draft-tap block-input --draft-fallback none --spec 6 --draft-cap 6 --spec-min-p 0 --draft-conf 0.40 --lookup-chain 3 --mtp-draft-vocab draft_vocab_en.bin` | `STRATA_HIPBLASLT_TUNING` |
| **Qwen4-35B** · MTP *(best `<think>`)* | `--kv int8 --max-context 262144 --mtp mtp-rt-native --mtp-draft-vocab draft_vocab_en.bin --spec 5 --spec-min-p 0.5` | `STRATA_HIPBLASLT_TUNING` |
| **Flash-Next 125B** · DFlash2 *(best decode)* | `--kv int8 --kv-resident 32768 --vram-reserve-mib 768 --draft dflash2 --draft-model flash-next-dflash2-q4-q4sel.pack --draft-tap output --draft-fallback none --spec 6 --draft-cap 6 --spec-min-p 0 --draft-conf 0.50 --lookup-chain 3 --mtp-draft-vocab draft_vocab_en_agent.bin` | `STRATA_CPU_PARITY=1` *(parity build)*, `STRATA_PCIE_USAGE=1`, `STRATA_PCIE_KEEP=96` |
| **Flash-Next 125B** · MTP *(best prefill)* | `--kv int8 --kv-resident 32768 --mtp rt --mtp-draft-vocab draft_vocab_en_agent.bin --spec 5 --spec-min-p 0.5 --lookup-chain 3` | Same + `STRATA_SPEC_CUM=0.5` |

> **Guardrails:** Never set `STRATA_COPY_HIP_PRIO=1` or `STRATA_FUSE_HEAD_GR=1` (breaks perplexity). Keep `STRATA_SH_STREAM` and `STRATA_SIDE_MIXER` **off** on partial-residency Flash-Next (deadlocks doorbell spin graphs `#267`). Avoid `--kv q4_0` on Qwen4-35B `IQ3_S` (`-12.9%` decode; full 262K `int8` KV already fits with `5.2 GiB` free). Upstream `v0.2.33` caps managed `gfx11` DFlash2 configs to `--spec 5` automatically; keep explicit `--spec 6 --draft-cap 6` in `"user_args"` if you prefer the wider manual window. For intermittent RX 7900 XTX `sq_intr` / KFD resets under heavy load, see the `OD_SCLK` & opt-in `STRATA_KFD_QUIET=1` note in [docs/RX7900XTX.md](docs/RX7900XTX.md).

<details>
<summary><b>Full Flash-Next env block, strict non-WMMA exact mode &amp; opt-in prefill</b></summary>

```json
"STRATA_WAIT_FUSE": "1", "STRATA_MMVQ_IL_PLAIN": "1", "STRATA_COMBINE_HITS": "1",
"STRATA_ROUTE_PUB": "1", "STRATA_WAIT_COMBINE": "1", "STRATA_PF_LEAN_ISSUE": "1",
"STRATA_PF_COPY2": "1", "STRATA_IO_THREADS": "64", "STRATA_IQ_MT_MIN": "1",
"STRATA_PCIE_USAGE": "1", "STRATA_PCIE_KEEP": "96", "STRATA_GFX11_CHUNK": "1",
"STRATA_DF_PLE": "1", "STRATA_ATTN_PRE75": "1"
```

- **Faster opt-in prefill:** add `"STRATA_GDN_CHUNKED": "1"` (`+6–8%` 16K prefill; bit-exact decode; occasional higher short/4K KLD).
- **Upstream bit-exact parity mode:** set `STRATA_GFX11_DEFAULTS=0` (disables all discrete RDNA3 and `q4_opt` defaults in one switch, matching upstream Strata bit-for-bit).
- **Strict bit-exact non-WMMA mode (matches rocBLAS):** set `STRATA_GFX11_WMMA_DEFAULTS=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0` (on Flash-Next 125B you can also add `STRATA_PF_GU_EXACT=1 STRATA_PF_PIECE=8192 STRATA_PF_DOWN_STREAMS=4`).
- **Full flag reference:** [docs/RX7900XTX.md](docs/RX7900XTX.md).

</details>

<details>
<summary><b>Optional add-ons: Stackable LoRA Adapters (PEFT &amp; GGUF), Loop Transformer (T=2) &amp; EXL3 2.68 bpw experts</b></summary>

#### Stackable LoRA Adapters (`--lora`, zero overhead when unloaded)
Carnelian supports single-pass (`T=1`) LoRA adapters in both **Hugging Face PEFT** (directory or `.safetensors` + `adapter_config.json`) and **llama.cpp `.gguf`** formats — covering all 13 dense per-layer projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`), **3D routed-expert `down_proj`** (`mlp.experts` / `ffn_down_exps`), and `lm_head`. Multiple adapters can be **stacked along the rank axis** (e.g. Pi-Agent + Uncensored/Heretic) in one fused kernel pass, with automatic fused GDN splitting, GDN V-head permutation, exact-zero pruning, HIP-graph-safe decode kernels, DFlash2/MTP compatibility, and session cache fingerprinting:

```bash
# CLI (repeatable --lora PATH[:SCALE] + optional global --lora-scale)
strata ... --lora /path/to/Qwen4-35B-A3B-Pi-Agent-LoRA --lora /path/to/Qwen4-35B-A3B-heretic-ara-lora:0.8

# Or in strata-*.json (server config):
"loras": [
  "/path/to/Qwen4-35B-A3B-Pi-Agent-LoRA",
  {"path": "/path/to/Qwen4-35B-A3B-heretic-ara-lora", "scale": 0.8}
]
```

Measured on RX 7900 XTX (`Qwen4-35B-A3B GSQ-RCO IQ3_S`, DFlash2 Q8 `--spec 6`, 6-prompt 256-tok greedy panel, `--prompt-cache 0`):

| Adapter(s) | Decode Med (Peak) | Verify / Window | Cold Prefill (4K / 16K) | Free VRAM |
| --- | ---: | ---: | ---: | ---: |
| **Baseline (no LoRA)** | **300.9 tok/s** *(350.4)* | `7.86 / 9.00 ms` | **4,941 / 6,244 tok/s** | 5,358 MiB |
| **rockerBOO Heretic v2-t38** *(r=50, dense, 69 zero-pruned)* | **281.1 tok/s** *(326.6)* | **`7.74 / 8.84 ms`** | **4,923 / 6,223 tok/s** | 5,348 MiB |
| **nchapman Heretic** *(r=2, dense + 31 3D MoE layers)* | **276.2 tok/s** *(**365.9**)* | `8.37 / 9.50 ms` | 4,863 / 6,090 tok/s | 5,278 MiB |
| **OpenUncensored** *(r=2, dense + 26 3D MoE layers)* | **259.3 tok/s** *(310.2)* | `8.23 / 9.36 ms` | 4,844 / 6,109 tok/s | 5,314 MiB |
| **Pi-Agent v5** *(r=8, 310 dense hooks)* | **264.0 tok/s** *(350.4)* | `8.36 / 9.49 ms` | 4,753 / 5,912 tok/s | 5,340 MiB |
| **Stacked: Pi-Agent v5 + rockerBOO Heretic** | **279.3 tok/s** *(341.4)* | `8.44 / 9.57 ms` | 4,727 / 5,887 tok/s | 5,330 MiB |
| **Stacked: Pi-Agent v5 + nchapman Heretic** *(dense + 3D MoE)* | **269.6 tok/s** *(357.6)* | `8.71 / 9.85 ms` | 4,669 / 5,821 tok/s | 5,260 MiB |

Details & parity checks: [docs/RX7900XTX.md](docs/RX7900XTX.md#carnelian-2026123--stackable-peft--gguf-lora-adapters-16-december-2026).

#### Loop Transformer (`Qwen4-35B-A3B`, off by default)
Carnelian enables Loop on AMD HIP GGUF (`("gguf", "hip"): True`), retains `STRATA_SIDE_MIXER=2` (`+6.9%` bit-exact), and pairs `T=2` (56 effective layers) with MTP (**156.3 tok/s**) or DFlash2 (**163.8** direct / **214.4** `<think>` / **267.5** peak tok/s on `UD-IQ4_XS`). Add `--loop on` or:
```json
"--loop-adapter", "/path/to/Qwen4-35B-A3B-Loop.safetensors", "--loop-passes", "2", "--loop-coda", "universal", "--vram-reserve-mib", "512"
```
Set `"loop_direct_t1": true` to bypass to bit-exact single-pass (`T=1`) automatically when thinking is off. See [Loop quality evaluation](docs/RX7900XTX.md#loop-transformer-quality--thinking-efficiency-evaluation).

#### EXL3 2.68 bpw Experts (`Flash-Next 125B`, `-22%` size)
Swaps the 24,576 routed experts (`50.3 → 39.5 GB`, `8,796 → 11,150` VRAM slots, **−5.2%** better code/doc PPL):
```bash
hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 2.68bpw_h6_ng8 \
  --exclude ngram_embedding.safetensors --local-dir models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8
python tools/exl3_pack.py --exl3 models/Qwen3.8-Flash-Next-exl3/2.68bpw_h6_ng8 \
  --base <iq3_s_pack> --out <exl3_pack> --check
```
Use the parity build (`build-sexp`) with `STRATA_CPU_PARITY=1` and `STRATA_PREFILL_RING=512`.

</details>

<details>
<summary><b>Historical benchmarks (v0.2.29 · v0.2.28 UD-IQ4_XS + Loop · v0.2.27 · v0.2.4.1)</b></summary>

<p align="center">
  <img src="docs/assets/rx7900xtx-v0.2.29-benchmarks.svg" alt="Historical v0.2.29 GSQ-RCO IQ3_S Benchmark Dashboard" width="100%" />
</p>

- **v0.2.29 (`GSQ-RCO IQ3_S`, 8–9 Dec 2026):** Qwen4-35B DFlash2 Q8 `301.7` direct (`pk 347.0`) / `299.7` `<think>`, MTP `290.2` / `308.1` `<think>`, 4K/16K prefill `5.51K / 6.27K` (`6.68K` opt-in `GDN_CHUNKED`); Flash-Next 125B DFlash2 Q4 `144.3` direct / `130.3` `<think>`, MTP `134.3` / `125.1` `<think>`. Details: [docs/RX7900XTX.md](docs/RX7900XTX.md#sync-to-upstream-v0229--gsq-rco-iq3_s-8-december-2026).

- **v0.2.28 (`Qwen4-35B UD-IQ4_XS`, 5 Dec 2026):** Upstream `--spec 2` `127.4 tok/s` → Fork MTP `214.8 tok/s` sampled (`241.8` greedy) → DFlash2 Q8 `270.7` greedy (`310.9` `<think>`, peak `435.0`); Loop `T=2` + DFlash2 `163.8` (`214.4` `<think>`, `296.1` `loop_passes=1` bypass); 4K/16K/32K prefill `2.77K/4.00K/4.29K → 5.93K/6.39K/6.35K`. Details: [docs/RX7900XTX.md](docs/RX7900XTX.md#qwen4-35b-a3b-q4_lite-ud-iq4_xs-on-rx-7900-xtx-5-december-2026).
- **v0.2.27 (`Flash-Next 125B`, 3 alternating rounds, 5 Dec 2026):** Short chat `89.6 → 111.3 tok/s` (`+24.2%`, EXL3 **114.5** `+27.8%`), TTFT `0.40 → 0.29 s`, 4K `1,845 → 2,175 tok/s` (`+17.9%`), 16K `3,422 → 3,573 tok/s`, agent `100.2 → 112.2 tok/s` (EXL3 **113.7**). Report: [2026-12-05-0.2.27](docs/bench-results/2026-12-05-community-rx-7900-xtx-gfx1100-0.2.27/).
- **v0.2.4.1 (strict non-WMMA baseline, Oct 2026):** Short chat `82.6 → 97.5 tok/s` (`+18%`), 4K/16K/32K `+34% / +39% / +42%`. Report: [2026-10-24-0.2.4](docs/bench-results/2026-10-24-community-rx-7900-xtx-gfx1100-0.2.4/).

</details>

<details>
<summary><b>Why a separate fork?</b></summary>

1. **Card-specific tuning:** Includes a Tensile-tuned `gfx1100` kernel and Linux ROCm defaults validated on one RX 7900 XTX (`docs/RX7900XTX.md`).
2. **Opt-in CPU/GPU parity (`-DSTRATA_SWIGLU_SEXP`):** Keeps CPU expert rows bit-identical to GPU kernels across placements (`AVX-512` required; shifts baseline PPL once `4.425 → 4.469`).
3. **Fast release cadence:** Tracks upstream Strata (`v0.2.43`) cleanly; everything is MIT licensed for upstream reuse.

</details>

---

## Credits & License

Built on **[Strata](https://github.com/Niko1221/Strata)** by [Niko](https://github.com/Niko1221) and contributors · Models by the [Qwen team](https://huggingface.co/Qwen), [Mistral AI](https://mistral.ai/), and Meta · Quants by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [oracomputing](https://huggingface.co/oracomputing), [Abiray](https://huggingface.co/Abiray), Unsloth, and [turboderp (`exllamav3`)](https://github.com/turboderp-org/exllamav3) · DFlash2 drafters by [RadixArk](https://huggingface.co/RadixArk) and [incoai](https://huggingface.co/incoai) · Tier-1 speculative sampling, accepted-only expert hotness, opt-in carry/column-major MXFP4, and resident-card `DraftPolicy` prior ideas inspired by **[`syntstar/krater`](https://github.com/syntstar/krater)** (MIT; implemented cleanroom in Carnelian) · Parts from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).
Open source under the **[MIT License](LICENSE)** ([full credits & model licenses](docs/HOW_IT_WORKS.md#credits)) · [Contributing](.github/CONTRIBUTING.md) · [Security](.github/SECURITY.md) · [Versioning](docs/VERSIONING.md) · Issues with Carnelian changes: [open an issue here](https://github.com/android-imdad/Carnelian/issues).
