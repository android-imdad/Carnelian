# Sync to upstream v0.2.27, RX 7900 XTX (gfx1100)

5 December 2026, 3 alternating rounds of `terminal/tools/strata_bench.py --long` (medians; each round itself the median of 3 runs per test: `upstream-v0.2.27` → `fork-iq3_s` → `fork-exl3_268`).

Measured on: AMD Radeon RX 7900 XTX 24 GB (gfx1100), AMD Ryzen 7 9800X3D (8 cores / 16 threads), 62.4 GiB RAM, Linux 7.2.5, ROCm 10.2 (TheRock nightly 10.2.0a20260930), Qwen3.8-Flash-Next, 262,144-token context, `int8` KV, thinking off, temperature 0.

## Upstream v0.2.27 (`f73230db`) vs Synced Fork (`IQ3_S`)

Upstream `v0.2.27` enables its new discrete RDNA3 (`gfx1100`) defaults out of the box: 24 bit-exact switches (`STRATA_GFX11_DEFAULTS`), 11 KL-validated WMMA/fast-decode switches (`STRATA_GFX11_WMMA_DEFAULTS`, including `PF_F16=2`, `PF_P1A`, `HIP_WMMA`, `HIP_FAST_DEC`), `STRATA_HC_Q8=1`, `STRATA_PREFILL_CPU_SHARE` (up to 3,072 tokens), and 32K prompt chunks.

The synced fork (`IQ3_S`, parity build with `-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL -DSTRATA_SWIGLU_SEXP`) keeps `v0.2.27`'s defaults and layers on the fork's RX 7900 XTX decode, drafting, KV streaming, and PCIe switches (`--kv-resident 32768 --spec 6 --spec-min-p 0.5 --lookup-chain 3`, `STRATA_CPU_PARITY=1`, `STRATA_SPEC_CUM=0.5`, `STRATA_WAIT_FUSE=1`, `STRATA_WAIT_COMBINE=1`, `STRATA_COMBINE_HITS=1`, `STRATA_ROUTE_PUB=1`, `STRATA_MMVQ_IL_PLAIN=1`, `STRATA_PCIE_USAGE=1`, `STRATA_PCIE_KEEP=96`, `STRATA_PF_LEAN_ISSUE=1`, `STRATA_PF_COPY2=1`, `STRATA_IO_THREADS=64`, `STRATA_IQ_MT_MIN=1`, `STRATA_MTP_HIP_PRIO=1`, `STRATA_GFX11_CHUNK=1`).

Every round of the fork beat every round of upstream in 6 of 7 rows (32K prompt is within 1.4%, with individual runs reaching 3,848 vs 3,762 tokens/s):

| Test | Upstream v0.2.27 (IQ3_S) | Synced Fork (IQ3_S) | Change | Rounds (upstream / fork) |
| --- | ---: | ---: | ---: | --- |
| Short chat, writes answers | 89.6 tokens/s | **111.3 tokens/s** | **+24.2%** | 88.8-90.4 / 108.3-111.7 |
| Short chat, first token | 0.40 s | **0.29 s** | **-27.5%** | 0.40-0.40 / 0.29-0.29 |
| 4K prompt, reads | 1,844.5 tokens/s | **2,174.8 tokens/s** | **+17.9%** | 1,839.3-1,850.4 / 2,154.0-2,234.3 |
| 16K prompt, reads | 3,421.5 tokens/s | **3,572.7 tokens/s** | **+4.4%** | 3,419.4-3,422.2 / 3,558.7-3,602.1 |
| 32K prompt, reads | 3,754.3 tokens/s | 3,703.0 tokens/s | -1.4% | 3,733.0-3,754.6 / 3,693.3-3,716.3 |
| Agent session, first token per turn | 1.70 s | **1.44 s** | **-15.3%** | 1.70-1.81 / 1.44-1.47 |
| Agent session, writes answers | 100.2 tokens/s | **112.2 tokens/s** | **+12.0%** | 98.8-101.6 / 108.3-114.1 |

## Synced Fork (`EXL3 2.68`) in the Same 3 Alternating Rounds

The third arm in each alternating round ran the same engine and settings with `--pack exl3_268` (39.5 GB vs 50.3 GB for IQ3_S experts, -22% RAM/VRAM footprint).

| Test | Upstream v0.2.27 (IQ3_S) | Synced Fork (IQ3_S) | Synced Fork (EXL3 2.68) | EXL3 vs Upstream | Rounds (EXL3) |
| --- | ---: | ---: | ---: | ---: | --- |
| Short chat, writes answers | 89.6 tokens/s | 111.3 tokens/s | **114.5 tokens/s** | **+27.8%** | 114.0-117.1 |
| Short chat, first token | 0.40 s | 0.29 s | 0.46 s | +15.0% | 0.46-0.46 |
| 4K prompt, reads | 1,844.5 tokens/s | 2,174.8 tokens/s | 1,815.2 tokens/s | -1.6% | 1,810.4-1,818.1 |
| 16K prompt, reads | 3,421.5 tokens/s | 3,572.7 tokens/s | 2,649.4 tokens/s | -22.6% | 2,634.1-2,661.3 |
| 32K prompt, reads | 3,754.3 tokens/s | 3,703.0 tokens/s | 2,871.7 tokens/s | -23.5% | 2,864.6-2,883.8 |
| Agent session, first token per turn | 1.70 s | 1.44 s | 2.07 s | +21.8% | 2.07-2.07 |
| Agent session, writes answers | 100.2 tokens/s | 112.2 tokens/s | **113.7 tokens/s** | **+13.5%** | 111.2-115.1 |

**Notes:**
- Upstream `v0.2.27`'s new fused FP16 WMMA prefill kernels (`STRATA_PF_F16=2`, `STRATA_PF_P1A`) lifted IQ3_S 16K/32K prompt reading from ~1,380–1,400 tokens/s (`v0.2.4.1`) to ~3,420–3,750 tokens/s (`v0.2.27`), overtaking EXL3's prompt path on long prompts while EXL3 still delivers the highest decode speeds (**114.5** short chat / **113.7** agent tokens/s) with 10.8 GB less RAM.
- Because the paired runs above used the default 96-slot prefill ring for all three arms, EXL3's direct ring grouping (`px_direct`, which requires `ring >= 256`) was inactive; in a 1-run calibration with `STRATA_PREFILL_RING=512`, `fork-exl3_268` read 4K / 16K / 32K prompts at 2,199 / 2,882 / 3,024 tokens/s (agent TTFT 1.89 s).
- Strict bit-exact mode (`STRATA_GFX11_WMMA_DEFAULTS=0`, `STRATA_HC_Q8=0`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_PF_GU_EXACT=1`, `STRATA_PF_PIECE=8192`, `STRATA_PF_DOWN_STREAMS=4`) was also verified bit-exact and placement-invariant (`STRATA_CPU_PARITY=1`, cache 8,000 == 2,000 == 500 slots over 64 tokens; 8/8 deterministic with `STRATA_PF_COPY2=1`) and calibrated at 98.9 short chat / 2,209 4K / 2,517 16K / 2,454 32K / 103.3 agent decode tokens/s.

One folder per round and arm (`round{1,2,3}-{upstream-v0.2.27,fork-iq3_s,fork-exl3_268}/`): each contains the benchmark's own `README.md`, raw `results.json`, and `engine-log-excerpt.txt`.
