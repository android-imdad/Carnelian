# Community benchmark on AMD Radeon RX 7900 XTX

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: AMD Radeon RX 7900 XTX, 24 GiB VRAM
- CPU: AMD Ryzen 7 9800X3D 8-Core Processor (8 cores, 16 threads); installed RAM: 62.4 GiB; storage: sda     ST2000DM006-2DM164         sata; sdb     Samsung SSD 860 EVO 1TB    sata; sdc     ST2000DM005-2CW102         sata; zram0; nvme0n1 XG7000-1TB 2280            nvme; nvme1n1 GIGABYTE GP-GSM2NE3100TNTD nvme
- OS: Linux 7.2.5-3-omarchy; GPU driver: not read; CUDA (driver supports up to): not read
- Strata: project 0.1.74.2, commit not a git checkout; engine 0.1.74.2
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen3.8-flash-next-iq3_s
- Context: 262144 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged (hip backend); thinking off for the suite; temperature 0

```text
strata --pack iq3_s --native Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ple-gguf Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf --expert-profile expert-profile.bin --expert-cache auto --prefill auto --mtp rt --max-context 262144 --kv int8 --vram-reserve-mib 1024 --pcie-frac 0.35 --pool-workers 7 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --conversation-cache-mib 4096 --conversation-cache-slots 4 --conversation-cache-min-free-mib 3072 --pcie-mode dma --aux-cpus 8,9,10,11,12,13,14,15 --spec 6 --spec-min-p 0.5 --lookup-chain 3 --kv-resident 32768
```

Environment of the config: `HIP_VISIBLE_DEVICES=0`, `ROCR_VISIBLE_DEVICES=0`, `STRATA_HIPBLASLT_TUNING=gfx1100-hipblaslt-100500.txt`, `STRATA_WAIT_FUSE=1`, `STRATA_MMVQ_IL_PLAIN=1`, `STRATA_ATTN_PRE75=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_DF_PLE=1`, `STRATA_COMBINE_HITS=1`, `STRATA_ROUTE_PUB=1`, `STRATA_WAIT_COMBINE=1`, `STRATA_PF_LEAN_ISSUE=1`, `STRATA_PF_COPY2=1`, `STRATA_IO_THREADS=64`, `STRATA_IQ_MT_MIN=1`, `STRATA_CPU_PARITY=1`, `STRATA_MTP_HIP_PRIO=1`, `STRATA_SPEC_CUM=0.5`, `STRATA_PCIE_USAGE=1`, `STRATA_PCIE_KEEP=96`, `STRATA_GFX11_CHUNK=1`

## Method

Run by `python tools/strata_bench.py --long` against the HTTP API of a Strata server (started by the benchmark from the install configuration); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 88 (85-93) | 0 | 100 (100-100) | 9 | not measured | 111.3 (93.0-144.8) | 0.29 (0.28-0.30) |
| 4K prompt, fresh | 4021 (4021-4021) | 0 (0-0) | 24 cap | 3 | 2234.3 (2228.3-2258.0) | not measured | 1.82 (1.80-1.82) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 3572.7 (3258.5-3598.4) | not measured | 4.52 (4.49-4.95) |
| 32K prompt, fresh | 32050 (32050-32050) | 0 (0-0) | 24 cap | 3 | 3716.3 (3693.5-3848.0) | not measured | 8.65 (8.36-8.71) |
| agent session, follow-up turns | 15760 (15753-15764) at the last turn | see below | up to 64 | 3 | see below | 114.1 (90.1-129.8) | 1.44 (0.89-2.21) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.6 % (71.6-71.6); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14833 (14832-14833) new tokens of the files are read once); first turn (nothing cached) first token: 1.18 s (0.86-1.24). Corpus: `repo_docs` (7102bdc3f3dd) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 647 | 0 | 647 | 765.4 | 0.863 | 86.3 |
| 1 | 5800 | 669 | 5131 | 2347.5 | 2.209 | 124.6 |
| 2 | 7336 | 5863 | 1473 | 1548.2 | 0.971 | 116.8 |
| 3 | 10633 | 7399 | 3234 | 1858.6 | 1.761 | 106.9 |
| 4 | 12767 | 10696 | 2071 | 1789.7 | 1.178 | 99.6 |
| 5 | 15753 | 12825 | 2928 | 1975.8 | 1.504 | 115.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 95 s.
