<p align="center">
  <img src="docs/assets/windows-7900xtx-hero.svg" alt="Carnelian Windows RX 7900 XTX Kit" width="100%" />
</p>

<p align="center">
  <a href="#-benchmarks"><b>Benchmarks</b></a> ·
  <a href="#-whats-in-this-fork"><b>What's New</b></a> ·
  <a href="#-accuracy"><b>Accuracy</b></a> ·
  <a href="#-quick-start"><b>Quick Start</b></a> ·
  <a href="WINDOWS_GUIDE.md"><b>Windows Guide</b></a> ·
  <a href="KERNELS_AND_CHANGES.md"><b>Kernels &amp; Changes</b></a> ·
  <a href="#-license--credits"><b>Credits</b></a>
</p>

<p align="center">
  Windows 10/11 bit-exact fork of <a href="https://github.com/android-imdad/Carnelian">Carnelian</a> (<a href="https://github.com/Niko1221/Strata">Strata</a>) for a single <b>AMD RX 7900 XTX (24 GB)</b> running <b>Qwen4-35B-A3B (UD-IQ4_XS)</b> up to <b>500K context</b>.<br/>
  Code patch: <a href="https://github.com/DovaSinS/Carnelian/commit/a69d308"><code>a69d308</code></a> on <code>b6f15be</code> · Shared upstream in <a href="https://github.com/android-imdad/Carnelian/issues/10"><b>Carnelian Issue #10</b></a>.
</p>

> [!TIP]
> **Why lead with BetterBench weighted median instead of peak numbers?**
> Single BetterBench runs here peaked at **498.1 tok/s** with DFlash2 Q8 (`json`, multiple passes at `476–498`), **376.5 tok/s** with MTP 5, and **408.3 tok/s** on greedy chat/code. Instead of cherry-picking a ~500 tok/s headline, this page leads with BetterBench's 20-pass weighted median across all 8 categories (**286.3** DFlash2 / **270.8** MTP 5) for an honest real-world score.

---

> [!IMPORTANT]
> **Experimental Sandbox · AI-Built & AI-Tested (Use at Your Own Risk)**
> - **Sandbox release:** Shared as-is from one Windows 10 PC — likely no major updates or active maintenance, though **issues will be looked at**.
> - **AI-built & AI-tested:** Code edits, builds, and checks were done with **Claude Code** & **Antigravity** and measured with [BetterBench 0.6.1](https://github.com/GGZ14/BetterBench).
> - **No personal guarantee:** "Bit-exact" reflects what the automated AI tests measured on this PC, not a guarantee across every prompt or system. Community testers and forks are welcome!

---

## ⚡ Benchmarks

*Test PC: RX 7900 XTX (OC/UV, custom water loop) · Ryzen 7 9800X3D (-10 CO) · 64 GB DDR5-6000 · Windows 10 · `UD-IQ4_XS` · `STRATA_HC_Q8=0` (BF16) · `--kv int8` · thinking off.*

### BetterBench 0.6.1 (Standard Profile, Batch = 1)

<p align="center">
  <img src="docs/assets/windows-7900xtx-betterbench.svg" alt="BetterBench 0.6.1 Dashboard: DFlash2 Q8 286.3 tok/s vs MTP 5 270.8 tok/s" width="100%" />
</p>

*Local OpenAI server · temp `0.7`, top-p `0.95`, top-k `20` · cold cache (nonce) · 20 passes/category · `0` reasoning tokens.*

| Category | DFlash2 Q8 (tok/s) | MTP 5 (tok/s) | DFlash2 TTFT / p99 | MTP 5 TTFT / p99 |
| :--- | ---: | ---: | ---: | ---: |
| **json** | **413.6** | 331.2 | 163 ms / 12.2 ms | 150 ms / 10.9 ms |
| **math** | **362.0** | 309.4 | 158 ms / 12.2 ms | 149 ms / 10.9 ms |
| **file_edit** | **325.2** | 323.5 | 165 ms / 13.3 ms | 153 ms / 13.7 ms |
| **code** | **313.6** | 284.8 | 161 ms / 12.4 ms | 152 ms / 10.8 ms |
| **chat** | **290.0** | 280.1 | 162 ms / 12.4 ms | 154 ms / 12.3 ms |
| **summarization** | **263.9** | 260.7 | 168 ms / 12.2 ms | 157 ms / 10.7 ms |
| **reasoning** | 222.5 | **245.6** | 163 ms / 12.1 ms | 160 ms / 10.7 ms |
| **prose** | 178.9 | **187.3** | 162 ms / 11.9 ms | 154 ms / 10.5 ms |
| **Weighted Median** | **286.3** | **270.8** | **163 ms / 12.3 ms** | **154 ms / 11.0 ms** |

<details>
<summary><b>BetterBench 0.6.1 cold prompt reading sweep (2K – 64K) &amp; weights</b></summary>

*Category weights: code 0.30, reasoning 0.20, prose 0.15, json 0.15, file_edit 0.10, summarization 0.10.*

| Target Depth | Prompt Tokens (med) | Prefill Median (tok/s) | TTFT p50 |
| :---: | ---: | ---: | ---: |
| ~2K | 1,531 | **4,020.9** | 378.7 ms |
| ~8K | 5,932 | **6,279.8** | 946.7 ms |
| ~16K | 11,820 | **6,567.0** | 1,802.0 ms |
| ~32K | 23,624 | **6,595.0** | 3,591.6 ms |
| ~64K | 47,064 | **6,710.2** | 7,024.0 ms |

</details>

### Long-Context Sweep (Short to 500K)

<p align="center">
  <img src="docs/assets/windows-7900xtx-benchmarks.svg" alt="Long-Context Sweep Dashboard from Short to 500K" width="100%" />
</p>

*Each reply column tests one mode: **With DFlash2** (DFlash2 on), **With MTP 5** (MTP 5 on, `STRATA_XTX_FUSE=169225858`), or **Plain — Both Off** (no drafter).*

| Length | Max Ctx | Prompt Read (tok/s) | With DFlash2 (tok/s) | With MTP 5\* (tok/s) | Plain — Both Off (tok/s) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **Short** | 256K | — | **354** *(304–397)* | **330** *(318–335)* | **166** *(155–173)* |
| **25K** | 256K | **6,985** *(3.6 s)* | **211** *(207–216)* | **231–234** | **134** *(133–135)* |
| **89K** | 256K | **7,139** *(12.5 s)* | **198** *(176–220)* | **197–200** | **144** |
| **250K** | 256K | **6,538** *(38.1 s)* | **163** *(158–168)* | **184** *(170–197)* | **134** |
| **500K** | 512K | **5,709** *(87.4 s)* | **147** *(143–150)* | **160** *(141–179)* | **117** |

- **Takeaway:** **DFlash2 Q8** wins short chats, JSON, math, and code; **MTP 5** wins reasoning, prose, and **every long context from 25K to 500K** (all needles `24K–500K` PASS).
- **Comparison note:** Not directly comparable with Carnelian's Linux table (different quant `UD-IQ4_XS` vs `IQ3_S`, different prompts, OC/water-cooled GPU — stock cards will sit slightly lower — full BF16, and `STRATA_GDN_CHUNKED=1`). No Linux run was made on this PC.

<details>
<summary><b>Full Test PC specs, OC/cooling tuning &amp; VRAM / RAM footprint</b></summary>

#### Hardware & Tuning
| Component | Spec |
| :--- | :--- |
| **OS** | Windows 10 (Build 19045) |
| **CPU** | AMD Ryzen 7 9800X3D (8C/16T, **-10 Curve Optimizer**) |
| **RAM** | 64 GB DDR5 (2×32 GB) @ 6000 MT/s |
| **GPU** | AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, AMD driver `32.0.32029.2010`) |
| **GPU Tuning (OC/UV)** | Core target **3100 MHz** (~**3047 MHz** avg max), **1130 mV** UV, **VRAM 2700 MHz Fast Timing**, **+15% power limit** (**430 W** max). Looking into a software voltage-reporting mod (TBA — **not used** in these tests) |
| **Cooling** | Custom water loop (~30 °C avg water temp) |
| **Model & Drafter** | Qwen4-35B-A3B `UD-IQ4_XS` + DFlash2 Q8 or MTP 5 |
| **Precision & KV** | Full-precision BF16 layer link (`STRATA_HC_Q8=0`), `--kv int8`, `--kv-resident 32768` |

#### Memory Footprint
| Context | 8-bit KV in Pinned RAM | Experts in VRAM (with DFlash2) | Experts in VRAM (no drafter) |
| :---: | :---: | :---: | :---: |
| **256K** | 2.58 GiB | 9,594 – 9,922 / 10,240 | 10,135 – 10,240 / 10,240 |
| **512K** | 5.16 GiB | 9,684 / 10,240 | all 10,240 / 10,240 |

Windows automatically keeps **1,280 MiB** of VRAM free so the display driver never pages VRAM. Setting 256K adds zero short-chat slowdown (`368` at 128K vs `366` at 256K).

</details>

---

## 🧩 What's in This Fork

| Area | What Changed | Effect |
| :--- | :--- | :--- |
| **Decode Kernels** | Fused 7900 XTX launches (`STRATA_XTX_FUSE=169225346`), device hits, `FLUSH_US=100` ([routhjim `xtx-qwen4`](https://github.com/routhjim/Strata/tree/xtx-qwen4)) | Removes Windows WDDM launch & 2 ms poll stalls |
| **BF16 Layer Link** | In-flight BF16 hyper-connection read (`rdna_gr.cu`, default with `STRATA_HC_Q8=0`) | Faster exact BF16 read with zero 8-bit drift |
| **Long-Context QSA** | Exact two-pass block scorer + split/sample top-k on HIP RDNA3 | 250K prefill `40.2 → 38.1 s` (**-5.3%**), plain decode `+6.0%` |
| **Windows Kit** | [`WINDOWS_GUIDE.md`](WINDOWS_GUIDE.md), [`build-windows-template.bat`](build-windows-template.bat), [`config-template-256k-bf16.json`](config-template-256k-bf16.json) | Clean no-admin build & local-only (`127.0.0.1`) setup |

Full kernel details, kept/dropped switches, and rollback steps: **[`KERNELS_AND_CHANGES.md`](KERNELS_AND_CHANGES.md)**.

---

## 🎯 Accuracy

Every kept speedup passed our automated AI test gate with **zero measured drift** vs turning it off *(measured on this PC — not a personal guarantee across all systems)*:

- ✅ **`44 / 44`** greedy replies identical at both **256K** and **512K**
- ✅ **`0.000 KL`** & **`0`** max first-token logit diff up to **500K**
- ✅ **Needles PASS** at `24K`, `85K`, `250K`, and `500K` (`7429`) · **`8 / 8`** fact checks
- ✅ **`0 / 2.33M`** QSA queries differed at 250K · **`43 / 43`** clean-rebuild parity match

<details>
<summary><b>Want even more speed? Faster non-exact options tested &amp; left off (with KL drift)</b></summary>

Several options tested **faster** than this exact setup, but were left off or dropped because they pushed outputs off strict bit-exactness:
- `STRATA_HC_Q8=1` (Carnelian's default 8-bit link): slightly faster without drafting; changed `148 / 5,049` (2.9%) top word picks vs BF16 (mean KL `0.0146`, worst `1.40`)
- `HC_REQ8` group (~+4% drafted decode): worst-word KL spike `5.62`
- Tuned `hipBLASLt` GEMM table (**+8.3% 250K prefill**): KL up to `0.089`
- WMMA BF16 GEMMs (**~+7% prefill**): KL `0.080` at 25K · Router WMMA (+1.0–1.3%): KL `0.0078`
- `STRATA_KV_HOST_DMA=1` (+1.4% prefill): KL `0.00012` at 89K/512K
- `STRATA_XTX_FUSE` bits `1` and `64`: mean KL `0.043` / `0.038`

See [`KERNELS_AND_CHANGES.md`](KERNELS_AND_CHANGES.md) for the complete list.

</details>

---

## 🚀 Quick Start

Full step-by-step instructions (including optional **MTP 5** setup): **[`WINDOWS_GUIDE.md`](WINDOWS_GUIDE.md)**.

```powershell
git clone https://github.com/DovaSinS/Carnelian.git C:\AI\Carnelian
cd C:\AI\Carnelian
```

1. **Build:** run [`build-windows-template.bat`](build-windows-template.bat) (space-free path, auto-downloads ROCm wheels, no admin or HIP SDK needed).
2. **Prepare model:** follow Carnelian's `docs/AGENT_SETUP.md` (sections 3 & 4).
3. **Run locally:** update paths in [`config-template-256k-bf16.json`](config-template-256k-bf16.json) (local-only `127.0.0.1:8080`) and start the server.

---

## 📜 License & Credits

**MIT License** — same as Strata and Carnelian (`Copyright (c) 2026 Niko1221 and the Strata contributors`). Model and drafter weights keep their own licenses.

- **[Strata](https://github.com/Niko1221/Strata)** (Niko1221 & contributors, MIT) · **[Carnelian](https://github.com/android-imdad/Carnelian)** (android-imdad, MIT)
- **[routhjim](https://github.com/routhjim/Strata/tree/xtx-qwen4)** (MIT) — huge thank you for the `xtx-qwen4` fused decode kernels (`STRATA_XTX_FUSE`)
- **[nicejunjie](https://github.com/nicejunjie/Strata-rdna3)** (MIT) · **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (MIT) · **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (Apache-2.0 DFlash2)
- **Qwen** · **Unsloth** · **AMD ROCm** · **[BetterBench](https://github.com/GGZ14/BetterBench)** · **Claude Code & Antigravity** (AI tooling)
