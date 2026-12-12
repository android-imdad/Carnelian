# Windows guide: build and run Carnelian on an RX 7900 XTX

This guide uses example paths. Change them to yours, but keep them **free of spaces**:

| Example path | What goes there |
|---|---|
| `C:\AI\Carnelian` | The Carnelian code (the `windows-7900xtx` branch) |
| `C:\AI\models` | The model files (about 40 GB free space needed) |

## 1. What you need

- **System:** Windows 10 or 11, 64-bit.
- **GPU:** AMD Radeon RX 7900 XTX (24 GB) with the normal AMD Adrenalin driver. No HIP SDK is needed, because the
  build brings its own ROCm.
- **RAM:** 64 GB.
  - The 256K setting keeps 2.58 GiB of KV cache in pinned RAM.
  - The 512K setting keeps 5.16 GiB.
- **Visual Studio 2022 Build Tools:** with the **Desktop development with C++** workload. Keep its **C++ CMake tools
  for Windows** part, which brings CMake and Ninja.
- **Python 3.10 or newer** (3.12 works) and **Git**.
- **Disk space:**
  - about 10 GB for the code, ROCm and the build,
  - about 40 GB for the model files.

No admin rights are needed for the build.

## 2. Get the code

```powershell
git clone https://github.com/DovaSinS/Carnelian.git C:\AI\Carnelian
cd C:\AI\Carnelian
git checkout windows-7900xtx
```

`DovaSinS` is the fork that holds the `windows-7900xtx` branch.
[android-imdad/Carnelian](https://github.com/android-imdad/Carnelian) is the base it builds on.

## 3. Python for the server and the packing tools

```powershell
py -3 -m venv C:\AI\Carnelian\.venv
C:\AI\Carnelian\.venv\Scripts\python.exe -m pip install --upgrade pip numpy
```

## 4. Build the engine

1. Copy `build-windows-template.bat` from this kit into `C:\AI\Carnelian`.
2. Open it in a text editor and check that `REPO` is your Carnelian folder.
3. Double-click it, or run it from a Command Prompt.
4. Wait for `Build OK`.
   - **First build:** it installs ROCm from AMD's Python wheel index into `C:\AI\Carnelian\.rocm-win` (about 7 GB),
     then compiles. Plan for a long first run.
   - **Later builds:** they only compile what changed.
   - **Output:** the engine lands in `C:\AI\Carnelian\dist\strata-windows-x64-hip\`.

The template uses the exact settings of the tested build:

- `STRATA_HIP_ARCHS=gfx1100`
- `STRATA_HIP_EXTRA_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL`
- `STRATA_CMAKE_EXTRA=-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8=OFF`
- `STRATA_NO_SPLIT=1`
- `STRATA_NO_VISION=1`

These settings are read only when `build-hip-win` is created. To change one later, delete
`C:\AI\Carnelian\build-hip-win` first.

## 5. Put the engine where the config looks for it

The config template runs `C:\AI\Carnelian\dist\eng\strata.exe`. Copy the **contents** of
`C:\AI\Carnelian\dist\strata-windows-x64-hip\` into `C:\AI\Carnelian\dist\eng\`. That means `strata.exe`, the DLLs,
the `rocm` folder and the `tuning` folder. Do this again after every rebuild.

Stop the server before you copy: Windows locks a running `strata.exe`.

## 6. Prepare the model files

Follow Carnelian's own guide, `docs/AGENT_SETUP.md`, sections 3 and 4:

1. Download the model.
2. Cut out the 40-layer trunk (`terminal/tools/qwen4_split_gguf.py`).
3. Build the pack and tokenizer (`terminal/tools/iq_pack.py --compat-bf16`).
4. Make the 40x256 expert profile (`terminal/tools/qwen4_neutral_profile.py`).
5. Pack the DFlash2 drafter (`terminal/tools/dflash2_pack.py`).

On Windows, run each tool with `C:\AI\Carnelian\.venv\Scripts\python.exe`.

The speeds in this kit were measured with the **UD-IQ4_XS** trunk. Its n-gram table is the second file of the
UD-Q4_K_XL download. The config template expects these names; change them if yours differ:

| Config setting | Example file |
|---|---|
| `--pack` | `C:\AI\models\packs\qwen4-35b-a3b-ud-iq4_xs` |
| `tokenizer` | `C:\AI\models\packs\qwen4-35b-a3b-ud-iq4_xs\tokenizer` |
| `--native`, `--native-dense-gguf` | `C:\AI\models\qwen4-35b-a3b\trunk40-UD-IQ4_XS.gguf` |
| `--ple-gguf` | `C:\AI\models\qwen4-35b-a3b\Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` |
| `--expert-profile` | `C:\AI\models\qwen4-35b-a3b\expert-profile-40x256.bin` |
| `--draft-model` | `C:\AI\models\dflash2\dflash2-qwen4-q8.pack` |
| `--mtp-draft-vocab` | `C:\AI\Carnelian\terminal\data\draft_vocab_en.bin` (part of the code) |

## 7. Fill in the config

1. Copy `config-template-256k-bf16.json` to `C:\AI\Carnelian\terminal\config-256k-bf16.json`.
2. Change every `C:\AI\...` path to your real paths. In JSON, each `\` is written `\\`.
3. Set `"gpu"` to the number of your RX 7900 XTX. With one AMD GPU that is `0`.
4. Leave `"host": "127.0.0.1"` as it is: the server is then reachable from this PC only.

Settings in the template you should know:

| Setting | Value | Why |
|---|---|---|
| `--max-context` | `262144` | 256K-token chats. Use `524288` for 512K (needs 5.16 GiB pinned RAM). |
| `--kv-resident` | `32768` | Part of the KV cache stays in VRAM. Lower values hold a few more experts but decode slower. |
| `--kv` | `int8` | 8-bit KV cache. Keep it: 4-bit KV loses accuracy. |
| `--vram-reserve-mib` | `512` | On Windows the server raises it to 1,280 MiB by itself. |
| `STRATA_HC_Q8` | `0` | The full-precision BF16 hyper-connection link (the exact setup). |
| `STRATA_XTX_FUSE` | `169225346` | The fused 7900 XTX decode launches that passed the bit-exact gate. |
| `STRATA_VERIFY_FLUSH_US`, `STRATA_VERIFY_DEVICE_HITS`, `STRATA_FUSE_CONVAB`, `STRATA_GU_NT512_IQ4` | as in the template | The rest of the tested exact set. |

The three new long-chat speedups need no setting. They are on by default for a discrete RDNA3 card:
`STRATA_SELECT_TWO_PASS`, `STRATA_TOPK_SAMPLE` and `STRATA_SELECT_LONG`.

### Optional: Using MTP 5 instead of DFlash2

In earlier paired exact-BF16 runs on this PC, **MTP 5** was faster than DFlash2 on longer prompts (25K–89K), while **DFlash2 Q8** stayed faster on short chats.

To switch config-template-256k-bf16.json from DFlash2 to MTP 5:

1. **Pack the MTP head** (lk.40 from Qwen4) using Carnelian's docs/AGENT_SETUP.md (gives an mtp-rt folder, about 923 MiB).
2. **In "args"**, remove --draft, --draft-model, --draft-tap, --draft-fallback, --draft-cap, --draft-conf, --lookup-chain, and replace --spec 6 / --spec-min-p 0 with:
   - "--mtp", "C:\\AI\\models\\qwen4-35b-a3b\\mtp-rt"
   - "--mtp-q4", "head"
   - "--spec", "5"
   - "--spec-min-p", "0.5"
   - Keep "--mtp-draft-vocab", "C:\\AI\\Carnelian\\terminal\\data\\draft_vocab_en.bin"
3. **In "env"**, change "STRATA_XTX_FUSE" from "169225346" to **"169225858"** (+512, which enables the fused MTP draft step).

## 8. Start the server

```powershell
cd C:\AI\Carnelian\terminal
C:\AI\Carnelian\.venv\Scripts\python.exe serve\server.py --engine strata --config C:\AI\Carnelian\terminal\config-256k-bf16.json --host 127.0.0.1 --port 8080
```

Then open `http://127.0.0.1:8080` in your browser.

## 9. Check that it works

```powershell
curl.exe -fsS http://127.0.0.1:8080/health
```

In the engine log (the `"log"` path in the config), look for these lines:

- `exact speed switches on by default`: the card's exact defaults are on.
- `1280 MiB reserved`: the Windows VRAM reserve.
- `expert cache ... slots`: how many of the 10,240 experts are in VRAM.
- `two-pass QSA select`: shows up after a prompt longer than about 48K tokens.

Then try a quick test:

1. Paste a long text with one hidden fact in it (a "needle").
2. Ask for that fact. The model should find it.
3. On the test PC, a 250K-token prompt took about 38 s to read.

## 10. Turning things off and rolling back

- **One new speedup:** add it to the config's `"env"` with the value `"0"`, for example
  `"STRATA_SELECT_TWO_PASS": "0"`, and restart the server. No rebuild is needed.
- **All of the card's exact defaults:** `"STRATA_GFX11_DEFAULTS": "0"`.
- **The whole fork:** `git checkout b6f15be` (plain Carnelian), then rebuild (step 4) and copy (step 5).
  `git checkout windows-7900xtx` brings it back.
- **Your old setup:** keep a copy of your working config and of `dist\eng` before you update. To go back, copy them
  back.

## Common problems

| Problem | Fix |
|---|---|
| `The path ... has a space in it` | Move the code to a path with no spaces, like `C:\AI\Carnelian`. |
| `Visual Studio Build Tools with the C++ workload are needed` | Install the workload, or set `STRATA_VS` in the build template. |
| The 250K prompt takes minutes instead of about 40 s | Close other apps that use a lot of VRAM. The display driver pages VRAM when it runs out. |
| Copying into `dist\eng` fails | The server is still running. Stop it first. |
