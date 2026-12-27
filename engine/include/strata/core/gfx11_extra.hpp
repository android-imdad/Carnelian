// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx11_extra.hpp - defaults for discrete RDNA3 (gfx1100 RX 7900 XTX / XT / GRE / W7900 / W7800,
// gfx1101 RX 7800 XT / 7700 XT / W7700, gfx1102 RX 7600 / XT) kept apart from arch_defaults.cpp's main table, following
// gfx12_extra.hpp's structure so every switch and family can be turned off independently.
//
// Off switches:
//   - STRATA_GFX11_DEFAULTS=0       turns off all discrete RDNA3 defaults (exact, WMMA prompt, Q8 HC, CPU share, chunk ceiling, PcieAuto)
//   - STRATA_GFX11_WMMA_DEFAULTS=0  turns off only the rounding-changing matrix-core / Q8 switches while keeping the bitwise-exact switches
//   - STRATA_DEFAULTS=026           restores v0.2.6 behaviour everywhere
//   - Any explicit NAME=0 / NAME=val set by the user always wins and is never overridden.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline bool gfx11_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX11_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

inline bool gfx11_wmma_defaults_disabled(bool defaults026) noexcept {
    if (gfx11_defaults_disabled(defaults026)) return true;
    const char* woff = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return woff != nullptr && woff[0] == '0';
}

/// Bitwise-exact prompt and decode switches for discrete RDNA3 (gfx1100 / gfx1101 / gfx1102).
/// Note: STRATA_SH_STREAM is intentionally omitted on discrete RDNA3 (avoiding WDDM multi-stream submission overhead on Windows).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(
    const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
    t = {
        // Prompt (bitwise-exact)
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        // Decode (bitwise-exact)
        {"STRATA_Q8_PACKED", "1"},
        {"STRATA_Q6_PACKED", "1"},
#if !defined(STRATA_Q4_OPT)
        // On q4_lite, MMVF_ROWS=0 takes bf16_f32_mmvf_multi_aux_cta_kernel (2048-wide unrolled),
        // and STRATA_ATTN_LANECELL=1 is omitted (upstream b95b863df: RX 7900 XT Compact decode +17-29% without it).
        // On flash_next (gfx1100), ATTN_LANECELL=0 beats LANE_CELL=1 (+0.98% bit-exact C-X-C).
        {"STRATA_MMVF_ROWS", "1"},
        {"STRATA_ATTN_LANECELL", "0"},
#endif
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_ATTN_V3", "1"},
        {"STRATA_SELECT_LONG", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_LFUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
#if defined(STRATA_Q4_OPT)
        {"STRATA_GR_Q8_PFS", "0"},
        {"STRATA_GR_Q8_DOWN_MODE", "1"},
        // On q4_lite (N=2048), Q32_BLOCKS=64 leaves 32 of 96 CUs idle; 128-block gr_up_q8_wide_kernel (G=2) saturates all 96 CUs (+2.2%).
        {"STRATA_QFUSE_HC_LOCAL", "0"},
        {"STRATA_GRUP_WIDE_G", "2"},
        {"STRATA_EXP_MODE", "8"},
        {"STRATA_MMVQ_IL_PLAIN", "1"},
        {"STRATA_VERIFY_QDEDUP", "1"},
        // Verified bit-exact C-X-C wins on RX 7900 XTX q4_lite (GSQ-RCO IQ3_S + Q8_0 n-gram):
        // ATTN_PRE75 (+0.45% MTP / +0.63% DFlash2), DF_PLE (+0.88% MTP / +0.53% DFlash2), PF_LEAN_ISSUE (+0.7% prefill).
        {"STRATA_ATTN_PRE75", "1"},
        {"STRATA_DF_PLE", "1"},
        {"STRATA_PF_LEAN_ISSUE", "1"},
        {"STRATA_ONE_TOKEN_COMMIT", "1"},
        // Bit-exact wide unaligned non-temporal loads + SWAR sign negation across IQ2/IQ3 MoE decode (16,17,18,21,22)
        // and non-temporal Q8 streaming weight loads for DFlash2 GEMV (+2.0-2.3% on 100%-resident q4_lite, 24/24 bit-exact;
        // kept off on partial-residency flash_next where kitems=80 / Q4 drafter regressed -0.44% / -0.07%).
        {"STRATA_IQ_NT", "2"},
        {"STRATA_DF2_NT", "1"},
#else
        {"STRATA_GR_Q8_PFS", "1"},
        // On flash_next (N=2560, gfx1100), 160-block gr_up_q8_wide_kernel saturates all 96 CUs (+1.28% bit-exact C-X-C).
        {"STRATA_QFUSE_HC_LOCAL", "0"},
#endif
    };
#if defined(STRATA_Q4_OPT)
    if (!windows) {
        // On Linux ROCm (HSA user-mode queues, no WDDM overhead), overlapping the mixer side branches and shared expert
        // saturates all 96 CUs across both halves of each layer (+8.3% bit-exact; paired with prime_hw_queues "nn").
        t.push_back({"STRATA_SH_STREAM", "1"});
        t.push_back({"STRATA_SIDE_MIXER", "2"});
    }
#endif
    if (windows) {
        // Helper thread launches the verify window while the main thread serves CPU doorbells (prevents WDDM first-window launch stalls),
        // and PAL SDMA enables async DMA copy engines on Windows WDDM so H2D expert transfers overlap compute waves.
        t.push_back({"STRATA_VERIFY_ASYNC_LAUNCH", "1"});
        t.push_back({"GPU_ENABLE_PAL_SDMA", "1"});
    }
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(const char* gcn_arch, bool windows) {
    return gfx11_discrete_exact_env(gcn_arch, strata::qwen_defaults_026(), windows);
}

/// KL-validated matrix-core prompt & MoE switches for discrete RDNA3 (gfx1100 / gfx1101 / gfx1102), matching the Windows
/// gfx1151 (Strix Halo) matrix-core set plus PF_P1A_L2 (covering all 48/48 layers of UD-Q4_K_XL / UD-Q5_K_XL),
/// DFLASH_WMMA, and HIP_FAST_DEC (GDN_CHUNKED remains opt-in on gfx11 to keep 4K+ prefill KL <= 0.016).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_wmma_env(
    const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_wmma_defaults_disabled(defaults026)) return t;
    t = {
        {"STRATA_HIP_WMMA", "1"},
        {"STRATA_PA_FAST", "1"},
        {"STRATA_SELECT_WMMA", "1"},
        {"STRATA_PF_GEMM", "1"},
        {"STRATA_HC_UPMIX", "1"},
        // Fused WMMA HC down+inject: avoids untuned hipBLASLt fallback on q4_lite and wins +1.0%/+1.8% (4K/16K) on flash_next.
        {"STRATA_PF_HCDOWN", "1"},
        {"STRATA_PF_FUSED", "1"},
        {"STRATA_PF_F16", "2"},
        // gfx11 WMMA native_h11p_kernel 256-superblock IQ2/IQ3/IQ4_XS down when n_ff % 256 == 0 (q4_lite GSQ-RCO: 2.01x 4K / 1.30x 16K prefill, 12/12 top-1).
        {"STRATA_NH_IQD", "1"},
        {"STRATA_PF_DM16", "1"},
        {"STRATA_PF_P1A", "1"},
        {"STRATA_PF_P1A_L2", "1"},
        {"STRATA_DFLASH_WMMA", "1"},
        {"STRATA_HIP_FAST_DEC", "1"},
        // Route full >=100K Q6_K output heads to Wave32 DPP rdna_q6k_mmvq (0.81->0.55 ms = 758 GB/s, -398 MiB VRAM)
        // while keeping small T=1 MTP draft heads packed under STRATA_Q6_PACKED=1.
        {"STRATA_Q6_RDNA_WIDE", "1"},
    };
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_wmma_env(const char* gcn_arch) {
    return gfx11_discrete_wmma_env(gcn_arch, strata::qwen_defaults_026());
}

/// Bit-exact parallel batch-slot stack (--batch / --slots >= 2) on discrete RDNA3 (Linux and Windows).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_parallel_env(
    const char* gcn_arch, int batch_slots, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (batch_slots < 2 || !strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_ATTN_PRE75_SLOTS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
        {"STRATA_GFX11_BATCH_WIDE", "1"},
    };
}

/// Bit-exact wide batch path (T = 9..16 grouped GDN/QSA/KV + single-pass Wave32 MMVQ/HC) for discrete RDNA3.
/// Enabled automatically by gfx11_discrete_parallel_env() when --batch >= 2; STRATA_GFX11_BATCH_WIDE=0 turns it off.
inline bool gfx11_batch_wide_on() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GFX11_BATCH_WIDE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

/// KL-validated Wave32 INT8 WMMA wide-batch decode path (Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0 dense) for discrete RDNA3.
/// Active when --batch >= 2 and STRATA_HIP_FAST_DEC=1 (automatically disabled by STRATA_GFX11_WMMA_DEFAULTS=0).
inline bool gfx11_batch_wmma_on() noexcept {
    static const bool on = [] {
        if (!gfx11_batch_wide_on()) return false;
        if (const char* v = std::getenv("STRATA_GFX11_BATCH_WMMA"); v != nullptr && v[0] != '\0') return v[0] != '0';
        const char* f = std::getenv("STRATA_HIP_FAST_DEC");
        return f != nullptr && f[0] != '\0' && f[0] != '0';
    }();
    return on;
}

inline bool gfx11_batch_dense_wmma_on() noexcept {
    static const bool on = [] {
        if (!gfx11_batch_wmma_on()) return false;
        const char* v = std::getenv("STRATA_GFX11_DENSE_WMMA");
        return v == nullptr || v[0] == '\0' || v[0] != '0';
    }();
    return on;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_parallel_env(const char* gcn_arch, int batch_slots) {
    return gfx11_discrete_parallel_env(gcn_arch, batch_slots, strata::qwen_defaults_026());
}

/// The cost-aware MTP window (STRATA_SPEC_COST) for discrete RDNA3 in the HIP Qwen4-35B-A3B (q4_lite) build (FX-AMD-PERF, #10214).  The Control starts a gfx11 card with
/// `--spec 4`; a window of five rows costs about 27 ms against 11.6 ms for one row here, and on real text only 35-50 % of the drafts are accepted, so a fixed deep window
/// is slower than strata-q4-lite's `--spec 2` at long context.  The rule picks the window length from what a draft costs against what it has been paying.  It changes
/// only which drafts are tried; every draft is verified, so the verified tokens are the plain decode's.  RX 7900 XT, Compact, same prompts, decode tok/s at 64 / 4K / 16K:
/// `--spec 4` 105.9 / 102.3 / 81.5, with the rule 115.2 / 115.2 / 97.2 (strata-q4-lite 0.1.83 `--spec 2`: 95.6 / 96.7 / 92.9).  STRATA_SPEC_COST=0 turns it off.
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_spec_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
#if defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP)
    t.push_back({"STRATA_SPEC_COST", "1"});
#endif
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_spec_env(const char* gcn_arch) {
    return gfx11_discrete_spec_env(gcn_arch, strata::qwen_defaults_026());
}

/// Single-GPU CPU prefill share default on discrete RDNA3 (up to share_rules::default_share_limit = 3,072 tokens).
inline bool gfx11_prefill_share_default(const char* gcn_arch, bool defaults026) noexcept {
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return false;
    return !gfx11_wmma_defaults_disabled(defaults026);
}

inline bool gfx11_prefill_share_default(const char* gcn_arch) noexcept {
    return gfx11_prefill_share_default(gcn_arch, strata::qwen_defaults_026());
}

/// Bare `--prefill auto` prompt-chunk ceiling for discrete RDNA3 on Linux (and explicit opt-in on Windows via STRATA_GFX11_CHUNK):
/// unset -> 32768 (unless defaults026 -> 0); "16" -> 16384; "0" -> 0 (engine's 8192 / Windows 6144); "1" / "32" / other -> 32768.
inline int64_t gfx11_chunk_ceiling(const char* env, bool defaults026 = false) noexcept {
    if (env == nullptr || env[0] == '\0') return defaults026 ? 0 : 32768;
    if (std::strcmp(env, "16") == 0) return 16384;
    if (env[0] == '0') return 0;
    return 32768;
}

}  // namespace strata::core
