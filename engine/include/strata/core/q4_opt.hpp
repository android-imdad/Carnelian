// include/strata/core/q4_opt.hpp - the Qwen4-35B-A3B (q4_lite shape) decode / prefill speed-ups ported from alesha-pro/Strata qwen4-opt (0d42d69f1a).
//
// STRATA_Q4_OPT is defined by cmake/strata_geometry.cmake for the q4_lite shape only.  Every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...)
// leaves it undefined and compiles the text it had before: the changes sit inside #ifdef STRATA_Q4_OPT, and `q4_opt_enabled()` is a constant false there.
// In a q4_lite build STRATA_Q4_OPT=0 in the environment switches the changes off again (the unpatched engine's paths, for an A/B on the same binary).
//
// On HIP the paths are OFF at run time except on the cards that switch them on: the STRATA_RDNA23 cards (rdna23_active(), strata/core/rdna23_opt.hpp), the
// RX 7900 XTX with STRATA_XTX_Q4=1 (gfx1100, 96 CUs: strata/core/xtx_q4.hpp) and, in a build
// with -DSTRATA_HALO_Q4_BUILD=ON (off by default), the Strix Halo with STRATA_HALO_Q4=1 (gfx1151, 40 CUs, integrated: strata/core/halo_q4.hpp).  Any other
// card, and these cards without their switch, take the paths they took before.  STRATA_HALO_Q4_EXACT=1 keeps the bitwise parts only (the 256 x 8 router on the
// logits rounds its weights differently from router_top10: q4_router_fast is false there).
#pragma once

#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_arch_switch.hpp"

#include <cstdlib>

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <atomic>
#include <cuda_runtime.h>
#if defined(STRATA_Q4_OPT)
#include "strata/core/xtx_q4.hpp"
#endif
#if defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
#include "strata/core/halo_q4.hpp"
#endif
#endif

namespace strata::core {

#if defined(STRATA_Q4_OPT)
inline int q4_opt_env_state() noexcept {
    static const int st = [] {
        const char* v = std::getenv("STRATA_Q4_OPT");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '0' ? 0 : 1;
    }();
    return st;
}

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
inline bool q4_opt_discrete_rdna3() noexcept {
    static std::atomic<int> cached[64]{};   // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        v = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
             p.integrated == 0 &&
             strata::kernels::gfx_arch_is_discrete_rdna3(p.gcnArchName)) ? 2 : 1;
        cached[dev].store(v, std::memory_order_release);
    }
    return v == 2;
}

inline bool q4_opt_explicit_preset_active() noexcept {
    if (strata::core::rdna23_active()) return true;
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact()) return true;
    if (strata::core::xtx_q4_active()) return true;
    if (strata::core::q4_arch_enabled()) return true;
#if defined(STRATA_HALO_Q4_BUILD)
    if (strata::core::halo_q4_active()) return true;
#endif
    return false;
}
#endif

inline bool q4_opt_enabled() {
#if defined(STRATA_HIP_GFX906)
    // Wave64 gfx906 keeps upstream's paths off by default (neither discrete RDNA3 nor CUDA).
    return false;
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // Carnelian (RX 7900 XTX fork): enable q4_lite wave32 speedups by default on discrete RDNA3 (gfx1100..gfx1102)
    // unless STRATA_Q4_OPT=0, STRATA_GFX11_DEFAULTS=0, or STRATA_DEFAULTS=026 (explicit STRATA_Q4_OPT=1 wins).
    // Non-discrete-RDNA3 HIP cards preserve upstream's opt-in presets (STRATA_RDNA23 / STRATA_R9700_Q4 / STRATA_Q4_ARCH / STRATA_HALO_Q4_BUILD).
    const int env = q4_opt_env_state();
    if (env == 0) return false;
    if (env == 1) return true;
    if (strata::core::rdna23_active()) return true;
    if (strata::core::r9700_q4_active()) return !strata::core::r9700_q4_exact();
    if (strata::core::xtx_q4_active()) return true;
    if (strata::core::q4_arch_enabled()) return true;
#if defined(STRATA_HALO_Q4_BUILD)
    if (strata::core::halo_q4_active()) return true;
#endif
    static const bool defaults_off = [] {
        if (strata::qwen_defaults_026()) return true;
        const char* v = std::getenv("STRATA_GFX11_DEFAULTS");
        return v != nullptr && v[0] == '0';
    }();
    return !defaults_off && q4_opt_discrete_rdna3();
#else
    return q4_opt_env_state() != 0;
#endif
}
#else
constexpr bool q4_opt_enabled() { return false; }
#endif

#if (defined(STRATA_USE_HIP) || defined(__HIPCC__)) && !defined(STRATA_HIP_GFX906)
inline bool q4_opt_wmma_disabled() noexcept {
#if defined(STRATA_Q4_OPT)
    if (q4_opt_env_state() == 1 || q4_opt_explicit_preset_active()) return false;
#endif
    static const bool woff = [] {
        if (strata::qwen_defaults_026()) return true;
        const char* g = std::getenv("STRATA_GFX11_DEFAULTS");
        if (g != nullptr && g[0] == '0') return true;
        const char* w = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
        return w != nullptr && w[0] == '0';
    }();
    return woff;
}
#endif

/// a q4_lite speed-up that does not round exactly as the path it replaces: on CUDA whenever q4_opt_enabled() (as before); on HIP
/// disabled under STRATA_GFX11_WMMA_DEFAULTS=0 / STRATA_GFX11_DEFAULTS=0 / STRATA_DEFAULTS=026 (unless STRATA_Q4_OPT=1 or an explicit preset is active),
/// STRATA_HALO_Q4_EXACT=1, STRATA_R9700_Q4_EXACT=1, or STRATA_Q4_ARCH_EXACT=1 / STRATA_EXACT=1.
#if defined(STRATA_HIP_GFX906)
constexpr bool q4_opt_lossy() { return false; }
#elif defined(STRATA_Q4_OPT) && defined(STRATA_HALO_Q4_BUILD)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !q4_opt_wmma_disabled() && !halo_q4_exact() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
inline bool q4_opt_lossy() { return q4_opt_enabled() && !q4_opt_wmma_disabled() && !r9700_q4_exact() && !(q4_arch_enabled() && q4_arch_exact()); }
#else
inline bool q4_opt_lossy() { return q4_opt_enabled() && !(q4_arch_enabled() && q4_arch_exact()); }
#endif

/// the 256 experts / top-8 router shape of Qwen4-35B-A3B (the fused router and plan kernels exist for this shape only).  The router on the logits
/// picks the same experts as router_top10 but its weights are within fp32 rounding of it: a lossy part.
inline bool q4_router_fast(long long n_expert, long long k) { return q4_opt_lossy() && n_expert == 256 && k == 8; }

}  // namespace strata::core
