// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_gr.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 DPP hyper-connection read:
// split-K down + partial-folding up (opt-in via STRATA_GR_RDNA=1 or STRATA_HIP_FAST_DEC=1 on gfx11).
// Ported from MIT Strata-rdna3 with CU-count-safe persistent fusion gating and WDDM-safe wall_clock64() spin guards
// (rdna3_wddm_guard.hpp), operating directly on 0.2.18 FusedGrArgs (BF16 and s_down/s_up per-32 FP32-scale int8).
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int N = (int) (strata::core::kCompiledGeometry.n_embd >= 512 ? strata::core::kCompiledGeometry.n_embd : 2560);
constexpr int HC = (int) (strata::core::kCompiledGeometry.hc > 0 ? strata::core::kCompiledGeometry.hc : 4);
constexpr int D = N * HC;
constexpr int LR = (int) (strata::core::kCompiledGeometry.hc_lr >= 32 ? strata::core::kCompiledGeometry.hc_lr : 320);
constexpr int PR = LR + HC;
constexpr int LU = LR / 32;
constexpr int H = N / 2;
constexpr int TH = 256, WV = TH / 32;
constexpr int HQ = H / 8 / 32;
constexpr int UC = 16;
constexpr int UB = N / UC;
constexpr bool kRdnaGrShapeOk = strata::core::kCompiledGeometry.hc == 4 &&
                                (strata::core::kCompiledGeometry.n_embd % 512) == 0 &&
                                strata::core::kCompiledGeometry.hc_lr >= 32 &&
                                (strata::core::kCompiledGeometry.hc_lr % 32) == 0 &&
                                (LR / (2 * WV) + 1) * 2 * HC >= UB;
static_assert(HQ >= 1 && 32 * HQ * 8 == H, "the down read needs whole 32x8 blocks per half stream");
static_assert(H % 4 == 0, "the down read loads float4");
static_assert(LR % 32 == 0, "up reads LR / 8 uint4 per lane pair");
static_assert(LR % (2 * WV) == 0, "the a8 inject row is rg = LR / (RW * WV)");
static_assert(N % UC == 0, "up covers N in UC columns");
static_assert(8 * UC <= TH, "T * UC lanes fit a block, the threads read one token each up to 8");

unsigned* g_gr_bar[64] = {};
int g_gr_can_fuse[64] = {};   // 0 unknown, 1 no, 2 yes
int g_gr_off[64] = {};        // set by the verifier's check (fused_gr_check): the read disagreed, the default one runs

struct RdnaGr {
    FusedGrArgs a[kFusedGrMaxT];
    float* part = nullptr;
    float* ss = nullptr;
    unsigned* bar = nullptr;
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 ntload(const uint4* p) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

#define STRATA_GR_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false))

__device__ __forceinline__ float wsum(float v) {
    v += STRATA_GR_DPP(v, 0xB1);
    v += STRATA_GR_DPP(v, 0x4E);
    v += STRATA_GR_DPP(v, 0x141);
    v += STRATA_GR_DPP(v, 0x140);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

// __syncthreads() fencing LDS only: in WGP mode the workgroup fence of __syncthreads() waits vmcnt(0), i.e. for every weight load
// still in flight; this one lets them fly on through the barrier (the reads after it wait for their own registers).
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float max8(float v) {
    v = fmaxf(v, STRATA_GR_DPP(v, 0x161));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x164));
    return v;
}

__device__ __forceinline__ void quant4(float4 x, uint32_t* q, float* d, bool first) {
    const float amax = max8(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float dd = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int a = __float2int_rn(x.x * id), b = __float2int_rn(x.y * id);
    const int c = __float2int_rn(x.z * id), e = __float2int_rn(x.w * id);
    *q = (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (e & 0xff) << 24);
    if (first) *d = dd;
}

__device__ __forceinline__ int dot8i(uint2 w, uint2 a) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y,
                                   __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, 0, false), false);
#else
    return __builtin_amdgcn_sdot4((int) w.y, (int) a.y, __builtin_amdgcn_sdot4((int) w.x, (int) a.x, 0, false), false);
#endif
}

__device__ __forceinline__ float dot8(const uint4 w, const float4 x0, const float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc); acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc); acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc); acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc); acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot8q(const uint2 w, float d, const float4 x0, const float4 x1, float acc) {
    float s = 0.0f;
    s = fmaf((float) (int8_t) (w.x), x0.x, s);       s = fmaf((float) (int8_t) (w.x >> 8), x0.y, s);
    s = fmaf((float) (int8_t) (w.x >> 16), x0.z, s); s = fmaf((float) (int8_t) (w.x >> 24), x0.w, s);
    s = fmaf((float) (int8_t) (w.y), x1.x, s);       s = fmaf((float) (int8_t) (w.y >> 8), x1.y, s);
    s = fmaf((float) (int8_t) (w.y >> 16), x1.z, s); s = fmaf((float) (int8_t) (w.y >> 24), x1.w, s);
    return fmaf(d, s, acc);
}

template <int T, int RW>
__global__ void __launch_bounds__(TH) rdna_gr_down(RdnaGr m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    uint4 wv4[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
        if (act[r]) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
        *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) {
                b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]);
                b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]);
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]), v1 = wsum(acc1[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (act[r] && lane == 1 && two) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
        }
    }
}

template <int T>
__device__ __forceinline__ void inject_slice(const RdnaGr& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inject + (size_t) row * D + e0);
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        uint4 wb[HQ];
#pragma unroll
        for (int q = 0; q < HQ; ++q) wb[q] = ntload(w4 + lane + 32 * q);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u);
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
            acc = dot8(wb[q], v[0], v[1], acc);
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

// Per-32 FP32-scale int8 weights (0.2.18 FusedGrArgs: w_down holds int8 codes, s_down holds float scales).
template <int T, int RW>
__device__ __forceinline__ void down_a8_body(const RdnaGr& m, const int bx, const int by) {
    __shared__ __align__(16) uint32_t xq[T][H / 4];
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.a[0].w_down);
    const float* sd = m.a[0].s_down;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        if (!act[r]) continue;
        const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
        const float* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            wq[r][q] = ntload2(w2 + lane + 32 * q);
            wd[r][q] = s2[(lane + 32 * q) >> 2];
        }
    }
    const int e0 = c * N + h * H;
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
        const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = lane + 32 * q;
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int RW>
__global__ void __launch_bounds__(TH) rdna_gr_down_a8(RdnaGr m) {
    down_a8_body<T, RW>(m, blockIdx.x, blockIdx.y);
}

struct RdnaQ81 {
    half2 ds;
    int8_t qs[32];
};

// The interleaved copy (q8_il, STRATA_MMVQ_IL_PLAIN) of token k's q8_1 block b, as fused_gr.cu gr_q8_tail_n writes it:
// without it the GDN / QSA projections read a stale copy (non-finite logits under STRATA_HC_REQ8=1).
__device__ __forceinline__ void il_store(const RdnaGr& m, int T, int b, int k, int lane, int8_t q, half2 ds) {
    int8_t* il = reinterpret_cast<int8_t*>(m.a[0].q8_il);
    if (il == nullptr) return;
    const int cp = T <= 2 ? 2 : 4, p = lane / 4;
    const size_t words = size_t(N / 32) * 8 * cp;
    il[((size_t(b) * 8 + p) * cp + k) * 4 + lane % 4] = q;                       // block-major
    il[(words + (size_t(p) * (N / 32) + b) * cp + k) * 4 + lane % 4] = q;         // position-major
    if (lane == 0) reinterpret_cast<float*>(il + 2 * words * 4)[b * cp + k] = __low2float(ds);
}

template <int T>
__device__ __forceinline__ void q8_tail(const RdnaGr& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wave >= T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[wave].mixed + c0 + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[wave].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    const half2 ds = q8_1_ds(d, sum);
    if (lane == 0) y->ds = ds;
    il_store(m, T, c0 / 32, wave, lane, q, ds);
}

template <int T, bool Q8 = false, bool A8 = false>
__device__ __forceinline__ void up_body(const RdnaGr& m, const int bx) {
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC];
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    uint4 w[LU];
    uint2 w8[LU];
    float d8[LU];
    if constexpr (Q8) {
        const int8_t* qu = reinterpret_cast<const int8_t*>(m.a[0].w_up);
        const float* su = m.a[0].s_up;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            w8[u] = ntload2(w2 + q + 4 * u);
            d8[u] = su[(size_t) i * (LR / 32) + ((q + 4 * u) >> 2)];
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    float rv[T], wn = m.a[0].w_norm[i];
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = m.a[k].R[i];
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    for (int idx = t; idx < T * PR; idx += TH) {
        const int k = idx / PR, j = idx - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.a[k].lo[j] = lo[k][j];
        } else if (bx == 0 && m.a[0].w_inject != nullptr) {
            m.a[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else if constexpr (Q8) a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        acc[k] = a;
    }
    if (q == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = rv[k];
            if (a.apply) {
                r = fmaf(a.bo_prev[d], 2.0f * sigm(a.inj_prev[c] / (float) HC), r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UC);
}

template <int T, bool Q8 = false, bool A8 = false>
__global__ void __launch_bounds__(TH) rdna_gr_up(RdnaGr m) {
    up_body<T, Q8, A8>(m, blockIdx.x);
}

// ---- STRATA_XTX_FUSE & 4194304: down_a8_body / up_body with their memory reads side by side instead of one token after another.
// The same arithmetic in the same order.  down: every token's inputs are loaded at once, the squares come from those same values, and the
// inject rows have as many blocks as they need for one pass (2 -> 3 passes of one block at 5 tokens).  up: the partial sums of every token are
// loaded at once; UX = 32 columns a block (512 threads) also makes the q8_1 tail the block's own (no meeting of two blocks).
template <int T>
__device__ __forceinline__ void inject_slice_x(const RdnaGr& m, int slice, int first) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const int it = first + wv;
    if (it >= HC * T) return;
    const int row = it / T, k = it - row * T;
    const FusedGrArgs& a = m.a[k];
    const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inject + (size_t) row * D + e0);
    uint4 wb[HQ];
    float4 rr[HQ][2], bb[HQ][2], gg[HQ][2];
#pragma unroll
    for (int q = 0; q < HQ; ++q) wb[q] = ntload(w4 + lane + 32 * q);
#pragma unroll
    for (int q = 0; q < HQ; ++q) {
        const int i = (lane + 32 * q) * 8;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            rr[q][u] = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
            gg[q][u] = *reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u);
        }
    }
    const bool ap = a.apply;
    float gw = 0.0f;
    if (ap) {
        gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
#pragma unroll
        for (int q = 0; q < HQ; ++q)
#pragma unroll
            for (int u = 0; u < 2; ++u) bb[q][u] = *reinterpret_cast<const float4*>(a.bo_prev + h * H + (lane + 32 * q) * 8 + 4 * u);
    }
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < HQ; ++q) {
        float4 v[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float4 r = rr[q][u];
            if (ap) {
                const float4 b = bb[q][u];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = gg[q][u];
            v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
        acc = dot8(wb[q], v[0], v[1], acc);
    }
    const float s = wsum(acc);
    if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
}

constexpr bool kGrX = H / 4 == TH && LR == TH && PR == LR + HC;   // a thread holds one float4 of a token's half stream

// A8 = false: the activations stay FP32 (dot8q on the int8 weights) instead of int8 per 32 -
// the int8 activations moved the 25K-prompt first-token KL against the old engine from 3e-4 to 3.6e-2.
// BF = true (with A8 = false, STRATA_HC_BFX=1): bf16 weights (STRATA_HC_Q8=0), dot8 per row and token as rdna_gr_down<T, 2> does: bitwise its values.
template <int T, int RW, bool A8 = true, bool BF = false>
__global__ void __launch_bounds__(TH) rdna_gr_down_x(RdnaGr m) {
    static_assert(!(A8 && BF), "the bf16 read keeps FP32 activations");
    __shared__ __align__(16) uint32_t xq[A8 ? T : 1][H / 4];
    __shared__ float xd[A8 ? T : 1][H / 32];
    __shared__ __align__(16) float xf[A8 ? 1 : T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    if (rg >= LR / (RW * WV)) {
        if (m.a[0].w_inject != nullptr) inject_slice_x<T>(m, slice, (rg - LR / (RW * WV)) * WV);
        return;
    }
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.a[0].w_down);
    const float* sd = m.a[0].s_down;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    uint4 wb[BF ? RW : 1][HQ];
    // The small loads first, the weights after: gfx11 returns loads in order, so the prep below waits for these and not for the
    // weights, which keep flying through lds_barrier() while the chunk-outer loop at the end starts on the chunks already in.
    const int e0 = c * N + h * H, i = t * 4;
    float4 rv[T], bv[T];
    float iv[T];
    const bool ap = m.a[0].apply;   // one value for the window (gr_read_group)
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = *reinterpret_cast<const float4*>(m.a[k].R + e0 + i);
    const float4 g = *reinterpret_cast<const float4*>(m.a[0].w_norm + e0 + i);
    if (ap) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            bv[k] = *reinterpret_cast<const float4*>(m.a[k].bo_prev + h * H + i); iv[k] = m.a[k].inj_prev[c];
        }
    }
    __builtin_amdgcn_sched_barrier(0);   // keeps the weight loads behind the small ones
#pragma unroll
    for (int q = 0; q < HQ; ++q) {   // chunk q of every row, then chunk q + 1: the order the loop at the end uses them
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            if constexpr (BF) {
                wb[r][q] = ntload(reinterpret_cast<const uint4*>(m.a[0].w_down + (size_t) row * D + c * N + h * H) + lane + 32 * q);
            } else {
                wq[r][q] = ntload2(reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H) + lane + 32 * q);
                wd[r][q] = sd[(size_t) row * (D / 32) + (c * N + h * H) / 32 + ((lane + 32 * q) >> 2)];
            }
        }
        __builtin_amdgcn_sched_barrier(0);   // issued chunk by chunk (merged in pairs, chunk 0 waited for 7 of 16 loads)
    }
    if (ap) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float gw = 2.0f * sigm(iv[k] / (float) HC);
            const float4 b = bv[k];
            float4& r = rv[k];
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4 r = rv[k];
        const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        if constexpr (A8) quant4(v, &xq[k][t], &xd[k][i >> 5], (i & 31) == 0);
        else *reinterpret_cast<float4*>(&xf[k][i]) = v;
    }
    if (rg == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 r = rv[k];
            const float v = wsum(fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f)))));
            if (lane == 0) sq[wv][k] = v;
        }
    }
    lds_barrier();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
    // Chunk-outer, tokens inner: each (token, row) sum still adds chunks q = 0, 1, ... in order (bitwise the token-outer loop),
    // but a chunk's weights are unpacked once for all tokens and the first chunks are used while the last still arrive.
    float acc[T][RW];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[k][r] = 0.0f;
#pragma unroll
    for (int q = 0; q < HQ; ++q) {
        const int ch = lane + 32 * q;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            if constexpr (A8) {
                const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
                const float ad = xd[k][ch >> 2];
#pragma unroll
                for (int r = 0; r < RW; ++r) acc[k][r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[k][r]);
            } else {
                const float4 x0 = *reinterpret_cast<const float4*>(&xf[k][ch * 8]);
                const float4 x1 = *reinterpret_cast<const float4*>(&xf[k][ch * 8 + 4]);
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    if constexpr (BF) acc[k][r] = dot8(wb[r][q], x0, x1, acc[k][r]);
                    else acc[k][r] = dot8q(wq[r][q], wd[r][q], x0, x1, acc[k][r]);
                }
            }
        }
        // One chunk at a time: the sums pinned here (an empty asm reads and rewrites them), so this chunk's math cannot sink
        // into the next and keep its unpacked weights alive (that spilled at T = 8).
#pragma unroll
        for (int k = 0; k < T; ++k)
#pragma unroll
            for (int r = 0; r < RW; ++r) asm volatile("" : "+v"(acc[k][r]));
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[k][r]);
            if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int UX, bool A8 = true, bool BF = false>
__global__ void __launch_bounds__(UX * 16) rdna_gr_up_x(RdnaGr m) {
    static_assert(!(A8 && BF), "the bf16 read keeps FP32 activations");
    constexpr int TX = UX * 16;
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UX];
    const int t = threadIdx.x, bx = blockIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UX, dd = rr - c * UX, d = bx * UX + dd, i = c * N + d;
    uint2 w8[LU];
    float d8[LU];
    uint4 wb[BF ? LU : 1];
    if constexpr (BF) {   // up_body's bf16 rows
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) wb[u] = ntload(w4 + q + 4 * u);
    } else {
        const int8_t* qu = reinterpret_cast<const int8_t*>(m.a[0].w_up);
        const float* su = m.a[0].s_up;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            w8[u] = ntload2(w2 + q + 4 * u);
            d8[u] = su[(size_t) i * (LR / 32) + ((q + 4 * u) >> 2)];
        }
    }
    float rv[T], bv[T], iv[T], wn = m.a[0].w_norm[i];
    const bool ap = m.a[0].apply;
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = m.a[k].R[i];
    if (ap) {
#pragma unroll
        for (int k = 0; k < T; ++k) { bv[k] = m.a[k].bo_prev[d]; iv[k] = m.a[k].inj_prev[c]; }
    }
    // the thread's partial sums: row t & 255 of tokens KQ0, KQ0 + KS, ...
    constexpr int KS = TX / LR, KM = (T + KS - 1) / KS;
    const int j = t & (LR - 1), k0 = t / LR;
    float ps[KM][HC];
#pragma unroll
    for (int n = 0; n < KM; ++n) {
        const int k = k0 + n * KS;
        if (k < T) {
            const float* p = m.part + (size_t) k * 2 * HC * PR + j;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) ps[n][cc] = p[(2 * cc) * PR] + p[(2 * cc + 1) * PR];
        }
    }
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < KM; ++n) {
        const int k = k0 + n * KS;
        if (k < T) {
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], ps[n][cc], s);
            const float x = s / (float) HC;
            const float y = x / (1.0f + __expf(-x));
            lo[k][j] = y;
            if (bx == 0) m.a[k].lo[j] = y;
        }
    }
    if (bx == 0 && m.a[0].w_inject != nullptr && t < T * HC) {
        const int k = t / HC, jj = LR + t - k * HC;
        const float* p = m.part + (size_t) k * 2 * HC * PR + jj;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        m.a[k].inject_out[jj - LR] = s;
    }
    __syncthreads();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TX) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int jj = (q + 4 * u) * 8;
            if constexpr (A8) a = fmaf(d8[u] * lod[k][jj >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][jj >> 2])), a);
            else if constexpr (BF) a = dot8(wb[u], *reinterpret_cast<const float4*>(&lo[k][jj]), *reinterpret_cast<const float4*>(&lo[k][jj + 4]), a);
            else a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][jj]), *reinterpret_cast<const float4*>(&lo[k][jj + 4]), a);
        }
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        acc[k] = a;
    }
    if (q == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float r = rv[k];
            if (ap) {
                r = fmaf(bv[k], 2.0f * sigm(iv[k] / (float) HC), r);
                m.a[k].R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    if (t < T * UX) {
        const int k = t / UX, col = t - k * UX;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        const float xi = s / (float) HC;
        m.a[k].mixed[bx * UX + col] = xi;
        if constexpr (UX == 32) {
            if (m.a[0].q8_mixed != nullptr) {   // q8_tail's arithmetic: wave k holds token k's 32 columns
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float dq = q8_1_finite(amax / 127.0f);
                const int8_t qv = q8_1_quant(xi, dq, amax);
                RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + bx;
                y->qs[col] = qv;
                const half2 ds = q8_1_ds(dq, sum);
                if (col == 0) y->ds = ds;
                il_store(m, T, bx, k, col, qv, ds);
            }
        }
    }
    if constexpr (UX != 32) if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UX);
}

// STRATA_HC_BFX's up (Carnelian-speed): rdna_gr_up_x's block (32 columns of each stream, its tokens at once, its own q8_1 tail) on
// bf16 weights, with CPT columns a thread (each low-rank chunk read from shared memory feeds CPT columns).  Splitting the tokens over two blocks
// was tried and lost on cold weights (both blocks read the same weights from memory at once).  Per column and token the arithmetic of rdna_gr_up<T>: bitwise its values.
template <int T, int CPT>
__global__ void __launch_bounds__(512 / CPT) rdna_gr_up_bf(RdnaGr m) {
    constexpr int UX = 32, TX = 512 / CPT, CG = UX / CPT;
    static_assert(TX == LR, "a thread folds one low-rank row of every token");
    static_assert(T * UX <= TX, "a thread writes one column of one token");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UX];
    const int t = threadIdx.x, bx = blockIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / CG, dl = (rr - c * CG) * CPT, d0 = bx * UX + dl;
    // The small loads first, the weights chunk by chunk after (gfx11 returns loads in order: lo's inputs then do not wait for
    // the weights, which fly on through lds_barrier() while lo is made and the chunk-outer loop starts on the chunks already in).
    float rv[CPT][T], bv[CPT][T], iv[T], wn[CPT];
    const bool ap = m.a[0].apply;
#pragma unroll
    for (int j = 0; j < CPT; ++j) {
        wn[j] = m.a[0].w_norm[c * N + d0 + j];
#pragma unroll
        for (int k = 0; k < T; ++k) rv[j][k] = m.a[k].R[c * N + d0 + j];
    }
    if (ap) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            iv[k] = m.a[k].inj_prev[c];
#pragma unroll
            for (int j = 0; j < CPT; ++j) bv[j][k] = m.a[k].bo_prev[d0 + j];
        }
    }
    float pr[T][2 * HC];   // this thread's low-rank row t, every token: the raw partials (added once the weights are on their way)
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float* p = m.part + (size_t) k * 2 * HC * PR + t;
#pragma unroll
        for (int cc = 0; cc < 2 * HC; ++cc) pr[k][cc] = p[cc * PR];
    }
    // Threads t < T * HC own token tk's stream cs: its eps and output pointers picked over an unrolled k (a per-thread index into
    // the kernel arguments is a vector load, which would come back only after the weights).
    const int tk = t / HC, cs = t - tk * HC;
    const bool own = t < T * HC, inj = bx == 0 && m.a[0].w_inject != nullptr && own;
    const int so = own ? tk * 2 * HC + 2 * cs : 0;   // read by every thread (a load under `if` left a copy that waited for it)
    float s0 = m.ss[so], s1 = m.ss[so + 1], eps = 0.0f, pjr[2 * HC];
    float *rs_out = nullptr, *inj_out = nullptr;
#pragma unroll
    for (int k = 0; k < T; ++k)
        if (k == tk) { eps = m.a[k].eps; rs_out = m.a[k].rs; inj_out = m.a[k].inject_out; }
    if (inj) {
        const float* p = m.part + (size_t) tk * 2 * HC * PR + LR + cs;
#pragma unroll
        for (int cc = 0; cc < 2 * HC; ++cc) pjr[cc] = p[cc * PR];
    }
    __builtin_amdgcn_sched_barrier(0);   // the weight loads behind the small ones ...
    uint4 w[CPT][LU];
#pragma unroll
    for (int u = 0; u < LU; ++u) {
#pragma unroll
        for (int j = 0; j < CPT; ++j) w[j][u] = ntload(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) (c * N + d0 + j) * LR) + q + 4 * u);
        __builtin_amdgcn_sched_barrier(0);   // issued chunk by chunk
    }
    __builtin_amdgcn_sched_barrier(0);   // ... and the math on the small ones after all the weight loads are issued
    asm volatile("" : "+v"(s0), "+v"(s1), "+v"(eps));   // (else the stream sum is hoisted into the load block above, before the weights;
    if (ap)                                               //  the gate's iv / HC too, at T = 1)
#pragma unroll
        for (int k = 0; k < T; ++k) asm volatile("" : "+v"(iv[k]));
    float ps[T][HC];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) ps[k][cc] = pr[k][2 * cc] + pr[k][2 * cc + 1];
    if (own) {
        rs[tk][cs] = rsqrtf((s0 + s1) / (float) N + eps);
        if (bx == 0) rs_out[cs] = rs[tk][cs];
    }
    lds_barrier();
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], ps[k][cc], s);
        const float x = s / (float) HC;
        const float y = x / (1.0f + __expf(-x));
        lo[k][t] = y;
        if (bx == 0) m.a[k].lo[t] = y;
    }
    if (inj) {
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[tk][cc], pjr[2 * cc] + pjr[2 * cc + 1], s);
        inj_out[cs] = s;
    }
    lds_barrier();
    // Chunk-outer, tokens inner: each (token, column) sum still adds chunks u = 0, 1, ... in order (bitwise the token-outer loop).
    float acc[T][CPT];
#pragma unroll
    for (int k = 0; k < T; ++k)
#pragma unroll
        for (int j = 0; j < CPT; ++j) acc[k][j] = 0.0f;
#pragma unroll
    for (int u = 0; u < LU; ++u) {
        const int jj = (q + 4 * u) * 8;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = *reinterpret_cast<const float4*>(&lo[k][jj]), x1 = *reinterpret_cast<const float4*>(&lo[k][jj + 4]);
#pragma unroll
            for (int j = 0; j < CPT; ++j) acc[k][j] = dot8(w[j][u], x0, x1, acc[k][j]);
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
#pragma unroll
            for (int j = 0; j < CPT; ++j) asm volatile("" : "+v"(acc[k][j]));   // one chunk at a time (see rdna_gr_down_x)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float* a = acc[k];
#pragma unroll
        for (int j = 0; j < CPT; ++j) {
            a[j] += __shfl_xor_sync(0xffffffffu, a[j], 1);
            a[j] += __shfl_xor_sync(0xffffffffu, a[j], 2);
        }
    }
    // All four lanes of a quad now hold the same sums: lane q gates tokens q, q + 4, ... (the same arithmetic per token and column
    // as q == 0 doing every token, a quarter of the serial gate work a wave runs); token k's values picked by an unrolled select.
#pragma unroll
    for (int k0 = 0; k0 < T; k0 += 4) {
        const int k = k0 + q;
        if (k < T) {
            float av[CPT], r0[CPT], b0[CPT], ivk = 0.0f;
            float* ro = nullptr;
#pragma unroll
            for (int kk = k0; kk < k0 + 4 && kk < T; ++kk)
                if (kk == k) {
#pragma unroll
                    for (int j = 0; j < CPT; ++j) { av[j] = acc[kk][j]; r0[j] = rv[j][kk]; if (ap) b0[j] = bv[j][kk]; }
                    if (ap) ivk = iv[kk];
                    ro = m.a[kk].R_out;
                }
#pragma unroll
            for (int j = 0; j < CPT; ++j) {
                float r = r0[j];
                if (ap) {
                    r = fmaf(b0[j], 2.0f * sigm(ivk / (float) HC), r);
                    ro[c * N + d0 + j] = r;
                }
                g[k][c][dl + j] = r * wn[j] * rs[k][c] * sigm(av[j]);
            }
        }
    }
    __syncthreads();
    if (t < T * UX) {
        const int kl = t / UX, k = kl, col = t - kl * UX;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[kl][cc][col];
        const float xi = s / (float) HC;
        m.a[k].mixed[bx * UX + col] = xi;
        if (m.a[0].q8_mixed != nullptr) {   // q8_tail's arithmetic: wave kl holds token k's 32 columns
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float dq = q8_1_finite(amax / 127.0f);
            const int8_t qv = q8_1_quant(xi, dq, amax);
            RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + bx;
            y->qs[col] = qv;
            const half2 ds = q8_1_ds(dq, sum);
            if (col == 0) y->ds = ds;
            il_store(m, T, bx, k, col, qv, ds);
        }
    }
}

long gr_xtx() {
    static const long v = [] { const char* e = std::getenv("STRATA_XTX_FUSE"); return e != nullptr ? std::strtol(e, nullptr, 0) : 0L; }();
    return v;
}

__device__ __forceinline__ bool grid_barrier_bounded(unsigned* bar, unsigned nblocks, uint64_t t0) {
    __shared__ int ok;
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        int done = 1;
        if (atomicAdd(bar, 1u) == nblocks - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            uint32_t iter = 0;
            while (*gen == g) {
                __builtin_amdgcn_s_sleep(1);
                if (rdna3_spin_expired(t0, iter, nullptr, 1u)) {
                    done = 0;
                    break;
                }
            }
        }
        ok = done;
    }
    __syncthreads();
    __threadfence();
    return ok != 0;
}

template <int T>
__global__ void __launch_bounds__(TH) rdna_gr_fused(RdnaGr m) {
    constexpr int NBX = LR / (2 * WV) + 1;
    const uint64_t t0 = (uint64_t) wall_clock64();
    const int b = (int) blockIdx.x;
    down_a8_body<T, 2>(m, b % NBX, b / NBX);
    if (!grid_barrier_bounded(m.bar, gridDim.x, t0)) return;
    if (b < UB) up_body<T, true, true>(m, b);
}

// The BF16 read (no s_down / s_up, STRATA_HC_Q8=0) as rdna_gr_down_x<RW=4> / rdna_gr_up_bf<CPT=2> (Carnelian-speed): every token's inputs
// loaded at once instead of one token after another, the arithmetic of rdna_gr_down<T, 2> + rdna_gr_up<T> unchanged (bitwise the same
// outputs).  On by default; STRATA_HC_BFX=0 runs the old two kernels.
bool hc_bfx_requested() {
    static const bool req = [] { const char* v = std::getenv("STRATA_HC_BFX"); return v == nullptr || v[0] != '0'; }();
    return req;
}

// The fused read is asked for with STRATA_GR_FUSED=1 only (any other value, 0 included, leaves it off and allocates nothing).
bool gr_fused_requested() {
    static const bool req = [] {
        const char* v = std::getenv("STRATA_GR_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    return req;
}

template <int T>
void launch_gr(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si, int dev) {
    if (sb) gpu_stamp(sb, si, st);
    if (m.a[0].s_down != nullptr && m.a[0].s_up != nullptr) {
        const bool fused_req = gr_fused_requested();
        constexpr int kFusedBlocks = (LR / (2 * WV) + 1) * 2 * HC;  // 136 on q4_lite, 168 on Flash-Next
        if (fused_req && m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64) {
            if (g_gr_can_fuse[dev] == 0) {
                int cus = 0, per = 0;
                cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev);
                (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rdna_gr_fused<8>, TH, 0);
#if defined(_WIN32)
                constexpr bool kWin = true;
#else
                constexpr bool kWin = false;
#endif
                const PersistentGridPlan plan = compute_safe_persistent_grid(cus, per > 0 ? per : 1, kFusedBlocks, kWin);
                g_gr_can_fuse[dev] = plan.can_fuse_fixed ? 2 : 1;
            }
            if (g_gr_can_fuse[dev] == 2) {
                rdna_gr_fused<T><<<kFusedBlocks, TH, 0, st>>>(m);
                return;
            }
        }
        if constexpr (kGrX) {
            if ((gr_xtx() & 4194304) != 0) {
                // down rows a wave: 4 with bit 67108864, else 2 (same arithmetic)
                if ((gr_xtx() & 67108864) != 0) rdna_gr_down_x<T, 4, true><<<dim3(LR / (4 * WV) + (HC * T + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
                else rdna_gr_down_x<T, 2, true><<<dim3(LR / (2 * WV) + (HC * T + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
                if (sb) gpu_stamp(sb, si + 1, st);
                rdna_gr_up_x<T, 32, true><<<N / 32, 512, 0, st>>>(m);
                return;
            }
        }
        rdna_gr_down_a8<T, 2><<<dim3(LR / (2 * WV) + 1, 2 * HC), TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        rdna_gr_up<T, true, true><<<UB, TH, 0, st>>>(m);
        return;
    }
    if constexpr (kGrX) {
        if (hc_bfx_requested()) {   // 4 rows a wave: measured best
            rdna_gr_down_x<T, 4, false, true><<<dim3(LR / (4 * WV) + (HC * T + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
            if (sb) gpu_stamp(sb, si + 1, st);
            rdna_gr_up_bf<T, 2><<<N / 32, 256, 0, st>>>(m);
            return;
        }
    }
    rdna_gr_down<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
    if (sb) gpu_stamp(sb, si + 1, st);
    rdna_gr_up<T><<<UB, TH, 0, st>>>(m);
}


}  // namespace

bool rdna_gr_enabled() {
    if constexpr (!kRdnaGrShapeOk) return false;
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_GR_RDNA")) return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC")) return f[0] == '1' ? 2 : 0;
        return 0;
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return env == 1;
    if (g_gr_off[dev]) return false;
    if (env == 1) return true;
    static int arch_ok[64] = {};
    if (arch_ok[dev] == 0) {
        cudaDeviceProp p{};
        arch_ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return arch_ok[dev] == 2;
}

// Once per card, from the verifier's init (fused_gr_check), outside any stream capture: the fused read's grid barrier word.
void rdna_gr_init() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    if (!gr_fused_requested() || g_gr_bar[dev] != nullptr) return;
    unsigned* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64) == cudaSuccess) {
        if (cudaMemset(bar, 0, 64) == cudaSuccess) g_gr_bar[dev] = bar;
        else cudaFree(bar);
    }
}

// fused_gr_check found the rdna read disagreeing with the plain read on this card: the default read runs instead.
void rdna_gr_mark_bad(int dev) {
    if (dev >= 0 && dev < 64) g_gr_off[dev] = 1;
}

void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si) {
    RdnaGr m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        // #6730 / #6760: the barrier word is made by rdna_gr_init() before any graph capture; a cudaMalloc here (the first call
        // is the verifier's capture of its 1-token window) invalidated the capture and the engine exited. No word: the two-kernel read runs.
        m.bar = g_gr_bar[dev];
    }
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_gr<1>(m, st, sb, si, dev); break;
        case 2: launch_gr<2>(m, st, sb, si, dev); break;
        case 3: launch_gr<3>(m, st, sb, si, dev); break;
        case 4: launch_gr<4>(m, st, sb, si, dev); break;
        case 5: launch_gr<5>(m, st, sb, si, dev); break;
        case 6: launch_gr<6>(m, st, sb, si, dev); break;
        case 7: launch_gr<7>(m, st, sb, si, dev); break;
        default: launch_gr<8>(m, st, sb, si, dev); break;
    }
}

#else

bool rdna_gr_enabled() { return false; }
void rdna_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) {}
void rdna_gr_init() {}
void rdna_gr_mark_bad(int) {}

#endif

}  // namespace strata::kernels
