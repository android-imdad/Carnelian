#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict bit-exact equivalence (0-bit diff vs scalar-KV K_TILE=16 expf reference!):
//   - Global attention (sw_win == 0, T >= 128): Q_WAVES=8 (256 threads), K_TILE=16, double-buffered LDS
//     (27.1 KiB -> 2 WGs/CU = 16 waves/CU), vectorized 128-bit K + 64-bit 4x4-transposed V, reverse causal order.
//   - SWA / short prompts (sw_win > 0 or T < 128): Q_WAVES=4 (128 threads), K_TILE=16, single-buffered LDS
//     (13.6 KiB -> 4 WGs/CU = 16 waves/CU), vectorized 128-bit K + 64-bit 4x4-transposed V, zero-modulo
//     incremental ring wrap, reverse causal order — preserves identical SWA 4-row min_k_block alignment.
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4), NVFP4 (5) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else if constexpr (KV_FMT == 4) {
        // Q4_1 (KV_FMT == 4): per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    } else {
        // NVFP4 (KV_FMT == 5): per 16-elem block (9 B: 1 B E4M3 scale + 8 B contiguous E2M1 nibbles)
        const int stride = (n_kv * D / 16) * 9;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 4;
        const int loc = elem_off & 15;
        const uint8_t* blk = row + grp * 9;
        const uint32_t raw = static_cast<uint32_t>(__ldg(blk) & 0x7Fu);
        const uint32_t exp = (raw >> 3) & 0xFu;
        const uint32_t man = raw & 0x7u;
        const float sc = (exp == 0u)
            ? (static_cast<float>(man) * (1.0f / 512.0f))
            : __uint_as_float(((exp + 120u) << 23) | (man << 20));
        const uint8_t qb = __ldg(blk + 1 + (loc >> 1));
        const uint32_t nib = (loc & 1) ? static_cast<uint32_t>(qb >> 4) : static_cast<uint32_t>(qb & 0x0Fu);
        const uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
        const float v = static_cast<float>(mag2) * (0.5f * sc);
        return (nib & 8u) ? -v : v;
    }
}

// Bit-exact Wave32 FP16 WMMA FlashAttention-2 Prefill (K_TILE = 16, exact expf):
//   - Q_WAVES = 8, DoubleBuf = true  (27.1 KiB LDS -> 2 WGs/CU): Global layers (sw_win == 0, T >= 128).
//   - Q_WAVES = 4, DoubleBuf = false (13.6 KiB LDS -> 4 WGs/CU): SWA layers (sw_win > 0) & small T.
template <int KV_FMT, int Q_WAVES, bool DoubleBuf>
__global__ void __launch_bounds__(Q_WAVES * 32, 2) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int K_TILE = 16;
    constexpr int THREADS = Q_WAVES * 32;
    constexpr int BUFS = DoubleBuf ? 2 : 1;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    // Reverse causal block scheduling: launch longest causal rows first to eliminate tail-wave imbalance.
    const int bx = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    const int row_base = bx * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    __shared__ alignas(16) _Float16 s_k[BUFS][K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[BUFS][D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] via vectorized float4 loads into FP16 WMMA fragments.
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const float4* qr4 = reinterpret_cast<const float4*>(qr + dk * 16 + k_sub);
            f16_frag_t qf;
#if GLIMMER_HIP_IS_GFX12
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 v = __ldg(qr4 + j);
                qf[j * 4 + 0] = static_cast<_Float16>(v.x * scale);
                qf[j * 4 + 1] = static_cast<_Float16>(v.y * scale);
                qf[j * 4 + 2] = static_cast<_Float16>(v.z * scale);
                qf[j * 4 + 3] = static_cast<_Float16>(v.w * scale);
            }
#else
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = __ldg(qr4 + j);
                qf[j * 4 + 0] = static_cast<_Float16>(v.x * scale);
                qf[j * 4 + 1] = static_cast<_Float16>(v.y * scale);
                qf[j * 4 + 2] = static_cast<_Float16>(v.z * scale);
                qf[j * 4 + 3] = static_cast<_Float16>(v.w * scale);
            }
#endif
            q_frag[dk] = qf;
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    // Precompute initial ring slot once; advance incrementally with zero integer modulo inside loop.
    const bool fast_wrap = (kv_cap <= 0 || sw_mask > 0 || kv_cap >= K_TILE);
    int slot_k0 = fa_sw_slot(min_k_block, kv_cap, sw_mask);
    auto wrap_slot = [&](int s, int abs_p) -> int {
        if (kv_cap <= 0) return s;
        if (sw_mask > 0) return s & sw_mask;
        if (fast_wrap) return (s >= kv_cap) ? (s - kv_cap) : s;
        return fa_sw_slot(abs_p, kv_cap, sw_mask);
    };

    const size_t kv_row_stride = static_cast<size_t>(n_kv) * D;
    const size_t kv_h_off = static_cast<size_t>(kv_h) * D;

    auto load_tile = [&](int buf, int k0, int sl_k0) {
        if constexpr (KV_FMT == 0) {
            const auto* ck16 = static_cast<const __half*>(cache_k);
            const auto* cv16 = static_cast<const __half*>(cache_v);
            if constexpr (Q_WAVES == 8) {
                // 256 threads load 16x128 K (1 uint4/thread) + first 128 threads load & 4x4-transpose 16x128 V.
                const int kt = tid >> 4;
                const int kd8 = (tid & 15) << 3;
                const int kp = k0 + kt;
                *reinterpret_cast<uint4*>(&s_k[buf][kt][kd8]) = (kp <= max_k_block)
                    ? __ldg(reinterpret_cast<const uint4*>(ck16 + static_cast<size_t>(wrap_slot(sl_k0 + kt, kp)) * kv_row_stride + kv_h_off + kd8))
                    : make_uint4(0u, 0u, 0u, 0u);
                if (tid < 128) {
                    const int v_d0 = (tid & 31) << 2;
                    const int v_kt0 = (tid >> 5) << 2;
                    uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u), r2 = make_uint2(0u, 0u), r3 = make_uint2(0u, 0u);
                    if (k0 + v_kt0 + 3 <= max_k_block) {
                        r0 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 0, k0 + v_kt0 + 0)) * kv_row_stride + kv_h_off + v_d0));
                        r1 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 1, k0 + v_kt0 + 1)) * kv_row_stride + kv_h_off + v_d0));
                        r2 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 2, k0 + v_kt0 + 2)) * kv_row_stride + kv_h_off + v_d0));
                        r3 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 3, k0 + v_kt0 + 3)) * kv_row_stride + kv_h_off + v_d0));
                    } else {
                        if (k0 + v_kt0 + 0 <= max_k_block) r0 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 0, k0 + v_kt0 + 0)) * kv_row_stride + kv_h_off + v_d0));
                        if (k0 + v_kt0 + 1 <= max_k_block) r1 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 1, k0 + v_kt0 + 1)) * kv_row_stride + kv_h_off + v_d0));
                        if (k0 + v_kt0 + 2 <= max_k_block) r2 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 2, k0 + v_kt0 + 2)) * kv_row_stride + kv_h_off + v_d0));
                        if (k0 + v_kt0 + 3 <= max_k_block) r3 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 3, k0 + v_kt0 + 3)) * kv_row_stride + kv_h_off + v_d0));
                    }
                    *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 0][v_kt0]) = make_uint2((r0.x & 0xFFFFu) | (r1.x << 16), (r2.x & 0xFFFFu) | (r3.x << 16));
                    *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 1][v_kt0]) = make_uint2((r0.x >> 16) | (r1.x & 0xFFFF0000u), (r2.x >> 16) | (r3.x & 0xFFFF0000u));
                    *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 2][v_kt0]) = make_uint2((r0.y & 0xFFFFu) | (r1.y << 16), (r2.y & 0xFFFFu) | (r3.y << 16));
                    *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 3][v_kt0]) = make_uint2((r0.y >> 16) | (r1.y & 0xFFFF0000u), (r2.y >> 16) | (r3.y & 0xFFFF0000u));
                }
            } else {
                // 128 threads: 2x uint4 K loads + 1x 4x4-transposed V load.
                const int kt_t = tid >> 4;
                const int kd8 = (tid & 15) << 3;
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int kt = it * 8 + kt_t;
                    const int kp = k0 + kt;
                    *reinterpret_cast<uint4*>(&s_k[buf][kt][kd8]) = (kp <= max_k_block)
                        ? __ldg(reinterpret_cast<const uint4*>(ck16 + static_cast<size_t>(wrap_slot(sl_k0 + kt, kp)) * kv_row_stride + kv_h_off + kd8))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                const int v_d0 = (tid & 31) << 2;
                const int v_kt0 = (tid >> 5) << 2;
                uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u), r2 = make_uint2(0u, 0u), r3 = make_uint2(0u, 0u);
                if (k0 + v_kt0 + 3 <= max_k_block) {
                    r0 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 0, k0 + v_kt0 + 0)) * kv_row_stride + kv_h_off + v_d0));
                    r1 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 1, k0 + v_kt0 + 1)) * kv_row_stride + kv_h_off + v_d0));
                    r2 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 2, k0 + v_kt0 + 2)) * kv_row_stride + kv_h_off + v_d0));
                    r3 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 3, k0 + v_kt0 + 3)) * kv_row_stride + kv_h_off + v_d0));
                } else {
                    if (k0 + v_kt0 + 0 <= max_k_block) r0 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 0, k0 + v_kt0 + 0)) * kv_row_stride + kv_h_off + v_d0));
                    if (k0 + v_kt0 + 1 <= max_k_block) r1 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 1, k0 + v_kt0 + 1)) * kv_row_stride + kv_h_off + v_d0));
                    if (k0 + v_kt0 + 2 <= max_k_block) r2 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 2, k0 + v_kt0 + 2)) * kv_row_stride + kv_h_off + v_d0));
                    if (k0 + v_kt0 + 3 <= max_k_block) r3 = __ldg(reinterpret_cast<const uint2*>(cv16 + static_cast<size_t>(wrap_slot(sl_k0 + v_kt0 + 3, k0 + v_kt0 + 3)) * kv_row_stride + kv_h_off + v_d0));
                }
                *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 0][v_kt0]) = make_uint2((r0.x & 0xFFFFu) | (r1.x << 16), (r2.x & 0xFFFFu) | (r3.x << 16));
                *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 1][v_kt0]) = make_uint2((r0.x >> 16) | (r1.x & 0xFFFF0000u), (r2.x >> 16) | (r3.x & 0xFFFF0000u));
                *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 2][v_kt0]) = make_uint2((r0.y & 0xFFFFu) | (r1.y << 16), (r2.y & 0xFFFFu) | (r3.y << 16));
                *reinterpret_cast<uint2*>(&s_vt[buf][v_d0 + 3][v_kt0]) = make_uint2((r0.y >> 16) | (r1.y & 0xFFFF0000u), (r2.y >> 16) | (r3.y & 0xFFFF0000u));
            }
        } else {
            constexpr int q_iters = (K_TILE * D) / THREADS;  // 8 for 8w, 16 for 4w
#pragma unroll
            for (int i = 0; i < q_iters; ++i) {
                const int idx = tid + i * THREADS;
                const int kt = idx >> 7;
                const int d  = idx & 127;
                const int kp = k0 + kt;
                if (kp <= max_k_block) {
                    const int sl = wrap_slot(sl_k0 + kt, kp);
                    s_k[buf][kt][d]  = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, sl, kv_h, d, n_kv));
                    s_vt[buf][d][kt] = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, sl, kv_h, d, n_kv));
                } else {
                    s_k[buf][kt][d]  = static_cast<_Float16>(0.0f);
                    s_vt[buf][d][kt] = static_cast<_Float16>(0.0f);
                }
            }
        }
    };

    int cur_buf = 0;
    if constexpr (DoubleBuf) {
        if (min_k_block <= max_k_block) load_tile(0, min_k_block, slot_k0);
        hip_dev::lds_barrier();
    }

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        if constexpr (!DoubleBuf) {
            load_tile(0, k0, slot_k0);
            hip_dev::lds_barrier();
        } else {
            const int nk0 = k0 + K_TILE;
            if (nk0 <= max_k_block) load_tile(cur_buf ^ 1, nk0, wrap_slot(slot_k0 + K_TILE, nk0));
        }

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[cur_buf][l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP exact online softmax (bit-identical to baseline expf)
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                const float new_m  = fmaxf(m_max[i], tile_m);
                const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][i] *= alpha;
                }
                l_sum[i] = l_sum[i] * alpha + tile_l;
                m_max[i] = new_m;
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P * V
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[cur_buf][dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
        slot_k0 = wrap_slot(slot_k0 + K_TILE, k0 + K_TILE);
        if constexpr (DoubleBuf) cur_buf ^= 1;
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

template <int KV_FMT>
inline bool launch_flash_prefill_wmma_fmt(
    const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv,
    int sw_win, int kv_cap, int sw_mask, float scale, hipStream_t stream) {
    // Global attention (sw_win == 0): min_k_block == 0 for every row, so Q_WAVES=8 double-buffered is 0-bit-diff!
    // SWA (sw_win > 0): Q_WAVES=4 preserves exact 4-row min_k_block alignment (0-bit-diff!).
    if (sw_win <= 0 && T >= 128) {
        const dim3 grid(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>(n_kv));
        k_hip_flash_prefill_gqa16_wmma<KV_FMT, 8, true><<<grid, 256, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
    } else {
        const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
        k_hip_flash_prefill_gqa16_wmma<KV_FMT, 4, false><<<grid, 128, 0, stream>>>(
            q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace detail

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    switch (kv_fmt) {
        case 0: return detail::launch_flash_prefill_wmma_fmt<0>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        case 1: return detail::launch_flash_prefill_wmma_fmt<1>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        case 2: return detail::launch_flash_prefill_wmma_fmt<2>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        case 3: return detail::launch_flash_prefill_wmma_fmt<3>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        case 4: return detail::launch_flash_prefill_wmma_fmt<4>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        case 5: return detail::launch_flash_prefill_wmma_fmt<5>(q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, stream);
        default: return false;
    }
}

}  // namespace strata::glimmer::hip_fa
