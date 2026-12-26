// ncx_sm86_experts.cuh - int8 (dp4a) routed-expert kernels for the Ampere class (nc-sm86 lane). Included by ncx_kernels.cu.
//
// Why: on the RTX 3090 the float expert kernels (k_expert_w1 / k_expert_w2) run at 140-200 GB/s of weight bytes against a
// 700-800 GB/s stream bound, and their time scales with the pair count (ALU / issue bound, not latency bound): every weight costs an
// int->float convert (quarter rate), a select and an FMA. Here the activation (latent z, then relu^2 of the first matrix) is
// quantised once per 128-block (to 16 bits split in two int8 planes, or to int8 alone), the weights are decoded to packed int8 and
// dotted with dp4a (4 MACs per instruction), and one int->float convert + one FMA is paid per 8 weights instead of per weight.
//
//   MXFP4 : 4 nibbles -> 4 int8 (2 x E2M1) with two PRMT lookups. The PRMT decode idea is alesha-pro's
//           (nc_mxfp4_decode_sm86.cuh of the fork branch mistral5-nano-sm86, commit 347f7427e6, MIT); the constants below were
//           re-derived and are checked by the per-pair comparison in `ncx kbench`.
//   S3_K  : signed bytes 2q-7 from a 4096-entry shared-memory table indexed by (4 low-2-bit fields, 4 high bits).
//   E8P   : lattice magnitudes (0..4) from the pack's table, signs with dp4a(m,x) - 2 dp4a(m & signmask, x).
//   Epilogue of the first matrix: relu^2 (+ FWHT128 when the second matrix is rotated) + quantisation, written once per pair,
//   so the second matrix does not recompute 4096 tanh per block.
//   mode 2 (X16): x = hi * 256 + lo with both planes int8 (balanced split), two dp4a chains, no activation rounding noise to speak of;
//   mode 1: int8 activation (per-pair relL2 about 1.5% against the float path, mode 2: see kbench).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
// MXFP4 PRMT decode idea: Copyright (c) 2026 alesha-pro, MIT.
#pragma once

#define NCX_STR_(x) #x
#define NCX_STR(x) NCX_STR_(x)
#ifndef NCX_W1G_UNROLL
#define NCX_W1G_UNROLL 1  // sp-moe experiment: row groups of the first matrix kept in flight together (1 = one group at a time)
#endif
#ifndef NCX_W2S_UNROLL
#define NCX_W2S_UNROLL 1  // sp-moe experiment: superblock quads of the second matrix
#endif
namespace sm86q {

// 4 E2M1 nibbles (low 16 bits of x) -> 4 packed int8 holding 2 * value. Per byte: p = prmt of the positive magnitudes {0,1,2,3,4,6,8,12}
// (PRMT sign-replicate mode, selector bit 3, yields 0 for negative nibbles); n = the same table in offset form (0x80 - v) selected for
// negative nibbles only (the selector is flipped by xor 0x8888); y = p | n; bit 7 of the negative bytes comes from bit 6 of y.
#if defined(STRATA_USE_HIP)
// AMD: v_perm_b32 through __byte_perm + a SWAR sign flip (ncx_codec.cuh e2m1x2_4): the same 4 x (2 * E2M1) int8 values
__device__ __forceinline__ int mx4_i8(uint32_t x) { return (int)e2m1x2_4(x); }
#else
__device__ __forceinline__ int mx4_i8(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 p,n,c,y,z; xor.b32 c,%1,0x8888;"
        " prmt.b32 p,0x03020100,0x0c080604,%1; prmt.b32 n,0x7d7e7f00,0x74787a7c,c;"
        " or.b32 y,p,n; shl.b32 z,y,1; lop3.b32 %0,y,z,0x80808080,0xf8; }"
        : "=r"(d)
        : "r"(x));
    return (int)d;
}
#endif

// Quantise 4 floats per lane of one 128-block (a whole warp). X16: 16-bit value q = x * 32512 / max split as q = hi * 256 + lo with
// hi, lo in [-128, 127] (hi plane returned in wh, lo plane in wl); else int8 (q in [-127, 127], wl unused).
template <bool X16>
__device__ __forceinline__ void quant128(const float (&v)[4], float& scale, uint32_t& wh, uint32_t& wl) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    constexpr float QMAX = X16 ? 32512.0f : 127.0f;
    scale = m > 0.f ? m * (1.0f / QMAX) : 1.0f;
    const float inv = m > 0.f ? QMAX / m : 0.f;
    wh = 0;
    wl = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(v[i] * inv);
        q = max(-(int)QMAX, min((int)QMAX, q));
        if constexpr (X16) {
            const int hi = (q + 128) >> 8;
            const int lo = q - hi * 256;
            wh |= (uint32_t)(hi & 255) << (8 * i);
            wl |= (uint32_t)(lo & 255) << (8 * i);
        } else {
            wh |= (uint32_t)(q & 255) << (8 * i);
        }
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; adding signed v never overflows the mantissa,
// yielding bit-exact (float)v using full-rate ops instead of quarter-rate I2F on sm_86.
__device__ __forceinline__ float i2f_fast(int v) {
    return __uint_as_float(0x4B400000u + (uint32_t)v) - 12582912.0f;
}

// S3_K table: index = (low 8 bits: 4 two-bit fields) | (4 high bits) << 8 -> 4 signed bytes 2q-7, q = field + 4 * highbit
__device__ __forceinline__ void init_s3_lut(uint32_t* lut) {
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        uint32_t w = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int q = ((i >> (2 * k)) & 3) + 4 * ((i >> (8 + k)) & 1);
            w |= (uint32_t)((2 * q - 7) & 255) << (8 * k);
        }
        lut[i] = w;
    }
}

// integer dot of one 8-weight unit (S3_K / E8P superblock layouts) with two packed activation words
template <int C>
__device__ __forceinline__ int unit_int(const SbRaw& r, int x0, int x1, const uint32_t* lut) {
    if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t S0 = ((sg & 15u) * 0x00204081u & 0x01010101u) * 255u, S1 = (((sg >> 4) & 15u) * 0x00204081u & 0x01010101u) * 255u;
        int d = __dp4a((int)r.b, x0, 0);
        d = __dp4a((int)r.c, x1, d);
        int n = __dp4a((int)(r.b & S0), x0, 0);
        n = __dp4a((int)(r.c & S1), x1, n);
        return d - 2 * n;
    } else {
        const uint32_t i0 = (r.a & 0xFFu) | ((r.b & 0xFu) << 8), i1 = ((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8);
        int s = __dp4a((int)lut[i0], x0, 0);
        return __dp4a((int)lut[i1], x1, s);
    }
}
template <int C, bool X16>
__device__ __forceinline__ float unit_val(const SbRaw& r, int2 xh, int2 xl, const uint32_t* lut) {
    const float sh = i2f_fast(unit_int<C>(r, xh.x, xh.y, lut));
    float fs = sh;
    if constexpr (X16) fs = fmaf(sh, 256.0f, i2f_fast(unit_int<C>(r, xl.x, xl.y, lut)));
    return fs * (C == DC_S3 ? 0.5f * r.eff : r.eff);
}
template <bool X16>
__device__ __forceinline__ float mx_val(uint32_t w, int2 xh, int2 xl, uint32_t e) {
    const int m0 = mx4_i8(w), m1 = mx4_i8(w >> 16);
    int s = __dp4a(m0, xh.x, 0x4B400000);
    s = __dp4a(m1, xh.y, s);
    float fs = __uint_as_float((uint32_t)s) - 12582912.0f;
    if constexpr (X16) {
        int t = __dp4a(m0, xl.x, 0x4B400000);
        t = __dp4a(m1, xl.y, t);
        fs = fmaf(fs, 256.0f, __uint_as_float((uint32_t)t) - 12582912.0f);
    }
    return fs * (e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23));  // the pack defines UE8M0 255 as 0 (not inf)
}

// ------------------------------------------------------------------------------------------------
// First matrix: block = 128 rows of one pair (8 warps x 16 rows, 4 rows per step). Epilogue: relu^2 (+FWHT128 when the second
// matrix is rotated), quantisation of the 128 outputs -> aq[p][plane][chunk*128 ..], scale -> as[p][chunk].
// aq layout per pair: 8192 bytes, hi plane at 0, lo plane at 4096 (X16 only).
// ------------------------------------------------------------------------------------------------
template <int C, bool X16>
__device__ __forceinline__ void w1_group(const ExpDesc& d, int r0, int lane, const int2 (&xh)[3], const int2 (&xlo)[3], const float (&xl)[3],
                                         const uint8_t* e8p, const uint32_t* lut, float (&acc)[4]) {
    constexpr int ROWS = 4096, COLS = 768;
    if constexpr (C == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        uint32_t wv[4][3], ev[4][3];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                wv[j][it] = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
                ev[j][it] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
            }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = 0.f;
            #pragma unroll
            for (int it = 0; it < 3; ++it) a = fmaf(mx_val<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
            acc[j] = a;
        }
    } else {
        SbRaw rr[4][COLS / 256];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(C, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load2(C, rr[j][sbi], e8p);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = 0.f;
            #pragma unroll
            for (int sbi = 0; sbi < COLS / 256; ++sbi) a = fmaf(unit_val<C, X16>(rr[j][sbi], xh[sbi], xlo[sbi], lut), xl[sbi], a);
            acc[j] = a;
        }
    }
}

// sp-micro: MXFP4 first matrix, weight words / UE8M0 scales of one 4-row group (the loads of w1_group's MX branch, split out so the next
// group's words can be requested before the current group is multiplied, and the first group's before the activation prologue)
__device__ __forceinline__ void w1_mx_load(const ExpDesc& d, int r0, int lane, uint32_t (&wv)[4][3], uint32_t (&ev)[4][3]) {
    constexpr int ROWS = 4096, COLS = 768;
    const uint8_t* wb = d.base;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            wv[j][it] = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
            ev[j][it] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
        }
}

template <bool X16, bool MX_U4 = false>
__global__ void __launch_bounds__(256) k_w1q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                             const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float clamp_scale,
                                             int8_t* __restrict__ aq, float* __restrict__ asc, int p_off = 0) {
    constexpr int COLS = 768;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) int8_t xr[X16 ? COLS : 16];
    __shared__ float xsc[6];
    __shared__ __align__(16) float hs[128];
    __shared__ __align__(16) uint32_t lut[4096];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // sp-moe: expert not in pool (device-side residency table): another launch computes this pair
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (d.c1 == DC_S3) init_s3_lut(lut);
    const int chunk = blockIdx.x;
#if defined(STRATA_USE_HIP)
    if constexpr (MX_U4) {
        if (d.c1 == DC_MX) {
            constexpr int ROWS = 4096;
            const int sub = lane & 7, wrow = lane >> 3;
            const uint8_t* wb = d.base;
            const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
            const int r0_init = chunk * 128 + warp * 16 + wrow;
            uint4 wn0 = *reinterpret_cast<const uint4*>(wb + (size_t)r0_init * 384 + sub * 16);
            uint4 wn1 = *reinterpret_cast<const uint4*>(wb + (size_t)r0_init * 384 + (8 + sub) * 16);
            uint4 wn2 = *reinterpret_cast<const uint4*>(wb + (size_t)r0_init * 384 + (16 + sub) * 16);
            uint32_t en0 = sb[(size_t)r0_init * 24 + sub];
            uint32_t en1 = sb[(size_t)r0_init * 24 + 8 + sub];
            uint32_t en2 = sb[(size_t)r0_init * 24 + 16 + sub];
            if (warp < COLS / 128) {
                float v[4];
                const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
                float sc; uint32_t wh, wl;
                quant128<X16>(v, sc, wh, wl);
                *reinterpret_cast<uint32_t*>(xq + warp * 128 + lane * 4) = wh;
                if constexpr (X16) *reinterpret_cast<uint32_t*>(xr + warp * 128 + lane * 4) = wl;
                if (lane == 0) xsc[warp] = sc;
            }
            __syncthreads();
            uint4 ux0[3], ux1[3], ul0[3], ul1[3];
            float uxs[3];
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int b = it * 8 + sub;
                ux0[it] = *reinterpret_cast<const uint4*>(xq + b * 32);
                ux1[it] = *reinterpret_cast<const uint4*>(xq + b * 32 + 16);
                if constexpr (X16) {
                    ul0[it] = *reinterpret_cast<const uint4*>(xr + b * 32);
                    ul1[it] = *reinterpret_cast<const uint4*>(xr + b * 32 + 16);
                } else {
                    ul0[it] = make_uint4(0, 0, 0, 0);
                    ul1[it] = make_uint4(0, 0, 0, 0);
                }
                uxs[it] = xsc[b >> 2];
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint4 w0 = wn0, w1 = wn1, w2 = wn2;
                const uint32_t e0 = en0, e1 = en1, e2 = en2;
                if (g < 3) {
                    const int rn = chunk * 128 + warp * 16 + (g + 1) * 4 + wrow;
                    wn0 = *reinterpret_cast<const uint4*>(wb + (size_t)rn * 384 + sub * 16);
                    wn1 = *reinterpret_cast<const uint4*>(wb + (size_t)rn * 384 + (8 + sub) * 16);
                    wn2 = *reinterpret_cast<const uint4*>(wb + (size_t)rn * 384 + (16 + sub) * 16);
                    en0 = sb[(size_t)rn * 24 + sub];
                    en1 = sb[(size_t)rn * 24 + 8 + sub];
                    en2 = sb[(size_t)rn * 24 + 16 + sub];
                }
                auto dot32 = [&](uint4 w, uint32_t e, const uint4& xh0, const uint4& xh1, const uint4& xl0, const uint4& xl1) -> float {
                    const int m0 = mx4_i8(w.x), m1 = mx4_i8(w.x >> 16), m2 = mx4_i8(w.y), m3 = mx4_i8(w.y >> 16);
                    const int m4 = mx4_i8(w.z), m5 = mx4_i8(w.z >> 16), m6 = mx4_i8(w.w), m7 = mx4_i8(w.w >> 16);
                    int s = __dp4a(m0, (int)xh0.x, 0);
                    s = __dp4a(m1, (int)xh0.y, s); s = __dp4a(m2, (int)xh0.z, s); s = __dp4a(m3, (int)xh0.w, s);
                    s = __dp4a(m4, (int)xh1.x, s); s = __dp4a(m5, (int)xh1.y, s); s = __dp4a(m6, (int)xh1.z, s); s = __dp4a(m7, (int)xh1.w, s);
                    float fs = (float)s;
                    if constexpr (X16) {
                        int tt = __dp4a(m0, (int)xl0.x, 0);
                        tt = __dp4a(m1, (int)xl0.y, tt); tt = __dp4a(m2, (int)xl0.z, tt); tt = __dp4a(m3, (int)xl0.w, tt);
                        tt = __dp4a(m4, (int)xl1.x, tt); tt = __dp4a(m5, (int)xl1.y, tt); tt = __dp4a(m6, (int)xl1.z, tt); tt = __dp4a(m7, (int)xl1.w, tt);
                        fs = fmaf(fs, 256.0f, (float)tt);
                    }
                    return fs * (e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23));
                };
                float a = fmaf(dot32(w0, e0, ux0[0], ux1[0], ul0[0], ul1[0]), uxs[0], 0.f);
                a = fmaf(dot32(w1, e1, ux0[1], ux1[1], ul0[1], ul1[1]), uxs[1], a);
                a = fmaf(dot32(w2, e2, ux0[2], ux1[2], ul0[2], ul1[2]), uxs[2], a);
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                if (sub == 0) hs[warp * 16 + g * 4 + wrow] = a;
            }
            __syncthreads();
            if (warp == 0) {
                const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
                float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
                if (d.flags & 2) warp_fwht128(v, lane);
                float sc; uint32_t wh, wl;
                quant128<X16>(v, sc, wh, wl);
                int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
                *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
                if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
                if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
            }
            return;
        }
    }
#endif
    // sp-micro: MXFP4 weights do not depend on the activation: request group 0 now, so its DRAM latency overlaps the prologue below
    const bool mx = d.c1 == DC_MX;
    uint32_t wvn[4][3], evn[4][3];
    if (mx) w1_mx_load(d, chunk * 128 + warp * 16, lane, wvn, evn);
    if (warp < COLS / 128) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        quant128<X16>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(xq + warp * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(xr + warp * 128 + lane * 4) = wl;
        if (lane == 0) xsc[warp] = sc;
    }
    __syncthreads();
    int2 xh[3], xlo[3];
    float xl[3];
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        xh[it] = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
        if constexpr (X16) xlo[it] = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
        else xlo[it] = make_int2(0, 0);
        xl[it] = xsc[it * 2 + (lane >> 4)];
    }
    if (mx) {
        // software pipeline: the words of group g+1 are in flight while group g is multiplied (same arithmetic, same order)
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t wv[4][3], ev[4][3];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int it = 0; it < 3; ++it) { wv[j][it] = wvn[j][it]; ev[j][it] = evn[j][it]; }
            if (g < 3) w1_mx_load(d, chunk * 128 + warp * 16 + (g + 1) * 4, lane, wvn, evn);
            float acc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = 0.f;
                #pragma unroll
                for (int it = 0; it < 3; ++it) a = fmaf(mx_val<X16>(wv[j][it], xh[it], xlo[it], ev[j][it]), xl[it], a);
                acc[j] = a;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum(acc[j]);
                if (lane == 0) hs[warp * 16 + g * 4 + j] = v;
            }
        }
    } else {
        _Pragma(NCX_STR(unroll NCX_W1G_UNROLL))
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 128 + warp * 16 + g * 4;
            float acc[4];
            if (d.c1 == DC_E8P) w1_group<DC_E8P, X16>(d, r0, lane, xh, xlo, xl, e8p, lut, acc);
            else w1_group<DC_S3, X16>(d, r0, lane, xh, xlo, xl, e8p, lut, acc);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = warp_sum(acc[j]);
                if (lane == 0) hs[warp * 16 + g * 4 + j] = v;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        quant128<X16>(v, sc, wh, wl);
        int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
        *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
        if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
    }
}

// ------------------------------------------------------------------------------------------------
// Second matrix: block = 8*RW rows of one pair, a warp owns RW rows and walks the 16 superblocks of each.
// ------------------------------------------------------------------------------------------------
template <int C, int RW, bool X16>
__device__ __forceinline__ void w2_rows(const ExpDesc& d, int r0, int lane, const int8_t* xq, const int8_t* xr, const float* xsc,
                                        const uint8_t* e8p, const uint32_t* lut, float (&acc)[RW]) {
    constexpr int ROWS = 768, COLS = 4096;
    const uint8_t* base = d.base + d.w2off;
    if constexpr (C == DC_MX) {
        const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int i0 = 0; i0 < 16; i0 += 8) {
            uint32_t wv[RW][8], ev[RW][8];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int it = i0 + u;
                    wv[j][u] = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
                    ev[j][u] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
                }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int it = i0 + u;
                const int2 xh = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
                int2 xlo = make_int2(0, 0);
                if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
                const float xl = xsc[it * 2 + (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j] = fmaf(mx_val<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j]);
            }
        }
    } else {
        _Pragma(NCX_STR(unroll NCX_W2S_UNROLL))
        for (int s0 = 0; s0 < 16; s0 += 4) {
            SbRaw rr[RW][4];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load1(C, base, ROWS, COLS, r0 + j, s0 + u, lane, rr[j][u]);
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load2(C, rr[j][u], e8p);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int2 xh = *reinterpret_cast<const int2*>(xq + (s0 + u) * 256 + lane * 8);
                int2 xlo = make_int2(0, 0);
                if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + (s0 + u) * 256 + lane * 8);
                const float xl = xsc[(s0 + u) * 2 + (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < RW; ++j) acc[j] = fmaf(unit_val<C, X16>(rr[j][u], xh, xlo, lut), xl, acc[j]);
            }
        }
    }
}

// sp-micro: MXFP4 second matrix, the words / scales of 8 superblocks (half of a row) for RW rows, requested without touching the activation
template <int RW>
__device__ __forceinline__ void w2_mx_load(const ExpDesc& d, int r0, int lane, int i0, uint32_t (&wv)[RW][8], uint32_t (&ev)[RW][8]) {
    constexpr int ROWS = 768, COLS = 4096;
    const uint8_t* base = d.base + d.w2off;
    const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int it = i0 + u;
            wv[j][u] = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + it * 128 + lane * 4);
            ev[j][u] = sb[(size_t)(r0 + j) * (COLS >> 5) + it * 8 + (lane >> 2)];
        }
}
template <int RW, bool X16>
__device__ __forceinline__ void w2_mx_mul(int i0, int lane, const int8_t* xq, const int8_t* xr, const float* xsc, const uint32_t (&wv)[RW][8],
                                          const uint32_t (&ev)[RW][8], float (&acc)[RW]) {
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int it = i0 + u;
        const int2 xh = *reinterpret_cast<const int2*>(xq + it * 256 + lane * 8);
        int2 xlo = make_int2(0, 0);
        if constexpr (X16) xlo = *reinterpret_cast<const int2*>(xr + it * 256 + lane * 8);
        const float xl = xsc[it * 2 + (lane >> 4)];
        #pragma unroll
        for (int j = 0; j < RW; ++j) acc[j] = fmaf(mx_val<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j]);
    }
}

template <int RW, bool X16, bool MX_U4 = false>
__global__ void __launch_bounds__(256) k_w2q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                             const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
                                             float* __restrict__ y, int p_off = 0) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) int8_t xr[X16 ? COLS : 16];
    __shared__ float xsc[32];
    __shared__ __align__(16) uint32_t lut[4096];
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // see k_w1q
    if ((d.flags & EXP_FLAG_W2_MX_COL) != 0u) return;  // handled by k_w2q_mx_col (column-major zero-skipping MXFP4)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (d.c2 == DC_S3) init_s3_lut(lut);
    const int r0 = blockIdx.x * (8 * RW) + warp * RW;
    // sp-micro: MXFP4 words of the first half of the rows are requested before the activation is staged and the barrier is passed
    const bool mx = d.c2 == DC_MX;
#if defined(STRATA_USE_HIP)
    if constexpr (MX_U4) {
        if (mx) {
            const int sub = lane & 15, wrow = lane >> 4;
            const int r = blockIdx.x * 16 + warp * 2 + wrow;
            const uint8_t* wb = d.base + d.w2off;
            const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
            const uint8_t* wr = wb + (size_t)r * 2048;
            const uint8_t* sr = sb + (size_t)r * 128;
            uint4 wa0 = *reinterpret_cast<const uint4*>(wr + sub * 16);
            uint4 wa1 = *reinterpret_cast<const uint4*>(wr + (16 + sub) * 16);
            uint4 wa2 = *reinterpret_cast<const uint4*>(wr + (32 + sub) * 16);
            uint4 wa3 = *reinterpret_cast<const uint4*>(wr + (48 + sub) * 16);
            uint32_t ea0 = sr[sub], ea1 = sr[16 + sub], ea2 = sr[32 + sub], ea3 = sr[48 + sub];
            const int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
            *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + threadIdx.x * 16);
            if constexpr (X16) *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + threadIdx.x * 16);
            if (threadIdx.x < 32) xsc[threadIdx.x] = asc[(size_t)p * 32 + threadIdx.x];
            __syncthreads();
            uint4 wb0 = *reinterpret_cast<const uint4*>(wr + (64 + sub) * 16);
            uint4 wb1 = *reinterpret_cast<const uint4*>(wr + (80 + sub) * 16);
            uint4 wb2 = *reinterpret_cast<const uint4*>(wr + (96 + sub) * 16);
            uint4 wb3 = *reinterpret_cast<const uint4*>(wr + (112 + sub) * 16);
            uint32_t eb0 = sr[64 + sub], eb1 = sr[80 + sub], eb2 = sr[96 + sub], eb3 = sr[112 + sub];
            auto dot32_at = [&](uint4 w, uint32_t e, int b) -> float {
                const uint4 xh0 = *reinterpret_cast<const uint4*>(xq + b * 32);
                const uint4 xh1 = *reinterpret_cast<const uint4*>(xq + b * 32 + 16);
                const int m0 = mx4_i8(w.x), m1 = mx4_i8(w.x >> 16), m2 = mx4_i8(w.y), m3 = mx4_i8(w.y >> 16);
                const int m4 = mx4_i8(w.z), m5 = mx4_i8(w.z >> 16), m6 = mx4_i8(w.w), m7 = mx4_i8(w.w >> 16);
                int s = __dp4a(m0, (int)xh0.x, 0);
                s = __dp4a(m1, (int)xh0.y, s); s = __dp4a(m2, (int)xh0.z, s); s = __dp4a(m3, (int)xh0.w, s);
                s = __dp4a(m4, (int)xh1.x, s); s = __dp4a(m5, (int)xh1.y, s); s = __dp4a(m6, (int)xh1.z, s); s = __dp4a(m7, (int)xh1.w, s);
                float fs = (float)s;
                if constexpr (X16) {
                    const uint4 xl0 = *reinterpret_cast<const uint4*>(xr + b * 32);
                    const uint4 xl1 = *reinterpret_cast<const uint4*>(xr + b * 32 + 16);
                    int tt = __dp4a(m0, (int)xl0.x, 0);
                    tt = __dp4a(m1, (int)xl0.y, tt); tt = __dp4a(m2, (int)xl0.z, tt); tt = __dp4a(m3, (int)xl0.w, tt);
                    tt = __dp4a(m4, (int)xl1.x, tt); tt = __dp4a(m5, (int)xl1.y, tt); tt = __dp4a(m6, (int)xl1.z, tt); tt = __dp4a(m7, (int)xl1.w, tt);
                    fs = fmaf(fs, 256.0f, (float)tt);
                }
                return fs * (e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23)) * xsc[b >> 2];
            };
            float a = dot32_at(wa0, ea0, sub) + dot32_at(wa1, ea1, 16 + sub) + dot32_at(wa2, ea2, 32 + sub) + dot32_at(wa3, ea3, 48 + sub);
            a += dot32_at(wb0, eb0, 64 + sub) + dot32_at(wb1, eb1, 80 + sub) + dot32_at(wb2, eb2, 96 + sub) + dot32_at(wb3, eb3, 112 + sub);
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (sub == 0) y[(size_t)p * ROWS + r] = a;
            return;
        }
    }
#endif
    uint32_t wa[RW][8], ea[RW][8];
    if (mx) w2_mx_load<RW>(d, r0, lane, 0, wa, ea);
    const int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
    *reinterpret_cast<uint4*>(xq + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + threadIdx.x * 16);
    if constexpr (X16) *reinterpret_cast<uint4*>(xr + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + threadIdx.x * 16);
    if (threadIdx.x < 32) xsc[threadIdx.x] = asc[(size_t)p * 32 + threadIdx.x];
    __syncthreads();
    float acc[RW];
    #pragma unroll
    for (int j = 0; j < RW; ++j) acc[j] = 0.f;
    if (mx) {
        uint32_t wb[RW][8], eb[RW][8];
        w2_mx_load<RW>(d, r0, lane, 8, wb, eb);  // second half in flight while the first is multiplied
        w2_mx_mul<RW, X16>(0, lane, xq, xr, xsc, wa, ea, acc);
        w2_mx_mul<RW, X16>(8, lane, xq, xr, xsc, wb, eb, acc);
    } else if (d.c2 == DC_E8P) w2_rows<DC_E8P, RW, X16>(d, r0, lane, xq, xr, xsc, e8p, lut, acc);
    else w2_rows<DC_S3, RW, X16>(d, r0, lane, xq, xr, xsc, e8p, lut, acc);
    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0) y[(size_t)p * ROWS + r0 + j] = v;
    }
}

// Column-major zero-skipping MXFP4 w2 kernel (EXP_FLAG_W2_MX_COL = 4u).
// Layout: 6 stripes of 128 rows x 128 cells of 32 columns (2176 B/cell, exact same footprint as row-major DC_MX):
//   cell[0..127]       = 128 UE8M0 scales for rows [s*128 .. s*128+127] in block b
//   cell[128 + k*64+j] = low nibble row (s*128+j), high nibble row (s*128+64+j) for col (b*32+k), j in 0..63.
// Exploits ~83-86% ReLU^2 activation sparsity via 1-instruction wave-uniform __ballot_sync nonzero masks,
// skipping zero columns with exact INT32 dot products and 64-byte coalesced column loads.
template <bool X16>
__global__ void __launch_bounds__(256) k_w2q_mx_col(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                                                    const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                                    float* __restrict__ y, int p_off = 0) {
    constexpr int ROWS = 768, COLS = 4096;
    const int idx = (int)blockIdx.y + p_off;
    const int p = pl ? pl[idx] : idx;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr || (d.flags & EXP_FLAG_W2_MX_COL) == 0u) return;

    __shared__ __align__(16) int8_t xq[COLS];
    __shared__ __align__(16) int8_t xr[X16 ? COLS : 16];
    __shared__ float xsc[32];
    __shared__ float s_red[8][128];

    const int tid = (int)threadIdx.x;
    const int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
    *reinterpret_cast<uint4*>(xq + tid * 16) = *reinterpret_cast<const uint4*>(ap + tid * 16);
    if constexpr (X16) *reinterpret_cast<uint4*>(xr + tid * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + tid * 16);
    if (tid < 32) xsc[tid] = asc[(size_t)p * 32 + tid];
    __syncthreads();

    const int s = (int)blockIdx.x;  // stripe 0..5 (128 rows each)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint8_t* base = d.base + d.w2off + (size_t)s * (128u * 2176u);

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int b = warp; b < 128; b += 8) {
        const uint8_t xh_l = (uint8_t)xq[b * 32 + lane];
        const uint8_t xl_l = X16 ? (uint8_t)xr[b * 32 + lane] : 0u;
        uint32_t nz = __ballot_sync(0xffffffffu, (xh_l | xl_l) != 0u);
        if (nz == 0u) continue;

        const uint8_t* cell = base + (size_t)b * 2176u;
        const uint32_t e0 = cell[2 * lane];
        const uint32_t e1 = cell[2 * lane + 1];
        const uint32_t e2 = cell[2 * lane + 64];
        const uint32_t e3 = cell[2 * lane + 65];
        const uint8_t* col_base = cell + 128 + 2 * lane;

        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        while (nz != 0u) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            uint32_t xh4 = 0u, xl4 = 0u;
            int k0 = __ffs((int)nz) - 1; nz &= nz - 1u;
            w0 = (uint32_t)(*reinterpret_cast<const uint16_t*>(col_base + (size_t)k0 * 64u));
            xh4 = (uint32_t)(uint8_t)xq[b * 32 + k0];
            if constexpr (X16) xl4 = (uint32_t)(uint8_t)xr[b * 32 + k0];
            if (nz != 0u) {
                int k1 = __ffs((int)nz) - 1; nz &= nz - 1u;
                w1 = (uint32_t)(*reinterpret_cast<const uint16_t*>(col_base + (size_t)k1 * 64u));
                xh4 |= (uint32_t)(uint8_t)xq[b * 32 + k1] << 8;
                if constexpr (X16) xl4 |= (uint32_t)(uint8_t)xr[b * 32 + k1] << 8;
            }
            if (nz != 0u) {
                int k2 = __ffs((int)nz) - 1; nz &= nz - 1u;
                w2 = (uint32_t)(*reinterpret_cast<const uint16_t*>(col_base + (size_t)k2 * 64u));
                xh4 |= (uint32_t)(uint8_t)xq[b * 32 + k2] << 16;
                if constexpr (X16) xl4 |= (uint32_t)(uint8_t)xr[b * 32 + k2] << 16;
            }
            if (nz != 0u) {
                int k3 = __ffs((int)nz) - 1; nz &= nz - 1u;
                w3 = (uint32_t)(*reinterpret_cast<const uint16_t*>(col_base + (size_t)k3 * 64u));
                xh4 |= (uint32_t)(uint8_t)xq[b * 32 + k3] << 24;
                if constexpr (X16) xl4 |= (uint32_t)(uint8_t)xr[b * 32 + k3] << 24;
            }
            const uint32_t r0_n = (w0 & 0xFu) | ((w1 & 0xFu) << 4) | ((w2 & 0xFu) << 8) | ((w3 & 0xFu) << 12);
            const uint32_t r2_n = ((w0 >> 4) & 0xFu) | (((w1 >> 4) & 0xFu) << 4) | (((w2 >> 4) & 0xFu) << 8) | (((w3 >> 4) & 0xFu) << 12);
            const uint32_t r1_n = ((w0 >> 8) & 0xFu) | (((w1 >> 8) & 0xFu) << 4) | (((w2 >> 8) & 0xFu) << 8) | (((w3 >> 8) & 0xFu) << 12);
            const uint32_t r3_n = ((w0 >> 12) & 0xFu) | (((w1 >> 12) & 0xFu) << 4) | (((w2 >> 12) & 0xFu) << 8) | (((w3 >> 12) & 0xFu) << 12);
            const int m0 = mx4_i8(r0_n), m1 = mx4_i8(r1_n), m2 = mx4_i8(r2_n), m3 = mx4_i8(r3_n);
            s0 = __dp4a(m0, (int)xh4, s0);
            s1 = __dp4a(m1, (int)xh4, s1);
            s2 = __dp4a(m2, (int)xh4, s2);
            s3 = __dp4a(m3, (int)xh4, s3);
            if constexpr (X16) {
                t0 = __dp4a(m0, (int)xl4, t0);
                t1 = __dp4a(m1, (int)xl4, t1);
                t2 = __dp4a(m2, (int)xl4, t2);
                t3 = __dp4a(m3, (int)xl4, t3);
            }
        }
        const float xs = xsc[b >> 2];
        auto scale_add = [&](int sh, int sl, uint32_t e, float& acc) {
            const float fs = X16 ? fmaf((float)sh, 256.0f, (float)sl) : (float)sh;
            const float we = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            acc = fmaf(fs * we, xs, acc);
        };
        scale_add(s0, t0, e0, acc0);
        scale_add(s1, t1, e1, acc1);
        scale_add(s2, t2, e2, acc2);
        scale_add(s3, t3, e3, acc3);
    }

    s_red[warp][2 * lane]      = acc0;
    s_red[warp][2 * lane + 1]  = acc1;
    s_red[warp][2 * lane + 64] = acc2;
    s_red[warp][2 * lane + 65] = acc3;
    __syncthreads();

    if (tid < 128) {
        float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                  + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
        y[(size_t)p * ROWS + s * 128 + tid] = sum;
    }
}

// mode: g_expert_mode (kbench: 1 = first matrix only, 2 = second only); i8: 1 = int8 activations, 2 = 16-bit (two int8 planes)
inline bool g_w2_mx_col_any = false;
inline bool g_w2_mx_col_only = false;
inline void launch_pairs_q(const ExpDesc* tab, const int* ids, const int* pl, int np, int K10, float clamp_scale, const uint8_t* e8p,
                           ExpertScratch& sc, cudaStream_t st, int mode, int i8) {
#if defined(STRATA_USE_HIP)
    static const int mx_u4 = std::getenv("NCX_HIP_MX_U4") ? std::atoi(std::getenv("NCX_HIP_MX_U4")) : 0;
#else
    constexpr int mx_u4 = 0;
#endif
    if (mode != 2) {
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
#if defined(STRATA_USE_HIP)
            if (mx_u4 & 1) {
                if (i8 >= 2) k_w1q<true, true><<<dim3(4096 / 128, chunk), 256, 0, st>>>(tab, ids, pl, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as, p0);
                else k_w1q<false, true><<<dim3(4096 / 128, chunk), 256, 0, st>>>(tab, ids, pl, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as, p0);
            } else
#endif
            {
                if (i8 >= 2) k_w1q<true><<<dim3(4096 / 128, chunk), 256, 0, st>>>(tab, ids, pl, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as, p0);
                else k_w1q<false><<<dim3(4096 / 128, chunk), 256, 0, st>>>(tab, ids, pl, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as, p0);
            }
        }
    }
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
            if (g_w2_mx_col_any || g_w2_mx_col_only) {
                if (i8 >= 2) k_w2q_mx_col<true><<<dim3(6, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, sc.y, p0);
                else k_w2q_mx_col<false><<<dim3(6, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, sc.y, p0);
                if (g_w2_mx_col_only) continue;
            }
#if defined(STRATA_USE_HIP)
            if (mx_u4 & 2) {
                if (i8 >= 2) k_w2q<2, true, true><<<dim3(768 / 16, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, e8p, sc.y, p0);
                else k_w2q<2, false, true><<<dim3(768 / 16, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, e8p, sc.y, p0);
            } else
#endif
            {
                if (i8 >= 2) k_w2q<2, true><<<dim3(768 / 16, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, e8p, sc.y, p0);
                else k_w2q<2, false><<<dim3(768 / 16, chunk), 256, 0, st>>>(tab, ids, pl, sc.aq, sc.as, e8p, sc.y, p0);
            }
        }
    }
}

}  // namespace sm86q
