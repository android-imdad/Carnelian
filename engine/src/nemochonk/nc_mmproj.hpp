// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#if defined(__CUDACC__) || defined(__HIP__)
__device__ __forceinline__ uint16_t mmproj_f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float mmproj_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __global__ void k_mmproj_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = mmproj_f32_to_bf16_rn(src[i]);
}

static __global__ void k_mmproj_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ out_f32, uint16_t* __restrict__ out_bf16,
                                            int rows, int dim, float eps) {
    // 1 block (256 threads) per row -> fully coalesced 1024-byte transactions.
    // Double-precision accumulation (53-bit mantissa) makes (float)(ss / dim) exact to 0 ULP.
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float* row = x + (size_t)r * dim;
    double ss = 0.0;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const double v = (double)row[c];
        ss += v * v;
    }
    __shared__ double s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        double v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn((float)(s_red[0] / (double)dim), eps)));
    if (out_bf16) {
        uint16_t* dst = out_bf16 + (size_t)r * dim;
        for (int c = threadIdx.x; c < dim; c += blockDim.x)
            dst[c] = mmproj_f32_to_bf16_rn(__fmul_rn(__fmul_rn(row[c], inv), w[c]));
    } else {
        float* dst = out_f32 + (size_t)r * dim;
        for (int c = threadIdx.x; c < dim; c += blockDim.x)
            dst[c] = __fmul_rn(__fmul_rn(row[c], inv), w[c]);
    }
}

struct MmprojBicubicTap { int p[4]; float w[4]; };

static __global__ void k_mmproj_bicubic_patches(const uint8_t* __restrict__ rgb, int src_w,
                                                const MmprojBicubicTap* __restrict__ tx,
                                                const MmprojBicubicTap* __restrict__ ty,
                                                int dst_w, int dst_h, int ps, int nw,
                                                float mean0, float mean1, float mean2,
                                                float std0, float std1, float std2,
                                                float* __restrict__ patches) {
    const size_t total = (size_t)dst_h * (size_t)dst_w;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int x = (int)(idx % (size_t)dst_w);
    const int y = (int)(idx / (size_t)dst_w);
    const MmprojBicubicTap tyv = ty[y];
    const MmprojBicubicTap txv = tx[x];
    const int py = y / ps, ky = y - py * ps;
    const int px = x / ps, kx = x - px * ps;
    const int patch_elems = 3 * ps * ps;
    float* dst_patch = patches + (size_t)(py * nw + px) * patch_elems;
    const float means[3] = {mean0, mean1, mean2};
    const float stds[3]  = {std0, std1, std2};
    for (int c = 0; c < 3; ++c) {
        float v = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const size_t row_off = (size_t)tyv.p[j] * (size_t)src_w;
            for (int i = 0; i < 4; ++i) {
                const float pxv = (float)rgb[(row_off + (size_t)txv.p[i]) * 3u + (size_t)c];
                v = __fadd_rn(v, __fmul_rn(pxv, __fmul_rn(txv.w[i], tyv.w[j])));
            }
        }
        const float norm = __fdiv_rn(__fsub_rn(__fdiv_rn(v, 255.0f), means[c]), stds[c]);
        dst_patch[(size_t)(c * ps + ky) * ps + kx] = norm;
    }
}

static __global__ void k_mmproj_rope_transpose(const uint16_t* __restrict__ src_bf16, const float* __restrict__ src_f32,
                                               float* __restrict__ dst_hm, const float* __restrict__ rcos,
                                               const float* __restrict__ rsin, int r0, int n_rows, int N,
                                               int n_heads, int hd) {
    const int half = hd >> 1;
    const size_t total = (size_t)n_rows * (size_t)n_heads * (size_t)half;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int i = (int)(idx % (size_t)half);
    const size_t tmp = idx / (size_t)half;
    const int h = (int)(tmp % (size_t)n_heads);
    const int local_r = (int)(tmp / (size_t)n_heads);
    const int tok = r0 + local_r;
    const size_t s_off = ((size_t)local_r * n_heads + h) * hd + (size_t)(2 * i);
    const float x0 = src_bf16 ? mmproj_bf16_to_f32(src_bf16[s_off])     : src_f32[s_off];
    const float x1 = src_bf16 ? mmproj_bf16_to_f32(src_bf16[s_off + 1]) : src_f32[s_off + 1];
    const size_t c_off = (size_t)tok * hd + (size_t)(2 * i);
    const float cv = rcos[c_off];
    const float sv = rsin[c_off];
    const size_t d_off = ((size_t)h * N + tok) * hd + (size_t)(2 * i);
    dst_hm[d_off]     = __fsub_rn(__fmul_rn(x0, cv), __fmul_rn(x1, sv));
    dst_hm[d_off + 1] = __fadd_rn(__fmul_rn(x0, sv), __fmul_rn(x1, cv));
}

static __global__ void k_mmproj_transpose_to_hm(const uint16_t* __restrict__ src_bf16, const float* __restrict__ src_f32,
                                                float* __restrict__ dst_hm, int r0, int n_rows, int N,
                                                int n_heads, int hd) {
    const size_t total = (size_t)n_rows * (size_t)n_heads * (size_t)hd;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % (size_t)hd);
    const size_t tmp = idx / (size_t)hd;
    const int h = (int)(tmp % (size_t)n_heads);
    const int local_r = (int)(tmp / (size_t)n_heads);
    const int tok = r0 + local_r;
    const float v = src_bf16 ? mmproj_bf16_to_f32(src_bf16[idx]) : src_f32[idx];
    dst_hm[((size_t)h * N + tok) * hd + d] = v;
}

static __global__ void k_mmproj_scatter_head_out(const float* __restrict__ src_oh, uint16_t* __restrict__ dst_bf16,
                                                 float* __restrict__ dst_f32, int h, int q0, int n_rows,
                                                 int n_heads, int hd) {
    const size_t total = (size_t)n_rows * (size_t)hd;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = (int)(idx % (size_t)hd);
    const int local_r = (int)(idx / (size_t)hd);
    const size_t dst_idx = ((size_t)(q0 + local_r) * n_heads + h) * hd + d;
    const float v = src_oh[idx];
    if (dst_bf16) dst_bf16[dst_idx] = mmproj_f32_to_bf16_rn(v);
    else dst_f32[dst_idx] = v;
}

static __global__ void k_mmproj_add_residual(float* __restrict__ x, const uint16_t* __restrict__ proj_bf16,
                                             const float* __restrict__ proj_f32, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float p = proj_bf16 ? mmproj_bf16_to_f32(proj_bf16[i]) : proj_f32[i];
        x[i] = __fadd_rn(x[i], p);
    }
}

static __global__ void k_mmproj_swiglu(const uint16_t* __restrict__ gate_bf16, const float* __restrict__ gate_f32,
                                       const uint16_t* __restrict__ up_bf16, const float* __restrict__ up_f32,
                                       uint16_t* __restrict__ dst_bf16, float* __restrict__ dst_f32, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate_bf16 ? mmproj_bf16_to_f32(gate_bf16[i]) : gate_f32[i];
        const float u = up_bf16   ? mmproj_bf16_to_f32(up_bf16[i])   : up_f32[i];
        const float s = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
        if (dst_bf16) dst_bf16[i] = mmproj_f32_to_bf16_rn(s);
        else dst_f32[i] = s;
    }
}

static __global__ void k_mmproj_softmax_rows_lds(float* __restrict__ scores, int N, float scale) {
    // 1-pass global read + 1-pass global write via dynamic LDS cache (cuts GDDR6 traffic 3x for N <= 8192).
    extern __shared__ float s_vals[];
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        s_vals[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(s_vals[j] - row_max);
        s_vals[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] = s_vals[j] * inv_sum;
}

static __global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, img_break); stream weight matrices on demand
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        pre_ln_.clear();
        mm_input_norm_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Image preparation as the Pixtral preprocessor config describes it (bicubic): cap the longest edge at image_size,
        // round to nearest, align UP to patch*merge, cubic convolution kernel with a=-0.75 and half-pixel centres, no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;
        const int patch_elems = 3 * ps * ps;

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA device and cuBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "mmproj cublasCreate failed";
            return false;
        }
        // Temporary VRAM stays bounded whatever the picture size: linear layers and attention run in blocks of rows.
        const int row_block = std::min(N, 1024);
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        const size_t merge_in_dim_sz = (size_t)cfg_.spatial_merge_size * cfg_.spatial_merge_size * H;
        // Patch embedding and patch merger run in F32; transformer and projection linears use elem_sz.
        const size_t max_w_bytes = std::max({
            (size_t)H * patch_elems * sizeof(float),
            (size_t)H * merge_in_dim_sz * sizeof(float),
            (size_t)H * H * elem_sz,
            (size_t)H * F * elem_sz,
            (size_t)H * cfg_.projection_dim * elem_sz,
            (size_t)cfg_.projection_dim * cfg_.projection_dim * elem_sz,
        });
        // Guarantee at least one F32 patch/merge row fits even for tiny images or small configs.
        const size_t min_act_row_bytes = std::max({
            (size_t)patch_elems * sizeof(float),
            merge_in_dim_sz * sizeof(float),
            (size_t)H * sizeof(float),
            (size_t)std::max(F, cfg_.projection_dim) * elem_sz,
        });
        const size_t max_act_bytes = std::max(
            (size_t)row_block * std::max({H, F, cfg_.projection_dim}) * elem_sz,
            min_act_row_bytes);

        // GPU-resident bit-exact fast path when compiled with CUDA/HIP and VRAM headroom allows (~N*H*16 bytes).
#if defined(__CUDACC__) || defined(__HIP__)
        {
            const size_t ffn_blk_bytes = (size_t)row_block * (size_t)F * elem_sz;
            const size_t w_ffn_bytes = (size_t)H * (size_t)F * elem_sz;
            const size_t qkv_bytes = (size_t)N * (size_t)H * sizeof(float);
            const size_t act_full_bytes = (size_t)N * (size_t)H * elem_sz;
            const size_t norm_all_bytes = (size_t)(2 * cfg_.block_count + 2) * (size_t)H * sizeof(float);
            const size_t rope_bytes = (size_t)N * (size_t)hd * sizeof(float);
            const size_t patches_bytes = (size_t)N * (size_t)patch_elems * sizeof(float);
            const size_t rgb_bytes = (size_t)src_h * (size_t)src_w * 3u;
            const size_t need_fast = qkv_bytes * 4u + act_full_bytes + rope_bytes * 2u + norm_all_bytes +
                                     (size_t)N * (size_t)row_block * sizeof(float) +
                                     (size_t)row_block * (size_t)hd * sizeof(float) +
                                     std::max(max_w_bytes, w_ffn_bytes * 3u) +
                                     std::max(max_act_bytes * 2u, ffn_blk_bytes * 3u) +
                                     patches_bytes + rgb_bytes;
            size_t free_b = 0, total_b = 0;
            const bool have_vram = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) &&
                                   (free_b >= need_fast + (64ULL << 20));
            if (have_vram) {
                float* d_x = nullptr;
                void* d_hnorm_act = nullptr;
                float* d_qh_all = nullptr;
                float* d_kh_all = nullptr;
                float* d_vh_all = nullptr;
                float* d_oh_blk = nullptr;
                float* d_sc = nullptr;
                float* d_rcos = nullptr;
                float* d_rsin = nullptr;
                float* d_norms = nullptr;
                void* d_w0 = nullptr;
                void* d_w1 = nullptr;
                void* d_w2 = nullptr;
                void* d_t0 = nullptr;
                void* d_t1 = nullptr;
                void* d_t2 = nullptr;
                uint8_t* h_wpin[2] = {nullptr, nullptr};
                cudaEvent_t ev_wpin[2] = {nullptr, nullptr};
                int wpin_idx = 0;
                const size_t w_alloc0 = std::max(max_w_bytes, w_ffn_bytes);
                const size_t t_alloc = std::max(max_act_bytes, ffn_blk_bytes);
                const size_t h_wpin_bytes = std::max(w_alloc0, (size_t)H * (size_t)F * sizeof(float));

                bool alloc_ok =
                    cudaMalloc(&d_x, qkv_bytes) == cudaSuccess &&
                    cudaMalloc(&d_hnorm_act, act_full_bytes) == cudaSuccess &&
                    cudaMalloc(&d_qh_all, qkv_bytes) == cudaSuccess &&
                    cudaMalloc(&d_kh_all, qkv_bytes) == cudaSuccess &&
                    cudaMalloc(&d_vh_all, qkv_bytes) == cudaSuccess &&
                    cudaMalloc(&d_oh_blk, (size_t)row_block * (size_t)hd * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_sc, (size_t)N * (size_t)row_block * sizeof(float)) == cudaSuccess &&
                    cudaMalloc(&d_rcos, rope_bytes) == cudaSuccess &&
                    cudaMalloc(&d_rsin, rope_bytes) == cudaSuccess &&
                    cudaMalloc(&d_norms, norm_all_bytes) == cudaSuccess &&
                    cudaMalloc(&d_w0, w_alloc0) == cudaSuccess &&
                    cudaMalloc(&d_w1, w_ffn_bytes) == cudaSuccess &&
                    cudaMalloc(&d_w2, w_ffn_bytes) == cudaSuccess &&
                    cudaMalloc(&d_t0, t_alloc) == cudaSuccess &&
                    cudaMalloc(&d_t1, t_alloc) == cudaSuccess &&
                    cudaMalloc(&d_t2, t_alloc) == cudaSuccess;
                bool wpin_is_pinned = false;
                if (alloc_ok) {
                    if (cudaMallocHost(&h_wpin[0], h_wpin_bytes) == cudaSuccess &&
                        cudaMallocHost(&h_wpin[1], h_wpin_bytes) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ev_wpin[0], cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ev_wpin[1], cudaEventDisableTiming) == cudaSuccess) {
                        wpin_is_pinned = true;
                    } else {
                        (void)cudaGetLastError();
                        if (h_wpin[0]) { (void)cudaFreeHost(h_wpin[0]); h_wpin[0] = nullptr; }
                        if (h_wpin[1]) { (void)cudaFreeHost(h_wpin[1]); h_wpin[1] = nullptr; }
                        if (ev_wpin[0]) { (void)cudaEventDestroy(ev_wpin[0]); ev_wpin[0] = nullptr; }
                        if (ev_wpin[1]) { (void)cudaEventDestroy(ev_wpin[1]); ev_wpin[1] = nullptr; }
                    }
                }
                auto cleanup_fast = [&]() {
                    if (wpin_is_pinned) {
                        (void)cudaDeviceSynchronize();
                        for (int k = 0; k < 2; ++k) {
                            if (ev_wpin[k]) (void)cudaEventDestroy(ev_wpin[k]);
                            if (h_wpin[k]) (void)cudaFreeHost(h_wpin[k]);
                        }
                    }
                    if (d_x) (void)cudaFree(d_x);
                    if (d_hnorm_act) (void)cudaFree(d_hnorm_act);
                    if (d_qh_all) (void)cudaFree(d_qh_all);
                    if (d_kh_all) (void)cudaFree(d_kh_all);
                    if (d_vh_all) (void)cudaFree(d_vh_all);
                    if (d_oh_blk) (void)cudaFree(d_oh_blk);
                    if (d_sc) (void)cudaFree(d_sc);
                    if (d_rcos) (void)cudaFree(d_rcos);
                    if (d_rsin) (void)cudaFree(d_rsin);
                    if (d_norms) (void)cudaFree(d_norms);
                    if (d_w0) (void)cudaFree(d_w0);
                    if (d_w1) (void)cudaFree(d_w1);
                    if (d_w2) (void)cudaFree(d_w2);
                    if (d_t0) (void)cudaFree(d_t0);
                    if (d_t1) (void)cudaFree(d_t1);
                    if (d_t2) (void)cudaFree(d_t2);
                };
                if (!alloc_ok) {
                    (void)cudaGetLastError();
                    cleanup_fast();
                } else {
                    std::vector<float> h_wf_tmp;
                    std::vector<uint16_t> h_wb_tmp;
                    bool ev_recorded[2] = {false, false};
                    // Upload all small norm vectors + 2D RoPE cos/sin once
                    std::vector<float> norms_pack((size_t)(2 * cfg_.block_count + 2) * H);
                    std::memcpy(norms_pack.data() + (size_t)0 * H, pre_ln_.data(), (size_t)H * sizeof(float));
                    std::memcpy(norms_pack.data() + (size_t)1 * H, mm_input_norm_.data(), (size_t)H * sizeof(float));
                    for (int bi = 0; bi < cfg_.block_count; ++bi) {
                        std::memcpy(norms_pack.data() + (size_t)(2 + 2 * bi) * H, ln1_[(size_t)bi].data(), (size_t)H * sizeof(float));
                        std::memcpy(norms_pack.data() + (size_t)(2 + 2 * bi + 1) * H, ln2_[(size_t)bi].data(), (size_t)H * sizeof(float));
                    }
                    bool ok =
                        cudaMemcpy(d_norms, norms_pack.data(), norms_pack.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(d_rcos, rope_cos.data(), rope_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(d_rsin, rope_sin.data(), rope_bytes, cudaMemcpyHostToDevice) == cudaSuccess;

                    auto upload_weight = [&](const std::string& tname, int in_d, int out_d, void* d_dst, bool bf16) -> bool {
                        const size_t nelems = (size_t)out_d * (size_t)in_d;
                        const auto* ti = gguf_.find(tname);
                        if (!ti) { err = "missing GGUF tensor: " + tname; return false; }
                        auto acquire_pin = [&]() -> uint8_t* {
                            if (!wpin_is_pinned) return nullptr;
                            const int slot = wpin_idx;
                            if (ev_recorded[slot]) {
                                (void)cudaEventSynchronize(ev_wpin[slot]);
                                ev_recorded[slot] = false;
                            }
                            return h_wpin[slot];
                        };
                        auto finish_pin_h2d = [&](void* dst, size_t nbytes) -> bool {
                            const int slot = wpin_idx;
                            if (cudaMemcpyAsync(dst, h_wpin[slot], nbytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                                err = "mmproj cudaMemcpyAsync(w) failed"; return false;
                            }
                            (void)cudaEventRecord(ev_wpin[slot], 0);
                            ev_recorded[slot] = true;
                            wpin_idx ^= 1;
                            return true;
                        };
                        if (bf16 && ti->qtype == NcQuantType::BF16 && ti->nbytes == nelems * 2u) {
                            if (uint8_t* pb = acquire_pin()) {
                                if (!gguf_.read_tensor(tname, pb, nelems * 2u, err)) return false;
                                return finish_pin_h2d(d_dst, nelems * 2u);
                            }
                            h_wb_tmp.resize(nelems);
                            if (!gguf_.read_tensor(tname, h_wb_tmp.data(), nelems * 2u, err)) return false;
                            if (cudaMemcpy(d_dst, h_wb_tmp.data(), nelems * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                err = "mmproj cudaMemcpy(w,BF16) failed"; return false;
                            }
                            return true;
                        }
                        if (!bf16 && ti->qtype == NcQuantType::F32 && ti->nbytes == nelems * 4u) {
                            if (uint8_t* pb = acquire_pin()) {
                                if (!gguf_.read_tensor(tname, pb, nelems * 4u, err)) return false;
                                return finish_pin_h2d(d_dst, nelems * 4u);
                            }
                            h_wf_tmp.resize(nelems);
                            if (!gguf_.read_tensor(tname, h_wf_tmp.data(), nelems * 4u, err)) return false;
                            if (cudaMemcpy(d_dst, h_wf_tmp.data(), nelems * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                err = "mmproj cudaMemcpy(w,F32) failed"; return false;
                            }
                            return true;
                        }
                        if (!gguf_.read_tensor_f32(tname, h_wf_tmp, err)) return false;
                        if (h_wf_tmp.size() != nelems) { err = "mmproj linear dim mismatch for " + tname; return false; }
                        if (bf16) {
                            if (nelems * 4u <= t_alloc) {
                                if (cudaMemcpy(d_t2, h_wf_tmp.data(), nelems * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                    err = "mmproj cudaMemcpy(w,F32->BF16) failed"; return false;
                                }
                                k_mmproj_f32_to_bf16<<<(unsigned)((nelems + 255u) / 256u), 256>>>(
                                    (const float*)d_t2, (uint16_t*)d_dst, nelems);
                                if (cudaGetLastError() != cudaSuccess) { err = "mmproj f32->bf16 kernel failed"; return false; }
                            } else {
                                if (uint8_t* pb = acquire_pin()) {
                                    uint16_t* wb = (uint16_t*)pb;
                                    for (size_t i = 0; i < nelems; ++i) wb[i] = nc_dq::f32_to_bf16_rn(h_wf_tmp[i]);
                                    return finish_pin_h2d(d_dst, nelems * 2u);
                                }
                                h_wb_tmp.resize(nelems);
                                for (size_t i = 0; i < nelems; ++i) h_wb_tmp[i] = nc_dq::f32_to_bf16_rn(h_wf_tmp[i]);
                                if (cudaMemcpy(d_dst, h_wb_tmp.data(), nelems * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                    err = "mmproj cudaMemcpy(w,BF16) failed"; return false;
                                }
                            }
                        } else {
                            if (cudaMemcpy(d_dst, h_wf_tmp.data(), nelems * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                err = "mmproj cudaMemcpy(w,F32) failed"; return false;
                            }
                        }
                        return true;
                    };

                    auto gemm_run = [&](const void* d_w_in, const void* d_in, void* d_out, int rows, int in_d, int out_d, bool bf16) -> bool {
                        float alpha = 1.0f, beta = 0.0f;
                        cublasStatus_t st = bf16
                            ? cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                           out_d, rows, in_d, &alpha,
                                           d_w_in, CUDA_R_16BF, in_d,
                                           d_in,   CUDA_R_16BF, in_d, &beta,
                                           d_out,  CUDA_R_16BF, out_d,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
                            : cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                           out_d, rows, in_d, &alpha,
                                           d_w_in, CUDA_R_32F, in_d,
                                           d_in,   CUDA_R_32F, in_d, &beta,
                                           d_out,  CUDA_R_32F, out_d,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                        return true;
                    };

                    // Bicubic resize + patch extraction on GPU (0-bit-diff exact tap order) -> d_patches
                    uint8_t* d_rgb = nullptr;
                    MmprojBicubicTap *d_tx = nullptr, *d_ty = nullptr;
                    float* d_patches = nullptr;
                    if (ok) {
                        std::vector<MmprojBicubicTap> tx_h((size_t)dst_w), ty_h((size_t)dst_h);
                        for (int i = 0; i < dst_w; ++i) {
                            for (int k = 0; k < 4; ++k) { tx_h[(size_t)i].p[k] = TX[(size_t)i].p[k]; tx_h[(size_t)i].w[k] = TX[(size_t)i].w[k]; }
                        }
                        for (int i = 0; i < dst_h; ++i) {
                            for (int k = 0; k < 4; ++k) { ty_h[(size_t)i].p[k] = TY[(size_t)i].p[k]; ty_h[(size_t)i].w[k] = TY[(size_t)i].w[k]; }
                        }
                        if (cudaMalloc(&d_rgb, rgb_bytes) != cudaSuccess ||
                            cudaMalloc(&d_tx, tx_h.size() * sizeof(MmprojBicubicTap)) != cudaSuccess ||
                            cudaMalloc(&d_ty, ty_h.size() * sizeof(MmprojBicubicTap)) != cudaSuccess ||
                            cudaMalloc(&d_patches, patches_bytes) != cudaSuccess) {
                            err = "mmproj bicubic GPU alloc failed"; ok = false;
                        } else if (cudaMemcpy(d_rgb, rgb, rgb_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                                   cudaMemcpy(d_tx, tx_h.data(), tx_h.size() * sizeof(MmprojBicubicTap), cudaMemcpyHostToDevice) != cudaSuccess ||
                                   cudaMemcpy(d_ty, ty_h.data(), ty_h.size() * sizeof(MmprojBicubicTap), cudaMemcpyHostToDevice) != cudaSuccess) {
                            err = "mmproj bicubic H2D failed"; ok = false;
                        } else {
                            const size_t npix = (size_t)dst_h * (size_t)dst_w;
                            k_mmproj_bicubic_patches<<<(unsigned)((npix + 255u) / 256u), 256>>>(
                                d_rgb, src_w, d_tx, d_ty, dst_w, dst_h, ps, nw,
                                cfg_.image_mean[0], cfg_.image_mean[1], cfg_.image_mean[2],
                                cfg_.image_std[0],  cfg_.image_std[1],  cfg_.image_std[2],
                                d_patches);
                            if (cudaGetLastError() != cudaSuccess) { err = "mmproj bicubic kernel failed"; ok = false; }
                        }
                    }

                    // Patch embedding (F32, matching original exact row step)
                    if (ok) ok = upload_weight("v.patch_embd.weight", patch_elems, H, d_w0, false);
                    if (ok) {
                        const size_t p_row_bytes = (size_t)std::max(patch_elems, H) * sizeof(float);
                        const int p_step = (int)std::clamp<size_t>(max_act_bytes / p_row_bytes, 1, (size_t)row_block);
                        for (int r0 = 0; r0 < N && ok; r0 += p_step) {
                            const int n = std::min(p_step, N - r0);
                            ok = gemm_run(d_w0, d_patches + (size_t)r0 * patch_elems, d_x + (size_t)r0 * H, n, patch_elems, H, false);
                        }
                    }
                    if (d_rgb) (void)cudaFree(d_rgb);
                    if (d_tx) (void)cudaFree(d_tx);
                    if (d_ty) (void)cudaFree(d_ty);
                    if (d_patches) (void)cudaFree(d_patches);

                    // Pre-LN in-place on d_x
                    if (ok) {
                        k_mmproj_rmsnorm_f32<<<(unsigned)N, 256>>>(d_x, d_norms, d_x, nullptr, N, H, cfg_.norm_eps);
                        if (cudaGetLastError() != cudaSuccess) { err = "mmproj pre_ln kernel failed"; ok = false; }
                    }

                    const int h_step = (int)std::clamp<size_t>(max_act_bytes / ((size_t)H * elem_sz), 1, (size_t)row_block);
                    const int f_step = (int)std::clamp<size_t>(max_act_bytes / ((size_t)std::max(H, F) * elem_sz), 1, (size_t)row_block);
                    const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
                    const bool use_lds_softmax = (N <= 8192);

                    for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
                        const std::string bp = "v.blk." + std::to_string(bi);
                        const float* d_ln1 = d_norms + (size_t)(2 + 2 * bi) * H;
                        const float* d_ln2 = d_norms + (size_t)(2 + 2 * bi + 1) * H;

                        // 1. LN1: d_x -> d_hnorm_act (BF16 or F32)
                        k_mmproj_rmsnorm_f32<<<(unsigned)N, 256>>>(
                            d_x, d_ln1,
                            use_bf16_tc ? nullptr : (float*)d_hnorm_act,
                            use_bf16_tc ? (uint16_t*)d_hnorm_act : nullptr,
                            N, H, cfg_.norm_eps);

                        // 2. Q, K, V projections + fused 2D RoPE & head-major transpose
                        auto proj_qkv = [&](const std::string& wname, float* d_hm_out, bool do_rope) -> bool {
                            if (!upload_weight(wname, H, H, d_w0, use_bf16_tc)) return false;
                            for (int r0 = 0; r0 < N; r0 += h_step) {
                                const int n = std::min(h_step, N - r0);
                                const uint8_t* in_ptr = (const uint8_t*)d_hnorm_act + (size_t)r0 * H * elem_sz;
                                if (!gemm_run(d_w0, in_ptr, d_t0, n, H, H, use_bf16_tc)) return false;
                                if (do_rope) {
                                    const size_t tot = (size_t)n * (size_t)n_heads * (size_t)(hd >> 1);
                                    k_mmproj_rope_transpose<<<(unsigned)((tot + 255u) / 256u), 256>>>(
                                        use_bf16_tc ? (const uint16_t*)d_t0 : nullptr,
                                        use_bf16_tc ? nullptr : (const float*)d_t0,
                                        d_hm_out, d_rcos, d_rsin, r0, n, N, n_heads, hd);
                                } else {
                                    const size_t tot = (size_t)n * (size_t)H;
                                    k_mmproj_transpose_to_hm<<<(unsigned)((tot + 255u) / 256u), 256>>>(
                                        use_bf16_tc ? (const uint16_t*)d_t0 : nullptr,
                                        use_bf16_tc ? nullptr : (const float*)d_t0,
                                        d_hm_out, r0, n, N, n_heads, hd);
                                }
                            }
                            return cudaGetLastError() == cudaSuccess;
                        };
                        ok = proj_qkv(bp + ".attn_q.weight", d_qh_all, true) &&
                             proj_qkv(bp + ".attn_k.weight", d_kh_all, true) &&
                             proj_qkv(bp + ".attn_v.weight", d_vh_all, false);
                        if (!ok) break;

                        // 3. Bidirectional attention completely on GPU (zero D2H/H2D; scatters into d_hnorm_act)
                        float alpha = 1.0f, beta = 0.0f;
                        for (int h = 0; h < n_heads && ok; ++h) {
                            const size_t hoff = (size_t)h * N * hd;
                            const float* kh_p = d_kh_all + hoff;
                            const float* vh_p = d_vh_all + hoff;
                            for (int q0 = 0; q0 < N; q0 += row_block) {
                                const int n = std::min(row_block, N - q0);
                                const float* qh_p = d_qh_all + hoff + (size_t)q0 * hd;
                                if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 N, n, hd, &alpha,
                                                 kh_p, CUDA_R_32F, hd,
                                                 qh_p, CUDA_R_32F, hd, &beta,
                                                 d_sc, CUDA_R_32F, N,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                                    err = "mmproj attention QK failed"; ok = false; break;
                                }
                                if (use_lds_softmax) {
                                    k_mmproj_softmax_rows_lds<<<n, 256, (size_t)N * sizeof(float)>>>(d_sc, N, inv_sqrt_d);
                                } else {
                                    k_mmproj_softmax_rows<<<n, 256>>>(d_sc, N, inv_sqrt_d);
                                }
                                if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                                 hd, n, N, &alpha,
                                                 vh_p, CUDA_R_32F, hd,
                                                 d_sc, CUDA_R_32F, N, &beta,
                                                 d_oh_blk, CUDA_R_32F, hd,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                                    err = "mmproj attention PV failed"; ok = false; break;
                                }
                                const size_t tot = (size_t)n * (size_t)hd;
                                k_mmproj_scatter_head_out<<<(unsigned)((tot + 255u) / 256u), 256>>>(
                                    d_oh_blk,
                                    use_bf16_tc ? (uint16_t*)d_hnorm_act : nullptr,
                                    use_bf16_tc ? nullptr : (float*)d_hnorm_act,
                                    h, q0, n, n_heads, hd);
                            }
                        }
                        if (!ok) break;

                        // 4. Attn out projection + residual add into d_x
                        if (!upload_weight(bp + ".attn_out.weight", H, H, d_w0, use_bf16_tc)) { ok = false; break; }
                        for (int r0 = 0; r0 < N && ok; r0 += h_step) {
                            const int n = std::min(h_step, N - r0);
                            const uint8_t* in_ptr = (const uint8_t*)d_hnorm_act + (size_t)r0 * H * elem_sz;
                            if (!gemm_run(d_w0, in_ptr, d_t0, n, H, H, use_bf16_tc)) { ok = false; break; }
                            const size_t tot = (size_t)n * (size_t)H;
                            k_mmproj_add_residual<<<(unsigned)((tot + 255u) / 256u), 256>>>(
                                d_x + (size_t)r0 * H,
                                use_bf16_tc ? (const uint16_t*)d_t0 : nullptr,
                                use_bf16_tc ? nullptr : (const float*)d_t0, tot);
                        }
                        if (!ok) break;

                        // 5. LN2: d_x -> d_hnorm_act
                        k_mmproj_rmsnorm_f32<<<(unsigned)N, 256>>>(
                            d_x, d_ln2,
                            use_bf16_tc ? nullptr : (float*)d_hnorm_act,
                            use_bf16_tc ? (uint16_t*)d_hnorm_act : nullptr,
                            N, H, cfg_.norm_eps);

                        // 6. Fused row-block FFN (loads gate/up/down weights once per block, keeps peak VRAM tiny)
                        ok = upload_weight(bp + ".ffn_gate.weight", H, F, d_w0, use_bf16_tc) &&
                             upload_weight(bp + ".ffn_up.weight",   H, F, d_w1, use_bf16_tc) &&
                             upload_weight(bp + ".ffn_down.weight", F, H, d_w2, use_bf16_tc);
                        for (int r0 = 0; r0 < N && ok; r0 += f_step) {
                            const int n = std::min(f_step, N - r0);
                            const uint8_t* in_ptr = (const uint8_t*)d_hnorm_act + (size_t)r0 * H * elem_sz;
                            if (!gemm_run(d_w0, in_ptr, d_t0, n, H, F, use_bf16_tc) ||
                                !gemm_run(d_w1, in_ptr, d_t1, n, H, F, use_bf16_tc)) { ok = false; break; }
                            const size_t tot_f = (size_t)n * (size_t)F;
                            k_mmproj_swiglu<<<(unsigned)((tot_f + 255u) / 256u), 256>>>(
                                use_bf16_tc ? (const uint16_t*)d_t0 : nullptr,
                                use_bf16_tc ? nullptr : (const float*)d_t0,
                                use_bf16_tc ? (const uint16_t*)d_t1 : nullptr,
                                use_bf16_tc ? nullptr : (const float*)d_t1,
                                use_bf16_tc ? (uint16_t*)d_t2 : nullptr,
                                use_bf16_tc ? nullptr : (float*)d_t2, tot_f);
                            if (!gemm_run(d_w2, d_t2, d_t0, n, F, H, use_bf16_tc)) { ok = false; break; }
                            const size_t tot_h = (size_t)n * (size_t)H;
                            k_mmproj_add_residual<<<(unsigned)((tot_h + 255u) / 256u), 256>>>(
                                d_x + (size_t)r0 * H,
                                use_bf16_tc ? (const uint16_t*)d_t0 : nullptr,
                                use_bf16_tc ? nullptr : (const float*)d_t0, tot_h);
                        }
                        if (ok && cudaGetLastError() != cudaSuccess) { err = "mmproj block kernel failed"; ok = false; }
                    }

                    // 7. Post-LN + copy small final x back to host for spatial merge & projector (M = N/4 tokens)
                    std::vector<float> x_host;
                    if (ok) {
                        k_mmproj_rmsnorm_f32<<<(unsigned)N, 256>>>(
                            d_x, d_norms + (size_t)H, d_x, nullptr, N, H, cfg_.norm_eps);
                        x_host.resize((size_t)N * H);
                        if (cudaMemcpy(x_host.data(), d_x, qkv_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            err = "mmproj final x D2H failed"; ok = false;
                        }
                    }

                    // Spatial merge + projector MLP (small M = N/4 rows) using d_w0 / d_t0 / d_t1
                    if (ok) {
                        const int sm = cfg_.spatial_merge_size;
                        const int mh = nh / sm;
                        const int mw = nw / sm;
                        const int M = mh * mw;
                        const int merge_in_dim = sm * sm * H;
                        std::vector<float> cat((size_t)M * merge_in_dim);
                        for (int my = 0; my < mh; ++my) {
                            for (int mx = 0; mx < mw; ++mx) {
                                float* dst = cat.data() + (size_t)(my * mw + mx) * merge_in_dim;
                                for (int c = 0; c < H; ++c)
                                    for (int dy = 0; dy < sm; ++dy)
                                        for (int dx = 0; dx < sm; ++dx)
                                            dst[(size_t)(c * sm * sm + dy * sm + dx)] =
                                                x_host[(size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H + c];
                            }
                        }
                        auto host_gpu_lin = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                                                std::vector<float>& out, bool f32) -> bool {
                            const bool bf16 = use_bf16_tc && !f32;
                            const size_t dt_sz = bf16 ? 2u : 4u;
                            const size_t row_bytes = (size_t)std::max(in_d, out_d) * dt_sz;
                            const int step = (int)std::clamp<size_t>(max_act_bytes / row_bytes, 1, (size_t)row_block);
                            if (!upload_weight(tname, in_d, out_d, d_w0, bf16)) return false;
                            out.resize((size_t)rows * out_d);
                            for (int r0 = 0; r0 < rows; r0 += step) {
                                const int n = std::min(step, rows - r0);
                                const float* src = in.data() + (size_t)r0 * in_d;
                                float* dst = out.data() + (size_t)r0 * out_d;
                                if (bf16) {
                                    std::vector<uint16_t> ab((size_t)n * in_d), bb((size_t)n * out_d);
                                    for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(src[i]);
                                    if (cudaMemcpy(d_t0, ab.data(), ab.size() * 2u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                        err = "mmproj proj H2D failed"; return false;
                                    }
                                    if (!gemm_run(d_w0, d_t0, d_t1, n, in_d, out_d, true)) return false;
                                    if (cudaMemcpy(bb.data(), d_t1, bb.size() * 2u, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                        err = "mmproj proj D2H failed"; return false;
                                    }
                                    for (size_t i = 0; i < bb.size(); ++i) {
                                        uint32_t u = (uint32_t)bb[i] << 16;
                                        std::memcpy(&dst[i], &u, 4);
                                    }
                                } else {
                                    if (cudaMemcpy(d_t0, src, (size_t)n * in_d * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {
                                        err = "mmproj proj F32 H2D failed"; return false;
                                    }
                                    if (!gemm_run(d_w0, d_t0, d_t1, n, in_d, out_d, false)) return false;
                                    if (cudaMemcpy(dst, d_t1, (size_t)n * out_d * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                        err = "mmproj proj F32 D2H failed"; return false;
                                    }
                                }
                            }
                            return true;
                        };
                        std::vector<float> merged, p1, p2;
                        ok = host_gpu_lin("mm.patch_merger.weight", cat, M, merge_in_dim, H, merged, true) &&
                             host_gpu_lin("mm.1.weight", merged, M, H, cfg_.projection_dim, p1, false);
                        if (ok) {
                            for (float& v_i : p1) {
                                v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                            }
                            ok = host_gpu_lin("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2, false);
                        }
                        if (ok) {
                            const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                            out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                            out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                            size_t wpos = 0;
                            for (int my = 0; my < mh; ++my) {
                                for (int mx = 0; mx < mw; ++mx) {
                                    const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                                    for (int d = 0; d < cfg_.projection_dim; ++d) {
                                        out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                                    }
                                }
                                if (has_brk && my + 1 < mh) {
                                    for (int d = 0; d < cfg_.projection_dim; ++d) {
                                        out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                                    }
                                }
                            }
                            double sum2 = 0.0; int nans = 0;
                            for (float v_i : p2) {
                                if (!std::isfinite(v_i)) nans++;
                                else sum2 += (double)v_i * v_i;
                            }
                            std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                                         dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
                        }
                    }

                    cleanup_fast();
                    cublasDestroy(cublas);
                    return ok;
                }
            }
        }
#endif

        // Fallback streaming CPU+GPU path when free VRAM is too tight or compiled without CUDA/HIP kernels.
        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        // Patch embedding conv2d is a linear layer over each flattened (c, y, x) patch; it runs on the GPU below.
        std::vector<float> patches((size_t)N * patch_elems);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = patches.data() + (size_t)(py * nw + px) * patch_elems;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < ps; ++ky)
                        std::memcpy(dst + (size_t)(c * ps + ky) * ps,
                                    img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps,
                                    (size_t)ps * sizeof(float));
            }
        }
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_bytes) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_bytes) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_bytes) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)row_block * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)row_block * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * row_block * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out, bool f32 = false) -> bool {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if (wf.size() != (size_t)out_d * (size_t)in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            float alpha = 1.0f, beta = 0.0f;
            const bool bf16 = use_bf16_tc && !f32;
            const size_t dt_sz = bf16 ? 2u : 4u;
            // As many rows per block as the activation buffers hold at this width and precision.
            const size_t row_bytes = (size_t)std::max(in_d, out_d) * dt_sz;
            if (wf.size() * dt_sz > max_w_bytes || row_bytes > max_act_bytes) {
                err = "mmproj linear exceeds scratch buffer for " + tname;
                return false;
            }
            const int step = (int)std::clamp<size_t>(max_act_bytes / row_bytes, 1, (size_t)row_block);
            out.resize((size_t)rows * out_d);
            if (bf16) {
                std::vector<uint16_t> wb(wf.size());
                for (size_t i = 0; i < wf.size(); ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                if (cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mmproj cudaMemcpy(w,BF16) failed"; return false;
                }
            } else {
                if (cudaMemcpy(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mmproj cudaMemcpy(w,F32) failed"; return false;
                }
            }
            for (int r0 = 0; r0 < rows; r0 += step) {
                const int n = std::min(step, rows - r0);
                const float* src = in.data() + (size_t)r0 * in_d;
                float* dst = out.data() + (size_t)r0 * out_d;
                if (bf16) {
                    std::vector<uint16_t> ab((size_t)n * in_d), bb((size_t)n * out_d);
                    for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(src[i]);
                    if (cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj cudaMemcpy(a,BF16) failed"; return false;
                    }
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     out_d, n, in_d, &alpha,
                                                     d_w, CUDA_R_16BF, in_d,
                                                     d_a, CUDA_R_16BF, in_d, &beta,
                                                     d_b, CUDA_R_16BF, out_d,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                    if (cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "mmproj cudaMemcpy(b,BF16) failed"; return false;
                    }
                    for (size_t i = 0; i < bb.size(); ++i) {
                        uint32_t u = (uint32_t)bb[i] << 16;
                        std::memcpy(&dst[i], &u, 4);
                    }
                } else {
                    if (cudaMemcpy(d_a, src, (size_t)n * in_d * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj cudaMemcpy(a,F32) failed"; return false;
                    }
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     out_d, n, in_d, &alpha,
                                                     d_w, CUDA_R_32F, in_d,
                                                     d_a, CUDA_R_32F, in_d, &beta,
                                                     d_b, CUDA_R_32F, out_d,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                    if (cudaMemcpy(dst, d_b, (size_t)n * out_d * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "mmproj cudaMemcpy(b,F32) failed"; return false;
                    }
                }
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), x, proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = gpu_linear("v.patch_embd.weight", patches, N, patch_elems, H, x, true);
        patches.clear();
        patches.shrink_to_fit();
        if (ok) rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + CUDA/HIP softmax)
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                }
            }
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads && ok; ++h) {
                const size_t hoff = (size_t)h * N * hd;
                if (cudaMemcpy(d_kh, kh.data() + hoff, (size_t)N * hd * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(d_vh, vh.data() + hoff, (size_t)N * hd * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "mmproj attention cudaMemcpy(K/V) failed";
                    ok = false;
                    break;
                }
                // Softmax is per query, so a block of queries gives the same result as the full N x N matrix.
                for (int q0 = 0; q0 < N; q0 += row_block) {
                    const int n = std::min(row_block, N - q0);
                    if (cudaMemcpy(d_qh, qh.data() + hoff + (size_t)q0 * hd, (size_t)n * hd * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj attention cudaMemcpy(Q) failed";
                        ok = false;
                        break;
                    }
                    if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                     N, n, hd, &alpha,
                                     d_kh, CUDA_R_32F, hd,
                                     d_qh, CUDA_R_32F, hd, &beta,
                                     d_scores, CUDA_R_32F, N,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention QK cublasGemmEx failed";
                        ok = false;
                        break;
                    }
#if defined(__CUDACC__) || defined(__HIP__)
                    k_mmproj_softmax_rows<<<n, 256>>>(d_scores, N, inv_sqrt_d);
                    if (cudaGetLastError() != cudaSuccess) {
                        err = "mmproj softmax kernel launch failed";
                        ok = false;
                        break;
                    }
#else
                    std::vector<float> h_sc((size_t)N * n);
                    if (cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "mmproj attention cudaMemcpy(scores D2H) failed";
                        ok = false;
                        break;
                    }
                    for (int r = 0; r < n; ++r) {
                        float* rowp = h_sc.data() + (size_t)r * N;
                        float mx = -1e30f;
                        for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                        float se = 0.0f;
                        for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                        const float isum = 1.0f / std::max(se, 1e-12f);
                        for (int j = 0; j < N; ++j) rowp[j] *= isum;
                    }
                    if (cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "mmproj attention cudaMemcpy(scores H2D) failed";
                        ok = false;
                        break;
                    }
#endif
                    if (cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                     hd, n, N, &alpha,
                                     d_vh, CUDA_R_32F, hd,
                                     d_scores, CUDA_R_32F, N, &beta,
                                     d_oh, CUDA_R_32F, hd,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention PV cublasGemmEx failed";
                        ok = false;
                        break;
                    }
                    if (cudaMemcpy(oh.data() + hoff + (size_t)q0 * hd, d_oh, (size_t)n * hd * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        err = "mmproj attention cudaMemcpy(O) failed";
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) break;
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> cat((size_t)M * merge_in_dim), merged;
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* dst = cat.data() + (size_t)(my * mw + mx) * merge_in_dim;
                    for (int c = 0; c < H; ++c)
                        for (int dy = 0; dy < sm; ++dy)
                            for (int dx = 0; dx < sm; ++dx)
                                dst[(size_t)(c * sm * sm + dy * sm + dx)] =
                                    x[(size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H + c];
                }
            }

            std::vector<float> p1, p2;
            ok = gpu_linear("mm.patch_merger.weight", cat, M, merge_in_dim, H, merged, true) &&
                 gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

private:
    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Pixtral 2D RoPE as in the model card: row and column positions rotate alternate frequency slots (interleaved).
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> pre_ln_, mm_input_norm_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
};

} // namespace strata::nemochonk
