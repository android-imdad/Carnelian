// engine/metal/src/engine/stubs_0243.cpp - Metal stubs for CUDA/HIP symbols
// introduced through upstream Strata v0.2.43.
//
// MIT License
// Copyright (c) 2026 Strata contributors

#include "strata/kernels/exl3_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {

void exl3_dequant_gu_f16(int, const void*, const void*, int64_t, int64_t, uint16_t*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_dequant_gu_f16");
}
void exl3_dequant_down_f16(int, const void*, int64_t, int64_t, uint16_t*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_dequant_down_f16");
}
size_t exl3_expert_scratch_bytes(int64_t, int64_t, int64_t) { return 0; }
void exl3_expert_scratch_init(void*, int64_t, int64_t, int64_t) {}
void exl3_v4_timeline_dump(const char*, int) {}
void exl3_expert_grouped(int, int, int64_t, int64_t, const unsigned long long*, const int32_t*, const int32_t*,
                         const int32_t*, const int32_t*, int64_t, int64_t, const float*, void*, float*, void*, int64_t) {
    strata::metal_engine::missing("strata::kernels::exl3_expert_grouped");
}
void exl3_dequant_left_f16(int, int, const void*, int64_t, int64_t, uint16_t*, uint16_t*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_dequant_left_f16");
}
void exl3_rotate_gu_out(float*, int64_t, int64_t, const uint16_t*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_rotate_gu_out");
}
void exl3_rotate_d_out(float*, int64_t, int64_t, const uint16_t*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_rotate_d_out");
}
bool exl3_pf_supported(int, int, int64_t, int64_t) { return false; }
void exl3_pf_group(int, int, int64_t, int64_t, const Exl3PfGroup&, const uint16_t*, float*, uint16_t*, float*, float*, void*) {
    strata::metal_engine::missing("strata::kernels::exl3_pf_group");
}

bool swiglu_sexp() noexcept { return false; }

bool native_mmvq_il_plain() { return false; }
bool native_mmvq_ilp_supported(int, int, int) { return false; }
bool native_q8_1_il_check_init(int) { return false; }
void native_q8_1_il_check(const void*, const void*, int, int, void*) {}
void native_q8_1_il_check_report() {}

bool native_router_fast() { return false; }
void native_router_top10_multi_publish_res(const float*, int32_t*, float*, int, const float*, const int32_t*, int,
                                           int64_t, float*, int32_t*, uint32_t*, void*, uint32_t) {
    strata::metal_engine::missing("strata::kernels::native_router_top10_multi_publish_res");
}

void wait_fetch_blobs(const uint32_t*, uint32_t, const unsigned long long*, const int32_t*, uint8_t*, int64_t, int, void*) {
    strata::metal_engine::missing("strata::kernels::wait_fetch_blobs");
}

void native_moe_combine_multi_hits(const float*, const float*, const float*, float*, int64_t, int64_t, int, void*) {
    strata::metal_engine::missing("strata::kernels::native_moe_combine_multi_hits");
}
bool native_moe_combine_multi_add_hits(const float*, const float*, const int32_t*, const int32_t*, const float*,
                                       const float*, float*, int64_t, int64_t, int, void*) {
    return false;
}
bool native_moe_wait_combine_ok(const float*, const float*, const float*, const float*, int64_t, int64_t, int) {
    return false;
}
void native_moe_wait_combine_multi_add_hits(const uint32_t*, uint32_t, const float*, const float*, const int32_t*,
                                            const int32_t*, const float*, const float*, float*, int64_t, int64_t,
                                            int, void*) {
    strata::metal_engine::missing("strata::kernels::native_moe_wait_combine_multi_add_hits");
}

}  // namespace strata::kernels

namespace strata::prefill {

void gdn_conv_history_at(float*, const float*, int64_t, void*) {
    strata::metal_engine::missing("strata::prefill::gdn_conv_history_at");
}
bool Gemm::f16_on_rocblas(int64_t, int64_t, int64_t) const { return false; }
bool Gemm::f16_lt_ok(int64_t, int64_t, int64_t) const { return false; }
bool Gemm::f16_on(const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, void*) { return false; }

}  // namespace strata::prefill
