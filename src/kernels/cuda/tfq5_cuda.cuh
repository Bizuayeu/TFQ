#pragma once
// ============================================================================
// Standalone NVIDIA CUDA TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis)
// Inference, Prefill (FP16 + FP8), and Fused SwiGLU MoE Kernel Library
//
// Highlights:
//   - All 8 rates: rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10} (1.5..5.0 bpw)
//   - Fused optional su[K] in input FWHT-128 & sv[N] in output FWHT-128
//   - ZERO SMEM weight staging: TFQ5 placement(p) IS mma.sync.aligned.m16n8k16
//     B-fragment layout directly in warp registers!
//   - Automatic Split-K decode (mv1 half2 warp-dot for rows=1 & direct m16n8k16
//     Split-K for rows=1..16) so short-R projections (down_proj) saturate all SMs
//   - BM=64, BN=128 FP16 Tensor Core prefill (m16n8k16, 4x M-tile B reuse)
//   - Ada/Hopper/Blackwell (sm_89/sm_90/sm_120/sm_121) FP8 Tensor Core prefill:
//     mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 reading lut_e4m3[2048]
//     (2 KiB SMEM) with zero-shuffle perm16 activation staging -> 2x TFLOPS!
//   - Fused mixed-rate SwiGLU MoE (gate+up+SwiGLU+FWHT & down)
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tfq5_cuda {

static constexpr uint32_t NO_VEC = 0xFFFFFFFFu;

struct Tfq5ExpertMeta {
    uint32_t rate_x2;          // 3..10 (1.5..5.0 bpw)
    uint32_t reserved0;
    uint64_t gate_word_off;
    uint64_t up_word_off;
    uint64_t down_word_off;
    uint32_t gate_sc_off;
    uint32_t up_sc_off;
    uint32_t down_sc_off;
    uint32_t gate_su_off;      // offset in su_sv half array, NO_VEC if none
    uint32_t gate_sv_off;
    uint32_t up_su_off;
    uint32_t up_sv_off;
    uint32_t down_su_off;
    uint32_t down_sv_off;
    uint32_t reserved1[2];
};

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ __half float2half_sat(float v) {
    return __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__device__ __forceinline__ void tfq5_fwht128_warp4(float4& v, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = ((lane & static_cast<uint32_t>(d)) == 0u);
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

// ============================================================================
// 1. Input & Output FWHT-128 Kernels (Fused su[K] & sv[N])
// ============================================================================
__global__ void tfq5_fwht_x_f16_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ su,
    __half* __restrict__ X_rot,
    uint32_t rows, uint32_t k, uint32_t ldx, uint32_t k_off = 0u
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t c0 = blockIdx.x * 128u;
    if (c0 >= k) return;
    const uint32_t cs = k_off + c0;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (su != nullptr) {
        su0 = __half2float(__ldg(&su[cs + lane +  0u]));
        su1 = __half2float(__ldg(&su[cs + lane + 32u]));
        su2 = __half2float(__ldg(&su[cs + lane + 64u]));
        su3 = __half2float(__ldg(&su[cs + lane + 96u]));
    }
    for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const __half* src = X + static_cast<uint64_t>(row) * ldx + c0;
        float4 v = make_float4(
            __half2float(src[lane +  0u]) * su0,
            __half2float(src[lane + 32u]) * su1,
            __half2float(src[lane + 64u]) * su2,
            __half2float(src[lane + 96u]) * su3
        );
        tfq5_fwht128_warp4(v, lane);
        __half* dst = X_rot + static_cast<uint64_t>(row) * k + c0;
        dst[lane +  0u] = float2half_sat(v.x);
        dst[lane + 32u] = float2half_sat(v.y);
        dst[lane + 64u] = float2half_sat(v.z);
        dst[lane + 96u] = float2half_sat(v.w);
    }
}

__global__ void tfq5_fwht_x_bf16_kernel(
    const uint16_t* __restrict__ X,
    const __half* __restrict__ su,
    __half* __restrict__ X_rot,
    uint32_t rows, uint32_t k, uint32_t ldx, uint32_t k_off = 0u
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t c0 = blockIdx.x * 128u;
    if (c0 >= k) return;
    const uint32_t cs = k_off + c0;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (su != nullptr) {
        su0 = __half2float(__ldg(&su[cs + lane +  0u]));
        su1 = __half2float(__ldg(&su[cs + lane + 32u]));
        su2 = __half2float(__ldg(&su[cs + lane + 64u]));
        su3 = __half2float(__ldg(&su[cs + lane + 96u]));
    }
    for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
        const uint16_t* src = X + static_cast<uint64_t>(row) * ldx + c0;
        float4 v = make_float4(
            bf16_to_f32(src[lane +  0u]) * su0,
            bf16_to_f32(src[lane + 32u]) * su1,
            bf16_to_f32(src[lane + 64u]) * su2,
            bf16_to_f32(src[lane + 96u]) * su3
        );
        tfq5_fwht128_warp4(v, lane);
        __half* dst = X_rot + static_cast<uint64_t>(row) * k + c0;
        dst[lane +  0u] = float2half_sat(v.x);
        dst[lane + 32u] = float2half_sat(v.y);
        dst[lane + 64u] = float2half_sat(v.z);
        dst[lane + 96u] = float2half_sat(v.w);
    }
}

template <bool OUT_BF16>
__global__ void tfq5_fwht_y_kernel(
    const float* __restrict__ YR,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t ldo, uint32_t ksplit, uint32_t row_off = 0u
) {
    const uint32_t lane = threadIdx.x;
    const uint32_t r0 = blockIdx.x * 128u;
    if (r0 >= n) return;
    const uint32_t rs = row_off + r0;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (sv != nullptr) {
        sv0 = __half2float(__ldg(&sv[rs + lane +  0u]));
        sv1 = __half2float(__ldg(&sv[rs + lane + 32u]));
        sv2 = __half2float(__ldg(&sv[rs + lane + 64u]));
        sv3 = __half2float(__ldg(&sv[rs + lane + 96u]));
    }
    const uint64_t plane = static_cast<uint64_t>(rows) * n;
    for (uint32_t row = blockIdx.y; row < rows; row += gridDim.y) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const uint64_t off = static_cast<uint64_t>(row) * n + r0;
        for (uint32_t kp = 0u; kp < ksplit; ++kp) {
            const float* src = YR + static_cast<uint64_t>(kp) * plane + off;
            v.x += src[lane +  0u];
            v.y += src[lane + 32u];
            v.z += src[lane + 64u];
            v.w += src[lane + 96u];
        }
        tfq5_fwht128_warp4(v, lane);
        const float o0 = v.x * sv0, o1 = v.y * sv1, o2 = v.z * sv2, o3 = v.w * sv3;
        const uint64_t base = static_cast<uint64_t>(row) * ldo + r0;
        if constexpr (OUT_BF16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(OUT) + base;
            dst[lane +  0u] = f32_to_bf16_u16(o0);
            dst[lane + 32u] = f32_to_bf16_u16(o1);
            dst[lane + 64u] = f32_to_bf16_u16(o2);
            dst[lane + 96u] = f32_to_bf16_u16(o3);
        } else {
            float* dst = reinterpret_cast<float*>(OUT) + base;
            dst[lane +  0u] = o0;
            dst[lane + 32u] = o1;
            dst[lane + 64u] = o2;
            dst[lane + 96u] = o3;
        }
    }
}

// ============================================================================
// 2. Zero-SMEM-Staging Register-Direct Tile Decoders (FP16 & FP8 E4M3)
// ============================================================================
template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_lane_states(
    const uint32_t* __restrict__ w, uint32_t lane, uint32_t (&st)[8]
) {
    constexpr uint32_t KE = static_cast<uint32_t>(RATE_X2) >> 1;
    constexpr uint32_t KO = (static_cast<uint32_t>(RATE_X2) + 1u) >> 1;
    constexpr uint32_t NW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t b0 = 16u + 4u * lane * static_cast<uint32_t>(RATE_X2) + KE;
    const uint32_t widx = b0 >> 5;
    const uint32_t off = b0 & 31u;
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? __ldg(&w[widx - 1u]) : 0u);
    const uint32_t t1 = ((widx + 1u) <= NW) ? __ldg(&w[widx]) : 0u;
    const uint32_t t2 = ((widx + 2u) <= NW) ? __ldg(&w[widx + 1u]) : 0u;
    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);
    const uint64_t bits = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        st[2u * pair + 0u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2))) & 0xFFFFull);
        st[2u * pair + 1u] = static_cast<uint32_t>((bits >> (48u - pair * static_cast<uint32_t>(RATE_X2) - KO)) & 0xFFFFull);
    }
}

// Direct m16n8k16 FP16 B-fragment decode (zero SMEM staging, zero syncwarp!)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_fp16(
    const uint32_t* __restrict__ w, const uint16_t* __restrict__ sm_lut, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st[8];
    tfq5_decode_lane_states<RATE_X2>(w, lane, st);
    uint32_t h0 = sm_lut[(st[0] * 0x61C88647u) >> 21];
    uint32_t h1 = sm_lut[(st[1] * 0x61C88647u) >> 21];
    uint32_t h2 = sm_lut[(st[2] * 0x61C88647u) >> 21];
    uint32_t h3 = sm_lut[(st[3] * 0x61C88647u) >> 21];
    uint32_t h4 = sm_lut[(st[4] * 0x61C88647u) >> 21];
    uint32_t h5 = sm_lut[(st[5] * 0x61C88647u) >> 21];
    uint32_t h6 = sm_lut[(st[6] * 0x61C88647u) >> 21];
    uint32_t h7 = sm_lut[(st[7] * 0x61C88647u) >> 21];
    b0_lo = h0 | (h1 << 16);
    b1_lo = h2 | (h3 << 16);
    b0_hi = h4 | (h5 << 16);
    b1_hi = h6 | (h7 << 16);
}

// Direct m16n8k32 FP8 e4m3 B-fragment decode for a pair of consecutive 16x16 tiles (tc0, tc1)
template <int RATE_X2>
__device__ __forceinline__ void tfq5_decode_b_e4m3_pair(
    const uint32_t* __restrict__ w0, const uint32_t* __restrict__ w1,
    const uint8_t* __restrict__ sm_lut8, uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    uint32_t st0[8], st1[8];
    tfq5_decode_lane_states<RATE_X2>(w0, lane, st0);
    tfq5_decode_lane_states<RATE_X2>(w1, lane, st1);
    b0_lo =  static_cast<uint32_t>(sm_lut8[(st0[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[3] * 0x61C88647u) >> 21]) << 24);
    b0_hi =  static_cast<uint32_t>(sm_lut8[(st0[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st0[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st0[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st0[7] * 0x61C88647u) >> 21]) << 24);
    b1_lo =  static_cast<uint32_t>(sm_lut8[(st1[0] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[1] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[2] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[3] * 0x61C88647u) >> 21]) << 24);
    b1_hi =  static_cast<uint32_t>(sm_lut8[(st1[4] * 0x61C88647u) >> 21])
          | (static_cast<uint32_t>(sm_lut8[(st1[5] * 0x61C88647u) >> 21]) << 8)
          | (static_cast<uint32_t>(sm_lut8[(st1[6] * 0x61C88647u) >> 21]) << 16)
          | (static_cast<uint32_t>(sm_lut8[(st1[7] * 0x61C88647u) >> 21]) << 24);
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * 136u + kc + t;
    const __half* a1p = a0p + 8u * 136u;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
    );
}

#define TFQ5_DEV_SWITCH_RATE(RATE_EXPR, ...) \
    switch (RATE_EXPR) { \
        case 3u:  { constexpr int R__ = 3;  __VA_ARGS__; break; } \
        case 4u:  { constexpr int R__ = 4;  __VA_ARGS__; break; } \
        case 5u:  { constexpr int R__ = 5;  __VA_ARGS__; break; } \
        case 6u:  { constexpr int R__ = 6;  __VA_ARGS__; break; } \
        case 7u:  { constexpr int R__ = 7;  __VA_ARGS__; break; } \
        case 8u:  { constexpr int R__ = 8;  __VA_ARGS__; break; } \
        case 9u:  { constexpr int R__ = 9;  __VA_ARGS__; break; } \
        default:  { constexpr int R__ = 10; __VA_ARGS__; break; } \
    }

// ============================================================================
// 3. Split-K Decode Kernel A: Ultra-Lean rows==1 half2 Warp-Dot (4.25 KiB SMEM)
//    grid = (N / 128, ksplit, 1), block = 256 (8 warps = 128 output rows).
//    Fuses FWHT-128 + sv when ksplit == 1; writes YR partials when ksplit > 1.
// ============================================================================
template <int RATE_X2, bool OUT_BF16>
__device__ __forceinline__ void tfq5_decode_mv1_sk_body(
    const uint32_t* __restrict__ W_rb,
    const __half* __restrict__ sc_row,
    const uint16_t* __restrict__ sm_lut,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t* sm_x_h2,
    float* sm_out,
    uint32_t rb, uint32_t kp,
    uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t r0 = rb * 128u;
    const uint32_t n_bc = k >> 7;
    const uint32_t chunk = (n_bc + ksplit - 1u) / ksplit;
    const uint32_t bc0 = kp * chunk;
    const uint32_t bc1 = (bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    (void)ldo;

    float acc_lo = 0.0f, acc_hi = 0.0f;

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        if (tid < 64u) {
            sm_x_h2[tid] = *reinterpret_cast<const uint32_t*>(X_rot + bc * 128u + tid * 2u);
        }
        __syncthreads();
        const uint64_t blk_w = static_cast<uint64_t>(bc) * (64ull * TW);
        float blk_lo = 0.0f, blk_hi = 0.0f;
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint32_t* tw_ptr = W_rb + blk_w + static_cast<uint64_t>(8u * tc8 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16<RATE_X2>(tw_ptr, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            float2 x0 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + t]));
            float2 x1 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + 4u + t]));
            float2 w0 = __half22float2(u32_to_h2(b0_lo));
            float2 w1 = __half22float2(u32_to_h2(b1_lo));
            float2 w2 = __half22float2(u32_to_h2(b0_hi));
            float2 w3 = __half22float2(u32_to_h2(b1_hi));
            blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
            blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        acc_lo = fmaf(blk_lo, fsc, acc_lo);
        acc_hi = fmaf(blk_hi, fsc, acc_hi);
        __syncthreads();
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

    if (t == 0u) {
        if (ksplit == 1u) {
            sm_out[warp * 16u + g]      = acc_lo;
            sm_out[warp * 16u + g + 8u] = acc_hi;
        } else {
            float* yr = reinterpret_cast<float*>(OUT) + static_cast<uint64_t>(kp) * n + r0 + warp * 16u + g;
            yr[0] = acc_lo;
            yr[8] = acc_hi;
        }
    }
    if (ksplit == 1u) {
        __syncthreads();
        if (warp == 0u) {
            float4 v = make_float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            const uint32_t rs = row_off + r0;
            if (sv != nullptr) {
                v.x *= __half2float(__ldg(&sv[rs + lane +  0u]));
                v.y *= __half2float(__ldg(&sv[rs + lane + 32u]));
                v.z *= __half2float(__ldg(&sv[rs + lane + 64u]));
                v.w *= __half2float(__ldg(&sv[rs + lane + 96u]));
            }
            if constexpr (OUT_BF16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(OUT) + r0;
                dst[lane +  0u] = f32_to_bf16_u16(v.x);
                dst[lane + 32u] = f32_to_bf16_u16(v.y);
                dst[lane + 64u] = f32_to_bf16_u16(v.z);
                dst[lane + 96u] = f32_to_bf16_u16(v.w);
            } else {
                float* dst = reinterpret_cast<float*>(OUT) + r0;
                dst[lane +  0u] = v.x;
                dst[lane + 32u] = v.y;
                dst[lane + 64u] = v.z;
                dst[lane + 96u] = v.w;
            }
        }
    }
}

template <int RATE_X2, bool OUT_BF16>
__global__ void tfq5_decode_mv1_sk_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off = 0u
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t rb = blockIdx.x, kp = blockIdx.y;
    if (rb * 128u >= n) return;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ uint32_t sm_x_h2[64];
    __shared__ float    sm_out[128];
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + static_cast<uint64_t>(rb) * n_bc * (64ull * TW);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    tfq5_decode_mv1_sk_body<RATE_X2, OUT_BF16>(W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_x_h2, sm_out, rb, kp, n, k, ldo, ksplit, row_off);
}

template <bool OUT_BF16>
__global__ void tfq5_decode_mv1_sk_mixed_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const uint8_t* __restrict__ rowblk_rates,
    const uint64_t* __restrict__ rowblk_word_offs,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off = 0u
) {
    const uint32_t rb = blockIdx.x, kp = blockIdx.y;
    if (rb * 128u >= n) return;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ uint32_t sm_x_h2[64];
    __shared__ float    sm_out[128];
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + __ldg(&rowblk_word_offs[rb]);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    const uint32_t r2 = static_cast<uint32_t>(__ldg(&rowblk_rates[rb]));
    TFQ5_DEV_SWITCH_RATE(r2, tfq5_decode_mv1_sk_body<R__, OUT_BF16>(
        W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_x_h2, sm_out, rb, kp, n, k, ldo, ksplit, row_off
    ));
}

// ============================================================================
// 4. Split-K Decode Kernel B: Direct m16n8k16 Tensor Core Decode (rows=1..16)
//    ZERO SMEM weight staging! grid = (N / 128, ksplit, ceil(rows / 16)), block = 256.
// ============================================================================
union Tfq5DecodeMmaSmBuf {
    __half a[16 * 136];
    float  out[16 * 128];
};

template <int RATE_X2, bool OUT_BF16>
__device__ __forceinline__ void tfq5_decode_mma_sk_body(
    const uint32_t* __restrict__ W_rb,
    const __half* __restrict__ sc_row,
    const uint16_t* __restrict__ sm_lut,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    Tfq5DecodeMmaSmBuf& sm_buf,
    uint32_t rb, uint32_t kp, uint32_t m0, uint32_t nb,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t r0 = rb * 128u;
    const uint32_t n_bc = k >> 7;
    const uint32_t chunk = (n_bc + ksplit - 1u) / ksplit;
    const uint32_t bc0 = kp * chunk;
    const uint32_t bc1 = (bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        const uint32_t rl = tid >> 4, cl = (tid & 15u) << 3;
        uint4 xv = (rl < nb)
            ? *reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + bc * 128u + cl)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        __syncthreads();

        float b0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint64_t blk_w = static_cast<uint64_t>(bc) * (64ull * TW);
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint32_t* tw_ptr = W_rb + blk_w + static_cast<uint64_t>(8u * tc8 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16<RATE_X2>(tw_ptr, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            tfq5_mma_f16_16x16x16(b0, sm_buf.a, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(b0[i], fsc, acc[i]);
        __syncthreads();
    }

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;

    if (ksplit > 1u) {
        float* yr = reinterpret_cast<float*>(OUT) + static_cast<uint64_t>(kp) * rows * n;
        if (r_lo < nb) {
            float* p = yr + static_cast<uint64_t>(m0 + r_lo) * n + r0;
            p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
            p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
        }
        if (r_hi < nb) {
            float* p = yr + static_cast<uint64_t>(m0 + r_hi) * n + r0;
            p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
            p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
        }
    } else {
        if (r_lo < nb) {
            float* p = sm_buf.out + r_lo * 128u;
            p[c_lo + 0u] = acc[0]; p[c_lo + 1u] = acc[1];
            p[c_hi + 0u] = acc[4]; p[c_hi + 1u] = acc[5];
        }
        if (r_hi < nb) {
            float* p = sm_buf.out + r_hi * 128u;
            p[c_lo + 0u] = acc[2]; p[c_lo + 1u] = acc[3];
            p[c_hi + 0u] = acc[6]; p[c_hi + 1u] = acc[7];
        }
        __syncthreads();
        const uint32_t rs = row_off + r0;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if (sv != nullptr) {
            sv0 = __half2float(__ldg(&sv[rs + lane +  0u]));
            sv1 = __half2float(__ldg(&sv[rs + lane + 32u]));
            sv2 = __half2float(__ldg(&sv[rs + lane + 64u]));
            sv3 = __half2float(__ldg(&sv[rs + lane + 96u]));
        }
        for (uint32_t m = warp; m < nb; m += 8u) {
            const float* ys = sm_buf.out + m * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            const uint64_t base = static_cast<uint64_t>(m0 + m) * ldo + r0;
            if constexpr (OUT_BF16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(OUT) + base;
                dst[lane +  0u] = f32_to_bf16_u16(v.x * sv0);
                dst[lane + 32u] = f32_to_bf16_u16(v.y * sv1);
                dst[lane + 64u] = f32_to_bf16_u16(v.z * sv2);
                dst[lane + 96u] = f32_to_bf16_u16(v.w * sv3);
            } else {
                float* dst = reinterpret_cast<float*>(OUT) + base;
                dst[lane +  0u] = v.x * sv0;
                dst[lane + 32u] = v.y * sv1;
                dst[lane + 64u] = v.z * sv2;
                dst[lane + 96u] = v.w * sv3;
            }
        }
    }
}

template <int RATE_X2, bool OUT_BF16>
__global__ void tfq5_decode_mma_sk_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off = 0u
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t rb = blockIdx.x, kp = blockIdx.y, m0 = blockIdx.z * 16u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 16u) ? (rows - m0) : 16u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ Tfq5DecodeMmaSmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + static_cast<uint64_t>(rb) * n_bc * (64ull * TW);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    tfq5_decode_mma_sk_body<RATE_X2, OUT_BF16>(W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_buf, rb, kp, m0, nb, rows, n, k, ldo, ksplit, row_off);
}

template <bool OUT_BF16>
__global__ void tfq5_decode_mma_sk_mixed_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const uint8_t* __restrict__ rowblk_rates,
    const uint64_t* __restrict__ rowblk_word_offs,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t ksplit, uint32_t row_off = 0u
) {
    const uint32_t rb = blockIdx.x, kp = blockIdx.y, m0 = blockIdx.z * 16u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 16u) ? (rows - m0) : 16u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ Tfq5DecodeMmaSmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + __ldg(&rowblk_word_offs[rb]);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    const uint32_t r2 = static_cast<uint32_t>(__ldg(&rowblk_rates[rb]));
    TFQ5_DEV_SWITCH_RATE(r2, tfq5_decode_mma_sk_body<R__, OUT_BF16>(
        W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_buf, rb, kp, m0, nb, rows, n, k, ldo, ksplit, row_off
    ));
}

// ============================================================================
// 5. BM=64, BN=128 FP16 Tensor Core Prefill (m16n8k16, ZERO SMEM weight staging!)
//    grid = (N / 128, ceil(rows / 64), 1), block = 256 (8 warps = 128 N-rows).
//    Total SMEM = 21.4 KiB -> high occupancy + 4x M-tile B-fragment register reuse!
// ============================================================================
union Tfq5PrefillFp16SmBuf {
    __half a[64 * 136];
    float  out[32 * 128];
};

template <int RATE_X2, bool OUT_BF16>
__device__ __forceinline__ void tfq5_prefill_fp16_body(
    const uint32_t* __restrict__ W_rb,
    const __half* __restrict__ sc_row,
    const uint16_t* __restrict__ sm_lut,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    Tfq5PrefillFp16SmBuf& sm_buf,
    uint32_t rb, uint32_t m0, uint32_t nb,
    uint32_t k, uint32_t ldo, uint32_t row_off
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t r0 = rb * 128u;
    const uint32_t n_bc = k >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t idx = s * 256u + tid;
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = (rl < nb)
                ? *reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + bc * 128u + cl)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = static_cast<uint64_t>(bc) * (64ull * TW);
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint32_t* tw_ptr = W_rb + blk_w + static_cast<uint64_t>(8u * tc8 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16<RATE_X2>(tw_ptr, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    tfq5_mma_f16_16x16x16(b0[ms], sm_buf.a + ms * 16u * 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsc, acc[ms][i]);
        }
        __syncthreads();
    }

    const uint32_t r_lo = lane >> 2, r_hi = r_lo + 8u;
    const uint32_t c_lo = warp * 16u + ((lane & 3u) << 1);
    const uint32_t c_hi = c_lo + 8u;
    const uint32_t rs = row_off + r0;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (sv != nullptr) {
        sv0 = __half2float(__ldg(&sv[rs + lane +  0u]));
        sv1 = __half2float(__ldg(&sv[rs + lane + 32u]));
        sv2 = __half2float(__ldg(&sv[rs + lane + 64u]));
        sv3 = __half2float(__ldg(&sv[rs + lane + 96u]));
    }

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t m_base = pass * 32u;
        if (m_base >= nb) break;
        const uint32_t pass_rows = (nb - m_base < 32u) ? (nb - m_base) : 32u;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t ms = pass * 2u + sub;
            const uint32_t row0 = sub * 16u + r_lo;
            const uint32_t row1 = sub * 16u + r_hi;
            if (row0 < pass_rows) {
                float* p = sm_buf.out + row0 * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm_buf.out + row1 * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
            const float* ys = sm_buf.out + r_p * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            const uint64_t base = static_cast<uint64_t>(m0 + m_base + r_p) * ldo + r0;
            if constexpr (OUT_BF16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(OUT) + base;
                dst[lane +  0u] = f32_to_bf16_u16(v.x * sv0);
                dst[lane + 32u] = f32_to_bf16_u16(v.y * sv1);
                dst[lane + 64u] = f32_to_bf16_u16(v.z * sv2);
                dst[lane + 96u] = f32_to_bf16_u16(v.w * sv3);
            } else {
                float* dst = reinterpret_cast<float*>(OUT) + base;
                dst[lane +  0u] = v.x * sv0;
                dst[lane + 32u] = v.y * sv1;
                dst[lane + 64u] = v.z * sv2;
                dst[lane + 96u] = v.w * sv3;
            }
        }
        __syncthreads();
    }
}

template <int RATE_X2, bool OUT_BF16>
__global__ __launch_bounds__(256, 2) void tfq5_prefill_fp16_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off = 0u
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t rb = blockIdx.x, m0 = blockIdx.y * 64u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 64u) ? (rows - m0) : 64u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ Tfq5PrefillFp16SmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + static_cast<uint64_t>(rb) * n_bc * (64ull * TW);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    tfq5_prefill_fp16_body<RATE_X2, OUT_BF16>(W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_buf, rb, m0, nb, k, ldo, row_off);
}

template <bool OUT_BF16>
__global__ __launch_bounds__(256, 2) void tfq5_prefill_fp16_mixed_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint16_t* __restrict__ lut_fp16,
    const uint8_t* __restrict__ rowblk_rates,
    const uint64_t* __restrict__ rowblk_word_offs,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off = 0u
) {
    const uint32_t rb = blockIdx.x, m0 = blockIdx.y * 64u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 64u) ? (rows - m0) : 64u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint16_t sm_lut[2048];
    __shared__ Tfq5PrefillFp16SmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();
    const uint32_t* W_rb = W + __ldg(&rowblk_word_offs[rb]);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    const uint32_t r2 = static_cast<uint32_t>(__ldg(&rowblk_rates[rb]));
    TFQ5_DEV_SWITCH_RATE(r2, tfq5_prefill_fp16_body<R__, OUT_BF16>(
        W_rb, sc_row, sm_lut, X_rot, sv, OUT, sm_buf, rb, m0, nb, k, ldo, row_off
    ));
}

// ============================================================================
// 6. Ada/Hopper/Blackwell (sm_89/sm_90/sm_120/sm_121) FP8 Tensor Core Prefill
//    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
// ============================================================================
union Tfq5PrefillFp8SmBuf {
    uint32_t a[64 * 36];
    float    out[32 * 128];
};

template <int RATE_X2, bool OUT_BF16>
__device__ __forceinline__ void tfq5_prefill_fp8_body(
    const uint32_t* __restrict__ W_rb,
    const __half* __restrict__ sc_row,
    const uint8_t* __restrict__ sm_lut8,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    float* sm_x_scale,
    Tfq5PrefillFp8SmBuf& sm_buf,
    uint32_t rb, uint32_t m0, uint32_t nb,
    uint32_t k, uint32_t ldo, uint32_t row_off
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t r0 = rb * 128u;
    const uint32_t n_bc = k >> 7;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }

    const uint32_t row_l = tid >> 2;
    const uint32_t sub   = tid & 3u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        float v[32];
        float amax = 0.0f;
        if (row_l < nb) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                X_rot + static_cast<uint64_t>(m0 + row_l) * k + bc * 128u + sub * 32u
            );
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 u = src4[q];
                float2 f0 = __half22float2(u32_to_h2(u.x));
                float2 f1 = __half22float2(u32_to_h2(u.y));
                float2 f2 = __half22float2(u32_to_h2(u.z));
                float2 f3 = __half22float2(u32_to_h2(u.w));
                v[q * 8 + 0] = f0.x; v[q * 8 + 1] = f0.y;
                v[q * 8 + 2] = f1.x; v[q * 8 + 3] = f1.y;
                v[q * 8 + 4] = f2.x; v[q * 8 + 5] = f2.y;
                v[q * 8 + 6] = f3.x; v[q * 8 + 7] = f3.y;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        if (row_l < nb) {
            const float x_sc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_x = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            if (sub == 0u) sm_x_scale[row_l] = x_sc;
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const float* vp = v + h * 16u;
                const uint32_t tc8 = sub * 2u + h;
                #pragma unroll
                for (uint32_t tt = 0u; tt < 4u; ++tt) {
                    __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
                        make_float2(vp[2u * tt] * inv_x, vp[2u * tt + 1u] * inv_x), __NV_SATFINITE, __NV_E4M3
                    );
                    __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
                        make_float2(vp[2u * tt + 8u] * inv_x, vp[2u * tt + 9u] * inv_x), __NV_SATFINITE, __NV_E4M3
                    );
                    sm_buf.a[row_l * 36u + tc8 * 4u + tt] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        } else {
            if (sub == 0u) sm_x_scale[row_l] = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sm_buf.a[row_l * 36u + sub * 8u + j] = 0u;
        }
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;
        }

        const uint64_t blk_w = static_cast<uint64_t>(bc) * (64ull * TW);
        #pragma unroll
        for (uint32_t tc_pair = 0u; tc_pair < 4u; ++tc_pair) {
            const uint32_t tc0 = tc_pair * 2u;
            const uint32_t tc1 = tc0 + 1u;
            const uint32_t* w0 = W_rb + blk_w + static_cast<uint64_t>(8u * tc0 + warp) * TW;
            const uint32_t* w1 = W_rb + blk_w + static_cast<uint64_t>(8u * tc1 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_e4m3_pair<RATE_X2>(w0, w1, sm_lut8, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    const uint32_t r_a0 = ms * 16u + g;
                    const uint32_t r_a1 = r_a0 + 8u;
                    uint32_t a0 = sm_buf.a[r_a0 * 36u + tc0 * 4u + t];
                    uint32_t a1 = sm_buf.a[r_a1 * 36u + tc0 * 4u + t];
                    uint32_t a2 = sm_buf.a[r_a0 * 36u + tc1 * 4u + t];
                    uint32_t a3 = sm_buf.a[r_a1 * 36u + tc1 * 4u + t];
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
                        : "+f"(b0[ms][0]), "+f"(b0[ms][1]), "+f"(b0[ms][2]), "+f"(b0[ms][3]),
                          "+f"(b0[ms][4]), "+f"(b0[ms][5]), "+f"(b0[ms][6]), "+f"(b0[ms][7])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo), "r"(b0_hi), "r"(b1_hi)
                    );
                }
            }
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const float s_lo = fsc * sm_x_scale[ms * 16u + g];
            const float s_hi = fsc * sm_x_scale[ms * 16u + g + 8u];
            acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]);
            acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
            acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]);
            acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
            acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]);
            acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
            acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]);
            acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
        }
        __syncthreads();
    }

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1);
    const uint32_t c_hi = c_lo + 8u;
    const uint32_t rs = row_off + r0;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (sv != nullptr) {
        sv0 = __half2float(__ldg(&sv[rs + lane +  0u]));
        sv1 = __half2float(__ldg(&sv[rs + lane + 32u]));
        sv2 = __half2float(__ldg(&sv[rs + lane + 64u]));
        sv3 = __half2float(__ldg(&sv[rs + lane + 96u]));
    }

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t m_base = pass * 32u;
        if (m_base >= nb) break;
        const uint32_t pass_rows = (nb - m_base < 32u) ? (nb - m_base) : 32u;
        #pragma unroll
        for (uint32_t sub_m = 0u; sub_m < 2u; ++sub_m) {
            const uint32_t ms = pass * 2u + sub_m;
            const uint32_t row0 = sub_m * 16u + r_lo;
            const uint32_t row1 = sub_m * 16u + r_hi;
            if (row0 < pass_rows) {
                float* p = sm_buf.out + row0 * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (row1 < pass_rows) {
                float* p = sm_buf.out + row1 * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
        }
        __syncthreads();
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
            const float* ys = sm_buf.out + r_p * 128u;
            float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_warp4(v, lane);
            const uint64_t base = static_cast<uint64_t>(m0 + m_base + r_p) * ldo + r0;
            if constexpr (OUT_BF16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(OUT) + base;
                dst[lane +  0u] = f32_to_bf16_u16(v.x * sv0);
                dst[lane + 32u] = f32_to_bf16_u16(v.y * sv1);
                dst[lane + 64u] = f32_to_bf16_u16(v.z * sv2);
                dst[lane + 96u] = f32_to_bf16_u16(v.w * sv3);
            } else {
                float* dst = reinterpret_cast<float*>(OUT) + base;
                dst[lane +  0u] = v.x * sv0;
                dst[lane + 32u] = v.y * sv1;
                dst[lane + 64u] = v.z * sv2;
                dst[lane + 96u] = v.w * sv3;
            }
        }
        __syncthreads();
    }
#else
    (void)W_rb; (void)sc_row; (void)sm_lut8; (void)X_rot; (void)sv; (void)OUT;
    (void)sm_x_scale; (void)sm_buf; (void)rb; (void)m0; (void)nb; (void)k; (void)ldo; (void)row_off;
#endif
}

template <int RATE_X2, bool OUT_BF16>
__global__ __launch_bounds__(256, 2) void tfq5_prefill_fp8_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ lut_e4m3,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off = 0u
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t rb = blockIdx.x, m0 = blockIdx.y * 64u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 64u) ? (rows - m0) : 64u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint8_t sm_lut8[2048];
    __shared__ float   sm_x_scale[64];
    __shared__ Tfq5PrefillFp8SmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut8[i] = lut_e4m3[i];
    __syncthreads();
    const uint32_t* W_rb = W + static_cast<uint64_t>(rb) * n_bc * (64ull * TW);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    tfq5_prefill_fp8_body<RATE_X2, OUT_BF16>(W_rb, sc_row, sm_lut8, X_rot, sv, OUT, sm_x_scale, sm_buf, rb, m0, nb, k, ldo, row_off);
}

template <bool OUT_BF16>
__global__ __launch_bounds__(256, 2) void tfq5_prefill_fp8_mixed_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ rowblk_rates,
    const uint64_t* __restrict__ rowblk_word_offs,
    const __half* __restrict__ X_rot,
    const __half* __restrict__ sv,
    void* __restrict__ OUT,
    uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off = 0u
) {
    const uint32_t rb = blockIdx.x, m0 = blockIdx.y * 64u;
    if (m0 >= rows || rb * 128u >= n) return;
    const uint32_t nb = (rows - m0 < 64u) ? (rows - m0) : 64u;
    const uint32_t n_bc = k >> 7;
    __shared__ uint8_t sm_lut8[2048];
    __shared__ float   sm_x_scale[64];
    __shared__ Tfq5PrefillFp8SmBuf sm_buf;
    for (uint32_t i = threadIdx.x; i < 2048u; i += 256u) sm_lut8[i] = lut_e4m3[i];
    __syncthreads();
    const uint32_t* W_rb = W + __ldg(&rowblk_word_offs[rb]);
    const __half* sc_row = scales + static_cast<uint64_t>(rb) * n_bc;
    const uint32_t r2 = static_cast<uint32_t>(__ldg(&rowblk_rates[rb]));
    TFQ5_DEV_SWITCH_RATE(r2, tfq5_prefill_fp8_body<R__, OUT_BF16>(
        W_rb, sc_row, sm_lut8, X_rot, sv, OUT, sm_x_scale, sm_buf, rb, m0, nb, k, ldo, row_off
    ));
}

// ============================================================================
// 7. Fused Mixed-Rate SwiGLU MoE Kernels (gate+up+SwiGLU+FWHT & down)
// ============================================================================
template <int RATE_X2>
__device__ __forceinline__ void tfq5_mv1_block_warp(
    const uint32_t* __restrict__ W_proj,
    const __half* __restrict__ sc_row,
    const uint16_t* __restrict__ sm_lut,
    const __half* __restrict__ x_rot,
    uint32_t br, uint32_t n_bc, uint32_t warp, uint32_t lane,
    float& out_lo, float& out_hi
) {
    constexpr uint32_t TW = 4u * static_cast<uint32_t>(RATE_X2);
    const uint32_t t = lane & 3u;
    const uint64_t blk_row_base = static_cast<uint64_t>(br) * n_bc;
    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const uint64_t blk_w = (blk_row_base + bc) * (64ull * TW);
        const uint32_t* xh2 = reinterpret_cast<const uint32_t*>(x_rot + bc * 128u);
        float blk_lo = 0.0f, blk_hi = 0.0f;
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            const uint32_t* tw_ptr = W_proj + blk_w + static_cast<uint64_t>(8u * tc8 + warp) * TW;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16<RATE_X2>(tw_ptr, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            float2 x0 = __half22float2(u32_to_h2(__ldg(&xh2[tc8 * 8u + t])));
            float2 x1 = __half22float2(u32_to_h2(__ldg(&xh2[tc8 * 8u + 4u + t])));
            float2 w0 = __half22float2(u32_to_h2(b0_lo));
            float2 w1 = __half22float2(u32_to_h2(b1_lo));
            float2 w2 = __half22float2(u32_to_h2(b0_hi));
            float2 w3 = __half22float2(u32_to_h2(b1_hi));
            blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
            blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        acc_lo = fmaf(blk_lo, fsc, acc_lo);
        acc_hi = fmaf(blk_hi, fsc, acc_hi);
    }
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1);
    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    out_lo = acc_lo;
    out_hi = acc_hi;
}

__device__ __forceinline__ void tfq5_mv1_dispatch(
    uint32_t rate_x2, const uint32_t* W_proj, const __half* sc_row, const uint16_t* sm_lut,
    const __half* x_rot, uint32_t br, uint32_t n_bc, uint32_t warp, uint32_t lane,
    float& out_lo, float& out_hi
) {
    switch (rate_x2) {
        case 3u:  tfq5_mv1_block_warp<3> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 4u:  tfq5_mv1_block_warp<4> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 5u:  tfq5_mv1_block_warp<5> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 6u:  tfq5_mv1_block_warp<6> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 7u:  tfq5_mv1_block_warp<7> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 8u:  tfq5_mv1_block_warp<8> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        case 9u:  tfq5_mv1_block_warp<9> (W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
        default:  tfq5_mv1_block_warp<10>(W_proj, sc_row, sm_lut, x_rot, br, n_bc, warp, lane, out_lo, out_hi); break;
    }
}

__device__ __forceinline__ float tfq5_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return (g / (1.0f + __expf(-g))) * u;
}

__global__ void tfq5_moe_gu_swiglu_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const __half* __restrict__ su_sv,
    const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ X_rot,     // [rows, dims] (pre-FWHT'd with shared su or none)
    const int32_t* __restrict__ picks,    // [rows, pick_stride]
    __half* __restrict__ act_rot,         // [rows * top_k, inter]
    uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, float lim
) {
    const uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    const uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    const int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ float tg_g[128], tg_u[128];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();

    const Tfq5ExpertMeta em = metas[eid];
    const uint32_t n_bc = dims >> 7;
    const __half* xr = X_rot + static_cast<uint64_t>(row) * dims;

    float g_lo, g_hi, u_lo, u_hi;
    tfq5_mv1_dispatch(em.rate_x2, W + em.gate_word_off, scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc,
                      sm_lut, xr, br, n_bc, warp, lane, g_lo, g_hi);
    tfq5_mv1_dispatch(em.rate_x2, W + em.up_word_off, scales + em.up_sc_off + static_cast<uint64_t>(br) * n_bc,
                      sm_lut, xr, br, n_bc, warp, lane, u_lo, u_hi);
    if (t == 0u) {
        tg_g[warp * 16u + g] = g_lo; tg_g[warp * 16u + g + 8u] = g_hi;
        tg_u[warp * 16u + g] = u_lo; tg_u[warp * 16u + g + 8u] = u_hi;
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t r0 = br * 128u;
        float4 gv = make_float4(tg_g[lane], tg_g[lane + 32u], tg_g[lane + 64u], tg_g[lane + 96u]);
        float4 uv = make_float4(tg_u[lane], tg_u[lane + 32u], tg_u[lane + 64u], tg_u[lane + 96u]);
        tfq5_fwht128_warp4(gv, lane);
        tfq5_fwht128_warp4(uv, lane);
        if (su_sv != nullptr && em.gate_sv_off != NO_VEC) {
            const __half* sv = su_sv + em.gate_sv_off + r0;
            gv.x *= __half2float(__ldg(&sv[lane + 0u]));  gv.y *= __half2float(__ldg(&sv[lane + 32u]));
            gv.z *= __half2float(__ldg(&sv[lane + 64u])); gv.w *= __half2float(__ldg(&sv[lane + 96u]));
        }
        if (su_sv != nullptr && em.up_sv_off != NO_VEC) {
            const __half* sv = su_sv + em.up_sv_off + r0;
            uv.x *= __half2float(__ldg(&sv[lane + 0u]));  uv.y *= __half2float(__ldg(&sv[lane + 32u]));
            uv.z *= __half2float(__ldg(&sv[lane + 64u])); uv.w *= __half2float(__ldg(&sv[lane + 96u]));
        }
        float4 z = make_float4(
            tfq5_swiglu(gv.x, uv.x, lim),
            tfq5_swiglu(gv.y, uv.y, lim),
            tfq5_swiglu(gv.z, uv.z, lim),
            tfq5_swiglu(gv.w, uv.w, lim)
        );
        if (su_sv != nullptr && em.down_su_off != NO_VEC) {
            const __half* su = su_sv + em.down_su_off + r0;
            z.x *= __half2float(__ldg(&su[lane + 0u]));  z.y *= __half2float(__ldg(&su[lane + 32u]));
            z.z *= __half2float(__ldg(&su[lane + 64u])); z.w *= __half2float(__ldg(&su[lane + 96u]));
        }
        tfq5_fwht128_warp4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(slot_flat) * inter + r0;
        dst[lane +  0u] = float2half_sat(z.x);
        dst[lane + 32u] = float2half_sat(z.y);
        dst[lane + 64u] = float2half_sat(z.z);
        dst[lane + 96u] = float2half_sat(z.w);
    }
}

template <bool OUT_BF16>
__global__ void tfq5_moe_down_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const __half* __restrict__ su_sv,
    const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const int32_t* __restrict__ picks,
    void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride
) {
    const uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    const uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    const int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ float tg_y[128];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = lut_fp16[i];
    __syncthreads();

    const Tfq5ExpertMeta em = metas[eid];
    const uint32_t n_bc = inter >> 7;
    const __half* ar = act_rot + static_cast<uint64_t>(slot_flat) * inter;

    float y_lo, y_hi;
    tfq5_mv1_dispatch(em.rate_x2, W + em.down_word_off, scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc,
                      sm_lut, ar, br, n_bc, warp, lane, y_lo, y_hi);
    if (t == 0u) {
        tg_y[warp * 16u + g] = y_lo;
        tg_y[warp * 16u + g + 8u] = y_hi;
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t r0 = br * 128u;
        float4 v = make_float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
        tfq5_fwht128_warp4(v, lane);
        if (su_sv != nullptr && em.down_sv_off != NO_VEC) {
            const __half* sv = su_sv + em.down_sv_off + r0;
            v.x *= __half2float(__ldg(&sv[lane + 0u]));  v.y *= __half2float(__ldg(&sv[lane + 32u]));
            v.z *= __half2float(__ldg(&sv[lane + 64u])); v.w *= __half2float(__ldg(&sv[lane + 96u]));
        }
        const uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
        if constexpr (OUT_BF16) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(ey) + base;
            dst[lane +  0u] = f32_to_bf16_u16(v.x);
            dst[lane + 32u] = f32_to_bf16_u16(v.y);
            dst[lane + 64u] = f32_to_bf16_u16(v.z);
            dst[lane + 96u] = f32_to_bf16_u16(v.w);
        } else {
            float* dst = reinterpret_cast<float*>(ey) + base;
            dst[lane +  0u] = v.x;
            dst[lane + 32u] = v.y;
            dst[lane + 64u] = v.z;
            dst[lane + 96u] = v.w;
        }
    }
}

// ============================================================================
// 8. Clean Host Dispatchers (All 8 Rates rate_x2 = 3..10, Auto Split-K & FP8)
// ============================================================================
inline uint32_t choose_ksplit(uint32_t n, uint32_t k) {
    const uint32_t nbr = n >> 7;
    const uint32_t nbc = k >> 7;
    if (nbc < 2u || nbr >= 160u) return 1u;
    if (nbr < 48u) return (nbc < 8u) ? nbc : 8u;
    if (nbr < 96u) return (nbc < 4u) ? nbc : 4u;
    return (nbc < 2u) ? nbc : 2u;
}

inline size_t required_yr_elems(uint32_t max_rows, uint32_t n, uint32_t k) {
    const uint32_t ks = choose_ksplit(n, k);
    return (ks > 1u) ? (static_cast<size_t>(max_rows) * n * ks) : 0ull;
}

#define TFQ5_SWITCH_RATE(RATE_EXPR, FN_CALL) \
    switch (RATE_EXPR) { \
        case 3u:  { constexpr int R__ = 3;  FN_CALL; break; } \
        case 4u:  { constexpr int R__ = 4;  FN_CALL; break; } \
        case 5u:  { constexpr int R__ = 5;  FN_CALL; break; } \
        case 6u:  { constexpr int R__ = 6;  FN_CALL; break; } \
        case 7u:  { constexpr int R__ = 7;  FN_CALL; break; } \
        case 8u:  { constexpr int R__ = 8;  FN_CALL; break; } \
        case 9u:  { constexpr int R__ = 9;  FN_CALL; break; } \
        case 10u: { constexpr int R__ = 10; FN_CALL; break; } \
        default:  return cudaErrorInvalidValue; \
    }

template <bool OUT_BF16>
inline cudaError_t launch_decode_mv1_impl(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16,
    const __half* X_rot, const __half* sv, void* Y, float* yr_buf, size_t max_yr_elems,
    uint32_t rate_x2, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off, cudaStream_t stream
) {
    uint32_t ks = choose_ksplit(n, k);
    if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(n) * ks)) ks = 1u;
    void* dst = (ks == 1u) ? Y : reinterpret_cast<void*>(yr_buf);
    dim3 g(n >> 7, ks, 1u);
    TFQ5_SWITCH_RATE(rate_x2, (tfq5_decode_mv1_sk_kernel<R__, OUT_BF16><<<g, 256, 0, stream>>>(
        W, scales, lut_fp16, X_rot, sv, dst, n, k, ldo, ks, row_off
    )));
    if (ks > 1u) {
        tfq5_fwht_y_kernel<OUT_BF16><<<dim3(n >> 7, 1u, 1u), 32, 0, stream>>>(yr_buf, sv, Y, 1u, n, ldo, ks, row_off);
    }
    return cudaGetLastError();
}

template <bool OUT_BF16>
inline cudaError_t launch_decode_mma_impl(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16,
    const __half* X_rot, const __half* sv, void* Y, float* yr_buf, size_t max_yr_elems,
    uint32_t rate_x2, uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off, cudaStream_t stream
) {
    uint32_t ks = choose_ksplit(n, k);
    if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(rows) * n * ks)) ks = 1u;
    void* dst = (ks == 1u) ? Y : reinterpret_cast<void*>(yr_buf);
    dim3 g(n >> 7, ks, (rows + 15u) >> 4);
    TFQ5_SWITCH_RATE(rate_x2, (tfq5_decode_mma_sk_kernel<R__, OUT_BF16><<<g, 256, 0, stream>>>(
        W, scales, lut_fp16, X_rot, sv, dst, rows, n, k, ldo, ks, row_off
    )));
    if (ks > 1u) {
        const uint32_t gy = (rows < 65535u) ? rows : 65535u;
        tfq5_fwht_y_kernel<OUT_BF16><<<dim3(n >> 7, gy, 1u), 32, 0, stream>>>(yr_buf, sv, Y, rows, n, ldo, ks, row_off);
    }
    return cudaGetLastError();
}

template <bool OUT_BF16>
inline cudaError_t launch_prefill_fp16_impl(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16,
    const __half* X_rot, const __half* sv, void* Y,
    uint32_t rate_x2, uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off, cudaStream_t stream
) {
    dim3 g(n >> 7, (rows + 63u) >> 6, 1u);
    TFQ5_SWITCH_RATE(rate_x2, (tfq5_prefill_fp16_kernel<R__, OUT_BF16><<<g, 256, 0, stream>>>(
        W, scales, lut_fp16, X_rot, sv, Y, rows, n, k, ldo, row_off
    )));
    return cudaGetLastError();
}

template <bool OUT_BF16>
inline cudaError_t launch_prefill_fp8_impl(
    const uint32_t* W, const __half* scales, const uint8_t* lut_e4m3,
    const __half* X_rot, const __half* sv, void* Y,
    uint32_t rate_x2, uint32_t rows, uint32_t n, uint32_t k, uint32_t ldo, uint32_t row_off, cudaStream_t stream
) {
    dim3 g(n >> 7, (rows + 63u) >> 6, 1u);
    TFQ5_SWITCH_RATE(rate_x2, (tfq5_prefill_fp8_kernel<R__, OUT_BF16><<<g, 256, 0, stream>>>(
        W, scales, lut_e4m3, X_rot, sv, Y, rows, n, k, ldo, row_off
    )));
    return cudaGetLastError();
}

inline cudaError_t launch_dense_f16_f32(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16, const uint8_t* lut_e4m3,
    const __half* su, const __half* sv,
    const __half* X, float* Y, __half* xrot_buf, float* yr_buf, size_t max_yr_elems,
    uint32_t rate_x2, uint32_t rows, uint32_t n, uint32_t k,
    uint32_t ldx, uint32_t ldo,
    bool use_fp8_prefill = false,
    uint32_t row_off = 0u, uint32_t k_off = 0u, cudaStream_t stream = nullptr
) {
    if (rows == 0u || n == 0u || k == 0u) return cudaSuccess;
    if ((n & 127u) || (k & 127u) || (row_off & 127u) || (k_off & 127u) || ldx < k || ldo < n || rate_x2 < 3u || rate_x2 > 10u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t gy = (rows < 65535u) ? rows : 65535u;
    tfq5_fwht_x_f16_kernel<<<dim3(k >> 7, gy, 1u), 32, 0, stream>>>(X, su, xrot_buf, rows, k, ldx, k_off);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (rows == 1u) {
        return launch_decode_mv1_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, n, k, ldo, row_off, stream);
    }
    if (rows <= 16u) {
        return launch_decode_mma_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, rows, n, k, ldo, row_off, stream);
    }
    if (use_fp8_prefill && lut_e4m3 != nullptr) {
        return launch_prefill_fp8_impl<false>(W, scales, lut_e4m3, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
    }
    return launch_prefill_fp16_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
}

inline cudaError_t launch_dense_bf16(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16, const uint8_t* lut_e4m3,
    const __half* su, const __half* sv,
    const uint16_t* X, void* Y, __half* xrot_buf, float* yr_buf, size_t max_yr_elems,
    uint32_t rate_x2, uint32_t rows, uint32_t n, uint32_t k,
    uint32_t ldx, uint32_t ldo,
    bool out_f32 = false, bool use_fp8_prefill = false,
    uint32_t row_off = 0u, uint32_t k_off = 0u, cudaStream_t stream = nullptr
) {
    if (rows == 0u || n == 0u || k == 0u) return cudaSuccess;
    if ((n & 127u) || (k & 127u) || (row_off & 127u) || (k_off & 127u) || ldx < k || ldo < n || rate_x2 < 3u || rate_x2 > 10u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t gy = (rows < 65535u) ? rows : 65535u;
    tfq5_fwht_x_bf16_kernel<<<dim3(k >> 7, gy, 1u), 32, 0, stream>>>(X, su, xrot_buf, rows, k, ldx, k_off);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (out_f32) {
        if (rows == 1u) return launch_decode_mv1_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, n, k, ldo, row_off, stream);
        if (rows <= 16u) return launch_decode_mma_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, rows, n, k, ldo, row_off, stream);
        if (use_fp8_prefill && lut_e4m3 != nullptr) return launch_prefill_fp8_impl<false>(W, scales, lut_e4m3, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
        return launch_prefill_fp16_impl<false>(W, scales, lut_fp16, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
    } else {
        if (rows == 1u) return launch_decode_mv1_impl<true>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, n, k, ldo, row_off, stream);
        if (rows <= 16u) return launch_decode_mma_impl<true>(W, scales, lut_fp16, xrot_buf, sv, Y, yr_buf, max_yr_elems, rate_x2, rows, n, k, ldo, row_off, stream);
        if (use_fp8_prefill && lut_e4m3 != nullptr) return launch_prefill_fp8_impl<true>(W, scales, lut_e4m3, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
        return launch_prefill_fp16_impl<true>(W, scales, lut_fp16, xrot_buf, sv, Y, rate_x2, rows, n, k, ldo, row_off, stream);
    }
}

inline cudaError_t launch_dense_mixed_rowblk(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16, const uint8_t* lut_e4m3,
    const __half* su, const __half* sv,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    const __half* X, float* Y, __half* xrot_buf, float* yr_buf, size_t max_yr_elems,
    uint32_t rows, uint32_t n, uint32_t k,
    uint32_t ldx, uint32_t ldo,
    bool use_fp8_prefill = false,
    uint32_t row_off = 0u, uint32_t k_off = 0u, cudaStream_t stream = nullptr
) {
    if (rows == 0u || n == 0u || k == 0u) return cudaSuccess;
    if ((n & 127u) || (k & 127u) || (row_off & 127u) || (k_off & 127u) || ldx < k || ldo < n ||
        rowblk_rates == nullptr || rowblk_word_offs == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint32_t gy = (rows < 65535u) ? rows : 65535u;
    tfq5_fwht_x_f16_kernel<<<dim3(k >> 7, gy, 1u), 32, 0, stream>>>(X, su, xrot_buf, rows, k, ldx, k_off);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (rows == 1u) {
        uint32_t ks = choose_ksplit(n, k);
        if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(n) * ks)) ks = 1u;
        void* dst = (ks == 1u) ? reinterpret_cast<void*>(Y) : reinterpret_cast<void*>(yr_buf);
        tfq5_decode_mv1_sk_mixed_kernel<false><<<dim3(n >> 7, ks, 1u), 256, 0, stream>>>(
            W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, dst, n, k, ldo, ks, row_off
        );
        if (ks > 1u) {
            tfq5_fwht_y_kernel<false><<<dim3(n >> 7, 1u, 1u), 32, 0, stream>>>(yr_buf, sv, Y, 1u, n, ldo, ks, row_off);
        }
        return cudaGetLastError();
    }
    if (rows <= 16u) {
        uint32_t ks = choose_ksplit(n, k);
        if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(rows) * n * ks)) ks = 1u;
        void* dst = (ks == 1u) ? reinterpret_cast<void*>(Y) : reinterpret_cast<void*>(yr_buf);
        tfq5_decode_mma_sk_mixed_kernel<false><<<dim3(n >> 7, ks, (rows + 15u) >> 4), 256, 0, stream>>>(
            W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, dst, rows, n, k, ldo, ks, row_off
        );
        if (ks > 1u) {
            tfq5_fwht_y_kernel<false><<<dim3(n >> 7, gy, 1u), 32, 0, stream>>>(yr_buf, sv, Y, rows, n, ldo, ks, row_off);
        }
        return cudaGetLastError();
    }
    if (use_fp8_prefill && lut_e4m3 != nullptr) {
        tfq5_prefill_fp8_mixed_kernel<false><<<dim3(n >> 7, (rows + 63u) >> 6, 1u), 256, 0, stream>>>(
            W, scales, lut_e4m3, rowblk_rates, rowblk_word_offs, xrot_buf, sv, Y, rows, n, k, ldo, row_off
        );
        return cudaGetLastError();
    }
    tfq5_prefill_fp16_mixed_kernel<false><<<dim3(n >> 7, (rows + 63u) >> 6, 1u), 256, 0, stream>>>(
        W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, Y, rows, n, k, ldo, row_off
    );
    return cudaGetLastError();
}

inline cudaError_t launch_dense_bf16_mixed_rowblk(
    const uint32_t* W, const __half* scales, const uint16_t* lut_fp16, const uint8_t* lut_e4m3,
    const __half* su, const __half* sv,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    const uint16_t* X, void* Y, __half* xrot_buf, float* yr_buf, size_t max_yr_elems,
    uint32_t rows, uint32_t n, uint32_t k,
    uint32_t ldx, uint32_t ldo,
    bool out_f32 = false, bool use_fp8_prefill = false,
    uint32_t row_off = 0u, uint32_t k_off = 0u, cudaStream_t stream = nullptr
) {
    if (rows == 0u || n == 0u || k == 0u) return cudaSuccess;
    if ((n & 127u) || (k & 127u) || (row_off & 127u) || (k_off & 127u) || ldx < k || ldo < n ||
        rowblk_rates == nullptr || rowblk_word_offs == nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint32_t gy = (rows < 65535u) ? rows : 65535u;
    tfq5_fwht_x_bf16_kernel<<<dim3(k >> 7, gy, 1u), 32, 0, stream>>>(X, su, xrot_buf, rows, k, ldx, k_off);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    auto dispatch = [&](auto out_bf16_tag) -> cudaError_t {
        constexpr bool OB = decltype(out_bf16_tag)::value;
        if (rows == 1u) {
            uint32_t ks = choose_ksplit(n, k);
            if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(n) * ks)) ks = 1u;
            void* dst = (ks == 1u) ? Y : reinterpret_cast<void*>(yr_buf);
            tfq5_decode_mv1_sk_mixed_kernel<OB><<<dim3(n >> 7, ks, 1u), 256, 0, stream>>>(
                W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, dst, n, k, ldo, ks, row_off
            );
            if (ks > 1u) {
                tfq5_fwht_y_kernel<OB><<<dim3(n >> 7, 1u, 1u), 32, 0, stream>>>(yr_buf, sv, Y, 1u, n, ldo, ks, row_off);
            }
            return cudaGetLastError();
        }
        if (rows <= 16u) {
            uint32_t ks = choose_ksplit(n, k);
            if (ks > 1u && (yr_buf == nullptr || max_yr_elems < static_cast<size_t>(rows) * n * ks)) ks = 1u;
            void* dst = (ks == 1u) ? Y : reinterpret_cast<void*>(yr_buf);
            tfq5_decode_mma_sk_mixed_kernel<OB><<<dim3(n >> 7, ks, (rows + 15u) >> 4), 256, 0, stream>>>(
                W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, dst, rows, n, k, ldo, ks, row_off
            );
            if (ks > 1u) {
                tfq5_fwht_y_kernel<OB><<<dim3(n >> 7, gy, 1u), 32, 0, stream>>>(yr_buf, sv, Y, rows, n, ldo, ks, row_off);
            }
            return cudaGetLastError();
        }
        if (use_fp8_prefill && lut_e4m3 != nullptr) {
            tfq5_prefill_fp8_mixed_kernel<OB><<<dim3(n >> 7, (rows + 63u) >> 6, 1u), 256, 0, stream>>>(
                W, scales, lut_e4m3, rowblk_rates, rowblk_word_offs, xrot_buf, sv, Y, rows, n, k, ldo, row_off
            );
            return cudaGetLastError();
        }
        tfq5_prefill_fp16_mixed_kernel<OB><<<dim3(n >> 7, (rows + 63u) >> 6, 1u), 256, 0, stream>>>(
            W, scales, lut_fp16, rowblk_rates, rowblk_word_offs, xrot_buf, sv, Y, rows, n, k, ldo, row_off
        );
        return cudaGetLastError();
    };
    return out_f32 ? dispatch(std::false_type{}) : dispatch(std::true_type{});
}

inline cudaError_t launch_moe_f16(
    const uint32_t* W, const __half* scales, const __half* su_sv,
    const Tfq5ExpertMeta* metas, const uint16_t* lut_fp16,
    const __half* shared_su, const __half* X, const int32_t* picks, void* ey,
    __half* xrot_buf, __half* act_rot_buf,
    uint32_t rows, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t x_stride, uint32_t pick_stride, uint32_t out_slot_stride,
    float lim = 0.0f, bool out_f32 = true, cudaStream_t stream = nullptr
) {
    if (rows == 0u || top_k == 0u || dims == 0u || inter == 0u) return cudaSuccess;
    const uint32_t gy = (rows < 65535u) ? rows : 65535u;
    tfq5_fwht_x_f16_kernel<<<dim3(dims >> 7, gy, 1u), 32, 0, stream>>>(X, shared_su, xrot_buf, rows, dims, x_stride, 0u);
    tfq5_moe_gu_swiglu_kernel<<<dim3(inter >> 7, rows * top_k, 1u), 256, 0, stream>>>(
        W, scales, su_sv, metas, lut_fp16, xrot_buf, picks, act_rot_buf, dims, inter, experts, top_k, pick_stride, lim
    );
    if (out_f32) {
        tfq5_moe_down_kernel<false><<<dim3(dims >> 7, rows * top_k, 1u), 256, 0, stream>>>(
            W, scales, su_sv, metas, lut_fp16, act_rot_buf, picks, ey, dims, inter, experts, top_k, pick_stride, out_slot_stride
        );
    } else {
        tfq5_moe_down_kernel<true><<<dim3(dims >> 7, rows * top_k, 1u), 256, 0, stream>>>(
            W, scales, su_sv, metas, lut_fp16, act_rot_buf, picks, ey, dims, inter, experts, top_k, pick_stride, out_slot_stride
        );
    }
    return cudaGetLastError();
}

#undef TFQ5_SWITCH_RATE
#undef TFQ5_DEV_SWITCH_RATE

} // namespace tfq5_cuda
