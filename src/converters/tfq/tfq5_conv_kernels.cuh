#pragma once
// ============================================================================
// Deterministic CUDA & AMD ROCm/HIP GPU Converter Kernels for TFQ5
// (100% Bit-Identical to convert.metal across NVIDIA CUDA, AMD CDNA3 wave64 & RDNA3 wave32)
// Shared by convert.cu (dense) and convert_moe.cu (Frontier MoE).
//   CUDA: --fmad=false --prec-div=true --prec-sqrt=true -Xcompiler -ffp-contract=off
//   HIP:  -x hip -O3 -std=c++17 --offload-arch=gfx942 -ffp-contract=off -fno-fast-math
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__) || defined(__HIPCC__)
#define TFQ5_HIP_BACKEND 1
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define TFQ5_SHFL_XOR(val, delta) __shfl_xor((val), (delta), 32)
#define TFQ5_LDG(ptr) (*(ptr))
// CUDA -> HIP runtime API aliases shared by convert.cu and convert_moe.cu
#define cudaError_t               hipError_t
#define cudaSuccess               hipSuccess
#define cudaGetErrorString        hipGetErrorString
#define cudaGetLastError          hipGetLastError
#define cudaDeviceProp            hipDeviceProp_t
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaMemGetInfo            hipMemGetInfo
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemcpyHostToDevice    hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost    hipMemcpyDeviceToHost
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaStream_t              hipStream_t
#define cudaStreamCreate          hipStreamCreate
#define cudaStreamDestroy         hipStreamDestroy
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaHostAlloc             hipHostMalloc
#define cudaHostAllocDefault      hipHostMallocDefault
#define cudaFreeHost              hipHostFree
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define TFQ5_SHFL_XOR(val, delta) __shfl_xor_sync(0xFFFFFFFFu, (val), (delta))
#define TFQ5_LDG(ptr) __ldg(ptr)
#endif
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float tfq5_det_warp_sum(float v) {
    v = v + TFQ5_SHFL_XOR(v, 16);
    v = v + TFQ5_SHFL_XOR(v, 8);
    v = v + TFQ5_SHFL_XOR(v, 4);
    v = v + TFQ5_SHFL_XOR(v, 2);
    v = v + TFQ5_SHFL_XOR(v, 1);
    return v;
}

__device__ __forceinline__ void fwht128_warp4(float4& v, uint32_t lane) {
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float4 o;
        o.x = TFQ5_SHFL_XOR(v.x, d);
        o.y = TFQ5_SHFL_XOR(v.y, d);
        o.z = TFQ5_SHFL_XOR(v.z, d);
        o.w = TFQ5_SHFL_XOR(v.w, d);
        bool keep = ((lane & (uint32_t)d) == 0u);
        v.x = keep ? (v.x + o.x) : (o.x - v.x);
        v.y = keep ? (v.y + o.y) : (o.y - v.y);
        v.z = keep ? (v.z + o.z) : (o.z - v.z);
        v.w = keep ? (v.w + o.w) : (o.w - v.w);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f;
    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

__global__ void tfq5_row_fwht_k(const float* __restrict__ W_in, float* __restrict__ W_tmp, uint32_t R, uint32_t C) {
    uint32_t r = blockIdx.y, bc = blockIdx.x, c0 = bc * 128u, lane = threadIdx.x;
    if (r >= R || c0 >= C) return;
    const float* row = W_in + (uint64_t)r * C + c0;
    float4 v = make_float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    fwht128_warp4(v, lane);
    float* dst = W_tmp + (uint64_t)r * C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

__global__ void tfq5_col_fwht_ss_k(
    const float* __restrict__ W_tmp, float* __restrict__ W_rot, float* __restrict__ col_ss,
    uint32_t R, uint32_t C
) {
    uint32_t c = blockIdx.x, br = blockIdx.y, r0 = br * 128u, lane = threadIdx.x;
    if (c >= C || r0 >= R) return;
    float4 v = make_float4(
        W_tmp[(uint64_t)(r0 + lane +  0u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 32u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 64u) * C + c],
        W_tmp[(uint64_t)(r0 + lane + 96u) * C + c]
    );
    fwht128_warp4(v, lane);
    W_rot[(uint64_t)(r0 + lane +  0u) * C + c] = v.x;
    W_rot[(uint64_t)(r0 + lane + 32u) * C + c] = v.y;
    W_rot[(uint64_t)(r0 + lane + 64u) * C + c] = v.z;
    W_rot[(uint64_t)(r0 + lane + 96u) * C + c] = v.w;
    float ss = tfq5_det_warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint32_t bi = br * (C >> 7) + (c >> 7);
    if (lane == 0u) col_ss[(uint64_t)bi * 128ull + (c & 127u)] = ss;
}

__global__ void tfq5_finalize_scales_k(
    const float* __restrict__ col_ss, __half* __restrict__ scales_f16,
    uint32_t n_blocks, float cb_scale
) {
    uint32_t bi = blockIdx.x, lane = threadIdx.x;
    if (bi >= n_blocks) return;
    const float* cs = col_ss + (uint64_t)bi * 128ull;
    float s = tfq5_det_warp_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0u) {
        if (s > 0.0f) {
            scales_f16[bi] = __float2half_rn(sqrtf(s * (1.0f / 16384.0f) + 1e-12f) * cb_scale);
        } else {
            scales_f16[bi] = __ushort_as_half((unsigned short)0u);
        }
    }
}

__global__ void tfq5_extract_tiles_k(
    const float* __restrict__ W_rot, const __half* __restrict__ scales_f16,
    float* __restrict__ tiles_out, float* __restrict__ drift_out,
    uint32_t R, uint32_t C, float rate_mse
) {
    uint32_t n_bc = C >> 7;
    uint32_t n_br = R >> 7;
    uint32_t total_tiles = n_br * n_bc * 64u;
    uint32_t tgid = blockIdx.x;
    if (tgid >= total_tiles) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;

    uint32_t blk_idx = tgid >> 6;
    uint32_t t_in_blk = tgid & 63u;
    uint32_t br = blk_idx / n_bc;
    uint32_t bc = blk_idx - br * n_bc;
    uint32_t tc8 = t_in_blk >> 3;
    uint32_t tr8 = t_in_blk & 7u;

    uint32_t p = tid;
    uint32_t l = p >> 3;
    uint32_t j = p & 7u;
    uint32_t out_r = (l >> 2) + 8u * (j >> 2);
    uint32_t in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);

    uint32_t gr = br * 128u + tr8 * 16u + out_r;
    uint32_t gc = bc * 128u + tc8 * 16u + in_c;
    float sc = __half2float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    float xv = W_rot[(uint64_t)gr * C + gc] * inv_sc;
    tiles_out[(uint64_t)tgid * 256ull + p] = xv;

    float sg_e = tfq5_det_warp_sum(xv * xv);
    __shared__ float sm_e[8];
    if (lane == 0u) sm_e[warp] = sg_e;
    __syncthreads();
    if (tid == 0u) {
        float tot = ((sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]))
                  + ((sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]));
        drift_out[tgid] = (tot * (1.0f / 256.0f)) * rate_mse;
    }
}

__device__ __forceinline__ float cb_tfq5(uint32_t s, const __half* __restrict__ lut2048) {
    return __half2float(TFQ5_LDG(&lut2048[(s * 0x61C88647u) >> 21]));
}

__device__ __forceinline__ uint32_t dev_reduce_argmin(
    float v, uint32_t s, float* dc, uint32_t* ds, uint32_t warp, uint32_t lane, uint32_t n_warps
) {
    float mv = v;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = TFQ5_SHFL_XOR(mv, d);
        mv = (ov < mv) ? ov : mv;
    }
    uint32_t ms = (v == mv) ? s : 0xFFFFFFFFu;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        uint32_t os = TFQ5_SHFL_XOR(ms, d);
        ms = (os < ms) ? os : ms;
    }
    if (lane == 0u) { dc[warp] = mv; ds[warp] = ms; }
    __threadfence_block();
    __syncthreads();
    float gv = (lane < n_warps) ? dc[lane] : 1e38f;
    uint32_t gs = (lane < n_warps) ? ds[lane] : 0xFFFFFFFFu;
    float gmv = gv;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = TFQ5_SHFL_XOR(gmv, d);
        gmv = (ov < gmv) ? ov : gmv;
    }
    uint32_t gms = (gv == gmv) ? gs : 0xFFFFFFFFu;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        uint32_t os = TFQ5_SHFL_XOR(gms, d);
        gms = (os < gms) ? os : gms;
    }
    return gms;
}

__device__ __forceinline__ void finalize_tile_pack(
    const uint8_t (&syms)[256],
    const float* __restrict__ x,
    const __half* __restrict__ lut2048,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    uint32_t tgid,
    uint32_t ke,
    uint32_t ko,
    uint32_t rate_x2,
    uint32_t write_q
) {
    const uint32_t nw = 4u * rate_x2;
    uint32_t* wo = words_out + (uint64_t)tgid * nw;
    for (uint32_t w = 0u; w < nw; ++w) wo[w] = 0u;

    uint32_t st = 0x5A5Au;
    uint32_t bit_pos = 0u;
    float s_xx = 0.0f, s_xq = 0.0f, s_qq = 0.0f;
    float* qo = write_q ? (q_out + (uint64_t)tgid * 256ull) : nullptr;

    for (uint32_t p = 0u; p < 256u; ++p) {
        uint32_t kp = (p & 1u) ? ko : ke;
        uint32_t sym = (uint32_t)syms[p] & ((1u << kp) - 1u);
        st = ((st << kp) | sym) & 0xFFFFu;
        float qv = cb_tfq5(st, lut2048);
        if (write_q) qo[p] = qv;
        float xv = x[p];
        s_xx = s_xx + xv * xv;
        s_xq = s_xq + xv * qv;
        s_qq = s_qq + qv * qv;

        for (int b = (int)kp - 1; b >= 0; --b) {
            if ((sym >> (uint32_t)b) & 1u) {
                uint32_t w = bit_pos >> 5;
                uint32_t off = 31u - (bit_pos & 31u);
                wo[w] |= (1u << off);
            }
            ++bit_pos;
        }
    }
    stats_out[(uint64_t)tgid * 3ull + 0ull] = s_xx;
    stats_out[(uint64_t)tgid * 3ull + 1ull] = s_xq;
    stats_out[(uint64_t)tgid * 3ull + 2ull] = s_qq;
}

__device__ __forceinline__ void tfq5_viterbi_exact_core(
    __half* M0,
    __half* M1,
    float* s_cost, // optional LDS cost table [2048] (precomputed wp*(xp-lut[i])^2 per step; nullptr -> compute inline)
    const float* __restrict__ tiles_in,
    const float* __restrict__ h_weights,
    const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048,
    uint8_t* __restrict__ bp_buf,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    float* __restrict__ red_c,
    uint32_t* __restrict__ red_s,
    uint32_t tgid,
    uint32_t ke,
    uint32_t ko,
    uint32_t rate_x2,
    uint32_t use_hweight,
    uint32_t write_q,
    uint32_t bp_stride
) {
    const uint32_t tid = threadIdx.x, nthreads = blockDim.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u, n_warps = nthreads >> 5;
    const uint64_t bps = (uint64_t)bp_stride;
    const float drift = drift_in[tgid];
    const __half INF_H = __ushort_as_half((unsigned short)0x7C00u);

    static constexpr uint32_t K_MUL1 = 0x61C88647u;
    static constexpr uint32_t K_MUL2 = 0xC3910C8Eu; // 2 * K_MUL1 mod 2^32
    static constexpr uint32_t K_MUL3 = 0x255992D5u; // 3 * K_MUL1 mod 2^32

    // Cache this thread's slice of lut2048 in registers (2 floats @ 1024 threads, 4 @ 512, 8 @ 256)
    float r_lut[8];
    if (s_cost != nullptr) {
        uint32_t ri = 0u;
        for (uint32_t i = tid; i < 2048u; i += nthreads) {
            r_lut[ri++] = __half2float(TFQ5_LDG(&lut2048[i]));
        }
    }

    const float* x = tiles_in + (uint64_t)tgid * 256ull;
    const float* hw = use_hweight ? (h_weights + (uint64_t)tgid * 256ull) : nullptr;
    uint8_t* bp_base = bp_buf + (uint64_t)tgid * (255ull * bps);
    float* dc = red_c + (uint64_t)tgid * 32ull;
    uint32_t* ds = red_s + (uint64_t)tgid * 32ull;

    const uint32_t r0 = 0x5A5Au & ((1u << (16u - ke)) - 1u);
    const uint32_t R0 = 65536u >> ke;
    for (uint32_t r = tid; r < R0; r += nthreads) M0[r] = (r == r0) ? __ushort_as_half((unsigned short)0u) : INF_H;
    __syncthreads();

    bool flip = false;
    for (uint32_t p = 0u; p < 255u; ++p) {
        const uint32_t kp = (p & 1u) ? ko : ke;
        const uint32_t kn = (p & 1u) ? ke : ko;
        const uint32_t Rn = 65536u >> kn, mn = 1u << kn, sh = 16u - kn;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        __half* src = flip ? M1 : M0;
        __half* dst = flip ? M0 : M1;
        uint8_t* bpp = bp_base + (uint64_t)p * bps;

        if (s_cost != nullptr) {
            uint32_t ri = 0u;
            for (uint32_t i = tid; i < 2048u; i += nthreads) {
                const float d = xp - r_lut[ri++];
                s_cost[i] = wp * (d * d);
            }
            __syncthreads();
        }

        if (kp >= 2u) {
            // 4-way rn-unrolled src reuse + additive Weyl hash (zero u32 mul in inner loop!)
            // + precomputed LDS s_cost + branchless + coalesced half4/uchar4 (100% SHA-256 bit-identical!)
            const uint32_t Rn4 = Rn >> 2u;
            const uint32_t u_sh = sh - kp;
            const uint32_t h_step_u = K_MUL1 << sh;
            if (s_cost != nullptr) {
                for (uint32_t k = tid; k < Rn4; k += nthreads) {
                    const uint32_t rn0 = k << 2u;
                    const uint32_t r_hi = rn0 >> kp;
                    uint32_t hb = rn0 * K_MUL1;
                    float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
                    uint8_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                    for (uint32_t u = 0u; u < mn; ++u) {
                        const float prev = __half2float(src[(u << u_sh) | r_hi]);
                        const float c0 = prev + s_cost[hb >> 21];
                        const float c1 = prev + s_cost[(hb + K_MUL1) >> 21];
                        const float c2 = prev + s_cost[(hb + K_MUL2) >> 21];
                        const float c3 = prev + s_cost[(hb + K_MUL3) >> 21];
                        if (c0 < b0) { b0 = c0; u0 = (uint8_t)u; }
                        if (c1 < b1) { b1 = c1; u1 = (uint8_t)u; }
                        if (c2 < b2) { b2 = c2; u2 = (uint8_t)u; }
                        if (c3 < b3) { b3 = c3; u3 = (uint8_t)u; }
                        hb += h_step_u;
                    }
                    const __half h0 = (b0 < 1e30f) ? __float2half_rn(fminf(fmaxf(b0 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h1 = (b1 < 1e30f) ? __float2half_rn(fminf(fmaxf(b1 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h2 = (b2 < 1e30f) ? __float2half_rn(fminf(fmaxf(b2 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h3 = (b3 < 1e30f) ? __float2half_rn(fminf(fmaxf(b3 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const uint32_t p01 = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
                    const uint32_t p23 = (uint32_t)__half_as_ushort(h2) | ((uint32_t)__half_as_ushort(h3) << 16);
                    *reinterpret_cast<uint2*>(dst + rn0) = make_uint2(p01, p23);
                    *reinterpret_cast<uchar4*>(bpp + rn0) = make_uchar4(u0, u1, u2, u3);
                }
            } else {
                for (uint32_t k = tid; k < Rn4; k += nthreads) {
                    const uint32_t rn0 = k << 2u;
                    const uint32_t r_hi = rn0 >> kp;
                    uint32_t hb = rn0 * K_MUL1;
                    float b0 = 1e38f, b1 = 1e38f, b2 = 1e38f, b3 = 1e38f;
                    uint8_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                    for (uint32_t u = 0u; u < mn; ++u) {
                        const float prev = __half2float(src[(u << u_sh) | r_hi]);
                        const float d0 = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                        const float d1 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL1) >> 21]));
                        const float d2 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL2) >> 21]));
                        const float d3 = xp - __half2float(TFQ5_LDG(&lut2048[(hb + K_MUL3) >> 21]));
                        const float c0 = prev + wp * (d0 * d0);
                        const float c1 = prev + wp * (d1 * d1);
                        const float c2 = prev + wp * (d2 * d2);
                        const float c3 = prev + wp * (d3 * d3);
                        if (c0 < b0) { b0 = c0; u0 = (uint8_t)u; }
                        if (c1 < b1) { b1 = c1; u1 = (uint8_t)u; }
                        if (c2 < b2) { b2 = c2; u2 = (uint8_t)u; }
                        if (c3 < b3) { b3 = c3; u3 = (uint8_t)u; }
                        hb += h_step_u;
                    }
                    const __half h0 = (b0 < 1e30f) ? __float2half_rn(fminf(fmaxf(b0 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h1 = (b1 < 1e30f) ? __float2half_rn(fminf(fmaxf(b1 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h2 = (b2 < 1e30f) ? __float2half_rn(fminf(fmaxf(b2 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const __half h3 = (b3 < 1e30f) ? __float2half_rn(fminf(fmaxf(b3 - drift, -60000.0f), 60000.0f)) : INF_H;
                    const uint32_t p01 = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
                    const uint32_t p23 = (uint32_t)__half_as_ushort(h2) | ((uint32_t)__half_as_ushort(h3) << 16);
                    *reinterpret_cast<uint2*>(dst + rn0) = make_uint2(p01, p23);
                    *reinterpret_cast<uchar4*>(bpp + rn0) = make_uchar4(u0, u1, u2, u3);
                }
            }
        } else {
            const uint32_t h_step_u = K_MUL1 << sh;
            for (uint32_t rn = tid; rn < Rn; rn += nthreads) {
                uint32_t hb = rn * K_MUL1;
                float best = 1e38f;
                uint8_t best_u = 0u;
                for (uint32_t u = 0u; u < mn; ++u) {
                    uint32_t s = (u << sh) | rn;
                    float prev = __half2float(src[s >> kp]);
                    if (prev > 65504.0f) { hb += h_step_u; continue; }
                    float c;
                    if (s_cost != nullptr) {
                        c = prev + s_cost[hb >> 21];
                    } else {
                        float d = xp - __half2float(TFQ5_LDG(&lut2048[hb >> 21]));
                        c = prev + wp * (d * d);
                    }
                    if (c < best) { best = c; best_u = (uint8_t)u; }
                    hb += h_step_u;
                }
                dst[rn] = (best < 1e30f) ? __float2half_rn(fminf(fmaxf(best - drift, -60000.0f), 60000.0f)) : INF_H;
                bpp[rn] = best_u;
            }
        }
        __syncthreads();
        flip = !flip;
    }

    __half* src_last = flip ? M1 : M0;
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    if (s_cost != nullptr) {
        uint32_t ri = 0u;
        for (uint32_t i = tid; i < 2048u; i += nthreads) {
            const float d = xp - r_lut[ri++];
            s_cost[i] = wp * (d * d);
        }
        __syncthreads();
    }
    float lb = 1e38f; uint32_t ls = 0xFFFFFFFFu;
    for (uint32_t s = tid; s < 65536u; s += nthreads) {
        float prev = __half2float(src_last[s >> ko]);
        float c;
        if (s_cost != nullptr) {
            c = prev + s_cost[(s * K_MUL1) >> 21];
        } else {
            float d = xp - cb_tfq5(s, lut2048);
            c = prev + wp * (d * d);
        }
        if (c < lb) { lb = c; ls = s; }
    }
    uint32_t best_s = dev_reduce_argmin(lb, ls, dc, ds, warp, lane, n_warps);

    if (tid == 0u) {
        uint8_t syms[256];
        uint32_t st = best_s;
        for (int p = 255; p >= 0; --p) {
            uint32_t kp = (p & 1u) ? ko : ke;
            syms[p] = (uint8_t)(st & ((1u << kp) - 1u));
            if (p > 0) {
                uint32_t r_prev = st >> kp;
                uint32_t u = (uint32_t)bp_base[(uint64_t)(p - 1) * bps + r_prev];
                st = (u << (16u - kp)) | r_prev;
            }
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, rate_x2, write_q);
    }
}

template <uint32_t SMEM_N>
__global__ void tfq5_viterbi_exact_smem_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    uint32_t num_tiles, uint32_t ke, uint32_t ko, uint32_t rate_x2, uint32_t use_hweight, uint32_t write_q, uint32_t bp_stride
) {
    if (blockIdx.x >= num_tiles) return;
    __shared__ __half s_M0[SMEM_N];
    __shared__ __half s_M1[SMEM_N];
    __shared__ float  s_cost[2048];
    tfq5_viterbi_exact_core(s_M0, s_M1, s_cost, tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
                            q_out, stats_out, red_c, red_s, blockIdx.x, ke, ko, rate_x2, use_hweight, write_q, bp_stride);
}

__global__ void tfq5_viterbi_exact_dyn_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    uint32_t num_tiles, uint32_t ke, uint32_t ko, uint32_t rate_x2, uint32_t use_hweight, uint32_t write_q, uint32_t bp_stride
) {
    if (blockIdx.x >= num_tiles) return;
    extern __shared__ __half dyn_M[];
    tfq5_viterbi_exact_core(dyn_M, dyn_M + bp_stride, nullptr, tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
                            q_out, stats_out, red_c, red_s, blockIdx.x, ke, ko, rate_x2, use_hweight, write_q, bp_stride);
}

__global__ void tfq5_viterbi_exact_dev_k(
    const float* __restrict__ tiles_in, const float* __restrict__ h_weights, const float* __restrict__ drift_in,
    const __half* __restrict__ lut2048, uint8_t* __restrict__ bp_buf, uint32_t* __restrict__ words_out,
    float* __restrict__ q_out, float* __restrict__ stats_out, float* __restrict__ red_c, uint32_t* __restrict__ red_s,
    __half* __restrict__ cost_scratch,
    uint32_t num_tiles, uint32_t ke, uint32_t ko, uint32_t rate_x2, uint32_t use_hweight, uint32_t write_q, uint32_t bp_stride
) {
    if (blockIdx.x >= num_tiles) return;
    __shared__ float s_cost[2048];
    __half* M0 = cost_scratch + (uint64_t)blockIdx.x * (2ull * (uint64_t)bp_stride);
    tfq5_viterbi_exact_core(M0, M0 + bp_stride, s_cost, tiles_in, h_weights, drift_in, lut2048, bp_buf, words_out,
                            q_out, stats_out, red_c, red_s, blockIdx.x, ke, ko, rate_x2, use_hweight, write_q, bp_stride);
}

__global__ void tfq5_viterbi_beam1024_k(
    const float* __restrict__ tiles_in,
    const float* __restrict__ h_weights,
    const __half* __restrict__ lut2048,
    uint16_t* __restrict__ bp_beam,
    uint32_t* __restrict__ words_out,
    float* __restrict__ q_out,
    float* __restrict__ stats_out,
    uint32_t num_tiles,
    uint32_t ke,
    uint32_t ko,
    uint32_t rate_x2,
    uint32_t use_hweight,
    uint32_t write_q
) {
    const uint32_t tgid = blockIdx.x;
    if (tgid >= num_tiles) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float    cand_cost[2048];
    __shared__ uint32_t cand_meta[2048];
    __shared__ uint16_t beam_st[1024];
    __shared__ float    beam_cost[1024];

    const float* x = tiles_in + (uint64_t)tgid * 256ull;
    const float* hw = use_hweight ? (h_weights + (uint64_t)tgid * 256ull) : nullptr;
    uint16_t* bp_tile = bp_beam + (uint64_t)tgid * (256ull * 1024ull);

    if (tid == 0u) {
        beam_st[0] = 0x5A5Au;
        beam_cost[0] = 0.0f;
    }
    __syncthreads();

    uint32_t B_cur = 1u;
    for (uint32_t p = 0u; p < 256u; ++p) {
        const uint32_t kp = (p & 1u) ? ko : ke;
        const uint32_t m = 1u << kp;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        const float base_cost = beam_cost[0];
        uint32_t n_cand;

        if (B_cur * m <= 2048u) {
            n_cand = B_cur * m;
            for (uint32_t idx = tid; idx < n_cand; idx += 256u) {
                uint32_t b = idx >> kp;
                uint32_t sym = idx & (m - 1u);
                uint32_t s_next = (((uint32_t)beam_st[b] << kp) | sym) & 0xFFFFu;
                float d = xp - cb_tfq5(s_next, lut2048);
                float c = (beam_cost[b] - base_cost) + wp * (d * d);
                cand_cost[idx] = c;
                cand_meta[idx] = (s_next << 16) | (b << 5) | sym;
            }
        } else {
            n_cand = B_cur * 2u;
            for (uint32_t b = tid; b < B_cur; b += 256u) {
                uint32_t pst = (uint32_t)beam_st[b];
                float pc = beam_cost[b] - base_cost;
                float c0 = 1e38f, c1 = 1e38f;
                uint32_t m0 = 0xFFFFFFFFu, m1 = 0xFFFFFFFFu;
                for (uint32_t sym = 0u; sym < m; ++sym) {
                    uint32_t s_next = ((pst << kp) | sym) & 0xFFFFu;
                    float d = xp - cb_tfq5(s_next, lut2048);
                    float c = pc + wp * (d * d);
                    uint32_t meta = (s_next << 16) | (b << 5) | sym;
                    if (c < c0 || (c == c0 && meta < m0)) {
                        c1 = c0; m1 = m0;
                        c0 = c;  m0 = meta;
                    } else if (c < c1 || (c == c1 && meta < m1)) {
                        c1 = c;  m1 = meta;
                    }
                }
                cand_cost[2u * b + 0u] = c0; cand_meta[2u * b + 0u] = m0;
                cand_cost[2u * b + 1u] = c1; cand_meta[2u * b + 1u] = m1;
            }
        }
        for (uint32_t idx = n_cand + tid; idx < 2048u; idx += 256u) {
            cand_cost[idx] = 1e38f;
            cand_meta[idx] = 0xFFFFFFFFu;
        }
        __syncthreads();

        for (uint32_t k = 2u; k <= 2048u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
                    uint32_t lo = idx & (j - 1u);
                    uint32_t i = ((idx - lo) << 1) | lo;
                    uint32_t ixj = i | j;
                    bool asc = ((i & k) == 0u);
                    float ci = cand_cost[i], cj = cand_cost[ixj];
                    uint32_t mi = cand_meta[i], mj = cand_meta[ixj];
                    bool i_lt_j = (ci < cj) || (ci == cj && mi < mj);
                    if (asc ? !i_lt_j : i_lt_j) {
                        cand_cost[i] = cj; cand_meta[i] = mj;
                        cand_cost[ixj] = ci; cand_meta[ixj] = mi;
                    }
                }
                __syncthreads();
            }
        }

        uint32_t B_next = (n_cand < 1024u) ? n_cand : 1024u;
        uint16_t* bpp = bp_tile + (uint64_t)p * 1024ull;
        for (uint32_t b = tid; b < B_next; b += 256u) {
            uint32_t meta = cand_meta[b];
            beam_st[b] = (uint16_t)(meta >> 16);
            beam_cost[b] = cand_cost[b];
            bpp[b] = (uint16_t)(meta & 0x7FFFu);
        }
        B_cur = B_next;
        __syncthreads();
    }

    if (tid == 0u) {
        uint8_t syms[256];
        uint32_t b = 0u;
        for (int p = 255; p >= 0; --p) {
            uint32_t rec = (uint32_t)bp_tile[(uint64_t)p * 1024ull + b];
            syms[p] = (uint8_t)(rec & 31u);
            b = rec >> 5;
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, rate_x2, write_q);
    }
}
