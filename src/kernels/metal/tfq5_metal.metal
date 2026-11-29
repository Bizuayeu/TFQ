#include <metal_stdlib>
using namespace metal;

#define TF_UNROLL _Pragma("clang loop unroll(full)")

// ============================================================================
// Standalone Apple Silicon Metal TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle Trellis)
// Inference & Prefill Kernel Library (v4.1 — Uniform + Mixed-Rowblk)
//
// Features:
//   - lut_fp16[2048] (4 KiB) in constant address space (zero TG memory cost!)
//   - All 8 rates: rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10} (1.5..5.0 bpw)
//   - Per-128-row-block mixed widths (FLAG_PER_ROWBLK_RATE):
//       tfq5_decode_mixed & tfq5_prefill_mixed (zero warp divergence!)
//   - Fused optional su[K] in input FWHT-128 & sv[N] in output FWHT-128
//   - Split-K Decode (rows=1..8) saturating all 40 M5 Max / 80 M5 Ultra cores
//     even on short-R projections like down_proj (fuses epilogue when ksplit==1)
//   - BM=64, BN=128 simdgroup_matrix Prefill (20 KiB TG, 2x reuse vs BM=32!)
// ============================================================================
struct MetalTfq5Params {
    uint rows;
    uint n;
    uint k;
    uint ldx;
    uint ldo;
    uint ksplit;
    uint has_su;
    uint has_sv;
    uint row_off;
    uint k_off;
};

union Tfq5PrefillSmBuf {
    half  a[64 * 128];
    float out[32 * 128];
};

union Tfq5PrefillSmB {
    half  h[16 * 16];
    float f[8 * 16];
};

inline void tfq5_fwht128_simd4(thread float4& v, ushort lane) {
    TF_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

// 1. Input FWHT-128 fused with optional su[K] -> saturated FP16 X_rot[rows, K]
kernel void tfq5_fwht_x(
    const device half* X         [[buffer(0)]],
    const device half* su        [[buffer(1)]],
    device half* X_rot           [[buffer(2)]],
    constant MetalTfq5Params& P  [[buffer(3)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint row = gid.y, c0 = gid.x * 128u;
    if (row >= P.rows || c0 >= P.k) return;
    const device half* src = X + ulong(row) * P.ldx + c0;
    float4 v = float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
    if (P.has_su != 0u) {
        uint cs = P.k_off + c0;
        v.x *= float(su[cs + lane +  0u]);
        v.y *= float(su[cs + lane + 32u]);
        v.z *= float(su[cs + lane + 64u]);
        v.w *= float(su[cs + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device half* dst = X_rot + ulong(row) * P.k + c0;
    dst[lane +  0u] = half(clamp(v.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(v.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(v.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(v.w, -65504.0f, 65504.0f));
}

// 2. Split-K partial reduction + inverse FWHT-128 fused with optional sv[N]
kernel void tfq5_fwht_y(
    const device float* YR       [[buffer(0)]],
    const device half* sv        [[buffer(1)]],
    device float* OUT            [[buffer(2)]],
    constant MetalTfq5Params& P  [[buffer(3)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u, row = gid.y;
    if (row >= P.rows || r0 >= P.n) return;
    ulong plane = ulong(P.rows) * P.n;
    ulong off = ulong(row) * P.n + r0;
    float4 v = float4(0.0f);
    for (uint kp = 0u; kp < P.ksplit; ++kp) {
        const device float* p = YR + ulong(kp) * plane + off;
        v.x += p[lane +  0u];
        v.y += p[lane + 32u];
        v.z += p[lane + 64u];
        v.w += p[lane + 96u];
    }
    tfq5_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        uint rs = P.row_off + r0;
        v.x *= float(sv[rs + lane +  0u]);
        v.y *= float(sv[rs + lane + 32u]);
        v.z *= float(sv[rs + lane + 64u]);
        v.w *= float(sv[rs + lane + 96u]);
    }
    ulong base = ulong(row) * P.ldo + r0;
    OUT[base + lane +  0u] = v.x;
    OUT[base + lane + 32u] = v.y;
    OUT[base + lane + 64u] = v.z;
    OUT[base + lane + 96u] = v.w;
}

// Exact branchless 8-weight-per-lane decoder matching reference/tfq5_trellis.py
template <uint RATE_X2>
inline void tfq5_decode_lane8(
    const device uint* w, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    ulong hi = (ulong(t0) << 32) | ulong(t1);
    ulong bits = (hi << off) | ((ulong(t2) << off) >> 32);
    TF_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

// ============================================================================
// 3. Split-K Decode Core (shared by uniform tfq5_decode_sk_r* & tfq5_decode_mixed)
//    `W_rb` points directly to the first word of row-block `rb`.
// ============================================================================
template <uint RATE_X2>
inline void tfq5_decode_sk_body(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device half* X_rot,
    device float* OUT,
    const device half* sv,
    constant MetalTfq5Params& P,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    uint rb, uint kp, uint m0, uint nb,
    ushort tid, ushort sg, ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint n_bc = P.k >> 7;
    uint chunk = (n_bc + P.ksplit - 1u) / P.ksplit;
    uint bc0 = kp * chunk;
    uint bc1 = min(n_bc, bc0 + chunk);

    uint g = uint(lane) >> 2;        // 0..7 -> out_r % 8
    uint t = (uint(lane) & 3u) << 1; // 0, 2, 4, 6 -> in_c pair

    if (nb == 1u) {
        float acc_lo = 0.0f, acc_hi = 0.0f;
        for (uint bc = bc0; bc < bc1; ++bc) {
            if (tid < 32u) {
                *reinterpret_cast<threadgroup half4*>(sm_x + uint(tid) * 4u) =
                    *reinterpret_cast<const device half4*>(X_rot + ulong(m0) * P.k + bc * 128u + uint(tid) * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong blk_w = ulong(bc) * (64ul * TW);
            float blk_lo = 0.0f, blk_hi = 0.0f;
            TF_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
                half wv[8];
                tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
                const threadgroup half* xp = sm_x + tc8 * 16u + t;
                float x0 = float(xp[0]), x1 = float(xp[1]);
                float x2 = float(xp[8]), x3 = float(xp[9]);
                blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
                blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
            }
            float fsc = float(sc_row[bc]);
            acc_lo = fma(blk_lo, fsc, acc_lo);
            acc_hi = fma(blk_hi, fsc, acc_hi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc_lo += simd_shuffle_xor(acc_lo, 1);
        acc_lo += simd_shuffle_xor(acc_lo, 2);
        acc_hi += simd_shuffle_xor(acc_hi, 1);
        acc_hi += simd_shuffle_xor(acc_hi, 2);
        if ((lane & 3u) == 0u) {
            if (P.ksplit == 1u) {
                sm_out[uint(sg) * 16u + g]      = acc_lo;
                sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
            } else {
                ulong base = (ulong(kp) * P.rows + m0) * P.n + rb * 128u + uint(sg) * 16u + g;
                OUT[base]      = acc_lo;
                OUT[base + 8u] = acc_hi;
            }
        }
    } else {
        for (uint m_base = 0u; m_base < nb; m_base += 4u) {
            uint rem = min(4u, nb - m_base);
            float alo0 = 0.0f, ahi0 = 0.0f;
            float alo1 = 0.0f, ahi1 = 0.0f;
            float alo2 = 0.0f, ahi2 = 0.0f;
            float alo3 = 0.0f, ahi3 = 0.0f;
            for (uint bc = bc0; bc < bc1; ++bc) {
                uint n_h4 = rem * 32u;
                if (uint(tid) < n_h4) {
                    uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
                    *reinterpret_cast<threadgroup half4*>(sm_x + rl * 128u + cl) =
                        *reinterpret_cast<const device half4*>(X_rot + ulong(m0 + m_base + rl) * P.k + bc * 128u + cl);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ulong blk_w = ulong(bc) * (64ul * TW);
                float blo0 = 0.0f, bhi0 = 0.0f;
                float blo1 = 0.0f, bhi1 = 0.0f;
                float blo2 = 0.0f, bhi2 = 0.0f;
                float blo3 = 0.0f, bhi3 = 0.0f;
                TF_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                    const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
                    half wv[8];
                    tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
                    float w0 = float(wv[0]), w1 = float(wv[1]), w2 = float(wv[2]), w3 = float(wv[3]);
                    float w4 = float(wv[4]), w5 = float(wv[5]), w6 = float(wv[6]), w7 = float(wv[7]);
                    {
                        const threadgroup half* xp = sm_x + 0u * 128u + tc8 * 16u + t;
                        float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                        blo0 = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blo0))));
                        bhi0 = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, bhi0))));
                    }
                    if (rem > 1u) {
                        const threadgroup half* xp = sm_x + 1u * 128u + tc8 * 16u + t;
                        float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                        blo1 = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blo1))));
                        bhi1 = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, bhi1))));
                    }
                    if (rem > 2u) {
                        const threadgroup half* xp = sm_x + 2u * 128u + tc8 * 16u + t;
                        float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                        blo2 = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blo2))));
                        bhi2 = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, bhi2))));
                    }
                    if (rem > 3u) {
                        const threadgroup half* xp = sm_x + 3u * 128u + tc8 * 16u + t;
                        float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[8]), x3 = float(xp[9]);
                        blo3 = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blo3))));
                        bhi3 = fma(w4, x0, fma(w5, x1, fma(w6, x2, fma(w7, x3, bhi3))));
                    }
                }
                float fsc = float(sc_row[bc]);
                alo0 = fma(blo0, fsc, alo0); ahi0 = fma(bhi0, fsc, ahi0);
                if (rem > 1u) { alo1 = fma(blo1, fsc, alo1); ahi1 = fma(bhi1, fsc, ahi1); }
                if (rem > 2u) { alo2 = fma(blo2, fsc, alo2); ahi2 = fma(bhi2, fsc, ahi2); }
                if (rem > 3u) { alo3 = fma(blo3, fsc, alo3); ahi3 = fma(bhi3, fsc, ahi3); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            auto store_row = [&](uint r_off, float vlo, float vhi) {
                vlo += simd_shuffle_xor(vlo, 1); vlo += simd_shuffle_xor(vlo, 2);
                vhi += simd_shuffle_xor(vhi, 1); vhi += simd_shuffle_xor(vhi, 2);
                if ((lane & 3u) == 0u) {
                    if (P.ksplit == 1u) {
                        sm_out[(m_base + r_off) * 128u + uint(sg) * 16u + g]      = vlo;
                        sm_out[(m_base + r_off) * 128u + uint(sg) * 16u + g + 8u] = vhi;
                    } else {
                        ulong base = (ulong(kp) * P.rows + m0 + m_base + r_off) * P.n + rb * 128u + uint(sg) * 16u + g;
                        OUT[base]      = vlo;
                        OUT[base + 8u] = vhi;
                    }
                }
            };
            store_row(0u, alo0, ahi0);
            if (rem > 1u) store_row(1u, alo1, ahi1);
            if (rem > 2u) store_row(2u, alo2, ahi2);
            if (rem > 3u) store_row(3u, alo3, ahi3);
        }
    }

    if (P.ksplit == 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r0 = rb * 128u;
        uint rs = P.row_off + r0;
        if (uint(sg) < nb) {
            const threadgroup float* ys = sm_out + uint(sg) * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                v.x *= float(sv[rs + lane +  0u]);
                v.y *= float(sv[rs + lane + 32u]);
                v.z *= float(sv[rs + lane + 64u]);
                v.w *= float(sv[rs + lane + 96u]);
            }
            ulong base = ulong(m0 + uint(sg)) * P.ldo + r0;
            OUT[base + lane +  0u] = v.x;
            OUT[base + lane + 32u] = v.y;
            OUT[base + lane + 64u] = v.z;
            OUT[base + lane + 96u] = v.w;
        }
    }
}

template <uint RATE_X2>
kernel void tfq5_decode_sk_impl(
    const device uint* W         [[buffer(0)]],
    const device half* scales    [[buffer(1)]],
    constant half* lut_fp16      [[buffer(2)]],
    const device half* X_rot     [[buffer(3)]],
    device float* OUT            [[buffer(4)]],
    const device half* sv        [[buffer(5)]],
    constant MetalTfq5Params& P  [[buffer(6)]],
    uint3 gid                    [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint TW = 4u * RATE_X2;
    uint rb = gid.x, kp = gid.y, m0 = gid.z * 8u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(8u, P.rows - m0);
    uint n_bc = P.k >> 7;
    threadgroup half  sm_x[8 * 128];
    threadgroup float sm_out[8 * 128];
    const device uint* W_rb = W + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(rb) * n_bc;
    tfq5_decode_sk_body<RATE_X2>(W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane);
}

// Per-128-row-block mixed-rate Split-K Decode (FLAG_PER_ROWBLK_RATE)
// Each TG reads rowblk_rates[rb] & rowblk_word_offs[rb] once -> zero warp divergence!
kernel void tfq5_decode_mixed(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    constant half* lut_fp16           [[buffer(2)]],
    const device half* X_rot          [[buffer(3)]],
    device float* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rowblk_rates  [[buffer(6)]],
    const device ulong* rowblk_woffs  [[buffer(7)]],
    constant MetalTfq5Params& P       [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, kp = gid.y, m0 = gid.z * 8u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(8u, P.rows - m0);
    uint n_bc = P.k >> 7;
    threadgroup half  sm_x[8 * 128];
    threadgroup float sm_out[8 * 128];
    const device uint* W_rb = W + rowblk_woffs[rb];
    const device half* sc_row = scales + ulong(rb) * n_bc;
    uint r2 = uint(rowblk_rates[rb]);
    switch (r2) {
        case 3u:  tfq5_decode_sk_body<3u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 4u:  tfq5_decode_sk_body<4u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 5u:  tfq5_decode_sk_body<5u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 6u:  tfq5_decode_sk_body<6u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 7u:  tfq5_decode_sk_body<7u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 8u:  tfq5_decode_sk_body<8u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        case 9u:  tfq5_decode_sk_body<9u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
        default:  tfq5_decode_sk_body<10u>(W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_x, sm_out, rb, kp, m0, nb, tid, sg, lane); break;
    }
}

// ============================================================================
// 4. BM=64, BN=128 simdgroup_matrix Prefill Core + Fused FWHT-128 & sv
//    Shared by uniform tfq5_prefill_r* & tfq5_prefill_mixed.
// ============================================================================
template <uint RATE_X2>
inline void tfq5_prefill_body(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device half* X_rot,
    device float* OUT,
    const device half* sv,
    constant MetalTfq5Params& P,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b,
    uint rb, uint m0, uint nb,
    ushort tid, ushort sg, ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint r0 = rb * 128u;
    uint n_bc = P.k >> 7;

    float4 acc[8];
    TF_UNROLL for (int m = 0; m < 8; ++m) acc[m] = float4(0.0f);

    uint out_r0 = uint(lane) >> 2;
    uint out_r1 = out_r0 + 8u;
    uint k0 = (uint(lane) & 3u) << 1;
    uint r_l = uint(lane) >> 2;
    uint c4  = (uint(lane) & 3u) << 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        for (uint idx = uint(tid); idx < 2048u; idx += 256u) {
            uint rl = idx >> 5, cl = (idx & 31u) << 2;
            half4 v = (rl < nb) ? *reinterpret_cast<const device half4*>(X_rot + ulong(m0 + rl) * P.k + bc * 128u + cl) : half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sm_buf.a + rl * 128u + cl) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 blk_acc[8][2];
        TF_UNROLL for (int m = 0; m < 8; ++m) {
            blk_acc[m][0] = simdgroup_float8x8(0.0f);
            blk_acc[m][1] = simdgroup_float8x8(0.0f);
        }

        ulong blk_w = ulong(bc) * (64ul * TW);
        threadgroup half* sb = sm_b[sg].h;

        TF_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 B00, B01, B10, B11;
            simdgroup_load(B00, sb,                 16u);
            simdgroup_load(B01, sb + 8u,            16u);
            simdgroup_load(B10, sb + 8u * 16u,      16u);
            simdgroup_load(B11, sb + 8u * 16u + 8u, 16u);

            uint kc = tc8 * 16u;
            TF_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m * 8u < nb) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, sm_buf.a + (m * 8u) * 128u + kc,      128u);
                    simdgroup_load(A1, sm_buf.a + (m * 8u) * 128u + kc + 8u, 128u);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A0, B00, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A0, B01, blk_acc[m][1]);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A1, B10, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A1, B11, blk_acc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        float fsc = float(sc_row[bc]);
        threadgroup float* sf = sm_b[sg].f;
        TF_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m * 8u < nb) {
                simdgroup_store(blk_acc[m][0], sf,      16u);
                simdgroup_store(blk_acc[m][1], sf + 8u, 16u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 add = *reinterpret_cast<const threadgroup float4*>(sf + r_l * 16u + c4);
                acc[m] = fma(add, fsc, acc[m]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint rs = P.row_off + r0;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m_base = pass * 32u;
        if (m_base >= nb) break;
        uint pass_rows = min(32u, nb - m_base);
        TF_UNROLL for (uint k = 0u; k < 4u; ++k) {
            uint row_in_pass = k * 8u + r_l;
            if (row_in_pass < pass_rows) {
                *reinterpret_cast<threadgroup float4*>(sm_buf.out + row_in_pass * 128u + uint(sg) * 16u + c4) = acc[pass * 4u + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                v.x *= float(sv[rs + lane +  0u]);
                v.y *= float(sv[rs + lane + 32u]);
                v.z *= float(sv[rs + lane + 64u]);
                v.w *= float(sv[rs + lane + 96u]);
            }
            ulong base = ulong(m0 + m_base + r_p) * P.ldo + r0;
            OUT[base + lane +  0u] = v.x;
            OUT[base + lane + 32u] = v.y;
            OUT[base + lane + 64u] = v.z;
            OUT[base + lane + 96u] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint RATE_X2>
kernel void tfq5_prefill_impl(
    const device uint* W         [[buffer(0)]],
    const device half* scales    [[buffer(1)]],
    constant half* lut_fp16      [[buffer(2)]],
    const device half* X_rot     [[buffer(3)]],
    device float* OUT            [[buffer(4)]],
    const device half* sv        [[buffer(5)]],
    constant MetalTfq5Params& P  [[buffer(6)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    constexpr uint TW = 4u * RATE_X2;
    uint rb = gid.x, m0 = gid.y * 64u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(64u, P.rows - m0);
    uint n_bc = P.k >> 7;
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];
    const device uint* W_rb = W + ulong(rb) * n_bc * (64ul * TW);
    const device half* sc_row = scales + ulong(rb) * n_bc;
    tfq5_prefill_body<RATE_X2>(W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane);
}

// Per-128-row-block mixed-rate Prefill (FLAG_PER_ROWBLK_RATE)
kernel void tfq5_prefill_mixed(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    constant half* lut_fp16           [[buffer(2)]],
    const device half* X_rot          [[buffer(3)]],
    device float* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rowblk_rates  [[buffer(6)]],
    const device ulong* rowblk_woffs  [[buffer(7)]],
    constant MetalTfq5Params& P       [[buffer(8)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 64u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(64u, P.rows - m0);
    uint n_bc = P.k >> 7;
    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];
    const device uint* W_rb = W + rowblk_woffs[rb];
    const device half* sc_row = scales + ulong(rb) * n_bc;
    uint r2 = uint(rowblk_rates[rb]);
    switch (r2) {
        case 3u:  tfq5_prefill_body<3u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 4u:  tfq5_prefill_body<4u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 5u:  tfq5_prefill_body<5u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 6u:  tfq5_prefill_body<6u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 7u:  tfq5_prefill_body<7u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 8u:  tfq5_prefill_body<8u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        case 9u:  tfq5_prefill_body<9u> (W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
        default:  tfq5_prefill_body<10u>(W_rb, sc_row, lut_fp16, X_rot, OUT, sv, P, sm_buf, sm_b, rb, m0, nb, tid, sg, lane); break;
    }
}

template [[host_name("tfq5_decode_sk_r3")]]  [[kernel]] decltype(tfq5_decode_sk_impl<3u>)  tfq5_decode_sk_impl<3u>;
template [[host_name("tfq5_decode_sk_r4")]]  [[kernel]] decltype(tfq5_decode_sk_impl<4u>)  tfq5_decode_sk_impl<4u>;
template [[host_name("tfq5_decode_sk_r5")]]  [[kernel]] decltype(tfq5_decode_sk_impl<5u>)  tfq5_decode_sk_impl<5u>;
template [[host_name("tfq5_decode_sk_r6")]]  [[kernel]] decltype(tfq5_decode_sk_impl<6u>)  tfq5_decode_sk_impl<6u>;
template [[host_name("tfq5_decode_sk_r7")]]  [[kernel]] decltype(tfq5_decode_sk_impl<7u>)  tfq5_decode_sk_impl<7u>;
template [[host_name("tfq5_decode_sk_r8")]]  [[kernel]] decltype(tfq5_decode_sk_impl<8u>)  tfq5_decode_sk_impl<8u>;
template [[host_name("tfq5_decode_sk_r9")]]  [[kernel]] decltype(tfq5_decode_sk_impl<9u>)  tfq5_decode_sk_impl<9u>;
template [[host_name("tfq5_decode_sk_r10")]] [[kernel]] decltype(tfq5_decode_sk_impl<10u>) tfq5_decode_sk_impl<10u>;

template [[host_name("tfq5_prefill_r3")]]  [[kernel]] decltype(tfq5_prefill_impl<3u>)  tfq5_prefill_impl<3u>;
template [[host_name("tfq5_prefill_r4")]]  [[kernel]] decltype(tfq5_prefill_impl<4u>)  tfq5_prefill_impl<4u>;
template [[host_name("tfq5_prefill_r5")]]  [[kernel]] decltype(tfq5_prefill_impl<5u>)  tfq5_prefill_impl<5u>;
template [[host_name("tfq5_prefill_r6")]]  [[kernel]] decltype(tfq5_prefill_impl<6u>)  tfq5_prefill_impl<6u>;
template [[host_name("tfq5_prefill_r7")]]  [[kernel]] decltype(tfq5_prefill_impl<7u>)  tfq5_prefill_impl<7u>;
template [[host_name("tfq5_prefill_r8")]]  [[kernel]] decltype(tfq5_prefill_impl<8u>)  tfq5_prefill_impl<8u>;
template [[host_name("tfq5_prefill_r9")]]  [[kernel]] decltype(tfq5_prefill_impl<9u>)  tfq5_prefill_impl<9u>;
template [[host_name("tfq5_prefill_r10")]] [[kernel]] decltype(tfq5_prefill_impl<10u>) tfq5_prefill_impl<10u>;
