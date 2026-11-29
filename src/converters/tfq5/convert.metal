// ============================================================================
// Apple Silicon Metal TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis)
// Deterministic GPU Converter Kernels
//
// Compiled with -fno-fast-math -fmetal-math-mode=safe
// -fmetal-math-fp32-functions=precise -ffp-contract=off for 100% SHA-256
// cross-platform bit-identity with src/converters/tfq5/convert.cu.
// ============================================================================
#include <metal_stdlib>
using namespace metal;

#ifndef TF_UNROLL
#define TF_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct Tfq5MatParams {
    uint  R;
    uint  C;
    uint  rate_x2;
    float cb_scale;
};

struct Tfq5ScaleParams {
    uint  n_blocks;
    float cb_scale;
};

struct Tfq5ExtractParams {
    uint  R;
    uint  C;
    uint  rate_x2;
    float rate_mse;
};

struct Tfq5VitParams {
    uint num_tiles;
    uint k_even;
    uint k_odd;
    uint rate_x2;
    uint use_hweight;
    uint write_q;
    uint bp_stride;
    uint pad0;
};

static inline float tfq5_exact_fdiv(float a, float b) {
    float y = 1.0f / b;
    float e = fma(-b, y, 1.0f);
    y = fma(y, e, y);
    float q = a * y;
    float r = fma(-b, q, a);
    q = fma(r, y, q);
    float r2 = fma(-b, q, a);
    return fma(r2, y, q);
}

static inline float tfq5_det_simd_sum(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// Orthonormal 128-point Sylvester FWHT (zero hardcoded signs; su/sv handled explicitly).
static inline void fwht128_simd4(thread float4& v, ushort lane) {
    TF_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

kernel void tfq5_row_fwht(
    const device float* W_in  [[buffer(0)]],
    device float* W_tmp       [[buffer(1)]],
    constant Tfq5MatParams& P [[buffer(2)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint r = gid.y, bc = gid.x, c0 = bc * 128u;
    if (r >= P.R || c0 >= P.C) return;
    const device float* row = W_in + ulong(r) * P.C + c0;
    float4 v = float4(row[lane + 0u], row[lane + 32u], row[lane + 64u], row[lane + 96u]);
    fwht128_simd4(v, lane);
    device float* dst = W_tmp + ulong(r) * P.C + c0;
    dst[lane +  0u] = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

kernel void tfq5_col_fwht_ss(
    const device float* W_tmp [[buffer(0)]],
    device float* W_rot       [[buffer(1)]],
    device float* col_ss      [[buffer(2)]],
    constant Tfq5MatParams& P [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    ushort lane               [[thread_index_in_simdgroup]]
) {
    uint c = gid.x, br = gid.y, r0 = br * 128u;
    if (c >= P.C || r0 >= P.R) return;
    float4 v = float4(
        W_tmp[ulong(r0 + lane +  0u) * P.C + c],
        W_tmp[ulong(r0 + lane + 32u) * P.C + c],
        W_tmp[ulong(r0 + lane + 64u) * P.C + c],
        W_tmp[ulong(r0 + lane + 96u) * P.C + c]
    );
    fwht128_simd4(v, lane);
    W_rot[ulong(r0 + lane +  0u) * P.C + c] = v.x;
    W_rot[ulong(r0 + lane + 32u) * P.C + c] = v.y;
    W_rot[ulong(r0 + lane + 64u) * P.C + c] = v.z;
    W_rot[ulong(r0 + lane + 96u) * P.C + c] = v.w;
    float ss = tfq5_det_simd_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    uint bi = br * (P.C >> 7) + (c >> 7);
    if (lane == 0) col_ss[ulong(bi) * 128ul + (c & 127u)] = ss;
}

kernel void tfq5_finalize_scales(
    const device float* col_ss   [[buffer(0)]],
    device half* scales_f16      [[buffer(1)]],
    constant Tfq5ScaleParams& SP [[buffer(2)]],
    uint bi                      [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]]
) {
    if (bi >= SP.n_blocks) return;
    const device float* cs = col_ss + ulong(bi) * 128ul;
    float s = tfq5_det_simd_sum((cs[lane + 0u] + cs[lane + 32u]) + (cs[lane + 64u] + cs[lane + 96u]));
    if (lane == 0) {
        if (s > 0.0f) {
            scales_f16[bi] = half(sqrt(s * (1.0f / 16384.0f) + 1e-12f) * SP.cb_scale);
        } else {
            scales_f16[bi] = half(0.0f);
        }
    }
}

// Extract normalized 16x16 tiles in br-major, bc, tc8-major (8*tc8 + tr8), placement(p) order
// and compute deterministic per-tile drift = mean(x^2) * rate_mse.
kernel void tfq5_extract_tiles(
    const device float* W_rot      [[buffer(0)]],
    const device half* scales_f16  [[buffer(1)]],
    device float* tiles_out        [[buffer(2)]],
    device float* drift_out        [[buffer(3)]],
    constant Tfq5ExtractParams& P  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
    uint n_bc = P.C >> 7;
    uint n_br = P.R >> 7;
    uint total_tiles = n_br * n_bc * 64u;
    if (tgid >= total_tiles) return;

    uint blk_idx = tgid >> 6;
    uint t_in_blk = tgid & 63u;
    uint br = blk_idx / n_bc;
    uint bc = blk_idx - br * n_bc;
    uint tc8 = t_in_blk >> 3;
    uint tr8 = t_in_blk & 7u;

    uint p = uint(tid);
    uint l = p >> 3;
    uint j = p & 7u;
    uint out_r = (l >> 2) + 8u * (j >> 2);
    uint in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);

    uint gr = br * 128u + tr8 * 16u + out_r;
    uint gc = bc * 128u + tc8 * 16u + in_c;
    float sc = float(scales_f16[blk_idx]);
    float inv_sc = (sc > 0.0f) ? tfq5_exact_fdiv(1.0f, sc) : 0.0f;
    float xv = W_rot[ulong(gr) * P.C + gc] * inv_sc;
    tiles_out[ulong(tgid) * 256ul + p] = xv;

    float sg_e = tfq5_det_simd_sum(xv * xv);
    threadgroup float sm_e[8];
    if (lane == 0) sm_e[sg] = sg_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = ((sm_e[0] + sm_e[1]) + (sm_e[2] + sm_e[3]))
                  + ((sm_e[4] + sm_e[5]) + (sm_e[6] + sm_e[7]));
        drift_out[tgid] = (tot * (1.0f / 256.0f)) * P.rate_mse;
    }
}

static inline float cb_tfq5(uint s, constant half* lut2048) {
    return float(lut2048[(s * 0x61C88647u) >> 21]);
}

static inline uint dev_reduce_argmin(float v, uint s, device float* dc, device uint* ds, uint sg, uint lane) {
    float mv = simd_min(v);
    uint ms = simd_min((v == mv) ? s : 0xFFFFFFFFu);
    if (lane == 0) { dc[sg] = mv; ds[sg] = ms; }
    threadgroup_barrier(mem_flags::mem_device);
    float gv = (lane < 8u) ? dc[lane] : 1e38f;
    uint gs = (lane < 8u) ? ds[lane] : 0xFFFFFFFFu;
    float gmv = simd_min(gv);
    return simd_min((gv == gmv) ? gs : 0xFFFFFFFFu);
}

static inline void finalize_tile_pack(
    const thread uchar (&syms)[256],
    const device float* x,
    constant half* lut2048,
    device uint* words_out,
    device float* q_out,
    device float* stats_out,
    uint tgid,
    uint ke,
    uint ko,
    uint rate_x2,
    uint write_q
) {
    const uint nw = 4u * rate_x2;
    device uint* wo = words_out + ulong(tgid) * ulong(nw);
    for (uint w = 0u; w < nw; ++w) wo[w] = 0u;

    uint st = 0x5A5Au;
    uint bit_pos = 0u;
    float s_xx = 0.0f, s_xq = 0.0f, s_qq = 0.0f;
    device float* qo = write_q ? (q_out + ulong(tgid) * 256ul) : nullptr;

    for (uint p = 0u; p < 256u; ++p) {
        uint kp = (p & 1u) ? ko : ke;
        uint sym = uint(syms[p]) & ((1u << kp) - 1u);
        st = ((st << kp) | sym) & 0xFFFFu;
        float qv = cb_tfq5(st, lut2048);
        if (write_q) qo[p] = qv;
        float xv = x[p];
        s_xx = s_xx + xv * xv;
        s_xq = s_xq + xv * qv;
        s_qq = s_qq + qv * qv;

        for (int b = int(kp) - 1; b >= 0; --b) {
            if ((sym >> uint(b)) & 1u) {
                uint w = bit_pos >> 5;
                uint off = 31u - (bit_pos & 31u);
                wo[w] |= (1u << off);
            }
            ++bit_pos;
        }
    }
    stats_out[ulong(tgid) * 3ul + 0ul] = s_xx;
    stats_out[ulong(tgid) * 3ul + 1ul] = s_xq;
    stats_out[ulong(tgid) * 3ul + 2ul] = s_qq;
}

// 1) Exact 65,536-state Viterbi (TG-resident 16 KiB: rate_x2 >= 8 -> 4.0, 4.5, 5.0 bpw)
kernel void tfq5_viterbi_exact_tg4k(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant half* lut2048         [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    const uint ke = P.k_even, ko = P.k_odd;
    const ulong bps = ulong(P.bp_stride);
    const float drift = drift_in[tgid];
    const half INF_H = as_type<half>(ushort(0x7C00u));

    threadgroup half M0[4096];
    threadgroup half M1[4096];

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device uchar* bp_base = bp_buf + ulong(tgid) * (255ul * bps);
    device float* dc = red_c + ulong(tgid) * 8ul;
    device uint*  ds = red_s + ulong(tgid) * 8ul;

    const uint r0 = 0x5A5Au & ((1u << (16u - ke)) - 1u);
    const uint R0 = 65536u >> ke;
    for (uint r = tid; r < R0; r += 256u) M0[r] = (r == r0) ? half(0.0f) : INF_H;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool flip = false;
    for (uint p = 0u; p < 255u; ++p) {
        const uint kp = (p & 1u) ? ko : ke;
        const uint kn = (p & 1u) ? ke : ko;
        const uint Rn = 65536u >> kn, mn = 1u << kn, sh = 16u - kn;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        threadgroup half* src = flip ? M1 : M0;
        threadgroup half* dst = flip ? M0 : M1;
        device uchar* bpp = bp_base + ulong(p) * bps;

        for (uint rn = tid; rn < Rn; rn += 256u) {
            float best = 1e38f;
            uchar best_u = 0;
            for (uint u = 0u; u < mn; ++u) {
                uint s = (u << sh) | rn;
                float prev = float(src[s >> kp]);
                if (prev > 65504.0f) continue;
                float d = xp - cb_tfq5(s, lut2048);
                float c = prev + wp * (d * d);
                if (c < best) { best = c; best_u = uchar(u); }
            }
            dst[rn] = (best < 1e30f) ? half(min(max(best - drift, -60000.0f), 60000.0f)) : INF_H;
            bpp[rn] = best_u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flip = !flip;
    }

    threadgroup half* src_last = flip ? M1 : M0;
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    float lb = 1e38f; uint ls = 0xFFFFFFFFu;
    for (uint s = tid; s < 65536u; s += 256u) {
        float prev = float(src_last[s >> ko]);
        if (prev > 65504.0f) continue;
        float d = xp - cb_tfq5(s, lut2048);
        float c = prev + wp * (d * d);
        if (c < lb) { lb = c; ls = s; }
    }
    uint best_s = dev_reduce_argmin(lb, ls, dc, ds, sg, lane);

    if (tid == 0) {
        uchar syms[256];
        uint st = best_s;
        for (int p = 255; p >= 0; --p) {
            uint kp = (p & 1) ? ko : ke;
            syms[p] = uchar(st & ((1u << kp) - 1u));
            if (p > 0) {
                uint r_prev = st >> kp;
                uint u = uint(bp_base[ulong(p - 1) * bps + r_prev]);
                st = (u << (16u - kp)) | r_prev;
            }
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, P.rate_x2, P.write_q);
    }
}

// 2) Exact 65,536-state Viterbi (TG-resident 32 KiB: rate_x2 in {6, 7} -> 3.0, 3.5 bpw)
kernel void tfq5_viterbi_exact_tg8k(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant half* lut2048         [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    const uint ke = P.k_even, ko = P.k_odd;
    const ulong bps = ulong(P.bp_stride);
    const float drift = drift_in[tgid];
    const half INF_H = as_type<half>(ushort(0x7C00u));

    threadgroup half M0[8192];
    threadgroup half M1[8192];

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device uchar* bp_base = bp_buf + ulong(tgid) * (255ul * bps);
    device float* dc = red_c + ulong(tgid) * 8ul;
    device uint*  ds = red_s + ulong(tgid) * 8ul;

    const uint r0 = 0x5A5Au & ((1u << (16u - ke)) - 1u);
    const uint R0 = 65536u >> ke;
    for (uint r = tid; r < R0; r += 256u) M0[r] = (r == r0) ? half(0.0f) : INF_H;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool flip = false;
    for (uint p = 0u; p < 255u; ++p) {
        const uint kp = (p & 1u) ? ko : ke;
        const uint kn = (p & 1u) ? ke : ko;
        const uint Rn = 65536u >> kn, mn = 1u << kn, sh = 16u - kn;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        threadgroup half* src = flip ? M1 : M0;
        threadgroup half* dst = flip ? M0 : M1;
        device uchar* bpp = bp_base + ulong(p) * bps;

        for (uint rn = tid; rn < Rn; rn += 256u) {
            float best = 1e38f;
            uchar best_u = 0;
            for (uint u = 0u; u < mn; ++u) {
                uint s = (u << sh) | rn;
                float prev = float(src[s >> kp]);
                if (prev > 65504.0f) continue;
                float d = xp - cb_tfq5(s, lut2048);
                float c = prev + wp * (d * d);
                if (c < best) { best = c; best_u = uchar(u); }
            }
            dst[rn] = (best < 1e30f) ? half(min(max(best - drift, -60000.0f), 60000.0f)) : INF_H;
            bpp[rn] = best_u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flip = !flip;
    }

    threadgroup half* src_last = flip ? M1 : M0;
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    float lb = 1e38f; uint ls = 0xFFFFFFFFu;
    for (uint s = tid; s < 65536u; s += 256u) {
        float prev = float(src_last[s >> ko]);
        if (prev > 65504.0f) continue;
        float d = xp - cb_tfq5(s, lut2048);
        float c = prev + wp * (d * d);
        if (c < lb) { lb = c; ls = s; }
    }
    uint best_s = dev_reduce_argmin(lb, ls, dc, ds, sg, lane);

    if (tid == 0) {
        uchar syms[256];
        uint st = best_s;
        for (int p = 255; p >= 0; --p) {
            uint kp = (p & 1) ? ko : ke;
            syms[p] = uchar(st & ((1u << kp) - 1u));
            if (p > 0) {
                uint r_prev = st >> kp;
                uint u = uint(bp_base[ulong(p - 1) * bps + r_prev]);
                st = (u << (16u - kp)) | r_prev;
            }
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, P.rate_x2, P.write_q);
    }
}

// 3) Exact 65,536-state Viterbi (device scratch for rate_x2 <= 5 -> 1.5, 2.0, 2.5 bpw)
kernel void tfq5_viterbi_exact_dev(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant half* lut2048         [[buffer(3)]],
    device uchar* bp_buf           [[buffer(4)]],
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    device float* red_c            [[buffer(9)]],
    device uint*  red_s            [[buffer(10)]],
    device half* cost_scratch      [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= P.num_tiles) return;
    const uint ke = P.k_even, ko = P.k_odd;
    const ulong bps = ulong(P.bp_stride);
    const float drift = drift_in[tgid];
    const half INF_H = as_type<half>(ushort(0x7C00u));

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device uchar* bp_base = bp_buf + ulong(tgid) * (255ul * bps);
    device half* M0 = cost_scratch + ulong(tgid) * (2ul * bps);
    device half* M1 = M0 + bps;
    device float* dc = red_c + ulong(tgid) * 8ul;
    device uint*  ds = red_s + ulong(tgid) * 8ul;

    const uint r0 = 0x5A5Au & ((1u << (16u - ke)) - 1u);
    const uint R0 = 65536u >> ke;
    for (uint r = tid; r < R0; r += 256u) M0[r] = (r == r0) ? half(0.0f) : INF_H;
    threadgroup_barrier(mem_flags::mem_device);

    bool flip = false;
    for (uint p = 0u; p < 255u; ++p) {
        const uint kp = (p & 1u) ? ko : ke;
        const uint kn = (p & 1u) ? ke : ko;
        const uint Rn = 65536u >> kn, mn = 1u << kn, sh = 16u - kn;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        device half* src = flip ? M1 : M0;
        device half* dst = flip ? M0 : M1;
        device uchar* bpp = bp_base + ulong(p) * bps;

        for (uint rn = tid; rn < Rn; rn += 256u) {
            float best = 1e38f;
            uchar best_u = 0;
            for (uint u = 0u; u < mn; ++u) {
                uint s = (u << sh) | rn;
                float prev = float(src[s >> kp]);
                if (prev > 65504.0f) continue;
                float d = xp - cb_tfq5(s, lut2048);
                float c = prev + wp * (d * d);
                if (c < best) { best = c; best_u = uchar(u); }
            }
            dst[rn] = (best < 1e30f) ? half(min(max(best - drift, -60000.0f), 60000.0f)) : INF_H;
            bpp[rn] = best_u;
        }
        threadgroup_barrier(mem_flags::mem_device);
        flip = !flip;
    }

    device half* src_last = flip ? M1 : M0;
    const float xp = x[255], wp = hw ? hw[255] : 1.0f;
    float lb = 1e38f; uint ls = 0xFFFFFFFFu;
    for (uint s = tid; s < 65536u; s += 256u) {
        float prev = float(src_last[s >> ko]);
        if (prev > 65504.0f) continue;
        float d = xp - cb_tfq5(s, lut2048);
        float c = prev + wp * (d * d);
        if (c < lb) { lb = c; ls = s; }
    }
    uint best_s = dev_reduce_argmin(lb, ls, dc, ds, sg, lane);

    if (tid == 0) {
        uchar syms[256];
        uint st = best_s;
        for (int p = 255; p >= 0; --p) {
            uint kp = (p & 1) ? ko : ke;
            syms[p] = uchar(st & ((1u << kp) - 1u));
            if (p > 0) {
                uint r_prev = st >> kp;
                uint u = uint(bp_base[ulong(p - 1) * bps + r_prev]);
                st = (u << (16u - kp)) | r_prev;
            }
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, P.rate_x2, P.write_q);
    }
}

// 4) Fast Deterministic Top-1024 Beam Search on exact 16-bit trellis (all 8 rates 1.5..5.0 bpw)
//    22 KiB TG total, strict total-order bitonic sort -> 100% Metal == CUDA SHA-256 bit-identical!
kernel void tfq5_viterbi_beam1024(
    const device float* tiles_in   [[buffer(0)]],
    const device float* h_weights  [[buffer(1)]],
    const device float* drift_in   [[buffer(2)]],
    constant half* lut2048         [[buffer(3)]],
    device ushort* bp_beam         [[buffer(4)]], // [num_tiles, 256, 1024]
    device uint* words_out         [[buffer(5)]],
    device float* q_out            [[buffer(6)]],
    device float* stats_out        [[buffer(7)]],
    constant Tfq5VitParams& P      [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    if (tgid >= P.num_tiles) return;
    (void)drift_in;
    const uint ke = P.k_even, ko = P.k_odd;

    threadgroup float  cand_cost[2048];
    threadgroup uint   cand_meta[2048];
    threadgroup ushort beam_st[1024];
    threadgroup float  beam_cost[1024];

    const device float* x = tiles_in + ulong(tgid) * 256ul;
    const device float* hw = P.use_hweight ? (h_weights + ulong(tgid) * 256ul) : nullptr;
    device ushort* bp_tile = bp_beam + ulong(tgid) * (256ul * 1024ul);

    if (tid == 0) {
        beam_st[0] = 0x5A5Au;
        beam_cost[0] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B_cur = 1u;
    for (uint p = 0u; p < 256u; ++p) {
        const uint kp = (p & 1u) ? ko : ke;
        const uint m = 1u << kp;
        const float xp = x[p], wp = hw ? hw[p] : 1.0f;
        const float base_cost = beam_cost[0];
        uint n_cand;

        if (B_cur * m <= 2048u) {
            n_cand = B_cur * m;
            for (uint idx = tid; idx < n_cand; idx += 256u) {
                uint b = idx >> kp;
                uint sym = idx & (m - 1u);
                uint s_next = ((uint(beam_st[b]) << kp) | sym) & 0xFFFFu;
                float d = xp - cb_tfq5(s_next, lut2048);
                float c = (beam_cost[b] - base_cost) + wp * (d * d);
                cand_cost[idx] = c;
                cand_meta[idx] = (s_next << 16) | (b << 5) | sym;
            }
        } else {
            n_cand = B_cur * 2u;
            for (uint b = tid; b < B_cur; b += 256u) {
                uint pst = uint(beam_st[b]);
                float pc = beam_cost[b] - base_cost;
                float c0 = 1e38f, c1 = 1e38f;
                uint  m0 = 0xFFFFFFFFu, m1 = 0xFFFFFFFFu;
                for (uint sym = 0u; sym < m; ++sym) {
                    uint s_next = ((pst << kp) | sym) & 0xFFFFu;
                    float d = xp - cb_tfq5(s_next, lut2048);
                    float c = pc + wp * (d * d);
                    uint meta = (s_next << 16) | (b << 5) | sym;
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
        for (uint idx = n_cand + tid; idx < 2048u; idx += 256u) {
            cand_cost[idx] = 1e38f;
            cand_meta[idx] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Deterministic bitonic sort on strict total order (cost, meta).
        for (uint k = 2u; k <= 2048u; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint idx = tid; idx < 1024u; idx += 256u) {
                    uint lo = idx & (j - 1u);
                    uint i = ((idx - lo) << 1) | lo;
                    uint ixj = i | j;
                    bool asc = ((i & k) == 0u);
                    float ci = cand_cost[i], cj = cand_cost[ixj];
                    uint  mi = cand_meta[i], mj = cand_meta[ixj];
                    bool i_lt_j = (ci < cj) || (ci == cj && mi < mj);
                    if (asc ? !i_lt_j : i_lt_j) {
                        cand_cost[i] = cj; cand_meta[i] = mj;
                        cand_cost[ixj] = ci; cand_meta[ixj] = mi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        uint B_next = min(n_cand, 1024u);
        device ushort* bpp = bp_tile + ulong(p) * 1024ul;
        for (uint b = tid; b < B_next; b += 256u) {
            uint meta = cand_meta[b];
            beam_st[b] = ushort(meta >> 16);
            beam_cost[b] = cand_cost[b];
            bpp[b] = ushort(meta & 0x7FFFu);
        }
        B_cur = B_next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        uchar syms[256];
        uint b = 0u;
        for (int p = 255; p >= 0; --p) {
            uint rec = uint(bp_tile[ulong(p) * 1024ul + b]);
            syms[p] = uchar(rec & 31u);
            b = rec >> 5;
        }
        finalize_tile_pack(syms, x, lut2048, words_out, q_out, stats_out, tgid, ke, ko, P.rate_x2, P.write_q);
    }
}
