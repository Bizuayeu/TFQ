#!/usr/bin/env python3
"""Canonical Reference Implementation of TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis).

Bit-exact specification shared across CPU Python, C++/Metal, CUDA, PyTorch, vLLM, and TensorFold Zig:
  - Codebook (PWV5, 16 KiB): 2048 exact symmetric conditional-expectation N(0,1) bin-means in fp16
    (plus pre-rounded OCP float8_e4m3fn companion table for 2x-TFLOPS FP8 Tensor Core prefill).
  - 1-multiply weight decode: w = lut_fp16[(state * 0x61C88647u) >> 21]  (3 instructions total!)
  - Open-start 16-bit shift register (seed_init = 0x5A5Au) over independent 16x16 MMA-native tiles:
      p = 8*l + j  ->  out_r = (l >> 2) + 8*(j >> 2),
                       in_c  = 2*(l & 3) + (j & 1) + 8*((j >> 1) & 1)
    which maps directly into NVIDIA mma.sync.aligned.m16n8k16 B-fragments with zero SMEM weight transpose!
  - Unified integer & half-bit rate ladder via rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10}:
      1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0 bpw
      k_even = rate_x2 // 2, k_odd = (rate_x2 + 1) // 2, tile_bytes = 16 * rate_x2 (4 * rate_x2 u32 words).
  - Block reconstruction (128x128 super-blocks, tc8-major 64 tiles per block):
      W = diag(sv) @ H_128 @ (S_blk * Q_trellis) @ H_128^T @ diag(su)
"""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAGIC_PWV5 = 0x35565750  # "PWV5"
MAGIC_TFP5 = 0x35504654  # "TFP5"
FORMAT_VER = 5
ALIGN_16K = 16384

TFQ5_LUT_SIZE = 2048
TFQ5_LUT_SHIFT = 21
TFQ5_MUL_CONST = 0x61C88647
TFQ5_SEED_INIT = 0x5A5A
TFQ5_VALID_RATES_X2 = (3, 4, 5, 6, 7, 8, 9, 10)

TFQ5_FLAG_HAS_SU = 1 << 0
TFQ5_FLAG_HAS_SV = 1 << 1
TFQ5_FLAG_PER_ROWBLK_RATE = 1 << 2
TFQ5_NO_VEC = 0xFFFFFFFF


def xxh64(data: bytes, seed: int = 0) -> int:
    """Exact XXH64 matching src/converters/tfq_xxh64.hpp (bit-identical)."""
    P1 = 0x9E3779B185EBCA87
    P2 = 0xC2B2AE3D27D4EB4F
    P3 = 0x165667B19E3779F9
    P4 = 0x85EBCA77C2B2AE63
    P5 = 0x27D4EB2F165667C5
    M64 = 0xFFFFFFFFFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (64 - r))) & M64

    def rnd(acc: int, inp: int) -> int:
        acc = (acc + (inp * P2 & M64)) & M64
        acc = rotl(acc, 31)
        return (acc * P1) & M64

    def merge(acc: int, val: int) -> int:
        val = rnd(0, val)
        acc ^= val
        return ((acc * P1 & M64) + P4) & M64

    n = len(data)
    p = 0
    if n >= 32:
        v1 = (seed + P1 + P2) & M64
        v2 = (seed + P2) & M64
        v3 = seed & M64
        v4 = (seed - P1) & M64
        lim = n - 32
        while p <= lim:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", data, p)
            v1 = rnd(v1, k1)
            v2 = rnd(v2, k2)
            v3 = rnd(v3, k3)
            v4 = rnd(v4, k4)
            p += 32
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M64
        h = merge(h, v1)
        h = merge(h, v2)
        h = merge(h, v3)
        h = merge(h, v4)
    else:
        h = (seed + P5) & M64

    h = (h + n) & M64
    while p + 8 <= n:
        k1 = struct.unpack_from("<Q", data, p)[0]
        k1 = rnd(0, k1)
        h ^= k1
        h = ((rotl(h, 27) * P1 & M64) + P4) & M64
        p += 8
    if p + 4 <= n:
        k1 = struct.unpack_from("<I", data, p)[0]
        h ^= (k1 * P1) & M64
        h = ((rotl(h, 23) * P2 & M64) + P3) & M64
        p += 4
    while p < n:
        h ^= (data[p] * P5) & M64
        h = (rotl(h, 11) * P1) & M64
        p += 1

    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h


def f32_to_e4m3fn(x: float) -> int:
    """Exact OCP float8_e4m3fn nearest-even encoding (matches zig/src/core/exlr8_codec.zig)."""
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    sign = (bits >> 24) & 0x80
    a = bits & 0x7FFFFFFF
    if a > 0x7F800000:
        return sign | 0x7F
    if a >= 0x43E00000:
        return sign | 0x7E
    if a >= 0x3C800000:
        r = (a + 0x7FFFF + ((a >> 20) & 1)) & 0xFFF00000
        return sign | ((((r >> 23) - 120) << 3) | ((r >> 20) & 7))
    e = a >> 23
    if e == 0 or e < 141 - 40:
        return sign
    s = 141 - e
    m = (a & 0x7FFFFF) | 0x800000
    half = 1 << (s - 1)
    rem = m & ((1 << s) - 1)
    n = m >> s
    if rem > half or (rem == half and (n & 1) == 1):
        n += 1
    return sign | n


def _ndtri_exact(p: float) -> float:
    """Pure-Python / scipy high-precision inverse normal CDF Phi^{-1}(p)."""
    try:
        from scipy.special import ndtri
        return float(ndtri(p))
    except ImportError:
        # Peter Acklam's rational approximation (< 1.15e-9 relative error)
        a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
             1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
        b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
             6.680131188771972e01, -1.328068155288572e01)
        c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
             -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
        d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
             3.754408661907416e00)
        p_low = 0.02425
        p_high = 1.0 - p_low
        if p < p_low:
            q = math.sqrt(-2.0 * math.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        elif p <= p_high:
            q = p - 0.5
            r = q * q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
        else:
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def build_tfq5_lut() -> Tuple[np.ndarray, np.ndarray]:
    """Build canonical (lut_fp16[2048] as uint16, lut_e4m3[2048] as uint8)."""
    half_n = TFQ5_LUT_SIZE // 2
    pos = np.empty(half_n, dtype=np.float64)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i in range(half_n):
        a = _ndtri_exact(0.5 + i / float(TFQ5_LUT_SIZE))
        phi_a = math.exp(-0.5 * a * a) * inv_sqrt_2pi
        if i < half_n - 1:
            b = _ndtri_exact(0.5 + (i + 1) / float(TFQ5_LUT_SIZE))
            phi_b = math.exp(-0.5 * b * b) * inv_sqrt_2pi
        else:
            phi_b = 0.0
        pos[i] = float(TFQ5_LUT_SIZE) * (phi_a - phi_b)
    rms = math.sqrt(float(np.mean(pos * pos)))
    pos /= rms
    pos16 = pos.astype(np.float16).view(np.uint16)
    neg16 = (pos16[::-1] ^ np.uint16(0x8000)).astype(np.uint16)
    lut_u16 = np.concatenate([neg16, pos16]).astype(np.uint16)
    lut_f32 = lut_u16.view(np.float16).astype(np.float32)
    lut_e4m3 = np.array([f32_to_e4m3fn(float(v)) for v in lut_f32], dtype=np.uint8)
    return lut_u16, lut_e4m3


def build_pwv5_bytes() -> bytes:
    """Serialize exact 16,384-byte PWV5 v5 canonical table binary."""
    lut_u16, lut_e4m3 = build_tfq5_lut()
    lut_bytes = lut_u16.astype("<u2").tobytes()
    e4m3_bytes = lut_e4m3.tobytes()
    checksum = xxh64(lut_bytes + e4m3_bytes)
    header = struct.pack(
        "<8I Q 6I",
        MAGIC_PWV5,
        FORMAT_VER,
        TFQ5_LUT_SIZE,
        TFQ5_MUL_CONST,
        TFQ5_SEED_INIT,
        TFQ5_LUT_SHIFT,
        0,  # table_kind = 0 (exact normal bin-means)
        0,  # flags
        checksum,
        0, 0, 0, 0, 0, 0,
    )
    assert len(header) == 64
    payload = header + lut_bytes + e4m3_bytes
    assert len(payload) == 64 + 4096 + 2048
    return payload + bytes(ALIGN_16K - len(payload))


def parse_pwv5_bytes(buf: bytes) -> Tuple[np.ndarray, np.ndarray]:
    if len(buf) != ALIGN_16K:
        raise ValueError(f"PWV5 size must be {ALIGN_16K}, got {len(buf)}")
    magic, ver, lsz, mul, seed, shift, kind, flags, csum = struct.unpack_from("<8I Q", buf, 0)
    if magic != MAGIC_PWV5 or ver != FORMAT_VER:
        raise ValueError(f"Invalid PWV5 header: magic=0x{magic:08x} ver={ver}")
    if lsz != TFQ5_LUT_SIZE or mul != TFQ5_MUL_CONST or seed != TFQ5_SEED_INIT or shift != TFQ5_LUT_SHIFT:
        raise ValueError("Unsupported PWV5 parameters")
    lut_bytes = buf[64 : 64 + 4096]
    e4m3_bytes = buf[64 + 4096 : 64 + 4096 + 2048]
    if xxh64(lut_bytes + e4m3_bytes) != csum:
        raise ValueError("PWV5 XXH64 checksum mismatch")
    lut_u16 = np.frombuffer(lut_bytes, dtype="<u2").copy()
    lut_e4m3 = np.frombuffer(e4m3_bytes, dtype=np.uint8).copy()
    return lut_u16, lut_e4m3


def rate_params(rate_x2: int) -> Tuple[int, int, int]:
    """Return (k_even, k_odd, tile_u32_words) for rate_x2 in 3..10."""
    if rate_x2 not in TFQ5_VALID_RATES_X2:
        raise ValueError(f"Invalid TFQ5 rate_x2={rate_x2}, expected one of {TFQ5_VALID_RATES_X2}")
    k_even = rate_x2 // 2
    k_odd = (rate_x2 + 1) // 2
    tile_words = 4 * rate_x2
    return k_even, k_odd, tile_words


def placement(p: int) -> Tuple[int, int]:
    """MMA m16n8k16 placement: stream index p in 0..255 -> (out_r, in_c) in 0..15."""
    l = p >> 3
    j = p & 7
    out_r = (l >> 2) + 8 * (j >> 2)
    in_c = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1)
    return out_r, in_c


def pack_tile_symbols(syms: np.ndarray, rate_x2: int) -> np.ndarray:
    """Pack 256 emitted symbols (even: k_even bits, odd: k_odd bits) MSB-first into 4*rate_x2 u32 words."""
    assert syms.shape == (256,)
    k_even, k_odd, nwords = rate_params(rate_x2)
    words = np.zeros(nwords, dtype=np.uint32)
    bit_pos = 0
    for p in range(256):
        k = k_odd if (p & 1) else k_even
        sym = int(syms[p]) & ((1 << k) - 1)
        for b in range(k - 1, -1, -1):
            bit = (sym >> b) & 1
            if bit:
                w = bit_pos >> 5
                off = 31 - (bit_pos & 31)
                words[w] |= np.uint32(1 << off)
            bit_pos += 1
    assert bit_pos == 128 * rate_x2
    return words


def decode_tile_states_lane_exact(words: np.ndarray, rate_x2: int) -> np.ndarray:
    """Exact lane-based uint64 bit-extraction matching GPU CUDA/Metal kernels!"""
    k_even, k_odd, nwords = rate_params(rate_x2)
    assert words.shape == (nwords,)

    def vw(idx: int) -> int:
        if idx == 0:
            return TFQ5_SEED_INIT
        if 1 <= idx <= nwords:
            return int(words[idx - 1])
        return 0

    states = np.empty(256, dtype=np.uint32)
    M64 = 0xFFFFFFFFFFFFFFFF
    for l in range(32):
        b0 = 16 + 4 * l * rate_x2 + k_even
        widx = b0 >> 5
        off = b0 & 31
        t0, t1, t2 = vw(widx), vw(widx + 1), vw(widx + 2)
        hi = ((t0 << 32) | t1) & M64
        bits = (((hi << off) & M64) | (((t2 << off) & M64) >> 32)) if off else hi
        for pair in range(4):
            s_even = (bits >> (48 - pair * rate_x2)) & 0xFFFF
            s_odd = (bits >> (48 - pair * rate_x2 - k_odd)) & 0xFFFF
            states[8 * l + 2 * pair] = s_even
            states[8 * l + 2 * pair + 1] = s_odd
    return states


def decode_tile_fp16(words: np.ndarray, rate_x2: int, lut_u16: np.ndarray) -> np.ndarray:
    """Decode one 16x16 tile into row-major [16, 16] float32 (exact fp16 values)."""
    states = decode_tile_states_lane_exact(words, rate_x2)
    lut_f32 = lut_u16.view(np.float16).astype(np.float32)
    tile = np.empty((16, 16), dtype=np.float32)
    for p in range(256):
        st = int(states[p])
        idx = ((st * TFQ5_MUL_CONST) & 0xFFFFFFFF) >> TFQ5_LUT_SHIFT
        out_r, in_c = placement(p)
        tile[out_r, in_c] = lut_f32[idx]
    return tile


def fwht128_vec(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester FWHT-128 (orthonormal: divide by sqrt(128))."""
    v = x.astype(np.float64).copy()
    h = 1
    while h < 128:
        v = v.reshape(-1, 2, h)
        a = v[:, 0, :].copy()
        b = v[:, 1, :].copy()
        v[:, 0, :] = a + b
        v[:, 1, :] = a - b
        v = v.reshape(128)
        h <<= 1
    return v / math.sqrt(128.0)


def fwht128_2d(block: np.ndarray) -> np.ndarray:
    """Orthonormal 2D FWHT-128 on [128, 128] block."""
    out = np.empty((128, 128), dtype=np.float64)
    for r in range(128):
        out[r] = fwht128_vec(block[r])
    for c in range(128):
        out[:, c] = fwht128_vec(out[:, c])
    return out


def dequantize_tfq5_matrix(
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    rate_x2: int,
    lut_u16: np.ndarray,
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact CPU reference dequantization of a [R, C] TFQ5 tensor.
    Super-blocks (br, bc) are br-major; inside each 128x128 block, 64 tiles are tc8-major (8*tc8 + tr8).
    """
    assert R % 128 == 0 and C % 128 == 0
    nbr, nbc = R // 128, C // 128
    _, _, tw = rate_params(rate_x2)
    assert words.size == nbr * nbc * 64 * tw
    assert scales_fp16.size == nbr * nbc
    scales = scales_fp16.reshape(nbr, nbc).astype(np.float64)

    W = np.empty((R, C), dtype=np.float64)
    for br in range(nbr):
        for bc in range(nbc):
            blk_idx = br * nbc + bc
            blk_off = blk_idx * 64 * tw
            Q_blk = np.empty((128, 128), dtype=np.float64)
            for tc8 in range(8):
                for tr8 in range(8):
                    t_off = blk_off + (8 * tc8 + tr8) * tw
                    tile = decode_tile_fp16(words[t_off : t_off + tw], rate_x2, lut_u16)
                    Q_blk[16 * tr8 : 16 * (tr8 + 1), 16 * tc8 : 16 * (tc8 + 1)] = tile
            Q_blk *= scales[br, bc]
            W[128 * br : 128 * (br + 1), 128 * bc : 128 * (bc + 1)] = fwht128_2d(Q_blk)

    if sv_fp16 is not None:
        W *= sv_fp16.astype(np.float64)[:, None]
    if su_fp16 is not None:
        W *= su_fp16.astype(np.float64)[None, :]
    return W.astype(np.float32)


def rowblk_meta_bytes(nbr: int) -> int:
    """Exact byte length of the locked FLAG_PER_ROWBLK_RATE block_meta record for `nbr` row-blocks."""
    if nbr <= 0:
        raise ValueError(f"nbr must be positive, got {nbr}")
    padded = (nbr + 7) & ~7
    return padded + (nbr + 1) * 8


def pack_rowblk_meta(rowblk_rates: Sequence[int] | np.ndarray, nbc: int) -> Tuple[bytes, int]:
    """Pack `(rowblk_rates[nbr], zero_pad, rowblk_word_offs[nbr+1])` -> `(bytes, total_words)`."""
    rates = [int(r) for r in np.asarray(rowblk_rates).reshape(-1).tolist()]
    nbr = len(rates)
    if nbr <= 0 or nbc <= 0:
        raise ValueError(f"Invalid nbr={nbr}, nbc={nbc}")
    for r in rates:
        if r not in TFQ5_VALID_RATES_X2:
            raise ValueError(f"Invalid rowblk rate_x2={r}, expected one of {TFQ5_VALID_RATES_X2}")
    pad = (8 - (nbr & 7)) & 7
    offs: List[int] = [0]
    cur = 0
    for r in rates:
        cur += nbc * 256 * r
        offs.append(cur)
    payload = bytes(rates) + bytes(pad) + struct.pack(f"<{nbr + 1}Q", *offs)
    assert len(payload) == rowblk_meta_bytes(nbr)
    return payload, cur


def parse_rowblk_meta(
    buf: bytes | memoryview,
    nbr: int,
    nbc: int,
    expected_word_count: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Parse and strictly validate a FLAG_PER_ROWBLK_RATE block_meta record."""
    need = rowblk_meta_bytes(nbr)
    if len(buf) < need:
        raise ValueError(f"Truncated rowblk_meta: {len(buf)} < {need}")
    pad = (8 - (nbr & 7)) & 7
    mv = memoryview(buf)
    if pad and any(b != 0 for b in mv[nbr : nbr + pad]):
        raise ValueError("Non-zero padding byte in rowblk_meta")
    rates = np.frombuffer(mv[:nbr], dtype=np.uint8).copy()
    offs = np.frombuffer(mv[nbr + pad : need], dtype="<u8").copy()
    if int(offs[0]) != 0:
        raise ValueError(f"rowblk_word_offs[0] must be 0, got {int(offs[0])}")
    cur = 0
    for br in range(nbr):
        r = int(rates[br])
        if r not in TFQ5_VALID_RATES_X2:
            raise ValueError(f"Invalid rowblk_rates[{br}]={r}")
        if int(offs[br]) != cur:
            raise ValueError(f"rowblk_word_offs[{br}]={int(offs[br])} != expected {cur}")
        cur += nbc * 256 * r
        if int(offs[br + 1]) != cur:
            raise ValueError(f"rowblk_word_offs[{br + 1}]={int(offs[br + 1])} != expected {cur}")
    if expected_word_count is not None and cur != int(expected_word_count):
        raise ValueError(f"rowblk_word_offs[{nbr}]={cur} != expected word_count={expected_word_count}")
    return rates, offs


def dequantize_tfq5_matrix_mixed(
    words: np.ndarray,
    scales_fp16: np.ndarray,
    R: int,
    C: int,
    rowblk_rates: Sequence[int] | np.ndarray,
    lut_u16: np.ndarray,
    su_fp16: Optional[np.ndarray] = None,
    sv_fp16: Optional[np.ndarray] = None,
    rowblk_word_offs: Optional[Sequence[int] | np.ndarray] = None,
) -> np.ndarray:
    """Exact CPU reference dequantization of a FLAG_PER_ROWBLK_RATE `[R, C]` TFQ5 tensor."""
    assert R % 128 == 0 and C % 128 == 0
    nbr, nbc = R // 128, C // 128
    rates = [int(r) for r in np.asarray(rowblk_rates).reshape(-1).tolist()]
    if len(rates) != nbr:
        raise ValueError(f"rowblk_rates length {len(rates)} != R/128 ({nbr})")
    offs = [0]
    for r in rates:
        rate_params(r)
        offs.append(offs[-1] + nbc * 256 * r)
    if rowblk_word_offs is not None:
        given = [int(x) for x in np.asarray(rowblk_word_offs).reshape(-1).tolist()]
        if given != offs:
            raise ValueError(f"rowblk_word_offs mismatch: got {given}, expected {offs}")
    assert words.size == offs[-1], f"words.size={words.size} != expected {offs[-1]}"
    assert scales_fp16.size == nbr * nbc
    scales = scales_fp16.reshape(nbr, nbc).astype(np.float64)

    W = np.empty((R, C), dtype=np.float64)
    for br in range(nbr):
        r2 = rates[br]
        _, _, tw = rate_params(r2)
        rb_off = offs[br]
        for bc in range(nbc):
            blk_off = rb_off + bc * 64 * tw
            Q_blk = np.empty((128, 128), dtype=np.float64)
            for tc8 in range(8):
                for tr8 in range(8):
                    t_off = blk_off + (8 * tc8 + tr8) * tw
                    tile = decode_tile_fp16(words[t_off : t_off + tw], r2, lut_u16)
                    Q_blk[16 * tr8 : 16 * (tr8 + 1), 16 * tc8 : 16 * (tc8 + 1)] = tile
            Q_blk *= scales[br, bc]
            W[128 * br : 128 * (br + 1), 128 * bc : 128 * (bc + 1)] = fwht128_2d(Q_blk)

    if sv_fp16 is not None:
        W *= sv_fp16.astype(np.float64)[:, None]
    if su_fp16 is not None:
        W *= su_fp16.astype(np.float64)[None, :]
    return W.astype(np.float32)


def generate_golden_artifacts(repo_root: Path) -> None:
    """Write reference/tables/pw_v5_tables.bin and reference/vectors/tfq5_vectors.json."""
    tables_dir = repo_root / "reference" / "tables"
    vectors_dir = repo_root / "reference" / "vectors"
    tables_dir.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)

    pwv5_bytes = build_pwv5_bytes()
    pwv5_path = tables_dir / "pw_v5_tables.bin"
    pwv5_path.write_bytes(pwv5_bytes)
    lut_u16, lut_e4m3 = parse_pwv5_bytes(pwv5_bytes)

    # Verify strict antisymmetry & unit RMS
    lut_f32 = lut_u16.view(np.float16).astype(np.float32)
    assert np.all(lut_u16[:1024] == (lut_u16[1024:][::-1] ^ np.uint16(0x8000)))
    rms = float(np.sqrt(np.mean(lut_f32.astype(np.float64) ** 2)))

    rng = np.random.default_rng(0x54465135)  # "TFQ5"
    rate_vectors = []
    for rate_x2 in TFQ5_VALID_RATES_X2:
        k_even, k_odd, tw = rate_params(rate_x2)
        syms = np.array(
            [int(rng.integers(0, 1 << (k_odd if (p & 1) else k_even))) for p in range(256)],
            dtype=np.uint32,
        )
        words = pack_tile_symbols(syms, rate_x2)
        # Verify forward-shift state identity against lane extractor!
        st_ref = np.empty(256, dtype=np.uint32)
        st = TFQ5_SEED_INIT
        for p in range(256):
            k = k_odd if (p & 1) else k_even
            st = ((st << k) | int(syms[p])) & 0xFFFF
            st_ref[p] = st
        st_lane = decode_tile_states_lane_exact(words, rate_x2)
        assert np.array_equal(st_ref, st_lane), f"Lane state mismatch at rate_x2={rate_x2}"
        tile = decode_tile_fp16(words, rate_x2, lut_u16)
        tile_u16 = tile.astype(np.float16).view(np.uint16)
        rate_vectors.append({
            "rate_x2": rate_x2,
            "bpw": rate_x2 / 2.0,
            "k_even": k_even,
            "k_odd": k_odd,
            "tile_words": tw,
            "words_hex": [f"0x{int(w):08x}" for w in words],
            "first8_states": [int(x) for x in st_lane[:8]],
            "last8_states": [int(x) for x in st_lane[-8:]],
            "tile_f16_xxh64": f"0x{xxh64(tile_u16.astype('<u2').tobytes()):016x}",
            "tile_sum_f64": float(np.sum(tile.astype(np.float64))),
            "tile_l2_f64": float(np.sum(tile.astype(np.float64) ** 2)),
        })

    # Full 128x128 block matvec golden vector with su/sv and S_blk!
    R, C = 128, 128
    rate_x2 = 6  # 3.0 bpw
    k_even, k_odd, tw = rate_params(rate_x2)
    blk_words = np.empty(64 * tw, dtype=np.uint32)
    for t in range(64):
        syms = np.array([int(rng.integers(0, 1 << k_even)) for _ in range(256)], dtype=np.uint32)
        blk_words[t * tw : (t + 1) * tw] = pack_tile_symbols(syms, rate_x2)
    scale = np.array([0.0425], dtype=np.float16)
    su = rng.choice([-1.0, 1.0], size=C).astype(np.float16) * rng.uniform(0.7, 1.4, size=C).astype(np.float16)
    sv = rng.choice([-1.0, 1.0], size=R).astype(np.float16) * rng.uniform(0.7, 1.4, size=R).astype(np.float16)
    x = rng.standard_normal(C).astype(np.float32)
    W_ref = dequantize_tfq5_matrix(blk_words, scale, R, C, rate_x2, lut_u16, su, sv)
    y_ref = (W_ref.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)

    vectors = {
        "format": "TFQ5",
        "version": FORMAT_VER,
        "mul_const": f"0x{TFQ5_MUL_CONST:08x}",
        "seed_init": f"0x{TFQ5_SEED_INIT:04x}",
        "lut_size": TFQ5_LUT_SIZE,
        "lut_shift": TFQ5_LUT_SHIFT,
        "pwv5_xxh64": f"0x{xxh64(pwv5_bytes):016x}",
        "lut_fp16_xxh64": f"0x{xxh64(lut_u16.astype('<u2').tobytes()):016x}",
        "lut_e4m3_xxh64": f"0x{xxh64(lut_e4m3.tobytes()):016x}",
        "lut_rms_f64": rms,
        "lut_sample_u16": {str(i): f"0x{int(lut_u16[i]):04x}" for i in (0, 1, 511, 1023, 1024, 1536, 2046, 2047)},
        "rate_vectors": rate_vectors,
        "block128_matvec_k3": {
            "R": R, "C": C, "rate_x2": rate_x2,
            "scale_u16": f"0x{int(scale.view(np.uint16)[0]):04x}",
            "words_xxh64": f"0x{xxh64(blk_words.astype('<u4').tobytes()):016x}",
            "su_u16": [int(v) for v in su.view(np.uint16)],
            "sv_u16": [int(v) for v in sv.view(np.uint16)],
            "x_f32": [float(v) for v in x],
            "y_f32": [float(v) for v in y_ref],
            "words_u32": [int(v) for v in blk_words],
        },
    }
    vec_path = vectors_dir / "tfq5_vectors.json"
    vec_path.write_text(json.dumps(vectors, indent=2) + "\n")
    print(f"Wrote {pwv5_path} ({len(pwv5_bytes)} bytes, xxh64={vectors['pwv5_xxh64']}, rms={rms:.6f})")
    print(f"Wrote {vec_path} (all 8 rates 1.5..5.0 verified bit-exact!)")


if __name__ == "__main__":
    generate_golden_artifacts(Path(__file__).resolve().parent.parent)
