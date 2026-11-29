#!/usr/bin/env python3
"""
TFQ5 v4.1 EXLR8-Killer Comprehensive Verification Suite (`test_tfq5_mixed_and_moe.py`).

Covers:
  1. Locked `FLAG_PER_ROWBLK_RATE` binary ABI across converter, `tfq3-inspect`,
     `reference/tfq5_trellis.py`, `integrations/pytorch/tfq_torch.py`, and `tfq_mps.py` (CPU & MPS/CUDA).
  2. Strict negative tamper/corruption rejection by `tfq3-inspect` on mixed-rowblk shards.
  3. 2-Step coordinate-descent scale polish (`S_blk` + `sv`) measurable SNR & H-proxy error gain.
  4. `tools/tfq5_knapsack.py` 0.5 bpw marginal-utility Hessian-KL allocator (`--target-bpw`,
     `--target-gib`, `--mixed-rowblk`, `--rate-plan`) exact budget hit & C++ == Python bit-identity.
  5. `tools/tfq_profiles.py` manifest building + HTTP Range full/Col-TP/Row-TP pull + XXH64 tamper check
     on mixed-rowblk `.tffp5` shards.
  6. `tfq5-moe-convert` / `tfq5-moe-convert-cuda` on synthetic Inkling-2 (NVFP4 + MXFP8),
     GLM-5.3 (FP8 + shared experts), and FlashNext (BF16 3D stacked) with `heat43525`,
     per-projection `--proj-bits`, `--down-boost`, `--mixed-rowblk`, `--polish`, and `Tfq5MoE` parity.
  7. Cross-platform Metal == CUDA SHA-256 bit-identity verification (`--print-hashes`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
try:
    import pytest
except ImportError:  # pragma: no cover - headless standalone --print-hashes
    pytest = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "reference"))
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "integrations" / "pytorch"))

import tfq5_trellis as ref
import tfq5_knapsack as knap
import tfq_profiles as prof

try:
    import torch
    import tfq_torch
    import tfq_mps
    import tfq_moe
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    tfq_torch = None  # type: ignore[assignment]
    tfq_mps = None  # type: ignore[assignment]
    tfq_moe = None  # type: ignore[assignment]
    HAS_TORCH = False

IS_DARWIN = platform.system() == "Darwin"
BUILD_DIR = REPO_ROOT / "build"
INSPECT_BIN = BUILD_DIR / "tfq3-inspect"
CONVERT_BIN = BUILD_DIR / ("tfq5-convert" if IS_DARWIN else "tfq5-convert-cuda")
MOE_CONVERT_BIN = BUILD_DIR / ("tfq5-moe-convert" if IS_DARWIN else "tfq5-moe-convert-cuda")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write minimal safetensors file supporting F32, F16, BF16, U8, F8_E4M3."""
    hdr: dict[str, dict] = {}
    payloads: list[bytes] = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        payloads.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) & 7)) & 7
    hb += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for p in payloads:
            f.write(p)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _f32_to_e4m3_u8(arr: np.ndarray) -> np.ndarray:
    """Quantize float32 array to nearest OCP float8_e4m3fn bytes (host reference)."""
    # Build 256-entry e4m3 decode table once
    vals = np.zeros(256, dtype=np.float32)
    valid = np.ones(256, dtype=bool)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 15
        m = b & 7
        if e == 15 and m == 7:
            valid[b] = False
            continue
        v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + float(m) / 8.0, e - 7)
        vals[b] = -v if s else v
    codes = np.arange(256, dtype=np.uint8)[valid]
    cvals = vals[valid]
    order = np.argsort(cvals)
    cvals = cvals[order]
    codes = codes[order]

    flat = np.clip(arr.astype(np.float32).ravel(), -448.0, 448.0)
    idx = np.searchsorted(cvals, flat)
    idx_hi = np.clip(idx, 0, len(cvals) - 1)
    idx_lo = np.clip(idx - 1, 0, len(cvals) - 1)
    choose_lo = np.abs(flat - cvals[idx_lo]) <= np.abs(flat - cvals[idx_hi])
    best = np.where(choose_lo, codes[idx_lo], codes[idx_hi])
    return best.reshape(arr.shape)


def _e4m3_u8_to_f32(b_arr: np.ndarray) -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 15
        m = b & 7
        if e == 15 and m == 7:
            continue
        v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + float(m) / 8.0, e - 7)
        lut[b] = -v if s else v
    return lut[b_arr.astype(np.uint8)]


def _pack_nvfp4_3d(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack [E, R, C] float32 into Inkling-2 NVFP4 (u8 codes, e4m3 scales, f32 amax, f32 den)."""
    E, R, C = W.shape
    assert (C % 16) == 0
    den = np.array([6.0 * 448.0], dtype=np.float32)
    amax = np.maximum(np.max(np.abs(W), axis=(1, 2)), 1e-4).astype(np.float32)
    e2m1_vals = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

    codes = np.zeros((E, R, C // 2), dtype=np.uint8)
    scales = np.zeros((E, R, C // 16), dtype=np.uint8)

    for e in range(E):
        # Exact bf16-rounded outer scale matching ink2_common.hpp
        am_bf = _f32_to_bf16_u16(np.array([amax[e]], dtype=np.float32)).astype(np.uint32) << 16
        dn_bf = _f32_to_bf16_u16(den).astype(np.uint32) << 16
        outer = float(am_bf.view(np.float32)[0]) / float(dn_bf.view(np.float32)[0])
        We = W[e].reshape(R, C // 16, 16)
        blk_max = np.max(np.abs(We), axis=2)  # [R, C//16]
        sc_f32 = np.clip(blk_max / (6.0 * max(outer, 1e-12)), 1.0 / 512.0, 448.0)
        sc_u8 = _f32_to_e4m3_u8(sc_f32)
        scales[e] = sc_u8
        sc_dec = _e4m3_u8_to_f32(sc_u8) * outer  # [R, C//16]
        norm = We / np.maximum(sc_dec[:, :, None], 1e-12)
        sgn = (norm < 0.0).astype(np.uint8) << 3
        mag = np.abs(norm)
        nib_idx = np.argmin(np.abs(mag[:, :, :, None] - e2m1_vals[None, None, None, :]), axis=3).astype(np.uint8)
        nibs = (sgn | nib_idx).reshape(R, C)
        codes[e] = (nibs[:, 0::2] & 0x0F) | ((nibs[:, 1::2] & 0x0F) << 4)
    return codes, scales, amax, den


def _pack_mxfp8_3d(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [E, R, C] float32 into Inkling-2 MXFP8 (F8_E4M3 codes, UE8M0 scales)."""
    E, R, C = W.shape
    assert (C % 32) == 0
    Wblk = W.reshape(E, R, C // 32, 32)
    bmax = np.maximum(np.max(np.abs(Wblk), axis=3), 1e-8)
    # Choose power-of-two scale >= bmax / 448
    exp_i = np.clip(np.ceil(np.log2(bmax / 448.0)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    sc_f32 = (exp_i.astype(np.uint32) << 23).view(np.float32)
    norm = Wblk / sc_f32[:, :, :, None]
    codes = _f32_to_e4m3_u8(norm.reshape(E, R, C))
    return codes, exp_i


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


def _snr_db(ref_w: np.ndarray, hat_w: np.ndarray) -> float:
    r = ref_w.astype(np.float64)
    d = r - hat_w.astype(np.float64)
    return float(10.0 * math.log10(np.sum(r * r) / max(float(np.sum(d * d)), 1e-30)))


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _read_tfp5_index(shard_path: Path) -> tuple[dict, list[dict]]:
    if HAS_TORCH:
        return tfq_torch.read_tfp5_shard_index(str(shard_path))
    with open(shard_path, "rb") as f:
        magic, ver, nt, hflags, off_meta, off_scales, off_su_sv, off_weights, tot_sc, tot_w = struct.unpack("<4I6Q", f.read(64))
        assert magic == ref.MAGIC_TFP5 and ver == ref.FORMAT_VER
        hdr = {
            "magic": magic, "version": ver, "num_tensors": nt, "flags": hflags,
            "off_meta": off_meta, "off_scales": off_scales, "off_su_sv": off_su_sv,
            "off_weights": off_weights, "tot_scales": tot_sc, "tot_words": tot_w,
        }
        f.seek(off_meta)
        recs = []
        for _ in range(nt):
            raw = f.read(128)
            (nm_b, R, C, orig_R, orig_C, rate_x2, tflags, sc_off, su_off, sv_off,
             snr_db, word_off, word_count, weight_xxh64, block_meta_off) = struct.unpack("<56s9If4Q", raw)
            name = nm_b.split(b"\x00", 1)[0].decode("utf-8")
            nbr, nbc = R // 128, C // 128
            per_rb = bool(tflags & ref.TFQ5_FLAG_PER_ROWBLK_RATE)
            rb_rates = None
            rb_offs = None
            if per_rb:
                pos = f.tell()
                f.seek(block_meta_off)
                bm = f.read(ref.rowblk_meta_bytes(nbr))
                f.seek(pos)
                r_arr, o_arr = ref.parse_rowblk_meta(bm, nbr, nbc, expected_word_count=word_count)
                rb_rates = [int(x) for x in r_arr.tolist()]
                rb_offs = [int(x) for x in o_arr.tolist()]
                bpw = sum(rb_rates) / (2.0 * nbr)
            else:
                bpw = rate_x2 / 2.0
            recs.append({
                "name": name, "R": R, "C": C, "orig_R": orig_R or R, "orig_C": orig_C or C,
                "rate_x2": rate_x2, "bpw": bpw, "per_rowblk_rate": per_rb,
                "rowblk_rates": rb_rates, "rowblk_word_offs": rb_offs, "flags": tflags,
                "has_su": bool((tflags & ref.TFQ5_FLAG_HAS_SU) and su_off != ref.TFQ5_NO_VEC),
                "has_sv": bool((tflags & ref.TFQ5_FLAG_HAS_SV) and sv_off != ref.TFQ5_NO_VEC),
                "sc_off": sc_off, "su_off": su_off, "sv_off": sv_off, "snr_db": snr_db,
                "word_off": word_off, "word_count": word_count, "weight_xxh64": weight_xxh64,
                "block_meta_off": block_meta_off,
            })
        return hdr, recs


def _dequant_tensor_from_shard(shard_path: Path, tables_path: Path, name: str) -> np.ndarray:
    lut_u16, _ = ref.parse_pwv5_bytes(tables_path.read_bytes())
    hdr, recs = _read_tfp5_index(shard_path)
    meta = next(t for t in recs if t["name"] == name)
    with open(shard_path, "rb") as f:
        f.seek(hdr["off_scales"] + meta["sc_off"] * 2)
        sc = np.frombuffer(f.read((meta["R"] // 128) * (meta["C"] // 128) * 2), dtype="<f2").reshape(
            meta["R"] // 128, meta["C"] // 128
        )
        su = None
        if meta["has_su"]:
            f.seek(hdr["off_su_sv"] + meta["su_off"] * 2)
            su = np.frombuffer(f.read(meta["C"] * 2), dtype="<f2")
        sv = None
        if meta["has_sv"]:
            f.seek(hdr["off_su_sv"] + meta["sv_off"] * 2)
            sv = np.frombuffer(f.read(meta["R"] * 2), dtype="<f2")
        f.seek(hdr["off_weights"] + meta["word_off"] * 4)
        words = np.frombuffer(f.read(meta["word_count"] * 4), dtype="<u4")
    if meta["per_rowblk_rate"]:
        W = ref.dequantize_tfq5_matrix_mixed(
            words, sc, meta["R"], meta["C"], meta["rowblk_rates"], lut_u16, su_fp16=su, sv_fp16=sv
        )
    else:
        W = ref.dequantize_tfq5_matrix(
            words, sc, meta["R"], meta["C"], meta["rate_x2"], lut_u16, su_fp16=su, sv_fp16=sv
        )
    return W[: meta["orig_R"], : meta["orig_C"]]


# ============================================================================
# 1. FLAG_PER_ROWBLK_RATE ABI + PyTorch CPU/MPS/CUDA + Reference Parity
# ============================================================================
def test_flag_per_rowblk_rate_abi_and_dequant_parity(tmp_path: Path) -> None:
    assert CONVERT_BIN.is_file(), f"Missing converter {CONVERT_BIN}"
    assert INSPECT_BIN.is_file(), f"Missing inspect {INSPECT_BIN}"

    rng = np.random.default_rng(4242)
    W = (rng.standard_normal((1024, 512)) * 0.04).astype(np.float32)
    for br in range(8):
        W[br * 128 : (br + 1) * 128] *= float(1.0 + 0.6 * br)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    _write_safetensors(model_dir / "model.safetensors", {"model.layers.0.self_attn.q_proj.weight": ("F32", W)})

    # Explicit rate plan covering ALL 8 rates [3..10] in a single tensor!
    plan_path = tmp_path / "plan_all8.json"
    plan_obj = {
        "schema": "tfq5-rate-plan-v1",
        "tensors": {
            "model.layers.0.self_attn.q_proj": {
                "mixed_rowblk": True,
                "rate_x2": 0,
                "rowblk_rates": [3, 4, 5, 6, 7, 8, 9, 10],
            }
        },
    }
    plan_path.write_text(json.dumps(plan_obj), encoding="utf-8")

    out_dir = tmp_path / "out_all8"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(out_dir), "--rate-plan", str(plan_path), "--eq", "sinkhorn"])

    # 1. tfq3-inspect -v must pass and report mixed rates
    res = _run([str(INSPECT_BIN), "-v", str(out_dir)])
    assert "mix[1.5..5.0b,avg=3.25b]" in res.stdout, res.stdout
    assert "PASS" in res.stdout or "OK" in res.stdout

    # 2. Locked binary ABI inspection
    shard = out_dir / "tfq5-00001-of-00001.tffp5"
    hdr, recs = _read_tfp5_index(shard)
    tm = recs[0]
    assert tm["per_rowblk_rate"] is True
    assert tm["rate_x2"] == 0
    assert tm["rowblk_rates"] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert (tm["block_meta_off"] & 7) == 0 and tm["block_meta_off"] > 0
    assert tm["block_meta_off"] < hdr["off_weights"]
    assert abs(tm["bpw"] - 3.25) < 1e-6

    # 3. Reference Python dequant vs PyTorch CPU Tfq5Linear vs MPS/CUDA
    W_ref = _dequant_tensor_from_shard(shard, out_dir / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    assert _snr_db(W, W_ref) > 16.0

    if HAS_TORCH:
        layers = tfq_torch.load_tfq5_shard(str(shard), tables_path=str(out_dir / "pw_v5_tables.bin"))
        lin = layers["model.layers.0.self_attn.q_proj"]
        assert lin.is_mixed_rowblk is True
        assert abs(lin.bpw - 3.25) < 1e-6

        x_np = rng.standard_normal((5, 512)).astype(np.float32)
        y_ref = x_np @ W_ref.T
        y_cpu = lin(torch.from_numpy(x_np)).numpy()
        assert _cosine(y_cpu, y_ref) >= 0.999999

        if torch.backends.mps.is_available():
            lin_mps = lin.to("mps")
            y_mps = lin_mps(torch.from_numpy(x_np).to("mps")).cpu().numpy()
            assert _cosine(y_mps, y_ref) >= 0.999999

            # Direct tfq_mps.tfq5_linear with list rowblk_rates
            y_mps2 = tfq_mps.tfq5_linear(
                torch.from_numpy(x_np).to("mps"),
                lin_mps.words_i32,
                lin_mps.scales_f16,
                lin_mps.lut_f16,
                tm["rowblk_rates"],
                1024,
                512,
                1024,
                su_f16=lin_mps.su_f16,
                sv_f16=lin_mps.sv_f16,
            ).cpu().numpy()
            assert _cosine(y_mps2, y_ref) >= 0.999999


# ============================================================================
# 2. tfq3-inspect Negative Tamper / Corruption Rejection on Mixed-Rowblk
# ============================================================================
def test_inspect_rejects_corrupt_mixed_rowblk(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    # nbr = 3 -> non-zero pad = (8 - 3) = 5 bytes in block_meta!
    W = (rng.standard_normal((384, 256)) * 0.05).astype(np.float32)
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    _write_safetensors(model_dir / "model.safetensors", {"t0.weight": ("F32", W)})
    plan_p = tmp_path / "p.json"
    plan_p.write_text(json.dumps({"schema": "tfq5-rate-plan-v1", "tensors": {"t0": {"mixed_rowblk": True, "rate_x2": 0, "rowblk_rates": [4, 6, 8]}}}), encoding="utf-8")
    out_dir = tmp_path / "out"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(out_dir), "--rate-plan", str(plan_p), "--eq", "signs"])
    shard = out_dir / "tfq5-00001-of-00001.tffp5"
    _run([str(INSPECT_BIN), str(shard)])

    orig = bytearray(shard.read_bytes())
    hdr = struct.unpack_from("<4I6Q", orig, 0)
    off_meta, off_weights = hdr[4], hdr[7]
    rec = list(struct.unpack_from("<56s9If4Q", orig, off_meta))
    bm_off = rec[14]
    assert bm_off > 0 and (bm_off & 7) == 0

    def _expect_fail(mutated: bytearray, label: str) -> None:
        bad = tmp_path / f"bad_{label}.tffp5"
        bad.write_bytes(mutated)
        r = _run([str(INSPECT_BIN), str(bad)], check=False)
        assert r.returncode != 0, f"Expected tfq3-inspect to reject {label}, stdout={r.stdout}"

    # (a) Non-zero rate_x2 with FLAG_PER_ROWBLK_RATE
    m = bytearray(orig)
    r2 = list(rec); r2[5] = 6
    struct.pack_into("<56s9If4Q", m, off_meta, *r2)
    _expect_fail(m, "nonzero_rate_x2")

    # (b) Misaligned block_meta_off (+1)
    m = bytearray(orig)
    r2 = list(rec); r2[14] = bm_off + 1
    struct.pack_into("<56s9If4Q", m, off_meta, *r2)
    _expect_fail(m, "misaligned_bm_off")

    # (c) Out-of-bounds block_meta_off (>= off_weights)
    m = bytearray(orig)
    r2 = list(rec); r2[14] = off_weights
    struct.pack_into("<56s9If4Q", m, off_meta, *r2)
    _expect_fail(m, "oob_bm_off")

    # (d) Non-zero padding byte in block_meta (nbr=3 -> pad at bm_off+3..bm_off+7)
    m = bytearray(orig)
    m[bm_off + 4] = 0xAA
    _expect_fail(m, "nonzero_pad")

    # (e) Invalid rowblk_rates[1] = 11
    m = bytearray(orig)
    m[bm_off + 1] = 11
    _expect_fail(m, "invalid_rate")

    # (f) Corrupted rowblk_word_offs[1]
    m = bytearray(orig)
    offs_pos = bm_off + 8
    cur_o1 = struct.unpack_from("<Q", m, offs_pos + 8)[0]
    struct.pack_into("<Q", m, offs_pos + 8, cur_o1 + 4)
    _expect_fail(m, "bad_woffs")

    # (g) 1-bit flip in weight payload (XXH64 failure)
    m = bytearray(orig)
    m[off_weights + 17] ^= 0x01
    _expect_fail(m, "xxh64_flip")

    # (h) Uniform flag with non-zero block_meta_off
    m = bytearray(orig)
    r2 = list(rec); r2[5] = 6; r2[6] &= ~ref.TFQ5_FLAG_PER_ROWBLK_RATE
    struct.pack_into("<56s9If4Q", m, off_meta, *r2)
    _expect_fail(m, "uniform_nonzero_bm_off")


# ============================================================================
# 3. 2-Step Coordinate-Descent Scale Polish Gain (SNR + H-Proxy Error)
# ============================================================================
def test_polish_2step_gain(tmp_path: Path) -> None:
    rng = np.random.default_rng(1337)
    # Outlier rows & columns matrix so Sinkhorn + 2-step polish shines
    W = (rng.standard_normal((256, 256)) * 0.03).astype(np.float32)
    W[:16, :] *= 9.0
    W[:, :16] *= 6.0

    model_dir = tmp_path / "m_pol"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    _write_safetensors(model_dir / "model.safetensors", {"layer0.weight": ("F32", W)})

    # (a) Sinkhorn --no-polish vs --polish (default)
    d_nopol = tmp_path / "sk_nopol"
    d_pol = tmp_path / "sk_pol"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(d_nopol), "--bits", "2.5", "--eq", "sinkhorn", "--no-polish"])
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(d_pol), "--bits", "2.5", "--eq", "sinkhorn"])
    W_nopol = _dequant_tensor_from_shard(d_nopol / "tfq5-00001-of-00001.tffp5", d_nopol / "pw_v5_tables.bin", "layer0")
    W_pol = _dequant_tensor_from_shard(d_pol / "tfq5-00001-of-00001.tffp5", d_pol / "pw_v5_tables.bin", "layer0")
    snr_nopol = _snr_db(W, W_nopol)
    snr_pol = _snr_db(W, W_pol)
    assert snr_pol > snr_nopol + 0.05, f"Expected polish SNR gain on Sinkhorn: {snr_nopol:.4f} -> {snr_pol:.4f} dB"

    # (b) Anisotropic Hessian LDLQ --no-polish vs --polish (default)
    X_cal = rng.standard_normal((128, 256)).astype(np.float64)
    X_cal[:, :32] *= 8.0
    H = (X_cal.T @ X_cal) / 128.0 + 1e-3 * np.eye(256)
    h_dir = tmp_path / "hess"
    h_dir.mkdir()
    _write_safetensors(h_dir / "hessians.safetensors", {"layer0.weight": ("F32", H.astype(np.float32))})

    dh_nopol = tmp_path / "h_nopol"
    dh_pol = tmp_path / "h_pol"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(dh_nopol), "--bits", "2.0", "--eq", "signs", "--hessian-dir", str(h_dir), "--no-polish"])
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(dh_pol), "--bits", "2.0", "--eq", "signs", "--hessian-dir", str(h_dir)])
    Wh_nopol = _dequant_tensor_from_shard(dh_nopol / "tfq5-00001-of-00001.tffp5", dh_nopol / "pw_v5_tables.bin", "layer0")
    Wh_pol = _dequant_tensor_from_shard(dh_pol / "tfq5-00001-of-00001.tffp5", dh_pol / "pw_v5_tables.bin", "layer0")
    d0 = (W.astype(np.float64) - Wh_nopol.astype(np.float64))
    d1 = (W.astype(np.float64) - Wh_pol.astype(np.float64))
    herr0 = float(np.sum((d0 @ H) * d0))
    herr1 = float(np.sum((d1 @ H) * d1))
    assert herr1 < herr0 * 0.995, f"Expected polish H-error reduction: {herr0:.4f} -> {herr1:.4f}"


# ============================================================================
# 4. 0.5 bpw Marginal-Utility Hessian-KL Knapsack Allocator + Budget Hit
# ============================================================================
def test_knapsack_05bpw_budget_and_distortion(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    # 2 tensors with strong row-block sensitivity contrast
    W_q = (rng.standard_normal((512, 256)) * 0.02).astype(np.float32)
    W_q[0:128, :] *= 6.0    # br=0 very hot
    W_q[128:256, :] *= 2.5  # br=1 warm
    W_u = (rng.standard_normal((512, 256)) * 0.02).astype(np.float32)
    W_u[384:512, :] *= 5.0  # br=3 hot

    model_dir = tmp_path / "m_knap"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    _write_safetensors(
        model_dir / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F32", W_q),
            "model.layers.0.mlp.up_proj.weight": ("F32", W_u),
        },
    )

    # Anisotropic Hessians emphasizing q_proj
    Hq = np.diag(np.concatenate([np.full(64, 12.0), np.full(192, 1.0)])).astype(np.float32)
    Hu = np.eye(256, dtype=np.float32)
    h_dir = tmp_path / "h_knap"
    h_dir.mkdir()
    _write_safetensors(
        h_dir / "hessians.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F32", Hq),
            "model.layers.0.mlp.up_proj.weight": ("F32", Hu),
        },
    )

    plan_path = tmp_path / "tfq5_rate_plan.json"
    _run([
        sys.executable, str(REPO_ROOT / "tools" / "tfq5_knapsack.py"),
        "--model", str(model_dir), "--hessian-dir", str(h_dir),
        "--target-bpw", "2.5", "--mixed-rowblk", "--out", str(plan_path),
    ])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["schema"] == "tfq5-rate-plan-v1"
    assert plan["hessian_used"] is True
    assert abs(plan["achieved_bpw"] - 2.5) <= 0.01
    assert plan["distortion_reduction_pct"] > 20.0

    q_rates = plan["tensors"]["model.layers.0.self_attn.q_proj"]["rowblk_rates"]
    u_rates = plan["tensors"]["model.layers.0.mlp.up_proj"]["rowblk_rates"]
    # Hot row-blocks MUST receive strictly higher rates than cold row-blocks
    assert q_rates[0] > q_rates[3]
    assert u_rates[3] > u_rates[0]
    # Verify half-bit rates (odd rate_x2) are actively used or span >2 distinct steps
    assert len(set(q_rates + u_rates)) >= 3

    # Convert via external --rate-plan vs built-in --target-bpw --mixed-rowblk: MUST BE SHA-256 IDENTICAL!
    out_ext = tmp_path / "out_ext"
    out_int = tmp_path / "out_int"
    out_uni = tmp_path / "out_uni"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(out_ext), "--hessian-dir", str(h_dir), "--rate-plan", str(plan_path), "--eq", "signs"])
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(out_int), "--hessian-dir", str(h_dir), "--target-bpw", "2.5", "--mixed-rowblk", "--eq", "signs"])
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(out_uni), "--hessian-dir", str(h_dir), "--bits", "2.5", "--eq", "signs"])

    assert _sha256_file(out_ext / "tfq5-00001-of-00001.tffp5") == _sha256_file(out_int / "tfq5-00001-of-00001.tffp5")
    _run([str(INSPECT_BIN), "-v", str(out_int)])

    # Real quantized Hessian proxy error MUST beat uniform 2.5 bpw at the EXACT SAME bit budget!
    Wq_m = _dequant_tensor_from_shard(out_int / "tfq5-00001-of-00001.tffp5", out_int / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    Wu_m = _dequant_tensor_from_shard(out_int / "tfq5-00001-of-00001.tffp5", out_int / "pw_v5_tables.bin", "model.layers.0.mlp.up_proj")
    Wq_u = _dequant_tensor_from_shard(out_uni / "tfq5-00001-of-00001.tffp5", out_uni / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    Wu_u = _dequant_tensor_from_shard(out_uni / "tfq5-00001-of-00001.tffp5", out_uni / "pw_v5_tables.bin", "model.layers.0.mlp.up_proj")

    def _herr(W0, Wh, H):
        d = W0.astype(np.float64) - Wh.astype(np.float64)
        return float(np.sum((d @ H.astype(np.float64)) * d))

    err_mixed = _herr(W_q, Wq_m, Hq) + _herr(W_u, Wu_m, Hu)
    err_unif = _herr(W_q, Wq_u, Hq) + _herr(W_u, Wu_u, Hu)
    assert err_mixed < err_unif * 0.70, f"Expected mixed knapsack to beat uniform 2.5b H-err: mixed={err_mixed:.4f} vs unif={err_unif:.4f}"

    # Verify --target-gib works cleanly too
    plan_gib = knap.build_rate_plan(model_dir, target_gib=0.0005, mixed_rowblk=True)
    assert plan_gib["achieved_bpw"] >= 1.5 and plan_gib["achieved_bpw"] <= 5.0


# ============================================================================
# 5. tfq_profiles.py Mixed-Rowblk Manifest & Full/Col-TP/Row-TP Pull
# ============================================================================
def test_profiles_mixed_rowblk_manifest_and_tp_pull(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    Wq = (rng.standard_normal((512, 256)) * 0.04).astype(np.float32)
    Wq[:128] *= 4.0
    Wd = (rng.standard_normal((256, 512)) * 0.04).astype(np.float32)
    Wd[128:] *= 4.0

    model_dir = tmp_path / "m_prof"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
    _write_safetensors(
        model_dir / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F32", Wq),
            "model.layers.0.mlp.down_proj.weight": ("F32", Wd),
        },
    )

    repo_dir = tmp_path / "superrepo"
    _run([str(CONVERT_BIN), "--input", str(model_dir), "--output", str(repo_dir), "--target-bpw", "2.75", "--mixed-rowblk", "--eq", "signs"])

    mf = prof.build_profiles_manifest(repo_dir)
    assert "mixed" in mf["profiles"]
    q_entry = mf["tensors"]["model.layers.0.self_attn.q_proj"]["rates"]["0"]
    assert q_entry["per_rowblk_rate"] is True
    assert len(q_entry["rowblk_rates"]) == 4

    # Full pull + Col-TP / Row-TP 2-rank pull
    full_dir = tmp_path / "pull_full"
    r0_dir = tmp_path / "pull_r0"
    r1_dir = tmp_path / "pull_r1"
    rec_full = prof.pull_profile(str(repo_dir), profile="mixed", out_dir=full_dir)
    rec_r0 = prof.pull_profile(str(repo_dir), profile="mixed", out_dir=r0_dir, node="0/2")
    rec_r1 = prof.pull_profile(str(repo_dir), profile="mixed", out_dir=r1_dir, node="1/2")
    assert rec_full["xxh64_verified"] and rec_r0["xxh64_verified"] and rec_r1["xxh64_verified"]

    for d in (full_dir, r0_dir, r1_dir):
        _run([str(INSPECT_BIN), str(d)])

    # Verify Col-TP (q_proj) concat & Row-TP (down_proj) sum match full dequant & forward!
    wq_full = _dequant_tensor_from_shard(full_dir / rec_full["shard"], full_dir / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    wq_r0 = _dequant_tensor_from_shard(r0_dir / rec_r0["shard"], r0_dir / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    wq_r1 = _dequant_tensor_from_shard(r1_dir / rec_r1["shard"], r1_dir / "pw_v5_tables.bin", "model.layers.0.self_attn.q_proj")
    assert _cosine(np.concatenate([wq_r0, wq_r1], axis=0), wq_full) >= 0.999999

    wd_full = _dequant_tensor_from_shard(full_dir / rec_full["shard"], full_dir / "pw_v5_tables.bin", "model.layers.0.mlp.down_proj")
    wd_r0 = _dequant_tensor_from_shard(r0_dir / rec_r0["shard"], r0_dir / "pw_v5_tables.bin", "model.layers.0.mlp.down_proj")
    wd_r1 = _dequant_tensor_from_shard(r1_dir / rec_r1["shard"], r1_dir / "pw_v5_tables.bin", "model.layers.0.mlp.down_proj")
    assert _cosine(np.concatenate([wd_r0, wd_r1], axis=1), wd_full) >= 0.999999

    if HAS_TORCH:
        l_full = tfq_torch.load_tfq5_shard(str(full_dir / rec_full["shard"]), tables_path=str(full_dir / "pw_v5_tables.bin"))
        l_r0 = tfq_torch.load_tfq5_shard(str(r0_dir / rec_r0["shard"]), tables_path=str(r0_dir / "pw_v5_tables.bin"))
        l_r1 = tfq_torch.load_tfq5_shard(str(r1_dir / rec_r1["shard"]), tables_path=str(r1_dir / "pw_v5_tables.bin"))

        xq = torch.randn(3, 256)
        yq_full = l_full["model.layers.0.self_attn.q_proj"](xq)
        yq_tp = torch.cat([l_r0["model.layers.0.self_attn.q_proj"](xq), l_r1["model.layers.0.self_attn.q_proj"](xq)], dim=-1)
        assert _cosine(yq_tp.numpy(), yq_full.numpy()) >= 0.999999

        xd = torch.randn(3, 512)
        yd_full = l_full["model.layers.0.mlp.down_proj"](xd)
        yd_tp = l_r0["model.layers.0.mlp.down_proj"](xd[:, :256]) + l_r1["model.layers.0.mlp.down_proj"](xd[:, 256:])
        assert _cosine(yd_tp.numpy(), yd_full.numpy()) >= 0.999999

    # Tamper 1 bit in repo shard weight payload -> pull MUST raise TfqIntegrityError
    shard_src = repo_dir / "tfq5-00001-of-00001.tffp5"
    hdr_src, _ = _read_tfp5_index(shard_src)
    raw_s = bytearray(shard_src.read_bytes())
    raw_s[hdr_src["off_weights"] + 17] ^= 0x01
    shard_src.write_bytes(raw_s)
    with pytest.raises(prof.TfqIntegrityError):
        prof.pull_profile(str(repo_dir), profile="mixed", out_dir=tmp_path / "pull_bad")


# ============================================================================
# 6. TFQ5 Frontier MoE Converter: Inkling-2 (NVFP4 + MXFP8), GLM (FP8), FlashNext (BF16)
# ============================================================================
def _make_synthetic_inkling2(root: Path, n_exp: int = 16, H: int = 256, I: int = 256) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5150)
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    ref_mats: dict[str, np.ndarray] = {}

    for lyr, kind in ((0, "NVFP4"), (1, "MXFP8")):
        w13_f = (rng.standard_normal((n_exp, 2 * I, H)) * 0.04).astype(np.float32)
        w2_f = (rng.standard_normal((n_exp, H, I)) * 0.04).astype(np.float32)
        # Differentiate router norms so heat ranking is non-trivial
        rg = (rng.standard_normal((n_exp, H)) * 0.05).astype(np.float32)
        for e in range(n_exp):
            rg[e] *= float(1.0 + 0.1 * ((n_exp - e) % n_exp))
        rb = np.linspace(0.5, -0.5, n_exp, dtype=np.float32)

        pfx = f"model.llm.layers.{lyr}.mlp"
        tensors[f"{pfx}.gate.weight"] = ("BF16", _f32_to_bf16_u16(rg))
        tensors[f"{pfx}.gate.bias"] = ("F32", rb)

        if kind == "NVFP4":
            c13, s13, a13, d13 = _pack_nvfp4_3d(w13_f)
            c2, s2, a2, d2 = _pack_nvfp4_3d(w2_f)
            tensors[f"{pfx}.experts.w13_weight"] = ("U8", c13)
            tensors[f"{pfx}.experts.w13_weight_scale"] = ("F8_E4M3", s13)
            tensors[f"{pfx}.experts.w13_weight_amax"] = ("F32", a13)
            tensors[f"{pfx}.experts.w13_weight_outer_scale_denominator"] = ("F32", d13)
            tensors[f"{pfx}.experts.w2_weight"] = ("U8", c2)
            tensors[f"{pfx}.experts.w2_weight_scale"] = ("F8_E4M3", s2)
            tensors[f"{pfx}.experts.w2_weight_amax"] = ("F32", a2)
            tensors[f"{pfx}.experts.w2_weight_outer_scale_denominator"] = ("F32", d2)
        else:
            c13, s13 = _pack_mxfp8_3d(w13_f)
            c2, s2 = _pack_mxfp8_3d(w2_f)
            tensors[f"{pfx}.experts.w13_weight"] = ("F8_E4M3", c13)
            tensors[f"{pfx}.experts.w13_weight_scale"] = ("U8", s13)
            tensors[f"{pfx}.experts.w2_weight"] = ("F8_E4M3", c2)
            tensors[f"{pfx}.experts.w2_weight_scale"] = ("U8", s2)

        ref_mats[f"L{lyr}_w13"] = w13_f
        ref_mats[f"L{lyr}_w2"] = w2_f

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": "inkling2_loop", "hidden_size": H, "intermediate_size": I, "n_routed_experts": n_exp}) + "\n", encoding="utf-8")
    _write_safetensors(root / "model-00001-of-00001.safetensors", tensors)
    return ref_mats


def _make_synthetic_glm_fp8(root: Path, n_exp: int = 8, H: int = 256, I: int = 256) -> None:
    rng = np.random.default_rng(6260)
    tensors: dict[str, tuple[str, np.ndarray]] = {}
    pfx = "model.language_model.layers.3.mlp"
    rg = (rng.standard_normal((n_exp, H)) * 0.05).astype(np.float32)
    tensors[f"{pfx}.gate.weight"] = ("BF16", _f32_to_bf16_u16(rg))

    def _add_fp8(base: str, W: np.ndarray) -> None:
        R, C = W.shape
        Wblk = W.reshape(R // 128, 128, C // 128, 128)
        sc = np.maximum(np.max(np.abs(Wblk), axis=(1, 3)) / 448.0, 1e-6).astype(np.float32)
        Wn = Wblk / sc[:, None, :, None]
        tensors[f"{base}.weight"] = ("F8_E4M3", _f32_to_e4m3_u8(Wn.reshape(R, C)))
        tensors[f"{base}.weight_scale_inv"] = ("F32", sc)

    for e in range(n_exp):
        Wg = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
        Wg[:128] *= 4.0  # trigger mixed-rowblk variance
        Wu = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
        Wd = (rng.standard_normal((H, I)) * 0.04).astype(np.float32)
        _add_fp8(f"{pfx}.experts.{e}.gate_proj", Wg)
        _add_fp8(f"{pfx}.experts.{e}.up_proj", Wu)
        _add_fp8(f"{pfx}.experts.{e}.down_proj", Wd)

    for pnm, shp in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
        Ws = (rng.standard_normal(shp) * 0.04).astype(np.float32)
        tensors[f"{pfx}.shared_experts.{pnm}.weight"] = ("BF16", _f32_to_bf16_u16(Ws))

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type":"glm5_next"}\n', encoding="utf-8")
    _write_safetensors(root / "model.safetensors", tensors)


def _make_synthetic_flashnext_bf16(root: Path, n_exp: int = 8, H: int = 256, I: int = 256) -> None:
    rng = np.random.default_rng(7370)
    pfx = "language_model.model.layers.0.mlp"
    tensors: dict[str, tuple[str, np.ndarray]] = {
        f"{pfx}.gate.weight": ("BF16", _f32_to_bf16_u16((rng.standard_normal((n_exp, H)) * 0.05).astype(np.float32))),
        f"{pfx}.switch_mlp.gate_proj.weight": ("BF16", _f32_to_bf16_u16((rng.standard_normal((n_exp, I, H)) * 0.04).astype(np.float32))),
        f"{pfx}.switch_mlp.up_proj.weight": ("BF16", _f32_to_bf16_u16((rng.standard_normal((n_exp, I, H)) * 0.04).astype(np.float32))),
        f"{pfx}.switch_mlp.down_proj.weight": ("BF16", _f32_to_bf16_u16((rng.standard_normal((n_exp, H, I)) * 0.04).astype(np.float32))),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text('{"model_type":"qwen4_exp"}\n', encoding="utf-8")
    _write_safetensors(root / "model.safetensors", tensors)


def test_tfq5_moe_converter_all_families_and_pytorch_moe(tmp_path: Path) -> None:
    assert MOE_CONVERT_BIN.is_file(), f"Missing MoE converter {MOE_CONVERT_BIN}"

    # (a) Inkling-2 NVFP4 (L00) + MXFP8 (L01) with 5-tier heat43525
    ink_src = tmp_path / "ink2_src"
    ink_refs = _make_synthetic_inkling2(ink_src, n_exp=16, H=256, I=256)
    ink_out = tmp_path / "ink2_out"
    res = _run([str(MOE_CONVERT_BIN), "--model", str(ink_src), "--out", str(ink_out), "--mode", "heat43525", "--quality", "exact"])
    assert "NVFP4" in res.stdout and "MXFP8" in res.stdout
    # Directory-level inspect must pass across multiple moe_L{ll}.tffp5 layer shards!
    _run([str(INSPECT_BIN), str(ink_out)])

    for lyr in (0, 1):
        sh = ink_out / f"moe_L{lyr:02d}.tffp5"
        assert sh.is_file()
        _run([str(INSPECT_BIN), "-v", str(sh)])
        _, recs = _read_tfp5_index(sh)
        assert len(recs) == 16 * 3
        rates_seen = {t["rate_x2"] for t in recs}
        assert rates_seen == {4, 5, 6, 7, 8}, f"Expected all 5 heat43525 tiers (2.0..4.0 bpw), got {rates_seen}"

        # Verify per-tier weight SNR vs original float32 (hot 4.0b expert > cold 2.0b expert)
        e_rates = {int(t["name"][1:4]): t["rate_x2"] for t in recs if t["name"].endswith(".gate")}
        hot_e = max(e_rates, key=lambda k: e_rates[k])
        cold_e = min(e_rates, key=lambda k: e_rates[k])
        wg_hot_q = _dequant_tensor_from_shard(sh, ink_out / "pw_v5_tables.bin", f"e{hot_e:03d}.gate")
        wg_cold_q = _dequant_tensor_from_shard(sh, ink_out / "pw_v5_tables.bin", f"e{cold_e:03d}.gate")
        snr_hot = _snr_db(ink_refs[f"L{lyr}_w13"][hot_e, 0::2, :], wg_hot_q)
        snr_cold = _snr_db(ink_refs[f"L{lyr}_w13"][cold_e, 0::2, :], wg_cold_q)
        assert snr_hot > snr_cold + 3.0, f"L{lyr:02d} hot({snr_hot:.2f}dB) should beat cold({snr_cold:.2f}dB)"
        assert snr_cold > 10.5, f"L{lyr:02d} cold 2.0b SNR too low: {snr_cold:.2f}dB"

        if HAS_TORCH:
            # Load into PyTorch Tfq5MoE and verify forward vs FP32 reference!
            moe = tfq_moe.Tfq5MoE.from_tfp5_shard(str(sh), tables_path=str(ink_out / "pw_v5_tables.bin"))
            assert moe.num_experts == 16
            assert 2.45 <= moe.avg_bpw() <= 2.75
            x = torch.randn(2, 256)
            topk_ids = torch.tensor([[0, 15], [3, 8]], dtype=torch.long)
            topk_w = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
            y_q = moe.forward_routed(x, topk_ids, topk_w).numpy()

            # Reference SwiGLU using original pre-quantization float32 expert weights
            w13 = ink_refs[f"L{lyr}_w13"]
            w2 = ink_refs[f"L{lyr}_w2"]
            y_ref = np.zeros_like(y_q)
            for bi in range(2):
                for ki in range(2):
                    eid = int(topk_ids[bi, ki])
                    wt = float(topk_w[bi, ki])
                    wg = w13[eid, 0::2, :]
                    wu = w13[eid, 1::2, :]
                    wd = w2[eid]
                    g = x[bi].numpy() @ wg.T
                    u = x[bi].numpy() @ wu.T
                    h = (g / (1.0 + np.exp(-g))) * u
                    y_ref[bi] += wt * (h @ wd.T)
            # 3 cascaded nonlinear matrices at 2.0..4.0 bpw (plus NVFP4 source noise on L00) -> cos > 0.89
            assert _cosine(y_q, y_ref) > 0.89, f"L{lyr:02d} MoE SwiGLU cosine too low: {_cosine(y_q, y_ref):.6f}"

            if torch.backends.mps.is_available():
                moe_mps = moe.to("mps")
                y_mps = moe_mps.forward_routed(x.to("mps"), topk_ids.to("mps"), topk_w.to("mps")).cpu().numpy()
                assert _cosine(y_mps, y_q) >= 0.999999

    # (b) GLM-5.3 FP8 + shared experts + per-projection --proj-bits + --mixed-rowblk + --polish
    glm_src = tmp_path / "glm_src"
    _make_synthetic_glm_fp8(glm_src, n_exp=8, H=256, I=256)
    glm_out = tmp_path / "glm_out"
    _run([
        str(MOE_CONVERT_BIN), "--model", str(glm_src), "--out", str(glm_out),
        "--proj-bits", "2.5,2.5,3.0", "--mixed-rowblk", "--shared-bits", "4.0",
        "--eq", "sinkhorn", "--polish", "--quality", "fast",
    ])
    glm_sh = glm_out / "moe_L03.tffp5"
    _run([str(INSPECT_BIN), "-v", str(glm_sh)])
    _, g_recs = _read_tfp5_index(glm_sh)
    names = {t["name"] for t in g_recs}
    assert {"e000.gate", "e000.up", "e000.down", "shared.gate", "shared.up", "shared.down"}.issubset(names)
    assert any(t["per_rowblk_rate"] for t in g_recs), "Expected FLAG_PER_ROWBLK_RATE on hot-row gate_proj"

    # (c) FlashNext BF16 stacked 3D + --down-boost + --eq sinkhorn
    fn_src = tmp_path / "fn_src"
    _make_synthetic_flashnext_bf16(fn_src, n_exp=8, H=256, I=256)
    fn_out = tmp_path / "fn_out"
    _run([
        str(MOE_CONVERT_BIN), "--model", str(fn_src), "--out", str(fn_out),
        "--mode", "heat43525", "--down-boost", "--eq", "sinkhorn", "--quality", "fast",
    ])
    fn_sh = fn_out / "moe_L00.tffp5"
    _run([str(INSPECT_BIN), "-v", str(fn_sh)])
    _, f_recs = _read_tfp5_index(fn_sh)
    by_nm = {t["name"]: t for t in f_recs}
    assert by_nm["e000.down"]["rate_x2"] == min(10, by_nm["e000.gate"]["rate_x2"] + 1)


# ============================================================================
# 7. Deterministic Cross-Platform Metal == CUDA SHA-256 Matrix
# ============================================================================
def compute_v41_hashes() -> dict[str, str]:
    """Produce deterministic SHA-256 hashes covering mixed-rowblk, polish, knapsack, and MoE."""
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="tfq5_v41_hash_") as td:
        root = Path(td)
        # 1. Mixed-rowblk ALL 8 rates [3..10] + Sinkhorn + 2-step polish
        rng = np.random.default_rng(4242)
        W = (rng.standard_normal((1024, 512)) * 0.04).astype(np.float32)
        for br in range(8):
            W[br * 128 : (br + 1) * 128] *= float(1.0 + 0.6 * br)
        m1 = root / "m1"
        m1.mkdir()
        (m1 / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
        _write_safetensors(m1 / "model.safetensors", {"t0.weight": ("F32", W)})
        p1 = root / "p1.json"
        p1.write_text(json.dumps({"schema": "tfq5-rate-plan-v1", "tensors": {"t0": {"mixed_rowblk": True, "rate_x2": 0, "rowblk_rates": [3, 4, 5, 6, 7, 8, 9, 10]}}}), encoding="utf-8")
        o1 = root / "o1"
        _run([str(CONVERT_BIN), "--input", str(m1), "--output", str(o1), "--rate-plan", str(p1), "--eq", "sinkhorn", "--quality", "fast"])
        out["mixed_all8_sinkhorn_polish_fast"] = _sha256_file(o1 / "tfq5-00001-of-00001.tffp5")

        # 2. Knapsack + Mixed-rowblk + Hessian LDLQ + 2-step polish (exact!)
        rng2 = np.random.default_rng(2026)
        W2 = (rng2.standard_normal((512, 256)) * 0.03).astype(np.float32)
        W2[:128] *= 5.0
        X2 = rng2.standard_normal((128, 256)).astype(np.float64)
        X2[:, :32] *= 6.0
        H2 = ((X2.T @ X2) / 128.0 + 1e-3 * np.eye(256)).astype(np.float32)
        m2, h2, o2 = root / "m2", root / "h2", root / "o2"
        m2.mkdir(); h2.mkdir()
        (m2 / "config.json").write_text('{"model_type":"llama"}\n', encoding="utf-8")
        _write_safetensors(m2 / "model.safetensors", {"layer0.weight": ("F32", W2)})
        _write_safetensors(h2 / "hessians.safetensors", {"layer0.weight": ("F32", H2)})
        _run([str(CONVERT_BIN), "--input", str(m2), "--output", str(o2), "--hessian-dir", str(h2), "--target-bpw", "2.5", "--mixed-rowblk", "--eq", "signs", "--quality", "exact"])
        out["knapsack_mixed_ldlq_polish_exact"] = _sha256_file(o2 / "tfq5-00001-of-00001.tffp5")

        # 3. Inkling-2 MoE (L00 NVFP4 + L01 MXFP8) heat43525 exact
        ink_s, ink_o = root / "ink_s", root / "ink_o"
        _make_synthetic_inkling2(ink_s, n_exp=16, H=256, I=256)
        _run([str(MOE_CONVERT_BIN), "--model", str(ink_s), "--out", str(ink_o), "--mode", "heat43525", "--quality", "exact"])
        out["moe_inkling2_nvfp4_heat43525_exact"] = _sha256_file(ink_o / "moe_L00.tffp5")
        out["moe_inkling2_mxfp8_heat43525_exact"] = _sha256_file(ink_o / "moe_L01.tffp5")

        # 4. GLM FP8 MoE mixed-rowblk + sinkhorn + polish fast
        glm_s, glm_o = root / "glm_s", root / "glm_o"
        _make_synthetic_glm_fp8(glm_s, n_exp=8, H=256, I=256)
        _run([str(MOE_CONVERT_BIN), "--model", str(glm_s), "--out", str(glm_o), "--proj-bits", "2.5,2.5,3.0", "--mixed-rowblk", "--eq", "sinkhorn", "--polish", "--quality", "fast"])
        out["moe_glm_fp8_mixed_polish_fast"] = _sha256_file(glm_o / "moe_L03.tffp5")
    return out


# Verified 100% SHA-256 byte-identical on Apple Silicon Metal and NVIDIA CUDA (sm_121).
GOLDEN_V41_CROSS_PLATFORM_SHA256: dict[str, str] = {
    "knapsack_mixed_ldlq_polish_exact": "2a328b1507b09c30eeb18cab333f771e363cd954b1a570d5f817d38392b245cc",
    "mixed_all8_sinkhorn_polish_fast": "f7966d97ed91fbba6516fd3d6637de464a31babb339382ccba21639a0b47f71c",
    "moe_glm_fp8_mixed_polish_fast": "ede0b20dadee96d7d142e767dead4ef70ec0b83c94f215b35afab5319956df59",
    "moe_inkling2_mxfp8_heat43525_exact": "e30dcaeb8a895105535ffd1b58b47da717ff62957af3997c2c4564a7c1a71620",
    "moe_inkling2_nvfp4_heat43525_exact": "add84717c859e4efa4daad22b5a3a1b58c6dec4ed2859752dc3646a0fa64e8c5",
}


def test_v41_cross_platform_sha256_golden() -> None:
    """Assert 100% Metal == CUDA bit-identity on mixed-rowblk, knapsack, polish, and MoE."""
    got = compute_v41_hashes()
    for k, exp in GOLDEN_V41_CROSS_PLATFORM_SHA256.items():
        assert got[k] == exp, f"Cross-platform SHA-256 mismatch for {k}: got {got[k]}, expected {exp}"


def main() -> int:
    if "--print-hashes" in sys.argv:
        hashes = compute_v41_hashes()
        print(json.dumps(hashes, indent=2, sort_keys=True))
        return 0
    return pytest.main([__file__, "-v"])


if __name__ == "__main__":
    raise SystemExit(main())
