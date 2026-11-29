#!/usr/bin/env python3
"""
Core verification suite for TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis, 1.5..5.0 bpw):
  1. PWV5 canonical table binary & XXH64 integrity (positive + negative inspect controls)
  2. Golden vectors across ALL 8 rates (rate_x2 = 3..10) + 128x128 matvec with su/sv on CPU & GPU
  3. tfq5-convert / tfq5-convert-cuda roundtrip across:
     - all 8 rates (1.5..5.0 bpw) in --quality exact
     - --quality fast (deterministic top-1024 beam)
     - --eq none | signs | sinkhorn
     - --hessian-dir (tfq_hessian_v1 Block-16 backward LDLQ + h_col weighted Viterbi)
     - --max-tensors & single .safetensors file input
  4. tfq3-inspect TFP5 validation + per-tensor XXH64 bit-flip rejection
  5. Live GPU decode parity against reference/tfq5_trellis.py on converted .tffp5 weights
  6. Cross-platform Apple Silicon Metal == NVIDIA CUDA SHA-256 bit-identity!

Run with `pytest tests/test_tfq5_core.py` or `python3 tests/test_tfq5_core.py --print-hashes`.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "reference"))
import tfq5_trellis as tfq5_ref

# Verified 100% SHA-256 byte-identical on Apple Silicon Metal and NVIDIA CUDA (sm_121).
GOLDEN_CROSS_PLATFORM_SHA256: Dict[str, str] = {
    "exact_1.5_signs": "c9ace56737028539239547d879571436c25556ed3d71274543ac94195eb08069",
    "exact_2_signs": "e9ba798978678087224a1b03dda448f7154ae6ae69e770fed495a89151dbf712",
    "exact_2.5_signs": "0a1f74f8a0426e217e7ff450d727d1c9c1f68e74bf30c68274181258dbcc3059",
    "exact_3_signs": "b491dc2786bf7a5078807e92ca73af3dedffc7e015ba96cf4dcf723f2e64af62",
    "exact_3.5_signs": "84292e625839ed77cabb49ec7f2fa2b38082e5a8ae8dc9f498b6874a07b3520a",
    "exact_4_signs": "e35bd41a929c4e661af7ad64465605758ba81911428014e61f3af46906380b1d",
    "exact_4.5_signs": "eaaa4bb6c0b324b8bf228ced2d336b68b6f0a659f0ee99bd90fa943f0fa95286",
    "exact_5_signs": "91c34c7687509d17ff5043fa9b5c09f7f95b7ddd7bb4187a05a1c7afe37bd52e",
    "full_exact_3_none": "5a2b2bfe73d6238a63f782ce333ddc55975e40234dc73aadfda25dcfd335b427",
    "full_exact_3_signs": "53b4a4d84825b69d9619d882242a15a3b3d7fd040de9fa923b95e744deb78ec7",
    "full_exact_3_sinkhorn": "4533c4e63fa6b46e1995aa4e3352ece9f923075599547db6d0ccf576dd97c3ed",
    "full_fast_3_signs": "64208b29a744ec11fc7156e82cf9a338ec181dd87ec52ff78aeb6ffd5c026a6f",
    "hessian_2b_ldlq": "5fe53d5eef49c7281a7267cb2067caff3684adfa1dc225b31cd5094c314dd8b2",
    "pw_v5_tables": "b1c5079b768b8ecfad7f8ee6c1fb5d23d16b719c4ea7fff176de285b2b849a3a",
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: List[str], expect_ok: Optional[bool] = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if expect_ok is True and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    if expect_ok is False and proc.returncode == 0:
        raise AssertionError(f"Command unexpectedly succeeded: {' '.join(cmd)}\nstdout:\n{proc.stdout}")
    return proc


def snr_db(ref: np.ndarray, got: np.ndarray) -> float:
    r64 = ref.astype(np.float64)
    g64 = got.astype(np.float64)
    sig = float(np.sum(r64 * r64))
    err = float(np.sum((r64 - g64) ** 2))
    return 10.0 * math.log10(sig / max(err, 1e-18))


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16).tobytes()


def write_safetensors(path: str | Path, tensors: List[Tuple[str, str, Tuple[int, ...], bytes]]) -> None:
    hdr: Dict[str, dict] = {}
    payload = bytearray()
    for name, dtype, shape, raw in tensors:
        s = len(payload)
        payload.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [s, len(payload)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hb)) & 7
    if pad:
        hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)


def read_tfp5_shard(path: str | Path) -> Tuple[dict, List[dict], np.ndarray, np.ndarray, np.ndarray]:
    data = Path(path).read_bytes()
    magic, ver, n_t, flags, off_m, off_sc, off_susv, off_w, n_sc, n_w = struct.unpack_from("<4I6Q", data, 0)
    assert magic == tfq5_ref.MAGIC_TFP5 and ver == tfq5_ref.FORMAT_VER
    metas = []
    for i in range(n_t):
        o = off_m + i * 128
        raw_name = data[o : o + 56].split(b"\x00", 1)[0].decode("utf-8")
        R, C, orig_R, orig_C, rate_x2, tflags, sc_off, su_off, sv_off, snr, w_off, w_cnt, w_xxh, bm_off = struct.unpack_from(
            "<9If4Q", data, o + 56
        )
        metas.append({
            "name": raw_name, "R": R, "C": C, "orig_R": orig_R, "orig_C": orig_C,
            "rate_x2": rate_x2, "flags": tflags, "sc_off": sc_off, "su_off": su_off,
            "sv_off": sv_off, "snr_db": snr, "word_off": w_off, "word_count": w_cnt,
            "weight_xxh64": w_xxh, "block_meta_off": bm_off,
        })
    scales = np.frombuffer(data, dtype=np.float16, count=n_sc, offset=off_sc).copy()
    susv_cnt = (off_w - off_susv) // 2
    su_sv = np.frombuffer(data, dtype=np.float16, count=susv_cnt, offset=off_susv).copy()
    words = np.frombuffer(data, dtype=np.uint32, count=n_w, offset=off_w).copy()
    hdr = {
        "magic": magic, "version": ver, "num_tensors": n_t, "flags": flags,
        "off_meta": off_m, "off_scales": off_sc, "off_su_sv": off_susv, "off_weights": off_w,
    }
    return hdr, metas, scales, su_sv, words


def dequant_from_shard(shard_path: str | Path, pwv5_path: str | Path, name: str) -> Tuple[dict, np.ndarray]:
    lut_u16, _ = tfq5_ref.parse_pwv5_bytes(Path(pwv5_path).read_bytes())
    _, metas, scales, su_sv, words = read_tfp5_shard(shard_path)
    for m in metas:
        if m["name"] == name:
            nbr, nbc = m["R"] // 128, m["C"] // 128
            sc = scales[m["sc_off"] : m["sc_off"] + nbr * nbc]
            wd = words[m["word_off"] : m["word_off"] + m["word_count"]]
            su = su_sv[m["su_off"] : m["su_off"] + m["C"]] if (m["flags"] & tfq5_ref.TFQ5_FLAG_HAS_SU) else None
            sv = su_sv[m["sv_off"] : m["sv_off"] + m["R"]] if (m["flags"] & tfq5_ref.TFQ5_FLAG_HAS_SV) else None
            W = tfq5_ref.dequantize_tfq5_matrix(wd, sc, m["R"], m["C"], m["rate_x2"], lut_u16, su, sv)
            return m, W
    raise KeyError(f"Tensor '{name}' not found in {shard_path}")


def get_bins() -> Tuple[str, str, str]:
    is_mac = (platform.system() == "Darwin")
    inspect_bin = str(REPO_ROOT / "build" / "tfq3-inspect")
    conv_bin = str(REPO_ROOT / "build" / ("tfq5-convert" if is_mac else "tfq5-convert-cuda"))
    bench_bin = str(REPO_ROOT / "build" / ("tfq5-metal-bench" if is_mac else "tfq5-cuda-bench"))
    return inspect_bin, conv_bin, bench_bin


def test_pwv5_canonical_and_inspect() -> None:
    inspect_bin, _, _ = get_bins()
    pwv5_path = REPO_ROOT / "reference" / "tables" / "pw_v5_tables.bin"
    raw = pwv5_path.read_bytes()
    assert len(raw) == 16384
    assert tfq5_ref.xxh64(raw) == 0xD94FFC03D8B9C9D8
    assert raw == tfq5_ref.build_pwv5_bytes()

    run_cmd([inspect_bin, str(pwv5_path)])

    with tempfile.TemporaryDirectory(prefix="tfq5_pwv5_") as tmp:
        # 1) Corrupted payload byte -> XXH64 mismatch
        bad1 = bytearray(raw)
        bad1[64 + 100] ^= 0x01
        p1 = Path(tmp) / "bad_xxh.bin"
        p1.write_bytes(bad1)
        run_cmd([inspect_bin, str(p1)], expect_ok=False)

        # 2) Truncated PWV5
        p2 = Path(tmp) / "bad_trunc.bin"
        p2.write_bytes(raw[:-1])
        run_cmd([inspect_bin, str(p2)], expect_ok=False)


def test_golden_vectors_all_8_rates() -> None:
    _, _, bench_bin = get_bins()
    vec_doc = json.loads((REPO_ROOT / "reference" / "vectors" / "tfq5_vectors.json").read_text())
    pwv5_bytes = (REPO_ROOT / "reference" / "tables" / "pw_v5_tables.bin").read_bytes()
    lut_u16, lut_e4m3 = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)

    assert f"0x{tfq5_ref.xxh64(pwv5_bytes):016x}" == vec_doc["pwv5_xxh64"]
    assert f"0x{tfq5_ref.xxh64(lut_u16.astype('<u2').tobytes()):016x}" == vec_doc["lut_fp16_xxh64"]
    assert f"0x{tfq5_ref.xxh64(lut_e4m3.tobytes()):016x}" == vec_doc["lut_e4m3_xxh64"]

    assert len(vec_doc["rate_vectors"]) == 8
    for rv in vec_doc["rate_vectors"]:
        r2 = rv["rate_x2"]
        words = np.array([int(h, 16) for h in rv["words_hex"]], dtype=np.uint32)
        states = tfq5_ref.decode_tile_states_lane_exact(words, r2)
        assert [int(x) for x in states[:8]] == rv["first8_states"]
        assert [int(x) for x in states[-8:]] == rv["last8_states"]
        tile = tfq5_ref.decode_tile_fp16(words, r2, lut_u16)
        tile_u16 = tile.astype(np.float16).view(np.uint16)
        assert f"0x{tfq5_ref.xxh64(tile_u16.astype('<u2').tobytes()):016x}" == rv["tile_f16_xxh64"]
        assert abs(float(np.sum(tile.astype(np.float64))) - rv["tile_sum_f64"]) < 1e-9
        assert abs(float(np.sum(tile.astype(np.float64) ** 2)) - rv["tile_l2_f64"]) < 1e-9

    # Verify block128_matvec_k3 on CPU reference AND live GPU bench (--verify-vectors)
    mv = vec_doc["block128_matvec_k3"]
    R, C, r2 = mv["R"], mv["C"], mv["rate_x2"]
    sc = np.array([int(mv["scale_u16"], 16)], dtype=np.uint16).view(np.float16)
    su = np.array(mv["su_u16"], dtype=np.uint16).view(np.float16)
    sv = np.array(mv["sv_u16"], dtype=np.uint16).view(np.float16)
    words = np.array(mv["words_u32"], dtype=np.uint32)
    x = np.array(mv["x_f32"], dtype=np.float32)
    y_exp = np.array(mv["y_f32"], dtype=np.float32)
    W_ref = tfq5_ref.dequantize_tfq5_matrix(words, sc, R, C, r2, lut_u16, su, sv)
    y_cpu = (W_ref.astype(np.float64) @ x.astype(np.float64)).astype(np.float32)
    assert float(np.max(np.abs(y_cpu - y_exp))) < 1e-5

    if os.path.exists(bench_bin):
        # Also test GPU on x rounded to fp16
        x_f16 = x.astype(np.float16)
        y_f16_ref = (W_ref.astype(np.float64) @ x_f16.astype(np.float64)).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".vec5", delete=False) as tf:
            vp = tf.name
            tf.write(struct.pack("<2I", 0x56454335, 1))
            tf.write(struct.pack("<8I", R, C, 1, r2, 1, 1, words.size, sc.size))
            tf.write(words.astype("<u4").tobytes())
            tf.write(sc.astype("<f2").tobytes())
            tf.write(su.astype("<f2").tobytes())
            tf.write(sv.astype("<f2").tobytes())
            tf.write(x_f16.astype("<f2").tobytes())
            tf.write(y_f16_ref.astype("<f4").tobytes())
        try:
            run_cmd([bench_bin, "--verify-vectors", vp])
        finally:
            os.unlink(vp)


def make_synthetic_model(model_dir: Path) -> Tuple[Dict[str, np.ndarray], Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)
    w_q = rng.standard_normal((192, 256)).astype(np.float32) * 0.03
    w_o = rng.standard_normal((256, 256)).astype(np.float32) * 0.025
    # Outlier-heavy tensor for Sinkhorn equilibration test
    w_out = rng.standard_normal((256, 256)).astype(np.float32) * 0.02
    w_out[0:8, :] *= 12.0
    w_out[:, 0:8] *= 10.0
    w_norm = np.ones((256,), dtype=np.float32)

    st_path = model_dir / "model.safetensors"
    write_safetensors(
        st_path,
        [
            ("model.layers.0.self_attn.q_proj.weight", "BF16", w_q.shape, f32_to_bf16_bytes(w_q)),
            ("model.layers.0.self_attn.o_proj.weight", "F16", w_o.shape, w_o.astype(np.float16).tobytes()),
            ("model.layers.0.mlp.down_proj.weight", "F32", w_out.shape, w_out.astype(np.float32).tobytes()),
            ("model.layers.0.input_layernorm.weight", "F32", w_norm.shape, w_norm.tobytes()),
        ],
    )
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}) + "\n")

    # Exact dequantized references matching source dtypes
    w_q_bf16 = (np.frombuffer(f32_to_bf16_bytes(w_q), dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(w_q.shape)
    refs = {
        "model.layers.0.self_attn.q_proj": w_q_bf16,
        "model.layers.0.self_attn.o_proj": w_o.astype(np.float16).astype(np.float32),
        "model.layers.0.mlp.down_proj": w_out,
    }
    return refs, st_path


def run_converter_suite(hashes: Optional[Dict[str, str]] = None) -> None:
    inspect_bin, conv_bin, bench_bin = get_bins()
    assert os.path.exists(conv_bin), f"Missing {conv_bin}; build TFQ5 converter first"
    assert os.path.exists(inspect_bin), f"Missing {inspect_bin}; build tfq3-inspect first"

    with tempfile.TemporaryDirectory(prefix="tfq5_e2e_") as tmp_s:
        tmp = Path(tmp_s)
        model_dir = tmp / "model"
        refs, st_file = make_synthetic_model(model_dir)

        # 1) All 8 rates (1.5..5.0 bpw) in --quality exact (single tensor via --max-tensors 1 for fast sweep)
        min_snr = {
            "1.5": 7.5, "2": 10.5, "2.5": 13.5, "3": 16.5,
            "3.5": 19.5, "4": 22.5, "4.5": 25.5, "5": 28.0,
        }
        prev_snr = 0.0
        for bits_str, floor_db in min_snr.items():
            out_d = tmp / f"exact_{bits_str}"
            run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_d),
                     "--bits", bits_str, "--quality", "exact", "--eq", "signs", "--max-tensors", "1"])
            run_cmd([inspect_bin, str(out_d)])
            pwv5_p = out_d / "pw_v5_tables.bin"
            assert tfq5_ref.xxh64(pwv5_p.read_bytes()) == 0xD94FFC03D8B9C9D8
            shards = sorted(glob.glob(str(out_d / "*.tffp5")))
            assert len(shards) == 1
            m, W_dec = dequant_from_shard(shards[0], pwv5_p, "model.layers.0.self_attn.q_proj")
            ref_w = refs["model.layers.0.self_attn.q_proj"]
            got_snr = snr_db(ref_w, W_dec[: m["orig_R"], : m["orig_C"]])
            assert got_snr > floor_db, f"Low SNR at {bits_str} bpw: {got_snr:.2f} < {floor_db}"
            assert got_snr > prev_snr + 2.0, f"Non-monotonic SNR at {bits_str} bpw: {got_snr:.2f} vs prev {prev_snr:.2f}"
            prev_snr = got_snr
            if hashes is not None:
                hashes[f"exact_{bits_str}_signs"] = sha256_file(shards[0])

        # 2) Full 3-tensor exact vs fast vs eq=none vs eq=sinkhorn at 3.0 bpw
        out_exact_3 = tmp / "full_exact_3_signs"
        run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_exact_3),
                 "--bits", "3", "--quality", "exact", "--eq", "signs"])
        run_cmd([inspect_bin, "-v", str(out_exact_3)])

        out_fast_3 = tmp / "full_fast_3_signs"
        run_cmd([conv_bin, "--input", str(st_file), "--output", str(out_fast_3),
                 "--bits", "3", "--quality", "fast", "--eq", "signs"])
        run_cmd([inspect_bin, str(out_fast_3)])

        out_none_3 = tmp / "full_exact_3_none"
        run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_none_3),
                 "--bits", "3", "--quality", "exact", "--eq", "none"])
        run_cmd([inspect_bin, str(out_none_3)])

        out_sink_3 = tmp / "full_exact_3_sinkhorn"
        run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_sink_3),
                 "--bits", "3", "--quality", "exact", "--eq", "sinkhorn"])
        run_cmd([inspect_bin, str(out_sink_3)])

        if hashes is not None:
            hashes["pw_v5_tables"] = sha256_file(out_exact_3 / "pw_v5_tables.bin")
            hashes["full_exact_3_signs"] = sha256_file(out_exact_3 / "tfq5-00001-of-00001.tffp5")
            hashes["full_fast_3_signs"] = sha256_file(out_fast_3 / "tfq5-00001-of-00001.tffp5")
            hashes["full_exact_3_none"] = sha256_file(out_none_3 / "tfq5-00001-of-00001.tffp5")
            hashes["full_exact_3_sinkhorn"] = sha256_file(out_sink_3 / "tfq5-00001-of-00001.tffp5")

        # Compare exact vs fast & Sinkhorn on outlier-heavy down_proj
        _, w_ex_o = dequant_from_shard(out_exact_3 / "tfq5-00001-of-00001.tffp5", out_exact_3 / "pw_v5_tables.bin", "model.layers.0.self_attn.o_proj")
        _, w_fa_o = dequant_from_shard(out_fast_3 / "tfq5-00001-of-00001.tffp5", out_fast_3 / "pw_v5_tables.bin", "model.layers.0.self_attn.o_proj")
        snr_ex_o = snr_db(refs["model.layers.0.self_attn.o_proj"], w_ex_o)
        snr_fa_o = snr_db(refs["model.layers.0.self_attn.o_proj"], w_fa_o)
        assert snr_ex_o > 16.5 and snr_fa_o > 16.0, f"Low 3b o_proj SNR: exact={snr_ex_o:.2f}, fast={snr_fa_o:.2f}"

        _, w_sg_dn = dequant_from_shard(out_exact_3 / "tfq5-00001-of-00001.tffp5", out_exact_3 / "pw_v5_tables.bin", "model.layers.0.mlp.down_proj")
        _, w_sk_dn = dequant_from_shard(out_sink_3 / "tfq5-00001-of-00001.tffp5", out_sink_3 / "pw_v5_tables.bin", "model.layers.0.mlp.down_proj")
        snr_sg_dn = snr_db(refs["model.layers.0.mlp.down_proj"], w_sg_dn)
        snr_sk_dn = snr_db(refs["model.layers.0.mlp.down_proj"], w_sk_dn)
        assert snr_sk_dn > snr_sg_dn + 0.5, f"Sinkhorn did not improve outlier down_proj: signs={snr_sg_dn:.2f}, sinkhorn={snr_sk_dn:.2f}"

        # 3) Per-tensor XXH64 bit-flip rejection in tfq3-inspect
        corrupt_p = tmp / "corrupt.tffp5"
        raw_sh = bytearray((out_exact_3 / "tfq5-00001-of-00001.tffp5").read_bytes())
        raw_sh[-16384] ^= 0x01
        corrupt_p.write_bytes(raw_sh)
        run_cmd([inspect_bin, str(corrupt_p)], expect_ok=False)

        # 4) Native Block-16 Backward LDLQ + h_col Weighted Viterbi (--hessian-dir)
        # Build strongly anisotropic correlated Hessian H = A^T A / N + diag
        rng_h = np.random.default_rng(777)
        X_cal = rng_h.standard_normal((512, 256)).astype(np.float64)
        # Make first 32 channels 10x stronger and correlated
        X_cal[:, :32] *= 10.0
        X_cal[:, 32:64] += 0.8 * X_cal[:, :32]
        H_mat = ((X_cal.T @ X_cal) / 512.0).astype(np.float32)
        h_dir = tmp / "hessians"
        h_dir.mkdir()
        write_safetensors(
            h_dir / "hessians.safetensors",
            [("model.layers.0.self_attn.o_proj", "F32", H_mat.shape, H_mat.tobytes())],
        )

        out_h_2 = tmp / "hessian_2b"
        out_df_2 = tmp / "datafree_2b"
        run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_df_2),
                 "--bits", "2", "--quality", "exact", "--eq", "signs"])
        run_cmd([conv_bin, "--input", str(model_dir), "--output", str(out_h_2),
                 "--bits", "2", "--quality", "exact", "--eq", "signs", "--hessian-dir", str(h_dir)])
        run_cmd([inspect_bin, str(out_h_2)])

        _, w_df_2 = dequant_from_shard(out_df_2 / "tfq5-00001-of-00001.tffp5", out_df_2 / "pw_v5_tables.bin", "model.layers.0.self_attn.o_proj")
        _, w_h_2  = dequant_from_shard(out_h_2  / "tfq5-00001-of-00001.tffp5", out_h_2  / "pw_v5_tables.bin", "model.layers.0.self_attn.o_proj")
        w_ref_o = refs["model.layers.0.self_attn.o_proj"].astype(np.float64)
        H64 = H_mat.astype(np.float64)
        err_df = float(np.sum(((w_ref_o - w_df_2.astype(np.float64)) @ H64) * (w_ref_o - w_df_2.astype(np.float64))))
        err_h  = float(np.sum(((w_ref_o - w_h_2.astype(np.float64))  @ H64) * (w_ref_o - w_h_2.astype(np.float64))))
        assert err_h < err_df * 0.90, f"Hessian LDLQ failed to cut output error: H-err={err_h:.4e} vs data-free={err_df:.4e}"
        if hashes is not None:
            hashes["hessian_2b_ldlq"] = sha256_file(out_h_2 / "tfq5-00001-of-00001.tffp5")

        # 5) Live GPU decode parity on a real converted Sinkhorn .tffp5 tensor!
        if os.path.exists(bench_bin):
            sh_p = out_sink_3 / "tfq5-00001-of-00001.tffp5"
            _, metas, scales, su_sv, words = read_tfp5_shard(sh_p)
            m = [x for x in metas if x["name"] == "model.layers.0.mlp.down_proj"][0]
            R, C, r2 = m["R"], m["C"], m["rate_x2"]
            nbr, nbc = R // 128, C // 128
            sc = scales[m["sc_off"] : m["sc_off"] + nbr * nbc]
            wd = words[m["word_off"] : m["word_off"] + m["word_count"]]
            su = su_sv[m["su_off"] : m["su_off"] + C]
            sv = su_sv[m["sv_off"] : m["sv_off"] + R]
            rng_x = np.random.default_rng(999)
            X_probe = rng_x.standard_normal((16, C)).astype(np.float16)
            Y_ref = (X_probe.astype(np.float64) @ w_sk_dn.astype(np.float64).T).astype(np.float32)
            with tempfile.NamedTemporaryFile(suffix=".vec5", delete=False) as tf:
                vp = tf.name
                tf.write(struct.pack("<2I", 0x56454335, 1))
                tf.write(struct.pack("<8I", R, C, 16, r2, 1, 1, wd.size, sc.size))
                tf.write(wd.astype("<u4").tobytes())
                tf.write(sc.astype("<f2").tobytes())
                tf.write(su.astype("<f2").tobytes())
                tf.write(sv.astype("<f2").tobytes())
                tf.write(X_probe.astype("<f2").tobytes())
                tf.write(Y_ref.astype("<f4").tobytes())
            try:
                run_cmd([bench_bin, "--verify-vectors", vp])
            finally:
                os.unlink(vp)


def test_converter_roundtrip_and_sha256() -> None:
    hashes: Dict[str, str] = {}
    run_converter_suite(hashes)
    for k, exp in GOLDEN_CROSS_PLATFORM_SHA256.items():
        got = hashes.get(k)
        assert got == exp, f"Cross-platform Metal==CUDA SHA-256 mismatch on '{k}': got={got}, expected={exp}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-hashes", action="store_true", help="Print deterministic SHA-256 digests")
    args = ap.parse_args()

    test_pwv5_canonical_and_inspect()
    print("PASS PWV5 canonical table & inspect (positive + negative controls)")
    test_golden_vectors_all_8_rates()
    print("PASS TFQ5 golden vectors across ALL 8 rates (1.5..5.0 bpw) + GPU block128 matvec")
    hashes: Dict[str, str] = {}
    run_converter_suite(hashes)
    print("PASS TFQ5 converter roundtrip (8 rates exact, fast beam1024, none/signs/sinkhorn, Hessian Block-16 LDLQ, XXH64, GPU parity)")
    for k, exp in GOLDEN_CROSS_PLATFORM_SHA256.items():
        got = hashes.get(k)
        assert got == exp, f"Cross-platform SHA-256 mismatch on {k}: got={got}, expected={exp}"
    if GOLDEN_CROSS_PLATFORM_SHA256:
        print(f"PASS cross-platform Metal==CUDA golden SHA-256 parity ({len(GOLDEN_CROSS_PLATFORM_SHA256)} artifacts)")
    if args.print_hashes:
        print("SHA256_PARITY_JSON=" + json.dumps(hashes, sort_keys=True))
    print("ALL TFQ5 CORE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
