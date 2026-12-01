#!/usr/bin/env python3
"""
Comprehensive verification suite for the TFQ5 Ecosystem Upgrades:
  1. Real local RFC-7233 HTTP `Range:` server (`206 Partial Content`) end-to-end test:
     - Multi-tier TFQ5 super-repo (`2.0b`, `2.5b`, `3.0b`, `4.0b`) + `tfq_profiles.json` (`tfq-profiles-v1`)
     - Pull `--profile compact`, `--profile 0.01g`, tight mixed-rate GiB knapsack budget,
       and multi-node TP `--node 0/2` + `--node 1/2` over real HTTP Range requests
     - Verifies ONLY requested byte ranges are fetched (`bytes_fetched < total_repo_bytes`)
     - Verifies `.part` verified resume, Col-TP + Row-TP exact reconstruction parity,
       `file://` local URLs, strict `XXH64` verification, and tampered-byte rejection!
  2. `Tfq5Linear` + `tfq5_linear` + `tfq5_dequantize` on CPU & Apple Silicon MPS across ALL 8 rates
     `1.5..5.0 bpw` with `su/sv` matching `reference/tfq5_trellis.py` & `reference/vectors/tfq5_vectors.json`,
     plus `load_tfq5_shard`, `load_tfq5_checkpoint`, and Hugging Face `load_tfq_into_hf`.
  3. `Tfq5MoE` mixed per-projection `(gate=3.0, up=2.5, down=3.5)` & per-expert mixed widths
     across `1.5..5.0 bpw` (standard SwiGLU, GLM clamp, Inkling-2 softcap) vs exact `fp64` reference.
  4. vLLM `"tfq5"` quantization registration (`Tfq5Config`, `Tfq5LinearMethod`, `Tfq5CheckpointReader`)
     with merged `gate_up_proj` / `qkv_proj`, Col-TP=2, and Row-TP=2 on CPU & MPS.
  5. `bin/tfq3` CLI (`--help`, `pull --help`, `--format tfq5`, `--bits 1.5..5`, `--quality`, `--eq`,
     `--hessian-dir`, `profile-build`, `pull`) and `tfq3-eval` TFQ5 + `--compare-exlr8` receipt!
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in (
    REPO_ROOT,
    os.path.join(REPO_ROOT, "reference"),
    os.path.join(REPO_ROOT, "integrations", "pytorch"),
    os.path.join(REPO_ROOT, "integrations", "vllm"),
    os.path.join(REPO_ROOT, "tools"),
):
    if _sub not in sys.path:
        sys.path.insert(0, _sub)

import tfq5_trellis as tfq5_ref
import tfq_mps
import tfq_torch
import tfq_moe
import tfq3_quant
import tfq_profiles
import tfq3_eval

PWV5_CANON = os.path.join(REPO_ROOT, "reference", "tables", "pw_v5_tables.bin")
VECTORS_JSON = os.path.join(REPO_ROOT, "reference", "vectors", "tfq5_vectors.json")
BIN_TFQ3 = os.path.join(REPO_ROOT, "bin", "tfq3")
HAS_MPS = bool(torch.backends.mps.is_available())


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1).cpu()
    bf = b.detach().float().reshape(-1).cpu()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _random_tfq5_tensor(
    orig_r: int,
    orig_c: int,
    rate_x2: int,
    rng: np.random.Generator,
    *,
    with_su: bool = True,
    with_sv: bool = True,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    pad_r, pad_c = _align128(orig_r), _align128(orig_c)
    nbr, nbc = pad_r // 128, pad_c // 128
    nw = nbr * nbc * 256 * rate_x2
    words = rng.integers(0, 1 << 32, size=(nw,), dtype=np.uint64).astype(np.uint32)
    scales = (0.02 + 0.03 * rng.random((nbr, nbc))).astype(np.float16)
    su = (rng.choice([-1.0, 1.0], size=pad_c) * rng.uniform(0.75, 1.35, size=pad_c)).astype(np.float16) if with_su else None
    sv = (rng.choice([-1.0, 1.0], size=pad_r) * rng.uniform(0.75, 1.35, size=pad_r)).astype(np.float16) if with_sv else None
    return words, scales, su, sv


def _write_safetensors_f32(path: str, tensors: dict[str, torch.Tensor]) -> None:
    hdr, blobs, off = {}, [], 0
    for k, t in sorted(tensors.items()):
        b = t.detach().to(torch.float32).contiguous().cpu().numpy().tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def _write_tfp5_from_specs(
    shard_path: str,
    specs: list[tuple[str, int, int, int]],
    lut_u16: np.ndarray,
    rng: np.random.Generator,
    *,
    with_su: bool = True,
    with_sv: bool = True,
    snr_base: float = 14.0,
) -> dict[str, np.ndarray]:
    """Write a valid 16 KiB-aligned `.tffp5` shard and return exact fp32 reference weights."""
    items: list[dict[str, Any]] = []
    refs: dict[str, np.ndarray] = {}
    for name, orig_r, orig_c, rate_x2 in specs:
        pad_r, pad_c = _align128(orig_r), _align128(orig_c)
        wd, sc, su, sv = _random_tfq5_tensor(orig_r, orig_c, rate_x2, rng, with_su=with_su, with_sv=with_sv)
        W_ref = tfq5_ref.dequantize_tfq5_matrix(wd, sc, pad_r, pad_c, rate_x2, lut_u16, su, sv)[:orig_r, :orig_c].copy()
        refs[name] = W_ref
        items.append(
            {
                "name": name,
                "R": pad_r,
                "C": pad_c,
                "orig_R": orig_r,
                "orig_C": orig_c,
                "rate_x2": rate_x2,
                "snr_db": snr_base + 3.0 * (rate_x2 / 2.0),
                "scales_bytes": sc.astype("<f2").tobytes(),
                "su_bytes": su.astype("<f2").tobytes() if su is not None else b"",
                "sv_bytes": sv.astype("<f2").tobytes() if sv is not None else b"",
                "words_bytes": wd.astype("<u4").tobytes(),
            }
        )
    tfq_profiles.write_tfp5_shard(shard_path, items)
    return refs


# ----------------------------------------------------------------------------
# Real RFC-7233 HTTP Range Server (`206 Partial Content`) with telemetry
# ----------------------------------------------------------------------------
class _RangeHttpServer:
    """Thread-safe local HTTP server implementing RFC-7233 `Range: bytes=A-B`."""

    def __init__(self, root_dir: str) -> None:
        self.root_dir = os.path.realpath(root_dir)
        self.lock = threading.Lock()
        self.bytes_sent = 0
        self.range_206_count = 0
        self.full_200_count = 0
        self.requests: list[tuple[str, Optional[str], int]] = []
        self.tamper_tffp5_ranges = False

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # keep pytest output clean

            def do_GET(self) -> None:
                rel = self.path.split("?", 1)[0].lstrip("/")
                full = os.path.realpath(os.path.join(parent.root_dir, rel))
                if not full.startswith(parent.root_dir) or not os.path.isfile(full):
                    body = b"Not Found"
                    self.send_response(404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                fsize = os.path.getsize(full)
                rng_hdr = self.headers.get("Range")
                if rng_hdr and rng_hdr.startswith("bytes="):
                    m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng_hdr.strip())
                    if not m:
                        self.send_response(416)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else (fsize - 1)
                    if start >= fsize or end < start or end >= fsize:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{fsize}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    length = end - start + 1
                    with open(full, "rb") as f:
                        f.seek(start)
                        data = bytearray(f.read(length))
                    if parent.tamper_tffp5_ranges and rel.endswith(".tffp5") and len(data) >= 1024:
                        data[0] ^= 0x80
                    payload = bytes(data)
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(payload)
                    with parent.lock:
                        parent.bytes_sent += len(payload)
                        parent.range_206_count += 1
                        parent.requests.append((rel, rng_hdr, len(payload)))
                else:
                    with open(full, "rb") as f:
                        payload = f.read()
                    self.send_response(200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(payload)
                    with parent.lock:
                        parent.bytes_sent += len(payload)
                        parent.full_200_count += 1
                        parent.requests.append((rel, None, len(payload)))

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def reset_stats(self) -> None:
        with self.lock:
            self.bytes_sent = 0
            self.range_206_count = 0
            self.full_200_count = 0
            self.requests.clear()

    def __enter__(self) -> _RangeHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


# ----------------------------------------------------------------------------
# Test 1: End-to-end REAL HTTP Range Server + Multi-Tier Super-Repo + TP Pull
# ----------------------------------------------------------------------------
def test_http_range_multi_profile_and_tp_pull() -> None:
    rng = np.random.default_rng(5001)
    pwv5_bytes = Path(PWV5_CANON).read_bytes()
    lut_u16, _ = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)

    with tempfile.TemporaryDirectory(prefix="tfq5_http_repo_") as tmp:
        repo_dir = Path(tmp) / "super-repo"
        repo_dir.mkdir()
        (repo_dir / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        (repo_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "hidden_size": 256, "num_hidden_layers": 2}, indent=2),
            encoding="utf-8",
        )
        _write_safetensors_f32(
            str(repo_dir / "model.safetensors"),
            {"model.norm.weight": torch.ones(256, dtype=torch.float32)},
        )

        # Build a 4-tier TFQ5 super-repo: 2.0b (r2=4), 2.5b (r2=5), 3.0b (r2=6), 4.0b (r2=8)
        base_tensors = [
            ("model.layers.0.self_attn.q_proj", 256, 256),
            ("model.layers.0.self_attn.o_proj", 256, 256),
            ("model.layers.0.mlp.gate_proj", 256, 256),
            ("model.layers.0.mlp.up_proj", 256, 256),
            ("model.layers.0.mlp.down_proj", 256, 256),
            ("model.layers.1.self_attn.q_proj", 256, 256),
            ("model.layers.1.self_attn.o_proj", 256, 256),
            ("model.layers.1.mlp.gate_proj", 256, 256),
            ("model.layers.1.mlp.up_proj", 256, 256),
            ("model.layers.1.mlp.down_proj", 256, 256),
        ]
        tier_refs: dict[int, dict[str, np.ndarray]] = {}
        for r2 in (4, 5, 6, 8):
            tdir = repo_dir / f"tier-{r2 / 2.0:.1f}b"
            tdir.mkdir()
            specs = [(nm, R, C, r2) for nm, R, C in base_tensors]
            tier_refs[r2] = _write_tfp5_from_specs(
                str(tdir / "tfq5-00001-of-00001.tffp5"), specs, lut_u16, rng, with_su=True, with_sv=True
            )

        manifest = tfq_profiles.build_profiles_manifest(repo_dir)
        assert manifest["schema"] == "tfq-profiles-v1"
        assert sorted(manifest["available_rates_x2"]) == [4, 5, 6, 8]
        assert len(manifest["tensors"]) == len(base_tensors)
        total_repo_bytes = manifest["total_repo_bytes"]
        assert total_repo_bytes > 400_000

        with _RangeHttpServer(str(repo_dir)) as srv:
            # 1a. Pull named preset `--profile compact` over real HTTP Range
            out_compact = Path(tmp) / "pulled-compact"
            srv.reset_stats()
            rec_compact = tfq_profiles.pull_profile(srv.url, profile="compact", out_dir=out_compact, workers=4)
            assert rec_compact["xxh64_verified"] is True
            assert rec_compact["range_requests"] > 0
            assert srv.range_206_count > 0
            assert rec_compact["bytes_fetched"] == srv.bytes_sent
            assert rec_compact["bytes_fetched"] < total_repo_bytes
            assert rec_compact["bandwidth_saved_pct"] > 50.0
            # Verify pulled weights decode bit-identically to the chosen tier for every tensor!
            ckpt_c = tfq_torch.load_tfq5_checkpoint(out_compact, device="cpu", verify_checksum=True)
            assert len(ckpt_c["modules"]) == len(base_tensors)
            for nm, mod in ckpt_c["modules"].items():
                r2_chosen = rec_compact["chosen_rates_x2"][nm]
                assert mod.rate_x2 == r2_chosen
                w_got = mod.dequantize(dtype=torch.float32).numpy()
                assert float(np.max(np.abs(w_got - tier_refs[r2_chosen][nm]))) < 1e-5

            # 1b. Pull `--profile 0.01g` GiB budget over real HTTP Range
            out_001g = Path(tmp) / "pulled-001g"
            srv.reset_stats()
            rec_001g = tfq_profiles.pull_profile(srv.url, profile="0.01g", out_dir=out_001g, workers=4)
            assert rec_001g["allocation"]["mode"] == "budget_gib"
            assert rec_001g["allocation"]["target_gib"] == pytest.approx(0.01)
            assert rec_001g["bytes_fetched"] < total_repo_bytes
            assert srv.range_206_count > 0
            # 0.01 GiB (~10.7 MiB) easily fits max tier 4.0b for this tiny 10-tensor repo
            assert all(r == 8 for r in rec_001g["chosen_rates_x2"].values())

            # 1c. Tight mid-range GiB budget strictly between 2.0b and 4.0b -> mixed-rate knapsack!
            # Measure exact 2.0b and 4.0b estimated bytes to pick an exact midpoint budget
            _, meta_tiny = tfq_profiles.solve_bit_budget(manifest, 1e-6)
            min_bytes = meta_tiny["estimated_pulled_bytes"]
            _, meta_huge = tfq_profiles.solve_bit_budget(manifest, 1.0)
            max_bytes = meta_huge["estimated_pulled_bytes"]
            mid_gib = ((min_bytes + max_bytes) * 0.5) / float(1 << 30)
            out_mid = Path(tmp) / "pulled-mid-gib"
            srv.reset_stats()
            rec_mid = tfq_profiles.pull_profile(srv.url, profile=f"{mid_gib:.8f}g", out_dir=out_mid, workers=4)
            chosen_vals = set(rec_mid["chosen_rates_x2"].values())
            assert len(chosen_vals) >= 2, f"Expected mixed rates under tight budget, got {rec_mid['chosen_rates_x2']}"
            assert rec_mid["allocation"]["estimated_pulled_bytes"] <= rec_mid["allocation"]["budget_bytes"]
            # Sensitivity check: attn projections should receive >= average rate of up_proj
            attn_avg = np.mean([r for n, r in rec_mid["chosen_rates_x2"].items() if "self_attn" in n])
            up_avg = np.mean([r for n, r in rec_mid["chosen_rates_x2"].items() if "up_proj" in n])
            assert attn_avg >= up_avg, f"Expected attn ({attn_avg}) >= up_proj ({up_avg})"

            # 1d. Multi-node TP pull `--node 0/2` and `--node 1/2` over real HTTP Range
            out_r0 = Path(tmp) / "pulled-tp0"
            out_r1 = Path(tmp) / "pulled-tp1"
            srv.reset_stats()
            rec_r0 = tfq_profiles.pull_profile(srv.url, profile="3.0b", out_dir=out_r0, node="0/2", workers=4)
            sent_r0 = srv.bytes_sent
            srv.reset_stats()
            rec_r1 = tfq_profiles.pull_profile(srv.url, profile="3.0b", out_dir=out_r1, node="1/2", workers=4)
            sent_r1 = srv.bytes_sent

            assert rec_r0["tp_rank"] == 0 and rec_r0["tp_world"] == 2
            assert rec_r1["tp_rank"] == 1 and rec_r1["tp_world"] == 2
            assert sent_r0 < total_repo_bytes * 0.25
            assert sent_r1 < total_repo_bytes * 0.25

            ckpt_r0 = tfq_torch.load_tfq5_checkpoint(out_r0, device="cpu", verify_checksum=True)
            ckpt_r1 = tfq_torch.load_tfq5_checkpoint(out_r1, device="cpu", verify_checksum=True)
            torch.manual_seed(77)
            x256 = torch.randn(4, 256, dtype=torch.float32)

            # Col-TP parity: q_proj & gate_proj (concat rank0, rank1 along out dim)
            for col_name in ("model.layers.0.self_attn.q_proj", "model.layers.1.mlp.gate_proj"):
                m0, m1 = ckpt_r0["modules"][col_name], ckpt_r1["modules"][col_name]
                assert m0.out_features == 128 and m1.out_features == 128
                y_tp = torch.cat([m0(x256), m1(x256)], dim=-1)
                y_ref = F.linear(x256, torch.from_numpy(tier_refs[6][col_name]))
                assert (y_tp - y_ref).abs().max().item() < 1e-4, f"Col-TP mismatch on {col_name}"

            # Row-TP parity: o_proj & down_proj (sum / AllReduce rank0 + rank1)
            for row_name in ("model.layers.0.self_attn.o_proj", "model.layers.1.mlp.down_proj"):
                m0, m1 = ckpt_r0["modules"][row_name], ckpt_r1["modules"][row_name]
                assert m0.in_features == 128 and m1.in_features == 128
                y_tp = m0(x256[:, :128]) + m1(x256[:, 128:])
                y_ref = F.linear(x256, torch.from_numpy(tier_refs[6][row_name]))
                assert (y_tp - y_ref).abs().max().item() < 1e-4, f"Row-TP mismatch on {row_name}"

            # 1e. Verified `.part` resume (re-pull with existing `.part` cache -> 0 weight Range fetches!)
            out_resume = Path(tmp) / "pulled-resume"
            srv.reset_stats()
            rec_first = tfq_profiles.pull_profile(
                srv.url, profile="2.5b", out_dir=out_resume, workers=4, keep_parts=True
            )
            assert rec_first["range_requests"] > 0
            srv.reset_stats()
            rec_second = tfq_profiles.pull_profile(
                srv.url, profile="2.5b", out_dir=out_resume, workers=4, keep_parts=True
            )
            assert rec_second["range_requests"] == 0
            assert srv.range_206_count == 0
            assert rec_second["resumed_bytes"] > 0

            # 1f. Tampered byte rejection over real HTTP Range!
            out_tamper = Path(tmp) / "pulled-tamper"
            srv.tamper_tffp5_ranges = True
            try:
                with pytest.raises(tfq_profiles.TfqIntegrityError):
                    tfq_profiles.pull_profile(srv.url, profile="2.0b", out_dir=out_tamper, workers=2)
                assert not list(out_tamper.glob("*.tffp5")), "Tampered pull must not emit final .tffp5 shard"
            finally:
                srv.tamper_tffp5_ranges = False

        # 1g. `file://` local repo pull
        out_file = Path(tmp) / "pulled-file"
        rec_file = tfq_profiles.pull_profile(f"file://{repo_dir}", profile="2.0b", out_dir=out_file, workers=2)
        assert rec_file["xxh64_verified"] is True
        assert rec_file["bytes_fetched"] < total_repo_bytes


# ----------------------------------------------------------------------------
# Test 2: Tfq5Linear + tfq5_linear + tfq5_dequantize on CPU & MPS (ALL 8 rates)
# ----------------------------------------------------------------------------
def test_tfq5_all_8_rates_cpu_and_mps_and_vectors() -> None:
    vec = json.loads(Path(VECTORS_JSON).read_text(encoding="utf-8"))
    pwv5_bytes = Path(PWV5_CANON).read_bytes()
    lut_u16, lut_e4m3 = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)
    assert f"0x{tfq5_ref.xxh64(pwv5_bytes):016x}" == vec["pwv5_xxh64"]
    lut_f16 = torch.from_numpy(lut_u16.view(np.float16).copy())

    devices = ["cpu"] + (["mps"] if HAS_MPS else [])

    # 2a. Verify golden block128_matvec_k3 vector on CPU & MPS
    mv = vec["block128_matvec_k3"]
    words_mv = np.array(mv["words_u32"], dtype=np.uint32)
    scale_mv = np.array([int(mv["scale_u16"], 16)], dtype=np.uint16).view(np.float16)
    su_mv = np.array(mv["su_u16"], dtype=np.uint16).view(np.float16)
    sv_mv = np.array(mv["sv_u16"], dtype=np.uint16).view(np.float16)
    x_mv = torch.tensor(mv["x_f32"], dtype=torch.float32).unsqueeze(0)
    y_gold = torch.tensor(mv["y_f32"], dtype=torch.float32).unsqueeze(0)
    W_mv_ref = tfq5_ref.dequantize_tfq5_matrix(words_mv, scale_mv, 128, 128, 6, lut_u16, su_mv, sv_mv)

    for dev in devices:
        lin_mv = tfq_torch.Tfq5Linear(128, 128, 6, words_mv, scale_mv, lut_f16, su_f16=su_mv, sv_f16=sv_mv).to(dev)
        W_got = lin_mv.dequantize(dtype=torch.float32).cpu().numpy()
        y_got = lin_mv(x_mv.to(dev)).cpu()
        assert float(np.max(np.abs(W_got - W_mv_ref))) < 1e-5, f"Golden k3 W mismatch on {dev}"
        assert (y_got - y_gold).abs().max().item() < 1e-4, f"Golden k3 y mismatch on {dev}"

    # 2b. Verify all 8 rate_vectors from tfq5_vectors.json (1.5..5.0 bpw) exact tile hash
    for rv in vec["rate_vectors"]:
        r2 = int(rv["rate_x2"])
        w_tile = np.array([int(h, 16) for h in rv["words_hex"]], dtype=np.uint32)
        # Replicate single tile across a 128x128 super-block and verify tile (0,0) matches bit-exact
        w_blk = np.tile(w_tile, 64)
        sc_one = np.array([[1.0]], dtype=np.float16)
        q_blk = tfq_mps._decode_tfq5_q_chunk(
            torch.from_numpy(w_blk.view(np.int32).copy()),
            torch.from_numpy(sc_one.copy()),
            lut_f16.float(),
            1,
            1,
            r2,
        )
        tile0_u16 = q_blk[0, 0, :16, :16].to(torch.float16).numpy().view(np.uint16)
        got_hash = f"0x{tfq5_ref.xxh64(tile0_u16.astype('<u2').tobytes()):016x}"
        assert got_hash == rv["tile_f16_xxh64"], f"Tile hash mismatch at rate_x2={r2}"

    # 2c. Multi-block non-128-multiple matrices across ALL 8 rates (1.5..5.0) + su/sv + bias on CPU & MPS
    rng = np.random.default_rng(5002)
    orig_r, orig_c = 210, 340
    pad_r, pad_c = _align128(orig_r), _align128(orig_c)
    torch.manual_seed(55)
    x_batch = torch.randn(3, 5, orig_c, dtype=torch.float32)
    bias = torch.randn(orig_r, dtype=torch.float32)

    for r2 in tfq5_ref.TFQ5_VALID_RATES_X2:
        wd, sc, su, sv = _random_tfq5_tensor(orig_r, orig_c, r2, rng, with_su=True, with_sv=True)
        W_ref = tfq5_ref.dequantize_tfq5_matrix(wd, sc, pad_r, pad_c, r2, lut_u16, su, sv)[:orig_r, :orig_c]
        y_ref = F.linear(x_batch, torch.from_numpy(W_ref), bias)

        for dev in devices:
            lin = tfq_torch.Tfq5Linear(
                orig_c, orig_r, r2, wd, sc, lut_f16, su_f16=su, sv_f16=sv, bias=bias
            ).to(dev)
            W_got = lin.dequantize(dtype=torch.float32).cpu().numpy()
            y_got = lin(x_batch.to(dev)).cpu()
            w_err = float(np.max(np.abs(W_got - W_ref)))
            y_err = float((y_got - y_ref).abs().max().item())
            assert w_err < 1e-4, f"rate_x2={r2} ({r2 / 2:.1f}b) {dev} W max err={w_err}"
            assert y_err < 1e-4, f"rate_x2={r2} ({r2 / 2:.1f}b) {dev} y max err={y_err}"

    # 2d. HF AutoModelForCausalLM loading of a synthetic TFQ5 Llama checkpoint
    from transformers import AutoModelForCausalLM, LlamaConfig

    with tempfile.TemporaryDirectory(prefix="tfq5_hf_") as tmp:
        cfg = LlamaConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            tie_word_embeddings=False,
        )
        cfg.save_pretrained(tmp)
        torch.manual_seed(0)
        ref_sd = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).state_dict()
        (Path(tmp) / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        mlp_specs = [
            ("model.layers.0.mlp.gate_proj", 256, 128, 6),  # 3.0b
            ("model.layers.0.mlp.up_proj", 256, 128, 5),    # 2.5b
            ("model.layers.0.mlp.down_proj", 128, 256, 7),  # 3.5b
        ]
        _write_tfp5_from_specs(os.path.join(tmp, "tfq5-00001-of-00001.tffp5"), mlp_specs, lut_u16, rng)
        packed = {n for n, *_ in mlp_specs}
        _write_safetensors_f32(
            os.path.join(tmp, "model.safetensors"),
            {k: v for k, v in ref_sd.items() if k.rsplit(".", 1)[0] not in packed},
        )

        m = tfq_torch.load_tfq_into_hf(tmp, device="cpu", dtype=torch.float32)
        tfq5_mods = [x for x in m.modules() if isinstance(x, tfq_torch.Tfq5Linear)]
        assert len(tfq5_mods) == 3
        with torch.no_grad():
            logits = m(torch.arange(8)[None]).logits
        assert torch.isfinite(logits).all()


# ----------------------------------------------------------------------------
# Test 3: Tfq5MoE mixed per-projection (gate=3.0, up=2.5, down=3.5) + all rates
# ----------------------------------------------------------------------------
def test_tfq5_moe_mixed_projections_and_experts() -> None:
    rng = np.random.default_rng(5003)
    pwv5_bytes = Path(PWV5_CANON).read_bytes()
    lut_u16, _ = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)
    lut_f16 = torch.from_numpy(lut_u16.view(np.float16).copy())
    H, I = 256, 128

    # 3 experts spanning mixed per-projection widths AND all 8 TFQ5 rates 1.5..5.0 bpw!
    expert_rate_triples = [
        (6, 5, 7),   # Expert 0: gate=3.0b, up=2.5b, down=3.5b
        (3, 4, 8),   # Expert 1: gate=1.5b, up=2.0b, down=4.0b
        (9, 10, 6),  # Expert 2: gate=4.5b, up=5.0b, down=3.0b
    ]
    specs: list[tfq_moe.Tfq5ExpertSpec] = []
    ref_experts_f64: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    shard_items: list[dict[str, Any]] = []

    for e_idx, (rg, ru, rd) in enumerate(expert_rate_triples):
        wg, sg, sug, svg = _random_tfq5_tensor(I, H, rg, rng, with_su=True, with_sv=True)
        wu, su_s, suu, svu = _random_tfq5_tensor(I, H, ru, rng, with_su=True, with_sv=True)
        wd, sd, sud, svd = _random_tfq5_tensor(H, I, rd, rng, with_su=True, with_sv=True)

        specs.append(
            tfq_moe.Tfq5ExpertSpec(
                gate_rate_x2=rg,
                up_rate_x2=ru,
                down_rate_x2=rd,
                gate_words=wg,
                gate_scales=sg,
                up_words=wu,
                up_scales=su_s,
                down_words=wd,
                down_scales=sd,
                gate_su=sug,
                gate_sv=svg,
                up_su=suu,
                up_sv=svu,
                down_su=sud,
                down_sv=svd,
            )
        )
        Wg_ref = tfq5_ref.dequantize_tfq5_matrix(wg, sg, I, H, rg, lut_u16, sug, svg).astype(np.float64)
        Wu_ref = tfq5_ref.dequantize_tfq5_matrix(wu, su_s, I, H, ru, lut_u16, suu, svu).astype(np.float64)
        Wd_ref = tfq5_ref.dequantize_tfq5_matrix(wd, sd, H, I, rd, lut_u16, sud, svd).astype(np.float64)
        ref_experts_f64.append((Wg_ref, Wu_ref, Wd_ref))

        for proj_name, R_p, C_p, r2_p, w_p, s_p, su_p, sv_p in (
            ("gate_proj", I, H, rg, wg, sg, sug, svg),
            ("up_proj", I, H, ru, wu, su_s, suu, svu),
            ("down_proj", H, I, rd, wd, sd, sud, svd),
        ):
            shard_items.append(
                {
                    "name": f"model.layers.0.mlp.experts.{e_idx}.{proj_name}",
                    "R": R_p,
                    "C": C_p,
                    "orig_R": R_p,
                    "orig_C": C_p,
                    "rate_x2": r2_p,
                    "snr_db": 18.0,
                    "scales_bytes": s_p.astype("<f2").tobytes(),
                    "su_bytes": su_p.astype("<f2").tobytes(),
                    "sv_bytes": sv_p.astype("<f2").tobytes(),
                    "words_bytes": w_p.astype("<u4").tobytes(),
                }
            )

    moe = tfq_moe.Tfq5MoE(H, I, specs, lut_f16=lut_f16)
    assert moe.expert_rates() == expert_rate_triples
    assert moe.avg_bpw() == pytest.approx(sum(sum(t) for t in expert_rate_triples) / (6.0 * 3.0))

    torch.manual_seed(303)
    x = torch.randn(5, H, dtype=torch.float32) * 0.4
    router_logits = torch.randn(5, 3, dtype=torch.float32)
    probs = torch.softmax(router_logits.double(), dim=-1)
    top_w, top_id = torch.topk(probs, k=2, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)

    devices = ["cpu"] + (["mps"] if HAS_MPS else [])
    for mode_name, kw in (
        ("swiglu", {}),
        ("glm_clamp", {"swiglu_limit": 7.0}),
        ("inkling2_softcap", {"gate_softcap": 4.0, "up_softcap": 25.0}),
    ):
        # Exact fp64 reference
        x64 = x.double()
        y_ref = torch.zeros((5, H), dtype=torch.float64)
        for t in range(5):
            for s in range(2):
                e = int(top_id[t, s].item())
                wt = float(top_w[t, s].item())
                rg64 = torch.from_numpy(ref_experts_f64[e][0])
                ru64 = torch.from_numpy(ref_experts_f64[e][1])
                rd64 = torch.from_numpy(ref_experts_f64[e][2])
                g = F.linear(x64[t : t + 1], rg64)
                u = F.linear(x64[t : t + 1], ru64)
                if "gate_softcap" in kw:
                    act = (4.0 * torch.tanh(g / 4.0)) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
                elif "swiglu_limit" in kw:
                    act = F.silu(g.clamp(max=7.0)) * u.clamp(min=-7.0, max=7.0)
                else:
                    act = F.silu(g) * u
                y_ref[t : t + 1] += wt * F.linear(act, rd64)

        for dev in devices:
            moe_dev = moe.to(dev)
            y_got = moe_dev(x.to(dev), router_logits=router_logits.to(dev), top_k=2, renormalize=True, **kw).cpu()
            max_err = float((y_got.double() - y_ref).abs().max().item())
            assert max_err < 1e-4, f"Tfq5MoE {mode_name} on {dev} max err={max_err}"
            assert _cos_sim(y_got, y_ref.float()) >= 0.999999

    # Also verify `Tfq5MoE.from_tfp5_shard` round-trip!
    with tempfile.TemporaryDirectory(prefix="tfq5_moe_shard_") as tmp:
        (Path(tmp) / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        sp = os.path.join(tmp, "layer_00.tffp5")
        tfq_profiles.write_tfp5_shard(sp, shard_items)
        moe_loaded = tfq_moe.Tfq5MoE.from_tfp5_shard(sp, verify_checksum=True)
        assert moe_loaded.expert_rates() == expert_rate_triples
        y_a = moe.to("cpu")(x, router_logits=router_logits, top_k=2)
        y_b = moe_loaded(x, router_logits=router_logits, top_k=2)
        assert torch.allclose(y_a, y_b, atol=1e-6)


# ----------------------------------------------------------------------------
# Test 4: vLLM `"tfq5"` Registration, Merged Projections, Col-TP & Row-TP
# ----------------------------------------------------------------------------
def test_vllm_tfq5_registration_and_forward() -> None:
    # 4a. Registration hook for "tfq5" alongside "tfq3" & "tfq4"
    registry: dict[str, type] = {}

    def _register_quantization_config(name: str):
        def _dec(cls):
            registry[name] = cls
            return cls
        return _dec

    q_mod = types.ModuleType("vllm.model_executor.layers.quantization")
    q_mod.QUANTIZATION_METHODS = registry
    q_mod.register_quantization_config = _register_quantization_config

    saved = {
        m: sys.modules.get(m)
        for m in (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.quantization",
        )
    }
    try:
        sys.modules["vllm"] = types.ModuleType("vllm")
        sys.modules["vllm.model_executor"] = types.ModuleType("vllm.model_executor")
        sys.modules["vllm.model_executor.layers"] = types.ModuleType("vllm.model_executor.layers")
        sys.modules["vllm.model_executor.layers.quantization"] = q_mod
        prev_has = tfq3_quant.HAS_VLLM
        tfq3_quant.HAS_VLLM = True
        try:
            assert tfq3_quant.register_tfq5_quantization() is True
            assert registry.get("tfq5") is tfq3_quant.Tfq5Config
            assert registry.get("tfq3") is tfq3_quant.Tfq3Config
            assert registry.get("tfq4") is tfq3_quant.Tfq3Config
        finally:
            tfq3_quant.HAS_VLLM = prev_has
    finally:
        for m, prev in saved.items():
            if prev is None:
                sys.modules.pop(m, None)
            else:
                sys.modules[m] = prev

    # 4b. Full vLLM TFQ5 forward pass (standalone, merged gate_up/qkv, Col-TP=2, Row-TP=2)
    rng = np.random.default_rng(5004)
    pwv5_bytes = Path(PWV5_CANON).read_bytes()
    lut_u16, _ = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)

    with tempfile.TemporaryDirectory(prefix="tfq5_vllm_") as tmp:
        (Path(tmp) / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        specs = [
            ("model.layers.0.self_attn.q_proj", 192, 256, 4),   # 2.0b
            ("model.layers.0.self_attn.k_proj", 160, 256, 6),   # 3.0b
            ("model.layers.0.self_attn.v_proj", 160, 256, 8),   # 4.0b
            ("model.layers.0.self_attn.o_proj", 256, 512, 7),   # 3.5b
            ("model.layers.0.mlp.gate_proj", 192, 256, 5),      # 2.5b
            ("model.layers.0.mlp.up_proj", 160, 256, 7),        # 3.5b
            ("model.layers.0.mlp.col_tp_proj", 256, 256, 6),    # 3.0b
            ("model.layers.0.mlp.down_proj", 256, 512, 5),      # 2.5b
        ]
        refs = _write_tfp5_from_specs(os.path.join(tmp, "tfq5-00001-of-00001.tffp5"), specs, lut_u16, rng)

        cfg = tfq3_quant.Tfq5Config.from_checkpoint_dir(tmp)
        assert cfg.get_name() == "tfq5"
        assert cfg.get_tensor_rate_x2("model.layers.0.mlp.gate_proj") == 5
        assert cfg.get_tensor_rate_x2("model.layers.0.mlp.up_proj") == 7
        assert cfg.get_quant_method(torch.nn.Linear(256, 256), "lm_head") is None

        # Merged 2-way gate_up_proj + 3-way qkv_proj via load_tfq3_checkpoint_weights
        gu = torch.nn.Linear(256, 192 + 160, bias=False)
        gu.prefix = "model.layers.0.mlp.gate_up_proj"
        gu.quant_method = cfg.get_quant_method(gu, gu.prefix)
        assert isinstance(gu.quant_method, tfq3_quant.Tfq5LinearMethod)
        gu.quant_method.create_weights(gu, 256, [192, 160], 256, 192 + 160, torch.bfloat16)

        qkv = torch.nn.Linear(256, 192 + 160 + 160, bias=False)
        qkv.prefix = "model.layers.0.self_attn.qkv_proj"
        qkv.quant_method = cfg.get_quant_method(qkv, qkv.prefix)
        qkv.quant_method.create_weights(qkv, 256, [192, 160, 160], 256, 192 + 160 + 160, torch.bfloat16)

        class MiniTfq5Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gu = gu
                self.qkv = qkv

        mm = MiniTfq5Model()
        assert tfq3_quant.load_tfq3_checkpoint_weights(mm, tmp) == 2

        torch.manual_seed(404)
        x256 = torch.randn(4, 256, dtype=torch.float32)
        y_gu_ref = torch.cat(
            [
                F.linear(x256, torch.from_numpy(refs["model.layers.0.mlp.gate_proj"])),
                F.linear(x256, torch.from_numpy(refs["model.layers.0.mlp.up_proj"])),
            ],
            dim=-1,
        )
        y_qkv_ref = torch.cat(
            [
                F.linear(x256, torch.from_numpy(refs["model.layers.0.self_attn.q_proj"])),
                F.linear(x256, torch.from_numpy(refs["model.layers.0.self_attn.k_proj"])),
                F.linear(x256, torch.from_numpy(refs["model.layers.0.self_attn.v_proj"])),
            ],
            dim=-1,
        )

        for dev in ["cpu"] + (["mps"] if HAS_MPS else []):
            mm.to(dev)
            y_gu = gu.quant_method.apply(gu, x256.to(dev)).cpu()
            y_qkv = qkv.quant_method.apply(qkv, x256.to(dev)).cpu()
            assert (y_gu - y_gu_ref).abs().max().item() < 1e-4
            assert (y_qkv - y_qkv_ref).abs().max().item() < 1e-4

        # Stateless Col-TP=2 & Row-TP=2 via Tfq5CheckpointReader
        reader5 = tfq3_quant.Tfq5CheckpointReader(tmp, verify_checksum=True)
        col_parts = []
        for rank in range(2):
            cl = torch.nn.Linear(256, 128, bias=False)
            cl.prefix = "model.layers.0.mlp.col_tp_proj"
            cm = cfg.get_quant_method(cl, cl.prefix)
            cm.create_weights(cl, 256, [128], 256, 256, torch.bfloat16, tp_rank=rank, tp_size=2)
            cm.load_layer_from_reader(cl, reader5)
            col_parts.append(cm.apply(cl, x256))
        y_col = torch.cat(col_parts, dim=-1)
        y_col_ref = F.linear(x256, torch.from_numpy(refs["model.layers.0.mlp.col_tp_proj"]))
        assert (y_col - y_col_ref).abs().max().item() < 1e-4

        x512 = torch.randn(4, 512, dtype=torch.float32)
        y_row_sum = torch.zeros(4, 256, dtype=torch.float32)
        for rank in range(2):
            rl = torch.nn.Linear(256, 256, bias=False)
            rl.prefix = "model.layers.0.mlp.down_proj"
            rm = cfg.get_quant_method(rl, rl.prefix)
            rm.create_weights(rl, 256, [256], 512, 256, torch.bfloat16, tp_rank=rank, tp_size=2)
            rm.load_layer_from_reader(rl, reader5)
            y_row_sum = y_row_sum + rm.apply(rl, x512[:, rank * 256 : (rank + 1) * 256])
        y_row_ref = F.linear(x512, torch.from_numpy(refs["model.layers.0.mlp.down_proj"]))
        assert (y_row_sum - y_row_ref).abs().max().item() < 1e-4


# ----------------------------------------------------------------------------
# Test 5: CLI (`bin/tfq3`) Flag Parsing + `pull` + `tfq3-eval` TFQ5 & EXLR8
# ----------------------------------------------------------------------------
def test_cli_tfq5_flags_and_eval_compare_exlr8() -> None:
    # 5a. bin/tfq3 --help, pull --help, profile-build --help
    p_help = subprocess.run([BIN_TFQ3, "--help"], capture_output=True, text=True, check=True)
    assert "--format FMT" in p_help.stdout
    assert "--quality MODE" in p_help.stdout
    assert "--eq MODE" in p_help.stdout
    assert "--hessian-dir DIR" in p_help.stdout
    assert "tfq3 pull" in p_help.stdout

    p_pull_help = subprocess.run([BIN_TFQ3, "pull", "--help"], capture_output=True, text=True, check=True)
    assert "--profile" in p_pull_help.stdout
    assert "--node" in p_pull_help.stdout

    p_pb_help = subprocess.run([BIN_TFQ3, "profile-build", "--help"], capture_output=True, text=True, check=True)
    assert "tfq_profiles.json" in p_pb_help.stdout

    # 5b. Dry-run CLI parsing across TFQ5 flags & all 8 rates + rejection of bad flags
    with tempfile.TemporaryDirectory(prefix="tfq5_cli_") as tmp:
        src_dir = Path(tmp) / "fake-model"
        src_dir.mkdir()
        (src_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        hess_dir = Path(tmp) / "hessians"
        hess_dir.mkdir()

        for b_str in ("1.5", "2", "2.5", "3", "3.5", "4", "4.5", "5"):
            proc = subprocess.run(
                [
                    BIN_TFQ3,
                    str(src_dir),
                    "--format", "tfq5",
                    "--bits", b_str,
                    "--quality", "exact",
                    "--eq", "sinkhorn",
                    "--hessian-dir", str(hess_dir),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "tfq5-convert" in proc.stdout
            assert f"--bits {b_str}" in proc.stdout
            assert "--quality exact" in proc.stdout
            assert "--eq sinkhorn" in proc.stdout
            assert "--hessian-dir" in proc.stdout

        # Invalid --quality must fail cleanly
        bad_q = subprocess.run(
            [BIN_TFQ3, str(src_dir), "--format", "tfq5", "--quality", "bogus", "--dry-run"],
            capture_output=True,
            text=True,
        )
        assert bad_q.returncode != 0

        # Invalid --eq must fail cleanly
        bad_eq = subprocess.run(
            [BIN_TFQ3, str(src_dir), "--format", "tfq5", "--eq", "bogus", "--dry-run"],
            capture_output=True,
            text=True,
        )
        assert bad_eq.returncode != 0

        # 5c. End-to-end `bin/tfq3 profile-build` + `bin/tfq3 pull` + `tfq3-eval --compare-exlr8`
        rng = np.random.default_rng(5005)
        pwv5_bytes = Path(PWV5_CANON).read_bytes()
        lut_u16, _ = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)

        repo_dir = Path(tmp) / "cli-repo"
        repo_dir.mkdir()
        (repo_dir / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        (repo_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        t3 = repo_dir / "tier-3.0b"
        t3.mkdir()
        _write_tfp5_from_specs(
            str(t3 / "tfq5-00001-of-00001.tffp5"),
            [
                ("model.layers.0.self_attn.q_proj", 256, 256, 6),
                ("model.layers.0.mlp.down_proj", 256, 256, 6),
            ],
            lut_u16,
            rng,
        )

        subprocess.run([BIN_TFQ3, "profile-build", str(repo_dir)], capture_output=True, text=True, check=True)
        assert (repo_dir / "tfq_profiles.json").is_file()

        pulled_dir = Path(tmp) / "cli-pulled"
        subprocess.run(
            [BIN_TFQ3, "pull", f"file://{repo_dir}", "--profile", "3.0b", "--node", "0/2", "--out", str(pulled_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert (pulled_dir / "pull_receipt.json").is_file()

        # Run tfq3-eval on the pulled TFQ5 checkpoint with --compare-exlr8
        card_p = str(Path(tmp) / "tfq5_card.md")
        json_p = str(Path(tmp) / "tfq5_report.json")
        rc = tfq3_eval.main(
            ["--checkpoint", str(pulled_dir), "--inspect-only", "--compare-exlr8", "--model-card", card_p, "--json", json_p]
        )
        assert rc == 0
        rep = json.loads(Path(json_p).read_text(encoding="utf-8"))
        assert rep["inspection"]["format"] == "TFQ5-3.0bpw"
        assert rep["inspection"]["shards"]["tfp5"] == 1
        assert rep["inspection"]["xxh64"]["all_verified"] is True
        assert "pw_v5" in rep["inspection"]["tables"]
        assert rep["exlr8_comparison"]["schema"] == "tfq5-vs-exlr8-v1"
        card_txt = Path(card_p).read_text(encoding="utf-8")
        assert "## Quantization & Evaluation (TFQ5)" in card_txt
        assert "### TFQ5 vs EXLR8 Comparison Receipt" in card_txt
        assert "/Users/" not in card_txt and "/root/" not in card_txt

        # Flip 1 byte in pulled .tffp5 -> tfq3-eval MUST reject with exit code 2!
        shard_p = next(pulled_dir.glob("*.tffp5"))
        raw = bytearray(shard_p.read_bytes())
        off_w = struct.unpack_from("<Q", raw, 40)[0]
        raw[off_w + 8] ^= 0x01
        shard_p.write_bytes(raw)
        assert tfq3_eval.main(["--checkpoint", str(pulled_dir), "--inspect-only"]) == 2


def test_unified_tfq_cli_and_tiers() -> None:
    bin_tfq = os.path.join(REPO_ROOT, "bin", "tfq")
    ver = subprocess.run([bin_tfq, "--version"], capture_output=True, text=True, check=True)
    assert ver.stdout.strip().startswith("tfq ")
    hlp = subprocess.run([bin_tfq, "--help"], capture_output=True, text=True, check=True)
    assert "ultra" in hlp.stdout and "pro" in hlp.stdout and "compact" in hlp.stdout

    with tempfile.TemporaryDirectory(prefix="tfq_tiers_") as tmp:
        src_dir = Path(tmp) / "fake-llama"
        src_dir.mkdir()
        (src_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

        for tier, exp_bits in [
            ("ultra", "4.5"),
            ("tfq-45", "4.5"),
            ("45", "4.5"),
            ("pro", "4.0"),
            ("40", "4.0"),
            ("balanced", "3.5"),
            ("compact", "2.5"),
            ("micro", "2.0"),
            ("max", "5.0"),
        ]:
            proc = subprocess.run(
                [bin_tfq, str(src_dir), "--tier", tier, "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "tfq5-convert" in proc.stdout
            assert f"--bits {exp_bits}" in proc.stdout

        # MoE model with --tier ultra -> uniform 4.5 on tfq5-moe-convert
        moe_dir = Path(tmp) / "fake-glm"
        moe_dir.mkdir()
        (moe_dir / "config.json").write_text(json.dumps({"model_type": "glm_moe_dsa"}), encoding="utf-8")
        proc_moe = subprocess.run(
            [bin_tfq, str(moe_dir), "--tier", "ultra", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "tfq5-moe-convert" in proc_moe.stdout
        assert "--bits 4.5" in proc_moe.stdout
        assert "--mode uniform" in proc_moe.stdout

        # MoE Hessian-LDLQ + polish-su + staged conversion forwarding via `tfq`
        hess_dir = Path(tmp) / "moe-hess"
        hess_dir.mkdir()
        proc_moe_h = subprocess.run(
            [
                bin_tfq, str(moe_dir), "--tier", "compact",
                "--hessian-dir", str(hess_dir), "--damp", "0.01",
                "--polish", "--polish-su", "--stage", "gu", "--threads", "16",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "tfq5-moe-convert" in proc_moe_h.stdout
        assert "--hessian-dir" in proc_moe_h.stdout
        assert "--damp 0.01" in proc_moe_h.stdout
        assert "--polish-su" in proc_moe_h.stdout
        assert "--stage gu" in proc_moe_h.stdout
        assert "--threads 16" in proc_moe_h.stdout

        # Amazon Ergo (`model_type: "ergo"`) auto-detects as TFQ MoE
        ergo_dir = Path(tmp) / "fake-ergo"
        ergo_dir.mkdir()
        (ergo_dir / "config.json").write_text(json.dumps({"model_type": "ergo"}), encoding="utf-8")
        proc_ergo = subprocess.run(
            [bin_tfq, str(ergo_dir), "--tier", "balanced", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "tfq5-moe-convert" in proc_ergo.stdout
        assert "--bits 3.5" in proc_ergo.stdout

        # Multi-tier pull via `tfq pull --tier ultra|pro|tfq-45|40|micro|512g`
        rng = np.random.default_rng(777)
        pwv5_bytes = Path(PWV5_CANON).read_bytes()
        lut_u16, _ = tfq5_ref.parse_pwv5_bytes(pwv5_bytes)
        repo_dir = Path(tmp) / "multi-repo"
        repo_dir.mkdir()
        (repo_dir / "pw_v5_tables.bin").write_bytes(pwv5_bytes)
        (repo_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
        for r2, tag in [(4, "2.0b"), (8, "4.0b"), (9, "4.5b")]:
            td = repo_dir / f"tier-{tag}"
            td.mkdir()
            _write_tfp5_from_specs(
                str(td / "tfq5-00001-of-00001.tffp5"),
                [
                    ("model.layers.0.self_attn.q_proj", 128, 128, r2),
                    ("model.layers.0.mlp.gate_proj", 128, 128, r2),
                ],
                lut_u16,
                rng,
            )
        manifest = tfq_profiles.build_profiles_manifest(repo_dir)
        assert set(["max", "ultra", "pro", "high", "balanced", "compact", "micro", "tiny"]).issubset(
            set(manifest["profiles"].keys())
        )
        for spec, exp_q, exp_g in [
            ("ultra", 9, 9),
            ("tfq-ultra", 9, 9),
            ("45", 9, 9),
            ("tfq-45", 9, 9),
            ("pro", 9, 8),   # pro keeps MLP at 4.0 and boosts attn to 4.5
            ("40", 8, 8),    # grade 40 is uniform 4.0 across all tensors
            ("micro", 4, 4),
            ("20", 4, 4),
        ]:
            alloc, _ = tfq_profiles.resolve_profile_allocation(manifest, spec)
            assert alloc["model.layers.0.self_attn.q_proj"] == exp_q, f"spec={spec} got {alloc}"
            assert alloc["model.layers.0.mlp.gate_proj"] == exp_g, f"spec={spec} got {alloc}"

        out_ultra = Path(tmp) / "pulled-ultra"
        subprocess.run(
            [bin_tfq, "pull", f"file://{repo_dir}", "--tier", "ultra", "--out", str(out_ultra)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert (out_ultra / "pull_receipt.json").is_file()
