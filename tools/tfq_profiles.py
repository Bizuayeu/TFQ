#!/usr/bin/env python3
"""
TFQ5 Single-Repo Multi-Profile HTTP Range & Tensor-Parallel Puller (`tfq_profiles.py`).

Enables hosting ALL TFQ5 rate tiers (`1.5..5.0 bpw`) in a SINGLE repository (Hugging Face,
generic HTTP server with RFC-7233 `Range:`, or local `file://` directory) alongside one
lightweight `tfq_profiles.json` (`schema: "tfq-profiles-v1"`) manifest, and pulling ONLY
the exact byte ranges needed for:
  - Named quality presets (`ultra`, `high`, `balanced`, `home`, `compact`, `tiny`)
  - Uniform rate targets (`1.5b`, `2.0b`, `2.5b`, `3.0b`, `3.5b`, `4.0b`, `4.5b`, `5.0b`)
  - Automatic GiB memory-budget allocation (`--profile 24g`, `--profile 0.01g`, ...) via
    a sensitivity-weighted greedy marginal-utility knapsack solver across layers & projections
  - Stateless 128-aligned multi-node Tensor Parallel sharding (`--node <rank>/<world>`) for
    Col-TP (`q/k/v/gate/up/lm_head`) and Row-TP (`o/down`) with ZERO trellis state resume
  - Concurrent HTTP `Range:` downloads, verified `.part` resume, and strict per-tensor /
    per-super-block `XXH64` integrity verification.

Zero external dependencies: pure Python stdlib (`urllib.request`, `concurrent.futures`,
`struct`, `json`, `heapq`) so `tfq3 pull` runs out-of-the-box anywhere.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import heapq
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

SCHEMA_VERSION = "tfq-profiles-v1"

MAGIC_PWV5 = 0x35565750  # "PWV5"
MAGIC_TFP5 = 0x35504654  # "TFP5"
MAGIC_PWV4 = 0x34565750  # "PWV4"
MAGIC_TFP4 = 0x34504654  # "TFP4"
MAGIC_PWV3 = 0x33565750  # "PWV3"
MAGIC_TFPN = 0x4E504654  # "TFPN"

TFQ5_VER = 5
ALIGN_16K = 16384
TFQ5_FLAG_HAS_SU = 1 << 0
TFQ5_FLAG_HAS_SV = 1 << 1
TFQ5_FLAG_PER_ROWBLK_RATE = 1 << 2
TFQ5_NO_VEC = 0xFFFFFFFF
TFQ5_VALID_RATES_X2 = (3, 4, 5, 6, 7, 8, 9, 10)

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_GIB_SPEC_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*(?:g|gb|gib)$", re.IGNORECASE)
_RATE_SPEC_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*(?:b|bpw)$", re.IGNORECASE)
_GRADE_SPEC_RE = re.compile(r"^(?:tfq[-_]?)?(15|20|25|30|35|40|45|50)$", re.IGNORECASE)
_TIER_PREFIX_RE = re.compile(r"^tfq[-_]", re.IGNORECASE)
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}/[A-Za-z0-9._-]{1,96}(?:@[A-Za-z0-9._/-]+)?$")

_PRESET_FALLBACK_ALIASES: dict[str, tuple[str, ...]] = {
    "max": ("ultra",),
    "ultra": ("max", "pro", "high"),
    "pro": ("high",),
    "high": ("pro",),
    "balanced": ("home",),
    "mid": ("balanced", "home"),
    "home": ("balanced",),
    "compact": ("micro", "tiny"),
    "micro": ("tiny",),
    "tiny": ("micro",),
    "nano": ("micro", "tiny"),
}

_RESIDUAL_FILENAMES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "model.safetensors.index.json",
}

_COL_TP_PROJS = {"q_proj", "k_proj", "v_proj", "qkv_proj", "gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "lm_head"}
_ROW_TP_PROJS = {"o_proj", "down_proj", "w2", "out_proj"}

_ROLE_SENSITIVITY = {
    "head": 1.65,
    "embed": 1.60,
    "attn": 1.45,
    "down": 1.30,
    "gate": 1.05,
    "up": 1.00,
    "mlp": 1.10,
    "moe": 1.05,
    "other": 1.10,
}


class TfqIntegrityError(ValueError):
    """Raised when fetched bytes fail XXH64 or header integrity verification."""


def xxh64(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Exact XXH64 matching `src/converters/tfq_xxh64.hpp` and `reference/tfq5_trellis.py`."""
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

    mv = memoryview(data)
    n = len(mv)
    p = 0
    if n >= 32:
        v1 = (seed + P1 + P2) & M64
        v2 = (seed + P2) & M64
        v3 = seed & M64
        v4 = (seed - P1) & M64
        lim = n - 32
        while p <= lim:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", mv, p)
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
        k1 = struct.unpack_from("<Q", mv, p)[0]
        k1 = rnd(0, k1)
        h ^= k1
        h = ((rotl(h, 27) * P1 & M64) + P4) & M64
        p += 8
    if p + 4 <= n:
        k1 = struct.unpack_from("<I", mv, p)[0]
        h ^= (k1 * P1) & M64
        h = ((rotl(h, 23) * P2 & M64) + P3) & M64
        p += 4
    while p < n:
        h ^= (mv[p] * P5) & M64
        h = (rotl(h, 11) * P1) & M64
        p += 1

    h ^= h >> 33
    h = (h * P2) & M64
    h ^= h >> 29
    h = (h * P3) & M64
    h ^= h >> 32
    return h


def _hex64(val: int) -> str:
    return f"0x{int(val) & 0xFFFFFFFFFFFFFFFF:016x}"


def _parse_hex64(val: str | int) -> int:
    if isinstance(val, int):
        return val & 0xFFFFFFFFFFFFFFFF
    return int(str(val), 16) & 0xFFFFFFFFFFFFFFFF


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _align16k(n: int) -> int:
    return (n + ALIGN_16K - 1) & ~(ALIGN_16K - 1)


def _rowblk_meta_pad_bytes(nbr: int) -> int:
    return (8 - (nbr & 7)) & 7


def _rowblk_meta_bytes(nbr: int) -> int:
    return _align8(nbr) + (nbr + 1) * 8


def _pack_rowblk_meta(rowblk_rates: list[int], nbc: int) -> tuple[bytes, list[int]]:
    nbr = len(rowblk_rates)
    if nbr <= 0 or nbc <= 0:
        raise ValueError(f"Invalid rowblk dims: nbr={nbr}, nbc={nbc}")
    rates_i = [int(r) for r in rowblk_rates]
    for br, r in enumerate(rates_i):
        if r not in TFQ5_VALID_RATES_X2:
            raise ValueError(f"Invalid rowblk_rates[{br}]={r} (expected 3..10)")
    offs = [0]
    acc = 0
    for r in rates_i:
        acc += nbc * 256 * r
        offs.append(acc)
    pad = b"\x00" * _rowblk_meta_pad_bytes(nbr)
    blob = bytes(rates_i) + pad + struct.pack(f"<{nbr + 1}Q", *offs)
    assert len(blob) == _rowblk_meta_bytes(nbr)
    return blob, offs


def _parse_rowblk_meta(
    blob: bytes,
    nbr: int,
    nbc: int,
    expected_word_count: int,
) -> tuple[list[int], list[int]]:
    need = _rowblk_meta_bytes(nbr)
    if len(blob) < need:
        raise TfqIntegrityError(f"Truncated block_meta: got {len(blob)}, need {need}")
    rates = list(blob[:nbr])
    pad_len = _rowblk_meta_pad_bytes(nbr)
    pad = blob[nbr : nbr + pad_len]
    if any(b != 0 for b in pad):
        raise TfqIntegrityError("Non-zero padding bytes in rowblk block_meta")
    offs = list(struct.unpack_from(f"<{nbr + 1}Q", blob, nbr + pad_len))
    if offs[0] != 0:
        raise TfqIntegrityError(f"rowblk_word_offs[0]={offs[0]} != 0")
    acc = 0
    for br, r in enumerate(rates):
        if r not in TFQ5_VALID_RATES_X2:
            raise TfqIntegrityError(f"Invalid rowblk_rates[{br}]={r} (expected 3..10)")
        acc += nbc * 256 * r
        if offs[br + 1] != acc:
            raise TfqIntegrityError(
                f"rowblk_word_offs[{br + 1}]={offs[br + 1]} != expected {acc}"
            )
    if offs[nbr] != expected_word_count:
        raise TfqIntegrityError(
            f"rowblk_word_offs[{nbr}]={offs[nbr]} != word_count={expected_word_count}"
        )
    return rates, offs


def _xxh64_file(path: str | os.PathLike[str]) -> int:
    with open(path, "rb") as f:
        return xxh64(f.read())


def _classify_tensor(name: str) -> tuple[Optional[int], str, str, str]:
    """Infer `(layer_idx, role, proj, tp_dim)` from a Hugging Face tensor name."""
    m = _LAYER_IDX_RE.search(name)
    layer_idx = int(m.group(1)) if m else None
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "weight" and "." in name:
        leaf = name.rsplit(".", 2)[-2]
    low = name.lower()

    if "lm_head" in low:
        role = "head"
    elif "embed_tokens" in low or "wte" in low:
        role = "embed"
    elif any(k in low for k in ("self_attn", "attention", ".attn.", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")):
        role = "attn"
    elif "down_proj" in low or leaf == "w2":
        role = "down"
    elif "gate_proj" in low or leaf == "w1":
        role = "gate"
    elif "up_proj" in low or leaf == "w3":
        role = "up"
    elif "experts" in low or "moe" in low:
        role = "moe"
    elif "mlp" in low:
        role = "mlp"
    else:
        role = "other"

    if leaf in _COL_TP_PROJS:
        tp_dim = "col"
    elif leaf in _ROW_TP_PROJS:
        tp_dim = "row"
    else:
        tp_dim = "none"

    return layer_idx, role, leaf, tp_dim


def parse_node_spec(spec: Optional[str]) -> tuple[int, int]:
    """Parse `--node R/N` into `(rank, world_size)` with strict validation."""
    if spec is None or not str(spec).strip():
        return 0, 1
    s = str(spec).strip()
    if "/" not in s:
        raise ValueError(f"Invalid --node spec {spec!r}: expected '<rank>/<world>' (e.g. '0/2')")
    r_s, w_s = s.split("/", 1)
    rank = int(r_s.strip())
    world = int(w_s.strip())
    if world < 1 or rank < 0 or rank >= world:
        raise ValueError(f"Invalid --node {spec!r}: require 0 <= rank < world and world >= 1")
    return rank, world


def _parse_gib_budget(profile: str) -> Optional[float]:
    m = _GIB_SPEC_RE.match(profile.strip())
    if not m:
        return None
    val = float(m.group(1))
    if val <= 0.0 or not math.isfinite(val):
        raise ValueError(f"Budget must be positive GiB, got {profile!r}")
    return val


def _parse_uniform_rate_x2(profile: str) -> Optional[int]:
    s = profile.strip()
    mg = _GRADE_SPEC_RE.match(s)
    if mg:
        grade = int(mg.group(1))
        r2 = grade // 5  # 15->3 (1.5), 25->5 (2.5), 40->8 (4.0), 45->9 (4.5), 50->10 (5.0)
        if r2 in TFQ5_VALID_RATES_X2:
            return r2
    m = _RATE_SPEC_RE.match(s)
    if not m:
        return None
    bpw = float(m.group(1))
    r2 = int(round(bpw * 2.0))
    if r2 in TFQ5_VALID_RATES_X2 and abs(bpw * 2.0 - r2) < 1e-6:
        return r2
    raise ValueError(f"Unsupported uniform TFQ rate {profile!r} (valid: 15..50 / 1.5b..5.0b in 0.5 steps)")


def _inspect_tfp5_shard_for_manifest(
    shard_abs: str,
    rel_path: str,
    *,
    include_block_hashes: bool = True,
) -> list[dict[str, Any]]:
    """Parse a `.tffp5` shard and return manifest rate entries with exact byte ranges & XXH64s."""
    file_size = os.path.getsize(shard_abs)
    if file_size < 64:
        raise ValueError(f"Truncated TFP5 shard: {shard_abs}")
    entries: list[dict[str, Any]] = []
    with open(shard_abs, "rb") as f:
        (
            magic,
            version,
            num_tensors,
            _flags,
            off_meta,
            off_scales,
            off_su_sv,
            off_weights,
            total_scale_halfs,
            total_weight_words,
        ) = struct.unpack("<4I6Q", f.read(64))
        if magic != MAGIC_TFP5 or version != TFQ5_VER:
            raise ValueError(f"Bad TFP5 header in {shard_abs}: magic=0x{magic:08x} ver={version}")
        if (off_scales % ALIGN_16K) != 0 or (off_su_sv % ALIGN_16K) != 0 or (off_weights % ALIGN_16K) != 0:
            raise ValueError(f"Misaligned 16 KiB sections in {shard_abs}")

        f.seek(off_meta)
        raw_recs = [f.read(128) for _ in range(num_tensors)]
        parsed_hdrs = [struct.unpack("<56s9If4Q", rec) for rec in raw_recs]

        max_susv_end_byte = off_su_sv
        for p in parsed_hdrs:
            _, R, C, _, _, _, tflags, _, su_off, sv_off, _, _, _, _, _ = p
            if (tflags & TFQ5_FLAG_HAS_SU) and su_off != TFQ5_NO_VEC:
                max_susv_end_byte = max(max_susv_end_byte, off_su_sv + (su_off + C) * 2)
            if (tflags & TFQ5_FLAG_HAS_SV) and sv_off != TFQ5_NO_VEC:
                max_susv_end_byte = max(max_susv_end_byte, off_su_sv + (sv_off + R) * 2)

        for p in parsed_hdrs:
            (
                raw_name,
                R,
                C,
                orig_R,
                orig_C,
                rate_x2,
                tflags,
                sc_off,
                su_off,
                sv_off,
                snr_db,
                word_off,
                word_count,
                weight_xxh64,
                block_meta_off,
            ) = p
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
            nbr, nbc = R // 128, C // 128
            n_sc = nbr * nbc
            is_mixed = bool(tflags & TFQ5_FLAG_PER_ROWBLK_RATE)

            rowblk_rates: Optional[list[int]] = None
            rowblk_word_offs: Optional[list[int]] = None
            bm_bytes_len = 0
            bm_xxh64: Optional[str] = None

            if is_mixed:
                if rate_x2 != 0:
                    raise TfqIntegrityError(
                        f"Mixed-rowblk tensor '{name}' in {shard_abs} has non-zero rate_x2={rate_x2}"
                    )
                bm_bytes_len = _rowblk_meta_bytes(nbr)
                if (
                    block_meta_off == 0
                    or (block_meta_off & 7) != 0
                    or block_meta_off < max_susv_end_byte
                    or block_meta_off + bm_bytes_len > off_weights
                ):
                    raise TfqIntegrityError(
                        f"Invalid block_meta_off={block_meta_off} for '{name}' in {shard_abs}"
                    )
                f.seek(block_meta_off)
                bm_raw = f.read(bm_bytes_len)
                rowblk_rates, rowblk_word_offs = _parse_rowblk_meta(bm_raw, nbr, nbc, word_count)
                bm_xxh64 = _hex64(xxh64(bm_raw))
                avg_bpw = sum(rowblk_rates) / float(2 * nbr)
            else:
                if rate_x2 not in TFQ5_VALID_RATES_X2:
                    raise TfqIntegrityError(
                        f"Invalid uniform rate_x2={rate_x2} for '{name}' in {shard_abs}"
                    )
                if block_meta_off != 0:
                    raise TfqIntegrityError(
                        f"Uniform tensor '{name}' in {shard_abs} has non-zero block_meta_off={block_meta_off}"
                    )
                avg_bpw = rate_x2 / 2.0

            words_byte_off = off_weights + word_off * 4
            words_bytes = word_count * 4
            scales_byte_off = off_scales + sc_off * 2
            scales_bytes = n_sc * 2

            has_su = bool((tflags & TFQ5_FLAG_HAS_SU) and su_off != TFQ5_NO_VEC)
            has_sv = bool((tflags & TFQ5_FLAG_HAS_SV) and sv_off != TFQ5_NO_VEC)
            su_byte_off = (off_su_sv + su_off * 2) if has_su else None
            su_bytes = (C * 2) if has_su else 0
            sv_byte_off = (off_su_sv + sv_off * 2) if has_sv else None
            sv_bytes = (R * 2) if has_sv else 0

            f.seek(words_byte_off)
            w_bytes = f.read(words_bytes)
            if len(w_bytes) != words_bytes:
                raise ValueError(f"Truncated weight payload for '{name}' in {shard_abs}")
            computed_w_hash = xxh64(w_bytes)
            if weight_xxh64 != 0 and computed_w_hash != weight_xxh64:
                raise TfqIntegrityError(
                    f"Source TFP5 XXH64 mismatch for '{name}' in {shard_abs}: "
                    f"got {_hex64(computed_w_hash)}, header {_hex64(weight_xxh64)}"
                )
            weight_xxh64 = computed_w_hash

            f.seek(scales_byte_off)
            sc_bytes = f.read(scales_bytes)
            scales_xxh64 = xxh64(sc_bytes)

            su_xxh64 = None
            if has_su and su_byte_off is not None:
                f.seek(su_byte_off)
                su_xxh64 = _hex64(xxh64(f.read(su_bytes)))
            sv_xxh64 = None
            if has_sv and sv_byte_off is not None:
                f.seek(sv_byte_off)
                sv_xxh64 = _hex64(xxh64(f.read(sv_bytes)))

            mv_w = memoryview(w_bytes)
            if is_mixed:
                assert rowblk_rates is not None and rowblk_word_offs is not None
                rowblk_xxh64 = [
                    _hex64(xxh64(mv_w[rowblk_word_offs[br] * 4 : rowblk_word_offs[br + 1] * 4]))
                    for br in range(nbr)
                ]
                block_xxh64: Optional[list[str]] = None
                if include_block_hashes and (nbr * nbc) <= 4096:
                    block_xxh64 = []
                    for br in range(nbr):
                        blk_b = 256 * rowblk_rates[br] * 4
                        base_b = rowblk_word_offs[br] * 4
                        for bc in range(nbc):
                            block_xxh64.append(_hex64(xxh64(mv_w[base_b + bc * blk_b : base_b + (bc + 1) * blk_b])))
            else:
                blk_bytes = 256 * rate_x2 * 4
                rowblk_bytes = nbc * blk_bytes
                rowblk_xxh64 = [
                    _hex64(xxh64(mv_w[br * rowblk_bytes : (br + 1) * rowblk_bytes]))
                    for br in range(nbr)
                ]
                block_xxh64 = None
                if include_block_hashes and (nbr * nbc) <= 4096:
                    block_xxh64 = [
                        _hex64(xxh64(mv_w[i * blk_bytes : (i + 1) * blk_bytes]))
                        for i in range(nbr * nbc)
                    ]

            entry: dict[str, Any] = {
                "name": name,
                "format": "tfq5",
                "shard": rel_path,
                "R": int(R),
                "C": int(C),
                "orig_R": int(orig_R or R),
                "orig_C": int(orig_C or C),
                "rate_x2": int(rate_x2),
                "bpw": round(float(avg_bpw), 4),
                "flags": int(tflags),
                "per_rowblk_rate": is_mixed,
                "snr_db": round(float(snr_db), 4) if math.isfinite(snr_db) else 0.0,
                "scales_byte_off": int(scales_byte_off),
                "scales_bytes": int(scales_bytes),
                "scales_xxh64": _hex64(scales_xxh64),
                "su_byte_off": int(su_byte_off) if su_byte_off is not None else None,
                "su_bytes": int(su_bytes),
                "su_xxh64": su_xxh64,
                "sv_byte_off": int(sv_byte_off) if sv_byte_off is not None else None,
                "sv_bytes": int(sv_bytes),
                "sv_xxh64": sv_xxh64,
                "words_byte_off": int(words_byte_off),
                "words_bytes": int(words_bytes),
                "weight_xxh64": _hex64(weight_xxh64),
                "rowblk_xxh64": rowblk_xxh64,
                "block_meta_off": int(block_meta_off),
            }
            if is_mixed:
                entry["rowblk_rates"] = rowblk_rates
                entry["rowblk_word_offs"] = rowblk_word_offs
                entry["block_meta_bytes"] = int(bm_bytes_len)
                entry["block_meta_xxh64"] = bm_xxh64
            if block_xxh64 is not None:
                entry["block_xxh64"] = block_xxh64
            entries.append(entry)
    return entries


def _inspect_tfpn_or_tfp4_shard_for_manifest(shard_abs: str, rel_path: str) -> list[dict[str, Any]]:
    """Index optional `.tffpw` (`TFPN` v3) or `.tffp4` (`TFP4` v4) shards in a multi-format repo."""
    entries: list[dict[str, Any]] = []
    with open(shard_abs, "rb") as f:
        hdr_raw = f.read(64)
        if len(hdr_raw) < 64:
            return entries
        magic, ver, nt, _pad0, off_meta, off_scales, off_weights, _tot_sc, _tot_w, _pad1 = struct.unpack(
            "<IIIIQQQQQQ", hdr_raw
        )
        if magic == MAGIC_TFPN and ver == 3:
            fmt = "tfq3"
        elif magic == MAGIC_TFP4 and ver == 4:
            fmt = "tfq4"
        else:
            return entries

        f.seek(off_meta)
        recs = [f.read(128) for _ in range(nt)]
        for rec in recs:
            name = rec[:80].split(b"\x00", 1)[0].decode("utf-8")
            R, C, bits, sc_off, w_off, w_cnt, snr_db, orig_r, orig_c, rflags = struct.unpack("<IIIIQQfIII", rec[80:])
            n_sc = (R // 128) * (C // 128)
            w_byte_off = off_weights + w_off * 4
            w_bytes_len = w_cnt * 4
            sc_byte_off = off_scales + sc_off * 2
            sc_bytes_len = n_sc * 2
            f.seek(w_byte_off)
            w_hash = xxh64(f.read(w_bytes_len))
            f.seek(sc_byte_off)
            sc_hash = xxh64(f.read(sc_bytes_len))
            bpw = 2.25 if bits == 225 else float(bits)
            rate_x2 = int(round(bpw * 2.0))
            entries.append(
                {
                    "name": name,
                    "format": fmt,
                    "shard": rel_path,
                    "R": int(R),
                    "C": int(C),
                    "orig_R": int(orig_r or R),
                    "orig_C": int(orig_c or C),
                    "rate_x2": rate_x2,
                    "bits": int(bits),
                    "bpw": bpw,
                    "flags": int(rflags),
                    "snr_db": round(float(snr_db), 4) if math.isfinite(snr_db) else 0.0,
                    "scales_byte_off": int(sc_byte_off),
                    "scales_bytes": int(sc_bytes_len),
                    "scales_xxh64": _hex64(sc_hash),
                    "su_byte_off": None,
                    "su_bytes": 0,
                    "su_xxh64": None,
                    "sv_byte_off": None,
                    "sv_bytes": 0,
                    "sv_xxh64": None,
                    "words_byte_off": int(w_byte_off),
                    "words_bytes": int(w_bytes_len),
                    "weight_xxh64": _hex64(w_hash),
                }
            )
    return entries


def _build_default_presets(available_rates_x2: list[int]) -> dict[str, dict[str, Any]]:
    """Build named profile presets adapted to the rate tiers present in the repository."""
    if not available_rates_x2:
        return {}
    has_mixed = 0 in available_rates_x2
    uni_rates = [r for r in available_rates_x2 if r > 0]
    if not uni_rates:
        # Repository holds only mixed-rowblk (`rate_x2 == 0`) shards.
        mixed_spec = {
            "description": "Per-128-row-block mixed precision (FLAG_PER_ROWBLK_RATE)",
            "default_rate_x2": 0,
            "role_rates_x2": {},
            "boundary_boost_x2": 0,
            "prefer_mixed": True,
        }
        return {
            "mixed": dict(mixed_spec),
            "max": dict(mixed_spec),
            "ultra": dict(mixed_spec),
            "pro": dict(mixed_spec),
            "high": dict(mixed_spec),
            "balanced": dict(mixed_spec),
            "home": dict(mixed_spec),
            "compact": dict(mixed_spec),
            "micro": dict(mixed_spec),
            "tiny": dict(mixed_spec),
        }

    lo = min(uni_rates)
    hi = max(uni_rates)

    def _clamp_rate(target: int) -> int:
        return min(uni_rates, key=lambda r: (abs(r - target), -r))

    def _step_up(base: int, delta: int = 1) -> int:
        higher = [r for r in uni_rates if r >= base + delta]
        return higher[0] if higher else hi

    compact_base = _clamp_rate(5) if hi >= 5 else lo  # ~2.5
    balanced_base = _clamp_rate(6) if hi >= 6 else hi  # ~3.0 / 3.5
    pro_base = _clamp_rate(8) if hi >= 8 else hi  # ~4.0
    ultra_base = 9 if 9 in uni_rates else hi  # ~4.5 studio reference (or highest tier <= 4.5)

    pro_spec = {
        "description": f"TFQ Pro flagship quality (~{pro_base / 2.0:.1f} with boundary/attn boost)",
        "default_rate_x2": pro_base,
        "role_rates_x2": {
            "head": _step_up(pro_base, 1),
            "attn": _step_up(pro_base, 1),
            "down": pro_base,
            "gate": pro_base,
            "up": pro_base,
        },
        "boundary_boost_x2": 1,
    }
    balanced_spec = {
        "description": f"TFQ Balanced quality/size (~{balanced_base / 2.0:.1f}, attn/down/boundary boosted)",
        "default_rate_x2": balanced_base,
        "role_rates_x2": {
            "head": _step_up(balanced_base, 2),
            "attn": _step_up(balanced_base, 1),
            "down": _step_up(balanced_base, 1),
            "gate": balanced_base,
            "up": balanced_base,
        },
        "boundary_boost_x2": 1,
    }
    micro_spec = {
        "description": f"TFQ Micro maximum compression ({lo / 2.0:.1f})",
        "default_rate_x2": lo,
        "role_rates_x2": {},
        "boundary_boost_x2": 0,
    }

    presets: dict[str, dict[str, Any]] = {
        "max": {
            "description": f"TFQ Max highest available density ({hi / 2.0:.1f})",
            "default_rate_x2": hi,
            "role_rates_x2": {},
            "boundary_boost_x2": 0,
        },
        "ultra": {
            "description": f"TFQ Ultra studio reference quality ({ultra_base / 2.0:.1f})",
            "default_rate_x2": ultra_base,
            "role_rates_x2": {},
            "boundary_boost_x2": 0,
        },
        "pro": dict(pro_spec),
        "high": dict(pro_spec),
        "balanced": dict(balanced_spec),
        "home": dict(balanced_spec),
        "compact": {
            "description": f"TFQ Compact high-density tier (~{compact_base / 2.0:.1f}, attn/down preserved)",
            "default_rate_x2": lo,
            "role_rates_x2": {
                "head": _step_up(compact_base, 1),
                "attn": compact_base,
                "down": compact_base,
                "gate": lo,
                "up": lo,
            },
            "boundary_boost_x2": 1,
        },
        "micro": dict(micro_spec),
        "tiny": dict(micro_spec),
    }
    if has_mixed:
        presets["mixed"] = {
            "description": "Per-128-row-block mixed precision (FLAG_PER_ROWBLK_RATE)",
            "default_rate_x2": 0,
            "role_rates_x2": {},
            "boundary_boost_x2": 0,
            "prefer_mixed": True,
        }
    return presets


def build_profiles_manifest(
    repo_root: str | os.PathLike[str],
    *,
    tier_dirs: Optional[list[str]] = None,
    model_name: Optional[str] = None,
    output_path: Optional[str | os.PathLike[str]] = None,
    include_block_hashes: bool = True,
) -> dict[str, Any]:
    """
    Build a `tfq-profiles-v1` (`tfq_profiles.json`) manifest indexing all rate tiers,
    byte ranges, `XXH64` hashes, tables, residuals, and named profiles in a super-repo.
    """
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_root}")

    # 1. Discover tables
    tables_entry: Optional[dict[str, Any]] = None
    for tbl_name, fmt_tag in (
        ("pw_v5_tables.bin", "tfq5"),
        ("pw_v4_e8p_tables.bin", "tfq4"),
        ("pw_v3_tables.bin", "tfq3"),
    ):
        cand = root / tbl_name
        if cand.is_file():
            raw = cand.read_bytes()
            tables_entry = {
                "filename": tbl_name,
                "format": fmt_tag,
                "bytes": len(raw),
                "xxh64": _hex64(xxh64(raw)),
            }
            break

    # 2. Discover residual files at repo root
    residuals: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_file():
            continue
        fn = entry.name
        if fn in ("tfq_profiles.json", "tfq5_manifest.json", "tfq4_manifest.json", "tfq3_manifest.json"):
            continue
        if fn in _RESIDUAL_FILENAMES or fn.endswith(".safetensors"):
            raw = entry.read_bytes()
            residuals.append(
                {
                    "filename": fn,
                    "bytes": len(raw),
                    "xxh64": _hex64(xxh64(raw)),
                }
            )

    # 3. Discover shard files across repo_root or explicit tier_dirs
    search_roots = [root / td for td in tier_dirs] if tier_dirs else [root]
    shard_files: list[Path] = []
    for sr in search_roots:
        if sr.is_file():
            shard_files.append(sr)
        elif sr.is_dir():
            for ext in ("*.tffp5", "*.tffpw", "*.tffp4"):
                shard_files.extend(sorted(sr.rglob(ext)))
    shard_files = sorted(set(p.resolve() for p in shard_files))
    if not shard_files:
        raise FileNotFoundError(f"No .tffp5/.tffpw/.tffp4 shards found under {repo_root}")

    tiers: dict[str, dict[str, Any]] = {}
    tensors: dict[str, dict[str, Any]] = {}
    shard_sizes: dict[str, int] = {}
    all_rates_x2: set[int] = set()
    layer_indices: set[int] = set()

    for sp in shard_files:
        rel = sp.relative_to(root).as_posix()
        shard_sizes[rel] = sp.stat().st_size
        if sp.suffix == ".tffp5":
            parsed = _inspect_tfp5_shard_for_manifest(str(sp), rel, include_block_hashes=include_block_hashes)
        else:
            parsed = _inspect_tfpn_or_tfp4_shard_for_manifest(str(sp), rel)

        for e in parsed:
            nm = e["name"]
            r2 = int(e["rate_x2"])
            is_mixed = bool(e.get("per_rowblk_rate"))
            all_rates_x2.add(r2)
            if is_mixed:
                tier_key = f"mixed-{e['bpw']:.2f}b"
            elif e.get("bits") == 225:
                tier_key = f"{e['bpw']:.2f}b"
            else:
                tier_key = f"{r2 / 2.0:.1f}b"
            t_info = tiers.setdefault(
                tier_key,
                {
                    "rate_x2": r2,
                    "bpw": e["bpw"],
                    "format": e["format"],
                    "per_rowblk_rate": is_mixed,
                    "shards": [],
                },
            )
            if rel not in t_info["shards"]:
                t_info["shards"].append(rel)

            layer_idx, role, proj, tp_dim = _classify_tensor(nm)
            if layer_idx is not None:
                layer_indices.add(layer_idx)
            t_rec = tensors.setdefault(
                nm,
                {
                    "layer_idx": layer_idx,
                    "role": role,
                    "proj": proj,
                    "tp_dim": tp_dim,
                    "R": e["R"],
                    "C": e["C"],
                    "orig_R": e["orig_R"],
                    "orig_C": e["orig_C"],
                    "rates": {},
                },
            )
            rate_payload = {k: v for k, v in e.items() if k not in ("name", "R", "C", "orig_R", "orig_C")}
            t_rec["rates"][str(r2)] = rate_payload

    sorted_rates = sorted(all_rates_x2)
    total_repo_bytes = (
        (tables_entry["bytes"] if tables_entry else 0)
        + sum(r["bytes"] for r in residuals)
        + sum(shard_sizes.values())
    )

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "model_name": model_name or root.name,
        "format": "tfq5" if any(t["format"] == "tfq5" for t in tiers.values()) else "tfq",
        "num_layers": (max(layer_indices) + 1) if layer_indices else 0,
        "available_rates_x2": sorted_rates,
        "total_repo_bytes": int(total_repo_bytes),
        "tables": tables_entry,
        "residuals": residuals,
        "tiers": dict(sorted(tiers.items(), key=lambda kv: kv[1]["bpw"])),
        "shard_bytes": dict(sorted(shard_sizes.items())),
        "profiles": _build_default_presets(sorted_rates),
        "tensors": dict(sorted(tensors.items())),
    }

    out_p = Path(output_path) if output_path is not None else (root / "tfq_profiles.json")
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


@dataclass(frozen=True)
class TpSliceSpec:
    tp_dim: str  # "col", "row", or "none"
    br0: int
    br1: int
    bc0: int
    bc1: int
    R_local: int
    C_local: int
    orig_R_local: int
    orig_C_local: int
    nbr_total: int
    nbc_total: int


def compute_tp_slice(
    R: int,
    C: int,
    orig_R: int,
    orig_C: int,
    tp_dim: str,
    tp_rank: int,
    tp_world: int,
) -> TpSliceSpec:
    """Compute exact 128-aligned Col-TP or Row-TP super-block bounds for `(tp_rank, tp_world)`."""
    nbr, nbc = R // 128, C // 128
    if tp_world <= 1 or tp_dim == "none":
        return TpSliceSpec("none", 0, nbr, 0, nbc, R, C, orig_R, orig_C, nbr, nbc)

    if tp_dim == "col":
        if nbr < tp_world or (nbr % tp_world) != 0:
            # Split unevenly on 128-row boundaries if nbr >= tp_world, else replicate
            if nbr < tp_world:
                return TpSliceSpec("none", 0, nbr, 0, nbc, R, C, orig_R, orig_C, nbr, nbc)
        br0 = (nbr * tp_rank) // tp_world
        br1 = (nbr * (tp_rank + 1)) // tp_world
        r_loc = (br1 - br0) * 128
        o_r_loc = max(0, min(orig_R, br1 * 128) - br0 * 128)
        return TpSliceSpec("col", br0, br1, 0, nbc, r_loc, C, o_r_loc, orig_C, nbr, nbc)

    if tp_dim == "row":
        if nbc < tp_world:
            return TpSliceSpec("none", 0, nbr, 0, nbc, R, C, orig_R, orig_C, nbr, nbc)
        bc0 = (nbc * tp_rank) // tp_world
        bc1 = (nbc * (tp_rank + 1)) // tp_world
        c_loc = (bc1 - bc0) * 128
        o_c_loc = max(0, min(orig_C, bc1 * 128) - bc0 * 128)
        return TpSliceSpec("row", 0, nbr, bc0, bc1, R, c_loc, orig_R, o_c_loc, nbr, nbc)

    return TpSliceSpec("none", 0, nbr, 0, nbc, R, C, orig_R, orig_C, nbr, nbc)


def _tensor_slice_bytes(t_rec: dict[str, Any], rate_x2: int, tp_rank: int, tp_world: int) -> int:
    """Exact payload byte cost (weights + scales + su + sv + block_meta) of a tensor slice at `rate_x2`."""
    r_info = t_rec["rates"][str(rate_x2)]
    sl = compute_tp_slice(
        t_rec["R"], t_rec["C"], t_rec["orig_R"], t_rec["orig_C"], t_rec.get("tp_dim", "none"), tp_rank, tp_world
    )
    nbr_loc = sl.br1 - sl.br0
    nbc_loc = sl.bc1 - sl.bc0
    n_blks = nbr_loc * nbc_loc
    if r_info.get("per_rowblk_rate"):
        rb_rates = r_info["rowblk_rates"][sl.br0 : sl.br1]
        w_bytes = sum(nbc_loc * 256 * int(r) * 4 for r in rb_rates)
        bm_bytes = _rowblk_meta_bytes(nbr_loc)
    else:
        w_bytes = n_blks * 256 * rate_x2 * 4
        bm_bytes = 0
    sc_bytes = n_blks * 2
    su_bytes = (sl.C_local * 2) if r_info.get("su_byte_off") is not None else 0
    sv_bytes = (sl.R_local * 2) if r_info.get("sv_byte_off") is not None else 0
    return w_bytes + sc_bytes + su_bytes + sv_bytes + bm_bytes


def solve_bit_budget(
    manifest: dict[str, Any],
    target_gib: float,
    *,
    tp_rank: int = 0,
    tp_world: int = 1,
) -> tuple[dict[str, int], dict[str, Any]]:
    """
    Sensitivity-weighted greedy marginal-utility knapsack solver for `--profile <N>g`.

    Allocates TFQ5 `rate_x2` across every tensor (layers x projections `attn/down/gate/up/head`)
    to maximize quality within `target_gib` GiB for this node's `(tp_rank, tp_world)` slice.
    """
    budget_bytes = int(round(float(target_gib) * float(1 << 30)))
    tensors: dict[str, dict[str, Any]] = manifest["tensors"]
    num_layers = int(manifest.get("num_layers") or 0)

    fixed_bytes = 0
    if manifest.get("tables"):
        fixed_bytes += int(manifest["tables"]["bytes"])
    for res in manifest.get("residuals", []):
        fixed_bytes += int(res["bytes"])
    # Reserve conservative 16 KiB-aligned TFP5 header/meta/section alignment overhead
    fixed_bytes += _align16k(64 + len(tensors) * 128) + 2 * ALIGN_16K

    chosen: dict[str, int] = {}
    avail_sorted: dict[str, list[int]] = {}
    cur_bytes = fixed_bytes

    for name, t_rec in sorted(tensors.items()):
        rates = sorted(
            (int(k) for k in t_rec["rates"].keys()),
            key=lambda r: (float(t_rec["rates"][str(r)]["bpw"]), r),
        )
        if not rates:
            raise ValueError(f"Tensor '{name}' has no rate tiers in manifest")
        avail_sorted[name] = rates
        chosen[name] = rates[0]
        cur_bytes += _tensor_slice_bytes(t_rec, rates[0], tp_rank, tp_world)

    def _sensitivity(name: str, t_rec: dict[str, Any]) -> float:
        role = str(t_rec.get("role") or "other")
        base_w = _ROLE_SENSITIVITY.get(role, 1.0)
        lidx = t_rec.get("layer_idx")
        layer_mult = 1.0
        if lidx is not None and num_layers > 0:
            if int(lidx) <= 1 or int(lidx) >= max(0, num_layers - 2):
                layer_mult = 1.35
        return base_w * layer_mult

    def _marginal_priority(name: str, idx: int) -> tuple[float, int, str, int]:
        t_rec = tensors[name]
        rates = avail_sorted[name]
        r_lo, r_hi = rates[idx], rates[idx + 1]
        b_lo = _tensor_slice_bytes(t_rec, r_lo, tp_rank, tp_world)
        b_hi = _tensor_slice_bytes(t_rec, r_hi, tp_rank, tp_world)
        delta_b = max(1, b_hi - b_lo)

        bpw_lo = float(t_rec["rates"][str(r_lo)]["bpw"])
        bpw_hi = float(t_rec["rates"][str(r_hi)]["bpw"])
        snr_lo = float(t_rec["rates"][str(r_lo)].get("snr_db") or 0.0)
        snr_hi = float(t_rec["rates"][str(r_hi)].get("snr_db") or 0.0)
        delta_snr = (snr_hi - snr_lo) if (snr_hi > snr_lo and snr_lo > 0.0) else (6.0206 * max(0.05, bpw_hi - bpw_lo))
        n_params = float(t_rec["orig_R"] * t_rec["orig_C"])
        gain = delta_snr * n_params * _sensitivity(name, t_rec)
        # Max-heap via negative gain-per-byte; deterministic tie-break on name
        return (-(gain / float(delta_b)), delta_b, name, idx)

    heap: list[tuple[float, int, str, int]] = []
    for name in sorted(tensors.keys()):
        if len(avail_sorted[name]) > 1:
            heapq.heappush(heap, _marginal_priority(name, 0))

    budget_exceeded = cur_bytes > budget_bytes
    while heap and not budget_exceeded:
        neg_eff, delta_b, name, idx = heapq.heappop(heap)
        if cur_bytes + delta_b <= budget_bytes:
            chosen[name] = avail_sorted[name][idx + 1]
            cur_bytes += delta_b
            if idx + 2 < len(avail_sorted[name]):
                heapq.heappush(heap, _marginal_priority(name, idx + 1))

    tot_params = sum(t["orig_R"] * t["orig_C"] for t in tensors.values())
    avg_bpw = (
        sum(float(tensors[n]["rates"][str(chosen[n])]["bpw"]) * (tensors[n]["orig_R"] * tensors[n]["orig_C"]) for n in tensors)
        / float(max(tot_params, 1))
    )
    meta = {
        "mode": "budget_gib",
        "target_gib": float(target_gib),
        "budget_bytes": budget_bytes,
        "estimated_pulled_bytes": cur_bytes,
        "budget_exceeded": budget_exceeded,
        "avg_bpw": round(avg_bpw, 4),
    }
    return chosen, meta


def resolve_profile_allocation(
    manifest: dict[str, Any],
    profile: str,
    *,
    tp_rank: int = 0,
    tp_world: int = 1,
) -> tuple[dict[str, int], dict[str, Any]]:
    """
    Resolve `--profile` (named preset, uniform rate `2.5b`, or GiB budget `24g`) into
    per-tensor `rate_x2` assignments `{tensor_name: rate_x2}` (`0` denotes mixed-rowblk).
    """
    prof = profile.strip()
    gib = _parse_gib_budget(prof)
    if gib is not None:
        return solve_bit_budget(manifest, gib, tp_rank=tp_rank, tp_world=tp_world)

    tensors: dict[str, dict[str, Any]] = manifest["tensors"]
    num_layers = int(manifest.get("num_layers") or 0)

    uni_r2 = _parse_uniform_rate_x2(prof)
    if uni_r2 is not None:
        chosen: dict[str, int] = {}
        for name, t_rec in sorted(tensors.items()):
            avail = sorted(int(k) for k in t_rec["rates"].keys())
            if uni_r2 not in avail:
                raise ValueError(
                    f"Rate {uni_r2 / 2.0:.1f}b (rate_x2={uni_r2}) not available for '{name}' "
                    f"(available: {[t_rec['rates'][str(r)]['bpw'] for r in avail]})"
                )
            chosen[name] = uni_r2
        return chosen, {"mode": "uniform", "profile": prof, "avg_bpw": uni_r2 / 2.0}

    presets: dict[str, Any] = manifest.get("profiles") or {}
    key = _TIER_PREFIX_RE.sub("", prof.lower())
    if key not in presets:
        for alt in _PRESET_FALLBACK_ALIASES.get(key, ()):
            if alt in presets:
                key = alt
                break
    if key not in presets:
        known = sorted(presets.keys())
        raise ValueError(
            f"Unknown profile {profile!r}. Choose a tier ({', '.join(known)}), "
            f"a codec grade (e.g. '45', 'tfq-40', '25'), a rate ('3.0b'), or a memory budget ('512g')."
        )
    spec = presets[key]
    prefer_mixed = bool(spec.get("prefer_mixed", False))
    default_r2 = int(spec.get("default_rate_x2", 6))
    role_map = {str(k).lower(): int(v) for k, v in (spec.get("role_rates_x2") or {}).items()}
    boundary_boost = int(spec.get("boundary_boost_x2", 0))
    explicit_map = {str(k): int(v) for k, v in (spec.get("tensor_rates_x2") or {}).items()}

    chosen = {}
    for name, t_rec in sorted(tensors.items()):
        avail = sorted(int(k) for k in t_rec["rates"].keys())
        if prefer_mixed and 0 in avail:
            chosen[name] = 0
            continue
        if name in explicit_map:
            want = explicit_map[name]
        else:
            role = str(t_rec.get("role") or "other").lower()
            want = role_map.get(role, default_r2)
            lidx = t_rec.get("layer_idx")
            if boundary_boost > 0 and lidx is not None and num_layers > 2:
                if int(lidx) == 0 or int(lidx) == num_layers - 1:
                    want += boundary_boost
        if want == 0 and 0 in avail:
            chosen[name] = 0
            continue
        cands = [r for r in avail if r > 0] if any(r > 0 for r in avail) else avail
        chosen[name] = min(
            cands,
            key=lambda r: (
                abs(float(t_rec["rates"][str(r)]["bpw"]) * 2.0 - want),
                0 if float(t_rec["rates"][str(r)]["bpw"]) * 2.0 >= want else 1,
            ),
        )

    tot_params = sum(t["orig_R"] * t["orig_C"] for t in tensors.values())
    avg_bpw = (
        sum(float(tensors[n]["rates"][str(chosen[n])]["bpw"]) * (tensors[n]["orig_R"] * tensors[n]["orig_C"]) for n in tensors)
        / float(max(tot_params, 1))
    )
    return chosen, {"mode": "preset", "profile": key, "avg_bpw": round(avg_bpw, 4)}


def _normalize_repo_base(repo_or_url: str) -> tuple[str, str]:
    """Return `(scheme_kind, base_uri)` where `scheme_kind` is `'http'` or `'local'`."""
    s = repo_or_url.strip()
    if s.startswith("http://") or s.startswith("https://"):
        return "http", s.rstrip("/") + "/"
    if s.startswith("file://"):
        parsed = urllib.parse.urlparse(s)
        local_p = urllib.parse.unquote(parsed.path)
        return "local", os.path.abspath(local_p)
    if os.path.isdir(os.path.expanduser(s)):
        return "local", os.path.abspath(os.path.expanduser(s))
    if _HF_REPO_RE.match(s):
        if "@" in s:
            repo_id, rev = s.split("@", 1)
        else:
            repo_id, rev = s, "main"
        return "http", f"https://huggingface.co/{repo_id}/resolve/{rev}/"
    raise ValueError(
        f"Unsupported repo/URL {repo_or_url!r}: expected http(s):// URL, file:// URL, local dir, or HF repo 'org/name'"
    )


class _RepoTransport:
    """Thread-safe HTTP `Range:` / `file://` transport with exact byte/request telemetry."""

    def __init__(self, repo_or_url: str, *, hf_token: Optional[str] = None, timeout: float = 60.0) -> None:
        self.kind, self.base = _normalize_repo_base(repo_or_url)
        self.hf_token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self.bytes_fetched = 0
        self.http_requests = 0
        self.range_requests = 0
        self.resumed_bytes = 0

    def _add_stats(self, nbytes: int, *, is_range: bool) -> None:
        with self._lock:
            self.bytes_fetched += int(nbytes)
            self.http_requests += 1
            if is_range:
                self.range_requests += 1

    def add_resumed(self, nbytes: int) -> None:
        with self._lock:
            self.resumed_bytes += int(nbytes)

    def _build_url(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return urllib.parse.urljoin(self.base, urllib.parse.quote(clean, safe="/"))

    def _headers(self, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
        hdrs = {"User-Agent": "tfq3-pull/5.0"}
        if self.hf_token:
            hdrs["Authorization"] = f"Bearer {self.hf_token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def fetch_full(self, rel_path: str) -> bytes:
        if self.kind == "local":
            p = os.path.join(self.base, rel_path.lstrip("/"))
            with open(p, "rb") as f:
                data = f.read()
            self._add_stats(len(data), is_range=False)
            return data

        url = self._build_url(rel_path)
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers=self._headers())
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                self._add_stats(len(data), is_range=False)
                return data
            except (urllib.error.URLError, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.1 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch {url}: {last_err}")

    def fetch_range(self, rel_path: str, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        if self.kind == "local":
            p = os.path.join(self.base, rel_path.lstrip("/"))
            with open(p, "rb") as f:
                f.seek(offset)
                data = f.read(length)
            if len(data) != length:
                raise IOError(f"Short local range read on {p}: got {len(data)}, expected {length}")
            self._add_stats(len(data), is_range=True)
            return data

        url = self._build_url(rel_path)
        end_incl = offset + length - 1
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url,
                    headers=self._headers({"Range": f"bytes={offset}-{end_incl}"}),
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = getattr(resp, "status", 200)
                    body = resp.read()
                if status == 206:
                    if len(body) != length:
                        raise IOError(
                            f"HTTP 206 range length mismatch on {url} [{offset}-{end_incl}]: "
                            f"got {len(body)}, expected {length}"
                        )
                    self._add_stats(len(body), is_range=True)
                    return body
                if status == 200 and len(body) >= offset + length:
                    # Fallback if an origin ignores Range on tiny files
                    self._add_stats(len(body), is_range=False)
                    return body[offset : offset + length]
                raise IOError(f"Unexpected HTTP {status} for Range bytes={offset}-{end_incl} on {url}")
            except (urllib.error.URLError, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.1 * (attempt + 1))
        raise RuntimeError(f"Failed HTTP Range [{offset}-{end_incl}] on {url}: {last_err}")


def _sanitize_part_key(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _fetch_ranges_coalesced(
    transport: _RepoTransport,
    shard: str,
    ranges: list[tuple[int, int]],
) -> bytes:
    """Fetch a list of `(offset, length)` byte slices, coalescing zero-gap adjacent ranges."""
    if not ranges:
        return b""
    merged: list[tuple[int, int]] = []
    for off, ln in ranges:
        if ln <= 0:
            continue
        if merged and merged[-1][0] + merged[-1][1] == off:
            merged[-1] = (merged[-1][0], merged[-1][1] + ln)
        else:
            merged.append((off, ln))
    out = bytearray()
    for off, ln in merged:
        out.extend(transport.fetch_range(shard, off, ln))
    return bytes(out)


def _verify_tfq5_weight_payload(
    name: str,
    w_bytes: bytes,
    r_info: dict[str, Any],
    sl: TpSliceSpec,
    rate_x2: int,
) -> int:
    """
    Strictly verify pulled TFQ5 weight bytes against manifest `XXH64` hashes:
      - Full tensor -> verify against `weight_xxh64`
      - Col-TP slice -> verify each pulled row-block against `rowblk_xxh64` (and `block_xxh64` if present)
      - Row-TP slice -> verify each pulled 128x128 super-block against `block_xxh64`
    Supports both uniform (`rate_x2 in 3..10`) and mixed-rowblk (`FLAG_PER_ROWBLK_RATE`).
    Returns the `XXH64` of the pulled local weight payload (to embed in output `Tfp5TensorMeta`).
    """
    is_mixed = bool(r_info.get("per_rowblk_rate"))
    if is_mixed:
        rb_rates = [int(r) for r in r_info["rowblk_rates"]]
        nbc_loc = sl.bc1 - sl.bc0
        expected_len = sum(nbc_loc * 256 * rb_rates[br] * 4 for br in range(sl.br0, sl.br1))
    else:
        blk_bytes = 256 * rate_x2 * 4
        expected_len = (sl.br1 - sl.br0) * (sl.bc1 - sl.bc0) * blk_bytes

    if len(w_bytes) != expected_len:
        raise TfqIntegrityError(
            f"Weight byte count mismatch for '{name}': got {len(w_bytes)}, expected {expected_len}"
        )

    is_full = (sl.br0 == 0 and sl.br1 == sl.nbr_total and sl.bc0 == 0 and sl.bc1 == sl.nbc_total)
    mv = memoryview(w_bytes)
    local_hash = xxh64(mv)

    if is_full and r_info.get("weight_xxh64"):
        exp = _parse_hex64(r_info["weight_xxh64"])
        if local_hash != exp:
            raise TfqIntegrityError(
                f"XXH64 mismatch for '{name}' (full): got {_hex64(local_hash)}, expected {_hex64(exp)}"
            )
        return local_hash

    block_hashes = r_info.get("block_xxh64")
    if block_hashes is not None:
        pos = 0
        for br in range(sl.br0, sl.br1):
            blk_b = (256 * rb_rates[br] * 4) if is_mixed else (256 * rate_x2 * 4)
            for bc in range(sl.bc0, sl.bc1):
                got_b = xxh64(mv[pos : pos + blk_b])
                exp_b = _parse_hex64(block_hashes[br * sl.nbc_total + bc])
                if got_b != exp_b:
                    raise TfqIntegrityError(
                        f"XXH64 block mismatch for '{name}' block ({br},{bc}): "
                        f"got {_hex64(got_b)}, expected {_hex64(exp_b)}"
                    )
                pos += blk_b
        return local_hash

    rowblk_hashes = r_info.get("rowblk_xxh64")
    if rowblk_hashes is not None and sl.bc0 == 0 and sl.bc1 == sl.nbc_total:
        pos = 0
        for br in range(sl.br0, sl.br1):
            rb_b = sl.nbc_total * 256 * (rb_rates[br] if is_mixed else rate_x2) * 4
            got_rb = xxh64(mv[pos : pos + rb_b])
            exp_rb = _parse_hex64(rowblk_hashes[br])
            if got_rb != exp_rb:
                raise TfqIntegrityError(
                    f"XXH64 row-block mismatch for '{name}' br={br}: "
                    f"got {_hex64(got_rb)}, expected {_hex64(exp_rb)}"
                )
            pos += rb_b
        return local_hash

    return local_hash


def write_tfp5_shard(
    out_path: str | os.PathLike[str],
    tensors: list[dict[str, Any]],
) -> int:
    """
    Write a canonical 16 KiB-aligned `.tffp5` (`TFP5` v5) shard atomically.

    Each item in `tensors` must contain:
      `name`, `R`, `C`, `orig_R`, `orig_C`, `rate_x2`, `snr_db`,
      `scales_bytes`, `words_bytes`, optional `su_bytes`, optional `sv_bytes`,
      optional `per_rowblk_rate` + `rowblk_rates` (sets `FLAG_PER_ROWBLK_RATE`,
      writes `block_meta` after `su_sv` padded to 16 KiB before `off_weights`).
    Returns total shard bytes written.
    """
    prepared: list[dict[str, Any]] = []
    scale_blobs: list[bytes] = []
    susv_blobs: list[bytes] = []
    bmeta_blobs: list[bytes] = []
    word_blobs: list[bytes] = []

    sc_off = 0
    susv_off = 0
    bmeta_rel_off = 0
    w_off = 0

    for item in tensors:
        name = str(item["name"])
        R, C = int(item["R"]), int(item["C"])
        orig_R, orig_C = int(item["orig_R"]), int(item["orig_C"])
        snr_db = float(item.get("snr_db", 0.0))

        sc_b = bytes(item["scales_bytes"])
        w_b = bytes(item["words_bytes"])
        su_b = bytes(item["su_bytes"]) if item.get("su_bytes") else b""
        sv_b = bytes(item["sv_bytes"]) if item.get("sv_bytes") else b""

        is_mixed = bool(item.get("per_rowblk_rate")) or (item.get("rowblk_rates") is not None)
        tflags = 0
        if su_b:
            tflags |= TFQ5_FLAG_HAS_SU
            su_off = susv_off
            susv_blobs.append(su_b)
            susv_off += len(su_b) // 2
        else:
            su_off = TFQ5_NO_VEC

        if sv_b:
            tflags |= TFQ5_FLAG_HAS_SV
            sv_off = susv_off
            susv_blobs.append(sv_b)
            susv_off += len(sv_b) // 2
        else:
            sv_off = TFQ5_NO_VEC

        w_count = len(w_b) // 4
        w_hash = xxh64(w_b)

        rel_bm_off: Optional[int] = None
        if is_mixed:
            rb_rates = [int(r) for r in item["rowblk_rates"]]
            nbr, nbc = R // 128, C // 128
            if len(rb_rates) != nbr:
                raise ValueError(f"rowblk_rates len {len(rb_rates)} != R/128 ({nbr}) for '{name}'")
            bm_blob, bm_offs = _pack_rowblk_meta(rb_rates, nbc)
            if bm_offs[nbr] != w_count:
                raise ValueError(
                    f"Mixed-rowblk word_count mismatch for '{name}': got {w_count}, expected {bm_offs[nbr]}"
                )
            tflags |= TFQ5_FLAG_PER_ROWBLK_RATE
            rate_x2 = 0
            # Pad previous bmeta_rel_off to 8-byte boundary (each bm_blob is already 8-byte multiple)
            assert (bmeta_rel_off & 7) == 0 and (len(bm_blob) & 7) == 0
            rel_bm_off = bmeta_rel_off
            bmeta_blobs.append(bm_blob)
            bmeta_rel_off += len(bm_blob)
        else:
            rate_x2 = int(item["rate_x2"])

        prepared.append(
            {
                "name": name,
                "R": R,
                "C": C,
                "orig_R": orig_R,
                "orig_C": orig_C,
                "rate_x2": rate_x2,
                "tflags": tflags,
                "sc_off": sc_off,
                "su_off": su_off,
                "sv_off": sv_off,
                "snr_db": snr_db,
                "w_off": w_off,
                "w_count": w_count,
                "w_hash": w_hash,
                "rel_bm_off": rel_bm_off,
            }
        )
        scale_blobs.append(sc_b)
        word_blobs.append(w_b)
        sc_off += len(sc_b) // 2
        w_off += w_count

    scales_all = b"".join(scale_blobs)
    susv_all = b"".join(susv_blobs)
    bmeta_all = b"".join(bmeta_blobs)
    words_all = b"".join(word_blobs)

    off_meta = 64
    off_scales = _align16k(off_meta + len(prepared) * 128)
    off_su_sv = _align16k(off_scales + len(scales_all))
    bmeta_section_off = _align8(off_su_sv + len(susv_all))
    off_weights = _align16k(bmeta_section_off + len(bmeta_all))
    total_size = _align16k(off_weights + len(words_all))

    meta_blobs: list[bytes] = []
    for p in prepared:
        bm_abs = (bmeta_section_off + p["rel_bm_off"]) if p["rel_bm_off"] is not None else 0
        name_raw = p["name"].encode("utf-8")[:55].ljust(56, b"\x00")
        rec = struct.pack(
            "<56s9If4Q",
            name_raw,
            p["R"],
            p["C"],
            p["orig_R"],
            p["orig_C"],
            p["rate_x2"],
            p["tflags"],
            p["sc_off"],
            p["su_off"],
            p["sv_off"],
            p["snr_db"],
            p["w_off"],
            p["w_count"],
            p["w_hash"],
            bm_abs,
        )
        assert len(rec) == 128
        meta_blobs.append(rec)
    meta_all = b"".join(meta_blobs)

    hdr = struct.pack(
        "<4I6Q",
        MAGIC_TFP5,
        TFQ5_VER,
        len(tensors),
        0,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        sc_off,
        w_off,
    )
    assert len(hdr) == 64

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    buf = bytearray(total_size)
    buf[0:64] = hdr
    buf[off_meta : off_meta + len(meta_all)] = meta_all
    buf[off_scales : off_scales + len(scales_all)] = scales_all
    buf[off_su_sv : off_su_sv + len(susv_all)] = susv_all
    if bmeta_all:
        buf[bmeta_section_off : bmeta_section_off + len(bmeta_all)] = bmeta_all
    buf[off_weights : off_weights + len(words_all)] = words_all
    tmp_p.write_bytes(buf)
    os.replace(tmp_p, out_p)
    return total_size


def pull_profile(
    repo_or_url: str,
    *,
    profile: str = "balanced",
    out_dir: str | os.PathLike[str],
    node: Optional[str] = None,
    workers: int = 8,
    hf_token: Optional[str] = None,
    keep_parts: bool = False,
) -> dict[str, Any]:
    """
    Pull a TFQ5 profile (preset, uniform rate, or `<N>g` GiB budget) and optional TP rank
    (`--node R/N`) from a single multi-tier repository via concurrent HTTP `Range:` requests,
    with `.part` resume and strict `XXH64` verification.
    """
    tp_rank, tp_world = parse_node_spec(node)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    parts_dir = out_root / ".tfq_pull_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    transport = _RepoTransport(repo_or_url, hf_token=hf_token)

    # 1. Fetch tfq_profiles.json manifest
    manifest_raw = transport.fetch_full("tfq_profiles.json")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported profile manifest schema: {manifest.get('schema')!r}")

    # 2. Solve per-tensor rate allocation for requested profile / GiB budget
    chosen_rates, alloc_meta = resolve_profile_allocation(
        manifest, profile, tp_rank=tp_rank, tp_world=tp_world
    )

    # 3. Fetch & verify tables + residual files (with .part resume)
    def _fetch_verified_file(filename: str, exp_bytes: int, exp_hash_hex: Optional[str]) -> None:
        dst = out_root / filename
        part = parts_dir / f"{_sanitize_part_key(filename)}.part"
        exp_hash = _parse_hex64(exp_hash_hex) if exp_hash_hex else None

        for cand in (dst, part):
            if cand.is_file() and cand.stat().st_size == exp_bytes:
                raw_c = cand.read_bytes()
                if exp_hash is None or xxh64(raw_c) == exp_hash:
                    if cand != dst:
                        os.replace(cand, dst)
                    transport.add_resumed(len(raw_c))
                    return
                if cand == part:
                    part.unlink(missing_ok=True)

        data = transport.fetch_full(filename)
        if len(data) != exp_bytes:
            raise TfqIntegrityError(f"Size mismatch for '{filename}': got {len(data)}, expected {exp_bytes}")
        if exp_hash is not None:
            got = xxh64(data)
            if got != exp_hash:
                raise TfqIntegrityError(
                    f"XXH64 mismatch for '{filename}': got {_hex64(got)}, expected {_hex64(exp_hash)}"
                )
        part.write_bytes(data)
        if not keep_parts:
            os.replace(part, dst)
        else:
            shutil.copy2(part, dst)

    tables_info = manifest.get("tables")
    if tables_info:
        _fetch_verified_file(tables_info["filename"], int(tables_info["bytes"]), tables_info.get("xxh64"))

    for res in manifest.get("residuals", []):
        _fetch_verified_file(res["filename"], int(res["bytes"]), res.get("xxh64"))

    # 4. Concurrent HTTP Range fetching of every tensor's chosen rate & TP slice
    tensors_meta: dict[str, dict[str, Any]] = manifest["tensors"]

    def _pull_one_tensor(name: str) -> dict[str, Any]:
        t_rec = tensors_meta[name]
        r2 = chosen_rates[name]
        r_info = t_rec["rates"][str(r2)]
        shard = str(r_info["shard"])
        sl = compute_tp_slice(
            t_rec["R"],
            t_rec["C"],
            t_rec["orig_R"],
            t_rec["orig_C"],
            t_rec.get("tp_dim", "none"),
            tp_rank,
            tp_world,
        )
        is_mixed = bool(r_info.get("per_rowblk_rate"))
        rb_rates_all: Optional[list[int]] = [int(r) for r in r_info["rowblk_rates"]] if is_mixed else None
        rb_word_offs_all: Optional[list[int]] = [int(o) for o in r_info["rowblk_word_offs"]] if is_mixed else None
        local_rb_rates: Optional[list[int]] = rb_rates_all[sl.br0 : sl.br1] if rb_rates_all is not None else None

        safe_key = f"{_sanitize_part_key(name)}_r{r2}_n{tp_rank}of{tp_world}"
        w_part = parts_dir / f"{safe_key}.weights.part"
        sc_part = parts_dir / f"{safe_key}.scales.part"
        su_part = parts_dir / f"{safe_key}.su.part"
        sv_part = parts_dir / f"{safe_key}.sv.part"

        # 4a. Weight ranges (with .part resume + strict XXH64 verification)
        if is_mixed:
            assert local_rb_rates is not None and rb_rates_all is not None and rb_word_offs_all is not None
            w_expected_len = sum((sl.bc1 - sl.bc0) * 256 * r * 4 for r in local_rb_rates)
        else:
            blk_bytes = 256 * r2 * 4
            w_expected_len = (sl.br1 - sl.br0) * (sl.bc1 - sl.bc0) * blk_bytes

        w_bytes: Optional[bytes] = None
        if w_part.is_file() and w_part.stat().st_size == w_expected_len:
            cand_w = w_part.read_bytes()
            try:
                _verify_tfq5_weight_payload(name, cand_w, r_info, sl, r2)
                w_bytes = cand_w
                transport.add_resumed(len(cand_w))
            except TfqIntegrityError:
                w_part.unlink(missing_ok=True)

        if w_bytes is None:
            w_base = int(r_info["words_byte_off"])
            if is_mixed:
                assert rb_rates_all is not None and rb_word_offs_all is not None
                w_ranges = []
                for br in range(sl.br0, sl.br1):
                    blk_b = 256 * rb_rates_all[br] * 4
                    rb_off = w_base + rb_word_offs_all[br] * 4 + sl.bc0 * blk_b
                    rb_len = (sl.bc1 - sl.bc0) * blk_b
                    w_ranges.append((rb_off, rb_len))
            else:
                blk_bytes = 256 * r2 * 4
                w_ranges = [
                    (w_base + (br * sl.nbc_total + sl.bc0) * blk_bytes, (sl.bc1 - sl.bc0) * blk_bytes)
                    for br in range(sl.br0, sl.br1)
                ]
            w_bytes = _fetch_ranges_coalesced(transport, shard, w_ranges)
            try:
                _verify_tfq5_weight_payload(name, w_bytes, r_info, sl, r2)
            except TfqIntegrityError:
                w_part.unlink(missing_ok=True)
                raise
            w_part.write_bytes(w_bytes)

        # 4b. Scales ranges
        sc_expected_len = (sl.br1 - sl.br0) * (sl.bc1 - sl.bc0) * 2
        sc_bytes: Optional[bytes] = None
        is_full = sl.br0 == 0 and sl.br1 == sl.nbr_total and sl.bc0 == 0 and sl.bc1 == sl.nbc_total
        if sc_part.is_file() and sc_part.stat().st_size == sc_expected_len:
            cand_sc = sc_part.read_bytes()
            if not is_full or not r_info.get("scales_xxh64") or xxh64(cand_sc) == _parse_hex64(r_info["scales_xxh64"]):
                sc_bytes = cand_sc
                transport.add_resumed(len(cand_sc))
            else:
                sc_part.unlink(missing_ok=True)

        if sc_bytes is None:
            sc_base = int(r_info["scales_byte_off"])
            sc_ranges = [
                (sc_base + (br * sl.nbc_total + sl.bc0) * 2, (sl.bc1 - sl.bc0) * 2)
                for br in range(sl.br0, sl.br1)
            ]
            sc_bytes = _fetch_ranges_coalesced(transport, shard, sc_ranges)
            if is_full and r_info.get("scales_xxh64"):
                if xxh64(sc_bytes) != _parse_hex64(r_info["scales_xxh64"]):
                    raise TfqIntegrityError(f"Scales XXH64 mismatch for '{name}'")
            sc_part.write_bytes(sc_bytes)

        # 4c. Optional su range
        su_bytes = b""
        if r_info.get("su_byte_off") is not None:
            su_len = sl.C_local * 2
            su_full = sl.bc0 == 0 and sl.bc1 == sl.nbc_total
            if su_part.is_file() and su_part.stat().st_size == su_len:
                cand_su = su_part.read_bytes()
                if not su_full or not r_info.get("su_xxh64") or xxh64(cand_su) == _parse_hex64(r_info["su_xxh64"]):
                    su_bytes = cand_su
                    transport.add_resumed(len(cand_su))
                else:
                    su_part.unlink(missing_ok=True)
            if not su_bytes:
                su_off = int(r_info["su_byte_off"]) + sl.bc0 * 128 * 2
                su_bytes = transport.fetch_range(shard, su_off, su_len)
                if su_full and r_info.get("su_xxh64") and xxh64(su_bytes) != _parse_hex64(r_info["su_xxh64"]):
                    raise TfqIntegrityError(f"su XXH64 mismatch for '{name}'")
                su_part.write_bytes(su_bytes)

        # 4d. Optional sv range
        sv_bytes = b""
        if r_info.get("sv_byte_off") is not None:
            sv_len = sl.R_local * 2
            sv_full = sl.br0 == 0 and sl.br1 == sl.nbr_total
            if sv_part.is_file() and sv_part.stat().st_size == sv_len:
                cand_sv = sv_part.read_bytes()
                if not sv_full or not r_info.get("sv_xxh64") or xxh64(cand_sv) == _parse_hex64(r_info["sv_xxh64"]):
                    sv_bytes = cand_sv
                    transport.add_resumed(len(cand_sv))
                else:
                    sv_part.unlink(missing_ok=True)
            if not sv_bytes:
                sv_off = int(r_info["sv_byte_off"]) + sl.br0 * 128 * 2
                sv_bytes = transport.fetch_range(shard, sv_off, sv_len)
                if sv_full and r_info.get("sv_xxh64") and xxh64(sv_bytes) != _parse_hex64(r_info["sv_xxh64"]):
                    raise TfqIntegrityError(f"sv XXH64 mismatch for '{name}'")
                sv_part.write_bytes(sv_bytes)

        out_item: dict[str, Any] = {
            "name": name,
            "R": sl.R_local,
            "C": sl.C_local,
            "orig_R": sl.orig_R_local,
            "orig_C": sl.orig_C_local,
            "rate_x2": 0 if is_mixed else r2,
            "per_rowblk_rate": is_mixed,
            "bpw": (
                round(sum(local_rb_rates) / float(2 * len(local_rb_rates)), 4)
                if (is_mixed and local_rb_rates)
                else (r2 / 2.0)
            ),
            "snr_db": float(r_info.get("snr_db", 0.0)),
            "tp_dim": sl.tp_dim,
            "br0": sl.br0,
            "br1": sl.br1,
            "bc0": sl.bc0,
            "bc1": sl.bc1,
            "scales_bytes": sc_bytes,
            "su_bytes": su_bytes,
            "sv_bytes": sv_bytes,
            "words_bytes": w_bytes,
        }
        if is_mixed and local_rb_rates is not None:
            out_item["rowblk_rates"] = local_rb_rates
        return out_item

    tensor_names = sorted(tensors_meta.keys())
    pulled_map: dict[str, dict[str, Any]] = {}
    max_w = max(1, int(workers))
    with ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = {pool.submit(_pull_one_tensor, nm): nm for nm in tensor_names}
        for fut in as_completed(futs):
            nm = futs[fut]
            pulled_map[nm] = fut.result()

    pulled_list = [pulled_map[nm] for nm in tensor_names]

    # 5. Assemble standalone valid .tffp5 shard + tfq5_manifest.json + pull_receipt.json
    shard_name = (
        f"tfq5-rank{tp_rank}of{tp_world}-00001-of-00001.tffp5"
        if tp_world > 1
        else "tfq5-00001-of-00001.tffp5"
    )
    shard_bytes = write_tfp5_shard(out_root / shard_name, pulled_list)

    tfq5_manifest = {
        "format": "TFQ5",
        "version": TFQ5_VER,
        "tables": tables_info["filename"] if tables_info else "pw_v5_tables.bin",
        "tfq_shards": [shard_name],
        "residual_shards": [r["filename"] for r in manifest.get("residuals", []) if r["filename"].endswith(".safetensors")],
        "profile": profile,
        "tp_rank": tp_rank,
        "tp_world": tp_world,
        "allocation": alloc_meta,
        "tensors": [
            {
                "name": item["name"],
                "rate_x2": item["rate_x2"],
                "bpw": item["bpw"],
                "per_rowblk_rate": item["per_rowblk_rate"],
                **({"rowblk_rates": item["rowblk_rates"]} if item.get("rowblk_rates") is not None else {}),
                "orig_shape": [item["orig_R"], item["orig_C"]],
                "pad_shape": [item["R"], item["C"]],
                "tp_dim": item["tp_dim"],
                "br_range": [item["br0"], item["br1"]],
                "bc_range": [item["bc0"], item["bc1"]],
                "snr_db": item["snr_db"],
            }
            for item in pulled_list
        ],
    }
    (out_root / "tfq5_manifest.json").write_text(json.dumps(tfq5_manifest, indent=2) + "\n", encoding="utf-8")

    total_repo_bytes = int(manifest.get("total_repo_bytes") or 0)
    savings_pct = (
        round(100.0 * (1.0 - transport.bytes_fetched / float(total_repo_bytes)), 2)
        if total_repo_bytes > 0
        else 0.0
    )
    receipt = {
        "schema": SCHEMA_VERSION,
        "profile": profile,
        "tp_rank": tp_rank,
        "tp_world": tp_world,
        "shard": shard_name,
        "shard_bytes": int(shard_bytes),
        "bytes_fetched": int(transport.bytes_fetched),
        "resumed_bytes": int(transport.resumed_bytes),
        "http_requests": int(transport.http_requests),
        "range_requests": int(transport.range_requests),
        "total_repo_bytes": total_repo_bytes,
        "bandwidth_saved_pct": savings_pct,
        "allocation": alloc_meta,
        "chosen_rates_x2": chosen_rates,
        "xxh64_verified": True,
    }
    (out_root / "pull_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if not keep_parts:
        shutil.rmtree(parts_dir, ignore_errors=True)

    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tfq_profiles",
        description="TFQ5 Single-Repo Multi-Profile Manifest Builder & HTTP Range TP Puller.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Build tfq_profiles.json (tfq-profiles-v1) from rate-tier shards")
    p_build.add_argument("repo_dir", help="Repository directory containing tier shards, tables, and residuals")
    p_build.add_argument("--tier-dir", action="append", default=None, help="Optional relative tier subdirectory (repeatable)")
    p_build.add_argument("--model-name", default=None, help="Model display name for manifest")
    p_build.add_argument("-o", "--out", default=None, help="Output manifest path (default: <repo_dir>/tfq_profiles.json)")
    p_build.add_argument("--no-block-hashes", action="store_true", help="Omit per-128x128 block XXH64 array")

    p_pull = sub.add_parser("pull", help="Pull a TFQ tier, grade, or memory budget & optional TP rank over HTTP Range with XXH64 verification")
    p_pull.add_argument("repo", help="HF repo id (org/name[@rev]), http(s):// URL, file:// URL, or local directory")
    p_pull.add_argument(
        "--tier",
        "--profile",
        dest="profile",
        default="balanced",
        help="Quality tier (ultra|pro|balanced|compact|micro|max), codec grade (45|40|35|25|20), rate (3.0b), or memory budget (512g)",
    )
    p_pull.add_argument("--node", default=None, help="Optional TP rank/world slice, e.g. '0/2' or '1/2'")
    p_pull.add_argument("-o", "--out", required=True, help="Output checkpoint directory")
    p_pull.add_argument("--workers", type=int, default=8, help="Concurrent Range download workers (default: 8)")
    p_pull.add_argument("--hf-token", default=None, help="Optional Bearer token for private Hugging Face repos")
    p_pull.add_argument("--keep-parts", action="store_true", help="Keep verified .part cache after assembly")

    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.command == "build":
        mf = build_profiles_manifest(
            args.repo_dir,
            tier_dirs=args.tier_dir,
            model_name=args.model_name,
            output_path=args.out,
            include_block_hashes=not args.no_block_hashes,
        )
        print(
            f"Built tfq_profiles.json ({mf['schema']}): {len(mf['tensors'])} tensors, "
            f"tiers={list(mf['tiers'].keys())}, total_repo={mf['total_repo_bytes']:,} bytes"
        )
        return 0

    if args.command == "pull":
        rec = pull_profile(
            args.repo,
            profile=args.profile,
            out_dir=args.out,
            node=args.node,
            workers=args.workers,
            hf_token=args.hf_token,
            keep_parts=args.keep_parts,
        )
        print(
            f"Pulled profile '{rec['profile']}' (node={rec['tp_rank']}/{rec['tp_world']}, "
            f"avg={rec['allocation']['avg_bpw']:.2f} bpw) -> {args.out}\n"
            f"  fetched={rec['bytes_fetched']:,} B / repo={rec['total_repo_bytes']:,} B "
            f"(saved {rec['bandwidth_saved_pct']:.1f}%, range_reqs={rec['range_requests']}, "
            f"resumed={rec['resumed_bytes']:,} B, XXH64=PASS)"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
