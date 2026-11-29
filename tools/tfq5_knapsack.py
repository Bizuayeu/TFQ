#!/usr/bin/env python3
"""
TFQ5 Hessian-KL Sensitivity 0.5 bpw Marginal-Utility Knapsack Allocator (`tfq5_knapsack.py`).

Unlike coarse integer-bit quantizers restricted to `{2, 3, 4}` bpw, TFQ5 spans an 8-point
`0.5 bpw` ladder (`rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10}` -> `1.5..5.0 bpw`) and supports
per-128-output-row-block mixed widths (`FLAG_PER_ROWBLK_RATE`) with zero warp divergence.

Given a safetensors model directory/file and optional `tfq_hessian_v1` calibration Hessians:
  1. Computes exact sensitivity per 128-row-block (or per tensor):
       - With Hessian:    S[br] = sum_{r in br} sum_c H[c, c] * W[r, c]^2
                          (or `(trace(H)/C) * ||W[br]||_F^2` with `--hessian-mode trace`)
       - Data-free:       S[br] = role_weight * boundary_mult * ||W[br]||_F^2
  2. Solves the exact convex greedy marginal-distortion-per-bit knapsack over
     `D(r) = 0.140 * 2^(-(r - 3))` (`r in [min_rate_x2..max_rate_x2]`) to hit either
     `--target-bpw <f>` or `--target-gib <f>`.
  3. Emits `tfq5_rate_plan.json` (`schema: "tfq5-rate-plan-v1"`) consumed directly by
     `tfq5-convert`, `tfq5-convert-cuda`, `tfq5-moe-convert`, and `tfq5-moe-convert-cuda`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = "tfq5-rate-plan-v1"
VALID_RATES_X2 = (3, 4, 5, 6, 7, 8, 9, 10)
ALIGN_16K = 16384

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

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


def distortion_curve(rate_x2: int) -> float:
    """Calibrated TFQ5 unit-variance MSE distortion curve `D(r) = 0.140 * 2^(-(r - 3))`."""
    return 0.140 * (2.0 ** (-(int(rate_x2) - 3)))


def parse_bits_to_rate_x2(val: float | str) -> int:
    f = float(val)
    r2 = int(round(f * 2.0))
    if r2 not in VALID_RATES_X2 or abs(f * 2.0 - r2) > 1e-4:
        raise ValueError(f"Unsupported TFQ5 rate {val!r}; valid values are 1.5..5.0 in 0.5 steps")
    return r2


def make_tfp5_name(weight_name: str) -> str:
    s = weight_name
    if s.endswith(".weight"):
        s = s[:-7]
    if len(s) >= 56:
        s = s[-55:]
    return s


def _classify_role_and_layer(name: str) -> tuple[Optional[int], str]:
    m = _LAYER_IDX_RE.search(name)
    layer_idx = int(m.group(1)) if m else None
    low = name.lower()
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "weight" and "." in name:
        leaf = name.rsplit(".", 2)[-2]

    if "lm_head" in low:
        role = "head"
    elif "embed_tokens" in low or "wte" in low or "tok_embeddings" in low:
        role = "embed"
    elif any(k in low for k in ("self_attn", "attention", ".attn.", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")):
        role = "attn"
    elif "down_proj" in low or leaf in ("w2", "down"):
        role = "down"
    elif "gate_proj" in low or leaf in ("w1", "gate"):
        role = "gate"
    elif "up_proj" in low or leaf in ("w3", "up"):
        role = "up"
    elif "experts" in low or "moe" in low:
        role = "moe"
    elif "mlp" in low:
        role = "mlp"
    else:
        role = "other"
    return layer_idx, role


def _is_quantizable_weight(
    name: str,
    shape: list[int],
    dtype: str,
    *,
    quantize_embed: bool = False,
    quantize_head: bool = False,
    quantize_vision: bool = False,
) -> bool:
    """Matches `src/converters/generic/planner.hpp` selection rules."""
    if len(shape) != 2:
        return False
    if dtype not in ("F32", "F16", "BF16", "F64"):
        return False
    r, c = int(shape[0]), int(shape[1])
    if r < 64 or c < 64:
        return False
    low = name.lower()
    if any(k in low for k in ("norm", "bias", "scale", "inv_freq", "rotary")):
        return False
    if not quantize_embed and any(k in low for k in ("embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe")):
        return False
    if not quantize_head and ("lm_head" in low or low == "output.weight"):
        return False
    if not quantize_vision and any(k in low for k in ("vision", "visual", "image_", "patch_embed", "mm_projector")):
        return False
    # Skip tiny MoE router gates (typically [n_experts, hidden] where n_experts <= 512 and name ends with .gate.weight)
    if (low.endswith(".mlp.gate.weight") or low.endswith(".block_sparse_moe.gate.weight")) and r <= 512:
        return False
    return True


def _open_safetensors_index(path: str | os.PathLike[str]) -> dict[str, tuple[Path, dict[str, Any], int]]:
    """
    Index all tensors across a single `.safetensors` file or a directory of shards.
    Returns `{tensor_name: (shard_path, meta_dict, data_start_offset)}`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Safetensors path not found: {path}")

    shard_files: list[Path] = []
    if p.is_file():
        shard_files = [p]
    else:
        for idx_nm in ("model.safetensors.index.json", "hessians.safetensors.index.json"):
            idx_p = p / idx_nm
            if idx_p.is_file():
                idx = json.loads(idx_p.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map") or {}
                seen: set[str] = set()
                for fn in wmap.values():
                    if fn not in seen:
                        seen.add(fn)
                        shard_files.append(p / fn)
                if shard_files:
                    break
        if not shard_files:
            shard_files = sorted(p.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found under {path}")

    index: dict[str, tuple[Path, dict[str, Any], int]] = {}
    for sf in shard_files:
        with open(sf, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_start = 8 + hdr_len
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                index[k] = (sf, v, data_start)
    return index


def _read_safetensor_f32(
    entry: tuple[Path, dict[str, Any], int],
    *,
    row_slice: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Read a safetensor (or contiguous row slice of a 2D tensor) into float32 numpy array."""
    sf, meta, data_start = entry
    dtype = str(meta["dtype"])
    shape = [int(x) for x in meta["shape"]]
    off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])

    itemsize = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}.get(dtype)
    if itemsize is None:
        raise ValueError(f"Unsupported safetensor dtype {dtype!r}")

    if row_slice is not None:
        assert len(shape) == 2
        r0, r1 = row_slice
        c = shape[1]
        byte_off = data_start + off0 + r0 * c * itemsize
        byte_len = (r1 - r0) * c * itemsize
        out_shape = (r1 - r0, c)
    else:
        byte_off = data_start + off0
        byte_len = off1 - off0
        out_shape = tuple(shape)

    with open(sf, "rb") as f:
        f.seek(byte_off)
        raw = f.read(byte_len)

    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(out_shape).copy()
    elif dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").reshape(out_shape).astype(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").reshape(out_shape).astype(np.float32)
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(out_shape)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {dtype}")
    return arr


def _resolve_hessian_key(
    h_index: dict[str, tuple[Path, dict[str, Any], int]],
    weight_name: str,
) -> Optional[str]:
    """Exact match to `HessianStore::resolve_key` in `tfq5-convert`."""
    if weight_name in h_index:
        return weight_name
    base = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
    if base in h_index:
        return base
    if (base + ".weight") in h_index:
        return base + ".weight"
    for suf in (".gate_proj", ".up_proj", ".gate", ".up"):
        if base.endswith(suf):
            pfx = base[: -len(suf)]
            if (pfx + ".gate_up") in h_index:
                return pfx + ".gate_up"
            if "." in pfx:
                epfx = pfx.rsplit(".", 1)[0]
                if (epfx + ".gate_up") in h_index:
                    return epfx + ".gate_up"
                if (epfx + ".w13") in h_index:
                    return epfx + ".w13"
    return None


def _load_hessian_diag(
    h_index: dict[str, tuple[Path, dict[str, Any], int]],
    key: str,
    orig_C: int,
) -> Optional[np.ndarray]:
    """Extract positive diagonal `[orig_C]` of Hessian `H` (supports 2D `[C,C]` or 1D `[C]`)."""
    entry = h_index.get(key)
    if entry is None:
        return None
    meta = entry[1]
    shape = [int(x) for x in meta["shape"]]
    if len(shape) == 1 and shape[0] == orig_C:
        d = _read_safetensor_f32(entry).astype(np.float64)
        return np.maximum(d, 0.0)
    if len(shape) == 2 and shape[0] == orig_C and shape[1] == orig_C:
        # Read diagonal efficiently without materializing huge NxN matrices if possible
        sf, m, data_start = entry
        dtype = str(m["dtype"])
        off0 = int(m["data_offsets"][0])
        itemsize = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}[dtype]
        if orig_C <= 4096:
            mat = _read_safetensor_f32(entry)
            d = np.diag(mat).astype(np.float64)
            return np.maximum(d, 0.0)
        diag_vals = np.empty(orig_C, dtype=np.float64)
        with open(sf, "rb") as f:
            for c in range(orig_C):
                f.seek(data_start + off0 + (c * orig_C + c) * itemsize)
                raw = f.read(itemsize)
                if dtype == "F32":
                    v = struct.unpack("<f", raw)[0]
                elif dtype == "F64":
                    v = struct.unpack("<d", raw)[0]
                elif dtype == "F16":
                    v = float(np.frombuffer(raw, dtype="<f2")[0])
                else:
                    u16 = struct.unpack("<H", raw)[0]
                    v = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
                diag_vals[c] = max(0.0, float(v))
        return diag_vals
    return None


def solve_knapsack_units(
    units: list[dict[str, Any]],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    min_rate_x2: int = 3,
    max_rate_x2: int = 10,
    fixed_overhead_bytes: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    """
    Exact greedy marginal-distortion-per-bit knapsack over `rate_x2 in [min_rate_x2..max_rate_x2]`.

    Each item in `units` must contain:
      - `id`: deterministic tie-break string
      - `sensitivity`: float >= 0 (Hessian-KL or role-weighted squared Frobenius energy)
      - `pad_elems`: int (`R_unit * C_unit`, multiple of 128*128)
      - `orig_elems`: int (`orig_R_unit * orig_C_unit`)
      - optional `min_rate_x2`, `max_rate_x2` per-unit clamps

    Because `D(r) = 0.140 * 2^(-(r - 3))` is strictly convex (`D(r) - D(r+1)` halves each step)
    and each `+1` increment in `rate_x2` adds `0.5 * pad_elems` bits = `pad_elems / 16` bytes,
    greedy selection by `sensitivity * (D(r) - D(r+1)) / step_bytes` is globally optimal.
    """
    if not units:
        raise ValueError("No units provided to knapsack solver")
    if target_bpw is None and target_gib is None:
        raise ValueError("Either target_bpw or target_gib must be specified")
    if min_rate_x2 not in VALID_RATES_X2 or max_rate_x2 not in VALID_RATES_X2 or min_rate_x2 > max_rate_x2:
        raise ValueError(f"Invalid rate bounds: [{min_rate_x2}, {max_rate_x2}]")

    n = len(units)
    rates = []
    u_max = []
    step_bytes = []
    tot_pad_elems = 0
    tot_orig_elems = 0
    cur_bytes = int(fixed_overhead_bytes)

    for u in units:
        lo = max(min_rate_x2, int(u.get("min_rate_x2", min_rate_x2)))
        hi = min(max_rate_x2, int(u.get("max_rate_x2", max_rate_x2)))
        lo = min(lo, hi)
        pe = int(u["pad_elems"])
        oe = int(u.get("orig_elems", pe))
        assert (pe % 16384) == 0, f"pad_elems={pe} must be a multiple of 128*128"
        # +1 rate_x2 = +0.5 bpw = (pe / 16384) * 256 * 4 = pe // 16 bytes
        sb = pe // 16
        rates.append(lo)
        u_max.append(hi)
        step_bytes.append(sb)
        cur_bytes += sb * lo
        tot_pad_elems += pe
        tot_orig_elems += oe

    if target_gib is not None:
        budget_bytes = int(round(float(target_gib) * float(1 << 30)))
    else:
        assert target_bpw is not None
        # Exact weight-word byte budget corresponding to `target_bpw` over `tot_pad_elems`
        # Note: at uniform `r`, weight bytes = sum(pe * r / 16) = tot_pad_elems * (r/2) / 8
        budget_bytes = int(fixed_overhead_bytes) + int(math.floor(float(target_bpw) * float(tot_pad_elems) / 8.0 + 1e-6))

    # Max-heap of `(-marginal_gain_per_byte, step_bytes, unit_id, idx)`
    heap: list[tuple[float, int, str, int]] = []
    for i, u in enumerate(units):
        r = rates[i]
        if r < u_max[i]:
            sens = max(float(u["sensitivity"]), 1e-30)
            dd = distortion_curve(r) - distortion_curve(r + 1)
            gain_per_byte = (sens * dd) / float(step_bytes[i])
            heapq.heappush(heap, (-gain_per_byte, step_bytes[i], str(u["id"]), i))

    while heap:
        neg_gpb, sb, uid, i = heapq.heappop(heap)
        if cur_bytes + sb <= budget_bytes:
            rates[i] += 1
            cur_bytes += sb
            r_new = rates[i]
            if r_new < u_max[i]:
                sens = max(float(units[i]["sensitivity"]), 1e-30)
                dd = distortion_curve(r_new) - distortion_curve(r_new + 1)
                gain_per_byte = (sens * dd) / float(sb)
                heapq.heappush(heap, (-gain_per_byte, sb, uid, i))

    achieved_bpw_pad = (
        sum((rates[i] / 2.0) * int(units[i]["pad_elems"]) for i in range(n))
        / float(max(tot_pad_elems, 1))
    )
    achieved_bpw_orig = (
        sum((rates[i] / 2.0) * int(units[i].get("orig_elems", units[i]["pad_elems"])) for i in range(n))
        / float(max(tot_orig_elems, 1))
    )

    # Compare proxy distortion vs continuous uniform baseline at the exact achieved_bpw_pad
    dist_mixed = sum(float(units[i]["sensitivity"]) * distortion_curve(rates[i]) for i in range(n))
    dist_uniform_cont = sum(
        float(units[i]["sensitivity"]) * (0.140 * (2.0 ** (-(2.0 * achieved_bpw_pad - 3.0))))
        for i in range(n)
    )
    red_pct = (
        100.0 * (1.0 - dist_mixed / dist_uniform_cont)
        if dist_uniform_cont > 0.0
        else 0.0
    )

    hist: dict[str, int] = {}
    for r in rates:
        hist[str(r)] = hist.get(str(r), 0) + 1

    stats = {
        "achieved_bpw": round(achieved_bpw_pad, 6),
        "achieved_bpw_orig": round(achieved_bpw_orig, 6),
        "weight_bytes": int(cur_bytes - int(fixed_overhead_bytes)),
        "total_estimated_bytes": int(cur_bytes),
        "budget_bytes": int(budget_bytes),
        "budget_exceeded": bool(cur_bytes > budget_bytes),
        "estimated_proxy_distortion_uniform": float(dist_uniform_cont),
        "estimated_proxy_distortion_mixed": float(dist_mixed),
        "distortion_reduction_pct": round(red_pct, 4),
        "rate_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
    }
    return rates, stats


def build_rate_plan(
    model_path: str | os.PathLike[str],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    hessian_dir: Optional[str | os.PathLike[str]] = None,
    hessian_mode: str = "diag",
    mixed_rowblk: bool = True,
    min_bits: float = 1.5,
    max_bits: float = 5.0,
    quantize_embed: bool = False,
    quantize_head: bool = False,
    quantize_vision: bool = False,
    head_min_bits: Optional[float] = None,
    always_emit_rowblk_flag: bool = False,
    eq_has_susv: bool = True,
) -> dict[str, Any]:
    """
    Analyze a safetensors model (+ optional Hessian directory) and produce a `tfq5-rate-plan-v1`
    JSON allocation dictionary.
    """
    min_r2 = parse_bits_to_rate_x2(min_bits)
    max_r2 = parse_bits_to_rate_x2(max_bits)
    head_min_r2 = parse_bits_to_rate_x2(head_min_bits) if head_min_bits is not None else min_r2

    model_index = _open_safetensors_index(model_path)
    h_index = _open_safetensors_index(hessian_dir) if hessian_dir else {}

    selected: list[tuple[str, list[int], str]] = []
    layer_indices: set[int] = set()
    for name in sorted(model_index.keys()):
        _, meta, _ = model_index[name]
        shape = [int(x) for x in meta["shape"]]
        dtype = str(meta["dtype"])
        if _is_quantizable_weight(
            name,
            shape,
            dtype,
            quantize_embed=quantize_embed,
            quantize_head=quantize_head,
            quantize_vision=quantize_vision,
        ):
            selected.append((name, shape, dtype))
            lidx, _ = _classify_role_and_layer(name)
            if lidx is not None:
                layer_indices.add(lidx)

    if not selected:
        raise ValueError(f"No quantizable 2D weight tensors found in {model_path}")

    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    # First pass: collect per-tensor Hessian diagonal (if available) to establish fallback scale
    h_diags: dict[str, Optional[np.ndarray]] = {}
    mean_h_vals: list[float] = []
    for name, shape, _ in selected:
        orig_C = shape[1]
        hkey = _resolve_hessian_key(h_index, name) if h_index else None
        hd = _load_hessian_diag(h_index, hkey, orig_C) if hkey else None
        h_diags[name] = hd
        if hd is not None and hd.size > 0:
            mval = float(np.mean(hd))
            if mval > 0.0:
                mean_h_vals.append(mval)

    hessian_used = len(mean_h_vals) > 0
    fallback_h_mean = float(np.median(mean_h_vals)) if mean_h_vals else 1.0

    # Second pass: compute exact sensitivity per 128-row-block (or per tensor)
    units: list[dict[str, Any]] = []
    tensor_unit_spans: list[tuple[str, str, int, int, int, int, int, int]] = []
    fixed_overhead = 0

    for name, shape, _ in selected:
        orig_R, orig_C = shape[0], shape[1]
        pad_R = ((orig_R + 127) // 128) * 128
        pad_C = ((orig_C + 127) // 128) * 128
        nbr, nbc = pad_R // 128, pad_C // 128
        tfp5_name = make_tfp5_name(name)

        lidx, role = _classify_role_and_layer(name)
        role_w = _ROLE_SENSITIVITY.get(role, 1.0)
        boundary_w = 1.0
        if lidx is not None and num_layers > 2:
            if lidx == 0 or lidx == num_layers - 1:
                boundary_w = 1.35

        hd = h_diags[name]
        # Fixed per-tensor non-weight bytes (scales + su_sv + block_meta)
        fixed_overhead += (nbr * nbc) * 2
        if eq_has_susv:
            fixed_overhead += (pad_R + pad_C) * 2
        if mixed_rowblk:
            fixed_overhead += ((nbr + 7) & ~7) + (nbr + 1) * 8

        # Compute exact per-row-block sensitivity by streaming 128-row slices
        rb_sens: list[float] = []
        entry = model_index[name]
        for br in range(nbr):
            r0 = br * 128
            r1 = min(orig_R, r0 + 128)
            if r0 >= r1:
                rb_sens.append(1e-30)
                continue
            W_blk = _read_safetensor_f32(entry, row_slice=(r0, r1)).astype(np.float64)
            col_e = np.sum(W_blk * W_blk, axis=0)  # [orig_C]
            if hd is not None:
                if hessian_mode == "trace":
                    s_val = float(np.mean(hd)) * float(np.sum(col_e))
                else:
                    s_val = float(np.dot(col_e, hd))
            else:
                s_val = float(np.sum(col_e)) * fallback_h_mean
                if not hessian_used:
                    s_val *= role_w * boundary_w
            rb_sens.append(max(s_val, 1e-30))

        u_min = head_min_r2 if role == "head" else min_r2
        u_start = len(units)
        if mixed_rowblk:
            for br in range(nbr):
                r_valid = max(0, min(orig_R, (br + 1) * 128) - br * 128)
                units.append(
                    {
                        "id": f"{tfp5_name}#br{br:05d}",
                        "tensor": tfp5_name,
                        "br": br,
                        "sensitivity": rb_sens[br],
                        "pad_elems": 128 * pad_C,
                        "orig_elems": r_valid * orig_C,
                        "min_rate_x2": u_min,
                        "max_rate_x2": max_r2,
                    }
                )
        else:
            units.append(
                {
                    "id": tfp5_name,
                    "tensor": tfp5_name,
                    "br": -1,
                    "sensitivity": float(sum(rb_sens)),
                    "pad_elems": pad_R * pad_C,
                    "orig_elems": orig_R * orig_C,
                    "min_rate_x2": u_min,
                    "max_rate_x2": max_r2,
                }
            )
        u_end = len(units)
        tensor_unit_spans.append((name, tfp5_name, orig_R, orig_C, pad_R, pad_C, u_start, u_end))

    # Add conservative header + alignment overhead if budgeting in GiB
    if target_gib is not None:
        fixed_overhead += 64 + len(selected) * 128 + 4 * ALIGN_16K

    rates, stats = solve_knapsack_units(
        units,
        target_bpw=target_bpw,
        target_gib=target_gib,
        min_rate_x2=min_r2,
        max_rate_x2=max_r2,
        fixed_overhead_bytes=fixed_overhead if target_gib is not None else 0,
    )

    tensors_plan: dict[str, dict[str, Any]] = {}
    for orig_name, tfp5_name, orig_R, orig_C, pad_R, pad_C, u0, u1 in tensor_unit_spans:
        nbr = pad_R // 128
        if mixed_rowblk:
            rb_rates = [int(rates[i]) for i in range(u0, u1)]
            assert len(rb_rates) == nbr
            is_distinct = len(set(rb_rates)) > 1
            emit_mixed = bool(is_distinct or always_emit_rowblk_flag)
            avg_bpw = sum(rb_rates) / float(2 * nbr)
            tensors_plan[tfp5_name] = {
                "weight_name": orig_name,
                "orig_shape": [orig_R, orig_C],
                "pad_shape": [pad_R, pad_C],
                "mixed_rowblk": emit_mixed,
                "rate_x2": 0 if emit_mixed else rb_rates[0],
                "avg_bpw": round(avg_bpw, 4),
                "rowblk_rates": rb_rates,
            }
        else:
            r2 = int(rates[u0])
            tensors_plan[tfp5_name] = {
                "weight_name": orig_name,
                "orig_shape": [orig_R, orig_C],
                "pad_shape": [pad_R, pad_C],
                "mixed_rowblk": False,
                "rate_x2": r2,
                "avg_bpw": round(r2 / 2.0, 4),
                "rowblk_rates": [r2] * nbr,
            }

    plan: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "granularity": "rowblk128" if mixed_rowblk else "tensor",
        "target_bpw": float(target_bpw) if target_bpw is not None else None,
        "target_gib": float(target_gib) if target_gib is not None else None,
        "min_rate_x2": min_r2,
        "max_rate_x2": max_r2,
        "hessian_used": hessian_used,
        "hessian_mode": hessian_mode if hessian_used else "none",
        **stats,
        "tensors": tensors_plan,
    }
    return plan


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tfq5_knapsack",
        description="TFQ5 Hessian-KL Sensitivity 0.5 bpw Marginal-Utility Knapsack Allocator.",
    )
    ap.add_argument("--model", "--input", dest="model", required=True, help="Input safetensors file or model directory")
    ap.add_argument("-o", "--out", "--output", dest="out", default="tfq5_rate_plan.json", help="Output rate plan JSON path")
    ap.add_argument("--hessian-dir", default=None, help="Optional tfq_hessian_v1 directory or safetensors file")
    ap.add_argument("--hessian-mode", choices=("diag", "trace"), default="diag", help="Hessian sensitivity formula (default: diag)")
    ap.add_argument("--target-bpw", type=float, default=None, help="Target average bits per weight (e.g. 2.5)")
    ap.add_argument("--target-gib", type=float, default=None, help="Target total GiB budget (e.g. 24.0)")
    ap.add_argument(
        "--mixed-rowblk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allocate per-128-row-block mixed rates (default: true; --no-mixed-rowblk for per-tensor)",
    )
    ap.add_argument("--min-bits", type=float, default=1.5, help="Minimum rate in bpw (default: 1.5)")
    ap.add_argument("--max-bits", type=float, default=5.0, help="Maximum rate in bpw (default: 5.0)")
    ap.add_argument("--head-min-bits", type=float, default=None, help="Optional minimum bpw for lm_head")
    ap.add_argument("--quantize-embed", action="store_true", help="Include embedding matrices")
    ap.add_argument("--quantize-head", action="store_true", help="Include lm_head matrix")
    ap.add_argument("--quantize-vision", action="store_true", help="Include vision encoder matrices")
    ap.add_argument("--always-emit-rowblk-flag", action="store_true", help="Always set mixed_rowblk=true even when a tensor is uniform")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.target_bpw is None and args.target_gib is None:
        args.target_bpw = 2.5

    plan = build_rate_plan(
        args.model,
        target_bpw=args.target_bpw,
        target_gib=args.target_gib,
        hessian_dir=args.hessian_dir,
        hessian_mode=args.hessian_mode,
        mixed_rowblk=args.mixed_rowblk,
        min_bits=args.min_bits,
        max_bits=args.max_bits,
        quantize_embed=args.quantize_embed,
        quantize_head=args.quantize_head,
        quantize_vision=args.quantize_vision,
        head_min_bits=args.head_min_bits,
        always_emit_rowblk_flag=args.always_emit_rowblk_flag,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    hist_str = ", ".join(f"{int(k)/2.0:.1f}b:{v}" for k, v in plan["rate_histogram"].items())
    print(
        f"Wrote TFQ5 rate plan ({plan['schema']}, {plan['granularity']}) -> {out_p}\n"
        f"  tensors={len(plan['tensors'])}, achieved={plan['achieved_bpw']:.4f} bpw "
        f"(hessian={plan['hessian_used']}), proxy distortion -{plan['distortion_reduction_pct']:.2f}% vs uniform\n"
        f"  histogram: {hist_str}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
