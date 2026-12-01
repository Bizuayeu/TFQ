<p align="center">
  <img src="assets/tfq-header.jpg" alt="TensorFold TFQ — Ultra · Pro · Balanced · Compact · Micro — One Checkpoint for Metal and CUDA" width="100%">
</p>

# TFQ — TensorFold Native Quantization

**Cross-Platform: Apple Silicon (Metal) & NVIDIA GPUs (CUDA `sm_80+`) · Multi-GPU/Node TP · Single-Repo HTTP Range Pull · PyTorch / Hugging Face / vLLM & TensorFold**

**TFQ** (powered by TensorFold's Weyl Golden-Angle 16-bit Gaussian trellis engine, with legacy `TFQ3` / `TFQ4` checkpoints supported transparently) gives every model clean quality tiers and automatic hardware-memory fitting — **without bit-width guesswork**:

| Tier | Alias / Grade | Positioning | Typical Density |
|---|---|---|---|
| **TFQ Ultra** | `ultra` · `45` · `tfq-45` | Studio reference — virtually indistinguishable from FP8/BF16 | `4.5` |
| **TFQ Pro** | `pro` · `40` · `tfq-40` | Flagship sweet spot — near-lossless with huge KV headroom | `4.0` |
| **TFQ Balanced** | `balanced` · `35` / `30` | Fast daily driver + massive context | `3.5 / 3.0` |
| **TFQ Compact** | `compact` · `25` · `tfq-25` | High-density hero tier (per-128-row-block & per-expert mixed) | `2.5` |
| **TFQ Micro** | `micro` · `20` · `tfq-20` | Maximum compression | `2.0` |
| **Auto-Fit RAM** | `512g` · `256g` · `128g` · `24g` | Pulls ONLY the exact HTTP Range bytes that fit your machine (`--node R/N` for TP) | adaptive |

- **Frontier Quality Across Dense & 618B MoE Models (`[MEASURED]`):**
  - **Frontier 618B / 384-Expert MoE (`Inkling-2-Small`, **TFQ Compact** at `2.543 bpw`, `190 GiB` total packaged checkpoint):** Sequential 48-layer per-expert Hessian LDLQ-H + `--polish --polish-su` cuts exact `200,058`-vocab `fp64` model-text KL **`5.72×`** (`0.024670 -> 0.004314`, `-82.5%` vs data-free TFQ Compact), reaches **`97.99%` top-1 agreement** (`+3.06 pp`), and achieves **`2 / 0` stop flips** (`0` confident stop flips; code KL **`0.003269` / `8.95×`**, math KL **`0.001402` / `10.63×`**) over 100 disjoint held-out sequences (`97,815` tokens).
  - **Frontier 8B (`Meta-Llama-3.1-8B-Instruct`, all 224 linears):** **TFQ Compact (`2.5` mixed)** cuts exact `128k`-vocab KL **`-17.02%`**, ΔPPL **`-8.54%`**, Top-1 **`+0.98 pp`** vs EXLR8 `{2, 3}` (plus `-4.27%` KL / `-3.19%` ΔPPL at `Micro` and `-8.19%` KL at `3.0`).
  - **`Qwen2.5-1.5B` (all 196 linears):** **TFQ Compact (`2.5` mixed)** cuts ΔPPL **`-26.98%`** & KL **`-18.42%`** vs EXLR8 `{2, 3}` (and even *uniform* `TFQ-25` beats EXLR8 `{2, 3, 4}` mixed); **TFQ Pro (`4.0`)** cuts ΔPPL **`-39.1%`** & KL **`-10.2%`** vs EXLR8 (`100%` win rate across all 34 head-to-head runs).
  - **GPU Speed & Live Serving:** **`1.13×–1.39×` faster Metal decode** & **`1.03×–1.94×` faster Metal prefill** (`18/18` wins on Apple M5 Max), live `Meta-Llama-3.1-8B` **TFQ Compact** at **`50.3 tok/s`** on Apple M5 Max, and full NVIDIA CUDA FP16 `m16n8k16` & FP8 `m16n8k32` + fused MoE + `--tp 2/4/8` (`0` spills, `cos = 1.0000000`, up to `380.3 GB/s` / `32.11 TFLOPS` FP8 on GB10). See [`docs/TFQ_TRELLIS.md`](docs/TFQ_TRELLIS.md).
- **Backward Compatibility:** Legacy `TFQ3` (`3/4/5b` vector quantization) and `TFQ4-E8P` (`2.001 / 2.251 bpw` True QuIP# $E_8 + \frac{1}{4}$ lattices) remain supported via `tfq --format tfq3|tfq4` and `tfq3`.

> **One Checkpoint Format, Byte-Identical Conversion Across Platforms:**
> The same `.tffp5`/`.tffpw`/`.tffp4` checkpoint file runs unmodified on both Apple Silicon (Metal) and NVIDIA GPUs (CUDA `sm_80+`), and both Metal and CUDA converters emit **byte-for-byte identical files** (matching SHA-256 across all **20/20** TFQ dense + mixed-rowblk + MoE and **11/11** legacy TFQ4 verification artifacts) from the same source weights via embedded canonical tables (`reference/tables/`) and deterministic IEEE-754 encoder paths. *(Inference kernels on Metal vs CUDA use each architecture's native MMA and reduction schedules, so cross-vendor inference outputs match within normal fp16/bf16 rounding tolerance.)*

### How TFQ Works (Data-Free & Calibrated Modes)
1. **Weyl Golden-Angle 16-bit Gaussian Trellis (`1.5–5.0` in `0.5` steps):** Applies `su/sv` equilibration + `128×128` 2D Fast Walsh–Hadamard rotation (`2D FWHT-128`), then encodes independent `16×16` MMA-native tiles via exact 65,536-state Viterbi (32 KiB on-chip TG-SRAM Metal kernels & CUDA compressed-SMEM kernels) or fast beam-1024 against one fixed **4 KiB** canonical normal bin-mean LUT (`lut_fp16[2048]`, plus companion `2 KiB` `lut_e4m3[2048]` for Hopper/Blackwell FP8 prefill). Per-128-row-block mixed widths (`FLAG_PER_ROWBLK_RATE`) let a single tensor blend `0.5`-step rates with zero warp divergence and stateless `--tp 2/4/8` sharding.
2. **Data-free mode (minutes to convert):** Runs out of the box with zero calibration data — scoring MoE expert importance from router norms + weight energy (`moe_heat_rank.hpp`) and supporting automatic hardware-memory fitting (`--target-gib` / `--fit`).
3. **Calibrated Hessian-LDLQ + Scale/`su` Polish (same binary format, zero runtime decode cost):**
   - **Block-16 Backward Hessian LDLQ-H (`--hessian-dir`):** Minimizes real activation error $\|(W - \hat{W})X^T\|_F^2$ in the rotated domain with damped Cholesky error feedback, per-expert MoE Hessians, fused `gate+up` batching, and optional sequential 2-stage layer conversion (`--stage gu`, `--stage down --merge-gu`).
   - **2-Step Scale + Exact Hessian `su` Polish (`--polish --polish-su`):** Refines `S_blk`, `sv`, and input channel scales `su` in exact `fp16` with strict Hessian monotonicity guards at zero runtime cost.
   - **0.5-Step Hessian-KL Knapsack (`tfq knapsack` / `--rate-plan`):** Allocates fractional density across projections, 128-row blocks, and MoE experts.
4. **16 KiB–aligned zero-copy shards + bit-exact speculative decoding:** Fixed reduction order guarantees **100% bit-exact** `DFlash2`, `DSpine`, and `MTP` speculative verification (`--no-drafts == drafted` at `temp=0`).

---

## Get Started

### 1. Install `tfq` (one command — auto-detects Mac Metal or NVIDIA CUDA)

```bash
curl -fsSL https://raw.githubusercontent.com/ashhart/TFQ/main/install.sh | bash
```

*(Prefer building from a local clone? Run `git clone https://github.com/ashhart/TFQ.git && cd TFQ && make install`.)*

### 2. Convert any Safetensors model (or fit to your exact RAM/VRAM budget)

```bash
# TFQ — pick a quality tier (ultra, pro, balanced, compact, micro) or your RAM budget (512g, 256g, 128g)
tfq /path/to/GLM-5.3-FP8 --tier ultra                                           # TFQ Ultra (4.5 studio reference, ~408 GiB on 512 GB Studio)
tfq /path/to/GLM-5.3-FP8 --tier pro                                             # TFQ Pro (4.0 flagship sweet spot, ~366 GiB)
tfq meta-llama/Llama-3.1-8B-Instruct --tier compact --mixed-rowblk --polish     # TFQ Compact (2.5 per-block mixed + CD polish)
tfq /path/to/Inkling-2-Small --family inkling2 --rate-plan plan.json \
    --hessian-dir ./H --polish --polish-su                                      # Calibrated frontier MoE (LDLQ-H + scale/su polish)

# Single-repo HTTP Range pull — pull by tier, grade (45/40/25), or your machine's RAM + TP rank
tfq pull TensorFold/GLM-5.3-TFQ --tier ultra --out ./GLM-5.3-TFQ-Ultra
tensorfold pull TensorFold/GLM-5.3-TFQ --tfq 512g --node 0/2 --dir ./rank0

# Legacy TFQ3 / TFQ4-E8P workflows remain fully supported:
tfq3 Qwen/Qwen3.8-27B
tfq3 meta-llama/Llama-3.1-8B-Instruct --target-gib 5.0
tfq3 /path/to/any-safetensors-model --fit auto

# Quantize vision encoders, speculative drafters, embeddings, or 2.001 / 2.251 bpw TFQ4-E8P
tfq3 /path/to/Qwen3.8-27B-DFlash2 --quantize-drafter --bits 4
tfq3 /path/to/Qwen2.5-1.5B --bits 2 --table-kind e8p --quantize-embed        # 2.001 bpw True E8P-256
tfq3 /path/to/Qwen2.5-1.5B --bits 2.25 --table-kind e8p1024                  # 2.251 bpw True E8P-1024 (-73.2% PPL vs 2.0b)

# Hybrid hot/cold MoE (4b/3b TFQ3 hot experts + 2.0b/2.25b TFQ4-E8P cold experts in one TFPW shard)
tfq3 /path/to/GLM-5.3-Flash-FP8 --glm-mode heat43225 --keep-nonmoe-bf16      # ~2.70 bpw MoE + BF16 non-MoE
tfq3 /path/to/Inkling-2-Mini --mode heat43225                                # 7.68 GiB (-32.6% vs uniform4)

# Validate, inspect, or evaluate & export a Hugging Face model card
tfq inspect -v ./Inkling-2-Small-TFQ-Compact
tfq3-eval --checkpoint ./Qwen2.5-1.5B-TFQ --ref-model Qwen/Qwen2.5-1.5B --model-card MODEL_CARD_SNIPPET.md
tfq doctor
```

### 3. Run Anywhere — PyTorch / Hugging Face, vLLM, or TensorFold

TFQ checkpoints are **not locked to TensorFold**:

```bash
# Install the Python package (bundles canonical tables, Metal shaders for zero-build MPS fused ops, MoE loader & vLLM plugin):
pip install .
```

```python
# Standard PyTorch + Hugging Face Transformers (zero TensorFold dependency):
# - Apple Silicon MPS: zero-build fused Metal kernels via torch.mps.compile_shader (3/4/5b TFQ3 & 2b TFQ4 kind=0/2)
# - NVIDIA CUDA: fused Tensor Core / E8P kernels via tfq3_cuda_ext (or CPU/MPS reference fallback)
from tfq3 import load_tfq_into_hf, TfpwCheckpoint
model = load_tfq_into_hf("./Qwen2.5-1.5B-TFQ3", device="mps")
```

```bash
# Optional native PyTorch CUDA extension (`tfq3_cuda.cuh` + `tfq4_cuda.cuh`, zero BF16 weight expansion):
pip install --no-build-isolation -e integrations/pytorch

# Or serve natively on Mac (Metal) or NVIDIA GPU (CUDA) with TensorFold:
tensorfold serve ./Qwen3.8-27B-TFQ3 --host 0.0.0.0 --port 18650 --context 32768
tensorfold serve ./Qwen3.8-27B-TFQ3 --drafter /path/to/Qwen3.8-27B-DFlash2
```

See [`integrations/README.md`](integrations/README.md) for PyTorch, Hugging Face, and vLLM plugin details.

---

## Controlled Head-to-Head Quality Benchmarks `[MEASURED]`

Controlled comparison on **`Qwen/Qwen2.5-1.5B`** (all **196** transformer linear layers quantized; `embed_tokens` & `lm_head` kept BF16; full WikiText-2 test split: **`145 × 2048 = 296,815` scored tokens**; full-vocabulary exact `fp64` KL across **all `296,815` tokens**; paired per-sequence `ΔNLL` vs BF16 with 2,000-sample paired bootstrap 95% CI). Full SHA-256 provenance receipt (`git_dirty: false`, pinning clean commit `5079156`, converter binary hashes, output shard hashes, and raw `seq_nlls`): [`benchmarks/provenance_qwen25_1p5b.json`](benchmarks/provenance_qwen25_1p5b.json) (reproduce with `tools/bench_quantizers.py --seq-len 2048 --eval-seqs 0 --kl-seqs 0`).

> *Baseline note: Non-TFQ baselines below are in-house reference implementations in `tools/bench_quantizers.py` (our `GPTQ-LDLQ` baseline omits act-order and fixes group min/max scales before feedback; `Scalar Lloyd-Max + LDLQ` uses a 1D optimal Gaussian grid after 2D-FWHT, not EXL3's trellis codebook).*

| Method (`Gold BF16 PPL = 9.2198`) | Eff. bpw | Calib? | Held-Out Out-SNR | WikiText-2 PPL | Paired `ΔNLL` vs BF16 (95% CI) | Mean KL (all tok) | p99 KL | Conv Time |
|---|---:|---|---:|---:|---|---:|---:|---:|
| RTN / Affine 4b (in-house, `g64`) | 4.500 | No | 21.61 dB | 9.9375 | `+0.07495 [+0.07266, +0.07735]` | 0.09606 | 0.6645 | 0.5 s |
| AWQ-style Salient-Scale 4b (in-house, `g128`) | 4.250 | Yes | 22.42 dB | 9.8361 | `+0.06470 [+0.06281, +0.06658]` | 0.07645 | 0.6184 | 10.9 s |
| GPTQ-LDLQ 4b (in-house, no act-order, `g128`) | 4.250 | Yes | 24.21 dB | 9.7188 | `+0.05270 [+0.05039, +0.05500]` | 0.05999 | 0.5435 | 62.2 s |
| **TFQ3-4b Data-Free (real `.tffpw`)** | **4.001** | **No** | **24.41 dB** | **9.6436** | **`+0.04494 [+0.04313, +0.04679]`** | **0.05507** | **0.3848** | **29.9 s** |
| **TFQ3-4b + Hessian-LDLQ (same `TFPN`)** | **4.001** | Yes | **25.99 dB** | **9.5979** | **`+0.04019 [+0.03790, +0.04249]`** | 0.05984 | 0.5213 | 241.4 s |
| Scalar Lloyd-Max + LDLQ 4b (in-house ref) | 4.001 | Yes | 25.94 dB | **9.5577** | **`+0.03599 [+0.03400, +0.03786]`** | **0.04669** | 0.4300 | 94.6 s |
| RTN / Affine 3b (in-house, `g64`) | 3.500 | No | 14.97 dB | 14.5073 | `+0.45329 [+0.44546, +0.46163]` | 0.50406 | 3.0593 | 0.4 s |
| AWQ-style Salient-Scale 3b (in-house, `g128`) | 3.250 | Yes | 15.80 dB | 13.6294 | `+0.39088 [+0.38220, +0.39925]` | 0.42469 | 3.0958 | 8.4 s |
| GPTQ-LDLQ 3b (in-house, no act-order, `g128`) | 3.250 | Yes | 17.47 dB | 12.6126 | `+0.31334 [+0.30352, +0.32380]` | 0.34027 | 2.8809 | 62.7 s |
| **TFQ3-3b Data-Free (real `.tffpw`)** | **3.001** | **No** | **18.31 dB** | **11.2579** | **`+0.19971 [+0.19514, +0.20413]`** | **0.22068** | **1.5705** | **22.8 s** |
| Scalar Lloyd-Max + LDLQ 3b (in-house ref) | 3.001 | Yes | **20.26 dB** | **10.9609** | **`+0.17298 [+0.16512, +0.18215]`** | **0.20569** | 1.7974 | 99.8 s |

**Trade-off summary:** With zero calibration data in ~23–30 seconds, data-free TFQ3 beats our in-house RTN/Affine, AWQ-style, and no-act-order GPTQ-LDLQ baselines at both 4-bit (`ΔNLL +0.0449` vs `+0.0527`, non-overlapping 95% CIs, `-29%` p99 KL at `0.25` fewer bpw) and 3-bit (`PPL 11.26` vs `12.61`, `-45%` p99 KL at `0.25` fewer bpw). Full per-column Hessian LDLQ after 2D-FWHT (`Scalar Lloyd-Max + LDLQ` ref, and external calibrated quantizers like EXL3/QTIP) still achieves lower PPL and mean KL when calibration data and slower conversion are acceptable.

### Flagship TensorFold Runtime Families `[MEASURED — TensorFold runner, no per-sequence JSON receipt in benchmarks/]`

> *Provenance note: The table below summarizes earlier TensorFold hardware measurements; unlike the Qwen2.5-1.5B receipt above, these runs do not yet have committed per-sequence JSON receipts under `benchmarks/`. On `Qwen3.8-Flash-Next` (`2,004` scored tokens), the `0.011` PPL difference between `5.996` and `6.007` is within sampling noise (i.e. parity with 8-bit gold).*

| Model | Recipe & Exact bpw | **TFQ3 Size** | Quality Status | Metal & CUDA Runtime / Drafters |
|---|---|---:|---|---|
| **Qwen3.8-27B** (Dense 64L) | 4.001 bpw linear + BF16 or Q8 residuals (data-free) | **14.37 GiB** (BF16) / **13.23 GiB** (Q8) | **`[MEASURED]`** 4,790-tok PPL `5.368`, −31% mean KL / −46% p99 KL vs MLX 4-bit (`248,320` vocab, 1,022 pos) | Metal [`#4974`](https://github.com/ashhart/TensorFold/pull/4974) (`DFlash2` **+75%**, bit-exact) · CUDA [`#4986`](https://github.com/ashhart/TensorFold/pull/4986) (`BM=64` **1.73×** prefill, `DFlash2` **3.50×**, `DSpine` **3.97×**, bit-exact) |
| **Qwen3.8-Flash-Next** (512E MoE) | 3.411 bpw MoE + 8b non-MoE + 3b PLE | **78.99 GiB** (fits 128 GB Macs) | **`[MEASURED]`** 2,004-tok PPL `5.996` vs `6.007` 8-bit gold (within noise; `MLX 4b = 6.644`) | Metal [`#4964`](https://github.com/ashhart/TensorFold/pull/4964) (`MTP d3` **+86%**, `154.5 tok/s`, bit-exact) · CUDA [`#4986`](https://github.com/ashhart/TensorFold/pull/4986) |
| **GLM-5.3-Flash** (288E MoE) | Compact: `3.39 bpw` MoE (`heat43`=3.33 bpw) + 4b/5b `nonmoe.tffpw` (or `--glm-mode uniform4 --keep-nonmoe-bf16` for 4.00 bpw + BF16 non-MoE) | **139.6 GB** (compact) / **167.5 GB** (uniform 4b + BF16 non-MoE) | **`[MEASURED — 4,094 tok]`** Matched-4b PPL `1.8326` vs `1.7943` FP8 (`+0.0211` nats); full task eval pending | Metal [`#4953`](https://github.com/ashhart/TensorFold/pull/4953) (`p2048 +11.9%`, `MTP` `95.2 tok/s`, `DFlash2` `85.3 tok/s`, bit-exact) · CUDA [`#4986`](https://github.com/ashhart/TensorFold/pull/4986) |

*See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for complete tables, provenance tags, and Metal/CUDA microbenchmarks.*

---

## Requirements, Build & Verification

- **Apple Silicon (macOS, M1–M5 — Metal):** Xcode Command Line Tools (`clang++`, `xcrun metal`, `xcrun metallib`). `[MEASURED]`
- **NVIDIA GPUs (Linux, `sm_80+` — CUDA):** CUDA Toolkit (`nvcc` 12+/13+) and `g++`. `[MEASURED]`
- **AMD ROCm / HIP (`src/kernels/hip/tfq3_hip.h`):** `[SOURCE-ONLY / NOT HARDWARE-VERIFIED]` — portable wave32/wave64 kernels written and syntax-checked only; no AMD GPU hardware verification has been run yet.

```bash
git clone https://github.com/ashhart/TFQ.git
cd TFQ

# macOS (Apple Silicon Metal):
make install           # builds Metal converters (TFQ + legacy TFQ3/TFQ4) + metallibs and installs `tfq` / `tfq3` into ~/.local/bin
make test              # runs Python references, golden vectors, data-free MoE ranker, strict validator controls, and GPU E2E round-trips
make test-tfq5-metal   # fp64 Metal parity across all TFQ rates (1.5–5.0 + mixed-rowblk) + bench
make test-metal        # fp64 Metal parity (legacy TFQ3 3b/4b/5b bit-exact sk8 r1==r16==r32 + BM=32 prefill + Col-TP/Row-TP=4) + bench
make test-tfq4-metal   # fp64 Metal parity (legacy TFQ4 2.001 bpw 8D E8-initialized Voronoi, bit-exact r1==r16) + bench

# Linux (NVIDIA CUDA — pass CUDA_ARCH=sm_80 / sm_86 / sm_89 / sm_90 / sm_100 / sm_121):
make install CUDA_ARCH=sm_121
make test CUDA_ARCH=sm_121
make test-tfq5-cuda CUDA_ARCH=sm_121
make test-cuda CUDA_ARCH=sm_121
make test-tfq4-cuda CUDA_ARCH=sm_121
```

---

## Documentation & Tools

- **[`docs/TFQ_TRELLIS.md`](docs/TFQ_TRELLIS.md)** — TFQ Weyl Golden-Angle 16-bit trellis specification, `FLAG_PER_ROWBLK_RATE` mixed widths, per-expert MoE Hessian LDLQ-H + `--polish-su`, frontier `Inkling-2-Small` / `Llama-3.1-8B` / `Qwen2.5-1.5B` receipts, Metal/CUDA speeds, and live TensorFold serving.
- **[`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md)** — Mathematical formulation of `2D FWHT-128`, `2D-AffineCoset/half4`, state-hash split-K resume, and Metal/CUDA execution.
- **[`docs/FORMAT_SPEC.md`](docs/FORMAT_SPEC.md)** — Byte-level binary specification for canonical tables and shard formats.
- **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** — Full provenance-tagged benchmarks (`[MEASURED]` / `[SOURCE-INSPECTED]` / `[NOT VERIFIED]`), plus undrafted GB10 dense receipt [`benchmarks/qwen38_27b_gb10_undrafted.json`](benchmarks/qwen38_27b_gb10_undrafted.json).
- **[`docs/TFQ4_SUB3BIT.md`](docs/TFQ4_SUB3BIT.md)** — Legacy sub-3-bit (`2.001` & `2.251 bpw`) `TFQ4-E8P` lattice format (`table_kind=0/1/2/3`), hybrid hot/cold MoE (`heat432` / `heat43225`), and Metal/CUDA kernels.
- **[`docs/TENSORFOLD_LOADER_SPEC.md`](docs/TENSORFOLD_LOADER_SPEC.md)** — Runtime integration spec for GLM `--keep-nonmoe-bf16` and Inkling-2 checkpoints.
- **[`docs/ERGO_TENSORFOLD_SPEC.md`](docs/ERGO_TENSORFOLD_SPEC.md)** — Verified `Amazon-FMR/Ergo` (`1.1T` MXFP4 → `~426 GiB` TFQ Balanced) + `Ergo-dspark` TensorFold serving & loader spec.
- **[`tools/tfq5_knapsack.py`](tools/tfq5_knapsack.py)** & **[`tools/tfq_profiles.py`](tools/tfq_profiles.py)** — `0.5`-step Hessian-KL knapsack planner (`tfq knapsack`) and single-repo HTTP Range multi-profile / TP puller (`tfq pull` / `tfq profile-build`).
- **[`tools/tfq3_eval.py`](tools/tfq3_eval.py)** — `tfq3-eval` CLI for offline `XXH64` inspection, WikiText-2 PPL, paired full-vocab `fp64` KL, throughput benchmarks, and Hugging Face model-card generation.
- **[`tools/tfq3_hessian.py`](tools/tfq3_hessian.py)** — Optional calibration-aware Hessian-weighted Beam-Viterbi + LDLQ encoder (`TFPN`/`TFP4`) and Safetensors Hessian exporter (`--export-hessians` / `--load-hessians`).
- **[`tools/bench_quantizers.py`](tools/bench_quantizers.py)** — Reproducible WikiText-2 PPL, full-vocab KL, and real-activation Output SNR benchmark + SHA-256 provenance generator.
- **[`integrations/`](integrations/README.md)** — Standalone PyTorch, Hugging Face `transformers`, and vLLM integrations.
- **[`reference/tfq3_reference.py`](reference/tfq3_reference.py)** & **[`reference/tfq4_lattice.py`](reference/tfq4_lattice.py)** — Pure-Python NumPy reference decoders.

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
