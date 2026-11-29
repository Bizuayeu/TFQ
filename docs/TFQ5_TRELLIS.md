# TFQ5 — Weyl Golden-Angle 16-Bit Gaussian Trellis (`1.5 – 5.0 bpw`)

**TFQ5** (`PWV5` v5 + `TFP5` v5) is TensorFold's next-generation trellis quantization format. It beats **EXLR8** (E4M3 MCG circular trellis) on **quality per bit**, **Apple Silicon Metal decode & prefill speed**, **NVIDIA CUDA Tensor Core serving** (direct FP16 `m16n8k16` & Blackwell/Hopper FP8 `m16n8k32` prefill), **half-bit rate granularity (`1.5 / 2.5 / 3.5 / 4.5 / 5.0 bpw`)**, **multi-GPU/multi-node Tensor Parallel (`--tp 2/4/8`)**, **single-repo HTTP Range multi-profile pulling (`tfq3 pull`)**, and **standalone PyTorch / MPS / CUDA / vLLM ecosystem**.

---

## 1. The Math Breakthrough: Weyl Golden-Angle Gaussian Trellis

Standard random-hash trellises (and EXLR8's 2-sum MCG hash rounded to OCP E4M3FN) throw $2^K$ pseudorandom darts per trellis step, causing random clumping across outgoing sibling branches.

**TFQ5** exploits the **Three-Distance / Weyl Equidistribution Theorem** in a single 3-instruction decode:

```c
// lut_fp16[2048] (4 KiB): exact symmetric conditional-expectation N(0,1) bin-means
// M = 0x61C88647u = round((1 - phi^-1) * 2^32) | 1  (golden angle)
half w = lut_fp16[(state * 0x61C88647u) >> 21];
```

1. **Quasi-Monte Carlo sibling stratification:** For any parent trellis state, its $2^K$ outgoing sibling states $s_0 + j$ map to $u_j = (u_0 + j(1 - \phi^{-1})) \bmod 1$ — maximally spaced around the Gaussian quantile function $\Phi^{-1}(u)$ with zero random clumping — while remaining pseudorandom across different parent states. As a result, TFQ5 beats **both EXLR8 (`+0.26` to `+0.46 dB`) AND an idealized i.i.d. random 65,536-state Gaussian codebook (`+0.15` to `+0.38 dB`)**.
2. **Exact normal bin-mean LUT (`PWV5`, `16 KiB` file, `XXH64 = 0xd94ffc03d8b9c9d8`):**
   - `lut_fp16[2048]` (`4 KiB`, lives in Metal `constant` cache at zero threadgroup-memory cost, or `4 KiB` SMEM on CUDA).
   - `lut_e4m3[2048]` (`2 KiB`): pre-rounded exact OCP `float8_e4m3fn` companion table enabling **`2×`-TFLOPS Hopper/Blackwell FP8 (`m16n8k32 e4m3×e4m3`) prefill** while keeping full exact `fp16` precision during decode!
3. **Open-start 16-bit shift register (`seed_init = 0x5A5Au`):**
   - Zero circular modulo wrap in GPU decode kernels (`vw(0) = 0x00005A5Au`), single-pass exact 65,536-state Viterbi (no 2-pass ring-closure penalty, `+0.03` to `+0.16 dB` higher SNR than circular wrap), and seamless compatibility between `--quality exact` (65,536-state compressed-SMEM Viterbi) and `--quality fast` (deterministic beam-1024).
4. **Unified integer & half-bit ladder (`rate_x2 in {3..10}` -> `1.5..5.0 bpw`):**
   - Alternating `(k_even, k_odd)` single-weight steps (`k_even = rate_x2 / 2`, `k_odd = (rate_x2 + 1) / 2`) pack into `16 * rate_x2` bytes (`4 * rate_x2` `uint32_t` words) per independent `16×16` tile:
     - `1.5b` (`48B`), `2.0b` (`64B`), `2.5b` (`80B`), `3.0b` (`96B`), `3.5b` (`112B`), `4.0b` (`128B`), `4.5b` (`144B`), `5.0b` (`160B`).
   - All 8 rates fit inside one single `uint64_t` bit register per warp/simdgroup lane with compile-time constant shifts.
5. **Direct `m16n8k16` MMA-native tile placement & stateless `128×128` super-blocks:**
   - Stream index `p = 8*l + j` maps to `out_r = (l >> 2) + 8*(j >> 2)`, `in_c = 2*(l & 3) + (j & 1) + 8*((j >> 1) & 1)` — landing directly in NVIDIA `mma.sync.aligned.m16n8k16` B-fragment registers with **zero shared-memory weight staging**.
   - Matrix reconstruction: $W = \operatorname{diag}(s_v)\, H_{128}\, (S_{\text{blk}} \odot Q_{\text{trellis}})\, H_{128}^T\, \operatorname{diag}(s_u)$ where `su[C]` and `sv[R]` fuse into input/output `FWHT-128` at zero extra passes, and `128×128` super-blocks (`br`-major, `tc8`-major tiles) enable 100% stateless `Col-TP` & `Row-TP` sharding (`--tp 2/4/8`).

---

## 2. Controlled Head-to-Head Quality Receipts vs EXLR8 `[MEASURED]`

### 2.1 Full 196-Layer `Qwen/Qwen2.5-1.5B` (WikiText-2 PPL + Exact fp64 Full-Vocab KL)
All 196 transformer linear layers quantized on the exact same pipeline (symmetric 4-step Sinkhorn `su/sv`, `128×128` block Hadamard, exact Block-16 backward Hessian-LDLQ calibrated on `64×512` WikiText-2 train, `h_col`-weighted 65,536-state Viterbi, evaluated on `16×1024 = 16,384` WikiText-2 test tokens). Raw JSON receipt: [`benchmarks/tfq5_vs_exlr8_qwen25_1p5b.json`](../benchmarks/tfq5_vs_exlr8_qwen25_1p5b.json).

| Bit Rate | Format | WikiText-2 PPL | ΔPPL vs BF16 | vs EXLR8 ΔPPL | Full-Vocab fp64 KL | vs EXLR8 KL | Top-1 | Mean Proxy Err | Encode Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `16.0 bpw` | **BF16 Gold** | `9.3454` | `0.0000` | — | `0.000000` | — | `100.00%` | `0.000000` | — |
| `2.0 bpw` | EXLR8 Exact | `12.7386` | `+3.3932` | baseline | `0.373444` | baseline | `73.00%` | `0.018296` | `1078.9 s` |
| **`2.0 bpw`** | **TFQ5** | **`12.3326`** | **`+2.9871`** | **`-12.0%`** | **`0.352175`** | **`-5.7%`** | **`73.92%`** | **`0.017127` (`-6.4%`)** | **`1010.2 s`** |
| **`2.5 bpw`** | **TFQ5** | **`10.5016`** | **`+1.1561`** | *EXLR8 N/A (`-65.9%` vs 2b)* | **`0.167508`** | *`-55.1%` vs 2b* | **`81.43%`** | **`0.008531`** | **`739.0 s`** |
| `3.0 bpw` | EXLR8 Exact | `9.9101` | `+0.5646` | baseline | `0.084705` | baseline | `86.44%` | `0.004488` | `706.7 s` |
| **`3.0 bpw`** | **TFQ5** | **`9.8587`** | **`+0.5132`** | **`-9.1%`** | **`0.079882`** | **`-5.7%`** | **`86.69%`** | **`0.004238` (`-5.6%`)** | **`615.6 s`** |
| `4.0 bpw` | EXLR8 Exact | `9.5154` | `+0.1700` | baseline | `0.023208` | baseline | `92.89%` | `0.001181` | `581.1 s` |
| **`4.0 bpw`** | **TFQ5** | **`9.4490`** | **`+0.1035`** | **`-39.1%`** | **`0.020836`** | **`-10.2%`** | **`93.07%`** | **`0.001060` (`-10.2%`)** | **`536.6 s`** |

### 2.2 Synthetic $\mathcal{N}(0,1)$ Rate-Distortion (1,048,576 Weights, Exact 65,536-State Viterbi)
| Bit Rate | EXLR8 (E4M3 MCG) | **TFQ5 (`0x61C88647` 4 KiB LUT)** | Gain vs EXLR8 | MSE Reduction |
|---:|---:|---:|---:|---:|
| `1.5 bpw` | *N/A* | **`8.568 dB`** | — | — |
| `2.0 bpw` | `11.328 dB` | **`11.597 dB`** | **`+0.270 dB`** | **`-6.0%`** |
| `2.5 bpw` | *N/A* | **`14.514 dB`** | — | — |
| `3.0 bpw` | `17.233 dB` | **`17.493 dB`** | **`+0.259 dB`** | **`-5.8%`** |
| `3.5 bpw` | *N/A* | **`20.390 dB`** | — | — |
| `4.0 bpw` | `23.006 dB` | **`23.461 dB`** | **`+0.456 dB`** | **`-10.0%`** |
| `5.0 bpw` | *N/A* | **`29.458 dB`** | — | — |

---

## 3. Controlled GPU Speed Receipts `[MEASURED]`

### 3.1 Apple Silicon Metal Head-to-Head: TFQ5 vs EXLR8 (`Apple M5 Max`, `NAX=true`)
Same GPU, same harness (`zig build -Doptimize=ReleaseSafe test-tfq5-metal`), identical shapes and bit widths (`18/18` wins across decode and prefill; all 8 TFQ5 rates `1.5–5.0 bpw` verified `cos = 1.0000000` vs `fp64` reference):

| Shape | Rate | Decode (`M=1`) TFQ5 | Decode (`M=1`) EXLR8 | **Decode Speedup** | Prefill (`M=128`) TFQ5 | Prefill (`M=128`) EXLR8 | **Prefill Speedup** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `down [4096×14336]` | `2b` | **83.8 µs** (`175.3 GB/s`) | 115.8 µs | **`1.38×`** | **0.867 ms** (`17.3 TF`) | 1.564 ms | **`1.80×`** |
| `down [4096×14336]` | `3b` | **95.0 µs** (`231.9 GB/s`) | 122.2 µs | **`1.29×`** | **0.827 ms** (`18.2 TF`) | 1.603 ms | **`1.94×`** |
| `down [4096×14336]` | `4b` | **79.0 µs** (`371.7 GB/s`) | 107.5 µs | **`1.36×`** | **0.878 ms** (`17.1 TF`) | 1.597 ms | **`1.82×`** |
| `gate [14336×4096]` | `2b` | **71.5 µs** (`205.5 GB/s`) | 99.1 µs | **`1.39×`** | **0.771 ms** (`19.5 TF`) | 0.793 ms | **`1.03×`** |
| `gate [14336×4096]` | `3b` | **93.0 µs** (`236.9 GB/s`) | 104.8 µs | **`1.13×`** | **0.768 ms** (`19.6 TF`) | 0.845 ms | **`1.10×`** |
| `gate [14336×4096]` | `4b` | **79.2 µs** (`371.0 GB/s`) | 93.3 µs | **`1.18×`** | **0.783 ms** (`19.2 TF`) | 0.892 ms | **`1.14×`** |
| `sq [4096×4096]` | `2b` | **27.8 µs** (`151.2 GB/s`) | 38.4 µs | **`1.38×`** | **0.254 ms** (`16.9 TF`) | 0.366 ms | **`1.44×`** |
| `sq [4096×4096]` | `3b` | **32.1 µs** (`195.9 GB/s`) | 40.6 µs | **`1.26×`** | **0.245 ms** (`17.5 TF`) | 0.377 ms | **`1.53×`** |
| `sq [4096×4096]` | `4b` | **28.1 µs** (`298.3 GB/s`) | 36.0 µs | **`1.28×`** | **0.258 ms** (`16.6 TF`) | 0.391 ms | **`1.51×`** |

Standalone `tfq5-metal-bench` (`make test-tfq5-metal`) on `Apple M5 Max`: `Qwen27 gate+up [34816×5120]` **`335.8 GB/s`** (`0.266 ms`, `4.0b`), `Qwen27 down [5120×17408]` (`sk=8`) **`328.3 GB/s`** (`0.136 ms`, `4.0b`), `GLM-attn [6144×6144]` (`sk=4`) **`300.1 GB/s`** (`0.063 ms`, `4.0b`), `rows=512` prefill up to **`12.30 TFLOPS`**.

### 3.2 NVIDIA CUDA (`sm_80+` / `sm_121` GB10 — EXLR8 Has Zero CUDA Serving)
- **Zero register spills** (`0 bytes spill`) across all TFQ5 CUDA kernels (`sm_80, sm_86, sm_89, sm_120, sm_121`).
- **Exact `fp64` parity across all 8 rates (`1.5–5.0 bpw`)**: `mv1`/`mma_sk`/`prefill_fp16` `cos = 0.99999998–1.0000000`, `prefill_fp8` (`m16n8k32 e4m3×e4m3`) `cos = 0.99930–0.99934`, fused mixed-rate SwiGLU MoE `cos = 0.99999993`, `TP=2/4` Col-TP & Row-TP `cos = 1.0000000`.
- **`NVIDIA GB10` (`sm_121`) throughput** *(measured while sharing DRAM with an active background server)*:
  - `GLM-attn [6144×6144]`: **`380.3 GB/s`** (`0.050 ms`, `4.0b` `rows=1`), **`30.42 TFLOPS`** FP8 prefill (`2.0b`).
  - `EXLR8-sq [4096×4096]`: **`286.2 GB/s`** (`0.029 ms`, `4.0b` `rows=1`), **`32.11 TFLOPS`** FP8 prefill (`4.0b`).

### 3.3 100% Cross-Platform Metal == CUDA SHA-256 Bit-Identity (`15/15` Verified)
Both `tfq5-convert` (Apple Silicon Metal) and `tfq5-convert-cuda` (NVIDIA CUDA) emit byte-for-byte identical `pw_v5_tables.bin` (`XXH64 = 0xd94ffc03d8b9c9d8`) and `.tffp5` shards across all 8 rates `1.5–5.0 bpw`, `--quality exact` & `--quality fast`, `--eq none|signs|sinkhorn`, native `--hessian-dir` Block-16 LDLQ, and a 17.3M-param BF16 slice (`SHA-256 = dfa05be3c9456eff...`, `mean SNR = 17.45 dB`, `11.0 s` M5 Max == `10.4 s` GB10).

---

## 4. CLI, Single-Repo Multi-Profile HTTP Range Puller & Ecosystem

### Convert
```bash
# Data-free exact 65,536-state Viterbi (any rate 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5 bpw)
tfq3 Qwen/Qwen2.5-1.5B --format tfq5 --bits 2.5 --eq sinkhorn --quality exact

# Fast mode (deterministic beam-1024 on the exact same 16-bit TFQ5 bitstream)
tfq3 Qwen/Qwen2.5-1.5B --format tfq5 --bits 3 --quality fast

# Optional Hessian-LDLQ calibration (native GPU Block-16 backward LDLQ + h_col Viterbi)
tfq3 Qwen/Qwen2.5-1.5B --format tfq5 --bits 2 --eq sinkhorn --hessian-dir ./hessians
```

### Build & Pull Multi-Profile Single-Repo Checkpoints Over HTTP Range
```bash
# Index multi-tier TFQ5 shards (2.0b, 2.5b, 3.0b, 4.0b) into tfq_profiles.json
tfq3 profile-build --tiers 2.0=./t20,2.5=./t25,3.0=./t30,4.0=./t40 --out ./super-repo

# Pull ONLY the exact HTTP Range bytes for a GiB budget or named profile + TP rank (with XXH64 verification)
tfq3 pull org/model-tfq5 --profile 96g --node 0/2 --out ./rank0
tfq3 pull org/model-tfq5 --profile home --node 1/2 --out ./rank1
```

### PyTorch, Zero-Build MPS, CUDA & vLLM
```python
from tfq3 import load_tfq_into_hf, Tfq5Linear, Tfq5MoE
from integrations.vllm.tfq3_quant import register_tfq3_with_vllm

# Standalone PyTorch / HF (zero-build MPS or CUDA extension, all 8 rates 1.5..5.0 bpw)
model = load_tfq_into_hf("./Qwen2.5-1.5B-TFQ5", device="mps")

# Register TFQ3 + TFQ4 + TFQ5 in vLLM
register_tfq3_with_vllm()
```

### Evaluate & Export Head-to-Head Receipts
```bash
tfq3-eval --checkpoint ./Qwen2.5-1.5B-TFQ5 --compare-exlr8 benchmarks/tfq5_vs_exlr8_qwen25_1p5b.json
```
