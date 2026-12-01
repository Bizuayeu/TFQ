# TFQ — Weyl Golden-Angle 16-Bit Gaussian Trellis

**TFQ** (binary wire format `PWV5` + `TFP5`) is TensorFold's flagship quantization engine, exposed through clean quality tiers (**TFQ Ultra**, **TFQ Pro**, **TFQ Balanced**, **TFQ Compact**, **TFQ Micro**), codec grades (`45` / `40` / `35` / `25` / `20`), and automatic hardware-memory fitting (`512g` / `256g` / `128g` / `24g`).

| Tier | CLI / Pull Aliases | Density | Positioning |
|---|---|---|---|
| **TFQ Ultra** | `ultra` · `45` · `tfq-45` | `4.5` | Studio reference — virtually indistinguishable from FP8/BF16 |
| **TFQ Pro** | `pro` · `40` · `tfq-40` · `high` | `4.0` | Flagship sweet spot — near-lossless with big KV headroom |
| **TFQ Balanced** | `balanced` · `35` · `30` · `home` | `3.5 / 3.0` | Fast daily driver + massive context |
| **TFQ Compact** | `compact` · `25` · `tfq-25` | `2.5` | High-density hero tier (`-17.0%` KL vs EXLR8 on 8B) |
| **TFQ Micro** | `micro` · `20` · `tfq-20` · `tiny` | `2.0` | Maximum compression |
| **Auto-Fit RAM** | `512g` · `256g` · `128g` · `24g` | adaptive | Pulls ONLY the exact HTTP Range bytes that fit your box (`--node R/N` for TP) |

It beats **EXLR8** (E4M3 MCG circular trellis) on **every level**: **uniform & per-128-row-block mixed-width quality per bit** (verified on both `Qwen2.5-1.5B` and frontier 8B `Meta-Llama-3.1-8B-Instruct`), **Apple Silicon Metal decode & prefill speed** (`18/18` wins), **NVIDIA CUDA Tensor Core serving** (direct FP16 `m16n8k16` & Hopper/Blackwell FP8 `m16n8k32` prefill, 0 spills), **half-bit rate granularity (`1.5 / 2.5 / 3.5 / 4.5 / 5.0 bpw`)**, **frontier MoE conversion & fused serving** (Inkling-2, GLM-5.3, FlashNext), **multi-GPU/multi-node Tensor Parallel (`--tp 2/4/8`)**, **single-repo HTTP Range multi-profile pulling (`tfq pull` & `tensorfold pull --tfq`)**, and **standalone PyTorch / MPS / CUDA / vLLM ecosystem**.

---

## 1. The Math Breakthrough: Weyl Golden-Angle Gaussian Trellis

Standard random-hash trellises (and EXLR8's 2-sum MCG hash rounded to OCP E4M3FN) throw $2^K$ pseudorandom darts per trellis step, causing random clumping across outgoing sibling branches.

**TFQ** exploits the **Three-Distance / Weyl Equidistribution Theorem** in a single 3-instruction decode:

```c
// lut_fp16[2048] (4 KiB): exact symmetric conditional-expectation N(0,1) bin-means
// M = 0x61C88647u = round((1 - phi^-1) * 2^32) | 1  (golden angle)
half w = lut_fp16[(state * 0x61C88647u) >> 21];
```

1. **Quasi-Monte Carlo sibling stratification:** For any parent trellis state, its $2^K$ outgoing sibling states $s_0 + j$ map to $u_j = (u_0 + j(1 - \phi^{-1})) \bmod 1$ — maximally spaced around the Gaussian quantile function $\Phi^{-1}(u)$ with zero random clumping — while remaining pseudorandom across different parent states. As a result, TFQ beats **both EXLR8 (`+0.26` to `+0.46 dB`) AND an idealized i.i.d. random 65,536-state Gaussian codebook (`+0.15` to `+0.38 dB`)**.
2. **Exact normal bin-mean LUT (`PWV5`, `16 KiB` file, `XXH64 = 0xd94ffc03d8b9c9d8`):**
   - `lut_fp16[2048]` (`4 KiB`, lives in Metal `constant` cache at zero threadgroup-memory cost, or `4 KiB` SMEM on CUDA).
   - `lut_e4m3[2048]` (`2 KiB`): pre-rounded exact OCP `float8_e4m3fn` companion table enabling **`2×`-TFLOPS Hopper/Blackwell FP8 (`m16n8k32 e4m3×e4m3`) prefill** while keeping full exact `fp16` precision during decode!
3. **Open-start 16-bit shift register (`seed_init = 0x5A5Au`):**
   - Zero circular modulo wrap in GPU decode kernels (`vw(0) = 0x00005A5Au`), single-pass exact 65,536-state Viterbi (32 KiB on-chip TG-SRAM Metal kernels for `r4`/`r5` & compressed-SMEM CUDA kernels, `+0.03` to `+0.16 dB` higher SNR than circular wrap), and seamless compatibility between `--quality exact` (65,536-state Viterbi) and `--quality fast` (deterministic beam-1024).
4. **Unified integer & half-bit ladder (`rate_x2 in {3..10}` -> `1.5..5.0 bpw`) + Per-128-Row-Block Mixed Widths (`FLAG_PER_ROWBLK_RATE`):**
   - Alternating `(k_even, k_odd)` single-weight steps (`k_even = rate_x2 / 2`, `k_odd = (rate_x2 + 1) / 2`) pack into `16 * rate_x2` bytes (`4 * rate_x2` `uint32_t` words) per independent `16×16` tile:
     - `1.5b` (`48B`), `2.0b` (`64B`), `2.5b` (`80B`), `3.0b` (`96B`), `3.5b` (`112B`), `4.0b` (`128B`), `4.5b` (`144B`), `5.0b` (`160B`).
   - All 8 rates fit inside one single `uint64_t` bit register per warp/simdgroup lane with compile-time constant shifts.
   - **`FLAG_PER_ROWBLK_RATE` (`flags & 8`):** Allows each 128-row output block within a single tensor to use its own `rate_x2 in {3..10}` via an inline `rowblk_rate_x2[num_br]` + `rowblk_word_off[num_br + 1]` table (`0.0005 bpw` overhead). Because each Metal threadgroup / CUDA CTA owns a single `br`, there is **zero warp divergence** inside any kernel and **100% stateless `Col-TP` & `Row-TP` sharding** (`--tp 2/4/8`).
   - **Hessian-KL `0.5`-Step Knapsack (`tools/tfq5_knapsack.py`) + 2-Step Coordinate-Descent Scale & Exact Hessian `su` Polish (`--polish --polish-su`):** Solves exact lower-convex-hull marginal-utility allocation at per-tensor, per-expert, or per-128-row-block granularity (`--target-bpw` / `--target-gib` / `--mixed-rowblk` / `--rate-plan`) and refines `S_blk`, `sv`, and `su` in exact `fp16` with strict Hessian monotonicity guards at **zero runtime decode cost**.
5. **Direct `m16n8k16` MMA-native tile placement & stateless `128×128` super-blocks:**
   - Stream index `p = 8*l + j` maps to `out_r = (l >> 2) + 8*(j >> 2)`, `in_c = 2*(l & 3) + (j & 1) + 8*((j >> 1) & 1)` — landing directly in NVIDIA `mma.sync.aligned.m16n8k16` B-fragment registers with **zero shared-memory weight staging**.
   - Matrix reconstruction: $W = \operatorname{diag}(s_v)\, H_{128}\, (S_{\text{blk}} \odot Q_{\text{trellis}})\, H_{128}^T\, \operatorname{diag}(s_u)$ where `su[C]` and `sv[R]` fuse into input/output `FWHT-128` at zero extra passes, and `128×128` super-blocks (`br`-major, `tc8`-major tiles) enable 100% stateless `Col-TP` & `Row-TP` sharding (`--tp 2/4/8`).

---

## 2. Controlled Head-to-Head Quality Receipts `[MEASURED]`

Across **all 34 dense head-to-head runs** (`Meta-Llama-3.1-8B-Instruct` + `Qwen2.5-1.5B`), TFQ achieves a **100% win rate on exact `fp64` full-vocabulary KL divergence (`-3.6%` to `-19.0%`)** and a **100% win rate on Hessian proxy error (`-5.6%` to `-15.4%`)** vs EXLR8 under strictly identical calibration, equilibration, LDLQ, scale-polish, and K-FAC knapsack budgets.

### 2.0 Frontier 618B / 384-Expert MoE — `Inkling-2-Small` **TFQ Compact** (`2.5429 bpw`, `190 GiB` Packaged)
All 48 MoE layers (NVFP4 `L00–L39` + MXFP8 `L40–L47`, 384 routed experts + shared expert per layer) quantized sequentially end-to-end on `Apple M5 Ultra` with per-expert Hessian Block-16 LDLQ-H (`543k` multi-domain calibration tokens), `--polish --polish-su` exact Hessian `S_blk`/`sv`/`su` refinement, Jensen-normalized global fractional bit allocation, and fused `gate+up` 288-tile TG-SRAM Viterbi (`186.608 GB` MoE = `2.5429 bpw` + `13.966 GB` non-MoE + `3.2 GiB` MTP = **`190 GiB`** standalone packaged checkpoint).

Evaluated on **100 strictly disjoint held-out sequences (`97,815` tokens; `49,211` model-text tokens; `91` stop positions)** using exact full-vocab (`200,058`-vocab) `fp64` KL against unquantized `Inkling-2-Small` source logits:

| Held-Out Metric (`200,058`-vocab exact `fp64`) | Data-Free TFQ Compact (`2.536 bpw`) | **Calibrated TFQ Compact (`2.5429 bpw`)** | **Improvement** |
| :--- | ---: | ---: | ---: |
| **KL, model text (overall, `n=49,211`)** | `0.024670` | **`0.004314`** | **`5.72×` lower (-82.5%)** |
| **KL, chat (`n=17,516`)** | `0.036802` | **`0.008298`** | **`4.44×` lower (-77.5%)** |
| **KL, tool calls (`n=5,495`)** | `0.007375` | **`0.002220`** | **`3.32×` lower (-69.9%)** |
| **KL, code thinking (`n=9,639`)** | `0.029266` | **`0.003269`** | **`8.95×` lower (-88.8%)** |
| **KL, math thinking (`n=16,561`)** | `0.014903` | **`0.001402`** | **`10.63×` lower (-90.6%)** |
| **Top-1 agreement (model text)** | `94.928%` | **`97.986%`** | **`+3.058 pp` (-60.3% errors)** |
| **Stop flips / confident flips (`91` pos)** | `9 / 6` (`9.9% / 6.6%`) | **`2 / 0` (`2.2% / 0.0%`)** | **Zero confident stop flips** |
| **KL, all tokens (`n=97,715`)** | `0.053753` | **`0.018895`** | **`2.84×` lower (-64.8%)** |

Standalone packaged smoke verification (`13.7 s` across all 48 layers, zero source dependency): Prompt 0 top-1 `" Paris"` logit `28.829` (Source `29.022`); Prompt 1 top-1 `" n"` logit `29.441` (Source `29.494`).

### 2.1 Frontier 8B — Full 224-Linear `NousResearch/Meta-Llama-3.1-8B-Instruct` (`6.97B` Weights)
All 224 linear projections across all 32 layers quantized on the identical pipeline (`64×512` WikiText-2 train Hessians, `32×512` calibration-only K-FAC output gradient variance, 4-step exact `fp16` Sinkhorn `su/sv`, `128×128` Hadamard, shared damped Block-16 LDLQ Cholesky, exact 65,536-state Viterbi, identical 2-step exact `fp16` CD scale polish, identical lower-convex-hull K-FAC knapsack at exact `2.500 bpw`), evaluated on `16×1024 = 16,384` WikiText-2 test tokens with exact `128,256`-vocab `fp64` KL. Raw JSON receipt: [`benchmarks/tfq5_vs_exlr8_llama31_8b.json`](../benchmarks/tfq5_vs_exlr8_llama31_8b.json).

| Bit Budget | Method (+ 2-step CD polish) | WikiText-2 PPL | ΔPPL vs BF16 | vs EXLR8 ΔPPL | Exact 128k-Vocab fp64 KL | **vs EXLR8 KL** | Top-1 | Mean Proxy Err |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `16.000 bpw` | **BF16 Gold** | `7.4858` | `0.0000` | — | `0.000000` | — | `100.00%` | `0.000000` |
| `2.000 bpw` | EXLR8 `2.0b` | `10.4397` | `+2.9539` | baseline | `0.343426` | baseline | `76.18%` | `0.015462` |
| **`2.000 bpw`** | **TFQ Micro (`2.0`)** | **`10.3456`** | **`+2.8598`** | **`-3.19%`** | **`0.328769`** | **`-4.27%`** | **`77.30%` (`+1.12 pp`)** | **`0.014475` (`-6.38%`)** |
| `2.500 bpw` | EXLR8 `{2, 3}` K-FAC mixed (`50% / 50%`) | `8.6240` | `+1.1382` | baseline | `0.147660` | baseline | `84.55%` | `0.007801` |
| **`2.500 bpw`** | **TFQ Compact (`{2.0, 2.5, 3.0}` mixed)** | **`8.5267`** | **`+1.0409`** | **`-8.54%`** | **`0.122527`** | **`-17.02%`** | **`85.53%` (`+0.98 pp`)** | **`0.006605` (`-15.34%`)** |
| `3.000 bpw` | EXLR8 `3.0b` | `7.9781` | `+0.4923` | baseline | `0.067724` | baseline | `89.34%` | `0.003795` |
| **`3.000 bpw`** | **TFQ (`3.0`)** | `7.9883` | `+0.5025` | `+0.01` tie | **`0.062180`** | **`-8.19%`** | **`89.46%` (`+0.12 pp`)** | **`0.003583` (`-5.58%`)** |

> **Why half-step `0.5` mixed allocation crushes EXLR8 at `2.500 bpw`:** On `Meta-Llama-3.1-8B-Instruct`, the K-FAC knapsack places **`58.78%` of all weights (`6,020` of `10,752` row-blocks)** into TFQ's native `2.5` tier (`20.61%` at `2.0`, `58.78%` at `2.5`, `20.61%` at `3.0`). Because EXLR8 can only represent integer `{2, 3}`, it is forced into a coarse `50% / 50%` split that incurs **`+20.5%` higher full-vocab KL** (`0.1477` vs `0.1225`). *(Unpolished standard runs show the exact same `-17.02%` KL / `-8.61%` ΔPPL win: `8.5288` vs `8.6270`, KL `0.1233` vs `0.1486`.)*

### 2.2 Mixed-Width `2.500 bpw` Head-to-Head — Full 196-Linear `Qwen/Qwen2.5-1.5B`
Same strictly controlled K-FAC Fisher knapsack & 2-step exact `fp16` CD scale polish (`BF16 Gold PPL = 9.3454`, `16×1024 = 16,384` WikiText-2 test tokens). Raw JSON receipt: [`benchmarks/tfq5_vs_exlr8_qwen25_1p5b_mixed25.json`](../benchmarks/tfq5_vs_exlr8_qwen25_1p5b_mixed25.json).

| Bit Budget | Method (+ 2-step CD polish) | WikiText-2 PPL | ΔPPL vs BF16 | vs EXLR8 `{2,3}` ΔPPL | Full-Vocab fp64 KL | **vs EXLR8 `{2,3}` KL** | Top-1 | Mean Proxy Err |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `16.000 bpw` | **BF16 Gold** | `9.3454` | `0.0000` | — | `0.000000` | — | `100.00%` | `0.000000` |
| `2.500 bpw` | EXLR8 `{2, 3}` K-FAC mixed | `10.7622` | `+1.4168` | baseline | `0.181425` | baseline | `80.86%` | `0.009003` |
| `2.500 bpw` | EXLR8 `{2, 3, 4}` K-FAC mixed | `10.7386` | `+1.3932` | `-1.66%` | `0.182670` | `+0.69%` | `80.47%` | `0.008503` |
| **`2.500 bpw`** | **TFQ `2.50` UNIFORM (zero mixing!)** | **`10.5424`** | **`+1.1970`** | **`-15.51%`** | **`0.170527`** | **`-6.01%`** | **`81.24%`** | **`0.008492`** |
| **`2.500 bpw`** | **TFQ Compact (`{2.0, 2.5, 3.0}` mixed)** | **`10.3799`** | **`+1.0345`** | **`-26.98%`** | **`0.148003`** | **`-18.42%`** | **`82.21%` (`+1.35 pp`)** | **`0.007858`** |
| **`2.500 bpw`** | **TFQ Compact (`{2.0, 2.5, 3.0, 4.0}` mixed)** | **`10.3847`** | **`+1.0393`** | **`-26.65%`** | **`0.149247`** | **`-17.74%`** | **`82.30%` (`+1.44 pp`)** | **`0.007378`** |

- Even **uniform `TFQ 2.50`** (zero mixing, uniform kernel path) beats **both** EXLR8 `{2, 3}` and EXLR8 `{2, 3, 4}` K-FAC mixed manifests (`-14.1%` to `-15.5%` ΔPPL, `-6.0%` to `-6.6%` KL).
- Adding TFQ's native per-128-row-block mixing (`{2.0, 2.5, 3.0}`) cuts **ΔPPL `-26.98%` vs EXLR8 `{2, 3}` (`-25.75%` vs `{2, 3, 4}`)** and **full-vocab KL `-18.42%` (`-18.98%` vs `{2, 3, 4}`)**.

### 2.3 Uniform Integer & Half-Step Ladder — Full 196-Layer `Qwen/Qwen2.5-1.5B`
All 196 transformer linear layers quantized on the exact same pipeline (symmetric 4-step Sinkhorn `su/sv`, `128×128` block Hadamard, exact Block-16 backward Hessian-LDLQ calibrated on `64×512` WikiText-2 train, `h_col`-weighted 65,536-state Viterbi, evaluated on `16×1024 = 16,384` WikiText-2 test tokens). Raw JSON receipt: [`benchmarks/tfq5_vs_exlr8_qwen25_1p5b.json`](../benchmarks/tfq5_vs_exlr8_qwen25_1p5b.json).

| Bit Rate | Format | WikiText-2 PPL | ΔPPL vs BF16 | vs EXLR8 ΔPPL | Full-Vocab fp64 KL | vs EXLR8 KL | Top-1 | Mean Proxy Err | Encode Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `16.0 bpw` | **BF16 Gold** | `9.3454` | `0.0000` | — | `0.000000` | — | `100.00%` | `0.000000` | — |
| `2.0 bpw` | EXLR8 Exact | `12.7386` | `+3.3932` | baseline | `0.373444` | baseline | `73.00%` | `0.018296` | `1078.9 s` |
| **`2.0 bpw`** | **TFQ** | **`12.3326`** | **`+2.9871`** | **`-12.0%`** | **`0.352175`** | **`-5.7%`** | **`73.92%`** | **`0.017127` (`-6.4%`)** | **`1010.2 s`** |
| **`2.5 bpw`** | **TFQ** | **`10.5016`** | **`+1.1561`** | *EXLR8 N/A (`-65.9%` vs 2b)* | **`0.167508`** | *`-55.1%` vs 2b* | **`81.43%`** | **`0.008531`** | **`739.0 s`** |
| `3.0 bpw` | EXLR8 Exact | `9.9101` | `+0.5646` | baseline | `0.084705` | baseline | `86.44%` | `0.004488` | `706.7 s` |
| **`3.0 bpw`** | **TFQ** | **`9.8587`** | **`+0.5132`** | **`-9.1%`** | **`0.079882`** | **`-5.7%`** | **`86.69%`** | **`0.004238` (`-5.6%`)** | **`615.6 s`** |
| `4.0 bpw` | EXLR8 Exact | `9.5154` | `+0.1700` | baseline | `0.023208` | baseline | `92.89%` | `0.001181` | `581.1 s` |
| **`4.0 bpw`** | **TFQ** | **`9.4490`** | **`+0.1035`** | **`-39.1%`** | **`0.020836`** | **`-10.2%`** | **`93.07%`** | **`0.001060` (`-10.2%`)** | **`536.6 s`** |

### 2.4 Synthetic $\mathcal{N}(0,1)$ Rate-Distortion (1,048,576 Weights, Exact 65,536-State Viterbi)
| Bit Rate | EXLR8 (E4M3 MCG) | **TFQ (`0x61C88647` 4 KiB LUT)** | Gain vs EXLR8 | MSE Reduction |
|---:|---:|---:|---:|---:|
| `1.5 bpw` | *N/A* | **`8.568 dB`** | — | — |
| `2.0 bpw` | `11.328 dB` | **`11.597 dB`** | **`+0.270 dB`** | **`-6.0%`** |
| `2.5 bpw` | *N/A* | **`14.514 dB`** | — | — |
| `3.0 bpw` | `17.233 dB` | **`17.493 dB`** | **`+0.259 dB`** | **`-5.8%`** |
| `3.5 bpw` | *N/A* | **`20.390 dB`** | — | — |
| `4.0 bpw` | `23.006 dB` | **`23.461 dB`** | **`+0.456 dB`** | **`-10.0%`** |
| `5.0 bpw` | *N/A* | **`29.458 dB`** | — | — |

---

## 3. Controlled GPU Speed, Frontier MoE & Live End-to-End Serving Receipts `[MEASURED]`

### 3.1 Apple Silicon Metal Head-to-Head: TFQ vs EXLR8 (`Apple M5 Max`, `NAX=true`)
Same GPU, same harness (`zig build -Doptimize=ReleaseSafe test-tfq5-metal`, TensorFold PR [`#5632`](https://github.com/ashhart/TensorFold/pull/5632)), identical shapes and bit widths (`18/18` wins across decode and prefill; all 8 uniform TFQ rates `1.5–5.0 bpw` + `FLAG_PER_ROWBLK_RATE` mixed-width + fused MoE verified `cos = 1.0000000` vs `fp64` reference):

| Shape | Rate | Decode (`M=1`) TFQ | Decode (`M=1`) EXLR8 | **Decode Speedup** | Prefill (`M=128`) TFQ | Prefill (`M=128`) EXLR8 | **Prefill Speedup** |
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
- **Zero register spills** (`0 bytes spill`) across all TFQ CUDA kernels (`sm_80, sm_86, sm_89, sm_120, sm_121`).
- **Exact `fp64` parity across all 8 uniform rates (`1.5–5.0 bpw`), `FLAG_PER_ROWBLK_RATE` mixed-width, `TP=2/4`, and fused MoE (`tfq5-contract`, TensorFold PR [`#5636`](https://github.com/ashhart/TensorFold/pull/5636))**:
  - Uniform & mixed-rowblk `mv1` / `mma_sk` / `prefill_fp16`: `cos = 1.0000000`
  - Hopper/Blackwell FP8 `m16n8k32 e4m3×e4m3` prefill (`uniform` & `mixed-rowblk`): `cos = 0.99907–0.99934`
  - Fused CUDA TFQ MoE (`glm_clamp`, `swiglu`, `inkling2_softcap`, `EP-in-TP=2/4`): `cos = 1.0000000`
  - `Col-TP` & `Row-TP` (`TP=2/4`): `cos = 1.0000000`
- **`NVIDIA GB10` (`sm_121`) throughput** *(measured while sharing DRAM with an active background server)*:
  - `GLM-attn [6144×6144]`: **`380.3 GB/s`** (`0.050 ms`, `4.0b` `rows=1`), **`30.42 TFLOPS`** FP8 prefill (`2.0b`).
  - `EXLR8-sq [4096×4096]`: **`286.2 GB/s`** (`0.029 ms`, `4.0b` `rows=1`), **`32.11 TFLOPS`** FP8 prefill (`4.0b`).

### 3.3 Live End-to-End TensorFold Serving & Native `tensorfold pull --tfq5` (PRs [`#5632`](https://github.com/ashhart/TensorFold/pull/5632) & [`#5636`](https://github.com/ashhart/TensorFold/pull/5636))
- **Live `Meta-Llama-3.1-8B-Instruct` (`2.500 bpw` mixed-rowblk, `121/224` mixed tensors, `2.037 GiB` linears / `4.0 GiB` total w/ BF16 embed+head, `mean SNR = 15.39 dB`, `XXH64` verified):**
  - Live TensorFold `tf-llama-run` greedy decode on `Apple M5 Max`: **`50.3 tok/s`** (`20.467 ms/step` wall / `20.006 ms/step` GPU, `0.153 ms` encode, 27-token prompt in `128 ms`), generating coherent technical English.
- **Live `Qwen2.5-1.5B` (`4.0 bpw` mixed-rowblk, `61/196` mixed tensors):**
  - Logit cosine vs PyTorch BF16 Gold **`0.991346`** (exact top-3 token match), **`160.7 tok/s` wall / `172.8 tok/s` GPU** (`tf-llama-run`); live `tensorfold serve` HTTP OpenAI chat API (`3.0 bpw` + copy drafting) at **`207.2 tok/s`**.
- **Full-circle HTTP Range Pull -> Serve:** `tfq3 profile-build` -> `tensorfold pull --tfq5 {mixed, 1.02g, mixed --node 0/2, mixed --node 1/2}` -> `XXH64` verified (`258.9 MB / 258.8 MB` TP=2 shards) -> `tensorfold serve`.

### 3.4 Frontier MoE Conversion & 100% Metal == CUDA SHA-256 Bit-Identity (`20/20` Verified)
- Both `tfq5-convert` / `tfq5-moe-convert` (Apple Silicon Metal) and `tfq5-convert-cuda` / `tfq5-moe-convert-cuda` (NVIDIA CUDA) emit **byte-for-byte identical** `pw_v5_tables.bin` (`XXH64 = 0xd94ffc03d8b9c9d8`) and `.tffp5` shards across **all `20/20` verification cases**: all 8 uniform rates `1.5–5.0 bpw`, `FLAG_PER_ROWBLK_RATE` mixed-width tensors, 2-step scale polish, `--quality exact` & `--quality fast`, `--eq none|signs|sinkhorn`, native `--hessian-dir` Block-16 LDLQ, and a real **127.4M-weight `Inkling-2-Mini` `L00` NVFP4 16-expert MoE shard** (`SHA-256 = 9ae5d5a1c1c5b625d4c283f54ad25eb7560ef44c70a1d9efd2327dd3b82c78e8`).
- **Live Full 128-Expert Frontier MoE Layers on `NVIDIA GB10` (`Inkling-2-Mini`, `heat43525`, `--quality fast`, `H=2304, I=1152`, `1.02B` params/layer):**
  - `L00` (NVFP4 source): **`308.84 MiB`** (`2.520` payload / `2.541` total bpw), `332.7 s`, per-tier SNRs `2.0b: 11.42 dB · 2.5b: 14.25 dB · 3.0b: 17.34 dB · 3.5b: 20.08 dB · 4.0b: 23.24 dB`.
  - `L20` (MXFP8 source): **`308.84 MiB`** (`2.520` payload / `2.541` total bpw), `329.9 s`, per-tier SNRs `2.0b: 11.42 dB · 2.5b: 14.25 dB · 3.0b: 17.34 dB · 3.5b: 20.08 dB · 4.0b: 23.25 dB`.

---

## 4. CLI, Knapsack Mixed-Width, MoE, HTTP Range Puller & Ecosystem

### Convert (Uniform, Per-128-Row-Block Mixed-Width & Frontier MoE)
```bash
# Uniform exact 65,536-state Viterbi (by tier or explicit density 1.5..5.0)
tfq Qwen/Qwen2.5-1.5B --tier compact --eq sinkhorn --quality exact

# Per-128-row-block 0.5-step mixed-width knapsack + 2-step scale polish (FLAG_PER_ROWBLK_RATE)
tfq meta-llama/Llama-3.1-8B-Instruct --tier compact --mixed-rowblk --hessian-dir ./H --polish

# Data-free target GiB mixed-rowblk conversion (fits exact VRAM/RAM budget)
tfq meta-llama/Llama-3.1-8B-Instruct --target-gib 4.0 --mixed-rowblk --quality fast

# Standalone 0.5-step Hessian-KL knapsack planner -> rate_plan.json
tfq knapsack --model ./Llama-3.1-8B --target-bpw 2.5 --mixed-rowblk --hessian-dir ./H --out ./rate_plan.json

# Frontier MoE converter (data-free or sequential per-expert Hessian LDLQ-H + scale/su polish)
tfq /path/to/Inkling-2-Mini --family inkling2 --moe-mode heat43525 --quality fast
tfq /path/to/Inkling-2-Small --family inkling2 --rate-plan ./plan.json --hessian-dir ./H --polish --polish-su --threads 32
```

### Build & Pull Multi-Profile Single-Repo Checkpoints Over HTTP Range
```bash
# Index multi-tier TFQ shards (2.0, 2.5, 3.0, 4.0) into tfq_profiles.json
tfq profile-build --tiers 2.0=./t20,2.5=./t25,3.0=./t30,4.0=./t40 --out ./super-repo

# Pull ONLY the exact HTTP Range bytes for a tier, GiB budget, or TP rank (with XXH64 verification)
tfq pull org/model-tfq --tier 96g --node 0/2 --out ./rank0
tensorfold pull org/model-tfq --tfq 96g --node 1/2 --out ./rank1
```

### PyTorch, Zero-Build MPS, CUDA & vLLM
```python
from tfq3 import load_tfq_into_hf, Tfq5Linear, Tfq5MoE
from integrations.vllm.tfq3_quant import register_tfq3_with_vllm

# Standalone PyTorch / HF (zero-build MPS or CUDA extension, uniform & FLAG_PER_ROWBLK_RATE mixed)
model = load_tfq_into_hf("./Llama-3.1-8B-TFQ", device="mps")

# Register TFQ (and legacy TFQ3/TFQ4) in vLLM
register_tfq3_with_vllm()
```

### Evaluate & Export Head-to-Head Receipts
```bash
tfq3-eval --checkpoint ./Llama-3.1-8B-TFQ --compare-exlr8 benchmarks/tfq5_vs_exlr8_llama31_8b.json
```
