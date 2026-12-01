# Amazon Ergo (`ErgoForCausalLM`) — TFQ & TensorFold Serving Spec

Complete, code-verified specification for converting and serving **`Amazon-FMR/Ergo`** (`1.1T` total / `55B` active MoE, `1M` context, `262,144` vocab) and its companion **`Amazon-FMR/Ergo-dspark`** speculative draft model (`DSpark`, `6.03 GiB`) in **TFQ Balanced (`3.007 bpw`, `~426 GiB`)** on a single 512 GB Apple Silicon Mac Studio (Metal) or multi-GPU NVIDIA CUDA node.

All forward-pass equations, tensor shapes, transposes, dtypes, and constants below are verified directly against the official `Amazon-FMR/Ergo` / `Amazon-FMR/Ergo-bf16` / `Amazon-FMR/Ergo-dspark` Safetensors headers and the Day-0 vLLM reference implementation (`vllm-project/vllm#71117`).

---

## 1. Checkpoint Architecture & Memory Budget (`Ergo-TFQ-Balanced`)

| Property | Value |
| :--- | :--- |
| `model_type` / `architectures` | `"ergo"` / `["ErgoForCausalLM"]` |
| `num_hidden_layers` | `64` (`L00` dense ReLU² FFN, `L01..L63` MoE) |
| `hidden_size` | `8192` |
| `vocab_size` | `262144` (`bos=2`, `eos=[1, 248]`, `pad=0`) |
| `max_position_embeddings` | `1048576` (`1M` tokens) |
| Attention geometry | GQA `64` Q heads / `8` KV heads, `head_dim = 128`, `wqkv [10240, 8192]`, `wo [8192, 8192]`, per-head `q_norm` / `k_norm` |
| Local vs. Global attention | `is_local(l) = ((l + 1) % 4 != 0)`: **48 local layers** (`512`-token sliding window + interleaved FP32 RoPE `theta=1e6`), **16 global layers** (`3, 7, 11, ..., 63`: full causal + **NoPE**) |
| `rms_norm_eps` | **`1e-12`** *(critical — not `1e-5`/`1e-6`)* |
| `L00` Dense FFN | Non-gated ReLU²: `up [32768, 8192]`, `down [8192, 32768]` (BF16) |
| `L01..L63` Routed MoE (`63` layers) | `256` non-gated ReLU² experts (`top_k = 8`), `moe_intermediate_size = 4096`, `routed_scaling_factor = 2.8284271247461903` ($2\sqrt{2}$), sigmoid + DeepSeek `router_bias`, per-expert output RMSNorm |
| `L01..L63` Shared Expert | Non-gated ReLU² (`shared_intermediate_size = 8192`) + `shared_expert_output_norm.scale` (BF16) |
| Source MXFP4 (`4.25 bpw`) | `583.1 GiB` (`535.5 GiB` routed MoE + `~47.6 GiB` BF16/F32 non-MoE) — exceeds 512 GB unified memory |
| **TFQ Balanced (`3.007 bpw`)** | **`~426.9 GiB`** (`378.7 GiB` zero-copy `moe_L01..L63.tffp5` + `~48.2 GiB` untouched BF16/F32 non-MoE) — **fits a single 512 GB Apple Silicon Mac with `~85 GiB` headroom** |
| **KV Cache Footprint (BF16)** | Only `16` global layers grow with context (`16 × 2 × 8 × 128 × 2 B = 64 KiB/tok`) + `48` fixed 512-tok ring buffers (`~48 MiB`): **`16 GiB` at `256K` context**, **`64 GiB` at `1M` context** |
| **DSpark Draft (`Ergo-dspark`)** | `6.03 GiB` BF16 (`5` layers, `block_size = 8`, `target_layer_ids = [1, 16, 31, 46, 61]`, Markov rank `256` confidence head) |

---

## 2. Exact MXFP4 & TFQ Shard Layout

### Source MXFP4 Unpacking (`src/converters/tfq/tfq5_moe_common.hpp`, `MoeArch::ERGO`)
Verified against `Amazon-FMR/Ergo-bf16` (`up_proj` SNR `+17.12 dB`, `down_proj` SNR `+17.95 dB` for `lo_first` vs `-2.87 / -3.45 dB` for `hi_first`):
- `layers.{l}.feed_forward.up_proj`: `U8 [256, 4096, 4096]` (`[E, out_I, in_H/2]`), `up_proj_scale`: `U8 [256, 4096, 256]` (`[E, out_I, in_H/32]`)
- `layers.{l}.feed_forward.down_proj`: `U8 [256, 8192, 2048]` (`[E, out_H, in_I/2]`), `down_proj_scale`: `U8 [256, 8192, 128]` (`[E, out_H, in_I/32]`)
- **Nibble order:** low nibble = even column (`c & 1 == 0`), high nibble = odd column (`c & 1 == 1`). Standard OCP FP4 E2M1 LUT (`{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`) multiplied by E8M0 scale (`2^(s - 127)` for `s > 0`, `2^-127` for `s == 0`) per 32 columns.
- *(Note: `Amazon-FMR/Ergo-bf16` stores `up_proj [E, 8192, 4096]` and `down_proj [E, 4096, 8192]` transposed `[E, in, out]`, whereas MXFP4 stores `[E, out, in/2]`.)*

### TFQ Output Checkpoint Layout (`Ergo-TFQ-Balanced`)
- `pw_v5_tables.bin` (`16 KiB`, `XXH64 = 0xd94ffc03d8b9c9d8`)
- `moe_L01.tffp5` .. `moe_L63.tffp5` (`63` shards, `~6.01 GiB` each):
  - **2 projections per expert (NO `gate` tensor):** `e000.up` (`[4096, 8192]`), `e000.down` (`[8192, 4096]`), ..., `e255.up`, `e255.down` (`512` tensors/shard, `rate_x2 = 6` = `3.0 bpw`, `FLAG_HAS_SU | FLAG_HAS_SV`, Sinkhorn + 2-step scale polish; measured `20.92 dB` SNR on `L01`).
- `nonmoe-00001-of-000XX.safetensors` + `model.safetensors.index.json`:
  - All untouched non-MoE tensors (`tok_embeddings.weight` F32, `output.weight` BF16, `norm.weight` F32, `L00` dense FFN, all `64` attention blocks, all `63` `shared_up_proj`/`shared_down_proj`/`shared_expert_output_norm.scale`, `gate_kernel`, `router_bias`, `expert_output_norm.scale`, and all sandwich/residual norms & scales).
- `config.json`, `generation_config.json`, `chat_template.jinja`, tokenizer files, `LICENSE.md`.

---

## 3. Exact Forward Pass Equations (Zero Guesswork)

> **CRITICAL DTYPE & TRANSPOSE INVARIANTS:**
> 1. **Residual stream stays `FP32`** from `tok_embeddings` (`F32`) through all 64 layers; rounded to `BF16` only when producing projection inputs (`attention_input`, `ffn_input`, final `hidden_states`).
> 2. **Checkpoint transposes (`[in, out]` instead of `[out, in]`):**
>    - `layers.{l}.feed_forward.shared_up_proj`: `BF16 [8192, 8192]` — **TRANSPOSE on load!**
>    - `layers.{l}.feed_forward.shared_down_proj`: `BF16 [8192, 8192]` — **TRANSPOSE on load!**
>    - `layers.{l}.feed_forward.gate_kernel`: `BF16 [8192, 256]` — **TRANSPOSE on load** to `[256, 8192]`!
> 3. **All other 2D linears** (`wqkv`, `wo`, `L00` `up`/`down`, `output.weight`) and TFQ routed experts (`e{eee}.up`, `e{eee}.down`) are standard `[out, in]`.

### 3.1 Entry & Layer Loop
```text
residual = tok_embeddings[token_id]                                // F32 [T, 8192]
h = bf16(rms_norm_f32(residual, layers[0].attention_norm.weight, 1e-12))

for l in 0 .. 63:
    if l in dspark_target_layers (1, 16, 31, 46, 61):
        save aux_hidden_states[l] = bf16(residual)                 // pre-layer l residual (= output of l-1)

    // 1. Attention
    attn_out = ErgoAttention(l, positions, h)                      // BF16 [T, 8192]
    residual, ffn_in = residual_norm(
        branch = attn_out,
        residual = residual,
        post_w = layers[l].post_attention_norm.weight,
        scale  = layers[l].post_attention_residual.scale,
        next_w = layers[l].ffn_norm.weight,
        eps    = 1e-12,
        shared = None
    )

    // 2. Feed-Forward
    if l == 0:
        ffn_out = down(bf16(relu(f32(up(ffn_in)))^2))
        shared  = None
    else:
        ffn_out, shared = ErgoMoE(l, ffn_in)

    next_w = layers[l + 1].attention_norm.weight if l < 63 else norm.weight
    residual, h = residual_norm(
        branch = ffn_out,
        residual = residual,
        post_w = layers[l].post_ffn_norm.weight,
        scale  = layers[l].post_ffn_residual.scale,
        next_w = next_w,
        eps    = 1e-12,
        shared = shared,
        shared_scale = layers[l].feed_forward.shared_expert_output_norm.scale
    )

logits = gemm_bf16_acc_f32(h, output.weight^T)                     // F32 [T, 262144]
```

### 3.2 Attention (`ErgoAttention`)
- `qkv = h @ wqkv^T` (`[T, 10240]`), split into `q [T, 64, 128]`, `k [T, 8, 128]`, `v [T, 8, 128]`.
- Per-head RMSNorm in FP32 (`eps = 1e-12`), rounded to BF16:
  `q = bf16(rms_norm_f32(q, q_norm.weight, 1e-12))`, `k = bf16(rms_norm_f32(k, k_norm.weight, 1e-12))`.
- If `is_local(l)` (`(l + 1) % 4 != 0`):
  - Apply **interleaved-pair FP32 RoPE** (`is_neox_style = false`, `theta = 1_000_000.0`) on adjacent pairs `(2i, 2i + 1)`, then round back to BF16.
  - GQA attention with **causal sliding window = `512`** (including current token) and scale `1 / sqrt(128)`.
- If global (`(l + 1) % 4 == 0`, layers `3, 7, ..., 63`):
  - **NoPE** (skip RoPE).
  - Full causal GQA attention with scale `(1 / sqrt(128)) * (global_attention_scale ?? 1.0)`.
- Output projection: `attn_out = ctx @ wo^T`.

### 3.3 Fused Sublayer Boundary (`residual_norm`)
Precompute per-channel coefficients from `scale` (`F32 [8192]`) at model load:
$$\alpha = \sigma(s), \qquad \beta = \begin{cases} \sqrt{1 - \alpha^2} & s < 1 \\ \alpha\sqrt{2 e^{-s} + e^{-2s}} & s \ge 1 \end{cases}$$
Per token `t` in FP32:
1. If `shared` is provided:
   - `s_norm = bf16(rms_norm_f32(shared, shared_scale, 1e-12))`
   - `branch = bf16(f32(branch) + f32(s_norm))`
2. `branch_norm = rms_norm_f32(branch, post_w, 1e-12)`
3. `residual_out = alpha * branch_norm + beta * residual` *(kept in FP32)*
4. `next_input = bf16(rms_norm_f32(residual_out, next_w, 1e-12))`

### 3.4 MoE Routing, Non-Gated ReLU² Experts & Per-Expert Output RMSNorm (`ErgoMoE`)
1. **Router:**
   - `logits = gemm_bf16_acc_f32(x, gate_kernel_T^T)` (`F32 [T, 256]`)
   - `probs = sigmoid(logits)`
   - `sel_scores = probs + router_bias` (`F32 [256]`)
   - `top_ids = argtopk(sel_scores, k = 8)`
   - `w_k = (probs[top_ids[k]] / sum_{j=0..7} probs[top_ids[j]]) * 2.8284271247461903`
2. **Routed Experts (TFQ `e{eee}.up` + `e{eee}.down`):**
   - `u = tfq5_gemv(x, e.up)` (`[4096]`)
   - `a = bf16(relu(f32(u))^2)`
   - `y = tfq5_gemv(a, e.down)` (`[8192]`)
   - **Per-expert output RMSNorm before weighted sum:**
     `y_norm = bf16(rms_norm_f32(y, expert_output_norm.scale[e], 1e-12))`
   - `routed = bf16(sum_{k=0..7} w_k * f32(y_norm_k))`
3. **Shared Expert (BF16, transposed on load):**
   - `su = x @ shared_up_proj_T^T` (`[8192]`)
   - `sa = bf16(relu(f32(su))^2)`
   - `shared = sa @ shared_down_proj_T^T` (`[8192]`) — normed & added inside `residual_norm`.

---

## 4. TensorFold Implementation Checklist (`zig/src/families/ergo/`)

1. **Core TFQ 2-Projection MoE Support (`zig/src/core/tfq5_metal_store.zig`, `tfq5_mixed.zig`, `tfq5_metal.zig`, `tfq5_metal.metal`, `tfq5_cuda.cuh`):**
   - Add `buildMoeMetasUpDown` + `loadMoeLayerUpDownZeroCopy` for shards without `e{eee}.gate` (validates `e{eee}.up` and `e{eee}.down` only, zero-copy `mmap` + `bufferNoCopy`).
   - Add `act_mode = relu2` (`max(x, 0)^2` on single `up` output, no `gate` read) to TFQ MoE decode & prefill kernels.
   - Add `tf_ergo_expert_rmsnorm_combine` kernel: applies per-expert `expert_output_norm.scale[e]` RMSNorm (`eps=1e-12`) + BF16 round + weighted sum over `top_k = 8` slots.
2. **New Family Module (`zig/src/families/ergo/`):**
   - `config.zig` — parses `model_type == "ergo"` and computes `isLocalLayer` / `isMoeLayer`.
   - `metal/ops.metal` — fused `ergo_qk_norm_rope_interleaved`, `ergo_residual_norm`, `ergo_router_sigmoid_bias_topk8`, `ergo_relu2`, `ergo_expert_rmsnorm_combine`.
   - `metal/kv_cache.zig` — hybrid cache: `48` fixed 512-token ring buffers + `16` full-context paged NoPE buffers (`64 KiB/tok`).
   - `metal/model.zig` — loads BF16/F32 non-MoE (transposing `shared_up_proj`, `shared_down_proj`, `gate_kernel` and precomputing `ErgoResidual` `alpha`/`beta` buffers at load) + zero-copy `moe_L01..L63.tffp5`.
   - `metal/forward.zig` + `server` & chat/tool/reasoning parser registration (`ergo` template/tags).
3. **DSpark Speculative Drafter (`Amazon-FMR/Ergo-dspark`):**
   - Reuse TensorFold's existing `DSpark` (`dspark.zig` / `dspark_fold.zig`) runtime, wiring `target_layer_ids = [1, 16, 31, 46, 61]`, `block_size = 8`, `mask_token_id = 4`, `rms_norm_eps = 1e-12`, and `confidence_head` + `markov_head` (`rank = 256`).
4. **Expected Apple M5 Ultra Performance (`Ergo-TFQ-Balanced`, `800 GB/s` unified memory):**
   - Active bytes/token: `~52.3 GB` (`12.7 GB` active TFQ experts + `18.3 GB` attn + `16.0 GB` shared + `1.3 GB` L0 + `4.0 GB` lm_head) → **`~12–14 tok/s` undrafted**, **`~35–50 tok/s`** with `Ergo-dspark`.
