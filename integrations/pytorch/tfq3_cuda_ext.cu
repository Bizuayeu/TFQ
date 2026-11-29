// ============================================================================
// PyTorch C++/CUDA Extension for TFQ3 (3/4/5-bit 2D-AffineCoset + 2D FWHT-128),
// TFQ4-E8P (2.00 / 2.25 bpw 8D E8P Lattice + 2D FWHT-128), and
// TFQ5 (1.5..5.0 bpw Weyl Golden-Angle 16-bit Gaussian Trellis + 2D FWHT-128)
//   Directly binds `src/kernels/cuda/tfq3_cuda.cuh`, `tfq4_cuda.cuh`, and
//   optional `tfq5_cuda.cuh` (with built-in CUDA fallback kernel) to
//   torch::Tensor so any PyTorch, Hugging Face Transformers, or vLLM model can
//   run dense and routed MoE TFQ3/TFQ4/TFQ5 checkpoints without TensorFold —
//   including Col-TP (`row_off`), Row-TP (`k_sign_off`, `bc0_buf`, `n_bc_buf`),
//   BM=64/BN=128 zero-partial prefill, and Inkling-2 softcapped SwiGLU MoE.
// ============================================================================
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <optional>
#include "../../src/kernels/cuda/tfq3_cuda.cuh"
#include "../../src/kernels/cuda/tfq4_cuda.cuh"
#if !defined(TFQ5_CUDA_AVAILABLE) && defined(__has_include)
#  if __has_include("../../src/kernels/cuda/tfq5_cuda.cuh")
#    define TFQ5_CUDA_AVAILABLE 1
#  endif
#endif
#ifdef TFQ5_CUDA_AVAILABLE
#include "../../src/kernels/cuda/tfq5_cuda.cuh"
#endif

namespace {

#ifdef TFQ4_HAS_E8P1024
static constexpr int64_t kTfq4MaxTableKind = 3;
#else
static constexpr int64_t kTfq4MaxTableKind = static_cast<int64_t>(tfq4_cuda::TABLE_KIND_MAX_KNOWN);
#endif

} // namespace

torch::Tensor tfq3_linear_cuda(
    torch::Tensor x_bf16,      // [..., orig_c] bfloat16 CUDA
    torch::Tensor words_u32,   // flat int32/uint32 packed TFPN words CUDA
    torch::Tensor scales_f16,  // [pad_r/128, n_bc_buf] float16 CUDA
    torch::Tensor tables_u8,   // [16384] uint8 pw_v3_tables.bin CUDA
    int64_t bits,
    int64_t pad_r,
    int64_t pad_c,
    int64_t orig_r,
    int64_t row_off = 0,       // absolute row offset (multiple of 128) for Col-TP
    int64_t k_sign_off = 0,    // absolute col offset (multiple of 128) for Row-TP
    int64_t bc0_buf = 0,       // starting col-block index inside words_u32 / scales_f16
    int64_t n_bc_buf = 0,      // total col blocks stored in words_u32 / scales_f16 (0 -> pad_c/128)
    int64_t prefill_min_rows = 65 // rows >= prefill_min_rows (or >= 32 when pad_r >= 16384) use zero-partial BM=64 prefill
) {
    TORCH_CHECK(x_bf16.is_cuda(), "x_bf16 must be a CUDA tensor");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16, "x_bf16 must be bfloat16");
    TORCH_CHECK(words_u32.is_cuda() && scales_f16.is_cuda() && tables_u8.is_cuda(), "TFQ3 buffers must be CUDA");
    TORCH_CHECK(bits == 3 || bits == 4 || bits == 5, "TFQ3 bits must be 3, 4, or 5");
    TORCH_CHECK((pad_r % 128) == 0 && (pad_c % 128) == 0, "pad_r and pad_c must be multiples of 128");
    TORCH_CHECK((row_off % 128) == 0 && row_off >= 0, "row_off must be a non-negative multiple of 128");
    TORCH_CHECK((k_sign_off % 128) == 0 && k_sign_off >= 0, "k_sign_off must be a non-negative multiple of 128");
    TORCH_CHECK(tables_u8.numel() >= (int64_t)sizeof(tfq3::PwV3Tables), "tables_u8 smaller than PwV3Tables");

    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    auto orig_sizes = x_bf16.sizes().vec();
    const int64_t orig_c = orig_sizes.back();
    const int64_t rows = x_bf16.numel() / orig_c;
    if (rows == 0) {
        orig_sizes.back() = orig_r;
        return torch::empty(orig_sizes, x_bf16.options());
    }

    const int64_t n_bc_local = pad_c >> 7;
    const int64_t n_bc_stored = (n_bc_buf > 0) ? n_bc_buf : n_bc_local;
    TORCH_CHECK(bc0_buf >= 0 && bc0_buf + n_bc_local <= n_bc_stored, "bc0_buf + pad_c/128 exceeds n_bc_buf");

    torch::Tensor w_c = words_u32.contiguous();
    torch::Tensor s_c = scales_f16.contiguous();
    torch::Tensor t_c = tables_u8.contiguous();
    torch::Tensor x2d = x_bf16.contiguous().view({rows, orig_c});
    if (orig_c < pad_c) {
        x2d = torch::nn::functional::pad(x2d, torch::nn::functional::PadFuncOptions({0, pad_c - orig_c}));
    }

    auto opts_bf16 = x_bf16.options().dtype(torch::kBFloat16);
    auto opts_f16  = x_bf16.options().dtype(torch::kFloat16);
    auto opts_f32  = x_bf16.options().dtype(torch::kFloat32);

    torch::Tensor y_pad = torch::empty({rows, pad_r}, opts_bf16);
    torch::Tensor xrot  = torch::empty({rows, pad_c}, opts_f16);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaError_t err;
    if (k_sign_off == 0 && bc0_buf == 0 && n_bc_stored == n_bc_local) {
        const bool use_prefill = (prefill_min_rows > 0) &&
            ((rows >= prefill_min_rows) || (prefill_min_rows == 65 && rows >= 32 && pad_r >= 16384));
        if (use_prefill) {
            err = tfq3::launch_dense_prefill(
                reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
                reinterpret_cast<const __half*>(s_c.data_ptr()),
                reinterpret_cast<const tfq3::PwV3Tables*>(t_c.data_ptr()),
                reinterpret_cast<const uint16_t*>(x2d.data_ptr()),
                y_pad.data_ptr(),
                reinterpret_cast<__half*>(xrot.data_ptr()),
                static_cast<uint32_t>(bits),
                static_cast<uint32_t>(rows),
                static_cast<uint32_t>(pad_r),
                static_cast<uint32_t>(pad_c),
                static_cast<uint32_t>(pad_c),
                static_cast<uint32_t>(pad_r),
                0u,
                false,
                static_cast<uint32_t>(row_off),
                stream
            );
        } else {
            const size_t yr_elems = (rows <= 64) ? tfq3::required_yr_elems(
                static_cast<uint32_t>(rows), static_cast<uint32_t>(pad_r), static_cast<uint32_t>(pad_c)
            ) : 0ull;
            torch::Tensor yr = (yr_elems > 0ull) ? torch::empty({static_cast<int64_t>(yr_elems)}, opts_f32) : torch::empty({0}, opts_f32);
            err = tfq3::launch_dense(
                reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
                reinterpret_cast<const __half*>(s_c.data_ptr()),
                reinterpret_cast<const tfq3::PwV3Tables*>(t_c.data_ptr()),
                reinterpret_cast<const uint16_t*>(x2d.data_ptr()),
                y_pad.data_ptr(),
                reinterpret_cast<__half*>(xrot.data_ptr()),
                (yr_elems > 0ull) ? yr.data_ptr<float>() : nullptr,
                yr_elems,
                static_cast<uint32_t>(bits),
                static_cast<uint32_t>(rows),
                static_cast<uint32_t>(pad_r),
                static_cast<uint32_t>(pad_c),
                static_cast<uint32_t>(pad_c),
                static_cast<uint32_t>(pad_r),
                0u,
                false,
                static_cast<uint32_t>(row_off),
                stream
            );
        }
    } else {
        err = tfq3::launch_dense_tp_sliced(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(s_c.data_ptr()),
            reinterpret_cast<const tfq3::PwV3Tables*>(t_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(x2d.data_ptr()),
            y_pad.data_ptr(),
            reinterpret_cast<__half*>(xrot.data_ptr()),
            static_cast<uint32_t>(bits),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(pad_r),
            static_cast<uint32_t>(pad_c),
            static_cast<uint32_t>(row_off),
            static_cast<uint32_t>(k_sign_off),
            static_cast<uint32_t>(bc0_buf),
            static_cast<uint32_t>(n_bc_stored),
            static_cast<uint32_t>(pad_c),
            static_cast<uint32_t>(pad_r),
            false,
            stream
        );
    }
    TORCH_CHECK(err == cudaSuccess, "tfq3 CUDA dense launch failed: ", cudaGetErrorString(err));

    torch::Tensor y_out = (orig_r < pad_r) ? y_pad.slice(1, 0, orig_r).contiguous() : y_pad;
    orig_sizes.back() = orig_r;
    return y_out.view(orig_sizes);
}

torch::Tensor tfq3_moe_cuda(
    torch::Tensor x_bf16,      // [rows, dims] bfloat16 CUDA
    torch::Tensor words_u32,   // flat int32/uint32 packed TFPW expert words CUDA
    torch::Tensor scales_f16,  // flat float16 packed TFPW expert scales CUDA
    torch::Tensor metas_u8,    // [experts, 64] or [experts * 64] uint8 TfpwExpertMeta CUDA
    torch::Tensor tables_u8,   // [>=10816] uint8 pw_v3_tables.bin CUDA
    torch::Tensor picks_i32,   // [rows, top_k] int32 routed expert indices CUDA (-1 skips slot)
    int64_t dims,              // hidden_size (multiple of 128)
    int64_t inter,             // moe_inter (multiple of 128)
    int64_t experts,           // total number of experts in metas_u8
    double lim = 0.0,          // optional GLM SwiGLU clamp (> 0 clamps gate/up)
    int64_t act_mode = 0,      // 0 = clamped/standard SwiGLU, 1 = BF16-rounded SiLU
    double gate_cap = 0.0,     // optional Inkling-2 tanh gate softcap (> 0 enables softcap kernel)
    double up_cap = 0.0        // optional Inkling-2 tanh up softcap (> 0 enables softcap kernel)
) {
    TORCH_CHECK(x_bf16.is_cuda(), "x_bf16 must be a CUDA tensor");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16, "x_bf16 must be bfloat16");
    TORCH_CHECK(words_u32.is_cuda() && scales_f16.is_cuda() && metas_u8.is_cuda() && tables_u8.is_cuda() && picks_i32.is_cuda(),
                "TFQ3 MoE buffers must be CUDA");
    TORCH_CHECK(scales_f16.scalar_type() == torch::kFloat16, "scales_f16 must be float16");
    TORCH_CHECK(picks_i32.scalar_type() == torch::kInt32, "picks_i32 must be int32");
    TORCH_CHECK(dims > 0 && (dims % 128) == 0 && inter > 0 && (inter % 128) == 0,
                "dims and inter must be positive multiples of 128");
    TORCH_CHECK(experts > 0, "experts must be positive");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(1) == dims, "x_bf16 must have shape [rows, dims]");
    TORCH_CHECK(picks_i32.dim() == 2 && picks_i32.size(0) == x_bf16.size(0), "picks_i32 must have shape [rows, top_k]");
    TORCH_CHECK(tables_u8.numel() * tables_u8.element_size() >= (int64_t)sizeof(tfq3::PwV3Tables),
                "tables_u8 smaller than PwV3Tables");
    TORCH_CHECK(metas_u8.numel() * metas_u8.element_size() >= experts * (int64_t)sizeof(tfq3::TfpwExpertMeta),
                "metas_u8 smaller than experts * sizeof(TfpwExpertMeta)");

    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    const int64_t rows = x_bf16.size(0);
    const int64_t top_k = picks_i32.size(1);
    auto opts_bf16 = x_bf16.options().dtype(torch::kBFloat16);
    auto opts_f16  = x_bf16.options().dtype(torch::kFloat16);

    if (rows == 0 || top_k == 0) {
        return torch::empty({rows, top_k, dims}, opts_bf16);
    }

    torch::Tensor x_c = x_bf16.contiguous();
    torch::Tensor w_c = words_u32.contiguous();
    torch::Tensor s_c = scales_f16.contiguous();
    torch::Tensor m_c = metas_u8.contiguous();
    torch::Tensor t_c = tables_u8.contiguous();
    torch::Tensor p_c = picks_i32.contiguous();

    torch::Tensor xrot    = torch::empty({rows, dims}, opts_f16);
    torch::Tensor act_rot = torch::empty({rows * top_k, inter}, opts_f16);
    torch::Tensor ey      = torch::zeros({rows, top_k, dims}, opts_bf16);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaError_t err;
    if (gate_cap > 0.0 || up_cap > 0.0) {
        err = tfq3::launch_moe_softcap(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(s_c.data_ptr()),
            reinterpret_cast<const tfq3::TfpwExpertMeta*>(m_c.data_ptr()),
            reinterpret_cast<const tfq3::PwV3Tables*>(t_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            p_c.data_ptr<int32_t>(),
            ey.data_ptr(),
            reinterpret_cast<__half*>(xrot.data_ptr()),
            reinterpret_cast<__half*>(act_rot.data_ptr()),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(dims),
            static_cast<uint32_t>(inter),
            static_cast<uint32_t>(experts),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(dims),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(top_k),
            static_cast<float>(gate_cap),
            static_cast<float>(up_cap),
            false,
            stream
        );
    } else {
        err = tfq3::launch_moe(
            reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
            reinterpret_cast<const __half*>(s_c.data_ptr()),
            reinterpret_cast<const tfq3::TfpwExpertMeta*>(m_c.data_ptr()),
            reinterpret_cast<const tfq3::PwV3Tables*>(t_c.data_ptr()),
            reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
            p_c.data_ptr<int32_t>(),
            ey.data_ptr(),
            reinterpret_cast<__half*>(xrot.data_ptr()),
            reinterpret_cast<__half*>(act_rot.data_ptr()),
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(dims),
            static_cast<uint32_t>(inter),
            static_cast<uint32_t>(experts),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(dims),
            static_cast<uint32_t>(top_k),
            static_cast<uint32_t>(top_k),
            static_cast<float>(lim),
            static_cast<uint32_t>(act_mode),
            false,
            stream
        );
    }
    TORCH_CHECK(err == cudaSuccess, "tfq3 CUDA MoE launch failed: ", cudaGetErrorString(err));
    return ey;
}

torch::Tensor tfq4_linear_cuda(
    torch::Tensor x_bf16,      // [..., orig_c] bfloat16 CUDA
    torch::Tensor words_u32,   // packed TFP4 words CUDA: [pad_r, pad_c/16] (kind 0..2) or [pad_r, (pad_c/128)*9] (kind 3)
    torch::Tensor scales_f16,  // [pad_r/128, pad_c/128] float16 CUDA
    torch::Tensor e8p_lut,     // [256,8] or [1024,8] fp16 LUT, OR [16384]/[32768] uint8 PWV4 buffer CUDA
    int64_t table_kind,        // 0/1 = trained 8-sign LUT, 2 = true E8P-256, 3 = true E8P-1024 (2.25 bpw)
    int64_t pad_r,
    int64_t pad_c,
    int64_t orig_r,
    int64_t row_off = 0,       // absolute output row offset (multiple of 128, Col-TP)
    int64_t k_sign_off = 0     // absolute input col offset (multiple of 128, Row-TP)
) {
    TORCH_CHECK(x_bf16.is_cuda(), "x_bf16 must be a CUDA tensor");
    TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16, "x_bf16 must be bfloat16");
    TORCH_CHECK(words_u32.is_cuda() && scales_f16.is_cuda() && e8p_lut.is_cuda(), "TFQ4 buffers must be CUDA");
#ifdef TFQ4_HAS_E8P1024
    TORCH_CHECK(table_kind >= 0 && table_kind <= 3,
                "Unsupported PWV4 table_kind (expected 0, 1, 2, or 3)");
#else
    TORCH_CHECK(table_kind >= 0 && table_kind <= kTfq4MaxTableKind,
                "Unsupported PWV4 table_kind (got ", table_kind, ", max supported=", kTfq4MaxTableKind, ")");
#endif
    TORCH_CHECK((pad_r % 128) == 0 && (pad_c % 128) == 0, "pad_r and pad_c must be multiples of 128");
    TORCH_CHECK((row_off % 128) == 0 && row_off >= 0, "row_off must be a non-negative multiple of 128");
    TORCH_CHECK((k_sign_off % 128) == 0 && k_sign_off >= 0, "k_sign_off must be a non-negative multiple of 128");

    const c10::cuda::CUDAGuard device_guard(x_bf16.device());
    auto orig_sizes = x_bf16.sizes().vec();
    const int64_t orig_c = orig_sizes.back();
    const int64_t rows = x_bf16.numel() / orig_c;
    if (rows == 0) {
        orig_sizes.back() = orig_r;
        return torch::empty(orig_sizes, x_bf16.options());
    }

    torch::Tensor w_c = words_u32.contiguous();
    torch::Tensor s_c = scales_f16.contiguous();
    torch::Tensor lut_c = e8p_lut.contiguous();

    const int64_t need_words = (table_kind == 3)
        ? (pad_r * (pad_c >> 7) * 9)
        : (pad_r * (pad_c >> 4));
    TORCH_CHECK(w_c.numel() >= need_words,
                "words_u32 too small for TFQ4 table_kind=", table_kind,
                " (got ", w_c.numel(), ", need >= ", need_words, ")");

    const int64_t lut_bytes = lut_c.numel() * lut_c.element_size();
    const uint4* lut_ptr = nullptr;
    if (table_kind == 3) {
        if (lut_bytes == 16384 && lut_c.scalar_type() == torch::kHalf) {
            lut_ptr = reinterpret_cast<const uint4*>(lut_c.data_ptr());
        } else if (lut_bytes >= 32768 && lut_c.scalar_type() == torch::kUInt8) {
            lut_ptr = reinterpret_cast<const uint4*>(lut_c.data_ptr<uint8_t>() + 64);
        } else {
            TORCH_CHECK(false,
                        "table_kind=3 e8p_lut must be a 16384-byte fp16 [1024,8] LUT or 32768-byte uint8 PWV4 buffer");
        }
    } else {
        if (lut_bytes == 4096 || (lut_bytes == 16384 && lut_c.scalar_type() == torch::kHalf)) {
            lut_ptr = reinterpret_cast<const uint4*>(lut_c.data_ptr());
        } else if (lut_bytes >= 16384 && lut_c.scalar_type() == torch::kUInt8) {
            lut_ptr = reinterpret_cast<const uint4*>(lut_c.data_ptr<uint8_t>() + 64);
        } else {
            TORCH_CHECK(false,
                        "e8p_lut must be a 4096-byte fp16 [256,8] LUT, 16384-byte fp16 [1024,8] LUT, or >=16384-byte uint8 PWV4 buffer");
        }
    }

    torch::Tensor x2d = x_bf16.contiguous().view({rows, orig_c});
    if (orig_c < pad_c) {
        x2d = torch::nn::functional::pad(x2d, torch::nn::functional::PadFuncOptions({0, pad_c - orig_c}));
    }

    auto opts_bf16 = x_bf16.options().dtype(torch::kBFloat16);
    auto opts_f16  = x_bf16.options().dtype(torch::kFloat16);
    torch::Tensor y_pad = torch::empty({rows, pad_r}, opts_bf16);
    torch::Tensor xrot  = torch::empty({rows, pad_c}, opts_f16);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = tfq4_cuda::launch_dense_bf16(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        reinterpret_cast<const __half*>(s_c.data_ptr()),
        lut_ptr,
        reinterpret_cast<const uint16_t*>(x2d.data_ptr()),
        y_pad.data_ptr(),
        reinterpret_cast<__half*>(xrot.data_ptr()),
        static_cast<uint32_t>(table_kind),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(pad_r),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_r),
        static_cast<uint32_t>(row_off),
        static_cast<uint32_t>(k_sign_off),
        false,
        stream
    );
    TORCH_CHECK(err == cudaSuccess, "tfq4 CUDA dense launch failed: ", cudaGetErrorString(err));

    torch::Tensor y_out = (orig_r < pad_r) ? y_pad.slice(1, 0, orig_r).contiguous() : y_pad;
    orig_sizes.back() = orig_r;
    return y_out.view(orig_sizes);
}

#ifndef TFQ5_CUDA_AVAILABLE
__global__ void tfq5_build_h128_kernel(float* __restrict__ h128) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 128u * 128u) return;
    uint32_t r = idx >> 7;
    uint32_t c = idx & 127u;
    h128[idx] = (__popc(r & c) & 1) ? -0.08838834764831845f : 0.08838834764831845f;
}

__global__ void tfq5_decode_q_scaled_kernel(
    const uint32_t* __restrict__ words,
    const __half* __restrict__ scales,
    const __half* __restrict__ lut,
    float* __restrict__ q_out,
    uint32_t nbr,
    uint32_t nbc,
    uint32_t pad_c,
    uint32_t rate_x2
) {
    uint32_t tile_global = blockIdx.x;
    uint32_t l = threadIdx.x; // 0..31
    if (l >= 32u) return;
    uint32_t total_tiles = nbr * nbc * 64u;
    if (tile_global >= total_tiles) return;

    uint32_t blk_idx = tile_global >> 6;
    uint32_t t_in_blk = tile_global & 63u;
    uint32_t tc8 = t_in_blk >> 3;
    uint32_t tr8 = t_in_blk & 7u;
    uint32_t br = blk_idx / nbc;
    uint32_t bc = blk_idx % nbc;

    uint32_t nwords = 4u * rate_x2;
    uint32_t k_even = rate_x2 >> 1;
    uint32_t k_odd = (rate_x2 + 1u) >> 1;
    const uint32_t* w_tile = words + static_cast<uint64_t>(tile_global) * nwords;

    auto vw = [&](uint32_t idx) -> uint64_t {
        if (idx == 0u) return 0x5A5Aull;
        if (idx <= nwords) return static_cast<uint64_t>(w_tile[idx - 1u]);
        return 0ull;
    };

    uint32_t b0 = 16u + 4u * l * rate_x2 + k_even;
    uint32_t widx = b0 >> 5;
    uint32_t off = b0 & 31u;
    uint64_t t0 = vw(widx);
    uint64_t t1 = vw(widx + 1u);
    uint64_t t2 = vw(widx + 2u);
    uint64_t hi = (t0 << 32) | t1;
    uint64_t bits = off ? ((hi << off) | ((t2 << off) >> 32)) : hi;
    float sc = __half2float(scales[blk_idx]);

    #pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        uint32_t s_even = static_cast<uint32_t>((bits >> (48u - pair * rate_x2)) & 0xFFFFull);
        uint32_t s_odd  = static_cast<uint32_t>((bits >> (48u - pair * rate_x2 - k_odd)) & 0xFFFFull);
        uint32_t j0 = 2u * pair;
        uint32_t j1 = j0 + 1u;
        uint32_t idx0 = (s_even * 0x61C88647u) >> 21;
        uint32_t idx1 = (s_odd  * 0x61C88647u) >> 21;
        uint32_t r0 = (l >> 2) + 8u * (j0 >> 2);
        uint32_t c0 = 2u * (l & 3u) + (j0 & 1u) + 8u * ((j0 >> 1) & 1u);
        uint32_t r1 = (l >> 2) + 8u * (j1 >> 2);
        uint32_t c1 = 2u * (l & 3u) + (j1 & 1u) + 8u * ((j1 >> 1) & 1u);
        uint64_t row_base = static_cast<uint64_t>(br * 128u + tr8 * 16u);
        uint64_t col_base = static_cast<uint64_t>(bc * 128u + tc8 * 16u);
        q_out[(row_base + r0) * pad_c + (col_base + c0)] = __half2float(lut[idx0]) * sc;
        q_out[(row_base + r1) * pad_c + (col_base + c1)] = __half2float(lut[idx1]) * sc;
    }
}
#endif

torch::Tensor tfq5_linear_cuda(
    torch::Tensor x_in,          // [..., orig_c] bfloat16/float16/float32 CUDA
    torch::Tensor words_u32,     // flat int32/uint32 packed TFP5 words CUDA
    torch::Tensor scales_f16,    // [pad_r/128, pad_c/128] float16 CUDA
    torch::Tensor lut_f16,       // [2048] float16 LUT or [16384] uint8 PWV5 CUDA
    int64_t rate_x2,             // 3..10 (1.5..5.0 bpw)
    int64_t pad_r,
    int64_t pad_c,
    int64_t orig_r,
    std::optional<torch::Tensor> su_f16 = std::nullopt,
    std::optional<torch::Tensor> sv_f16 = std::nullopt
) {
    TORCH_CHECK(x_in.is_cuda(), "x_in must be a CUDA tensor");
    TORCH_CHECK(words_u32.is_cuda() && scales_f16.is_cuda() && lut_f16.is_cuda(), "TFQ5 buffers must be CUDA");
    TORCH_CHECK(rate_x2 >= 3 && rate_x2 <= 10, "TFQ5 rate_x2 must be in [3, 10] (1.5..5.0 bpw)");
    TORCH_CHECK((pad_r % 128) == 0 && (pad_c % 128) == 0 && pad_r > 0 && pad_c > 0,
                "pad_r and pad_c must be positive multiples of 128");

    const c10::cuda::CUDAGuard device_guard(x_in.device());
    auto orig_sizes = x_in.sizes().vec();
    const int64_t orig_c = orig_sizes.back();
    const int64_t rows = x_in.numel() / orig_c;
    if (rows == 0) {
        orig_sizes.back() = orig_r;
        return torch::empty(orig_sizes, x_in.options());
    }

    const int64_t nbr = pad_r >> 7;
    const int64_t nbc = pad_c >> 7;
    const int64_t need_words = nbr * nbc * 256 * rate_x2;
    torch::Tensor w_c = words_u32.contiguous();
    torch::Tensor s_c = scales_f16.to(torch::kFloat16).contiguous();
    torch::Tensor lut_c = lut_f16.contiguous();
    TORCH_CHECK(w_c.numel() >= need_words, "TFQ5 words_u32 too small: ", w_c.numel(), " < ", need_words);
    TORCH_CHECK(s_c.numel() >= nbr * nbc, "TFQ5 scales_f16 too small: ", s_c.numel(), " < ", nbr * nbc);

    const __half* lut_ptr = nullptr;
    const uint8_t* lut_e4m3_ptr = nullptr;
    if (lut_c.scalar_type() == torch::kHalf && lut_c.numel() == 2048) {
        lut_ptr = reinterpret_cast<const __half*>(lut_c.data_ptr());
    } else if (lut_c.scalar_type() == torch::kUInt8 && lut_c.numel() == 16384) {
        lut_ptr = reinterpret_cast<const __half*>(lut_c.data_ptr<uint8_t>() + 64);
        lut_e4m3_ptr = lut_c.data_ptr<uint8_t>() + 64 + 4096;
    } else {
        TORCH_CHECK(false, "TFQ5 lut_f16 must be [2048] float16 or [16384] uint8 PWV5 buffer");
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

#ifdef TFQ5_CUDA_AVAILABLE
    torch::Tensor x_bf16 = x_in.to(torch::kBFloat16).contiguous().view({rows, orig_c});
    if (orig_c < pad_c) {
        x_bf16 = torch::nn::functional::pad(x_bf16, torch::nn::functional::PadFuncOptions({0, pad_c - orig_c}));
    }
    torch::Tensor su_c, sv_c;
    const __half* su_ptr = nullptr;
    const __half* sv_ptr = nullptr;
    if (su_f16.has_value() && su_f16->defined()) {
        su_c = su_f16->to(x_in.device(), torch::kFloat16).contiguous().reshape({-1});
        if (su_c.numel() < pad_c) {
            su_c = torch::nn::functional::pad(
                su_c,
                torch::nn::functional::PadFuncOptions({0, pad_c - su_c.numel()}).mode(torch::kConstant).value(1.0)
            );
        }
        su_ptr = reinterpret_cast<const __half*>(su_c.data_ptr());
    }
    if (sv_f16.has_value() && sv_f16->defined()) {
        sv_c = sv_f16->to(x_in.device(), torch::kFloat16).contiguous().reshape({-1});
        if (sv_c.numel() < pad_r) {
            sv_c = torch::nn::functional::pad(
                sv_c,
                torch::nn::functional::PadFuncOptions({0, pad_r - sv_c.numel()}).mode(torch::kConstant).value(1.0)
            );
        }
        sv_ptr = reinterpret_cast<const __half*>(sv_c.data_ptr());
    }
    auto opts_bf16 = x_in.options().dtype(torch::kBFloat16);
    auto opts_f16  = x_in.options().dtype(torch::kFloat16);
    auto opts_f32  = x_in.options().dtype(torch::kFloat32);
    torch::Tensor y_pad = torch::empty({rows, pad_r}, opts_bf16);
    torch::Tensor xrot  = torch::empty({rows, pad_c}, opts_f16);
    const size_t yr_elems = (rows <= 16) ? tfq5_cuda::required_yr_elems(
        static_cast<uint32_t>(rows), static_cast<uint32_t>(pad_r), static_cast<uint32_t>(pad_c)
    ) : 0ull;
    torch::Tensor yr = (yr_elems > 0ull)
        ? torch::empty({static_cast<int64_t>(yr_elems)}, opts_f32)
        : torch::empty({0}, opts_f32);
    cudaError_t err = tfq5_cuda::launch_dense_bf16(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        reinterpret_cast<const __half*>(s_c.data_ptr()),
        reinterpret_cast<const uint16_t*>(lut_ptr),
        lut_e4m3_ptr,
        su_ptr,
        sv_ptr,
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        y_pad.data_ptr(),
        reinterpret_cast<__half*>(xrot.data_ptr()),
        (yr_elems > 0ull) ? yr.data_ptr<float>() : nullptr,
        yr_elems,
        static_cast<uint32_t>(rate_x2),
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(pad_r),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_r),
        false,
        lut_e4m3_ptr != nullptr,
        0u,
        0u,
        stream
    );
    TORCH_CHECK(err == cudaSuccess, "tfq5 CUDA dense launch failed: ", cudaGetErrorString(err));
    torch::Tensor y_out = (orig_r < pad_r) ? y_pad.slice(1, 0, orig_r).contiguous() : y_pad;
    orig_sizes.back() = orig_r;
    return y_out.view(orig_sizes).to(x_in.scalar_type());
#else
    auto opts_f32 = x_in.options().dtype(torch::kFloat32);
    torch::Tensor x2d = x_in.to(torch::kFloat32).contiguous().view({rows, orig_c});
    if (orig_c < pad_c) {
        x2d = torch::nn::functional::pad(x2d, torch::nn::functional::PadFuncOptions({0, pad_c - orig_c}));
    }
    if (su_f16.has_value() && su_f16->defined()) {
        torch::Tensor su = su_f16->to(x_in.device(), torch::kFloat32).reshape({-1});
        if (su.numel() == pad_c) {
            x2d = x2d * su.unsqueeze(0);
        } else if (su.numel() == orig_c) {
            x2d.slice(1, 0, orig_c).mul_(su.unsqueeze(0));
        } else {
            TORCH_CHECK(false, "TFQ5 su_f16 length mismatch");
        }
    }

    torch::Tensor h128 = torch::empty({128, 128}, opts_f32);
    tfq5_build_h128_kernel<<<(128 * 128 + 255) / 256, 256, 0, stream>>>(h128.data_ptr<float>());

    torch::Tensor x_rot = torch::matmul(x2d.view({rows, nbc, 128}), h128).reshape({rows, pad_c});
    torch::Tensor q_scaled = torch::empty({pad_r, pad_c}, opts_f32);
    uint32_t total_tiles = static_cast<uint32_t>(nbr * nbc * 64);
    tfq5_decode_q_scaled_kernel<<<total_tiles, 32, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        reinterpret_cast<const __half*>(s_c.data_ptr()),
        lut_ptr,
        q_scaled.data_ptr<float>(),
        static_cast<uint32_t>(nbr),
        static_cast<uint32_t>(nbc),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(rate_x2)
    );
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "tfq5 CUDA decode kernel launch failed: ", cudaGetErrorString(err));

    torch::Tensor y_rot = torch::mm(x_rot, q_scaled.t());
    torch::Tensor y_pad = torch::matmul(y_rot.view({rows, nbr, 128}), h128).reshape({rows, pad_r});
    if (sv_f16.has_value() && sv_f16->defined()) {
        torch::Tensor sv = sv_f16->to(x_in.device(), torch::kFloat32).reshape({-1});
        if (sv.numel() == pad_r) {
            y_pad = y_pad * sv.unsqueeze(0);
        } else if (sv.numel() == orig_r) {
            y_pad.slice(1, 0, orig_r).mul_(sv.unsqueeze(0));
        } else {
            TORCH_CHECK(false, "TFQ5 sv_f16 length mismatch");
        }
    }
    torch::Tensor y_out = (orig_r < pad_r) ? y_pad.slice(1, 0, orig_r).contiguous() : y_pad;
    orig_sizes.back() = orig_r;
    return y_out.view(orig_sizes).to(x_in.scalar_type());
#endif
}

torch::Tensor tfq5_linear_mixed_cuda(
    torch::Tensor x_in,             // [..., orig_c] float16/bfloat16/float32 CUDA
    torch::Tensor words_u32,        // packed mixed-rowblk TFP5 words CUDA (int32/uint32)
    torch::Tensor scales_f16,       // [pad_r/128, pad_c/128] float16 CUDA
    torch::Tensor lut_f16,          // [2048] float16 OR full pw_v5_tables.bin uint8 CUDA
    torch::Tensor rowblk_rates_u8,  // [pad_r/128] uint8 CUDA (each in 3..10)
    torch::Tensor rowblk_woffs_i64, // [pad_r/128 + 1] int64 CUDA
    int64_t pad_r,
    int64_t pad_c,
    int64_t orig_r,
    c10::optional<torch::Tensor> su_f16 = std::nullopt,
    c10::optional<torch::Tensor> sv_f16 = std::nullopt
) {
    TORCH_CHECK(x_in.is_cuda(), "x_in must be a CUDA tensor");
    TORCH_CHECK(words_u32.is_cuda() && scales_f16.is_cuda() && lut_f16.is_cuda(), "TFQ5 buffers must be CUDA");
    TORCH_CHECK(rowblk_rates_u8.is_cuda() && rowblk_woffs_i64.is_cuda(), "TFQ5 mixed rowblk buffers must be CUDA");
    TORCH_CHECK((pad_r % 128) == 0 && (pad_c % 128) == 0, "pad_r and pad_c must be multiples of 128");
    const int64_t nbr = pad_r / 128;
    TORCH_CHECK(rowblk_rates_u8.numel() == nbr && rowblk_rates_u8.scalar_type() == torch::kUInt8,
                "rowblk_rates_u8 must be uint8[pad_r/128]");
    TORCH_CHECK(rowblk_woffs_i64.numel() == nbr + 1 && rowblk_woffs_i64.scalar_type() == torch::kInt64,
                "rowblk_woffs_i64 must be int64[pad_r/128 + 1]");

    const c10::cuda::CUDAGuard device_guard(x_in.device());
    auto orig_sizes = x_in.sizes().vec();
    const int64_t orig_c = orig_sizes.back();
    const int64_t rows = x_in.numel() / orig_c;
    if (rows == 0) {
        orig_sizes.back() = orig_r;
        return torch::empty(orig_sizes, x_in.options());
    }

    torch::Tensor w_c = words_u32.contiguous();
    torch::Tensor s_c = scales_f16.contiguous();
    torch::Tensor lut_c = lut_f16.contiguous();
    torch::Tensor rr_c = rowblk_rates_u8.contiguous();
    torch::Tensor ro_c = rowblk_woffs_i64.contiguous();

    const int64_t lut_bytes = lut_c.numel() * lut_c.element_size();
    const __half* lut_ptr = nullptr;
    const uint8_t* lut_e4m3_ptr = nullptr;
    if (lut_bytes == 4096 && lut_c.scalar_type() == torch::kHalf) {
        lut_ptr = reinterpret_cast<const __half*>(lut_c.data_ptr());
    } else if (lut_bytes >= 64 + 4096 && lut_c.scalar_type() == torch::kUInt8) {
        lut_ptr = reinterpret_cast<const __half*>(lut_c.data_ptr<uint8_t>() + 64);
        if (lut_bytes >= 64 + 4096 + 2048) {
            lut_e4m3_ptr = lut_c.data_ptr<uint8_t>() + 64 + 4096;
        }
    } else {
        TORCH_CHECK(false, "lut_f16 must be float16[2048] or pw_v5_tables.bin uint8 buffer");
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

#ifdef TFQ5_CUDA_AVAILABLE
    torch::Tensor x2d_bf16 = x_in.to(torch::kBFloat16).contiguous().view({rows, orig_c});
    if (orig_c < pad_c) {
        x2d_bf16 = torch::nn::functional::pad(x2d_bf16, torch::nn::functional::PadFuncOptions({0, pad_c - orig_c}));
    }
    torch::Tensor su_buf, sv_buf;
    const __half* su_ptr = nullptr;
    const __half* sv_ptr = nullptr;
    if (su_f16.has_value() && su_f16->defined()) {
        su_buf = su_f16->to(x_in.device(), torch::kFloat16).contiguous().reshape({-1});
        if (su_buf.numel() < pad_c) {
            su_buf = torch::nn::functional::pad(su_buf, torch::nn::functional::PadFuncOptions({0, pad_c - su_buf.numel()}), "constant", 1.0);
        }
        su_ptr = reinterpret_cast<const __half*>(su_buf.data_ptr());
    }
    if (sv_f16.has_value() && sv_f16->defined()) {
        sv_buf = sv_f16->to(x_in.device(), torch::kFloat16).contiguous().reshape({-1});
        if (sv_buf.numel() < pad_r) {
            sv_buf = torch::nn::functional::pad(sv_buf, torch::nn::functional::PadFuncOptions({0, pad_r - sv_buf.numel()}), "constant", 1.0);
        }
        sv_ptr = reinterpret_cast<const __half*>(sv_buf.data_ptr());
    }
    auto opts_bf16 = x_in.options().dtype(torch::kBFloat16);
    auto opts_f16  = x_in.options().dtype(torch::kFloat16);
    auto opts_f32  = x_in.options().dtype(torch::kFloat32);
    torch::Tensor y_pad = torch::empty({rows, pad_r}, opts_bf16);
    torch::Tensor xrot  = torch::empty({rows, pad_c}, opts_f16);
    size_t yr_elems = (rows <= 16) ? tfq5_cuda::required_yr_elems(static_cast<uint32_t>(rows), static_cast<uint32_t>(pad_r), static_cast<uint32_t>(pad_c)) : 0ull;
    torch::Tensor yr;
    if (yr_elems > 0ull) yr = torch::empty({static_cast<int64_t>(yr_elems)}, opts_f32);

    cudaError_t err = tfq5_cuda::launch_dense_bf16_mixed_rowblk(
        reinterpret_cast<const uint32_t*>(w_c.data_ptr()),
        reinterpret_cast<const __half*>(s_c.data_ptr()),
        reinterpret_cast<const uint16_t*>(lut_ptr),
        lut_e4m3_ptr,
        su_ptr,
        sv_ptr,
        rr_c.data_ptr<uint8_t>(),
        reinterpret_cast<const uint64_t*>(ro_c.data_ptr<int64_t>()),
        reinterpret_cast<const uint16_t*>(x2d_bf16.data_ptr()),
        y_pad.data_ptr(),
        reinterpret_cast<__half*>(xrot.data_ptr()),
        (yr_elems > 0ull) ? yr.data_ptr<float>() : nullptr,
        yr_elems,
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(pad_r),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_c),
        static_cast<uint32_t>(pad_r),
        false,
        lut_e4m3_ptr != nullptr,
        0u,
        0u,
        stream
    );
    TORCH_CHECK(err == cudaSuccess, "tfq5 CUDA mixed-rowblk dense launch failed: ", cudaGetErrorString(err));
    torch::Tensor y_out = (orig_r < pad_r) ? y_pad.slice(1, 0, orig_r).contiguous() : y_pad;
    orig_sizes.back() = orig_r;
    return y_out.view(orig_sizes).to(x_in.scalar_type());
#else
    TORCH_CHECK(false, "tfq5_linear_mixed requires tfq5_cuda.cuh (TFQ5_CUDA_AVAILABLE)");
#endif
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("TFQ4_MAX_TABLE_KIND") = kTfq4MaxTableKind;
    m.attr("TFQ5_CUDA_AVAILABLE") = true;
    m.def(
        "tfq3_linear",
        &tfq3_linear_cuda,
        "TFQ3 3/4/5-bit fused 2D-FWHT + Tensor Core linear (CUDA, supports Col-TP row_off, Row-TP k_sign_off, and BM=64 prefill)",
        py::arg("x_bf16"),
        py::arg("words_u32"),
        py::arg("scales_f16"),
        py::arg("tables_u8"),
        py::arg("bits"),
        py::arg("pad_r"),
        py::arg("pad_c"),
        py::arg("orig_r"),
        py::arg("row_off") = 0,
        py::arg("k_sign_off") = 0,
        py::arg("bc0_buf") = 0,
        py::arg("n_bc_buf") = 0,
        py::arg("prefill_min_rows") = 65
    );
    m.def(
        "tfq3_moe",
        &tfq3_moe_cuda,
        "TFQ3 3/4/5-bit fused routed MoE SwiGLU + optional Inkling-2 tanh softcap (CUDA, returns [rows, top_k, dims] bf16)",
        py::arg("x_bf16"),
        py::arg("words_u32"),
        py::arg("scales_f16"),
        py::arg("metas_u8"),
        py::arg("tables_u8"),
        py::arg("picks_i32"),
        py::arg("dims"),
        py::arg("inter"),
        py::arg("experts"),
        py::arg("lim") = 0.0,
        py::arg("act_mode") = 0,
        py::arg("gate_cap") = 0.0,
        py::arg("up_cap") = 0.0
    );
    m.def(
        "tfq4_linear",
        &tfq4_linear_cuda,
        "TFQ4 2.00/2.25 bpw E8P fused 2D-FWHT linear (CUDA, supports table_kind 0/1 trained, 2 true E8P-256, 3 true E8P-1024, Col-TP & Row-TP)",
        py::arg("x_bf16"),
        py::arg("words_u32"),
        py::arg("scales_f16"),
        py::arg("e8p_lut"),
        py::arg("table_kind"),
        py::arg("pad_r"),
        py::arg("pad_c"),
        py::arg("orig_r"),
        py::arg("row_off") = 0,
        py::arg("k_sign_off") = 0
    );
    m.def(
        "tfq5_linear",
        &tfq5_linear_cuda,
        "TFQ5 1.5..5.0 bpw Weyl Golden-Angle Gaussian Trellis + 2D-FWHT linear (CUDA, supports all 8 rates rate_x2=3..10 and optional su/sv)",
        py::arg("x_in"),
        py::arg("words_u32"),
        py::arg("scales_f16"),
        py::arg("lut_f16"),
        py::arg("rate_x2"),
        py::arg("pad_r"),
        py::arg("pad_c"),
        py::arg("orig_r"),
        py::arg("su_f16") = std::nullopt,
        py::arg("sv_f16") = std::nullopt
    );
    m.def(
        "tfq5_linear_mixed",
        &tfq5_linear_mixed_cuda,
        "TFQ5 per-128-row-block mixed-rate (FLAG_PER_ROWBLK_RATE) linear (CUDA, zero warp divergence)",
        py::arg("x_in"),
        py::arg("words_u32"),
        py::arg("scales_f16"),
        py::arg("lut_f16"),
        py::arg("rowblk_rates_u8"),
        py::arg("rowblk_woffs_i64"),
        py::arg("pad_r"),
        py::arg("pad_c"),
        py::arg("orig_r"),
        py::arg("su_f16") = std::nullopt,
        py::arg("sv_f16") = std::nullopt
    );
}
