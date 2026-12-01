// ============================================================================
// TFQ5 Frontier MoE Converter — NVIDIA CUDA (v4.2 Hessian-LDLQ)
//
// Reads real Inkling-2 (NVFP4 + MXFP8), GLM-5.3 / GLM-5.3-Flash (FP8/NVFP4/BF16),
// and FlashNext (BF16/FP8/NVFP4/MLX-Q8) MoE checkpoints and emits canonical
// TFP5 v5 shards (`moe_L{ll}.tffp5`) with:
//   - Optional per-expert Hessian Block-16 Backward LDLQ + h_col Viterbi (`--hessian-dir`)
//   - Exact global-Hessian block-scale refit + 2-step FP64 Hessian S_blk/sv polish (`--polish`)
//   - Equilibration modes: none | signs | sinkhorn | heq (Cauchy-Schwarz Hessian eq)
//   - Optional 2-stage per-layer sequential conversion (`--stage gu`, `--stage down --merge-gu`)
//   - 100% algorithmic parity with src/converters/tfq/convert_moe.mm (Metal)!
// ============================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "tfq5_conv_kernels.cuh"
#include "tfq5_moe_common.hpp"

namespace fs = std::filesystem;
using namespace tfq5_conv;
using namespace tfq5_moe;

#define CUDA_CHECK(x) do { \
    cudaError_t e__ = (x); \
    if (e__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        std::exit(1); \
    } \
} while (0)

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: tfq5-moe-convert-cuda --model DIR_OR_FILE --out DIR\n"
        "                             [--layers S E] [--bits 2.5]\n"
        "                             [--mode heat43525|uniform|heat4325|heat35325|heat352520|heat43|heat32]\n"
        "                             [--proj-bits G,U,D] [--down-boost] [--shared-bits 4.0]\n"
        "                             [--mixed-rowblk] [--rate-plan JSON] [--min-bits 1.5] [--max-bits 5.0]\n"
        "                             [--quality exact|fast] [--eq none|signs|sinkhorn|heq]\n"
        "                             [--hessian-dir PATH] [--damp 0.01]\n"
        "                             [--stage all|gu|down] [--merge-gu FILE] [--out-shard FILE]\n"
        "                             [--polish | --no-polish] [--polish-su | --no-polish-su]\n"
        "                             [--max-experts N] [--trace FILE] [--skip-existing]\n");
}

static std::string resolve_moe_hessian_key(const HessianStore& hstore, int layer_idx, int e, int p) {
    if (!hstore.loaded) return "";
    static const char* kProj[3] = {"gate", "up", "down"};
    char buf[128];
    if (e >= 0) {
        snprintf(buf, sizeof(buf), "L%02d.e%03d.%s", layer_idx, e, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "e%03d.%s", e, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        if (p == 0 || p == 1) {
            snprintf(buf, sizeof(buf), "L%02d.e%03d.gate_up", layer_idx, e);
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "e%03d.gate_up", e);
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "L%02d.e%03d.w13", layer_idx, e);
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "e%03d.w13", e);
            if (hstore.st.has(buf)) return buf;
        } else {
            snprintf(buf, sizeof(buf), "L%02d.e%03d.w2", layer_idx, e);
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "e%03d.w2", e);
            if (hstore.st.has(buf)) return buf;
        }
        const char* ltag = (p == 2) ? "down" : "gate_up";
        snprintf(buf, sizeof(buf), "L%02d.layer.%s", layer_idx, ltag);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "layer.%s", ltag);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "L%02d.%s", layer_idx, ltag);
        if (hstore.st.has(buf)) return buf;
    } else {
        snprintf(buf, sizeof(buf), "L%02d.shared.%s", layer_idx, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "shared.%s", kProj[p]);
        if (hstore.st.has(buf)) return buf;
        if (p == 0 || p == 1) {
            snprintf(buf, sizeof(buf), "L%02d.shared.gate_up", layer_idx);
            if (hstore.st.has(buf)) return buf;
            if (hstore.st.has("shared.gate_up")) return "shared.gate_up";
            snprintf(buf, sizeof(buf), "L%02d.layer.gate_up", layer_idx);
            if (hstore.st.has(buf)) return buf;
            if (hstore.st.has("layer.gate_up")) return "layer.gate_up";
        }
    }
    return "";
}

int main(int argc, char** argv) {
    std::string model_path, out_dir, trace_path, rate_plan_path, hessian_path;
    std::string stage = "all", merge_gu_path, out_shard_path;
    std::string mode = "heat43525";
    std::string quality = "exact";
    std::string eq_mode = "signs";
    uint32_t default_r2 = 5u; // 2.5 bpw
    uint32_t shared_r2  = 8u; // 4.0 bpw
    uint32_t min_r2 = 3u, max_r2 = 10u;
    bool has_proj_bits = false;
    uint32_t proj_r2[3] = {5u, 5u, 5u};
    bool down_boost = false;
    bool mixed_rowblk = false;
    int polish_opt = -1;
    int polish_su_opt = -1;
    int l_start = -1, l_end = -1;
    int max_experts = 0;
    double damp_frac = 0.01;
    bool skip_existing = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--input" || a == "-m" || a == "-i") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "--out" || a == "--output" || a == "-o") && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--layers" && i + 2 < argc) { l_start = atoi(argv[++i]); l_end = atoi(argv[++i]); }
        else if (a == "--bits" && i + 1 < argc) {
            if (!parse_bits_to_rate_x2(argv[++i], default_r2)) { fprintf(stderr, "Invalid --bits\n"); return 2; }
        }
        else if (a == "--shared-bits" && i + 1 < argc) {
            if (!parse_bits_to_rate_x2(argv[++i], shared_r2)) { fprintf(stderr, "Invalid --shared-bits\n"); return 2; }
        }
        else if (a == "--min-bits" && i + 1 < argc) {
            if (!parse_bits_to_rate_x2(argv[++i], min_r2)) { fprintf(stderr, "Invalid --min-bits\n"); return 2; }
        }
        else if (a == "--max-bits" && i + 1 < argc) {
            if (!parse_bits_to_rate_x2(argv[++i], max_r2)) { fprintf(stderr, "Invalid --max-bits\n"); return 2; }
        }
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--proj-bits" && i + 1 < argc) {
            if (!parse_proj_bits(argv[++i], proj_r2)) { fprintf(stderr, "Invalid --proj-bits (want G,U,D)\n"); return 2; }
            has_proj_bits = true;
        }
        else if (a == "--down-boost") down_boost = true;
        else if (a == "--mixed-rowblk") mixed_rowblk = true;
        else if (a == "--rate-plan" && i + 1 < argc) rate_plan_path = argv[++i];
        else if ((a == "--hessian-dir" || a == "--hessians" || a == "--hessian") && i + 1 < argc) hessian_path = argv[++i];
        else if (a == "--damp" && i + 1 < argc) damp_frac = atof(argv[++i]);
        else if (a == "--stage" && i + 1 < argc) {
            stage = argv[++i];
            if (stage != "all" && stage != "gu" && stage != "down") { fprintf(stderr, "Invalid --stage\n"); return 2; }
        }
        else if (a == "--merge-gu" && i + 1 < argc) merge_gu_path = argv[++i];
        else if (a == "--out-shard" && i + 1 < argc) out_shard_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) { ++i; } // accepted for CLI parity
        else if (a == "--quality" && i + 1 < argc) {
            quality = argv[++i];
            if (quality != "exact" && quality != "fast") { fprintf(stderr, "Invalid --quality\n"); return 2; }
        }
        else if (a == "--eq" && i + 1 < argc) {
            eq_mode = argv[++i];
            if (eq_mode != "none" && eq_mode != "signs" && eq_mode != "sinkhorn" && eq_mode != "heq") {
                fprintf(stderr, "Invalid --eq\n"); return 2;
            }
        }
        else if (a == "--polish") polish_opt = 1;
        else if (a == "--no-polish") polish_opt = 0;
        else if (a == "--polish-su") polish_su_opt = 1;
        else if (a == "--no-polish-su") polish_su_opt = 0;
        else if (a == "--max-experts" && i + 1 < argc) max_experts = atoi(argv[++i]);
        else if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (a == "--skip-existing") skip_existing = true;
        else if (a == "-h" || a == "--help") { print_usage(stdout); return 0; }
        else { fprintf(stderr, "Unknown arg '%s'\n", a.c_str()); print_usage(stderr); return 2; }
    }
    if (model_path.empty() || out_dir.empty()) { print_usage(stderr); return 2; }

    HessianStore hstore;
    if (!hessian_path.empty()) hstore.init(hessian_path);

    const bool has_su_sv = (eq_mode != "none");
    const bool is_fast = (quality == "fast");
    const bool do_polish = (polish_opt == 1) || (polish_opt == -1 && (eq_mode == "sinkhorn" || eq_mode == "heq" || hstore.loaded));

    RatePlan rplan;
    if (!rate_plan_path.empty()) rplan = load_rate_plan_json(rate_plan_path);

    MoeShardCache cache;
    cache.init(model_path);

    std::vector<int> layers;
    if (l_start >= 0 && l_end >= l_start) {
        for (int l = l_start; l <= l_end; ++l) layers.push_back(l);
    } else {
        layers = discover_moe_layers(cache);
    }
    if (layers.empty()) { fprintf(stderr, "No MoE layers discovered in %s\n", model_path.c_str()); return 1; }

    std::vector<MoeLayerDesc> descs;
    size_t max_elems = 128ull * 128ull;
    uint32_t max_pad_R = 128u;
    int max_n_exp_any = 0;
    for (int l : layers) {
        MoeLayerDesc d;
        if (!detect_moe_layer(cache, l, d)) continue;
        uint32_t pad_H = ((d.H + 127u) / 128u) * 128u;
        uint32_t pad_I = ((d.I + 127u) / 128u) * 128u;
        max_elems = std::max(max_elems, (size_t)pad_H * pad_I);
        max_pad_R = std::max({max_pad_R, pad_H, pad_I});
        if (d.has_shared) {
            uint32_t pad_SI = ((d.shared_I + 127u) / 128u) * 128u;
            max_elems = std::max(max_elems, (size_t)pad_H * pad_SI);
            max_pad_R = std::max(max_pad_R, pad_SI);
        }
        max_n_exp_any = std::max(max_n_exp_any, d.n_experts);
        descs.push_back(std::move(d));
    }
    cache.evict_all();
    if (descs.empty()) { fprintf(stderr, "No supported MoE layers in requested range\n"); return 1; }

    auto trace_ranks = trace_path.empty()
        ? std::map<int, std::vector<int>>{}
        : load_moe_trace_ranks(trace_path, max_n_exp_any);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const uint32_t min_ke = tfq5::rate_k_even(min_r2);
    const bool can_dyn64k = (!is_fast && prop.sharedMemPerBlockOptin >= 65536);
    if (can_dyn64k) {
        CUDA_CHECK(cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    }

    fs::create_directories(out_dir);
    tfq5::PwV5Tables pwv5{};
    tfq5::build_canonical_pwv5(pwv5);
    std::string tbl_path = (fs::path(out_dir) / "pw_v5_tables.bin").string();
    if (!tfq5::write_pwv5_file(tbl_path, pwv5)) { fprintf(stderr, "Failed writing %s\n", tbl_path.c_str()); return 1; }

    __half* d_lut = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_lut, sizeof(pwv5.lut_fp16)));
    CUDA_CHECK(cudaMemcpy(d_lut, pwv5.lut_fp16, sizeof(pwv5.lut_fp16), cudaMemcpyHostToDevice));

    const size_t MAX_BLK   = max_elems / 16384ull;
    const size_t MAX_TILES = MAX_BLK * 64ull;
    const uint32_t max_bp_stride = 65536u >> min_ke;
    const uint32_t max_tw = tfq5::tile_u32_words(max_r2);
    const size_t max_per_tile_bp = is_fast ? (256ull * 1024ull * sizeof(uint16_t)) : (255ull * (size_t)max_bp_stride);
    const size_t bp_cap = std::min<size_t>(512ull << 20, MAX_TILES * max_per_tile_bp);
    const uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(MAX_TILES, bp_cap / max_per_tile_bp));
    const bool need_cost_scratch = (!is_fast && (min_ke < 2u || (min_ke == 2u && !can_dyn64k)));
    const size_t max_hw_tiles = std::max<size_t>(vit_batch, (size_t)(max_pad_R / 16u));

    float *d_in = nullptr, *d_tmp = nullptr, *d_rot = nullptr, *d_ss = nullptr;
    float *d_tiles = nullptr, *d_drift = nullptr, *d_hw = nullptr, *d_qout = nullptr, *d_stats = nullptr, *d_red_c = nullptr;
    __half *d_sc = nullptr, *d_cost = nullptr;
    uint8_t* d_bp = nullptr;
    uint32_t *d_wout = nullptr, *d_red_s = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_in,    max_elems * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_tmp,   max_elems * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_rot,   max_elems * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_ss,    MAX_BLK * 128ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_sc,    MAX_BLK * 2ull));
    CUDA_CHECK(cudaMalloc((void**)&d_tiles, MAX_TILES * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_drift, MAX_TILES * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_hw,    max_hw_tiles * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_bp,    (size_t)vit_batch * max_per_tile_bp));
    CUDA_CHECK(cudaMalloc((void**)&d_wout,  (size_t)vit_batch * max_tw * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_qout,  (size_t)vit_batch * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_stats, (size_t)vit_batch * 3ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_red_c, (size_t)vit_batch * 8ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_red_s, (size_t)vit_batch * 8ull * 4ull));
    if (need_cost_scratch) {
        CUDA_CHECK(cudaMalloc((void**)&d_cost, (size_t)vit_batch * 2ull * max_bp_stride * 2ull));
    }

    auto run_viterbi_batch = [&](uint32_t r2_cur, uint32_t n_tiles, uint32_t tile_off_elems, uint32_t hw_off_elems, uint32_t drift_off, bool use_hw, bool write_q) {
        const uint32_t ke = tfq5::rate_k_even(r2_cur);
        const uint32_t ko = tfq5::rate_k_odd(r2_cur);
        const uint32_t bp_stride = 65536u >> ke;
        const float* tptr = d_tiles + (size_t)tile_off_elems;
        const float* hptr = d_hw + (size_t)hw_off_elems;
        const float* dptr = d_drift + (size_t)drift_off;
        uint32_t uhw = use_hw ? 1u : 0u;
        uint32_t wq  = write_q ? 1u : 0u;
        if (is_fast) {
            tfq5_viterbi_beam1024_k<<<n_tiles, 256>>>(
                tptr, hptr, d_lut, reinterpret_cast<uint16_t*>(d_bp), d_wout, d_qout, d_stats,
                n_tiles, ke, ko, r2_cur, uhw, wq
            );
        } else if (ke >= 4u) {
            tfq5_viterbi_exact_smem_k<4096u><<<n_tiles, 256>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, uhw, wq, bp_stride
            );
        } else if (ke == 3u) {
            tfq5_viterbi_exact_smem_k<8192u><<<n_tiles, 256>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, uhw, wq, bp_stride
            );
        } else if (ke == 2u && can_dyn64k) {
            tfq5_viterbi_exact_dyn_k<<<n_tiles, 256, 65536>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, uhw, wq, bp_stride
            );
        } else {
            tfq5_viterbi_exact_dev_k<<<n_tiles, 256>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, d_cost,
                n_tiles, ke, ko, r2_cur, uhw, wq, bp_stride
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    float fp8_lut[256];
    build_fp8_e4m3_lut(fp8_lut);

    for (const auto& d : descs) {
        char shard_fn[64];
        if (stage == "gu") snprintf(shard_fn, sizeof(shard_fn), "moe_L%02d_gu.tffp5", d.layer_idx);
        else snprintf(shard_fn, sizeof(shard_fn), "moe_L%02d.tffp5", d.layer_idx);
        std::string out_path = !out_shard_path.empty() ? out_shard_path : (fs::path(out_dir) / shard_fn).string();
        if (skip_existing && tfp5_shard_exists_valid(out_path)) {
            printf("L%02d: skipping existing %s\n", d.layer_idx, out_path.c_str());
            continue;
        }
        auto t_lyr = std::chrono::steady_clock::now();

        LoadedTfp5Shard gu_shard;
        std::map<std::string, size_t> gu_index;
        if (stage == "down" && !merge_gu_path.empty()) {
            if (!read_tfp5_shard(merge_gu_path, gu_shard)) {
                fprintf(stderr, "Failed reading --merge-gu shard: %s\n", merge_gu_path.c_str());
                return 1;
            }
            for (size_t i = 0; i < gu_shard.metas.size(); ++i) gu_index[std::string(gu_shard.metas[i].name)] = i;
        }

        bool used_router = false;
        std::vector<int> ranks;
        if (trace_ranks.count(d.layer_idx)) ranks = trace_ranks[d.layer_idx];
        else ranks = rank_moe_experts_datafree(cache, d, &used_router);

        const int n_exp_run = (max_experts > 0 && max_experts < d.n_experts) ? max_experts : d.n_experts;

        std::vector<tfq5::Tfp5TensorMeta> metas;
        std::vector<uint16_t> all_scales;
        std::vector<uint16_t> all_su_sv;
        std::vector<uint32_t> all_words;
        std::vector<uint8_t>  all_block_meta;
        std::vector<uint64_t> rel_bmeta_offs;

        double tier_snr_sum[11] = {};
        int    tier_snr_cnt[11] = {};
        double mixed_snr_sum = 0.0;
        int    mixed_cnt = 0;
        uint64_t tot_pad_elems = 0;
        double weighted_bpw_sum = 0.0;
        PolishStats layer_ps{};
        int n_ldlq_mats = 0;

        std::vector<float> W_orig, W_eq, host_rot;
        std::vector<float> host_tiles, host_hw, host_drift, host_qout;
        std::vector<uint32_t> host_wout;

        auto quantize_one_matrix = [&](
            const std::string& tname,
            uint32_t orig_R, uint32_t orig_C,
            uint32_t pad_R, uint32_t pad_C,
            const std::vector<float>& W_src,
            const TensorRateSpec& spec,
            const std::vector<double>* H_raw_opt,
            const PreparedHessian* ph_cached
        ) {
            const uint32_t n_br = pad_R / 128u;
            const uint32_t n_bc = pad_C / 128u;
            const uint32_t n_blk = n_br * n_bc;

            std::vector<uint16_t> su_f16, sv_f16;
            std::vector<float> su_f32, sv_f32;
            if (eq_mode == "heq" && H_raw_opt != nullptr) {
                compute_equilibration_hessian(W_src.data(), H_raw_opt->data(), orig_R, orig_C, pad_R, pad_C, su_f16, sv_f16, su_f32, sv_f32);
            } else {
                std::string eff_eq = (eq_mode == "heq") ? "sinkhorn" : eq_mode;
                compute_equilibration_from_f32(W_src.data(), orig_R, orig_C, pad_R, pad_C, eff_eq, su_f16, sv_f16, su_f32, sv_f32);
            }

            PreparedHessian ph_local;
            const PreparedHessian* ph_ptr = nullptr;
            if (ph_cached != nullptr && eq_mode != "sinkhorn" && eq_mode != "heq") {
                ph_ptr = ph_cached;
            } else if (H_raw_opt != nullptr) {
                prepare_rotated_hessian(*H_raw_opt, su_f32, pad_C, ph_local, damp_frac);
                ph_ptr = &ph_local;
            }
            const bool use_ldlq = (ph_ptr != nullptr);
            if (use_ldlq) n_ldlq_mats++;

            tfq5::Tfp5TensorMeta m{};
            std::strncpy(m.name, tname.c_str(), sizeof(m.name) - 1);
            m.R          = pad_R;
            m.C          = pad_C;
            m.orig_R     = orig_R;
            m.orig_C     = orig_C;
            m.rate_x2    = spec.mixed_rowblk ? 0u : spec.uniform_rate_x2;
            m.flags      = (has_su_sv ? (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV) : 0u)
                         | (spec.mixed_rowblk ? tfq5::FLAG_PER_ROWBLK_RATE : 0u);
            m.sc_off     = (uint32_t)all_scales.size();
            m.su_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
            if (has_su_sv) all_su_sv.insert(all_su_sv.end(), su_f16.begin(), su_f16.end());
            m.sv_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
            if (has_su_sv) all_su_sv.insert(all_su_sv.end(), sv_f16.begin(), sv_f16.end());
            m.word_off   = (uint64_t)all_words.size();
            m.word_count = spec.total_words;
            m.block_meta_off = 0ull;

            if (spec.mixed_rowblk) {
                uint64_t rel_off = (uint64_t)all_block_meta.size();
                uint64_t bm_bytes = tfq5::rowblk_meta_bytes(n_br);
                all_block_meta.resize(all_block_meta.size() + (size_t)bm_bytes, 0u);
                tfq5::write_rowblk_meta(spec.rowblk_rates.data(), n_br, n_bc, &all_block_meta[(size_t)rel_off]);
                rel_bmeta_offs.push_back(rel_off);
            } else {
                rel_bmeta_offs.push_back(UINT64_MAX);
            }

            all_scales.resize(all_scales.size() + n_blk, 0u);
            all_words.resize(all_words.size() + spec.total_words, 0u);

            W_eq = W_src;
            if (has_su_sv) {
                for (uint32_t r = 0; r < pad_R; ++r) {
                    double sv = (double)sv_f32[r];
                    float* row = W_eq.data() + (size_t)r * pad_C;
                    for (uint32_t c = 0; c < pad_C; ++c) row[c] = (float)((double)row[c] / (sv * (double)su_f32[c]));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_in, W_eq.data(), W_eq.size() * sizeof(float), cudaMemcpyHostToDevice));

            tfq5_row_fwht_k<<<dim3(n_bc, pad_R), 32>>>(d_in, d_tmp, pad_R, pad_C);
            tfq5_col_fwht_ss_k<<<dim3(pad_C, n_br), 32>>>(d_tmp, d_rot, d_ss, pad_R, pad_C);
            if (!spec.mixed_rowblk) {
                uint32_t r2 = spec.uniform_rate_x2;
                tfq5_finalize_scales_k<<<n_blk, 32>>>(d_ss, d_sc, n_blk, tfq5::optimal_cb_scale(r2));
                if (!use_ldlq) {
                    tfq5_extract_tiles_k<<<n_blk * 64u, 256>>>(d_rot, d_sc, d_tiles, d_drift, pad_R, pad_C, rate_mse_factor(r2));
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<uint16_t> sc_init(n_blk);
            if (!spec.mixed_rowblk) {
                CUDA_CHECK(cudaMemcpy(sc_init.data(), d_sc, (size_t)n_blk * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            }
            double tot_sig = 0.0, tot_err = 0.0;

            if (!use_ldlq) {
                if (!spec.mixed_rowblk) {
                    const uint32_t r2 = spec.uniform_rate_x2;
                    const uint32_t tw = tfq5::tile_u32_words(r2);
                    const uint32_t total_tiles = n_blk * 64u;
                    std::vector<float> all_stats((size_t)total_tiles * 3ull);
                    for (uint32_t t0 = 0; t0 < total_tiles; t0 += vit_batch) {
                        uint32_t nt = std::min(vit_batch, total_tiles - t0);
                        run_viterbi_batch(r2, nt, t0 * 256u, 0u, t0, false, false);
                        CUDA_CHECK(cudaMemcpy(&all_words[m.word_off + (uint64_t)t0 * tw], d_wout, (size_t)nt * tw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&all_stats[(size_t)t0 * 3ull], d_stats, (size_t)nt * 3ull * sizeof(float), cudaMemcpyDeviceToHost));
                    }
                    for (uint32_t bi = 0; bi < n_blk; ++bi) {
                        float s_init = tfq5::f16_bits_to_f32(sc_init[bi]);
                        double sum_xx = 0.0, sum_xq = 0.0, sum_qq = 0.0;
                        for (uint32_t t = 0; t < 64u; ++t) {
                            size_t off = ((size_t)bi * 64ull + t) * 3ull;
                            sum_xx += (double)all_stats[off + 0];
                            sum_xq += (double)all_stats[off + 1];
                            sum_qq += (double)all_stats[off + 2];
                        }
                        uint16_t sc_fin_u16 = sc_init[bi];
                        if (s_init > 0.0f && sum_qq > 1e-18 && sum_xq > 0.0) {
                            double s_opt = (double)s_init * (sum_xq / sum_qq);
                            if (std::isfinite(s_opt) && s_opt > 0.0)
                                sc_fin_u16 = tfq5::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                        }
                        all_scales[m.sc_off + bi] = sc_fin_u16;
                        double si = (double)s_init;
                        double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                        tot_sig += si * si * sum_xx;
                        tot_err += std::max(si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq, 0.0);
                    }
                } else {
                    const uint32_t rb_tiles = n_bc * 64u;
                    std::vector<float> rb_stats((size_t)rb_tiles * 3ull);
                    for (uint32_t br = 0; br < n_br; ++br) {
                        const uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                        const uint32_t tw = tfq5::tile_u32_words(r2);
                        tfq5_finalize_scales_k<<<n_bc, 32>>>(d_ss + (size_t)br * n_bc * 128ull, d_sc, n_bc, tfq5::optimal_cb_scale(r2));
                        tfq5_extract_tiles_k<<<rb_tiles, 256>>>(d_rot + (size_t)br * 128ull * pad_C, d_sc, d_tiles, d_drift, 128u, pad_C, rate_mse_factor(r2));
                        CUDA_CHECK(cudaDeviceSynchronize());
                        CUDA_CHECK(cudaMemcpy(&sc_init[(size_t)br * n_bc], d_sc, (size_t)n_bc * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        const uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br];
                        for (uint32_t t0 = 0; t0 < rb_tiles; t0 += vit_batch) {
                            uint32_t nt = std::min(vit_batch, rb_tiles - t0);
                            run_viterbi_batch(r2, nt, t0 * 256u, 0u, t0, false, false);
                            CUDA_CHECK(cudaMemcpy(&all_words[rb_w_base + (uint64_t)t0 * tw], d_wout, (size_t)nt * tw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                            CUDA_CHECK(cudaMemcpy(&rb_stats[(size_t)t0 * 3ull], d_stats, (size_t)nt * 3ull * sizeof(float), cudaMemcpyDeviceToHost));
                        }
                        for (uint32_t bc = 0; bc < n_bc; ++bc) {
                            float s_init = tfq5::f16_bits_to_f32(sc_init[(size_t)br * n_bc + bc]);
                            double sum_xx = 0.0, sum_xq = 0.0, sum_qq = 0.0;
                            for (uint32_t t = 0; t < 64u; ++t) {
                                size_t off = ((size_t)bc * 64ull + t) * 3ull;
                                sum_xx += (double)rb_stats[off + 0];
                                sum_xq += (double)rb_stats[off + 1];
                                sum_qq += (double)rb_stats[off + 2];
                            }
                            uint16_t sc_fin_u16 = sc_init[(size_t)br * n_bc + bc];
                            if (s_init > 0.0f && sum_qq > 1e-18 && sum_xq > 0.0) {
                                double s_opt = (double)s_init * (sum_xq / sum_qq);
                                if (std::isfinite(s_opt) && s_opt > 0.0)
                                    sc_fin_u16 = tfq5::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                            }
                            all_scales[m.sc_off + (size_t)br * n_bc + bc] = sc_fin_u16;
                            double si = (double)s_init;
                            double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                            tot_sig += si * si * sum_xx;
                            tot_err += std::max(si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq, 0.0);
                        }
                    }
                }
            } else {
                const PreparedHessian& ph = *ph_ptr;
                if (spec.mixed_rowblk) {
                    for (uint32_t br = 0; br < n_br; ++br) {
                        uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                        tfq5_finalize_scales_k<<<n_bc, 32>>>(d_ss + (size_t)br * n_bc * 128ull, d_sc, n_bc, tfq5::optimal_cb_scale(r2));
                        CUDA_CHECK(cudaDeviceSynchronize());
                        CUDA_CHECK(cudaMemcpy(&sc_init[(size_t)br * n_bc], d_sc, (size_t)n_bc * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    }
                }

                std::vector<uint32_t> active_rates;
                std::vector<uint32_t> rate_brs[11];
                for (uint32_t br = 0; br < n_br; ++br) {
                    uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                    if (rate_brs[r2].empty()) active_rates.push_back(r2);
                    rate_brs[r2].push_back(br);
                }
                std::sort(active_rates.begin(), active_rates.end());

                host_rot.resize((size_t)pad_R * pad_C);
                CUDA_CHECK(cudaMemcpy(host_rot.data(), d_rot, host_rot.size() * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<double> E((size_t)pad_R * pad_C, 0.0);
                std::vector<float> Q_blk((size_t)pad_R * 128ull, 0.0f);
                std::vector<double> EG((size_t)pad_R * 16ull, 0.0);
                std::vector<double> G;
                host_tiles.resize((size_t)n_br * 8ull * 256ull);
                host_hw.resize((size_t)n_br * 8ull * 256ull);
                host_drift.resize((size_t)n_br * 8ull);

                for (int bc_i = (int)n_bc - 1; bc_i >= 0; --bc_i) {
                    const uint32_t bc = (uint32_t)bc_i;
                    std::fill(Q_blk.begin(), Q_blk.end(), 0.0f);

                    for (int tc8_i = 7; tc8_i >= 0; --tc8_i) {
                        const uint32_t tc8 = (uint32_t)tc8_i;
                        const uint32_t c0 = bc * 128u + tc8 * 16u;
                        const uint32_t rem_c = pad_C - (c0 + 16u);
                        if (rem_c > 0u) {
                            double inv16[16][16];
                            invert_lower16(ph.C_chol.data(), pad_C, c0, inv16);
                            G.assign((size_t)rem_c * 16ull, 0.0);
                            for (uint32_t k = 0; k < rem_c; ++k) {
                                const double* ck = &ph.C_chol[(size_t)(c0 + 16u + k) * pad_C + c0];
                                for (uint32_t jj = 0; jj < 16u; ++jj) {
                                    double s = 0.0;
                                    for (uint32_t m_i = jj; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][jj];
                                    G[(size_t)k * 16ull + jj] = s;
                                }
                            }
                            ldlq_matmul_EG(E.data(), pad_R, pad_C, c0, G.data(), EG.data());
                        } else {
                            std::fill(EG.begin(), EG.end(), 0.0);
                        }

                        for (uint32_t r2 : active_rates) {
                            const uint32_t tw = tfq5::tile_u32_words(r2);
                            const float rmse = rate_mse_factor(r2);
                            const auto& brs = rate_brs[r2];
                            const uint32_t n_tiles_grp = (uint32_t)brs.size() * 8u;

                            for (uint32_t gi = 0; gi < n_tiles_grp; ++gi) {
                                uint32_t br = brs[gi / 8u];
                                uint32_t tr8 = gi % 8u;
                                uint32_t bi = br * n_bc + bc;
                                float sc = tfq5::f16_bits_to_f32(sc_init[bi]);
                                float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

                                float w_tilde[16][16];
                                for (uint32_t rr = 0; rr < 16u; ++rr) {
                                    uint32_t r = (br * 8u + tr8) * 16u + rr;
                                    const float* wrow = host_rot.data() + (size_t)r * pad_C + c0;
                                    const double* egrow = &EG[(size_t)r * 16ull];
                                    for (uint32_t cc = 0; cc < 16u; ++cc) w_tilde[rr][cc] = (float)((double)wrow[cc] + egrow[cc]);
                                }
                                double e_sum = 0.0;
                                for (uint32_t p = 0; p < 256u; ++p) {
                                    uint32_t l = p >> 3, jj = p & 7u;
                                    uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                    uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                    float xv = w_tilde[out_r][in_c] * inv_sc;
                                    float hw = ph.h_col[c0 + in_c];
                                    host_tiles[(size_t)gi * 256ull + p] = xv;
                                    host_hw[(size_t)gi * 256ull + p] = hw;
                                    e_sum += (double)hw * (double)xv * (double)xv;
                                }
                                host_drift[gi] = (float)((e_sum / 256.0) * (double)rmse);
                            }

                            CUDA_CHECK(cudaMemcpy(d_tiles, host_tiles.data(), (size_t)n_tiles_grp * 256ull * sizeof(float), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_hw,    host_hw.data(),    (size_t)n_tiles_grp * 256ull * sizeof(float), cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_drift, host_drift.data(), (size_t)n_tiles_grp * sizeof(float), cudaMemcpyHostToDevice));

                            for (uint32_t t0 = 0; t0 < n_tiles_grp; t0 += vit_batch) {
                                uint32_t nt = std::min(vit_batch, n_tiles_grp - t0);
                                run_viterbi_batch(r2, nt, t0 * 256u, t0 * 256u, t0, true, true);
                                host_wout.resize((size_t)nt * tw);
                                host_qout.resize((size_t)nt * 256ull);
                                CUDA_CHECK(cudaMemcpy(host_wout.data(), d_wout, host_wout.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(host_qout.data(), d_qout, host_qout.size() * sizeof(float), cudaMemcpyDeviceToHost));
                                for (uint32_t dt = 0; dt < nt; ++dt) {
                                    uint32_t gi = t0 + dt;
                                    uint32_t br = brs[gi / 8u];
                                    uint32_t tr8 = gi % 8u;
                                    uint32_t bi = br * n_bc + bc;
                                    double sc = (double)tfq5::f16_bits_to_f32(sc_init[bi]);
                                    uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br];
                                    uint64_t dst_w = rb_w_base + ((uint64_t)bc * 64ull + 8ull * tc8 + tr8) * tw;
                                    std::memcpy(&all_words[(size_t)dst_w], &host_wout[(size_t)dt * tw], tw * sizeof(uint32_t));
                                    for (uint32_t p = 0; p < 256u; ++p) {
                                        uint32_t l = p >> 3, jj = p & 7u;
                                        uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                        uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                        uint32_t r = (br * 8u + tr8) * 16u + out_r;
                                        float qv = host_qout[(size_t)dt * 256ull + p];
                                        Q_blk[(size_t)r * 128ull + tc8 * 16u + in_c] = qv;
                                        E[(size_t)r * pad_C + c0 + in_c] = (double)host_rot[(size_t)r * pad_C + c0 + in_c] - sc * (double)qv;
                                    }
                                }
                            }
                        }
                    }

                    ldlq_refit_block_scales_H(
                        host_rot.data(), Q_blk.data(), E.data(), ph.H_rot.data(),
                        pad_R, pad_C, bc, sc_init.data(), &all_scales[m.sc_off], tot_sig, tot_err
                    );
                }
            }

            PolishStats ps{};
            const bool do_polish_su = (polish_su_opt == 1) || (polish_su_opt < 0 && do_polish && use_ldlq && has_su_sv);
            if (do_polish) {
                polish_chunk_2step(
                    W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                    has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                    all_scales, m.sc_off, all_words, m.word_off,
                    use_ldlq ? ph_ptr->H_raw.data() : nullptr, ps
                );
                if (do_polish_su && use_ldlq && has_su_sv) {
                    if (polish_su_exact_H(
                            W_src.data(), pad_R, orig_R, pad_C, spec, pwv5,
                            has_su_sv, su_f16, su_f32, sv_f32,
                            &all_scales[m.sc_off], &all_words[m.word_off], ph_ptr->H_raw.data())) {
                        std::memcpy(&all_su_sv[m.su_off], su_f16.data(), su_f16.size() * sizeof(uint16_t));
                        PolishStats ps2{};
                        polish_chunk_2step(
                            W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                            has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                            all_scales, m.sc_off, all_words, m.word_off,
                            ph_ptr->H_raw.data(), ps2
                        );
                        ps.err_frob_after = ps2.err_frob_after;
                        ps.err_h_after = ps2.err_h_after;
                    }
                }
                if (has_su_sv) {
                    std::memcpy(&all_su_sv[m.sv_off], sv_f16.data(), sv_f16.size() * sizeof(uint16_t));
                }
                layer_ps.sig_frob        += ps.sig_frob;
                layer_ps.err_frob_before += ps.err_frob_before;
                layer_ps.err_frob_after  += ps.err_frob_after;
                layer_ps.sig_h           += ps.sig_h;
                layer_ps.err_h_before    += ps.err_h_before;
                layer_ps.err_h_after     += ps.err_h_after;
                if (ps.has_h) layer_ps.has_h = true;
            }

            m.weight_xxh64 = tfq_xxh64::hash(&all_words[m.word_off], (size_t)(m.word_count * sizeof(uint32_t)));
            float snr = do_polish
                ? (float)ps.snr_after_db()
                : ((tot_sig > 0.0) ? (float)(10.0 * std::log10(tot_sig / std::max(tot_err, 1e-18))) : 0.0f);
            m.snr_db = snr;
            metas.push_back(m);

            if (spec.mixed_rowblk) { mixed_snr_sum += snr; mixed_cnt++; }
            else { tier_snr_sum[spec.uniform_rate_x2] += snr; tier_snr_cnt[spec.uniform_rate_x2]++; }
            uint64_t pe = (uint64_t)pad_R * (uint64_t)pad_C;
            tot_pad_elems += pe;
            weighted_bpw_sum += spec.avg_bpw() * (double)pe;
        };

        auto append_from_gu_shard = [&](const std::string& tnm) {
            auto it = gu_index.find(tnm);
            if (it == gu_index.end()) {
                fprintf(stderr, "Missing '%s' in --merge-gu shard %s\n", tnm.c_str(), merge_gu_path.c_str());
                std::exit(1);
            }
            size_t idx = it->second;
            tfq5::Tfp5TensorMeta m = gu_shard.metas[idx];
            uint32_t n_blk = (m.R / 128u) * (m.C / 128u);
            uint32_t old_sc_off = m.sc_off, old_su_off = m.su_off, old_sv_off = m.sv_off;
            uint64_t old_w_off = m.word_off;
            m.sc_off = (uint32_t)all_scales.size();
            all_scales.insert(all_scales.end(), gu_shard.scales.begin() + old_sc_off, gu_shard.scales.begin() + old_sc_off + n_blk);
            if ((m.flags & tfq5::FLAG_HAS_SU) && old_su_off != tfq5::NO_VEC) {
                m.su_off = (uint32_t)all_su_sv.size();
                all_su_sv.insert(all_su_sv.end(), gu_shard.su_sv.begin() + old_su_off, gu_shard.su_sv.begin() + old_su_off + m.C);
            } else m.su_off = tfq5::NO_VEC;
            if ((m.flags & tfq5::FLAG_HAS_SV) && old_sv_off != tfq5::NO_VEC) {
                m.sv_off = (uint32_t)all_su_sv.size();
                all_su_sv.insert(all_su_sv.end(), gu_shard.su_sv.begin() + old_sv_off, gu_shard.su_sv.begin() + old_sv_off + m.R);
            } else m.sv_off = tfq5::NO_VEC;
            m.word_off = (uint64_t)all_words.size();
            all_words.insert(all_words.end(), gu_shard.words.begin() + (size_t)old_w_off, gu_shard.words.begin() + (size_t)(old_w_off + m.word_count));
            if ((m.flags & tfq5::FLAG_PER_ROWBLK_RATE) && gu_shard.rel_bmeta_offs[idx] != UINT64_MAX) {
                uint64_t bm_bytes = tfq5::rowblk_meta_bytes(m.R / 128u);
                rel_bmeta_offs.push_back((uint64_t)all_block_meta.size());
                all_block_meta.insert(all_block_meta.end(),
                                      gu_shard.block_meta.begin() + (size_t)gu_shard.rel_bmeta_offs[idx],
                                      gu_shard.block_meta.begin() + (size_t)(gu_shard.rel_bmeta_offs[idx] + bm_bytes));
            } else rel_bmeta_offs.push_back(UINT64_MAX);
            metas.push_back(m);
            uint64_t pe = (uint64_t)m.R * (uint64_t)m.C;
            double bpw = (pe > 0) ? ((double)m.word_count * 32.0 / (double)pe) : 0.0;
            tot_pad_elems += pe;
            weighted_bpw_sum += bpw * (double)pe;
            if (m.rate_x2 >= 3u && m.rate_x2 <= 10u) { tier_snr_sum[m.rate_x2] += m.snr_db; tier_snr_cnt[m.rate_x2]++; }
            else { mixed_snr_sum += m.snr_db; mixed_cnt++; }
        };

        const uint32_t pad_H = ((d.H + 127u) / 128u) * 128u;
        const uint32_t pad_I = ((d.I + 127u) / 128u) * 128u;
        static const char* kProjOut[3] = {"gate", "up", "down"};
        std::vector<float> signs_su_H_f32(pad_H);
        for (uint32_t c = 0; c < pad_H; ++c)
            signs_su_H_f32[c] = tfq5::f16_bits_to_f32(tfq5::f32_to_f16_bits((float)det_sgn(0x12345678u, c)));

        std::vector<double> H_raw_gu, H_raw_down;
        PreparedHessian ph_gu_cached;

        for (int e = 0; e < n_exp_run; ++e) {
            uint32_t base_r2 = expert_rate_x2_for_mode(mode, ranks[e], d.n_experts, default_r2);
            bool has_h_gu = false, has_ph_gu = false;
            if (stage != "down" && hstore.loaded) {
                std::string hk_g = resolve_moe_hessian_key(hstore, d.layer_idx, e, 0);
                std::string hk_u = resolve_moe_hessian_key(hstore, d.layer_idx, e, 1);
                if (!hk_g.empty() && hk_g == hk_u && hstore.load_matrix(hk_g, d.H, pad_H, H_raw_gu)) {
                    has_h_gu = true;
                    if (eq_mode == "signs" || eq_mode == "none") {
                        std::vector<float> su_one(pad_H, 1.0f);
                        prepare_rotated_hessian(H_raw_gu, (eq_mode == "signs") ? signs_su_H_f32 : su_one, pad_H, ph_gu_cached, damp_frac);
                        has_ph_gu = true;
                    }
                }
            }
            for (int p = 0; p < 3; ++p) {
                if (!d.has_gate && p == 0) continue;
                char tnm[64], full_key[96];
                snprintf(tnm, sizeof(tnm), "e%03d.%s", e, kProjOut[p]);
                snprintf(full_key, sizeof(full_key), "L%02d.e%03d.%s", d.layer_idx, e, kProjOut[p]);
                if (stage == "gu" && p == 2) continue;
                if (stage == "down" && p != 2) {
                    if (!merge_gu_path.empty()) append_from_gu_shard(tnm);
                    continue;
                }
                uint32_t orig_R = (p == 2) ? d.H : d.I;
                uint32_t orig_C = (p == 2) ? d.I : d.H;
                uint32_t pad_R  = (p == 2) ? pad_H : pad_I;
                uint32_t pad_C  = (p == 2) ? pad_I : pad_H;
                unpack_moe_expert_proj_to_f32(cache, d, e, p, pad_R, pad_C, fp8_lut, W_orig);

                uint32_t target_r2 = has_proj_bits ? proj_r2[p] : base_r2;
                if (!has_proj_bits && down_boost && p == 2 && target_r2 < max_r2) target_r2 += 1u;
                target_r2 = std::min(max_r2, std::max(min_r2, target_r2));

                TensorRateSpec spec;
                const RatePlanEntry* rpe = rplan.lookup(full_key, tnm);
                if (rpe != nullptr) {
                    if (rpe->mixed_rowblk || (!rpe->rowblk_rates.empty() && rpe->rate_x2 == 0u))
                        spec = TensorRateSpec::make_mixed(pad_R, pad_C, rpe->rowblk_rates, rpe->mixed_rowblk);
                    else
                        spec = TensorRateSpec::make_uniform(pad_R, pad_C, rpe->rate_x2);
                } else {
                    spec = build_moe_proj_rate_spec(W_orig.data(), orig_R, orig_C, pad_R, pad_C, target_r2, mixed_rowblk, min_r2, max_r2);
                }

                const std::vector<double>* h_ptr = nullptr;
                const PreparedHessian* ph_ptr = nullptr;
                if (p != 2 && has_h_gu) {
                    h_ptr = &H_raw_gu;
                    if (has_ph_gu) ph_ptr = &ph_gu_cached;
                } else if (hstore.loaded) {
                    std::string hk = resolve_moe_hessian_key(hstore, d.layer_idx, e, p);
                    if (!hk.empty() && hstore.load_matrix(hk, orig_C, pad_C, H_raw_down)) h_ptr = &H_raw_down;
                }
                quantize_one_matrix(tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec, h_ptr, ph_ptr);
            }
        }

        if (d.has_shared && stage != "gu") {
            static const char* kShSrc[3] = {"gate_proj", "up_proj", "down_proj"};
            const uint32_t pad_SI = ((d.shared_I + 127u) / 128u) * 128u;
            std::vector<double> H_sh;
            for (int p = 0; p < 3; ++p) {
                uint32_t orig_R = (p == 2) ? d.H : d.shared_I;
                uint32_t orig_C = (p == 2) ? d.shared_I : d.H;
                uint32_t pad_R  = (p == 2) ? pad_H : pad_SI;
                uint32_t pad_C  = (p == 2) ? pad_SI : pad_H;
                std::string base = d.shared_pfx + "." + kShSrc[p];
                unpack_2d_tensor_to_f32(cache, base, orig_R, orig_C, pad_R, pad_C, fp8_lut, W_orig);
                char tnm[64];
                snprintf(tnm, sizeof(tnm), "shared.%s", kProjOut[p]);
                auto spec = build_moe_proj_rate_spec(W_orig.data(), orig_R, orig_C, pad_R, pad_C, shared_r2, mixed_rowblk, min_r2, max_r2);
                const std::vector<double>* h_ptr = nullptr;
                if (hstore.loaded) {
                    std::string hk = resolve_moe_hessian_key(hstore, d.layer_idx, -1, p);
                    if (!hk.empty() && hstore.load_matrix(hk, orig_C, pad_C, H_sh)) h_ptr = &H_sh;
                }
                quantize_one_matrix(tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec, h_ptr, nullptr);
            }
        }

        std::string tmp_path = out_path + ".tmp";
        uint64_t sz = write_tfp5_shard(tmp_path, metas, all_scales, all_su_sv, all_words, all_block_meta, rel_bmeta_offs);
        if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
            fprintf(stderr, "Failed rename %s -> %s\n", tmp_path.c_str(), out_path.c_str());
            return 1;
        }
        cache.evict_all();

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lyr).count();
        double avg_bpw = (tot_pad_elems > 0) ? (weighted_bpw_sum / (double)tot_pad_elems) : 0.0;
        printf("TFQ5 MoE CUDA L%02d (%s, E=%d/%d, H=%u I=%u%s, stg=%s, eq=%s%s%s) -> %s (%.2f MiB, avg=%.3f bpw) in %.2fs | SNR:",
               d.layer_idx, d.fmt_tag.c_str(), n_exp_run, d.n_experts, d.H, d.I,
               d.has_shared ? "+shared" : "", stage.c_str(), eq_mode.c_str(),
               n_ldlq_mats > 0 ? ", LDLQ-H" : "",
               do_polish ? ", polish2" : "",
               fs::path(out_path).filename().c_str(), sz / (double)(1ULL << 20), avg_bpw, dt);
        for (int r2 = 3; r2 <= 10; ++r2) {
            if (tier_snr_cnt[r2] > 0)
                printf(" %.1fb=%.2fdB(%d)", r2 * 0.5, tier_snr_sum[r2] / tier_snr_cnt[r2], tier_snr_cnt[r2]);
        }
        if (mixed_cnt > 0) printf(" mix=%.2fdB(%d)", mixed_snr_sum / mixed_cnt, mixed_cnt);
        if (layer_ps.has_h && layer_ps.sig_h > 0.0) {
            double h_red = (layer_ps.err_h_before > 0.0) ? 100.0 * (1.0 - layer_ps.err_h_after / layer_ps.err_h_before) : 0.0;
            printf(" | H-SNR=%.2fdB (relH=%.5f, polish -%.2f%%)",
                   layer_ps.h_snr_after_db(), layer_ps.err_h_after / layer_ps.sig_h, h_red);
        }
        printf("\n");
        fflush(stdout);
    }

    cudaFree(d_lut); cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_rot);
    cudaFree(d_ss); cudaFree(d_sc); cudaFree(d_tiles); cudaFree(d_drift);
    cudaFree(d_hw); cudaFree(d_bp); cudaFree(d_wout); cudaFree(d_qout);
    cudaFree(d_stats); cudaFree(d_red_c); cudaFree(d_red_s);
    if (d_cost) cudaFree(d_cost);
    return 0;
}
