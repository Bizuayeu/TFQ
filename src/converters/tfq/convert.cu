// ============================================================================
// TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis, 1.5..5.0 bpw)
// Model-Agnostic NVIDIA CUDA & AMD ROCm/HIP GPU Converter (v4.1)
//
// Compiled without fast-math / FMA contraction for 100% SHA-256 byte-identical
// pw_v5_tables.bin and .tffp5 shards with Apple Silicon Metal.
// ============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "tfq5_common.hpp"
#include "tfq5_conv_kernels.cuh"

namespace fs = std::filesystem;
using namespace tfq5_conv;

#ifdef TFQ5_HIP_BACKEND
#define TFQ5_GPU_BACKEND "HIP"
#define TFQ5_CONVERT_BIN "tfq5-convert-hip"
#else
#define TFQ5_GPU_BACKEND "CUDA"
#define TFQ5_CONVERT_BIN "tfq5-convert-cuda"
#endif

#define CUDA_CHECK(x) do { \
    cudaError_t e__ = (x); \
    if (e__ != cudaSuccess) { \
        fprintf(stderr, TFQ5_GPU_BACKEND " error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        std::exit(1); \
    } \
} while (0)

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: " TFQ5_CONVERT_BIN " --input DIR_OR_FILE --output DIR\n"
        "                         [--bits 1.5|2|2.5|3|3.5|4|4.5|5] [--quality exact|fast]\n"
        "                         [--eq none|signs|sinkhorn] [--hessian-dir DIR]\n"
        "                         [--rate-plan JSON] [--target-bpw F] [--target-gib F]\n"
        "                         [--mixed-rowblk] [--min-bits 1.5] [--max-bits 5.0]\n"
        "                         [--polish | --no-polish]\n"
        "                         [--head-bits 0|1.5..5] [--max-shard-gib 3.4]\n"
        "                         [--quantize-embed] [--quantize-vision] [--quantize-drafter]\n"
        "                         [--max-tensors N] [--dry-run]\n");
}

int main(int argc, char** argv) {
    tfq_generic::GenericOptions opt;
    opt.default_bits = 3;
    opt.head_bits = 0;
    uint32_t rate_x2 = 6u; // 3.0 bpw default
    uint32_t min_rate_x2 = 3u, max_rate_x2 = 10u;
    double target_bpw = 0.0, target_gib = 0.0;
    bool mixed_rowblk = false;
    std::string rate_plan_path;
    int polish_opt = -1; // -1 = auto (on for sinkhorn or hessian-dir), 0 = off, 1 = on
    std::string quality = "exact";
    std::string eq_mode = "signs";
    std::string hessian_dir;
    double max_shard_gib = 3.4;
    uint32_t max_tensors = 0u;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--input" || a == "--model" || a == "-m" || a == "-i") && i + 1 < argc) opt.model_dir = argv[++i];
        else if ((a == "--output" || a == "--out" || a == "-o") && i + 1 < argc) opt.out_dir = argv[++i];
        else if (a == "--bits" && i + 1 < argc) {
            std::string bv = argv[++i];
            if (!parse_bits_to_rate_x2(bv, rate_x2)) {
                fprintf(stderr, "tfq5-convert-cuda: invalid --bits '%s' (expected 1.5|2|2.5|3|3.5|4|4.5|5)\n", bv.c_str());
                return 2;
            }
        }
        else if (a == "--min-bits" && i + 1 < argc) {
            std::string bv = argv[++i];
            if (!parse_bits_to_rate_x2(bv, min_rate_x2)) {
                fprintf(stderr, "tfq5-convert-cuda: invalid --min-bits '%s'\n", bv.c_str());
                return 2;
            }
        }
        else if (a == "--max-bits" && i + 1 < argc) {
            std::string bv = argv[++i];
            if (!parse_bits_to_rate_x2(bv, max_rate_x2)) {
                fprintf(stderr, "tfq5-convert-cuda: invalid --max-bits '%s'\n", bv.c_str());
                return 2;
            }
        }
        else if (a == "--target-bpw" && i + 1 < argc) target_bpw = std::stod(argv[++i]);
        else if (a == "--target-gib" && i + 1 < argc) target_gib = std::stod(argv[++i]);
        else if (a == "--mixed-rowblk") mixed_rowblk = true;
        else if (a == "--rate-plan" && i + 1 < argc) rate_plan_path = argv[++i];
        else if (a == "--polish") polish_opt = 1;
        else if (a == "--no-polish") polish_opt = 0;
        else if (a == "--quality" && i + 1 < argc) {
            quality = argv[++i];
            if (quality != "exact" && quality != "fast") {
                fprintf(stderr, "tfq5-convert-cuda: invalid --quality '%s' (expected exact|fast)\n", quality.c_str());
                return 2;
            }
        }
        else if (a == "--eq" && i + 1 < argc) {
            eq_mode = argv[++i];
            if (eq_mode != "none" && eq_mode != "signs" && eq_mode != "sinkhorn") {
                fprintf(stderr, "tfq5-convert-cuda: invalid --eq '%s' (expected none|signs|sinkhorn)\n", eq_mode.c_str());
                return 2;
            }
        }
        else if (a == "--hessian-dir" && i + 1 < argc) hessian_dir = argv[++i];
        else if (a == "--head-bits" && i + 1 < argc) {
            std::string hv = argv[++i];
            if (hv == "0") opt.head_bits = 0u;
            else {
                uint32_t hr = 0u;
                if (!parse_bits_to_rate_x2(hv, hr)) {
                    fprintf(stderr, "tfq5-convert-cuda: invalid --head-bits '%s'\n", hv.c_str());
                    return 2;
                }
                opt.head_bits = hr;
            }
        }
        else if (a == "--max-shard-gib" && i + 1 < argc) max_shard_gib = std::stod(argv[++i]);
        else if (a == "--max-tensors" && i + 1 < argc) max_tensors = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--quantize-embed") opt.quantize_embed = true;
        else if (a == "--quantize-vision") opt.quantize_vision = true;
        else if (a == "--quantize-drafter") opt.quantize_drafter = true;
        else if (a == "--dry-run") opt.dry_run = true;
        else if (a == "-h" || a == "--help") { print_usage(stdout); return 0; }
        else {
            fprintf(stderr, "tfq5-convert-cuda: unknown argument '%s'\n", a.c_str());
            print_usage(stderr);
            return 2;
        }
    }
    if (opt.model_dir.empty() || opt.out_dir.empty()) {
        print_usage(stderr);
        return 2;
    }
    if (min_rate_x2 > max_rate_x2) {
        fprintf(stderr, "tfq5-convert-cuda: --min-bits exceeds --max-bits\n");
        return 2;
    }

    const bool has_su_sv = (eq_mode != "none");
    const bool is_fast = (quality == "fast");
    const uint64_t max_shard_bytes = (uint64_t)std::max(1.0 * (double)(1ULL << 20), max_shard_gib * (double)(1ULL << 30));

    tfq_generic::SafetensorsDir st;
    init_safetensors_input(st, opt.model_dir);
    opt.model_dir = st.dir;

    auto plan = tfq_generic::build_plan(st, opt);
    if (plan.jobs.empty()) {
        fprintf(stderr, "No quantizable 2D float tensors found\n");
        return 1;
    }
    if (max_tensors > 0u && plan.jobs.size() > max_tensors) {
        for (size_t i = max_tensors; i < plan.jobs.size(); ++i) {
            plan.residual_names.push_back(plan.jobs[i].weight_name);
            plan.residual_bytes += st.tensors.at(plan.jobs[i].weight_name).len;
        }
        plan.jobs.resize(max_tensors);
    }
    for (auto& j : plan.jobs) j.tfpn_name = make_tfp5_name(j.weight_name);

    HessianStore hstore;
    if (!hessian_dir.empty()) hstore.init(hessian_dir);

    const bool do_polish = (polish_opt == 1) || (polish_opt == -1 && (eq_mode == "sinkhorn" || hstore.loaded));

    std::vector<TensorRateSpec> rate_specs(plan.jobs.size());
    RatePlan rplan;
    if (!rate_plan_path.empty()) {
        rplan = load_rate_plan_json(rate_plan_path);
        for (size_t i = 0; i < plan.jobs.size(); ++i) {
            const auto& j = plan.jobs[i];
            const RatePlanEntry* e = rplan.lookup(j.weight_name, j.tfpn_name);
            if (e != nullptr) {
                if (e->mixed_rowblk || (!e->rowblk_rates.empty() && e->rate_x2 == 0u)) {
                    rate_specs[i] = TensorRateSpec::make_mixed(j.pad_R, j.pad_C, e->rowblk_rates, e->mixed_rowblk);
                } else if (tfq5::valid_rate_x2(e->rate_x2)) {
                    rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, e->rate_x2);
                } else {
                    rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, rate_x2);
                }
            } else {
                rate_specs[i] = TensorRateSpec::make_uniform(j.pad_R, j.pad_C, rate_x2);
            }
        }
    } else if (target_bpw > 0.0 || target_gib > 0.0) {
        auto ks = solve_tfq5_knapsack(
            st, plan.jobs, hstore, has_su_sv, mixed_rowblk, target_bpw, target_gib,
            min_rate_x2, max_rate_x2, rate_specs
        );
        printf("TFQ5 Knapsack (%s, hessian=%s): achieved=%.4f bpw, proxy distortion -%.2f%% vs uniform\n",
               mixed_rowblk ? "rowblk128" : "tensor",
               ks.hessian_used ? "yes" : "no",
               ks.achieved_bpw, ks.dist_reduction_pct);
    } else {
        for (size_t i = 0; i < plan.jobs.size(); ++i) {
            uint32_t r2_use = rate_x2;
            if (opt.head_bits > 0u && plan.jobs[i].weight_name.find("lm_head") != std::string::npos) {
                r2_use = opt.head_bits;
            }
            rate_specs[i] = TensorRateSpec::make_uniform(plan.jobs[i].pad_R, plan.jobs[i].pad_C, r2_use);
        }
    }

    uint64_t est_bytes = 0;
    uint32_t min_r2_used = 10u, max_r2_used = 3u;
    uint64_t tot_pad_elems = 0;
    double weighted_bpw_sum = 0.0;
    size_t n_mixed_tensors = 0;
    for (size_t i = 0; i < plan.jobs.size(); ++i) {
        auto& j = plan.jobs[i];
        const auto& sp = rate_specs[i];
        j.bits = sp.mixed_rowblk ? 0u : sp.uniform_rate_x2;
        est_bytes += tfp5_tensor_est_bytes(j.pad_R, j.pad_C, sp, has_su_sv);
        if (sp.mixed_rowblk) ++n_mixed_tensors;
        for (uint8_t r : sp.rowblk_rates) {
            min_r2_used = std::min(min_r2_used, (uint32_t)r);
            max_r2_used = std::max(max_r2_used, (uint32_t)r);
        }
        uint64_t pe = (uint64_t)j.pad_R * (uint64_t)j.pad_C;
        tot_pad_elems += pe;
        weighted_bpw_sum += sp.avg_bpw() * (double)pe;
    }
    double mean_bpw = (tot_pad_elems > 0) ? (weighted_bpw_sum / (double)tot_pad_elems) : (rate_x2 * 0.5);
    plan.tfq_bytes = est_bytes;
    auto shards = partition_tfq5_shards(plan.jobs, rate_specs, has_su_sv, max_shard_bytes);

    printf("TFQ5 (avg %.2f bpw, range %.1f..%.1f, mixed=%zu/%zu, quality=%s, eq=%s%s%s) Plan: %zu tensor(s) (%.3f GiB across %zu shard(s)) + %zu residual (%.3f GiB)\n",
           mean_bpw, min_r2_used * 0.5, max_r2_used * 0.5, n_mixed_tensors, plan.jobs.size(),
           quality.c_str(), eq_mode.c_str(),
           hstore.loaded ? ", LDLQ-H" : "",
           do_polish ? ", polish2" : "",
           plan.jobs.size(), est_bytes / (double)(1ULL << 30), shards.size(),
           plan.residual_names.size(), plan.residual_bytes / (double)(1ULL << 30));
    if (opt.dry_run) return 0;

    auto t_start = std::chrono::steady_clock::now();
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const uint32_t min_ke = tfq5::rate_k_even(min_r2_used);
#ifdef TFQ5_HIP_BACKEND
    const bool can_dyn64k = (!is_fast && prop.sharedMemPerBlock >= 65536);
#else
    const bool can_dyn64k = (!is_fast && prop.sharedMemPerBlockOptin >= 65536);
    if (can_dyn64k) {
        CUDA_CHECK(cudaFuncSetAttribute(tfq5_viterbi_exact_dyn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    }
#endif

    fs::create_directories(opt.out_dir);
    tfq5::PwV5Tables pwv5{};
    tfq5::build_canonical_pwv5(pwv5);
    std::string tbl_path = (fs::path(opt.out_dir) / "pw_v5_tables.bin").string();
    if (!tfq5::write_pwv5_file(tbl_path, pwv5)) {
        fprintf(stderr, "Failed writing %s\n", tbl_path.c_str());
        return 1;
    }

    __half* d_lut = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_lut, sizeof(pwv5.lut_fp16)));
    CUDA_CHECK(cudaMemcpy(d_lut, pwv5.lut_fp16, sizeof(pwv5.lut_fp16), cudaMemcpyHostToDevice));

    uint32_t max_pad_C = 128u, max_pad_R = 128u;
    for (const auto& j : plan.jobs) {
        max_pad_C = std::max(max_pad_C, j.pad_C);
        max_pad_R = std::max(max_pad_R, j.pad_R);
    }
    const uint32_t MAX_CHUNK_R = std::min(4096u, max_pad_R);
    const size_t MAX_ELEMS = (size_t)MAX_CHUNK_R * max_pad_C;
    const size_t MAX_BLK   = (size_t)(MAX_CHUNK_R / 128u) * (max_pad_C / 128u);
    const size_t MAX_TILES = MAX_BLK * 64ull;

    const uint32_t max_bp_stride = 65536u >> min_ke;
    const uint32_t max_tw = tfq5::tile_u32_words(max_r2_used);
    const size_t max_per_tile_bp = is_fast ? (256ull * 1024ull * sizeof(uint16_t)) : (255ull * (size_t)max_bp_stride);
    const size_t bp_cap = std::min<size_t>(512ull << 20, MAX_TILES * max_per_tile_bp);
    const uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(MAX_TILES, bp_cap / max_per_tile_bp));
    const bool need_cost_scratch = (!is_fast && (min_ke < 2u || (min_ke == 2u && !can_dyn64k)));
    const size_t max_hw_tiles = std::max<size_t>(vit_batch, MAX_CHUNK_R / 16u);

    float *d_in = nullptr, *d_tmp = nullptr, *d_rot = nullptr, *d_ss = nullptr;
    float *d_tiles = nullptr, *d_drift = nullptr, *d_hw = nullptr, *d_qout = nullptr, *d_stats = nullptr, *d_red_c = nullptr;
    __half *d_sc = nullptr, *d_cost = nullptr;
    uint8_t* d_bp = nullptr;
    uint32_t *d_wout = nullptr, *d_red_s = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_in,    MAX_ELEMS * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_tmp,   MAX_ELEMS * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_rot,   MAX_ELEMS * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_ss,    MAX_BLK * 128ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_sc,    MAX_BLK * 2ull));
    CUDA_CHECK(cudaMalloc((void**)&d_tiles, MAX_TILES * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_drift, MAX_TILES * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_hw,    max_hw_tiles * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_bp,    (size_t)vit_batch * max_per_tile_bp));
    CUDA_CHECK(cudaMalloc((void**)&d_wout,  (size_t)vit_batch * max_tw * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_qout,  (size_t)vit_batch * 256ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_stats, (size_t)vit_batch * 3ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_red_c, (size_t)vit_batch * 32ull * 4ull));
    CUDA_CHECK(cudaMalloc((void**)&d_red_s, (size_t)vit_batch * 32ull * 4ull));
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
        if (is_fast) {
            tfq5_viterbi_beam1024_k<<<n_tiles, 256>>>(
                tptr, hptr, d_lut, reinterpret_cast<uint16_t*>(d_bp), d_wout, d_qout, d_stats,
                n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u
            );
        } else if (ke >= 4u) {
            tfq5_viterbi_exact_smem_k<4096u><<<n_tiles, 512>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride
            );
        } else if (ke == 3u) {
            tfq5_viterbi_exact_smem_k<8192u><<<n_tiles, 1024>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride
            );
        } else if (ke == 2u && can_dyn64k) {
            tfq5_viterbi_exact_dyn_k<<<n_tiles, 1024, 65536>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s,
                n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride
            );
        } else {
            tfq5_viterbi_exact_dev_k<<<n_tiles, 1024>>>(
                tptr, hptr, dptr, d_lut, d_bp, d_wout, d_qout, d_stats, d_red_c, d_red_s, d_cost,
                n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride
            );
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    std::vector<float> host_chunk, orig_chunk;
    std::vector<std::string> shard_names;
    double snr_sum = 0.0;
    uint64_t total_written = 0;
    PolishStats global_polish{};

    for (size_t si = 0; si < shards.size(); ++si) {
        const auto& idxs = shards[si];
        std::vector<tfq5::Tfp5TensorMeta> metas;
        metas.reserve(idxs.size());
        std::vector<uint16_t> all_scales;
        std::vector<uint16_t> all_su_sv;
        std::vector<uint32_t> all_words;
        std::vector<uint8_t> all_block_meta;
        std::vector<uint64_t> rel_bmeta_offs;
        rel_bmeta_offs.reserve(idxs.size());

        for (size_t ji : idxs) {
            auto& j = plan.jobs[ji];
            const auto& spec = rate_specs[ji];
            const uint32_t R = j.pad_R, C = j.pad_C;
            const uint32_t n_br_tot = R / 128u;
            const uint32_t n_bc = C / 128u;
            const uint32_t n_sc_tot = n_br_tot * n_bc;
            const uint64_t n_w_tot = spec.total_words;

            std::vector<uint16_t> su_f16, sv_f16;
            std::vector<float> su_f32, sv_f32;
            compute_equilibration(st, j, eq_mode, MAX_CHUNK_R, su_f16, sv_f16, su_f32, sv_f32);

            tfq5::Tfp5TensorMeta m{};
            std::strncpy(m.name, j.tfpn_name.c_str(), sizeof(m.name) - 1);
            m.R          = R;
            m.C          = C;
            m.orig_R     = j.orig_R;
            m.orig_C     = j.orig_C;
            m.rate_x2    = spec.mixed_rowblk ? 0u : spec.uniform_rate_x2;
            m.flags      = (has_su_sv ? (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV) : 0u)
                         | (spec.mixed_rowblk ? tfq5::FLAG_PER_ROWBLK_RATE : 0u);
            m.sc_off     = (uint32_t)all_scales.size();
            m.su_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
            if (has_su_sv) all_su_sv.insert(all_su_sv.end(), su_f16.begin(), su_f16.end());
            m.sv_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
            if (has_su_sv) all_su_sv.insert(all_su_sv.end(), sv_f16.begin(), sv_f16.end());
            m.word_off   = (uint64_t)all_words.size();
            m.word_count = n_w_tot;
            m.block_meta_off = 0ull;

            if (spec.mixed_rowblk) {
                uint64_t rel_off = (uint64_t)all_block_meta.size();
                uint64_t bm_bytes = tfq5::rowblk_meta_bytes(n_br_tot);
                all_block_meta.resize(all_block_meta.size() + (size_t)bm_bytes, 0u);
                tfq5::write_rowblk_meta(spec.rowblk_rates.data(), n_br_tot, n_bc, &all_block_meta[(size_t)rel_off]);
                rel_bmeta_offs.push_back(rel_off);
            } else {
                rel_bmeta_offs.push_back(UINT64_MAX);
            }

            all_scales.resize(all_scales.size() + n_sc_tot, 0u);
            all_words.resize(all_words.size() + n_w_tot, 0u);

            PreparedHessian ph;
            bool use_ldlq = false;
            if (hstore.loaded) {
                std::string hkey = hstore.resolve_key(j.weight_name);
                std::vector<double> H_raw;
                if (!hkey.empty() && hstore.load_matrix(hkey, j.orig_C, C, H_raw)) {
                    prepare_rotated_hessian(H_raw, su_f32, C, ph);
                    use_ldlq = true;
                }
            }

            double tot_sig = 0.0, tot_err = 0.0;
            PolishStats t_polish{};

            for (uint32_t r0 = 0; r0 < R; r0 += MAX_CHUNK_R) {
                const uint32_t rc = std::min(MAX_CHUNK_R, R - r0);
                const uint32_t n_br = rc / 128u;
                const uint32_t n_blk = n_br * n_bc;
                const uint32_t br_base = r0 / 128u;

                tfq_generic::decode_chunk_to_f32(st, j, r0, rc, host_chunk);
                if (do_polish) orig_chunk = host_chunk;
                if (has_su_sv) {
                    for (uint32_t r = 0; r < rc; ++r) {
                        double sv = (double)sv_f32[r0 + r];
                        float* row = host_chunk.data() + (size_t)r * C;
                        for (uint32_t c = 0; c < C; ++c) {
                            row[c] = (float)((double)row[c] / (sv * (double)su_f32[c]));
                        }
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_in, host_chunk.data(), host_chunk.size() * sizeof(float), cudaMemcpyHostToDevice));

                tfq5_row_fwht_k<<<dim3(n_bc, rc), 32>>>(d_in, d_tmp, rc, C);
                tfq5_col_fwht_ss_k<<<dim3(C, n_br), 32>>>(d_tmp, d_rot, d_ss, rc, C);
                if (!spec.mixed_rowblk) {
                    uint32_t r2 = spec.uniform_rate_x2;
                    tfq5_finalize_scales_k<<<n_blk, 32>>>(d_ss, d_sc, n_blk, tfq5::optimal_cb_scale(r2));
                    if (!use_ldlq) {
                        tfq5_extract_tiles_k<<<n_blk * 64u, 256>>>(d_rot, d_sc, d_tiles, d_drift, rc, C, rate_mse_factor(r2));
                    }
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<uint16_t> sc_init(n_blk);
                if (!spec.mixed_rowblk) {
                    CUDA_CHECK(cudaMemcpy(sc_init.data(), d_sc, (size_t)n_blk * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                }

                if (!use_ldlq) {
                    if (!spec.mixed_rowblk) {
                        const uint32_t r2 = spec.uniform_rate_x2;
                        const uint32_t tw = tfq5::tile_u32_words(r2);
                        const uint32_t total_tiles = n_blk * 64u;
                        std::vector<float> all_stats((size_t)total_tiles * 3ull);
                        for (uint32_t t0 = 0; t0 < total_tiles; t0 += vit_batch) {
                            uint32_t nt = std::min(vit_batch, total_tiles - t0);
                            run_viterbi_batch(r2, nt, t0 * 256u, 0u, t0, false, false);
                            uint64_t dst_w = m.word_off + ((uint64_t)br_base * n_bc * 64ull + t0) * tw;
                            CUDA_CHECK(cudaMemcpy(&all_words[dst_w], d_wout, (size_t)nt * tw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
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
                                if (std::isfinite(s_opt) && s_opt > 0.0) {
                                    sc_fin_u16 = tfq5::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                                }
                            }
                            all_scales[m.sc_off + (size_t)br_base * n_bc + bi] = sc_fin_u16;
                            double si = (double)s_init;
                            double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                            tot_sig += si * si * sum_xx;
                            double err_b = si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq;
                            tot_err += std::max(err_b, 0.0);
                        }
                    } else {
                        const uint32_t rb_tiles = n_bc * 64u;
                        std::vector<float> rb_stats((size_t)rb_tiles * 3ull);
                        for (uint32_t br = 0; br < n_br; ++br) {
                            const uint32_t br_glob = br_base + br;
                            const uint32_t r2 = (uint32_t)spec.rowblk_rates[br_glob];
                            const uint32_t tw = tfq5::tile_u32_words(r2);
                            tfq5_finalize_scales_k<<<n_bc, 32>>>(
                                d_ss + (size_t)br * n_bc * 128ull, d_sc, n_bc, tfq5::optimal_cb_scale(r2)
                            );
                            tfq5_extract_tiles_k<<<rb_tiles, 256>>>(
                                d_rot + (size_t)br * 128ull * C, d_sc, d_tiles, d_drift, 128u, C, rate_mse_factor(r2)
                            );
                            CUDA_CHECK(cudaDeviceSynchronize());
                            CUDA_CHECK(cudaMemcpy(&sc_init[(size_t)br * n_bc], d_sc, (size_t)n_bc * sizeof(uint16_t), cudaMemcpyDeviceToHost));

                            const uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br_glob];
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
                                    if (std::isfinite(s_opt) && s_opt > 0.0) {
                                        sc_fin_u16 = tfq5::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                                    }
                                }
                                all_scales[m.sc_off + (size_t)br_glob * n_bc + bc] = sc_fin_u16;
                                double si = (double)s_init;
                                double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                                tot_sig += si * si * sum_xx;
                                double err_b = si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq;
                                tot_err += std::max(err_b, 0.0);
                            }
                        }
                    }
                } else {
                    if (spec.mixed_rowblk) {
                        for (uint32_t br = 0; br < n_br; ++br) {
                            uint32_t r2 = (uint32_t)spec.rowblk_rates[br_base + br];
                            tfq5_finalize_scales_k<<<n_bc, 32>>>(
                                d_ss + (size_t)br * n_bc * 128ull, d_sc, n_bc, tfq5::optimal_cb_scale(r2)
                            );
                            CUDA_CHECK(cudaDeviceSynchronize());
                            CUDA_CHECK(cudaMemcpy(&sc_init[(size_t)br * n_bc], d_sc, (size_t)n_bc * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                        }
                    }

                    std::vector<uint32_t> active_rates;
                    std::vector<uint32_t> rate_brs[11];
                    for (uint32_t br = 0; br < n_br; ++br) {
                        uint32_t r2 = (uint32_t)spec.rowblk_rates[br_base + br];
                        if (rate_brs[r2].empty()) active_rates.push_back(r2);
                        rate_brs[r2].push_back(br);
                    }
                    std::sort(active_rates.begin(), active_rates.end());

                    std::vector<float> w_rot_orig((size_t)rc * C);
                    CUDA_CHECK(cudaMemcpy(w_rot_orig.data(), d_rot, (size_t)rc * C * sizeof(float), cudaMemcpyDeviceToHost));
                    std::vector<double> E((size_t)rc * C, 0.0);
                    std::vector<float> Q_blk((size_t)rc * 128ull, 0.0f);
                    const uint32_t n_tiles_strip = rc / 16u;
                    std::vector<float> h_tiles((size_t)n_tiles_strip * 256ull);
                    std::vector<float> h_drift(n_tiles_strip);
                    std::vector<float> h_hw((size_t)n_tiles_strip * 256ull);
                    std::vector<uint32_t> h_wout((size_t)vit_batch * max_tw);
                    std::vector<float> h_qout((size_t)vit_batch * 256ull);

                    for (int bc_i = (int)n_bc - 1; bc_i >= 0; --bc_i) {
                        const uint32_t bc = (uint32_t)bc_i;
                        std::fill(Q_blk.begin(), Q_blk.end(), 0.0f);

                        for (int tc8_i = 7; tc8_i >= 0; --tc8_i) {
                            const uint32_t tc8 = (uint32_t)tc8_i;
                            const uint32_t c0 = bc * 128u + tc8 * 16u;
                            const uint32_t rem_c = C - (c0 + 16u);

                            std::vector<double> G;
                            if (rem_c > 0u) {
                                double inv16[16][16];
                                invert_lower16(ph.C_chol.data(), C, c0, inv16);
                                G.assign((size_t)rem_c * 16ull, 0.0);
                                for (uint32_t k = 0; k < rem_c; ++k) {
                                    const double* ck = &ph.C_chol[(size_t)(c0 + 16u + k) * C + c0];
                                    for (uint32_t jj = 0; jj < 16u; ++jj) {
                                        double s = 0.0;
                                        for (uint32_t m_i = jj; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][jj];
                                        G[(size_t)k * 16ull + jj] = s;
                                    }
                                }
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
                                        for (uint32_t cc = 0; cc < 16u; ++cc) {
                                            double v = (double)w_rot_orig[(size_t)r * C + (c0 + cc)];
                                            if (rem_c > 0u) {
                                                const double* erow = &E[(size_t)r * C + (c0 + 16u)];
                                                for (uint32_t k = 0; k < rem_c; ++k) v += erow[k] * G[(size_t)k * 16ull + cc];
                                            }
                                            w_tilde[rr][cc] = (float)v;
                                        }
                                    }

                                    double e_sum = 0.0;
                                    for (uint32_t p = 0; p < 256u; ++p) {
                                        uint32_t l = p >> 3, jj = p & 7u;
                                        uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                        uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                        float xv = w_tilde[out_r][in_c] * inv_sc;
                                        float hw = ph.h_col[c0 + in_c];
                                        h_tiles[(size_t)gi * 256ull + p] = xv;
                                        h_hw[(size_t)gi * 256ull + p] = hw;
                                        e_sum += (double)hw * (double)xv * (double)xv;
                                    }
                                    h_drift[gi] = (float)((e_sum / 256.0) * (double)rmse);
                                }

                                CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), (size_t)n_tiles_grp * 256ull * sizeof(float), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_drift, h_drift.data(), (size_t)n_tiles_grp * sizeof(float), cudaMemcpyHostToDevice));
                                CUDA_CHECK(cudaMemcpy(d_hw, h_hw.data(), (size_t)n_tiles_grp * 256ull * sizeof(float), cudaMemcpyHostToDevice));

                                for (uint32_t t0 = 0; t0 < n_tiles_grp; t0 += vit_batch) {
                                    uint32_t nt = std::min(vit_batch, n_tiles_grp - t0);
                                    run_viterbi_batch(r2, nt, t0 * 256u, t0 * 256u, t0, true, true);
                                    CUDA_CHECK(cudaMemcpy(h_wout.data(), d_wout, (size_t)nt * tw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                                    CUDA_CHECK(cudaMemcpy(h_qout.data(), d_qout, (size_t)nt * 256ull * sizeof(float), cudaMemcpyDeviceToHost));
                                    for (uint32_t dt = 0; dt < nt; ++dt) {
                                        uint32_t gi = t0 + dt;
                                        uint32_t br = brs[gi / 8u];
                                        uint32_t tr8 = gi % 8u;
                                        uint32_t bi = br * n_bc + bc;
                                        double sc = (double)tfq5::f16_bits_to_f32(sc_init[bi]);
                                        uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br_base + br];
                                        uint64_t dst_w = rb_w_base + ((uint64_t)bc * 64ull + 8ull * tc8 + tr8) * tw;
                                        std::memcpy(&all_words[dst_w], &h_wout[(size_t)dt * tw], tw * sizeof(uint32_t));
                                        for (uint32_t p = 0; p < 256u; ++p) {
                                            uint32_t l = p >> 3, jj = p & 7u;
                                            uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                            uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                            uint32_t r = (br * 8u + tr8) * 16u + out_r;
                                            float qv = h_qout[(size_t)dt * 256ull + p];
                                            Q_blk[(size_t)r * 128ull + tc8 * 16u + in_c] = qv;
                                            E[(size_t)r * C + c0 + in_c] = (double)w_rot_orig[(size_t)r * C + c0 + in_c] - sc * (double)qv;
                                        }
                                    }
                                }
                            }
                        }

                        for (uint32_t br = 0; br < n_br; ++br) {
                            uint32_t bi = br * n_bc + bc;
                            double num = 0.0, den = 0.0;
                            for (uint32_t rr = 0; rr < 128u; ++rr) {
                                uint32_t r = br * 128u + rr;
                                const float* qrow = &Q_blk[(size_t)r * 128ull];
                                const float* wrow = &w_rot_orig[(size_t)r * C + bc * 128u];
                                for (uint32_t jj = 0; jj < 128u; ++jj) {
                                    double qh = 0.0;
                                    const double* hcol_j = &ph.H_rot[(size_t)(bc * 128u + jj) * C + bc * 128u];
                                    for (uint32_t k = 0; k < 128u; ++k) qh += (double)qrow[k] * hcol_j[k];
                                    num += (double)wrow[jj] * qh;
                                    den += (double)qrow[jj] * qh;
                                }
                            }
                            uint16_t sc_fin_u16 = sc_init[bi];
                            if (den > 1e-18 && num > 0.0 && std::isfinite(num / den)) {
                                sc_fin_u16 = tfq5::f32_to_f16_bits((float)std::min(num / den, 65504.0));
                            }
                            all_scales[m.sc_off + (size_t)(br_base + br) * n_bc + bc] = sc_fin_u16;
                            double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                            for (uint32_t rr = 0; rr < 128u; ++rr) {
                                uint32_t r = br * 128u + rr;
                                for (uint32_t cc = 0; cc < 128u; ++cc) {
                                    double wv = (double)w_rot_orig[(size_t)r * C + bc * 128u + cc];
                                    double qv = (double)Q_blk[(size_t)r * 128ull + cc];
                                    double diff = wv - sf * qv;
                                    E[(size_t)r * C + bc * 128u + cc] = diff;
                                    tot_sig += wv * wv;
                                    tot_err += diff * diff;
                                }
                            }
                        }
                    }
                }

                if (do_polish) {
                    polish_chunk_2step(
                        orig_chunk.data(), r0, rc, j.orig_R, C,
                        spec, pwv5, has_su_sv, has_su_sv,
                        su_f32, sv_f16, sv_f32,
                        all_scales, m.sc_off,
                        all_words, m.word_off,
                        use_ldlq ? ph.H_raw.data() : nullptr,
                        t_polish
                    );
                }
            }

            if (do_polish && has_su_sv) {
                std::memcpy(&all_su_sv[m.sv_off], sv_f16.data(), sv_f16.size() * sizeof(uint16_t));
            }
            if (do_polish) {
                global_polish.sig_frob        += t_polish.sig_frob;
                global_polish.err_frob_before += t_polish.err_frob_before;
                global_polish.err_frob_after  += t_polish.err_frob_after;
                global_polish.err_h_before    += t_polish.err_h_before;
                global_polish.err_h_after     += t_polish.err_h_after;
                if (t_polish.has_h) global_polish.has_h = true;
            }

            m.weight_xxh64 = tfq_xxh64::hash(&all_words[m.word_off], (size_t)(m.word_count * sizeof(uint32_t)));
            float snr = do_polish
                ? (float)t_polish.snr_after_db()
                : ((tot_sig > 0.0) ? (float)(10.0 * std::log10(tot_sig / std::max(tot_err, 1e-18))) : 0.0f);
            j.snr_db = snr;
            m.snr_db = snr;
            snr_sum += snr;
            metas.push_back(m);
        }

        char fn[96];
        snprintf(fn, sizeof(fn), "tfq5-%05zu-of-%05zu.tffp5", si + 1, shards.size());
        shard_names.push_back(fn);
        uint64_t sz = write_tfp5_shard(
            (fs::path(opt.out_dir) / fn).string(),
            metas, all_scales, all_su_sv, all_words, all_block_meta, rel_bmeta_offs
        );
        total_written += sz;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("  wrote %s (%zu tensor(s), %.3f GiB) [%.1fs]\n", fn, metas.size(), sz / (double)(1ULL << 30), dt);
        fflush(stdout);
    }

    cudaFree(d_lut); cudaFree(d_in); cudaFree(d_tmp); cudaFree(d_rot);
    cudaFree(d_ss); cudaFree(d_sc); cudaFree(d_tiles); cudaFree(d_drift);
    cudaFree(d_hw); cudaFree(d_bp); cudaFree(d_wout); cudaFree(d_qout);
    cudaFree(d_stats); cudaFree(d_red_c); cudaFree(d_red_s);
    if (d_cost) cudaFree(d_cost);
    tfq5_blas::release_thread_resources();

    plan.tfq_bytes = total_written;
    tfq_generic::package_residuals_and_manifest(
        st, opt, plan, shard_names, "TFQ5", tfq5::FORMAT_VER, "pw_v5_tables.bin", "tfq5_manifest.json"
    );
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (do_polish) {
        double h_red = (global_polish.has_h && global_polish.err_h_before > 0.0)
            ? 100.0 * (1.0 - global_polish.err_h_after / global_polish.err_h_before) : 0.0;
        double frob_red = (global_polish.err_frob_before > 0.0)
            ? 100.0 * (1.0 - global_polish.err_frob_after / global_polish.err_frob_before) : 0.0;
        printf("  polish2 gain: SNR %.3f -> %.3f dB (+%.3f dB), frob_err -%.2f%%%s\n",
               global_polish.snr_before_db(), global_polish.snr_after_db(),
               global_polish.snr_after_db() - global_polish.snr_before_db(),
               frob_red,
               global_polish.has_h ? ([&](){ static char b[64]; snprintf(b, sizeof(b), ", H_err -%.2f%%", h_red); return b; }()) : "");
    }
    printf("TFQ5 " TFQ5_GPU_BACKEND " DONE: %zu tensor(s) -> %.3f GiB (%zu shard(s), avg %.2f bpw, %s, eq=%s%s) | mean SNR=%.2f dB | %.1fs -> %s\n",
           plan.jobs.size(), total_written / (double)(1ULL << 30), shards.size(),
           mean_bpw, quality.c_str(), eq_mode.c_str(),
           do_polish ? ", polish2" : "",
           snr_sum / plan.jobs.size(), secs, opt.out_dir.c_str());
    return 0;
}
