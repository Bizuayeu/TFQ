// ============================================================================
// TFQ5 Frontier MoE Converter — Apple Silicon Metal (v4.1)
//
// Reads real Inkling-2 (NVFP4 + MXFP8), GLM-5.3 / GLM-5.3-Flash (FP8/NVFP4/BF16),
// and FlashNext (BF16/FP8/NVFP4/MLX-Q8) MoE checkpoints and emits canonical
// TFP5 v5 shards (`moe_L{ll}.tffp5`) with:
//   - Per-expert router-heat 0.5 bpw tiers (`heat43525`: 4.0/3.5/3.0/2.5/2.0 bpw)
//   - Per-projection `(gate, up, down)` rates (`--proj-bits G,U,D`, `--down-boost`)
//   - Per-128-row-block mixed widths (`--mixed-rowblk`, `--rate-plan JSON`)
//   - 2-step post-quant coordinate-descent scale polish (`--polish`)
//   - 100% SHA-256 bit-identity with src/converters/tfq5/convert_moe.cu (CUDA)!
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "tfq5_moe_common.hpp"

namespace fs = std::filesystem;
using namespace tfq5_conv;
using namespace tfq5_moe;

struct Tfq5MatParams     { uint32_t R, C, rate_x2; float cb_scale; };
struct Tfq5ScaleParams   { uint32_t n_blocks; float cb_scale; };
struct Tfq5ExtractParams { uint32_t R, C, rate_x2; float rate_mse; };
struct Tfq5VitParams {
    uint32_t num_tiles, k_even, k_odd, rate_x2;
    uint32_t use_hweight, write_q, bp_stride, pad0;
};

static std::string default_metallib(const char* name) {
    uint32_t sz = 0; _NSGetExecutablePath(nullptr, &sz);
    std::string exe(sz, '\0');
    if (_NSGetExecutablePath(&exe[0], &sz) == 0) {
        size_t sl = exe.find_last_of('/');
        if (sl != std::string::npos) return exe.substr(0, sl + 1) + name;
    }
    return name;
}

static void print_usage(FILE* fp) {
    fprintf(fp,
        "Usage: tfq5-moe-convert --model DIR_OR_FILE --out DIR\n"
        "                        [--layers S E] [--bits 2.5]\n"
        "                        [--mode heat43525|uniform|heat4325|heat35325|heat352520|heat43|heat32]\n"
        "                        [--proj-bits G,U,D] [--down-boost] [--shared-bits 4.0]\n"
        "                        [--mixed-rowblk] [--rate-plan JSON] [--min-bits 1.5] [--max-bits 5.0]\n"
        "                        [--quality exact|fast] [--eq none|signs|sinkhorn]\n"
        "                        [--polish | --no-polish] [--max-experts N]\n"
        "                        [--trace FILE] [--skip-existing]\n");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_path, out_dir, trace_path, rate_plan_path;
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
        int l_start = -1, l_end = -1;
        int max_experts = 0;
        bool skip_existing = false;
        std::string metallib = default_metallib("tfq5-moe-convert.metallib");

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--model" || a == "--input" || a == "-m" || a == "-i") && i + 1 < argc) model_path = argv[++i];
            else if ((a == "--out" || a == "--output" || a == "-o") && i + 1 < argc) out_dir = argv[++i];
            else if (a == "--metallib" && i + 1 < argc) metallib = argv[++i];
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
            else if (a == "--quality" && i + 1 < argc) {
                quality = argv[++i];
                if (quality != "exact" && quality != "fast") { fprintf(stderr, "Invalid --quality\n"); return 2; }
            }
            else if (a == "--eq" && i + 1 < argc) {
                eq_mode = argv[++i];
                if (eq_mode != "none" && eq_mode != "signs" && eq_mode != "sinkhorn") { fprintf(stderr, "Invalid --eq\n"); return 2; }
            }
            else if (a == "--polish") polish_opt = 1;
            else if (a == "--no-polish") polish_opt = 0;
            else if (a == "--max-experts" && i + 1 < argc) max_experts = atoi(argv[++i]);
            else if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
            else if (a == "--skip-existing") skip_existing = true;
            else if (a == "-h" || a == "--help") { print_usage(stdout); return 0; }
            else { fprintf(stderr, "Unknown arg '%s'\n", a.c_str()); print_usage(stderr); return 2; }
        }
        if (model_path.empty() || out_dir.empty()) { print_usage(stderr); return 2; }

        const bool has_su_sv = (eq_mode != "none");
        const bool is_fast = (quality == "fast");
        const bool do_polish = (polish_opt == 1) || (polish_opt == -1 && eq_mode == "sinkhorn");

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
        uint32_t max_pad_R = 128u, max_pad_C = 128u;
        int max_n_exp_any = 0;
        for (int l : layers) {
            MoeLayerDesc d;
            if (!detect_moe_layer(cache, l, d)) continue;
            uint32_t pad_H = ((d.H + 127u) / 128u) * 128u;
            uint32_t pad_I = ((d.I + 127u) / 128u) * 128u;
            max_pad_R = std::max({max_pad_R, pad_H, pad_I});
            max_pad_C = std::max({max_pad_C, pad_H, pad_I});
            if (d.has_shared) {
                uint32_t pad_SI = ((d.shared_I + 127u) / 128u) * 128u;
                max_pad_R = std::max(max_pad_R, pad_SI);
                max_pad_C = std::max(max_pad_C, pad_SI);
            }
            max_n_exp_any = std::max(max_n_exp_any, d.n_experts);
            descs.push_back(std::move(d));
        }
        if (descs.empty()) { fprintf(stderr, "No supported MoE layers in requested range\n"); return 1; }

        auto trace_ranks = trace_path.empty()
            ? std::map<int, std::vector<int>>{}
            : load_moe_trace_ranks(trace_path, max_n_exp_any);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
        if (!lib) {
            // Fallback to sibling tfq5-convert.metallib (exact same kernels!)
            std::string fb = default_metallib("tfq5-convert.metallib");
            lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:fb.c_str()]] error:&err];
            if (!lib) {
                fprintf(stderr, "metallib error (%s): %s\n", metallib.c_str(), [[err localizedDescription] UTF8String]);
                return 1;
            }
        }
        auto mk = [&](const char* nm) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing Metal kernel %s\n", nm); std::exit(1); }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "PSO error %s: %s\n", nm, [[err localizedDescription] UTF8String]); std::exit(1); }
            return pso;
        };
        id<MTLComputePipelineState> p_rfwht    = mk("tfq5_row_fwht");
        id<MTLComputePipelineState> p_cfwht    = mk("tfq5_col_fwht_ss");
        id<MTLComputePipelineState> p_fsc      = mk("tfq5_finalize_scales");
        id<MTLComputePipelineState> p_extract  = mk("tfq5_extract_tiles");
        id<MTLComputePipelineState> p_vit_fast = is_fast ? mk("tfq5_viterbi_beam1024") : nil;
        id<MTLComputePipelineState> p_vit_tg4k = !is_fast ? mk("tfq5_viterbi_exact_tg4k") : nil;
        id<MTLComputePipelineState> p_vit_tg8k = !is_fast ? mk("tfq5_viterbi_exact_tg8k") : nil;
        id<MTLComputePipelineState> p_vit_dev  = !is_fast ? mk("tfq5_viterbi_exact_dev")  : nil;
        id<MTLCommandQueue> q = [dev newCommandQueue];

        fs::create_directories(out_dir);
        tfq5::PwV5Tables pwv5{};
        tfq5::build_canonical_pwv5(pwv5);
        std::string tbl_path = (fs::path(out_dir) / "pw_v5_tables.bin").string();
        if (!tfq5::write_pwv5_file(tbl_path, pwv5)) { fprintf(stderr, "Failed writing %s\n", tbl_path.c_str()); return 1; }
        id<MTLBuffer> b_lut = [dev newBufferWithBytes:pwv5.lut_fp16 length:sizeof(pwv5.lut_fp16) options:MTLResourceStorageModeShared];

        const size_t MAX_ELEMS = (size_t)max_pad_R * max_pad_C;
        const size_t MAX_BLK   = (size_t)(max_pad_R / 128u) * (max_pad_C / 128u);
        const size_t MAX_TILES = MAX_BLK * 64ull;
        const uint32_t max_bp_stride = 65536u >> tfq5::rate_k_even(min_r2);
        const uint32_t max_tw = tfq5::tile_u32_words(max_r2);
        const size_t max_per_tile_bp = is_fast ? (256ull * 1024ull * sizeof(uint16_t)) : (255ull * (size_t)max_bp_stride);
        const size_t bp_cap = std::min<size_t>(512ull << 20, MAX_TILES * max_per_tile_bp);
        const uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(MAX_TILES, bp_cap / max_per_tile_bp));
        const bool need_cost_scratch = (!is_fast && tfq5::rate_k_even(min_r2) < 3u);

        id<MTLBuffer> b_in    = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tmp   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_rot   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ss    = [dev newBufferWithLength:MAX_BLK * 128ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_sc    = [dev newBufferWithLength:MAX_BLK * 2ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tiles = [dev newBufferWithLength:MAX_TILES * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_drift = [dev newBufferWithLength:MAX_TILES * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hw    = [dev newBufferWithLength:256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bp    = [dev newBufferWithLength:(size_t)vit_batch * max_per_tile_bp options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_wout  = [dev newBufferWithLength:(size_t)vit_batch * max_tw * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qout  = [dev newBufferWithLength:256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_stats = [dev newBufferWithLength:(size_t)vit_batch * 3ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_red_c = [dev newBufferWithLength:(size_t)vit_batch * 8ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_red_s = [dev newBufferWithLength:(size_t)vit_batch * 8ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_cost  = need_cost_scratch
            ? [dev newBufferWithLength:(size_t)vit_batch * 2ull * max_bp_stride * 2ull options:MTLResourceStorageModePrivate]
            : nil;

        auto run_viterbi_batch = [&](uint32_t r2_cur, uint32_t n_tiles, uint32_t tile_off_elems, uint32_t drift_off) {
            const uint32_t ke = tfq5::rate_k_even(r2_cur);
            const uint32_t ko = tfq5::rate_k_odd(r2_cur);
            const uint32_t bp_stride = 65536u >> ke;
            id<MTLComputePipelineState> pso = is_fast
                ? p_vit_fast
                : ((ke >= 4u) ? p_vit_tg4k : ((ke == 3u) ? p_vit_tg8k : p_vit_dev));
            Tfq5VitParams vp{n_tiles, ke, ko, r2_cur, 0u, 0u, bp_stride, 0u};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:b_tiles offset:(size_t)tile_off_elems * 4ull atIndex:0];
                [enc setBuffer:b_hw    offset:0 atIndex:1];
                [enc setBuffer:b_drift offset:(size_t)drift_off * 4ull atIndex:2];
                [enc setBuffer:b_lut   offset:0 atIndex:3];
                [enc setBuffer:b_bp    offset:0 atIndex:4];
                [enc setBuffer:b_wout  offset:0 atIndex:5];
                [enc setBuffer:b_qout  offset:0 atIndex:6];
                [enc setBuffer:b_stats offset:0 atIndex:7];
                [enc setBytes:&vp length:sizeof(vp) atIndex:8];
                if (!is_fast) {
                    [enc setBuffer:b_red_c offset:0 atIndex:9];
                    [enc setBuffer:b_red_s offset:0 atIndex:10];
                    if (ke < 3u) [enc setBuffer:b_cost offset:0 atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        };

        float fp8_lut[256];
        build_fp8_e4m3_lut(fp8_lut);

        for (const auto& d : descs) {
            char shard_fn[64];
            snprintf(shard_fn, sizeof(shard_fn), "moe_L%02d.tffp5", d.layer_idx);
            std::string out_path = (fs::path(out_dir) / shard_fn).string();
            if (skip_existing && tfp5_shard_exists_valid(out_path)) {
                printf("L%02d: skipping existing %s\n", d.layer_idx, shard_fn);
                continue;
            }
            auto t_lyr = std::chrono::steady_clock::now();

            bool used_router = false;
            std::vector<int> ranks;
            if (trace_ranks.count(d.layer_idx)) {
                ranks = trace_ranks[d.layer_idx];
            } else {
                ranks = rank_moe_experts_datafree(cache, d, &used_router);
            }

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

            std::vector<float> W_orig, W_eq;

            auto quantize_one_matrix = [&](
                const std::string& tname,
                uint32_t orig_R, uint32_t orig_C,
                uint32_t pad_R, uint32_t pad_C,
                const std::vector<float>& W_src,
                const TensorRateSpec& spec
            ) {
                const uint32_t n_br = pad_R / 128u;
                const uint32_t n_bc = pad_C / 128u;
                const uint32_t n_blk = n_br * n_bc;

                std::vector<uint16_t> su_f16, sv_f16;
                std::vector<float> su_f32, sv_f32;
                compute_equilibration_from_f32(W_src.data(), orig_R, orig_C, pad_R, pad_C, eq_mode, su_f16, sv_f16, su_f32, sv_f32);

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
                std::memcpy([b_in contents], W_eq.data(), W_eq.size() * sizeof(float));

                Tfq5MatParams mp{pad_R, pad_C, spec.uniform_rate_x2, 1.0f};
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_rfwht];
                    [enc setBuffer:b_in offset:0 atIndex:0]; [enc setBuffer:b_tmp offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_bc, pad_R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:p_cfwht];
                    [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBuffer:b_rot offset:0 atIndex:1];
                    [enc setBuffer:b_ss offset:0 atIndex:2];  [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(pad_C, n_br, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (!spec.mixed_rowblk) {
                        uint32_t r2 = spec.uniform_rate_x2;
                        Tfq5ScaleParams sp{n_blk, tfq5::optimal_cb_scale(r2)};
                        Tfq5ExtractParams ep{pad_R, pad_C, r2, rate_mse_factor(r2)};
                        [enc setComputePipelineState:p_fsc];
                        [enc setBuffer:b_ss offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_extract];
                        [enc setBuffer:b_rot offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                        [enc setBuffer:b_tiles offset:0 atIndex:2]; [enc setBuffer:b_drift offset:0 atIndex:3];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                std::vector<uint16_t> sc_init(n_blk);
                double tot_sig = 0.0, tot_err = 0.0;

                if (!spec.mixed_rowblk) {
                    std::memcpy(sc_init.data(), [b_sc contents], (size_t)n_blk * sizeof(uint16_t));
                    const uint32_t r2 = spec.uniform_rate_x2;
                    const uint32_t tw = tfq5::tile_u32_words(r2);
                    const uint32_t total_tiles = n_blk * 64u;
                    std::vector<float> all_stats((size_t)total_tiles * 3ull);
                    for (uint32_t t0 = 0; t0 < total_tiles; t0 += vit_batch) {
                        uint32_t nt = std::min(vit_batch, total_tiles - t0);
                        run_viterbi_batch(r2, nt, t0 * 256u, t0);
                        std::memcpy(&all_words[m.word_off + (uint64_t)t0 * tw], [b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                        std::memcpy(&all_stats[(size_t)t0 * 3ull], [b_stats contents], (size_t)nt * 3ull * sizeof(float));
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
                        Tfq5ScaleParams sp{n_bc, tfq5::optimal_cb_scale(r2)};
                        Tfq5ExtractParams ep{128u, pad_C, r2, rate_mse_factor(r2)};
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p_fsc];
                            [enc setBuffer:b_ss offset:(size_t)br * n_bc * 128ull * 4ull atIndex:0];
                            [enc setBuffer:b_sc offset:0 atIndex:1];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(n_bc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                            [enc setComputePipelineState:p_extract];
                            [enc setBuffer:b_rot offset:(size_t)br * 128ull * pad_C * 4ull atIndex:0];
                            [enc setBuffer:b_sc offset:0 atIndex:1];
                            [enc setBuffer:b_tiles offset:0 atIndex:2];
                            [enc setBuffer:b_drift offset:0 atIndex:3];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(rb_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                        std::memcpy(&sc_init[(size_t)br * n_bc], [b_sc contents], (size_t)n_bc * sizeof(uint16_t));
                        const uint64_t rb_w_base = m.word_off + spec.rowblk_word_offs[br];
                        for (uint32_t t0 = 0; t0 < rb_tiles; t0 += vit_batch) {
                            uint32_t nt = std::min(vit_batch, rb_tiles - t0);
                            run_viterbi_batch(r2, nt, t0 * 256u, t0);
                            std::memcpy(&all_words[rb_w_base + (uint64_t)t0 * tw], [b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                            std::memcpy(&rb_stats[(size_t)t0 * 3ull], [b_stats contents], (size_t)nt * 3ull * sizeof(float));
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

                PolishStats ps{};
                if (do_polish) {
                    polish_chunk_2step(
                        W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                        has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                        all_scales, m.sc_off, all_words, m.word_off, nullptr, ps
                    );
                    if (has_su_sv) {
                        std::memcpy(&all_su_sv[m.sv_off], sv_f16.data(), sv_f16.size() * sizeof(uint16_t));
                    }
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

            const uint32_t pad_H = ((d.H + 127u) / 128u) * 128u;
            const uint32_t pad_I = ((d.I + 127u) / 128u) * 128u;
            static const char* kProjOut[3] = {"gate", "up", "down"};

            // 1. Routed experts: e{eee}.{gate,up,down}
            for (int e = 0; e < n_exp_run; ++e) {
                uint32_t base_r2 = expert_rate_x2_for_mode(mode, ranks[e], d.n_experts, default_r2);
                for (int p = 0; p < 3; ++p) {
                    uint32_t orig_R = (p == 2) ? d.H : d.I;
                    uint32_t orig_C = (p == 2) ? d.I : d.H;
                    uint32_t pad_R  = (p == 2) ? pad_H : pad_I;
                    uint32_t pad_C  = (p == 2) ? pad_I : pad_H;

                    char tnm[64], full_key[96];
                    snprintf(tnm, sizeof(tnm), "e%03d.%s", e, kProjOut[p]);
                    snprintf(full_key, sizeof(full_key), "L%02d.e%03d.%s", d.layer_idx, e, kProjOut[p]);

                    unpack_moe_expert_proj_to_f32(cache, d, e, p, pad_R, pad_C, fp8_lut, W_orig);

                    uint32_t target_r2 = has_proj_bits ? proj_r2[p] : base_r2;
                    if (!has_proj_bits && down_boost && p == 2 && target_r2 < max_r2) target_r2 += 1u;
                    target_r2 = std::min(max_r2, std::max(min_r2, target_r2));

                    TensorRateSpec spec;
                    const RatePlanEntry* rpe = rplan.lookup(full_key, tnm);
                    if (rpe != nullptr) {
                        if (rpe->mixed_rowblk || (!rpe->rowblk_rates.empty() && rpe->rate_x2 == 0u)) {
                            spec = TensorRateSpec::make_mixed(pad_R, pad_C, rpe->rowblk_rates, rpe->mixed_rowblk);
                        } else {
                            spec = TensorRateSpec::make_uniform(pad_R, pad_C, rpe->rate_x2);
                        }
                    } else {
                        spec = build_moe_proj_rate_spec(W_orig.data(), orig_R, orig_C, pad_R, pad_C, target_r2, mixed_rowblk, min_r2, max_r2);
                    }
                    quantize_one_matrix(tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec);
                }
            }

            // 2. Optional shared experts: shared.{gate,up,down}
            if (d.has_shared) {
                static const char* kShSrc[3] = {"gate_proj", "up_proj", "down_proj"};
                const uint32_t pad_SI = ((d.shared_I + 127u) / 128u) * 128u;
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
                    quantize_one_matrix(tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec);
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
            printf("TFQ5 MoE Metal L%02d (%s, E=%d/%d, H=%u I=%u%s, %s, %s, eq=%s%s) -> %s (%.2f MiB, avg=%.3f bpw) in %.2fs | SNR:",
                   d.layer_idx, d.fmt_tag.c_str(), n_exp_run, d.n_experts, d.H, d.I,
                   d.has_shared ? "+shared" : "", mode.c_str(), quality.c_str(), eq_mode.c_str(),
                   do_polish ? ", polish2" : "", shard_fn, sz / (double)(1ULL << 20), avg_bpw, dt);
            for (int r2 = 3; r2 <= 10; ++r2) {
                if (tier_snr_cnt[r2] > 0)
                    printf(" %.1fb=%.2fdB(%d)", r2 * 0.5, tier_snr_sum[r2] / tier_snr_cnt[r2], tier_snr_cnt[r2]);
            }
            if (mixed_cnt > 0) printf(" mix=%.2fdB(%d)", mixed_snr_sum / mixed_cnt, mixed_cnt);
            printf("\n");
            fflush(stdout);
        }
    }
    return 0;
}
