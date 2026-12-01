// ============================================================================
// TFQ5 Frontier MoE Converter — Apple Silicon Metal (v4.2 Hessian-LDLQ)
//
// Reads real Inkling-2 (NVFP4 + MXFP8), GLM-5.3 / GLM-5.3-Flash (FP8/NVFP4/BF16),
// and FlashNext (BF16/FP8/NVFP4/MLX-Q8) MoE checkpoints and emits canonical
// TFP5 v5 shards (`moe_L{ll}.tffp5`) with:
//   - Optional per-expert Hessian Block-16 Backward LDLQ + h_col Viterbi (`--hessian-dir`)
//   - Exact global-Hessian block-scale refit + 2-step FP64 Hessian S_blk/sv polish (`--polish`)
//   - Equilibration modes: none | signs | sinkhorn | heq (Cauchy-Schwarz Hessian eq)
//   - Per-expert 0.5 bpw tiers, per-projection rates (`--proj-bits`), `--rate-plan JSON`
//   - Optional 2-stage per-layer sequential conversion (`--stage gu`, `--stage down --merge-gu`)
//   - Deterministic multi-threaded expert quantization (`--threads N`)
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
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
        "                        [--quality exact|fast] [--eq none|signs|sinkhorn|heq]\n"
        "                        [--hessian-dir PATH] [--damp 0.01]\n"
        "                        [--stage all|gu|down] [--merge-gu FILE] [--out-shard FILE]\n"
        "                        [--polish | --no-polish] [--threads N] [--max-experts N]\n"
        "                        [--trace FILE] [--skip-existing]\n");
}

// Resolve per-expert or layer-mean Hessian key for layer `layer_idx`, expert `e` (-1 for shared), proj `p` (0=gate,1=up,2=down).
static std::string resolve_moe_hessian_key(const HessianStore& hstore, int layer_idx, int e, int p) {
    if (!hstore.loaded) return "";
    static const char* kProj[3] = {"gate", "up", "down"};
    char buf[128];
    if (e >= 0) {
        // Exact per-projection keys first
        snprintf(buf, sizeof(buf), "L%02d.e%03d.%s", layer_idx, e, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "e%03d.%s", e, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        // Shared gate_up key for gate/up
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
        // Layer-level fallback
        const char* ltag = (p == 2) ? "down" : "gate_up";
        snprintf(buf, sizeof(buf), "L%02d.layer.%s", layer_idx, ltag);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "layer.%s", ltag);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "L%02d.%s", layer_idx, ltag);
        if (hstore.st.has(buf)) return buf;
    } else {
        // Shared expert
        snprintf(buf, sizeof(buf), "L%02d.shared.%s", layer_idx, kProj[p]);
        if (hstore.st.has(buf)) return buf;
        snprintf(buf, sizeof(buf), "shared.%s", kProj[p]);
        if (hstore.st.has(buf)) return buf;
        if (p == 0 || p == 1) {
            snprintf(buf, sizeof(buf), "L%02d.shared.gate_up", layer_idx);
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "shared.gate_up");
            if (hstore.st.has(buf)) return buf;
            snprintf(buf, sizeof(buf), "L%02d.layer.gate_up", layer_idx);
            if (hstore.st.has(buf)) return buf;
            if (hstore.st.has("layer.gate_up")) return "layer.gate_up";
        }
    }
    return "";
}

struct MatrixOut {
    tfq5::Tfp5TensorMeta meta{};
    std::vector<uint16_t> scales;
    std::vector<uint16_t> su_sv;
    std::vector<uint32_t> words;
    std::vector<uint8_t>  block_meta;
    bool has_bmeta = false;
    bool is_mixed = false;
    uint32_t uniform_rate_x2 = 0;
    double avg_bpw = 0.0;
    uint64_t pad_elems = 0;
    PolishStats pstats{};
    bool used_ldlq = false;
};

struct WorkerScratch {
    id<MTLCommandQueue> q = nil;
    id<MTLBuffer> b_in    = nil;
    id<MTLBuffer> b_tmp   = nil;
    id<MTLBuffer> b_rot   = nil;
    id<MTLBuffer> b_ss    = nil;
    id<MTLBuffer> b_sc    = nil;
    id<MTLBuffer> b_tiles = nil;
    id<MTLBuffer> b_drift = nil;
    id<MTLBuffer> b_hw    = nil;
    id<MTLBuffer> b_bp    = nil;
    id<MTLBuffer> b_wout  = nil;
    id<MTLBuffer> b_qout  = nil;
    id<MTLBuffer> b_stats = nil;
    id<MTLBuffer> b_red_c = nil;
    id<MTLBuffer> b_red_s = nil;
    id<MTLBuffer> b_cost  = nil;
    uint32_t vit_batch = 1;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_path, out_dir, trace_path, rate_plan_path, hessian_path;
        std::string stage = "all";
        std::string merge_gu_path, out_shard_path;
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
        int num_threads = 0;
        double damp_frac = 0.01;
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
            else if ((a == "--hessian-dir" || a == "--hessians" || a == "--hessian") && i + 1 < argc) hessian_path = argv[++i];
            else if (a == "--damp" && i + 1 < argc) damp_frac = atof(argv[++i]);
            else if (a == "--stage" && i + 1 < argc) {
                stage = argv[++i];
                if (stage != "all" && stage != "gu" && stage != "down") { fprintf(stderr, "Invalid --stage (all|gu|down)\n"); return 2; }
            }
            else if (a == "--merge-gu" && i + 1 < argc) merge_gu_path = argv[++i];
            else if (a == "--out-shard" && i + 1 < argc) out_shard_path = argv[++i];
            else if (a == "--threads" && i + 1 < argc) num_threads = atoi(argv[++i]);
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

        if (num_threads <= 0) {
            int hw = (int)std::thread::hardware_concurrency();
            num_threads = hstore.loaded ? std::max(1, std::min(16, hw / 2)) : 1;
        }
        num_threads = std::max(1, std::min(64, num_threads));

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

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
        if (!lib) {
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
        id<MTLComputePipelineState> p_vit_r4   = !is_fast ? mk("tfq5_viterbi_exact_r4")   : nil;
        id<MTLComputePipelineState> p_vit_r5   = !is_fast ? mk("tfq5_viterbi_exact_r5")   : nil;
        id<MTLComputePipelineState> p_vit_dev  = !is_fast ? mk("tfq5_viterbi_exact_dev")  : nil;

        fs::create_directories(out_dir);
        tfq5::PwV5Tables pwv5{};
        tfq5::build_canonical_pwv5(pwv5);
        std::string tbl_path = (fs::path(out_dir) / "pw_v5_tables.bin").string();
        if (!tfq5::write_pwv5_file(tbl_path, pwv5)) { fprintf(stderr, "Failed writing %s\n", tbl_path.c_str()); return 1; }
        id<MTLBuffer> b_lut = [dev newBufferWithBytes:pwv5.lut_fp16 length:sizeof(pwv5.lut_fp16) options:MTLResourceStorageModeShared];

        const size_t MAX_BLK   = max_elems / 16384ull;
        const size_t MAX_TILES = MAX_BLK * 64ull;
        // r4 and r5 use packed 4096 B/step backpointers (1.04 MB/tile); tg8k uses 8192 B/step (2.08 MB/tile);
        // only r3 (1.5 bpw) needs 32768 B/step (8.35 MB/tile).
        const uint32_t max_bp_stride = (min_r2 >= 4u) ? 8192u : 32768u;
        const uint32_t max_cost_stride = (min_r2 >= 4u) ? 16384u : 32768u;
        const uint32_t max_tw = tfq5::tile_u32_words(max_r2);
        const size_t max_per_tile_bp = is_fast ? (256ull * 1024ull * sizeof(uint16_t)) : (255ull * (size_t)max_bp_stride);
        const size_t bp_cap_per_worker = std::min<size_t>(1024ull << 20, MAX_TILES * max_per_tile_bp);
        size_t max_vit_tiles = hstore.loaded ? std::min<size_t>(MAX_TILES, (size_t)(max_pad_R / 16u)) : MAX_TILES;
        const uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(max_vit_tiles, bp_cap_per_worker / max_per_tile_bp));
        const bool need_cost_scratch = (!is_fast && tfq5::rate_k_even(min_r2) < 3u);
        const size_t max_hw_tiles = std::max<size_t>(vit_batch, (size_t)(max_pad_R / 16u));

        std::vector<WorkerScratch> workers((size_t)num_threads);
        for (int w = 0; w < num_threads; ++w) {
            auto& ws = workers[w];
            ws.q = [dev newCommandQueue];
            ws.vit_batch = vit_batch;
            ws.b_in    = [dev newBufferWithLength:max_elems * 4ull options:MTLResourceStorageModeShared];
            ws.b_tmp   = [dev newBufferWithLength:max_elems * 4ull options:MTLResourceStorageModePrivate];
            ws.b_rot   = [dev newBufferWithLength:max_elems * 4ull options:MTLResourceStorageModeShared];
            ws.b_ss    = [dev newBufferWithLength:MAX_BLK * 128ull * 4ull options:MTLResourceStorageModePrivate];
            ws.b_sc    = [dev newBufferWithLength:MAX_BLK * 2ull options:MTLResourceStorageModeShared];
            ws.b_tiles = [dev newBufferWithLength:MAX_TILES * 256ull * 4ull options:MTLResourceStorageModeShared];
            ws.b_drift = [dev newBufferWithLength:MAX_TILES * 4ull options:MTLResourceStorageModeShared];
            ws.b_hw    = [dev newBufferWithLength:max_hw_tiles * 256ull * 4ull options:MTLResourceStorageModeShared];
            ws.b_bp    = [dev newBufferWithLength:(size_t)vit_batch * max_per_tile_bp options:MTLResourceStorageModePrivate];
            ws.b_wout  = [dev newBufferWithLength:(size_t)vit_batch * max_tw * 4ull options:MTLResourceStorageModeShared];
            ws.b_qout  = [dev newBufferWithLength:(size_t)vit_batch * 256ull * 4ull options:MTLResourceStorageModeShared];
            ws.b_stats = [dev newBufferWithLength:(size_t)vit_batch * 3ull * 4ull options:MTLResourceStorageModeShared];
            ws.b_red_c = [dev newBufferWithLength:(size_t)vit_batch * 32ull * 4ull options:MTLResourceStorageModePrivate];
            ws.b_red_s = [dev newBufferWithLength:(size_t)vit_batch * 32ull * 4ull options:MTLResourceStorageModePrivate];
            ws.b_cost  = need_cost_scratch
                ? [dev newBufferWithLength:(size_t)vit_batch * 2ull * max_cost_stride * 2ull options:MTLResourceStorageModePrivate]
                : nil;
        }

        auto run_viterbi_batch = [&](WorkerScratch& ws, uint32_t r2_cur, uint32_t n_tiles,
                                     uint32_t tile_off_elems, uint32_t hw_off_elems, uint32_t drift_off,
                                     bool use_hw, bool write_q) {
            const uint32_t ke = tfq5::rate_k_even(r2_cur);
            const uint32_t ko = tfq5::rate_k_odd(r2_cur);
            const uint32_t bp_stride = 65536u >> ke;
            id<MTLComputePipelineState> pso = is_fast
                ? p_vit_fast
                : ((ke >= 4u) ? p_vit_tg4k
                   : ((ke == 3u) ? p_vit_tg8k
                      : ((r2_cur == 4u) ? p_vit_r4
                         : ((r2_cur == 5u) ? p_vit_r5 : p_vit_dev))));
            uint32_t tpg = is_fast ? 256u : ((ke >= 3u) ? 512u : 1024u);
            if (tpg > (uint32_t)[pso maxTotalThreadsPerThreadgroup]) {
                tpg = (uint32_t)[pso maxTotalThreadsPerThreadgroup] & ~31u;
            }
            Tfq5VitParams vp{n_tiles, ke, ko, r2_cur, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride, 0u};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ws.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:ws.b_tiles offset:(size_t)tile_off_elems * 4ull atIndex:0];
                [enc setBuffer:ws.b_hw    offset:(size_t)hw_off_elems * 4ull atIndex:1];
                [enc setBuffer:ws.b_drift offset:(size_t)drift_off * 4ull atIndex:2];
                [enc setBuffer:b_lut      offset:0 atIndex:3];
                [enc setBuffer:ws.b_bp    offset:0 atIndex:4];
                [enc setBuffer:ws.b_wout  offset:0 atIndex:5];
                [enc setBuffer:ws.b_qout  offset:0 atIndex:6];
                [enc setBuffer:ws.b_stats offset:0 atIndex:7];
                [enc setBytes:&vp length:sizeof(vp) atIndex:8];
                if (!is_fast) {
                    [enc setBuffer:ws.b_red_c offset:0 atIndex:9];
                    [enc setBuffer:ws.b_red_s offset:0 atIndex:10];
                    if (ke < 3u) [enc setBuffer:ws.b_cost offset:0 atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        };

        auto quantize_one_matrix = [&](
            WorkerScratch& ws,
            const std::string& tname,
            uint32_t orig_R, uint32_t orig_C,
            uint32_t pad_R, uint32_t pad_C,
            const std::vector<float>& W_src,
            const TensorRateSpec& spec,
            const std::vector<double>* H_raw_opt,
            const PreparedHessian* ph_cached, // optional precomputed PreparedHessian (when su_f32 matches)
            const std::vector<uint16_t>* su_cached_f16,
            const std::vector<float>* su_cached_f32
        ) -> MatrixOut {
            MatrixOut out{};
            const uint32_t n_br = pad_R / 128u;
            const uint32_t n_bc = pad_C / 128u;
            const uint32_t n_blk = n_br * n_bc;

            std::vector<uint16_t> su_f16, sv_f16;
            std::vector<float> su_f32, sv_f32;
            if (eq_mode == "heq" && H_raw_opt != nullptr) {
                compute_equilibration_hessian(W_src.data(), H_raw_opt->data(), orig_R, orig_C, pad_R, pad_C, su_f16, sv_f16, su_f32, sv_f32);
            } else if (su_cached_f16 != nullptr && su_cached_f32 != nullptr && eq_mode == "signs") {
                su_f16 = *su_cached_f16;
                su_f32 = *su_cached_f32;
                sv_f16.resize(pad_R);
                sv_f32.resize(pad_R);
                for (uint32_t r = 0; r < pad_R; ++r) {
                    sv_f16[r] = tfq5::f32_to_f16_bits((float)det_sgn(0x9E3779B9u, r));
                    sv_f32[r] = tfq5::f16_bits_to_f32(sv_f16[r]);
                }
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
            out.used_ldlq = use_ldlq;

            tfq5::Tfp5TensorMeta& m = out.meta;
            std::strncpy(m.name, tname.c_str(), sizeof(m.name) - 1);
            m.R          = pad_R;
            m.C          = pad_C;
            m.orig_R     = orig_R;
            m.orig_C     = orig_C;
            m.rate_x2    = spec.mixed_rowblk ? 0u : spec.uniform_rate_x2;
            m.flags      = (has_su_sv ? (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV) : 0u)
                         | (spec.mixed_rowblk ? tfq5::FLAG_PER_ROWBLK_RATE : 0u);
            m.sc_off     = 0u;
            m.su_off     = has_su_sv ? 0u : tfq5::NO_VEC;
            if (has_su_sv) {
                out.su_sv.insert(out.su_sv.end(), su_f16.begin(), su_f16.end());
                m.sv_off = (uint32_t)out.su_sv.size();
                out.su_sv.insert(out.su_sv.end(), sv_f16.begin(), sv_f16.end());
            } else {
                m.sv_off = tfq5::NO_VEC;
            }
            m.word_off   = 0ull;
            m.word_count = spec.total_words;
            m.block_meta_off = 0ull;

            if (spec.mixed_rowblk) {
                uint64_t bm_bytes = tfq5::rowblk_meta_bytes(n_br);
                out.block_meta.assign((size_t)bm_bytes, 0u);
                tfq5::write_rowblk_meta(spec.rowblk_rates.data(), n_br, n_bc, out.block_meta.data());
                out.has_bmeta = true;
            }

            out.scales.assign(n_blk, 0u);
            out.words.assign((size_t)spec.total_words, 0u);

            std::vector<float> W_eq = W_src;
            if (has_su_sv) {
                for (uint32_t r = 0; r < pad_R; ++r) {
                    double sv = (double)sv_f32[r];
                    float* row = W_eq.data() + (size_t)r * pad_C;
                    for (uint32_t c = 0; c < pad_C; ++c) row[c] = (float)((double)row[c] / (sv * (double)su_f32[c]));
                }
            }
            std::memcpy([ws.b_in contents], W_eq.data(), W_eq.size() * sizeof(float));

            Tfq5MatParams mp{pad_R, pad_C, spec.uniform_rate_x2, 1.0f};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ws.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_rfwht];
                [enc setBuffer:ws.b_in offset:0 atIndex:0]; [enc setBuffer:ws.b_tmp offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_bc, pad_R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:p_cfwht];
                [enc setBuffer:ws.b_tmp offset:0 atIndex:0]; [enc setBuffer:ws.b_rot offset:0 atIndex:1];
                [enc setBuffer:ws.b_ss offset:0 atIndex:2];  [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(pad_C, n_br, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (!spec.mixed_rowblk) {
                    uint32_t r2 = spec.uniform_rate_x2;
                    Tfq5ScaleParams sp{n_blk, tfq5::optimal_cb_scale(r2)};
                    Tfq5ExtractParams ep{pad_R, pad_C, r2, rate_mse_factor(r2)};
                    [enc setComputePipelineState:p_fsc];
                    [enc setBuffer:ws.b_ss offset:0 atIndex:0]; [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (!use_ldlq) {
                        [enc setComputePipelineState:p_extract];
                        [enc setBuffer:ws.b_rot offset:0 atIndex:0]; [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                        [enc setBuffer:ws.b_tiles offset:0 atIndex:2]; [enc setBuffer:ws.b_drift offset:0 atIndex:3];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk * 64u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            std::vector<uint16_t> sc_init(n_blk);
            if (!spec.mixed_rowblk) {
                std::memcpy(sc_init.data(), [ws.b_sc contents], (size_t)n_blk * sizeof(uint16_t));
            }
            double tot_sig = 0.0, tot_err = 0.0;

            if (!use_ldlq) {
                if (!spec.mixed_rowblk) {
                    const uint32_t r2 = spec.uniform_rate_x2;
                    const uint32_t tw = tfq5::tile_u32_words(r2);
                    const uint32_t total_tiles = n_blk * 64u;
                    std::vector<float> all_stats((size_t)total_tiles * 3ull);
                    for (uint32_t t0 = 0; t0 < total_tiles; t0 += ws.vit_batch) {
                        uint32_t nt = std::min(ws.vit_batch, total_tiles - t0);
                        run_viterbi_batch(ws, r2, nt, t0 * 256u, 0u, t0, false, false);
                        std::memcpy(&out.words[(size_t)t0 * tw], [ws.b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                        std::memcpy(&all_stats[(size_t)t0 * 3ull], [ws.b_stats contents], (size_t)nt * 3ull * sizeof(float));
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
                        out.scales[bi] = sc_fin_u16;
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
                            id<MTLCommandBuffer> cb = [ws.q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p_fsc];
                            [enc setBuffer:ws.b_ss offset:(size_t)br * n_bc * 128ull * 4ull atIndex:0];
                            [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(n_bc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                            [enc setComputePipelineState:p_extract];
                            [enc setBuffer:ws.b_rot offset:(size_t)br * 128ull * pad_C * 4ull atIndex:0];
                            [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                            [enc setBuffer:ws.b_tiles offset:0 atIndex:2];
                            [enc setBuffer:ws.b_drift offset:0 atIndex:3];
                            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(rb_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                        std::memcpy(&sc_init[(size_t)br * n_bc], [ws.b_sc contents], (size_t)n_bc * sizeof(uint16_t));
                        const uint64_t rb_w_base = spec.rowblk_word_offs[br];
                        for (uint32_t t0 = 0; t0 < rb_tiles; t0 += ws.vit_batch) {
                            uint32_t nt = std::min(ws.vit_batch, rb_tiles - t0);
                            run_viterbi_batch(ws, r2, nt, t0 * 256u, 0u, t0, false, false);
                            std::memcpy(&out.words[(size_t)(rb_w_base + (uint64_t)t0 * tw)], [ws.b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                            std::memcpy(&rb_stats[(size_t)t0 * 3ull], [ws.b_stats contents], (size_t)nt * 3ull * sizeof(float));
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
                            out.scales[(size_t)br * n_bc + bc] = sc_fin_u16;
                            double si = (double)s_init;
                            double sf = (double)tfq5::f16_bits_to_f32(sc_fin_u16);
                            tot_sig += si * si * sum_xx;
                            tot_err += std::max(si * si * sum_xx - 2.0 * si * sf * sum_xq + sf * sf * sum_qq, 0.0);
                        }
                    }
                }
            } else {
                // Native Block-16 Backward LDLQ + h_col Weighted Exact Viterbi + Global-Hessian Block Scale Refit
                const PreparedHessian& ph = *ph_ptr;
                if (spec.mixed_rowblk) {
                    for (uint32_t br = 0; br < n_br; ++br) {
                        uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                        Tfq5ScaleParams sp{n_bc, tfq5::optimal_cb_scale(r2)};
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [ws.q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p_fsc];
                            [enc setBuffer:ws.b_ss offset:(size_t)br * n_bc * 128ull * 4ull atIndex:0];
                            [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(n_bc, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                        std::memcpy(&sc_init[(size_t)br * n_bc], [ws.b_sc contents], (size_t)n_bc * sizeof(uint16_t));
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

                const float* w_rot_orig = (const float*)[ws.b_rot contents];
                std::vector<float> E((size_t)pad_R * pad_C, 0.0f);
                std::vector<float> Q_blk((size_t)pad_R * 128ull, 0.0f);
                std::vector<float> EG((size_t)pad_R * 16ull, 0.0f);
                std::vector<float> G;
                float* tiles_ptr = (float*)[ws.b_tiles contents];
                float* drift_ptr = (float*)[ws.b_drift contents];
                float* hw_ptr    = (float*)[ws.b_hw contents];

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
                            G.assign((size_t)rem_c * 16ull, 0.0f);
                            for (uint32_t k = 0; k < rem_c; ++k) {
                                const double* ck = &ph.C_chol[(size_t)(c0 + 16u + k) * pad_C + c0];
                                for (uint32_t jj = 0; jj < 16u; ++jj) {
                                    double s = 0.0;
                                    for (uint32_t m_i = jj; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][jj];
                                    G[(size_t)k * 16ull + jj] = (float)s;
                                }
                            }
                            ldlq_matmul_EG_f32(E.data(), pad_R, pad_C, c0, G.data(), EG.data());
                        } else {
                            std::fill(EG.begin(), EG.end(), 0.0f);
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
                                    const float* wrow = w_rot_orig + (size_t)r * pad_C + c0;
                                    const float* egrow = &EG[(size_t)r * 16ull];
                                    for (uint32_t cc = 0; cc < 16u; ++cc) {
                                        w_tilde[rr][cc] = wrow[cc] + egrow[cc];
                                    }
                                }

                                double e_sum = 0.0;
                                for (uint32_t p = 0; p < 256u; ++p) {
                                    uint32_t l = p >> 3, jj = p & 7u;
                                    uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                    uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                    float xv = w_tilde[out_r][in_c] * inv_sc;
                                    float hw = ph.h_col[c0 + in_c];
                                    tiles_ptr[(size_t)gi * 256ull + p] = xv;
                                    hw_ptr[(size_t)gi * 256ull + p] = hw;
                                    e_sum += (double)hw * (double)xv * (double)xv;
                                }
                                drift_ptr[gi] = (float)((e_sum / 256.0) * (double)rmse);
                            }

                            for (uint32_t t0 = 0; t0 < n_tiles_grp; t0 += ws.vit_batch) {
                                uint32_t nt = std::min(ws.vit_batch, n_tiles_grp - t0);
                                run_viterbi_batch(ws, r2, nt, t0 * 256u, t0 * 256u, t0, true, true);
                                const uint32_t* wout = (const uint32_t*)[ws.b_wout contents];
                                const float* qout = (const float*)[ws.b_qout contents];
                                for (uint32_t dt = 0; dt < nt; ++dt) {
                                    uint32_t gi = t0 + dt;
                                    uint32_t br = brs[gi / 8u];
                                    uint32_t tr8 = gi % 8u;
                                    uint32_t bi = br * n_bc + bc;
                                    float sc = tfq5::f16_bits_to_f32(sc_init[bi]);
                                    uint64_t rb_w_base = spec.rowblk_word_offs[br];
                                    uint64_t dst_w = rb_w_base + ((uint64_t)bc * 64ull + 8ull * tc8 + tr8) * tw;
                                    std::memcpy(&out.words[(size_t)dst_w], &wout[(size_t)dt * tw], tw * sizeof(uint32_t));
                                    for (uint32_t p = 0; p < 256u; ++p) {
                                        uint32_t l = p >> 3, jj = p & 7u;
                                        uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                        uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                        uint32_t r = (br * 8u + tr8) * 16u + out_r;
                                        float qv = qout[(size_t)dt * 256ull + p];
                                        Q_blk[(size_t)r * 128ull + tc8 * 16u + in_c] = qv;
                                        E[(size_t)r * pad_C + c0 + in_c] = w_rot_orig[(size_t)r * pad_C + c0 + in_c] - sc * qv;
                                    }
                                }
                            }
                        }
                    }

                    // Exact global-Hessian block-scale refit (4x-faster AMX FP32 GEMM + FP64 accum)
                    ldlq_refit_block_scales_H_f32(
                        w_rot_orig, Q_blk.data(), E.data(), ph.H_rot_f32.data(),
                        pad_R, pad_C, bc, sc_init.data(), out.scales.data(), tot_sig, tot_err
                    );
                }
            }

            const bool do_polish_su = (polish_su_opt == 1) || (polish_su_opt < 0 && do_polish && use_ldlq && has_su_sv);
            if (do_polish) {
                std::vector<double> U_pre, WH_pre;
                const double* U_ptr = nullptr;
                const double* WH_ptr = nullptr;
                const float* H_f32_ptr = use_ldlq ? ph_ptr->H_raw_f32.data() : nullptr;
                if (do_polish_su && use_ldlq && has_su_sv) {
                    U_pre.resize((size_t)pad_R * pad_C);
                    double U_blk[128 * 128];
                    for (uint32_t br = 0; br < n_br; ++br) {
                        const uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                        const uint64_t rb_w_base = spec.rowblk_word_offs[br];
                        const uint64_t blk_words_stride = 256ull * (uint64_t)r2;
                        for (uint32_t bc = 0; bc < n_bc; ++bc) {
                            decode_block_unrotated_f64(&out.words[rb_w_base + (uint64_t)bc * blk_words_stride], r2, pwv5.lut_fp16, U_blk);
                            for (uint32_t rr = 0; rr < 128u; ++rr) {
                                std::memcpy(&U_pre[(size_t)(br * 128u + rr) * pad_C + bc * 128u], &U_blk[(size_t)rr * 128u], 128u * sizeof(double));
                            }
                        }
                    }
                    U_ptr = U_pre.data();
#ifdef TFQ5_USE_ACCELERATE
                    std::vector<float> WH_f((size_t)pad_R * pad_C);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)pad_R, (int)pad_C, (int)pad_C,
                                1.0f, W_src.data(), (int)pad_C, H_f32_ptr, (int)pad_C, 0.0f, WH_f.data(), (int)pad_C);
                    WH_pre.resize((size_t)pad_R * pad_C);
                    for (size_t idx = 0; idx < (size_t)pad_R * pad_C; ++idx) WH_pre[idx] = (double)WH_f[idx];
                    WH_ptr = WH_pre.data();
#endif
                }
                polish_chunk_2step(
                    W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                    has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                    out.scales, 0u, out.words, 0ull,
                    use_ldlq ? ph_ptr->H_raw.data() : nullptr, out.pstats,
                    U_ptr, WH_ptr, H_f32_ptr
                );
                if (do_polish_su && use_ldlq && has_su_sv) {
                    if (polish_su_exact_H(
                            W_src.data(), pad_R, orig_R, pad_C, spec, pwv5,
                            has_su_sv, su_f16, su_f32, sv_f32,
                            out.scales.data(), out.words.data(), ph_ptr->H_raw.data(),
                            nullptr, nullptr, U_ptr, WH_ptr)) {
                        std::memcpy(&out.su_sv[m.su_off], su_f16.data(), su_f16.size() * sizeof(uint16_t));
                        PolishStats ps2{};
                        polish_chunk_2step(
                            W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                            has_su_sv, has_su_sv, su_f32, sv_f16, sv_f32,
                            out.scales, 0u, out.words, 0ull,
                            ph_ptr->H_raw.data(), ps2,
                            U_ptr, WH_ptr, H_f32_ptr
                        );
                        out.pstats.err_frob_after = ps2.err_frob_after;
                        out.pstats.err_h_after = ps2.err_h_after;
                    }
                }
                if (has_su_sv) {
                    std::memcpy(&out.su_sv[m.sv_off], sv_f16.data(), sv_f16.size() * sizeof(uint16_t));
                }
            }

            m.weight_xxh64 = tfq_xxh64::hash(out.words.data(), (size_t)(m.word_count * sizeof(uint32_t)));
            float snr = do_polish
                ? (float)out.pstats.snr_after_db()
                : ((tot_sig > 0.0) ? (float)(10.0 * std::log10(tot_sig / std::max(tot_err, 1e-18))) : 0.0f);
            m.snr_db = snr;
            out.is_mixed = spec.mixed_rowblk;
            out.uniform_rate_x2 = spec.uniform_rate_x2;
            out.avg_bpw = spec.avg_bpw();
            out.pad_elems = (uint64_t)pad_R * (uint64_t)pad_C;
            return out;
        };

        // 100% bit-exact fused gate+up LDLQ-H path: shares invert_lower16, G, E@G (M=2*pad_R),
        // and merges same-rate gate+up Viterbi into ONE 288-tile Metal dispatch (halves 221k round-trips!).
        auto quantize_gu_pair_ldlq = [&](
            WorkerScratch& ws,
            const std::string& tname_g, const std::string& tname_u,
            uint32_t orig_R, uint32_t orig_C,
            uint32_t pad_R, uint32_t pad_C,
            const std::vector<float>& W_g, const std::vector<float>& W_u,
            const TensorRateSpec& spec_g, const TensorRateSpec& spec_u,
            const PreparedHessian& ph,
            const std::vector<uint16_t>& su_c16, const std::vector<float>& su_c32,
            MatrixOut& out_g, MatrixOut& out_u
        ) {
            const uint32_t n_br = pad_R / 128u;
            const uint32_t n_bc = pad_C / 128u;
            const uint32_t n_blk = n_br * n_bc;
            const uint32_t n_tiles_one = n_br * 8u;
            const uint32_t r2_arr[2] = { spec_g.uniform_rate_x2, spec_u.uniform_rate_x2 };
            const TensorRateSpec* specs[2] = { &spec_g, &spec_u };
            const std::vector<float>* W_srcs[2] = { &W_g, &W_u };
            const std::string tnames[2] = { tname_g, tname_u };
            MatrixOut* outs[2] = { &out_g, &out_u };

            std::vector<uint16_t> sv_base_f16(pad_R);
            std::vector<float>    sv_base_f32(pad_R);
            for (uint32_t r = 0; r < pad_R; ++r) {
                sv_base_f16[r] = tfq5::f32_to_f16_bits((float)det_sgn(0x9E3779B9u, r));
                sv_base_f32[r] = tfq5::f16_bits_to_f32(sv_base_f16[r]);
            }

            std::vector<float> w_rot_2((size_t)(2u * pad_R) * pad_C);
            std::vector<uint16_t> sc_init_arr[2];
            std::vector<uint16_t> su_f16_arr[2], sv_f16_arr[2];
            std::vector<float>    su_f32_arr[2], sv_f32_arr[2];

            for (int k = 0; k < 2; ++k) {
                MatrixOut& out = *outs[k];
                out = MatrixOut{};
                out.used_ldlq = true;
                su_f16_arr[k] = su_c16; su_f32_arr[k] = su_c32;
                sv_f16_arr[k] = sv_base_f16; sv_f32_arr[k] = sv_base_f32;

                tfq5::Tfp5TensorMeta& m = out.meta;
                std::strncpy(m.name, tnames[k].c_str(), sizeof(m.name) - 1);
                m.R = pad_R; m.C = pad_C; m.orig_R = orig_R; m.orig_C = orig_C;
                m.rate_x2 = r2_arr[k];
                m.flags = tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV;
                m.sc_off = 0u;
                m.su_off = 0u;
                out.su_sv.insert(out.su_sv.end(), su_f16_arr[k].begin(), su_f16_arr[k].end());
                m.sv_off = (uint32_t)out.su_sv.size();
                out.su_sv.insert(out.su_sv.end(), sv_f16_arr[k].begin(), sv_f16_arr[k].end());
                m.word_off = 0ull;
                m.word_count = specs[k]->total_words;
                m.block_meta_off = 0ull;
                out.scales.assign(n_blk, 0u);
                out.words.assign((size_t)specs[k]->total_words, 0u);

                std::vector<float> W_eq = *W_srcs[k];
                for (uint32_t r = 0; r < pad_R; ++r) {
                    double sv = (double)sv_f32_arr[k][r];
                    float* row = W_eq.data() + (size_t)r * pad_C;
                    for (uint32_t c = 0; c < pad_C; ++c) row[c] = (float)((double)row[c] / (sv * (double)su_f32_arr[k][c]));
                }
                std::memcpy([ws.b_in contents], W_eq.data(), W_eq.size() * sizeof(float));

                Tfq5MatParams mp{pad_R, pad_C, r2_arr[k], 1.0f};
                Tfq5ScaleParams sp{n_blk, tfq5::optimal_cb_scale(r2_arr[k])};
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ws.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_rfwht];
                    [enc setBuffer:ws.b_in offset:0 atIndex:0]; [enc setBuffer:ws.b_tmp offset:0 atIndex:1];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_bc, pad_R, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:p_cfwht];
                    [enc setBuffer:ws.b_tmp offset:0 atIndex:0]; [enc setBuffer:ws.b_rot offset:0 atIndex:1];
                    [enc setBuffer:ws.b_ss offset:0 atIndex:2];  [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(pad_C, n_br, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:p_fsc];
                    [enc setBuffer:ws.b_ss offset:0 atIndex:0]; [enc setBuffer:ws.b_sc offset:0 atIndex:1];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                std::memcpy(&w_rot_2[(size_t)k * pad_R * pad_C], [ws.b_rot contents], (size_t)pad_R * pad_C * sizeof(float));
                sc_init_arr[k].resize(n_blk);
                std::memcpy(sc_init_arr[k].data(), [ws.b_sc contents], (size_t)n_blk * sizeof(uint16_t));
            }

            const uint32_t R2 = 2u * pad_R;
            std::vector<float> E_2((size_t)R2 * pad_C, 0.0f);
            std::vector<float> Q_blk_2((size_t)R2 * 128ull, 0.0f);
            std::vector<float> EG_2((size_t)R2 * 16ull, 0.0f);
            std::vector<float> G;
            float* tiles_ptr = (float*)[ws.b_tiles contents];
            float* drift_ptr = (float*)[ws.b_drift contents];
            float* hw_ptr    = (float*)[ws.b_hw contents];
            double tot_sig[2] = {0.0, 0.0}, tot_err[2] = {0.0, 0.0};
            const bool same_rate = (r2_arr[0] == r2_arr[1]);

            for (int bc_i = (int)n_bc - 1; bc_i >= 0; --bc_i) {
                const uint32_t bc = (uint32_t)bc_i;
                std::fill(Q_blk_2.begin(), Q_blk_2.end(), 0.0f);

                for (int tc8_i = 7; tc8_i >= 0; --tc8_i) {
                    const uint32_t tc8 = (uint32_t)tc8_i;
                    const uint32_t c0 = bc * 128u + tc8 * 16u;
                    const uint32_t rem_c = pad_C - (c0 + 16u);

                    if (rem_c > 0u) {
                        double inv16[16][16];
                        invert_lower16(ph.C_chol.data(), pad_C, c0, inv16);
                        G.assign((size_t)rem_c * 16ull, 0.0f);
                        for (uint32_t k = 0; k < rem_c; ++k) {
                            const double* ck = &ph.C_chol[(size_t)(c0 + 16u + k) * pad_C + c0];
                            for (uint32_t jj = 0; jj < 16u; ++jj) {
                                double s = 0.0;
                                for (uint32_t m_i = jj; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][jj];
                                G[(size_t)k * 16ull + jj] = (float)s;
                            }
                        }
                        ldlq_matmul_EG_f32(E_2.data(), R2, pad_C, c0, G.data(), EG_2.data());
                    } else {
                        std::fill(EG_2.begin(), EG_2.end(), 0.0f);
                    }

                    auto pack_tiles_for = [&](int k, uint32_t dst_tile_off) {
                        const float rmse = rate_mse_factor(r2_arr[k]);
                        const float* w_rot_k = &w_rot_2[(size_t)k * pad_R * pad_C];
                        const float* eg_k = &EG_2[(size_t)k * pad_R * 16ull];
                        for (uint32_t gi = 0; gi < n_tiles_one; ++gi) {
                            uint32_t br = gi / 8u;
                            uint32_t tr8 = gi % 8u;
                            uint32_t bi = br * n_bc + bc;
                            float sc = tfq5::f16_bits_to_f32(sc_init_arr[k][bi]);
                            float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

                            float w_tilde[16][16];
                            for (uint32_t rr = 0; rr < 16u; ++rr) {
                                uint32_t r = (br * 8u + tr8) * 16u + rr;
                                const float* wrow = w_rot_k + (size_t)r * pad_C + c0;
                                const float* egrow = eg_k + (size_t)r * 16ull;
                                for (uint32_t cc = 0; cc < 16u; ++cc) w_tilde[rr][cc] = wrow[cc] + egrow[cc];
                            }

                            double e_sum = 0.0;
                            uint32_t ti = dst_tile_off + gi;
                            for (uint32_t p = 0; p < 256u; ++p) {
                                uint32_t l = p >> 3, jj = p & 7u;
                                uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                float xv = w_tilde[out_r][in_c] * inv_sc;
                                float hw = ph.h_col[c0 + in_c];
                                tiles_ptr[(size_t)ti * 256ull + p] = xv;
                                hw_ptr[(size_t)ti * 256ull + p] = hw;
                                e_sum += (double)hw * (double)xv * (double)xv;
                            }
                            drift_ptr[ti] = (float)((e_sum / 256.0) * (double)rmse);
                        }
                    };

                    auto unpack_tiles_for = [&](int k, uint32_t src_tile_off, const uint32_t* wout, const float* qout) {
                        const uint32_t tw = tfq5::tile_u32_words(r2_arr[k]);
                        const float* w_rot_k = &w_rot_2[(size_t)k * pad_R * pad_C];
                        float* E_k = &E_2[(size_t)k * pad_R * pad_C];
                        float* Q_k = &Q_blk_2[(size_t)k * pad_R * 128ull];
                        MatrixOut& out = *outs[k];
                        for (uint32_t gi = 0; gi < n_tiles_one; ++gi) {
                            uint32_t br = gi / 8u;
                            uint32_t tr8 = gi % 8u;
                            uint32_t bi = br * n_bc + bc;
                            float sc = tfq5::f16_bits_to_f32(sc_init_arr[k][bi]);
                            uint64_t rb_w_base = specs[k]->rowblk_word_offs[br];
                            uint64_t dst_w = rb_w_base + ((uint64_t)bc * 64ull + 8ull * tc8 + tr8) * tw;
                            uint32_t si = src_tile_off + gi;
                            std::memcpy(&out.words[(size_t)dst_w], &wout[(size_t)si * tw], tw * sizeof(uint32_t));
                            for (uint32_t p = 0; p < 256u; ++p) {
                                uint32_t l = p >> 3, jj = p & 7u;
                                uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                uint32_t r = (br * 8u + tr8) * 16u + out_r;
                                float qv = qout[(size_t)si * 256ull + p];
                                Q_k[(size_t)r * 128ull + tc8 * 16u + in_c] = qv;
                                E_k[(size_t)r * pad_C + c0 + in_c] = w_rot_k[(size_t)r * pad_C + c0 + in_c] - sc * qv;
                            }
                        }
                    };

                    if (same_rate) {
                        pack_tiles_for(0, 0u);
                        pack_tiles_for(1, n_tiles_one);
                        run_viterbi_batch(ws, r2_arr[0], 2u * n_tiles_one, 0u, 0u, 0u, true, true);
                        const uint32_t* wout = (const uint32_t*)[ws.b_wout contents];
                        const float* qout = (const float*)[ws.b_qout contents];
                        unpack_tiles_for(0, 0u, wout, qout);
                        unpack_tiles_for(1, n_tiles_one, wout, qout);
                    } else {
                        for (int k = 0; k < 2; ++k) {
                            pack_tiles_for(k, 0u);
                            run_viterbi_batch(ws, r2_arr[k], n_tiles_one, 0u, 0u, 0u, true, true);
                            const uint32_t* wout = (const uint32_t*)[ws.b_wout contents];
                            const float* qout = (const float*)[ws.b_qout contents];
                            unpack_tiles_for(k, 0u, wout, qout);
                        }
                    }
                }

                for (int k = 0; k < 2; ++k) {
                    ldlq_refit_block_scales_H_f32(
                        &w_rot_2[(size_t)k * pad_R * pad_C],
                        &Q_blk_2[(size_t)k * pad_R * 128ull],
                        &E_2[(size_t)k * pad_R * pad_C],
                        ph.H_rot_f32.data(),
                        pad_R, pad_C, bc,
                        sc_init_arr[k].data(), outs[k]->scales.data(), tot_sig[k], tot_err[k]
                    );
                }
            }

            const bool do_polish_su = (polish_su_opt == 1) || (polish_su_opt < 0 && do_polish && has_su_sv);
            for (int k = 0; k < 2; ++k) {
                MatrixOut& out = *outs[k];
                tfq5::Tfp5TensorMeta& m = out.meta;
                const TensorRateSpec& spec = *specs[k];
                const std::vector<float>& W_src = *W_srcs[k];
                if (do_polish) {
                    std::vector<double> U_pre, WH_pre;
                    const double* U_ptr = nullptr;
                    const double* WH_ptr = nullptr;
                    const float* H_f32_ptr = ph.H_raw_f32.data();
                    if (do_polish_su) {
                        U_pre.resize((size_t)pad_R * pad_C);
                        double U_blk[128 * 128];
                        for (uint32_t br = 0; br < n_br; ++br) {
                            const uint32_t r2 = (uint32_t)spec.rowblk_rates[br];
                            const uint64_t rb_w_base = spec.rowblk_word_offs[br];
                            const uint64_t blk_words_stride = 256ull * (uint64_t)r2;
                            for (uint32_t bc = 0; bc < n_bc; ++bc) {
                                decode_block_unrotated_f64(&out.words[rb_w_base + (uint64_t)bc * blk_words_stride], r2, pwv5.lut_fp16, U_blk);
                                for (uint32_t rr = 0; rr < 128u; ++rr) {
                                    std::memcpy(&U_pre[(size_t)(br * 128u + rr) * pad_C + bc * 128u], &U_blk[(size_t)rr * 128u], 128u * sizeof(double));
                                }
                            }
                        }
                        U_ptr = U_pre.data();
#ifdef TFQ5_USE_ACCELERATE
                        std::vector<float> WH_f((size_t)pad_R * pad_C);
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)pad_R, (int)pad_C, (int)pad_C,
                                    1.0f, W_src.data(), (int)pad_C, H_f32_ptr, (int)pad_C, 0.0f, WH_f.data(), (int)pad_C);
                        WH_pre.resize((size_t)pad_R * pad_C);
                        for (size_t idx = 0; idx < (size_t)pad_R * pad_C; ++idx) WH_pre[idx] = (double)WH_f[idx];
                        WH_ptr = WH_pre.data();
#endif
                    }
                    polish_chunk_2step(
                        W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                        true, true, su_f32_arr[k], sv_f16_arr[k], sv_f32_arr[k],
                        out.scales, 0u, out.words, 0ull,
                        ph.H_raw.data(), out.pstats, U_ptr, WH_ptr, H_f32_ptr
                    );
                    if (do_polish_su) {
                        if (polish_su_exact_H(
                                W_src.data(), pad_R, orig_R, pad_C, spec, pwv5,
                                true, su_f16_arr[k], su_f32_arr[k], sv_f32_arr[k],
                                out.scales.data(), out.words.data(), ph.H_raw.data(),
                                nullptr, nullptr, U_ptr, WH_ptr)) {
                            std::memcpy(&out.su_sv[m.su_off], su_f16_arr[k].data(), su_f16_arr[k].size() * sizeof(uint16_t));
                            PolishStats ps2{};
                            polish_chunk_2step(
                                W_src.data(), 0u, pad_R, orig_R, pad_C, spec, pwv5,
                                true, true, su_f32_arr[k], sv_f16_arr[k], sv_f32_arr[k],
                                out.scales, 0u, out.words, 0ull,
                                ph.H_raw.data(), ps2, U_ptr, WH_ptr, H_f32_ptr
                            );
                            out.pstats.err_frob_after = ps2.err_frob_after;
                            out.pstats.err_h_after = ps2.err_h_after;
                        }
                    }
                    std::memcpy(&out.su_sv[m.sv_off], sv_f16_arr[k].data(), sv_f16_arr[k].size() * sizeof(uint16_t));
                }
                m.weight_xxh64 = tfq_xxh64::hash(out.words.data(), (size_t)(m.word_count * sizeof(uint32_t)));
                m.snr_db = do_polish
                    ? (float)out.pstats.snr_after_db()
                    : ((tot_sig[k] > 0.0) ? (float)(10.0 * std::log10(tot_sig[k] / std::max(tot_err[k], 1e-18))) : 0.0f);
                out.is_mixed = false;
                out.uniform_rate_x2 = r2_arr[k];
                out.avg_bpw = spec.avg_bpw();
                out.pad_elems = (uint64_t)pad_R * (uint64_t)pad_C;
            }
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

            // Optional merge-gu shard when stage == "down"
            LoadedTfp5Shard gu_shard;
            std::map<std::string, size_t> gu_index;
            if (stage == "down" && !merge_gu_path.empty()) {
                if (!read_tfp5_shard(merge_gu_path, gu_shard)) {
                    fprintf(stderr, "Failed reading --merge-gu shard: %s\n", merge_gu_path.c_str());
                    return 1;
                }
                for (size_t i = 0; i < gu_shard.metas.size(); ++i) {
                    gu_index[std::string(gu_shard.metas[i].name)] = i;
                }
            }

            bool used_router = false;
            std::vector<int> ranks;
            if (trace_ranks.count(d.layer_idx)) {
                ranks = trace_ranks[d.layer_idx];
            } else {
                ranks = rank_moe_experts_datafree(cache, d, &used_router);
            }

            const int n_exp_run = (max_experts > 0 && max_experts < d.n_experts) ? max_experts : d.n_experts;
            const uint32_t pad_H = ((d.H + 127u) / 128u) * 128u;
            const uint32_t pad_I = ((d.I + 127u) / 128u) * 128u;
            static const char* kProjOut[3] = {"gate", "up", "down"};

            // Pre-ensure shard mmaps for this layer before spawning threads
            {
                std::vector<float> dummy;
                if (n_exp_run > 0) {
                    if (stage != "down") {
                        unpack_moe_expert_proj_to_f32(cache, d, 0, 0, pad_I, pad_H, fp8_lut, dummy);
                        unpack_moe_expert_proj_to_f32(cache, d, 0, 1, pad_I, pad_H, fp8_lut, dummy);
                    }
                    if (stage != "gu") {
                        unpack_moe_expert_proj_to_f32(cache, d, 0, 2, pad_H, pad_I, fp8_lut, dummy);
                    }
                }
            }

            // Results indexed by [e * 3 + p] (deterministic assembly order!)
            std::vector<MatrixOut> exp_results((size_t)n_exp_run * 3ull);
            std::vector<uint8_t>   exp_present((size_t)n_exp_run * 3ull, 0u);
            std::mutex cache_mu;
            std::atomic<int> next_exp{0};
            std::atomic<int> done_exp{0};

            // Precompute canonical signs su for pad_H once (shared by gate & up when eq == signs)
            std::vector<uint16_t> signs_su_H_f16(pad_H);
            std::vector<float>    signs_su_H_f32(pad_H);
            for (uint32_t c = 0; c < pad_H; ++c) {
                signs_su_H_f16[c] = tfq5::f32_to_f16_bits((float)det_sgn(0x12345678u, c));
                signs_su_H_f32[c] = tfq5::f16_bits_to_f32(signs_su_H_f16[c]);
            }

            auto worker_fn = [&](int wid) {
                @autoreleasepool {
                    WorkerScratch& ws = workers[wid];
                    std::vector<float> W_orig;
                    std::vector<double> H_raw_gu, H_raw_down;
                    PreparedHessian ph_gu_cached;
                    while (true) {
                        int e = next_exp.fetch_add(1);
                        if (e >= n_exp_run) break;
                        uint32_t base_r2 = expert_rate_x2_for_mode(mode, ranks[e], d.n_experts, default_r2);

                        // Preload shared gate_up Hessian once per expert if running gate/up
                        bool has_h_gu = false;
                        bool has_ph_gu_cached = false;
                        if (stage != "down" && hstore.loaded) {
                            std::string hk_g = resolve_moe_hessian_key(hstore, d.layer_idx, e, 0);
                            std::string hk_u = resolve_moe_hessian_key(hstore, d.layer_idx, e, 1);
                            if (!hk_g.empty() && hk_g == hk_u && hstore.load_matrix(hk_g, d.H, pad_H, H_raw_gu)) {
                                has_h_gu = true;
                                if (eq_mode == "signs" || eq_mode == "none") {
                                    std::vector<float> su_one(pad_H, 1.0f);
                                    prepare_rotated_hessian(H_raw_gu, (eq_mode == "signs") ? signs_su_H_f32 : su_one, pad_H, ph_gu_cached, damp_frac);
                                    has_ph_gu_cached = true;
                                }
                            }
                        }

                        // Fast fused gate+up LDLQ-H path (batches gate+up into 288-tile GPU dispatches, 100% bit-exact!)
                        bool fused_gu_done = false;
                        if (d.has_gate && stage != "down" && has_ph_gu_cached && eq_mode == "signs" && (2u * (pad_I / 16u)) <= ws.vit_batch) {
                            char tnm_g[64], fk_g[96], tnm_u[64], fk_u[96];
                            snprintf(tnm_g, sizeof(tnm_g), "e%03d.gate", e);
                            snprintf(fk_g,  sizeof(fk_g),  "L%02d.e%03d.gate", d.layer_idx, e);
                            snprintf(tnm_u, sizeof(tnm_u), "e%03d.up", e);
                            snprintf(fk_u,  sizeof(fk_u),  "L%02d.e%03d.up", d.layer_idx, e);
                            const RatePlanEntry* rpe_g = rplan.lookup(fk_g, tnm_g);
                            const RatePlanEntry* rpe_u = rplan.lookup(fk_u, tnm_u);
                            bool ok_g = (rpe_g != nullptr) ? (!rpe_g->mixed_rowblk && rpe_g->rate_x2 > 0u) : !mixed_rowblk;
                            bool ok_u = (rpe_u != nullptr) ? (!rpe_u->mixed_rowblk && rpe_u->rate_x2 > 0u) : !mixed_rowblk;
                            if (ok_g && ok_u) {
                                uint32_t r2_g = (rpe_g != nullptr) ? rpe_g->rate_x2 : std::min(max_r2, std::max(min_r2, has_proj_bits ? proj_r2[0] : base_r2));
                                uint32_t r2_u = (rpe_u != nullptr) ? rpe_u->rate_x2 : std::min(max_r2, std::max(min_r2, has_proj_bits ? proj_r2[1] : base_r2));
                                TensorRateSpec spec_g = TensorRateSpec::make_uniform(pad_I, pad_H, r2_g);
                                TensorRateSpec spec_u = TensorRateSpec::make_uniform(pad_I, pad_H, r2_u);
                                std::vector<float> W_g, W_u;
                                {
                                    std::lock_guard<std::mutex> lk(cache_mu);
                                    unpack_moe_expert_proj_to_f32(cache, d, e, 0, pad_I, pad_H, fp8_lut, W_g);
                                    unpack_moe_expert_proj_to_f32(cache, d, e, 1, pad_I, pad_H, fp8_lut, W_u);
                                }
                                quantize_gu_pair_ldlq(
                                    ws, tnm_g, tnm_u, d.I, d.H, pad_I, pad_H, W_g, W_u,
                                    spec_g, spec_u, ph_gu_cached, signs_su_H_f16, signs_su_H_f32,
                                    exp_results[(size_t)e * 3ull + 0], exp_results[(size_t)e * 3ull + 1]
                                );
                                exp_present[(size_t)e * 3ull + 0] = 1u;
                                exp_present[(size_t)e * 3ull + 1] = 1u;
                                fused_gu_done = true;
                            }
                        }

                        for (int p = 0; p < 3; ++p) {
                            if (!d.has_gate && p == 0) continue;
                            if (fused_gu_done && p < 2) continue;
                            if (stage == "gu" && p == 2) continue;
                            if (stage == "down" && p != 2) continue;

                            uint32_t orig_R = (p == 2) ? d.H : d.I;
                            uint32_t orig_C = (p == 2) ? d.I : d.H;
                            uint32_t pad_R  = (p == 2) ? pad_H : pad_I;
                            uint32_t pad_C  = (p == 2) ? pad_I : pad_H;

                            char tnm[64], full_key[96];
                            snprintf(tnm, sizeof(tnm), "e%03d.%s", e, kProjOut[p]);
                            snprintf(full_key, sizeof(full_key), "L%02d.e%03d.%s", d.layer_idx, e, kProjOut[p]);

                            {
                                std::lock_guard<std::mutex> lk(cache_mu);
                                unpack_moe_expert_proj_to_f32(cache, d, e, p, pad_R, pad_C, fp8_lut, W_orig);
                            }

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

                            const std::vector<double>* h_ptr = nullptr;
                            const PreparedHessian* ph_ptr = nullptr;
                            const std::vector<uint16_t>* su_c16 = nullptr;
                            const std::vector<float>* su_c32 = nullptr;

                            if (p != 2 && has_h_gu) {
                                h_ptr = &H_raw_gu;
                                if (has_ph_gu_cached) {
                                    ph_ptr = &ph_gu_cached;
                                    if (eq_mode == "signs") { su_c16 = &signs_su_H_f16; su_c32 = &signs_su_H_f32; }
                                }
                            } else if (hstore.loaded) {
                                std::string hk = resolve_moe_hessian_key(hstore, d.layer_idx, e, p);
                                if (!hk.empty() && hstore.load_matrix(hk, orig_C, pad_C, H_raw_down)) {
                                    h_ptr = &H_raw_down;
                                }
                            }

                            exp_results[(size_t)e * 3ull + p] = quantize_one_matrix(
                                ws, tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec,
                                h_ptr, ph_ptr, su_c16, su_c32
                            );
                            exp_present[(size_t)e * 3ull + p] = 1u;
                        }

                        int done = done_exp.fetch_add(1) + 1;
                        if ((hstore.loaded || n_exp_run >= 128) && (done % 64 == 0 || done == n_exp_run)) {
                            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lyr).count();
                            printf("  L%02d [%s]: %d/%d experts (%.1fs)\n", d.layer_idx, stage.c_str(), done, n_exp_run, el);
                            fflush(stdout);
                        }
                    }
                }
            };

            if (num_threads == 1) {
                worker_fn(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve((size_t)num_threads);
                for (int w = 0; w < num_threads; ++w) ths.emplace_back(worker_fn, w);
                for (auto& t : ths) t.join();
            }

            // Assemble final shard deterministically in canonical order: e000.{gate,up,down} ...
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

            auto append_mat = [&](MatrixOut& mo) {
                tfq5::Tfp5TensorMeta m = mo.meta;
                m.sc_off = (uint32_t)all_scales.size();
                all_scales.insert(all_scales.end(), mo.scales.begin(), mo.scales.end());
                if (m.flags & (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV)) {
                    uint32_t base_su = (uint32_t)all_su_sv.size();
                    m.su_off = (m.su_off != tfq5::NO_VEC) ? (base_su + m.su_off) : tfq5::NO_VEC;
                    m.sv_off = (m.sv_off != tfq5::NO_VEC) ? (base_su + m.sv_off) : tfq5::NO_VEC;
                    all_su_sv.insert(all_su_sv.end(), mo.su_sv.begin(), mo.su_sv.end());
                }
                m.word_off = (uint64_t)all_words.size();
                all_words.insert(all_words.end(), mo.words.begin(), mo.words.end());
                if (mo.has_bmeta) {
                    rel_bmeta_offs.push_back((uint64_t)all_block_meta.size());
                    all_block_meta.insert(all_block_meta.end(), mo.block_meta.begin(), mo.block_meta.end());
                } else {
                    rel_bmeta_offs.push_back(UINT64_MAX);
                }
                metas.push_back(m);

                if (mo.is_mixed) { mixed_snr_sum += m.snr_db; mixed_cnt++; }
                else if (mo.uniform_rate_x2 <= 10u) { tier_snr_sum[mo.uniform_rate_x2] += m.snr_db; tier_snr_cnt[mo.uniform_rate_x2]++; }
                tot_pad_elems += mo.pad_elems;
                weighted_bpw_sum += mo.avg_bpw * (double)mo.pad_elems;
                if (mo.used_ldlq) n_ldlq_mats++;
                layer_ps.sig_frob        += mo.pstats.sig_frob;
                layer_ps.err_frob_before += mo.pstats.err_frob_before;
                layer_ps.err_frob_after  += mo.pstats.err_frob_after;
                layer_ps.sig_h           += mo.pstats.sig_h;
                layer_ps.err_h_before    += mo.pstats.err_h_before;
                layer_ps.err_h_after     += mo.pstats.err_h_after;
                if (mo.pstats.has_h) layer_ps.has_h = true;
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
                uint32_t old_sc_off = m.sc_off;
                uint32_t old_su_off = m.su_off;
                uint32_t old_sv_off = m.sv_off;
                uint64_t old_w_off  = m.word_off;

                m.sc_off = (uint32_t)all_scales.size();
                all_scales.insert(all_scales.end(),
                                  gu_shard.scales.begin() + old_sc_off,
                                  gu_shard.scales.begin() + old_sc_off + n_blk);
                if ((m.flags & tfq5::FLAG_HAS_SU) && old_su_off != tfq5::NO_VEC) {
                    m.su_off = (uint32_t)all_su_sv.size();
                    all_su_sv.insert(all_su_sv.end(),
                                     gu_shard.su_sv.begin() + old_su_off,
                                     gu_shard.su_sv.begin() + old_su_off + m.C);
                } else {
                    m.su_off = tfq5::NO_VEC;
                }
                if ((m.flags & tfq5::FLAG_HAS_SV) && old_sv_off != tfq5::NO_VEC) {
                    m.sv_off = (uint32_t)all_su_sv.size();
                    all_su_sv.insert(all_su_sv.end(),
                                     gu_shard.su_sv.begin() + old_sv_off,
                                     gu_shard.su_sv.begin() + old_sv_off + m.R);
                } else {
                    m.sv_off = tfq5::NO_VEC;
                }
                m.word_off = (uint64_t)all_words.size();
                all_words.insert(all_words.end(),
                                 gu_shard.words.begin() + (size_t)old_w_off,
                                 gu_shard.words.begin() + (size_t)(old_w_off + m.word_count));
                if ((m.flags & tfq5::FLAG_PER_ROWBLK_RATE) && gu_shard.rel_bmeta_offs[idx] != UINT64_MAX) {
                    uint64_t bm_bytes = tfq5::rowblk_meta_bytes(m.R / 128u);
                    rel_bmeta_offs.push_back((uint64_t)all_block_meta.size());
                    all_block_meta.insert(all_block_meta.end(),
                                          gu_shard.block_meta.begin() + (size_t)gu_shard.rel_bmeta_offs[idx],
                                          gu_shard.block_meta.begin() + (size_t)(gu_shard.rel_bmeta_offs[idx] + bm_bytes));
                } else {
                    rel_bmeta_offs.push_back(UINT64_MAX);
                }
                metas.push_back(m);
                uint64_t pe = (uint64_t)m.R * (uint64_t)m.C;
                double bpw = (pe > 0) ? ((double)m.word_count * 32.0 / (double)pe) : 0.0;
                tot_pad_elems += pe;
                weighted_bpw_sum += bpw * (double)pe;
                if (m.rate_x2 >= 3u && m.rate_x2 <= 10u) {
                    tier_snr_sum[m.rate_x2] += m.snr_db;
                    tier_snr_cnt[m.rate_x2]++;
                } else {
                    mixed_snr_sum += m.snr_db;
                    mixed_cnt++;
                }
            };

            for (int e = 0; e < n_exp_run; ++e) {
                for (int p = 0; p < 3; ++p) {
                    if (!d.has_gate && p == 0) continue;
                    char tnm[64];
                    snprintf(tnm, sizeof(tnm), "e%03d.%s", e, kProjOut[p]);
                    if (exp_present[(size_t)e * 3ull + p]) {
                        append_mat(exp_results[(size_t)e * 3ull + p]);
                    } else if (stage == "down" && !merge_gu_path.empty() && p != 2) {
                        append_from_gu_shard(tnm);
                    }
                }
            }

            // 2. Optional shared experts: shared.{gate,up,down}
            if (d.has_shared && stage != "gu") {
                static const char* kShSrc[3] = {"gate_proj", "up_proj", "down_proj"};
                const uint32_t pad_SI = ((d.shared_I + 127u) / 128u) * 128u;
                std::vector<float> W_orig;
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
                    auto mo = quantize_one_matrix(workers[0], tnm, orig_R, orig_C, pad_R, pad_C, W_orig, spec, h_ptr, nullptr, nullptr, nullptr);
                    append_mat(mo);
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
            printf("TFQ5 MoE Metal L%02d (%s, E=%d/%d, H=%u I=%u%s, stg=%s, eq=%s%s%s, T=%d) -> %s (%.2f MiB, avg=%.3f bpw) in %.2fs | SNR:",
                   d.layer_idx, d.fmt_tag.c_str(), n_exp_run, d.n_experts, d.H, d.I,
                   d.has_shared ? "+shared" : "", stage.c_str(), eq_mode.c_str(),
                   n_ldlq_mats > 0 ? ", LDLQ-H" : "",
                   do_polish ? ", polish2" : "", num_threads,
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
    }
    return 0;
}
