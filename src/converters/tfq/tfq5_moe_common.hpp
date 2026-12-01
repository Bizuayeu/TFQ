#pragma once
// ============================================================================
// TFQ5 Frontier MoE Shared Host Utilities (Metal & CUDA 100% Bit-Identical)
//
// Auto-detects and unpacks real MoE checkpoints into deterministic float32:
//   1. Inkling-2 (NVFP4 + MXFP8 + BF16 3D interleaved w13_weight / w2_weight)
//   2. GLM-5.3 / GLM-5.3-Flash / Mixtral / DeepSeek (per-expert 2D FP8/NVFP4/BF16/F16/F32)
//   3. FlashNext (3D stacked switch_mlp/experts BF16/FP8/NVFP4/MLX-Q8)
//
// Supports:
//   - Per-expert router-heat ranking (trace-guided or 100% data-free)
//   - 5-tier 0.5 bpw heat allocation (`heat43525`: 4.0/3.5/3.0/2.5/2.0 bpw, ~2.52 bpw)
//     plus `uniform`, `heat4325`, `heat35325`, `heat43`, `heat32`, `heat352520`
//   - Per-projection rates (`--proj-bits G,U,D`, `--down-boost`)
//   - Per-128-row-block mixed rates (`--mixed-rowblk`, `--rate-plan JSON`)
//   - Emits standard TFP5 v5 shards (`moe_L{ll}.tffp5` with `e{eee}.{gate,up,down}`
//     and optional `shared.{gate,up,down}`)
// ============================================================================
#include "tfq5_common.hpp"
#include <fcntl.h>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <unistd.h>

namespace tfq5_moe {

using namespace tfq5_conv;

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float bf16_round_f32(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    r &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &r, sizeof(out));
    return out;
}

static inline float nvfp4_outer_scale(float amax_e, float den, const std::string& ctx) {
    if (!std::isfinite(amax_e) || !std::isfinite(den) || den == 0.0f) {
        fprintf(stderr, "Error: non-finite or zero NVFP4 outer scale in %s (amax=%g, den=%g)\n",
                ctx.c_str(), amax_e, den);
        std::exit(1);
    }
    float out = bf16_round_f32(amax_e) / bf16_round_f32(den);
    if (!std::isfinite(out)) {
        fprintf(stderr, "Error: non-finite NVFP4 outer quotient in %s (amax=%g, den=%g)\n",
                ctx.c_str(), amax_e, den);
        std::exit(1);
    }
    return out;
}

static inline float e4m3_to_f32(uint8_t b) {
    int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return 0.0f;
    float v = (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    return s ? -v : v;
}

static inline float e2m1_to_f32(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

static inline float e8m0_to_f32(uint8_t sb) {
    if (sb == 0u) return 5.8774717541114375e-39f; // 0x1p-127f
    uint32_t u = (uint32_t)sb << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float read_scalar_f32(const uint8_t* ptr, const std::string& dtype, size_t idx) {
    if (dtype == "F32")  return reinterpret_cast<const float*>(ptr)[idx];
    if (dtype == "BF16") return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    if (dtype == "F16")  return tfq5::f16_bits_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    if (dtype == "F64")  return (float)reinterpret_cast<const double*>(ptr)[idx];
    return 0.0f;
}

// ============================================================================
// Arbitrary-Rank Safetensors mmap Cache (single file, index.json, or dir scan)
// ============================================================================
struct TensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t len = 0;
};

struct MoeShardCache {
    struct Entry {
        int fd = -1;
        uint8_t* ptr = nullptr;
        size_t len = 0;
        uint64_t data_base = 0;
        std::map<std::string, TensorInfo> tensors;
    };
    std::string model_dir;
    std::map<std::string, std::string> weight_map;
    std::map<std::string, Entry> shards;

    static void parse_header(const std::string& hdr, std::map<std::string, TensorInfo>& out) {
        size_t pos = 0;
        while (pos < hdr.size()) {
            size_t q1 = hdr.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = hdr.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
            size_t col = hdr.find(':', q2);
            if (col == std::string::npos) break;
            size_t p = col + 1;
            while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t')) ++p;
            if (p >= hdr.size() || hdr[p] != '{') { pos = q2 + 1; continue; }
            int depth = 0;
            size_t end_obj = p;
            bool in_str = false;
            for (; end_obj < hdr.size(); ++end_obj) {
                char ch = hdr[end_obj];
                if (ch == '"' && (end_obj == 0 || hdr[end_obj - 1] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (ch == '{') depth++;
                    else if (ch == '}') { depth--; if (depth == 0) break; }
                }
            }
            if (key != "__metadata__" && end_obj < hdr.size()) {
                std::string obj = hdr.substr(p, end_obj - p + 1);
                TensorInfo ti;
                size_t dt_k = obj.find("\"dtype\"");
                if (dt_k != std::string::npos) {
                    size_t dq1 = obj.find('"', obj.find(':', dt_k) + 1);
                    size_t dq2 = obj.find('"', dq1 + 1);
                    if (dq1 != std::string::npos && dq2 != std::string::npos)
                        ti.dtype = obj.substr(dq1 + 1, dq2 - dq1 - 1);
                }
                size_t sh_k = obj.find("\"shape\"");
                if (sh_k != std::string::npos) {
                    size_t lb = obj.find('[', sh_k);
                    size_t rb = obj.find(']', lb);
                    if (lb != std::string::npos && rb != std::string::npos) {
                        std::string arr = obj.substr(lb + 1, rb - lb - 1);
                        const char* s = arr.c_str();
                        while (*s) {
                            while (*s && (*s == ' ' || *s == ',' || *s == '\n' || *s == '\t')) ++s;
                            if (!*s) break;
                            char* ep = nullptr;
                            long long v = std::strtoll(s, &ep, 10);
                            if (ep == s) break;
                            ti.shape.push_back((int64_t)v);
                            s = ep;
                        }
                    }
                }
                size_t do_k = obj.find("\"data_offsets\"");
                if (do_k != std::string::npos) {
                    size_t lb = obj.find('[', do_k);
                    uint64_t a = 0, b = 0;
                    if (lb != std::string::npos && sscanf(obj.c_str() + lb, "[ %llu , %llu ]",
                        (unsigned long long*)&a, (unsigned long long*)&b) == 2 && b >= a) {
                        ti.off = a;
                        ti.len = b - a;
                    }
                }
                out[key] = std::move(ti);
            }
            pos = end_obj + 1;
        }
    }

    void init(const std::string& path) {
        struct stat sb{};
        if (stat(path.c_str(), &sb) != 0) {
            fprintf(stderr, "MoE checkpoint path not found: %s\n", path.c_str());
            std::exit(1);
        }
        if (S_ISREG(sb.st_mode)) {
            fs::path p(path);
            model_dir = p.has_parent_path() ? p.parent_path().string() : ".";
            std::string fn = p.filename().string();
            Entry& sh = ensure_shard(fn);
            for (const auto& kv : sh.tensors) weight_map[kv.first] = fn;
            return;
        }
        model_dir = path;
        std::string idx_path = model_dir + "/model.safetensors.index.json";
        std::ifstream f(idx_path);
        if (f.good()) {
            std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            size_t pos = txt.find("\"weight_map\"");
            if (pos != std::string::npos) {
                pos = txt.find('{', pos);
                size_t end = txt.find('}', pos);
                std::string body = txt.substr(pos + 1, end - pos - 1);
                size_t i = 0;
                while (i < body.size()) {
                    size_t q1 = body.find('"', i); if (q1 == std::string::npos) break;
                    size_t q2 = body.find('"', q1 + 1);
                    size_t q3 = body.find('"', q2 + 1);
                    size_t q4 = body.find('"', q3 + 1);
                    if (q4 == std::string::npos) break;
                    weight_map[body.substr(q1 + 1, q2 - q1 - 1)] = body.substr(q3 + 1, q4 - q3 - 1);
                    i = q4 + 1;
                }
                if (!weight_map.empty()) return;
            }
        }
        // Directory scan for all *.safetensors
        std::vector<std::string> files;
        DIR* d = opendir(model_dir.c_str());
        if (!d) { fprintf(stderr, "Cannot open dir %s\n", model_dir.c_str()); std::exit(1); }
        while (auto* ent = readdir(d)) {
            std::string fn = ent->d_name;
            if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") files.push_back(fn);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            fprintf(stderr, "No .safetensors files found in %s\n", model_dir.c_str());
            std::exit(1);
        }
        for (const auto& fn : files) {
            Entry& sh = ensure_shard(fn);
            for (const auto& kv : sh.tensors) weight_map[kv.first] = fn;
        }
    }

    Entry& ensure_shard(const std::string& shard) {
        auto sit = shards.find(shard);
        if (sit != shards.end()) return sit->second;
        std::string path = model_dir + "/" + shard;
        Entry e;
        e.fd = open(path.c_str(), O_RDONLY);
        if (e.fd < 0) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
        struct stat st{};
        fstat(e.fd, &st);
        e.len = (size_t)st.st_size;
        if (e.len < 8) { fprintf(stderr, "Truncated safetensors %s\n", path.c_str()); std::exit(1); }
        e.ptr = (uint8_t*)mmap(nullptr, e.len, PROT_READ, MAP_PRIVATE, e.fd, 0);
        if (e.ptr == MAP_FAILED) { fprintf(stderr, "mmap failed on %s\n", path.c_str()); std::exit(1); }
        uint64_t hl = 0;
        std::memcpy(&hl, e.ptr, 8);
        if (hl > e.len - 8) { fprintf(stderr, "Corrupt safetensors header in %s\n", path.c_str()); std::exit(1); }
        e.data_base = 8 + hl;
        std::string hdr((const char*)e.ptr + 8, (size_t)hl);
        parse_header(hdr, e.tensors);
        auto res = shards.emplace(shard, std::move(e));
        return res.first->second;
    }

    bool has_tensor(const std::string& name) const { return weight_map.count(name) > 0; }

    const uint8_t* get_tensor(const std::string& name, TensorInfo* out_info = nullptr) {
        auto it = weight_map.find(name);
        if (it == weight_map.end()) {
            fprintf(stderr, "Missing tensor in weight_map: %s\n", name.c_str());
            std::exit(1);
        }
        Entry& sh = ensure_shard(it->second);
        auto tit = sh.tensors.find(name);
        if (tit == sh.tensors.end()) {
            fprintf(stderr, "Missing tensor %s inside shard %s\n", name.c_str(), it->second.c_str());
            std::exit(1);
        }
        if (out_info) *out_info = tit->second;
        return sh.ptr + sh.data_base + tit->second.off;
    }

    void evict_all() {
        for (auto& kv : shards) {
            if (kv.second.ptr && kv.second.ptr != MAP_FAILED) munmap(kv.second.ptr, kv.second.len);
            if (kv.second.fd >= 0) close(kv.second.fd);
        }
        shards.clear();
    }
    ~MoeShardCache() { evict_all(); }
};

// ============================================================================
// MoE Architecture Auto-Detection & Layer Descriptor
// ============================================================================
enum class MoeArch {
    INKLING2,   // 3D interleaved w13_weight / w2_weight (NVFP4, MXFP8, or BF16/F16/F32)
    PER_EXPERT, // GLM-5.3 / Mixtral / DeepSeek per-expert 2D tensors (FP8, NVFP4, BF16/F16/F32)
    STACKED_3D, // FlashNext 3D stacked gate_proj/up_proj/down_proj (BF16/FP8/NVFP4/MLX-Q8)
    ERGO        // Amazon Ergo 2-proj 3D stacked feed_forward.{up_proj,down_proj} (MXFP4 or BF16)
};

struct MoeLayerDesc {
    int layer_idx = 0;
    MoeArch arch = MoeArch::INKLING2;
    std::string prefix;       // e.g. "model.llm.layers.0.mlp" or "layers.1.feed_forward"
    std::string stack_sub;    // for STACKED_3D: "switch_mlp" or "experts"
    std::string proj_g = "gate_proj", proj_u = "up_proj", proj_d = "down_proj";
    std::string shared_pfx;   // empty if no shared experts
    std::string fmt_tag;      // "NVFP4", "MXFP4", "MXFP8", "FP8", "BF16", "F16", "F32", "MLX-Q8"
    int n_experts = 0;
    uint32_t H = 0, I = 0;    // hidden_size (down orig_R / gu orig_C), inter_size (gu orig_R / down orig_C)
    bool has_gate = true;     // false for 2-projection MoEs (e.g. Amazon Ergo up+down)
    bool has_shared = false;
    uint32_t shared_I = 0;
};

static inline std::vector<int> discover_moe_layers(MoeShardCache& cache) {
    std::set<int> layers;
    for (const auto& kv : cache.weight_map) {
        const std::string& nm = kv.first;
        bool is_moe = (nm.find(".experts.") != std::string::npos)
                   || (nm.find(".switch_mlp.") != std::string::npos)
                   || (nm.find(".feed_forward.up_proj") != std::string::npos && nm.find("shared") == std::string::npos);
        if (!is_moe) continue;
        size_t pos = nm.find("layers.");
        if (pos == std::string::npos) continue;
        pos += 7;
        int l = 0;
        bool any = false;
        while (pos < nm.size() && std::isdigit((unsigned char)nm[pos])) {
            l = l * 10 + (nm[pos++] - '0');
            any = true;
        }
        if (any) layers.insert(l);
    }
    return std::vector<int>(layers.begin(), layers.end());
}

static inline bool detect_moe_layer(MoeShardCache& cache, int lyr, MoeLayerDesc& d) {
    d = MoeLayerDesc{};
    d.layer_idx = lyr;

    static const char* kLayerPrefixes[] = {
        "model.llm.layers",
        "model.language_model.layers",
        "model.layers",
        "language_model.model.layers"
    };
    static const char* kMlpSub[] = {"mlp", "block_sparse_moe"};

    auto probe_shared = [&](const std::string& mlp_pfx) {
        for (const char* sp : {"shared_experts", "shared_expert"}) {
            std::string cand = mlp_pfx + "." + sp;
            if (cache.has_tensor(cand + ".gate_proj.weight") &&
                cache.has_tensor(cand + ".up_proj.weight") &&
                cache.has_tensor(cand + ".down_proj.weight")) {
                TensorInfo ti;
                cache.get_tensor(cand + ".gate_proj.weight", &ti);
                if (ti.shape.size() == 2) {
                    d.has_shared = true;
                    d.shared_pfx = cand;
                    d.shared_I = (uint32_t)ti.shape[0];
                    return;
                }
            }
        }
    };

    for (const char* lp : kLayerPrefixes) {
        for (const char* ms : kMlpSub) {
            char buf[256];
            snprintf(buf, sizeof(buf), "%s.%d.%s", lp, lyr, ms);
            std::string mlp_pfx = buf;

            // 1. Inkling-2 3D interleaved w13_weight + w2_weight
            std::string w13 = mlp_pfx + ".experts.w13_weight";
            std::string w2  = mlp_pfx + ".experts.w2_weight";
            if (cache.has_tensor(w13) && cache.has_tensor(w2)) {
                TensorInfo t13, t2;
                cache.get_tensor(w13, &t13);
                cache.get_tensor(w2, &t2);
                if (t13.shape.size() == 3 && t2.shape.size() == 3 && t13.shape[0] == t2.shape[0]) {
                    d.arch = MoeArch::INKLING2;
                    d.prefix = mlp_pfx;
                    d.n_experts = (int)t13.shape[0];
                    d.I = (uint32_t)(t13.shape[1] / 2);
                    d.H = (uint32_t)t2.shape[1];
                    if (t13.dtype == "U8" && cache.has_tensor(mlp_pfx + ".experts.w13_weight_amax")) {
                        d.fmt_tag = "NVFP4";
                    } else if (t13.dtype == "F8_E4M3" && cache.has_tensor(mlp_pfx + ".experts.w13_weight_scale")) {
                        d.fmt_tag = "MXFP8";
                    } else {
                        d.fmt_tag = t13.dtype;
                    }
                    probe_shared(mlp_pfx);
                    return true;
                }
            }

            // 2. Stacked 3D switch_mlp / experts (FlashNext / Qwen3-MoE stacked)
            for (const char* sub : {"switch_mlp", "experts"}) {
                std::string g3 = mlp_pfx + "." + sub + ".gate_proj.weight";
                std::string u3 = mlp_pfx + "." + sub + ".up_proj.weight";
                std::string d3 = mlp_pfx + "." + sub + ".down_proj.weight";
                if (cache.has_tensor(g3) && cache.has_tensor(u3) && cache.has_tensor(d3)) {
                    TensorInfo tg, td;
                    cache.get_tensor(g3, &tg);
                    cache.get_tensor(d3, &td);
                    if (tg.shape.size() == 3 && td.shape.size() == 3 && tg.shape[0] == td.shape[0]) {
                        d.arch = MoeArch::STACKED_3D;
                        d.prefix = mlp_pfx;
                        d.stack_sub = sub;
                        d.n_experts = (int)tg.shape[0];
                        d.I = (uint32_t)tg.shape[1];
                        d.H = (uint32_t)td.shape[1];
                        if (tg.dtype == "U8" && cache.has_tensor(mlp_pfx + "." + sub + ".gate_proj.scales")) {
                            d.fmt_tag = "MLX-Q8";
                        } else if (tg.dtype == "U8" && cache.has_tensor(mlp_pfx + "." + sub + ".gate_proj.weight_scale")) {
                            d.fmt_tag = "NVFP4";
                        } else if (tg.dtype == "F8_E4M3") {
                            d.fmt_tag = "FP8";
                        } else {
                            d.fmt_tag = tg.dtype;
                        }
                        probe_shared(mlp_pfx);
                        return true;
                    }
                }
            }

            // 3. Per-expert 2D (GLM-5.3 / GLM-5.3-Flash / Mixtral / DeepSeek)
            struct NameTriple { const char* g; const char* u; const char* d; };
            static const NameTriple kTriples[] = {
                {"gate_proj", "up_proj", "down_proj"},
                {"w1", "w3", "w2"}
            };
            for (const auto& tr : kTriples) {
                std::string g0 = mlp_pfx + ".experts.0." + tr.g + ".weight";
                std::string d0 = mlp_pfx + ".experts.0." + tr.d + ".weight";
                if (cache.has_tensor(g0) && cache.has_tensor(d0)) {
                    TensorInfo tg, td;
                    cache.get_tensor(g0, &tg);
                    cache.get_tensor(d0, &td);
                    if (tg.shape.size() == 2 && td.shape.size() == 2) {
                        d.arch = MoeArch::PER_EXPERT;
                        d.prefix = mlp_pfx;
                        d.proj_g = tr.g; d.proj_u = tr.u; d.proj_d = tr.d;
                        d.I = (uint32_t)tg.shape[0];
                        d.H = (uint32_t)td.shape[0];
                        int ne = 0;
                        while (true) {
                            char ep[256];
                            snprintf(ep, sizeof(ep), "%s.experts.%d.%s.weight", mlp_pfx.c_str(), ne, tr.g);
                            if (!cache.has_tensor(ep)) break;
                            ++ne;
                        }
                        d.n_experts = ne;
                        if (tg.dtype == "U8" && cache.has_tensor(mlp_pfx + ".experts.0." + tr.g + ".weight_scale")) {
                            d.fmt_tag = "NVFP4";
                        } else if (tg.dtype == "F8_E4M3") {
                            d.fmt_tag = "FP8";
                        } else {
                            d.fmt_tag = tg.dtype;
                        }
                        probe_shared(mlp_pfx);
                        return true;
                    }
                }
            }
        }
    }

    // 4. Amazon Ergo 2-projection 3D stacked feed_forward.{up_proj,down_proj} (MXFP4 or BF16/F16/F32)
    for (const char* lp : {"layers", "model.layers"}) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s.%d.feed_forward", lp, lyr);
        std::string ffn_pfx = buf;
        std::string u3 = ffn_pfx + ".up_proj";
        std::string d3 = ffn_pfx + ".down_proj";
        if (cache.has_tensor(u3) && cache.has_tensor(d3)) {
            TensorInfo tu, td;
            cache.get_tensor(u3, &tu);
            cache.get_tensor(d3, &td);
            if (tu.shape.size() == 3 && td.shape.size() == 3 && tu.shape[0] == td.shape[0]) {
                d.arch = MoeArch::ERGO;
                d.prefix = ffn_pfx;
                d.n_experts = (int)tu.shape[0];
                d.has_gate = false;
                d.has_shared = false; // keep BF16 shared_up_proj/shared_down_proj intact in non-MoE
                if (tu.dtype == "U8" && cache.has_tensor(u3 + "_scale") && cache.has_tensor(d3 + "_scale")) {
                    // MXFP4: up_proj [E, I, H/2], down_proj [E, H, I/2] (standard [out, in/2] layout)
                    d.I = (uint32_t)tu.shape[1];
                    d.H = (uint32_t)td.shape[1];
                    d.fmt_tag = "MXFP4";
                } else {
                    // BF16/F16/F32: Amazon-FMR/Ergo-bf16 stores [E, H, I] / [E, I, H]
                    d.H = (uint32_t)tu.shape[1];
                    d.I = (uint32_t)tu.shape[2];
                    d.fmt_tag = tu.dtype;
                }
                return true;
            }
        }
    }
    return false;
}

// ============================================================================
// Deterministic Float32 Matrix Unpacking (Zero-Padded to [pad_R, pad_C])
// ============================================================================
static inline void build_fp8_e4m3_lut(float lut[256]) {
    for (int i = 0; i < 256; ++i) lut[i] = e4m3_to_f32((uint8_t)i);
}

static inline void unpack_2d_tensor_to_f32(
    MoeShardCache& cache,
    const std::string& base_no_weight,
    uint32_t orig_R,
    uint32_t orig_C,
    uint32_t pad_R,
    uint32_t pad_C,
    const float fp8_lut[256],
    std::vector<float>& out
) {
    out.assign((size_t)pad_R * pad_C, 0.0f);
    TensorInfo ti;
    const uint8_t* ptr = cache.get_tensor(base_no_weight + ".weight", &ti);

    if (ti.dtype == "F8_E4M3") {
        std::string sc_inv_nm = base_no_weight + ".weight_scale_inv";
        std::string sc_mx_nm  = base_no_weight + ".weight_scale";
        if (cache.has_tensor(sc_inv_nm)) {
            TensorInfo si;
            const uint8_t* sp = cache.get_tensor(sc_inv_nm, &si);
            uint32_t sc_r = (si.shape.size() >= 1) ? (uint32_t)si.shape[0] : 1u;
            uint32_t sc_c = (si.shape.size() >= 2) ? (uint32_t)si.shape[1] : 1u;
            uint32_t br_sz = std::max(1u, (orig_R + sc_r - 1u) / sc_r);
            uint32_t bc_sz = std::max(1u, (orig_C + sc_c - 1u) / sc_c);
            for (uint32_t r = 0; r < orig_R; ++r) {
                uint32_t sri = std::min(r / br_sz, sc_r - 1u);
                const uint8_t* crow = ptr + (size_t)r * orig_C;
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    uint32_t sci = std::min(c / bc_sz, sc_c - 1u);
                    float sc = read_scalar_f32(sp, si.dtype, (size_t)sri * sc_c + sci);
                    dst[c] = fp8_lut[crow[c]] * sc;
                }
            }
            return;
        }
        if (cache.has_tensor(sc_mx_nm)) {
            TensorInfo si;
            const uint8_t* sp = cache.get_tensor(sc_mx_nm, &si);
            if (si.dtype == "U8" && si.shape.size() == 2 && si.shape[1] == (int64_t)(orig_C / 32u)) {
                for (uint32_t r = 0; r < orig_R; ++r) {
                    const uint8_t* crow = ptr + (size_t)r * orig_C;
                    const uint8_t* srow = sp + (size_t)r * (orig_C >> 5);
                    float* dst = &out[(size_t)r * pad_C];
                    for (uint32_t c = 0; c < orig_C; ++c) dst[c] = fp8_lut[crow[c]] * e8m0_to_f32(srow[c >> 5]);
                }
                return;
            }
        }
        // Unscaled FP8 fallback
        for (uint32_t r = 0; r < orig_R; ++r) {
            const uint8_t* crow = ptr + (size_t)r * orig_C;
            float* dst = &out[(size_t)r * pad_C];
            for (uint32_t c = 0; c < orig_C; ++c) dst[c] = fp8_lut[crow[c]];
        }
        return;
    }

    if (ti.dtype == "U8" && cache.has_tensor(base_no_weight + ".weight_scale")) {
        TensorInfo si;
        const uint8_t* sp = cache.get_tensor(base_no_weight + ".weight_scale", &si);
        float outer = 1.0f;
        if (cache.has_tensor(base_no_weight + ".weight_amax") &&
            cache.has_tensor(base_no_weight + ".weight_outer_scale_denominator")) {
            TensorInfo ai, di;
            const uint8_t* ap = cache.get_tensor(base_no_weight + ".weight_amax", &ai);
            const uint8_t* dp = cache.get_tensor(base_no_weight + ".weight_outer_scale_denominator", &di);
            outer = nvfp4_outer_scale(read_scalar_f32(ap, ai.dtype, 0), read_scalar_f32(dp, di.dtype, 0), base_no_weight);
        }
        for (uint32_t r = 0; r < orig_R; ++r) {
            const uint8_t* crow = ptr + (size_t)r * (orig_C >> 1);
            const uint8_t* srow = sp + (size_t)r * (orig_C >> 4);
            float* dst = &out[(size_t)r * pad_C];
            for (uint32_t c = 0; c < orig_C; ++c) {
                uint8_t byte = crow[c >> 1];
                uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 15u);
                dst[c] = (e2m1_to_f32(nib) * fp8_lut[srow[c >> 4]]) * outer;
            }
        }
        return;
    }

    // Standard BF16 / F16 / F32 / F64
    for (uint32_t r = 0; r < orig_R; ++r) {
        float* dst = &out[(size_t)r * pad_C];
        for (uint32_t c = 0; c < orig_C; ++c) {
            dst[c] = read_scalar_f32(ptr, ti.dtype, (size_t)r * orig_C + c);
        }
    }
}

// Unpack expert `e`, projection `proj` (0=gate, 1=up, 2=down) into zero-padded float32[pad_R * pad_C]
static inline void unpack_moe_expert_proj_to_f32(
    MoeShardCache& cache,
    const MoeLayerDesc& d,
    int e,
    int proj, // 0=gate, 1=up, 2=down
    uint32_t pad_R,
    uint32_t pad_C,
    const float fp8_lut[256],
    std::vector<float>& out
) {
    const uint32_t orig_R = (proj == 2) ? d.H : d.I;
    const uint32_t orig_C = (proj == 2) ? d.I : d.H;
    out.assign((size_t)pad_R * pad_C, 0.0f);

    if (d.arch == MoeArch::INKLING2) {
        const bool is_w13 = (proj < 2);
        const std::string stem = d.prefix + ".experts." + (is_w13 ? "w13" : "w2");
        const uint32_t row0 = (proj == 1) ? 1u : 0u;
        const uint32_t row_step = is_w13 ? 2u : 1u;
        const uint32_t total_src_rows = is_w13 ? (2u * d.I) : d.H;

        TensorInfo tw;
        const uint8_t* w_all = cache.get_tensor(stem + "_weight", &tw);

        if (d.fmt_tag == "NVFP4") {
            TensorInfo ts, ta, td;
            const uint8_t* s_all = cache.get_tensor(stem + "_weight_scale", &ts);
            const uint8_t* a_all = cache.get_tensor(stem + "_weight_amax", &ta);
            const uint8_t* d_all = cache.get_tensor(stem + "_weight_outer_scale_denominator", &td);
            float outer = nvfp4_outer_scale(
                read_scalar_f32(a_all, ta.dtype, (size_t)e),
                read_scalar_f32(d_all, td.dtype, 0),
                stem + ".e" + std::to_string(e)
            );
            const uint8_t* w_e = w_all + (size_t)e * total_src_rows * (orig_C >> 1);
            const uint8_t* s_e = s_all + (size_t)e * total_src_rows * (orig_C >> 4);
            for (uint32_t r = 0; r < orig_R; ++r) {
                uint32_t sr = row0 + r * row_step;
                const uint8_t* crow = w_e + (size_t)sr * (orig_C >> 1);
                const uint8_t* srow = s_e + (size_t)sr * (orig_C >> 4);
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    uint8_t byte = crow[c >> 1];
                    uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 15u);
                    dst[c] = (e2m1_to_f32(nib) * fp8_lut[srow[c >> 4]]) * outer;
                }
            }
            return;
        }

        if (d.fmt_tag == "MXFP8") {
            TensorInfo ts;
            const uint8_t* s_all = cache.get_tensor(stem + "_weight_scale", &ts);
            const uint8_t* w_e = w_all + (size_t)e * total_src_rows * orig_C;
            const uint8_t* s_e = s_all + (size_t)e * total_src_rows * (orig_C >> 5);
            for (uint32_t r = 0; r < orig_R; ++r) {
                uint32_t sr = row0 + r * row_step;
                const uint8_t* crow = w_e + (size_t)sr * orig_C;
                const uint8_t* srow = s_e + (size_t)sr * (orig_C >> 5);
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    dst[c] = fp8_lut[crow[c]] * e8m0_to_f32(srow[c >> 5]);
                }
            }
            return;
        }

        // BF16 / F16 / F32 3D interleaved
        size_t esz = (tw.dtype == "F32") ? 4u : ((tw.dtype == "F64") ? 8u : 2u);
        const uint8_t* w_e = w_all + (size_t)e * total_src_rows * orig_C * esz;
        for (uint32_t r = 0; r < orig_R; ++r) {
            uint32_t sr = row0 + r * row_step;
            float* dst = &out[(size_t)r * pad_C];
            for (uint32_t c = 0; c < orig_C; ++c) {
                dst[c] = read_scalar_f32(w_e, tw.dtype, (size_t)sr * orig_C + c);
            }
        }
        return;
    }

    if (d.arch == MoeArch::STACKED_3D) {
        static const char* kP[3] = {"gate_proj", "up_proj", "down_proj"};
        std::string stem = d.prefix + "." + d.stack_sub + "." + kP[proj];
        TensorInfo tw;
        const uint8_t* w_all = cache.get_tensor(stem + ".weight", &tw);

        if (d.fmt_tag == "MLX-Q8") {
            TensorInfo ts, tb;
            const uint8_t* s_all = cache.get_tensor(stem + ".scales", &ts);
            const uint8_t* b_all = cache.get_tensor(stem + ".biases", &tb);
            uint32_t sc_c = (uint32_t)ts.shape[2];
            uint32_t gs = std::max(1u, orig_C / sc_c);
            const uint8_t* w_e = w_all + (size_t)e * orig_R * orig_C;
            size_t s_esz = (ts.dtype == "F32") ? 4u : 2u;
            const uint8_t* s_e = s_all + (size_t)e * orig_R * sc_c * s_esz;
            const uint8_t* b_e = b_all + (size_t)e * orig_R * sc_c * s_esz;
            for (uint32_t r = 0; r < orig_R; ++r) {
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    size_t si = (size_t)r * sc_c + (c / gs);
                    float sc = read_scalar_f32(s_e, ts.dtype, si);
                    float bi = read_scalar_f32(b_e, tb.dtype, si);
                    dst[c] = (float)w_e[(size_t)r * orig_C + c] * sc + bi;
                }
            }
            return;
        }
        if (d.fmt_tag == "NVFP4") {
            TensorInfo ts;
            const uint8_t* s_all = cache.get_tensor(stem + ".weight_scale", &ts);
            float outer = 1.0f;
            if (cache.has_tensor(stem + ".weight_amax") && cache.has_tensor(stem + ".weight_outer_scale_denominator")) {
                TensorInfo ta, td;
                const uint8_t* ap = cache.get_tensor(stem + ".weight_amax", &ta);
                const uint8_t* dp = cache.get_tensor(stem + ".weight_outer_scale_denominator", &td);
                outer = nvfp4_outer_scale(read_scalar_f32(ap, ta.dtype, (size_t)e), read_scalar_f32(dp, td.dtype, 0), stem);
            }
            const uint8_t* w_e = w_all + (size_t)e * orig_R * (orig_C >> 1);
            const uint8_t* s_e = s_all + (size_t)e * orig_R * (orig_C >> 4);
            for (uint32_t r = 0; r < orig_R; ++r) {
                const uint8_t* crow = w_e + (size_t)r * (orig_C >> 1);
                const uint8_t* srow = s_e + (size_t)r * (orig_C >> 4);
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    uint8_t byte = crow[c >> 1];
                    uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 15u);
                    dst[c] = (e2m1_to_f32(nib) * fp8_lut[srow[c >> 4]]) * outer;
                }
            }
            return;
        }
        if (d.fmt_tag == "FP8") {
            const uint8_t* w_e = w_all + (size_t)e * orig_R * orig_C;
            const uint8_t* s_e = nullptr;
            TensorInfo ts;
            uint32_t sc_r = 1u, sc_c = 1u;
            if (cache.has_tensor(stem + ".weight_scale_inv")) {
                const uint8_t* s_all = cache.get_tensor(stem + ".weight_scale_inv", &ts);
                sc_r = (uint32_t)ts.shape[1];
                sc_c = (uint32_t)ts.shape[2];
                size_t s_esz = (ts.dtype == "F32") ? 4u : 2u;
                s_e = s_all + (size_t)e * sc_r * sc_c * s_esz;
            }
            uint32_t br_sz = std::max(1u, (orig_R + sc_r - 1u) / sc_r);
            uint32_t bc_sz = std::max(1u, (orig_C + sc_c - 1u) / sc_c);
            for (uint32_t r = 0; r < orig_R; ++r) {
                uint32_t sri = std::min(r / br_sz, sc_r - 1u);
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    float sc = s_e ? read_scalar_f32(s_e, ts.dtype, (size_t)sri * sc_c + std::min(c / bc_sz, sc_c - 1u)) : 1.0f;
                    dst[c] = fp8_lut[w_e[(size_t)r * orig_C + c]] * sc;
                }
            }
            return;
        }
        // BF16 / F16 / F32 stacked 3D
        size_t esz = (tw.dtype == "F32") ? 4u : ((tw.dtype == "F64") ? 8u : 2u);
        const uint8_t* w_e = w_all + (size_t)e * orig_R * orig_C * esz;
        for (uint32_t r = 0; r < orig_R; ++r) {
            float* dst = &out[(size_t)r * pad_C];
            for (uint32_t c = 0; c < orig_C; ++c) dst[c] = read_scalar_f32(w_e, tw.dtype, (size_t)r * orig_C + c);
        }
        return;
    }

    if (d.arch == MoeArch::ERGO) {
        std::string nm = d.prefix + ((proj == 2) ? ".down_proj" : ".up_proj");
        TensorInfo tw;
        const uint8_t* w_all = cache.get_tensor(nm, &tw);
        if (d.fmt_tag == "MXFP4") {
            TensorInfo ts;
            const uint8_t* s_all = cache.get_tensor(nm + "_scale", &ts);
            const uint8_t* w_e = w_all + (size_t)e * orig_R * (orig_C >> 1);
            const uint8_t* s_e = s_all + (size_t)e * orig_R * (orig_C >> 5);
            for (uint32_t r = 0; r < orig_R; ++r) {
                const uint8_t* crow = w_e + (size_t)r * (orig_C >> 1);
                const uint8_t* srow = s_e + (size_t)r * (orig_C >> 5);
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    uint8_t byte = crow[c >> 1];
                    uint32_t nib = (c & 1u) ? (byte >> 4) : (byte & 15u);
                    dst[c] = e2m1_to_f32(nib) * e8m0_to_f32(srow[c >> 5]);
                }
            }
            return;
        }
        // BF16 / F16 / F32: Ergo-bf16 stores [E, orig_C, orig_R] transposed
        size_t esz = (tw.dtype == "F32") ? 4u : ((tw.dtype == "F64") ? 8u : 2u);
        const uint8_t* w_e = w_all + (size_t)e * orig_R * orig_C * esz;
        const bool is_transposed = (tw.shape.size() == 3 && tw.shape[1] == (int64_t)orig_C && tw.shape[2] == (int64_t)orig_R);
        if (tw.dtype == "BF16") {
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(w_e);
            if (is_transposed) {
                // Cache-tiled 64x64 BF16 transpose -> F32
                for (uint32_t c0 = 0; c0 < orig_C; c0 += 64u) {
                    const uint32_t c1 = std::min(orig_C, c0 + 64u);
                    for (uint32_t r0 = 0; r0 < orig_R; r0 += 64u) {
                        const uint32_t r1 = std::min(orig_R, r0 + 64u);
                        for (uint32_t c = c0; c < c1; ++c) {
                            const uint16_t* srow = src16 + (size_t)c * orig_R;
                            for (uint32_t r = r0; r < r1; ++r) {
                                out[(size_t)r * pad_C + c] = bf16_to_f32(srow[r]);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t r = 0; r < orig_R; ++r) {
                    const uint16_t* srow = src16 + (size_t)r * orig_C;
                    float* dst = &out[(size_t)r * pad_C];
                    for (uint32_t c = 0; c < orig_C; ++c) dst[c] = bf16_to_f32(srow[c]);
                }
            }
        } else {
            for (uint32_t r = 0; r < orig_R; ++r) {
                float* dst = &out[(size_t)r * pad_C];
                for (uint32_t c = 0; c < orig_C; ++c) {
                    size_t idx = is_transposed ? ((size_t)c * orig_R + r) : ((size_t)r * orig_C + c);
                    dst[c] = read_scalar_f32(w_e, tw.dtype, idx);
                }
            }
        }
        return;
    }

    // PER_EXPERT 2D (GLM-5.3 / Mixtral / DeepSeek)
    const std::string& pnm = (proj == 0) ? d.proj_g : ((proj == 1) ? d.proj_u : d.proj_d);
    char base[256];
    snprintf(base, sizeof(base), "%s.experts.%d.%s", d.prefix.c_str(), e, pnm.c_str());
    unpack_2d_tensor_to_f32(cache, base, orig_R, orig_C, pad_R, pad_C, fp8_lut, out);
}

// ============================================================================
// Router-Heat Ranking (Trace-Guided or Data-Free Router Norm + Bias/Energy)
// ============================================================================
static inline std::map<int, std::vector<int>> load_moe_trace_ranks(const std::string& trace_path, int n_exp) {
    std::map<int, std::vector<int>> counts;
    std::ifstream f(trace_path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("LAYER ", 0) == 0) {
            int lyr = 0, eid = 0; long long cnt = 0;
            if (sscanf(line.c_str(), "LAYER %d E%d %lld", &lyr, &eid, &cnt) == 3) {
                if (!counts.count(lyr)) counts[lyr].assign(n_exp, 0);
                if (eid >= 0 && eid < n_exp) counts[lyr][eid] += (int)cnt;
            }
        } else {
            std::istringstream iss(line);
            long long tok = 0; int lyr = -1, eid = -1;
            if ((iss >> tok >> lyr) && lyr >= 0) {
                while (iss >> eid) {
                    if (!counts.count(lyr)) counts[lyr].assign(n_exp, 0);
                    if (eid >= 0 && eid < n_exp) counts[lyr][eid] += 1;
                }
            }
        }
    }
    std::map<int, std::vector<int>> ranks;
    for (auto& kv : counts) {
        std::vector<int> order(n_exp);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return (kv.second[a] != kv.second[b]) ? (kv.second[a] > kv.second[b]) : (a < b);
        });
        std::vector<int> r(n_exp);
        for (int idx = 0; idx < n_exp; ++idx) r[order[idx]] = idx;
        ranks[kv.first] = std::move(r);
    }
    return ranks;
}

static inline std::vector<int> rank_moe_experts_datafree(
    MoeShardCache& cache, const MoeLayerDesc& d, bool* used_router = nullptr
) {
    const int n_exp = d.n_experts;
    std::vector<double> scores(n_exp, 0.0);
    bool has_r = false;

    std::string gw_name = d.prefix + ".gate.weight";
    std::string gb_name = d.prefix + ".gate.bias";
    if (!cache.has_tensor(gw_name) && cache.has_tensor(d.prefix + ".gate_kernel")) {
        gw_name = d.prefix + ".gate_kernel";
        gb_name = d.prefix + ".router_bias";
    }
    if (cache.has_tensor(gw_name)) {
        TensorInfo ti;
        const uint8_t* p = cache.get_tensor(gw_name, &ti);
        if (ti.shape.size() == 2 && ti.shape[0] == n_exp && ti.shape[1] == (int64_t)d.H) {
            has_r = true;
            for (int e = 0; e < n_exp; ++e) {
                double ss = 0.0;
                for (uint32_t c = 0; c < d.H; ++c) {
                    double v = (double)read_scalar_f32(p, ti.dtype, (size_t)e * d.H + c);
                    ss += v * v;
                }
                scores[e] = std::sqrt(ss);
            }
        } else if (ti.shape.size() == 2 && ti.shape[0] == (int64_t)d.H && ti.shape[1] == n_exp) {
            // Transposed router kernel [H, E] (e.g. Amazon Ergo gate_kernel)
            has_r = true;
            std::vector<double> ss(n_exp, 0.0);
            for (uint32_t c = 0; c < d.H; ++c) {
                for (int e = 0; e < n_exp; ++e) {
                    double v = (double)read_scalar_f32(p, ti.dtype, (size_t)c * n_exp + e);
                    ss[e] += v * v;
                }
            }
            for (int e = 0; e < n_exp; ++e) scores[e] = std::sqrt(ss[e]);
        }
    }
    if (cache.has_tensor(gb_name)) {
        TensorInfo ti;
        const uint8_t* p = cache.get_tensor(gb_name, &ti);
        if (ti.shape.size() == 1 && ti.shape[0] == n_exp) {
            double s_mean = 0.0;
            for (int e = 0; e < n_exp; ++e) s_mean += scores[e];
            s_mean = std::max(s_mean / std::max(n_exp, 1), 1e-6);
            for (int e = 0; e < n_exp; ++e) {
                double bval = (double)read_scalar_f32(p, ti.dtype, (size_t)e);
                scores[e] = scores[e] / s_mean + 0.5 * bval;
            }
        }
    }
    if (used_router) *used_router = has_r;

    std::vector<int> order(n_exp);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return (scores[a] != scores[b]) ? (scores[a] > scores[b]) : (a < b);
    });
    std::vector<int> ranks(n_exp);
    for (int idx = 0; idx < n_exp; ++idx) ranks[order[idx]] = idx;
    return ranks;
}

// Map (mode, rank, n_experts, default_rate_x2) -> expert base rate_x2 in 3..10
static inline uint32_t expert_rate_x2_for_mode(
    const std::string& mode, int rank, int n_exp, uint32_t default_rate_x2
) {
    if (mode == "uniform") return default_rate_x2;
    if (mode == "heat43525") {
        // 5-tier 0.5 bpw ramp: 4.0 / 3.5 / 3.0 / 2.5 / 2.0 bpw (~2.52 bpw on E=128)
        int t40 = std::max(1, (n_exp * 5 + 50) / 100);
        int t35 = std::max(t40 + 1, (n_exp * 15 + 50) / 100);
        int t30 = std::max(t35 + 1, (n_exp * 30 + 50) / 100);
        int t25 = std::max(t30 + 1, (n_exp * 55 + 50) / 100);
        if (rank < t40) return 8u; // 4.0 bpw
        if (rank < t35) return 7u; // 3.5 bpw
        if (rank < t30) return 6u; // 3.0 bpw
        if (rank < t25) return 5u; // 2.5 bpw
        return 4u;                 // 2.0 bpw
    }
    if (mode == "heat4325") {
        int t40 = std::max(1, (n_exp * 12 + 50) / 100);
        int t30 = std::max(t40 + 1, (n_exp * 37 + 50) / 100);
        if (rank < t40) return 8u;
        if (rank < t30) return 6u;
        return 5u;
    }
    if (mode == "heat35325") {
        int t35 = std::max(1, (n_exp * 15 + 50) / 100);
        int t30 = std::max(t35 + 1, (n_exp * 50 + 50) / 100);
        if (rank < t35) return 7u;
        if (rank < t30) return 6u;
        return 5u;
    }
    if (mode == "heat352520") {
        int t35 = std::max(1, (n_exp * 15 + 50) / 100);
        int t25 = std::max(t35 + 1, (n_exp * 45 + 50) / 100);
        int t20 = std::max(t25 + 1, (n_exp * 80 + 50) / 100);
        if (rank < t35) return 7u;
        if (rank < t25) return 5u;
        if (rank < t20) return 4u;
        return 3u;
    }
    if (mode == "heat43") {
        int t40 = std::max(1, n_exp / 3);
        return (rank < t40) ? 8u : 6u;
    }
    if (mode == "heat32") {
        int t30 = std::max(1, n_exp / 3);
        return (rank < t30) ? 6u : 4u;
    }
    fprintf(stderr, "Unknown TFQ5 MoE --mode '%s'\n", mode.c_str());
    std::exit(2);
}

// Per-128-row-block 0.5 bpw knapsack within a single MoE matrix W_f32[pad_R, pad_C]
// hitting `target_rate_x2 * 0.5` bpw across its `nbr` row-blocks!
static inline TensorRateSpec build_moe_proj_rate_spec(
    const float* W_pad,
    uint32_t orig_R,
    uint32_t orig_C,
    uint32_t pad_R,
    uint32_t pad_C,
    uint32_t target_r2,
    bool mixed_rowblk,
    uint32_t min_r2_global,
    uint32_t max_r2_global
) {
    if (!mixed_rowblk || pad_R <= 128u) {
        return TensorRateSpec::make_uniform(pad_R, pad_C, target_r2);
    }
    const uint32_t nbr = pad_R / 128u;
    uint32_t lo = std::max(min_r2_global, (target_r2 > 2u) ? (target_r2 - 2u) : 3u);
    uint32_t hi = std::min(max_r2_global, std::min(10u, target_r2 + 2u));
    lo = std::min(lo, target_r2);
    hi = std::max(hi, target_r2);

    std::vector<double> sens(nbr, 1e-30);
    for (uint32_t br = 0; br < nbr; ++br) {
        uint32_t r0 = br * 128u;
        uint32_t r1 = std::min(orig_R, r0 + 128u);
        double ss = 0.0;
        for (uint32_t r = r0; r < r1; ++r) {
            const float* row = W_pad + (size_t)r * pad_C;
            for (uint32_t c = 0; c < orig_C; ++c) { double v = (double)row[c]; ss += v * v; }
        }
        sens[br] = std::max(ss, 1e-30);
    }

    std::vector<uint8_t> rates(nbr, (uint8_t)lo);
    uint32_t cur_sum = nbr * lo;
    uint32_t budget_sum = nbr * target_r2;

    struct Item {
        double gain;
        uint32_t br;
        bool operator<(const Item& o) const {
            if (gain != o.gain) return gain < o.gain;
            return br > o.br;
        }
    };
    std::priority_queue<Item> pq;
    for (uint32_t br = 0; br < nbr; ++br) {
        if (rates[br] < hi) {
            double dd = knapsack_distortion_curve(rates[br]) - knapsack_distortion_curve(rates[br] + 1u);
            pq.push(Item{sens[br] * dd, br});
        }
    }
    while (!pq.empty() && cur_sum < budget_sum) {
        Item top = pq.top();
        pq.pop();
        rates[top.br] += 1u;
        cur_sum += 1u;
        if (rates[top.br] < hi) {
            double dd = knapsack_distortion_curve(rates[top.br]) - knapsack_distortion_curve(rates[top.br] + 1u);
            pq.push(Item{sens[top.br] * dd, top.br});
        }
    }
    return TensorRateSpec::make_mixed(pad_R, pad_C, rates, false);
}

static inline bool parse_proj_bits(const std::string& spec, uint32_t out_r2[3]) {
    size_t c1 = spec.find(',');
    if (c1 == std::string::npos) return false;
    size_t c2 = spec.find(',', c1 + 1);
    if (c2 == std::string::npos) return false;
    return parse_bits_to_rate_x2(spec.substr(0, c1), out_r2[0]) &&
           parse_bits_to_rate_x2(spec.substr(c1 + 1, c2 - c1 - 1), out_r2[1]) &&
           parse_bits_to_rate_x2(spec.substr(c2 + 1), out_r2[2]);
}

static inline bool tfp5_shard_exists_valid(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    tfq5::Tfp5Header hdr{};
    bool ok = (std::fread(&hdr, sizeof(hdr), 1, f) == 1 &&
               hdr.magic == tfq5::MAGIC_TFP5 &&
               hdr.version == tfq5::FORMAT_VER &&
               hdr.num_tensors > 0u);
    std::fclose(f);
    return ok;
}

} // namespace tfq5_moe
