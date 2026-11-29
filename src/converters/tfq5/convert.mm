// ============================================================================
// TFQ5 (Weyl-Golden-Angle 16-bit Gaussian Trellis, 1.5..5.0 bpw)
// Model-Agnostic Apple Silicon Metal GPU Converter
//
// Features:
//   - Unified rate ladder: --bits 1.5|2|2.5|3|3.5|4|4.5|5 (rate_x2 = 3..10)
//   - --quality exact (65,536-state compressed-SMEM Viterbi) or fast (top-1024 beam)
//   - --eq none|signs|sinkhorn (default signs; 4-step deterministic Sinkhorn in su_sv)
//   - --hessian-dir DIR (optional tfq_hessian_v1 loader + Block-16 backward LDLQ)
//   - 100% SHA-256 byte-identical pw_v5_tables.bin and .tffp5 shards with CUDA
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
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "../generic/planner.hpp"
#include "tfq5_format.hpp"

namespace fs = std::filesystem;

struct Tfq5MatParams     { uint32_t R, C, rate_x2; float cb_scale; };
struct Tfq5ScaleParams   { uint32_t n_blocks; float cb_scale; };
struct Tfq5ExtractParams { uint32_t R, C, rate_x2; float rate_mse; };
struct Tfq5VitParams {
    uint32_t num_tiles, k_even, k_odd, rate_x2;
    uint32_t use_hweight, write_q, bp_stride, pad0;
};

static inline float rate_mse_factor(uint32_t rate_x2) {
    static constexpr float kMse[11] = {
        0.0f, 0.0f, 0.0f,
        0.140f, // 1.5 bpw
        0.070f, // 2.0 bpw
        0.035f, // 2.5 bpw
        0.018f, // 3.0 bpw
        0.009f, // 3.5 bpw
        0.0045f,// 4.0 bpw
        0.0022f,// 4.5 bpw
        0.0011f // 5.0 bpw
    };
    return (rate_x2 <= 10u) ? kMse[rate_x2] : 0.01f;
}

static inline double det_sgn(uint32_t seed, uint32_t i) {
    return ((((seed ^ i) * 2654435761u) >> 31) & 1u) ? -1.0 : 1.0;
}

static inline std::string make_tfp5_name(const std::string& weight_name) {
    std::string s = weight_name;
    if (s.size() > 7 && s.substr(s.size() - 7) == ".weight") s.resize(s.size() - 7);
    if (s.size() >= 56) s = s.substr(s.size() - 55);
    return s;
}

static bool parse_bits_to_rate_x2(const std::string& bv, uint32_t& rate_x2) {
    if (bv == "1.5" || bv == "1.50") { rate_x2 = 3u; return true; }
    if (bv == "2" || bv == "2.0" || bv == "2.00") { rate_x2 = 4u; return true; }
    if (bv == "2.5" || bv == "2.50") { rate_x2 = 5u; return true; }
    if (bv == "3" || bv == "3.0" || bv == "3.00") { rate_x2 = 6u; return true; }
    if (bv == "3.5" || bv == "3.50") { rate_x2 = 7u; return true; }
    if (bv == "4" || bv == "4.0" || bv == "4.00") { rate_x2 = 8u; return true; }
    if (bv == "4.5" || bv == "4.50") { rate_x2 = 9u; return true; }
    if (bv == "5" || bv == "5.0" || bv == "5.00") { rate_x2 = 10u; return true; }
    return false;
}

static uint64_t tfp5_tensor_est_bytes(uint32_t pad_R, uint32_t pad_C, uint32_t rate_x2, bool has_su_sv) {
    uint64_t words = tfq5::tensor_u32_words(pad_R, pad_C, rate_x2);
    uint64_t sc = (uint64_t)(pad_R / 128u) * (pad_C / 128u);
    uint64_t susv = has_su_sv ? ((uint64_t)pad_R + (uint64_t)pad_C) : 0ull;
    return words * 4ull + sc * 2ull + susv * 2ull;
}

static std::vector<std::vector<size_t>> partition_tfq5_shards(
    const std::vector<tfq_generic::QuantJob>& jobs, uint32_t rate_x2, bool has_su_sv, uint64_t max_shard_bytes
) {
    std::vector<std::vector<size_t>> shards;
    std::vector<size_t> cur;
    uint64_t cur_bytes = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        uint64_t b = tfp5_tensor_est_bytes(jobs[i].pad_R, jobs[i].pad_C, rate_x2, has_su_sv);
        if (!cur.empty() && cur_bytes + b > max_shard_bytes) {
            shards.push_back(std::move(cur));
            cur.clear();
            cur_bytes = 0;
        }
        cur.push_back(i);
        cur_bytes += b;
    }
    if (!cur.empty()) shards.push_back(std::move(cur));
    return shards;
}

static uint64_t write_tfp5_shard(
    const std::string& path,
    const std::vector<tfq5::Tfp5TensorMeta>& metas,
    const std::vector<uint16_t>& scales,
    const std::vector<uint16_t>& su_sv,
    const std::vector<uint32_t>& words
) {
    const uint64_t off_meta    = sizeof(tfq5::Tfp5Header);
    const uint64_t meta_bytes  = (uint64_t)metas.size() * sizeof(tfq5::Tfp5TensorMeta);
    const uint64_t off_scales  = tfq5::align_up_16k(off_meta + meta_bytes);
    const uint64_t sc_bytes    = (uint64_t)scales.size() * sizeof(uint16_t);
    const uint64_t off_su_sv   = tfq5::align_up_16k(off_scales + sc_bytes);
    const uint64_t susv_bytes  = (uint64_t)su_sv.size() * sizeof(uint16_t);
    const uint64_t off_weights = tfq5::align_up_16k(off_su_sv + susv_bytes);
    const uint64_t w_bytes     = (uint64_t)words.size() * sizeof(uint32_t);
    const uint64_t total_size  = tfq5::align_up_16k(off_weights + w_bytes);

    tfq5::Tfp5Header hdr{};
    hdr.magic              = tfq5::MAGIC_TFP5;
    hdr.version            = tfq5::FORMAT_VER;
    hdr.num_tensors        = (uint32_t)metas.size();
    hdr.flags              = 0u;
    hdr.off_meta           = off_meta;
    hdr.off_scales         = off_scales;
    hdr.off_su_sv          = off_su_sv;
    hdr.off_weights        = off_weights;
    hdr.total_scale_halfs  = (uint64_t)scales.size();
    hdr.total_weight_words = (uint64_t)words.size();

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "Cannot open %s for writing\n", path.c_str()); std::exit(1); }
    auto write_zeros = [&](uint64_t n) {
        static const uint8_t z[4096] = {};
        while (n > 0) {
            size_t c = (size_t)std::min<uint64_t>(n, sizeof(z));
            tfq_generic::fwrite_or_die(z, c, f, path);
            n -= c;
        }
    };
    tfq_generic::fwrite_or_die(&hdr, sizeof(hdr), f, path);
    if (meta_bytes) tfq_generic::fwrite_or_die(metas.data(), (size_t)meta_bytes, f, path);
    write_zeros(off_scales - (off_meta + meta_bytes));
    if (sc_bytes) tfq_generic::fwrite_or_die(scales.data(), (size_t)sc_bytes, f, path);
    write_zeros(off_su_sv - (off_scales + sc_bytes));
    if (susv_bytes) tfq_generic::fwrite_or_die(su_sv.data(), (size_t)susv_bytes, f, path);
    write_zeros(off_weights - (off_su_sv + susv_bytes));
    if (w_bytes) tfq_generic::fwrite_or_die(words.data(), (size_t)w_bytes, f, path);
    write_zeros(total_size - (off_weights + w_bytes));
    tfq_generic::fclose_or_die(f, path);
    return total_size;
}

static void init_safetensors_input(tfq_generic::SafetensorsDir& st, const std::string& input_path) {
    struct stat sb{};
    if (stat(input_path.c_str(), &sb) == 0 && S_ISREG(sb.st_mode)) {
        fs::path p(input_path);
        st.dir = p.has_parent_path() ? p.parent_path().string() : ".";
        st.map_file(p.filename().string());
    } else {
        st.init(input_path);
    }
}

// ============================================================================
// Deterministic CPU Equilibration (--eq none | signs | sinkhorn)
// ============================================================================
static void compute_equilibration(
    const tfq_generic::SafetensorsDir& st,
    const tfq_generic::QuantJob& job,
    const std::string& eq_mode,
    uint32_t max_chunk_r,
    std::vector<uint16_t>& su_f16,
    std::vector<uint16_t>& sv_f16,
    std::vector<float>& su_f32,
    std::vector<float>& sv_f32
) {
    const uint32_t R = job.pad_R, C = job.pad_C;
    su_f16.clear(); sv_f16.clear();
    su_f32.assign(C, 1.0f);
    sv_f32.assign(R, 1.0f);
    if (eq_mode == "none") return;

    su_f16.resize(C);
    sv_f16.resize(R);
    if (eq_mode == "signs") {
        for (uint32_t c = 0; c < C; ++c) {
            su_f16[c] = tfq5::f32_to_f16_bits((float)det_sgn(0x12345678u, c));
            su_f32[c] = tfq5::f16_bits_to_f32(su_f16[c]);
        }
        for (uint32_t r = 0; r < R; ++r) {
            sv_f16[r] = tfq5::f32_to_f16_bits((float)det_sgn(0x9E3779B9u, r));
            sv_f32[r] = tfq5::f16_bits_to_f32(sv_f16[r]);
        }
        return;
    }

    // 4-step deterministic Sinkhorn equilibration in float64 + deterministic signs.
    std::vector<double> su_mag(C, 1.0), sv_mag(R, 1.0);
    std::vector<float> chunk;
    const uint32_t oR = job.orig_R, oC = job.orig_C;

    for (int step = 0; step < 4; ++step) {
        std::vector<double> row_rms(oR, 0.0);
        for (uint32_t r0 = 0; r0 < oR; r0 += max_chunk_r) {
            uint32_t rc = std::min(max_chunk_r, R - r0);
            uint32_t r_valid = std::min(rc, oR - r0);
            tfq_generic::decode_chunk_to_f32(st, job, r0, rc, chunk);
            for (uint32_t r = 0; r < r_valid; ++r) {
                const float* row = chunk.data() + (size_t)r * C;
                double inv_sv = 1.0 / sv_mag[r0 + r];
                double ss = 0.0;
                for (uint32_t c = 0; c < oC; ++c) {
                    double v = ((double)row[c] * inv_sv) / su_mag[c];
                    ss += v * v;
                }
                row_rms[r0 + r] = std::sqrt(ss / (double)oC + 1e-12);
            }
        }
        double mean_r = 0.0;
        for (uint32_t r = 0; r < oR; ++r) mean_r += row_rms[r];
        mean_r /= (double)oR;
        if (mean_r > 1e-12) {
            for (uint32_t r = 0; r < oR; ++r) {
                double fac = std::sqrt(row_rms[r] / mean_r);
                fac = std::min(4.0, std::max(0.25, fac));
                sv_mag[r] = std::min(8.0, std::max(0.125, sv_mag[r] * fac));
            }
        }

        std::vector<double> col_ss(oC, 0.0);
        for (uint32_t r0 = 0; r0 < oR; r0 += max_chunk_r) {
            uint32_t rc = std::min(max_chunk_r, R - r0);
            uint32_t r_valid = std::min(rc, oR - r0);
            tfq_generic::decode_chunk_to_f32(st, job, r0, rc, chunk);
            for (uint32_t r = 0; r < r_valid; ++r) {
                const float* row = chunk.data() + (size_t)r * C;
                double inv_sv = 1.0 / sv_mag[r0 + r];
                for (uint32_t c = 0; c < oC; ++c) {
                    double v = ((double)row[c] * inv_sv) / su_mag[c];
                    col_ss[c] += v * v;
                }
            }
        }
        std::vector<double> col_rms(oC, 0.0);
        double mean_c = 0.0;
        for (uint32_t c = 0; c < oC; ++c) {
            col_rms[c] = std::sqrt(col_ss[c] / (double)oR + 1e-12);
            mean_c += col_rms[c];
        }
        mean_c /= (double)oC;
        if (mean_c > 1e-12) {
            for (uint32_t c = 0; c < oC; ++c) {
                double fac = std::sqrt(col_rms[c] / mean_c);
                fac = std::min(4.0, std::max(0.25, fac));
                su_mag[c] = std::min(8.0, std::max(0.125, su_mag[c] * fac));
            }
        }
    }

    for (uint32_t c = 0; c < C; ++c) {
        su_f16[c] = tfq5::f32_to_f16_bits((float)(su_mag[c] * det_sgn(0x12345678u, c)));
        su_f32[c] = tfq5::f16_bits_to_f32(su_f16[c]);
    }
    for (uint32_t r = 0; r < R; ++r) {
        sv_f16[r] = tfq5::f32_to_f16_bits((float)(sv_mag[r] * det_sgn(0x9E3779B9u, r)));
        sv_f32[r] = tfq5::f16_bits_to_f32(sv_f16[r]);
    }
}

// ============================================================================
// Optional tfq_hessian_v1 Loader & CPU Block-16 Backward LDLQ Support
// ============================================================================
struct HessianStore {
    tfq_generic::SafetensorsDir st;
    bool loaded = false;

    void init(const std::string& path) {
        if (path.empty()) return;
        struct stat sb{};
        if (stat(path.c_str(), &sb) != 0) {
            fprintf(stderr, "Hessian path not found: %s\n", path.c_str());
            std::exit(1);
        }
        if (S_ISREG(sb.st_mode)) {
            fs::path p(path);
            st.dir = p.has_parent_path() ? p.parent_path().string() : ".";
            st.map_file(p.filename().string());
        } else {
            st.dir = path;
            std::set<std::string> shard_files;
            for (const char* idx_nm : {"hessians.safetensors.index.json", "model.safetensors.index.json"}) {
                std::ifstream idx(st.dir + "/" + idx_nm);
                if (!idx.good()) continue;
                std::string txt((std::istreambuf_iterator<char>(idx)), std::istreambuf_iterator<char>());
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
                        shard_files.insert(body.substr(q3 + 1, q4 - q3 - 1));
                        i = q4 + 1;
                    }
                }
                if (!shard_files.empty()) break;
            }
            if (shard_files.empty()) {
                DIR* d = opendir(st.dir.c_str());
                if (!d) { fprintf(stderr, "Cannot open Hessian dir: %s\n", st.dir.c_str()); std::exit(1); }
                while (auto* ent = readdir(d)) {
                    std::string fn = ent->d_name;
                    if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") shard_files.insert(fn);
                }
                closedir(d);
            }
            for (const auto& fn : shard_files) st.map_file(fn);
        }
        loaded = !st.tensors.empty();
    }

    std::string resolve_key(const std::string& weight_name) const {
        if (!loaded) return "";
        if (st.has(weight_name)) return weight_name;
        std::string base = weight_name;
        if (base.size() > 7 && base.substr(base.size() - 7) == ".weight") base.resize(base.size() - 7);
        if (st.has(base)) return base;
        if (st.has(base + ".weight")) return base + ".weight";
        // Shared gate_up fallback for gate_proj / up_proj / gate / up
        auto ends_with = [](const std::string& s, const char* suf) {
            size_t sl = std::strlen(suf);
            return s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        for (const char* suf : {".gate_proj", ".up_proj", ".gate", ".up"}) {
            if (ends_with(base, suf)) {
                std::string pfx = base.substr(0, base.size() - std::strlen(suf));
                if (st.has(pfx + ".gate_up")) return pfx + ".gate_up";
                // Experts shared key: strip ".<eid>"
                size_t dot = pfx.rfind('.');
                if (dot != std::string::npos) {
                    std::string epfx = pfx.substr(0, dot);
                    if (st.has(epfx + ".gate_up")) return epfx + ".gate_up";
                    if (st.has(epfx + ".w13")) return epfx + ".w13";
                }
            }
        }
        return "";
    }

    bool load_matrix(const std::string& key, uint32_t orig_C, uint32_t pad_C, std::vector<double>& H_out) const {
        if (key.empty() || !st.has(key)) return false;
        const auto& ti = st.tensors.at(key);
        if (ti.shape.size() != 2 || ti.shape[0] != orig_C || ti.shape[1] != orig_C) return false;
        const uint8_t* ptr = st.data_ptr(ti);
        H_out.assign((size_t)pad_C * pad_C, 0.0);
        for (uint32_t i = orig_C; i < pad_C; ++i) H_out[(size_t)i * pad_C + i] = 1e-4;
        if (ti.dtype == "F64") {
            const double* p = reinterpret_cast<const double*>(ptr);
            for (uint32_t r = 0; r < orig_C; ++r) {
                std::memcpy(&H_out[(size_t)r * pad_C], p + (size_t)r * orig_C, (size_t)orig_C * sizeof(double));
            }
        } else {
            for (uint32_t r = 0; r < orig_C; ++r) {
                for (uint32_t c = 0; c < orig_C; ++c) {
                    H_out[(size_t)r * pad_C + c] = (double)tfq_generic::read_elem_f32(ptr, ti.dtype, (uint64_t)r * orig_C + c);
                }
            }
        }
        return true;
    }
};

static void fwht128_f64_inplace(double* x) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                double u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

struct PreparedHessian {
    uint32_t C = 0;
    std::vector<double> H_rot;     // [C, C]
    std::vector<double> C_chol;    // [C, C] lower triangular: H_rot = C_chol * C_chol^T
    std::vector<float>  h_col;     // [C] normalized per-16-col-block positive weights
};

static bool prepare_rotated_hessian(
    const std::vector<double>& H_raw,
    const std::vector<float>& su_f32,
    uint32_t C,
    PreparedHessian& out
) {
    out.C = C;
    out.H_rot.assign((size_t)C * C, 0.0);
    // Apply su scaling and symmetrize
    for (uint32_t i = 0; i < C; ++i) {
        double si = (double)su_f32[i];
        for (uint32_t j = 0; j < C; ++j) {
            double h = 0.5 * (H_raw[(size_t)i * C + j] + H_raw[(size_t)j * C + i]);
            out.H_rot[(size_t)i * C + j] = h * si * (double)su_f32[j];
        }
    }
    // 2D blockwise FWHT-128: rows then cols
    std::vector<double> tmp(128);
    for (uint32_t r = 0; r < C; ++r) {
        for (uint32_t bc = 0; bc < C / 128u; ++bc) {
            fwht128_f64_inplace(&out.H_rot[(size_t)r * C + bc * 128u]);
        }
    }
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t br = 0; br < C / 128u; ++br) {
            for (int i = 0; i < 128; ++i) tmp[i] = out.H_rot[(size_t)(br * 128u + i) * C + c];
            fwht128_f64_inplace(tmp.data());
            for (int i = 0; i < 128; ++i) out.H_rot[(size_t)(br * 128u + i) * C + c] = tmp[i];
        }
    }
    double sum_d = 0.0;
    for (uint32_t i = 0; i < C; ++i) {
        for (uint32_t j = i; j < C; ++j) {
            double v = 0.5 * (out.H_rot[(size_t)i * C + j] + out.H_rot[(size_t)j * C + i]);
            out.H_rot[(size_t)i * C + j] = v;
            out.H_rot[(size_t)j * C + i] = v;
        }
        if (out.H_rot[(size_t)i * C + i] <= 0.0) out.H_rot[(size_t)i * C + i] = 1.0;
        sum_d += out.H_rot[(size_t)i * C + i];
    }
    double lam = std::max(0.01 * (sum_d / (double)C), 1e-6);
    std::vector<double> H_damp = out.H_rot;
    for (uint32_t i = 0; i < C; ++i) H_damp[(size_t)i * C + i] += lam;

    // Lower Cholesky decomposition with escalating damping fallback
    out.C_chol.assign((size_t)C * C, 0.0);
    bool ok = false;
    for (double mult : {0.0, 1.0, 10.0, 100.0}) {
        if (mult > 0.0) {
            for (uint32_t i = 0; i < C; ++i) H_damp[(size_t)i * C + i] += lam * mult;
        }
        std::fill(out.C_chol.begin(), out.C_chol.end(), 0.0);
        ok = true;
        for (uint32_t i = 0; i < C && ok; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double s = H_damp[(size_t)i * C + j];
                const double* li = &out.C_chol[(size_t)i * C];
                const double* lj = &out.C_chol[(size_t)j * C];
                for (uint32_t k = 0; k < j; ++k) s -= li[k] * lj[k];
                if (i == j) {
                    if (s <= 1e-18 || !std::isfinite(s)) { ok = false; break; }
                    out.C_chol[(size_t)i * C + j] = std::sqrt(s);
                } else {
                    out.C_chol[(size_t)i * C + j] = s / lj[j];
                }
            }
        }
        if (ok) break;
    }
    if (!ok) {
        std::fill(out.C_chol.begin(), out.C_chol.end(), 0.0);
        for (uint32_t i = 0; i < C; ++i) out.C_chol[(size_t)i * C + i] = 1.0;
    }

    // Per-16-col-block normalized column weights h_col
    out.h_col.assign(C, 1.0f);
    for (uint32_t c0 = 0; c0 < C; c0 += 16u) {
        double w16[16];
        double mean_w = 0.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k <= j; ++k) {
                double v = out.C_chol[(size_t)(c0 + j) * C + (c0 + k)];
                s += v * v;
            }
            w16[j] = std::max(s, 1e-12);
            mean_w += w16[j];
        }
        mean_w /= 16.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            double nw = (mean_w > 0.0) ? (w16[j] / mean_w) : 1.0;
            out.h_col[c0 + j] = (float)std::min(20.0, std::max(0.05, nw));
        }
    }
    return ok;
}

static void invert_lower16(const double* C_chol, uint32_t C, uint32_t c0, double inv16[16][16]) {
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) inv16[i][j] = 0.0;
        double diag = C_chol[(size_t)(c0 + i) * C + (c0 + i)];
        inv16[i][i] = 1.0 / diag;
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) {
                s += C_chol[(size_t)(c0 + i) * C + (c0 + k)] * inv16[k][j];
            }
            inv16[i][j] = -s / diag;
        }
    }
}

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
        "Usage: tfq5-convert --input DIR_OR_FILE --output DIR\n"
        "                    [--bits 1.5|2|2.5|3|3.5|4|4.5|5] [--quality exact|fast]\n"
        "                    [--eq none|signs|sinkhorn] [--hessian-dir DIR]\n"
        "                    [--head-bits 0|1.5..5] [--max-shard-gib 3.4]\n"
        "                    [--quantize-embed] [--quantize-vision] [--quantize-drafter]\n"
        "                    [--max-tensors N] [--dry-run]\n");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        tfq_generic::GenericOptions opt;
        opt.default_bits = 3;
        opt.head_bits = 0;
        uint32_t rate_x2 = 6u; // 3.0 bpw default
        std::string quality = "exact";
        std::string eq_mode = "signs";
        std::string hessian_dir;
        double max_shard_gib = 3.4;
        uint32_t max_tensors = 0u;
        std::string metallib = default_metallib("tfq5-convert.metallib");

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "--input" || a == "--model" || a == "-m" || a == "-i") && i + 1 < argc) opt.model_dir = argv[++i];
            else if ((a == "--output" || a == "--out" || a == "-o") && i + 1 < argc) opt.out_dir = argv[++i];
            else if (a == "--metallib" && i + 1 < argc) metallib = argv[++i];
            else if (a == "--bits" && i + 1 < argc) {
                std::string bv = argv[++i];
                if (!parse_bits_to_rate_x2(bv, rate_x2)) {
                    fprintf(stderr, "tfq5-convert: invalid --bits '%s' (expected 1.5|2|2.5|3|3.5|4|4.5|5)\n", bv.c_str());
                    return 2;
                }
            }
            else if (a == "--quality" && i + 1 < argc) {
                quality = argv[++i];
                if (quality != "exact" && quality != "fast") {
                    fprintf(stderr, "tfq5-convert: invalid --quality '%s' (expected exact|fast)\n", quality.c_str());
                    return 2;
                }
            }
            else if (a == "--eq" && i + 1 < argc) {
                eq_mode = argv[++i];
                if (eq_mode != "none" && eq_mode != "signs" && eq_mode != "sinkhorn") {
                    fprintf(stderr, "tfq5-convert: invalid --eq '%s' (expected none|signs|sinkhorn)\n", eq_mode.c_str());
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
                        fprintf(stderr, "tfq5-convert: invalid --head-bits '%s'\n", hv.c_str());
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
                fprintf(stderr, "tfq5-convert: unknown argument '%s'\n", a.c_str());
                print_usage(stderr);
                return 2;
            }
        }
        if (opt.model_dir.empty() || opt.out_dir.empty()) {
            print_usage(stderr);
            return 2;
        }

        const bool has_su_sv = (eq_mode != "none");
        const bool is_fast = (quality == "fast");
        const uint32_t ke = tfq5::rate_k_even(rate_x2);
        const uint32_t ko = tfq5::rate_k_odd(rate_x2);
        const uint32_t tw = tfq5::tile_u32_words(rate_x2);
        const float cb_scale = tfq5::optimal_cb_scale(rate_x2);
        const float rate_mse = rate_mse_factor(rate_x2);
        const uint64_t max_shard_bytes = (uint64_t)std::max(1.0 * (double)(1ULL << 20), max_shard_gib * (double)(1ULL << 30));

        tfq_generic::SafetensorsDir st;
        init_safetensors_input(st, opt.model_dir);
        // Set opt.model_dir to directory for config copy in packager
        std::string src_dir = st.dir;
        opt.model_dir = src_dir;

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

        uint64_t est_bytes = 0;
        for (auto& j : plan.jobs) {
            j.tfpn_name = make_tfp5_name(j.weight_name);
            j.bits = rate_x2;
            est_bytes += tfp5_tensor_est_bytes(j.pad_R, j.pad_C, rate_x2, has_su_sv);
        }
        plan.tfq_bytes = est_bytes;
        auto shards = partition_tfq5_shards(plan.jobs, rate_x2, has_su_sv, max_shard_bytes);

        HessianStore hstore;
        if (!hessian_dir.empty()) hstore.init(hessian_dir);

        printf("TFQ5 (%.1f bpw, rate_x2=%u, quality=%s, eq=%s%s) Plan: %zu tensor(s) (%.3f GiB across %zu shard(s)) + %zu residual (%.3f GiB)\n",
               rate_x2 * 0.5, rate_x2, quality.c_str(), eq_mode.c_str(),
               hstore.loaded ? ", LDLQ-H" : "",
               plan.jobs.size(), est_bytes / (double)(1ULL << 30), shards.size(),
               plan.residual_names.size(), plan.residual_bytes / (double)(1ULL << 30));
        if (opt.dry_run) return 0;

        auto t_start = std::chrono::steady_clock::now();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Metal device\n"); return 1; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
        if (!lib) {
            fprintf(stderr, "metallib error (%s): %s\n", metallib.c_str(), [[err localizedDescription] UTF8String]);
            return 1;
        }
        auto mk = [&](const char* nm) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:nm]];
            if (!fn) { fprintf(stderr, "Missing Metal kernel %s\n", nm); std::exit(1); }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "PSO error %s: %s\n", nm, [[err localizedDescription] UTF8String]); std::exit(1); }
            return pso;
        };
        id<MTLComputePipelineState> p_rfwht   = mk("tfq5_row_fwht");
        id<MTLComputePipelineState> p_cfwht   = mk("tfq5_col_fwht_ss");
        id<MTLComputePipelineState> p_fsc     = mk("tfq5_finalize_scales");
        id<MTLComputePipelineState> p_extract = mk("tfq5_extract_tiles");
        id<MTLComputePipelineState> p_vit = is_fast
            ? mk("tfq5_viterbi_beam1024")
            : ((ke >= 4u) ? mk("tfq5_viterbi_exact_tg4k")
                          : ((ke >= 3u) ? mk("tfq5_viterbi_exact_tg8k") : mk("tfq5_viterbi_exact_dev")));
        id<MTLCommandQueue> q = [dev newCommandQueue];

        fs::create_directories(opt.out_dir);
        tfq5::PwV5Tables pwv5{};
        tfq5::build_canonical_pwv5(pwv5);
        std::string tbl_path = (fs::path(opt.out_dir) / "pw_v5_tables.bin").string();
        if (!tfq5::write_pwv5_file(tbl_path, pwv5)) {
            fprintf(stderr, "Failed writing %s\n", tbl_path.c_str());
            return 1;
        }
        id<MTLBuffer> b_lut = [dev newBufferWithBytes:pwv5.lut_fp16 length:sizeof(pwv5.lut_fp16) options:MTLResourceStorageModeShared];

        uint32_t max_pad_C = 128u, max_pad_R = 128u;
        for (const auto& j : plan.jobs) {
            max_pad_C = std::max(max_pad_C, j.pad_C);
            max_pad_R = std::max(max_pad_R, j.pad_R);
        }
        const uint32_t MAX_CHUNK_R = std::min(4096u, max_pad_R);
        const size_t MAX_ELEMS = (size_t)MAX_CHUNK_R * max_pad_C;
        const size_t MAX_BLK   = (size_t)(MAX_CHUNK_R / 128u) * (max_pad_C / 128u);
        const size_t MAX_TILES = MAX_BLK * 64ull;

        const uint32_t bp_stride = 65536u >> ke;
        const size_t per_tile_bp = is_fast ? (256ull * 1024ull * sizeof(uint16_t)) : (255ull * (size_t)bp_stride);
        const size_t bp_cap = std::min<size_t>(512ull << 20, MAX_TILES * per_tile_bp);
        uint32_t vit_batch = (uint32_t)std::max<size_t>(1ull, std::min<size_t>(MAX_TILES, bp_cap / per_tile_bp));
        const bool need_cost_scratch = (!is_fast && ke < 3u);

        id<MTLBuffer> b_in    = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tmp   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_rot   = [dev newBufferWithLength:MAX_ELEMS * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ss    = [dev newBufferWithLength:MAX_BLK * 128ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_sc    = [dev newBufferWithLength:MAX_BLK * 2ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tiles = [dev newBufferWithLength:MAX_TILES * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_drift = [dev newBufferWithLength:MAX_TILES * 4ull options:MTLResourceStorageModeShared];
        const size_t max_hw_tiles = std::max<size_t>(vit_batch, MAX_CHUNK_R / 16u);
        id<MTLBuffer> b_hw    = [dev newBufferWithLength:max_hw_tiles * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bp    = [dev newBufferWithLength:(size_t)vit_batch * per_tile_bp options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_wout  = [dev newBufferWithLength:(size_t)vit_batch * tw * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_qout  = [dev newBufferWithLength:(size_t)vit_batch * 256ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_stats = [dev newBufferWithLength:(size_t)vit_batch * 3ull * 4ull options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_red_c = [dev newBufferWithLength:(size_t)vit_batch * 8ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_red_s = [dev newBufferWithLength:(size_t)vit_batch * 8ull * 4ull options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_cost  = need_cost_scratch
            ? [dev newBufferWithLength:(size_t)vit_batch * 2ull * bp_stride * 2ull options:MTLResourceStorageModePrivate]
            : nil;

        auto run_viterbi_batch = [&](uint32_t n_tiles, uint32_t tile_off_elems, uint32_t hw_off_elems, uint32_t drift_off, bool use_hw, bool write_q) {
            Tfq5VitParams vp{n_tiles, ke, ko, rate_x2, use_hw ? 1u : 0u, write_q ? 1u : 0u, bp_stride, 0u};
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_vit];
                [enc setBuffer:b_tiles offset:(size_t)tile_off_elems * 4ull atIndex:0];
                [enc setBuffer:b_hw    offset:(size_t)hw_off_elems * 4ull atIndex:1];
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
                    if (need_cost_scratch) [enc setBuffer:b_cost offset:0 atIndex:11];
                }
                [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        };

        std::vector<float> host_chunk;
        std::vector<std::string> shard_names;
        double snr_sum = 0.0;
        uint64_t total_written = 0;

        for (size_t si = 0; si < shards.size(); ++si) {
            const auto& idxs = shards[si];
            std::vector<tfq5::Tfp5TensorMeta> metas;
            metas.reserve(idxs.size());
            std::vector<uint16_t> all_scales;
            std::vector<uint16_t> all_su_sv;
            std::vector<uint32_t> all_words;

            for (size_t ji : idxs) {
                auto& j = plan.jobs[ji];
                const uint32_t R = j.pad_R, C = j.pad_C;
                const uint32_t n_bc = C / 128u;
                const uint32_t n_sc_tot = (R / 128u) * n_bc;
                const uint64_t n_w_tot = tfq5::tensor_u32_words(R, C, rate_x2);

                std::vector<uint16_t> su_f16, sv_f16;
                std::vector<float> su_f32, sv_f32;
                compute_equilibration(st, j, eq_mode, MAX_CHUNK_R, su_f16, sv_f16, su_f32, sv_f32);

                tfq5::Tfp5TensorMeta m{};
                std::strncpy(m.name, j.tfpn_name.c_str(), sizeof(m.name) - 1);
                m.R          = R;
                m.C          = C;
                m.orig_R     = j.orig_R;
                m.orig_C     = j.orig_C;
                m.rate_x2    = rate_x2;
                m.flags      = has_su_sv ? (tfq5::FLAG_HAS_SU | tfq5::FLAG_HAS_SV) : 0u;
                m.sc_off     = (uint32_t)all_scales.size();
                m.su_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
                if (has_su_sv) all_su_sv.insert(all_su_sv.end(), su_f16.begin(), su_f16.end());
                m.sv_off     = has_su_sv ? (uint32_t)all_su_sv.size() : tfq5::NO_VEC;
                if (has_su_sv) all_su_sv.insert(all_su_sv.end(), sv_f16.begin(), sv_f16.end());
                m.word_off   = (uint64_t)all_words.size();
                m.word_count = n_w_tot;
                m.block_meta_off = 0ull;

                all_scales.resize(all_scales.size() + n_sc_tot, 0u);
                all_words.resize(all_words.size() + n_w_tot, 0u);

                // Optional Hessian load & preparation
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

                for (uint32_t r0 = 0; r0 < R; r0 += MAX_CHUNK_R) {
                    const uint32_t rc = std::min(MAX_CHUNK_R, R - r0);
                    const uint32_t n_br = rc / 128u;
                    const uint32_t n_blk = n_br * n_bc;
                    const uint32_t br_base = r0 / 128u;

                    tfq_generic::decode_chunk_to_f32(st, j, r0, rc, host_chunk);
                    if (has_su_sv) {
                        for (uint32_t r = 0; r < rc; ++r) {
                            double sv = (double)sv_f32[r0 + r];
                            float* row = host_chunk.data() + (size_t)r * C;
                            for (uint32_t c = 0; c < C; ++c) {
                                row[c] = (float)((double)row[c] / (sv * (double)su_f32[c]));
                            }
                        }
                    }
                    std::memcpy([b_in contents], host_chunk.data(), host_chunk.size() * sizeof(float));

                    Tfq5MatParams mp{rc, C, rate_x2, cb_scale};
                    Tfq5ScaleParams sp{n_blk, cb_scale};
                    Tfq5ExtractParams ep{rc, C, rate_x2, rate_mse};

                    @autoreleasepool {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p_rfwht];
                        [enc setBuffer:b_in offset:0 atIndex:0]; [enc setBuffer:b_tmp offset:0 atIndex:1];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_bc, rc, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_cfwht];
                        [enc setBuffer:b_tmp offset:0 atIndex:0]; [enc setBuffer:b_rot offset:0 atIndex:1];
                        [enc setBuffer:b_ss offset:0 atIndex:2];  [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(C, n_br, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        [enc setComputePipelineState:p_fsc];
                        [enc setBuffer:b_ss offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                        if (!use_ldlq) {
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
                    std::memcpy(sc_init.data(), [b_sc contents], (size_t)n_blk * sizeof(uint16_t));

                    if (!use_ldlq) {
                        // Data-free path: run GPU Viterbi over all n_blk * 64 tiles in batches
                        const uint32_t total_tiles = n_blk * 64u;
                        std::vector<float> all_stats((size_t)total_tiles * 3ull);
                        for (uint32_t t0 = 0; t0 < total_tiles; t0 += vit_batch) {
                            uint32_t nt = std::min(vit_batch, total_tiles - t0);
                            run_viterbi_batch(nt, t0 * 256u, 0u, t0, false, false);
                            uint64_t dst_w = m.word_off + ((uint64_t)br_base * n_bc * 64ull + t0) * tw;
                            std::memcpy(&all_words[dst_w], [b_wout contents], (size_t)nt * tw * sizeof(uint32_t));
                            std::memcpy(&all_stats[(size_t)t0 * 3ull], [b_stats contents], (size_t)nt * 3ull * sizeof(float));
                        }
                        // Closed-form per-128x128-block fp16 scale refinement & exact SNR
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
                        // Native Block-16 Backward LDLQ + h_col Weighted Viterbi!
                        const float* w_rot_orig = (const float*)[b_rot contents];
                        std::vector<double> E((size_t)rc * C, 0.0);
                        std::vector<float> Q_blk((size_t)rc * 128ull, 0.0f);
                        const uint32_t n_tiles_strip = rc / 16u;
                        float* tiles_ptr = (float*)[b_tiles contents];
                        float* drift_ptr = (float*)[b_drift contents];
                        float* hw_ptr    = (float*)[b_hw contents];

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
                                        for (uint32_t j = 0; j < 16u; ++j) {
                                            double s = 0.0;
                                            for (uint32_t m_i = j; m_i < 16u; ++m_i) s += ck[m_i] * inv16[m_i][j];
                                            G[(size_t)k * 16ull + j] = s;
                                        }
                                    }
                                }

                                // Prepare n_tiles_strip = rc/16 tiles in placement(p) order
                                for (uint32_t t = 0; t < n_tiles_strip; ++t) {
                                    uint32_t br = t / 8u, tr8 = t % 8u;
                                    uint32_t bi = br * n_bc + bc;
                                    float sc = tfq5::f16_bits_to_f32(sc_init[bi]);
                                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

                                    float w_tilde[16][16];
                                    for (uint32_t rr = 0; rr < 16u; ++rr) {
                                        uint32_t r = t * 16u + rr;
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
                                        tiles_ptr[(size_t)t * 256ull + p] = xv;
                                        hw_ptr[(size_t)t * 256ull + p] = hw;
                                        e_sum += (double)hw * (double)xv * (double)xv;
                                    }
                                    drift_ptr[t] = (float)((e_sum / 256.0) * (double)rate_mse);
                                }

                                // Dispatch Viterbi over n_tiles_strip in batches
                                for (uint32_t t0 = 0; t0 < n_tiles_strip; t0 += vit_batch) {
                                    uint32_t nt = std::min(vit_batch, n_tiles_strip - t0);
                                    run_viterbi_batch(nt, t0 * 256u, t0 * 256u, t0, true, true);
                                    const uint32_t* wout = (const uint32_t*)[b_wout contents];
                                    const float* qout = (const float*)[b_qout contents];
                                    for (uint32_t dt = 0; dt < nt; ++dt) {
                                        uint32_t t = t0 + dt;
                                        uint32_t br = t / 8u, tr8 = t % 8u;
                                        uint32_t bi = br * n_bc + bc;
                                        double sc = (double)tfq5::f16_bits_to_f32(sc_init[bi]);
                                        uint64_t blk_idx = (uint64_t)(br_base + br) * n_bc + bc;
                                        uint64_t dst_w = m.word_off + (blk_idx * 64ull + 8ull * tc8 + tr8) * tw;
                                        std::memcpy(&all_words[dst_w], &wout[(size_t)dt * tw], tw * sizeof(uint32_t));
                                        for (uint32_t p = 0; p < 256u; ++p) {
                                            uint32_t l = p >> 3, jj = p & 7u;
                                            uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                                            uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                                            uint32_t r = t * 16u + out_r;
                                            float qv = qout[(size_t)dt * 256ull + p];
                                            Q_blk[(size_t)r * 128ull + tc8 * 16u + in_c] = qv;
                                            E[(size_t)r * C + c0 + in_c] = (double)w_rot_orig[(size_t)r * C + c0 + in_c] - sc * (double)qv;
                                        }
                                    }
                                }
                            }

                            // Closed-form Hessian-optimal per-128x128 scale refinement + E refresh
                            for (uint32_t br = 0; br < n_br; ++br) {
                                uint32_t bi = br * n_bc + bc;
                                double num = 0.0, den = 0.0;
                                for (uint32_t rr = 0; rr < 128u; ++rr) {
                                    uint32_t r = br * 128u + rr;
                                    const float* qrow = &Q_blk[(size_t)r * 128ull];
                                    const float* wrow = &w_rot_orig[(size_t)r * C + bc * 128u];
                                    for (uint32_t j = 0; j < 128u; ++j) {
                                        double qh = 0.0;
                                        const double* hcol_j = &ph.H_rot[(size_t)(bc * 128u + j) * C + bc * 128u];
                                        for (uint32_t k = 0; k < 128u; ++k) qh += (double)qrow[k] * hcol_j[k];
                                        num += (double)wrow[j] * qh;
                                        den += (double)qrow[j] * qh;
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
                }

                m.weight_xxh64 = tfq_xxh64::hash(&all_words[m.word_off], (size_t)(m.word_count * sizeof(uint32_t)));
                float snr = (tot_sig > 0.0) ? (float)(10.0 * std::log10(tot_sig / std::max(tot_err, 1e-18))) : 0.0f;
                j.snr_db = snr;
                m.snr_db = snr;
                snr_sum += snr;
                metas.push_back(m);
            }

            char fn[96];
            snprintf(fn, sizeof(fn), "tfq5-%05zu-of-%05zu.tffp5", si + 1, shards.size());
            shard_names.push_back(fn);
            uint64_t sz = write_tfp5_shard((fs::path(opt.out_dir) / fn).string(), metas, all_scales, all_su_sv, all_words);
            total_written += sz;
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("  wrote %s (%zu tensor(s), %.3f GiB) [%.1fs]\n", fn, metas.size(), sz / (double)(1ULL << 30), dt);
            fflush(stdout);
        }

        plan.tfq_bytes = total_written;
        tfq_generic::package_residuals_and_manifest(
            st, opt, plan, shard_names, "TFQ5", tfq5::FORMAT_VER, "pw_v5_tables.bin", "tfq5_manifest.json"
        );
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("TFQ5 Metal DONE: %zu tensor(s) -> %.3f GiB (%zu shard(s), %.1f bpw, %s, eq=%s) | mean SNR=%.2f dB | %.1fs -> %s\n",
               plan.jobs.size(), total_written / (double)(1ULL << 30), shards.size(),
               rate_x2 * 0.5, quality.c_str(), eq_mode.c_str(),
               snr_sum / plan.jobs.size(), secs, opt.out_dir.c_str());
    }
    return 0;
}
