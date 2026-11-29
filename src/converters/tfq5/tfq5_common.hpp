#pragma once
// ============================================================================
// TFQ5 Shared Host Utilities for Metal & CUDA Converters
//
// Guarantees 100% SHA-256 bit-identity between Apple Silicon Metal and NVIDIA
// CUDA converters by sharing identical fp64 host implementations of:
//   - TFP5 v5 shard serialization (including FLAG_PER_ROWBLK_RATE block_meta)
//   - Deterministic Sinkhorn / sign equilibration
//   - Optional tfq_hessian_v1 loader + 2D FWHT rotation + Cholesky LDLQ prep
//   - 0.5 bpw Marginal-Utility Hessian-KL Knapsack solver & rate-plan JSON loader
//   - 2-Step Post-Quant Coordinate-Descent Scale Polish (S_blk + sv exact LS)
// ============================================================================
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>
#include "../generic/planner.hpp"
#include "tfq5_format.hpp"

namespace tfq5_conv {

namespace fs = std::filesystem;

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

static inline double knapsack_distortion_curve(uint32_t rate_x2) {
    return 0.140 * std::pow(2.0, -static_cast<double>(static_cast<int>(rate_x2) - 3));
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

static inline bool parse_bits_to_rate_x2(const std::string& bv, uint32_t& rate_x2) {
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

struct TensorRateSpec {
    bool mixed_rowblk = false;
    uint32_t uniform_rate_x2 = 6u;
    std::vector<uint8_t> rowblk_rates;      // length = pad_R / 128
    std::vector<uint64_t> rowblk_word_offs; // length = pad_R / 128 + 1
    uint64_t total_words = 0;

    static TensorRateSpec make_uniform(uint32_t pad_R, uint32_t pad_C, uint32_t rate_x2) {
        TensorRateSpec s;
        s.mixed_rowblk = false;
        s.uniform_rate_x2 = rate_x2;
        uint32_t nbr = pad_R / 128u;
        uint32_t nbc = pad_C / 128u;
        s.rowblk_rates.assign(nbr, static_cast<uint8_t>(rate_x2));
        s.rowblk_word_offs.resize(nbr + 1u);
        uint64_t acc = 0;
        for (uint32_t br = 0; br < nbr; ++br) {
            s.rowblk_word_offs[br] = acc;
            acc += (uint64_t)nbc * 256ull * (uint64_t)rate_x2;
        }
        s.rowblk_word_offs[nbr] = acc;
        s.total_words = acc;
        return s;
    }

    static TensorRateSpec make_mixed(uint32_t pad_R, uint32_t pad_C, const std::vector<uint8_t>& rates, bool force_mixed_flag = false) {
        TensorRateSpec s;
        uint32_t nbr = pad_R / 128u;
        uint32_t nbc = pad_C / 128u;
        if (rates.size() != nbr) {
            fprintf(stderr, "TensorRateSpec::make_mixed: rates.size()=%zu != nbr=%u\n", rates.size(), nbr);
            std::exit(1);
        }
        bool any_diff = false;
        for (uint32_t br = 0; br < nbr; ++br) {
            if (!tfq5::valid_rate_x2(rates[br])) {
                fprintf(stderr, "TensorRateSpec::make_mixed: invalid rowblk_rates[%u]=%u\n", br, rates[br]);
                std::exit(1);
            }
            if (rates[br] != rates[0]) any_diff = true;
        }
        s.mixed_rowblk = (any_diff || force_mixed_flag);
        s.uniform_rate_x2 = s.mixed_rowblk ? 0u : (uint32_t)rates[0];
        s.rowblk_rates = rates;
        s.rowblk_word_offs.resize(nbr + 1u);
        uint64_t acc = 0;
        for (uint32_t br = 0; br < nbr; ++br) {
            s.rowblk_word_offs[br] = acc;
            acc += (uint64_t)nbc * 256ull * (uint64_t)rates[br];
        }
        s.rowblk_word_offs[nbr] = acc;
        s.total_words = acc;
        return s;
    }

    double avg_bpw() const {
        if (rowblk_rates.empty()) return uniform_rate_x2 * 0.5;
        double sum = 0.0;
        for (uint8_t r : rowblk_rates) sum += (double)r * 0.5;
        return sum / (double)rowblk_rates.size();
    }
};

static inline uint64_t tfp5_tensor_est_bytes(
    uint32_t pad_R, uint32_t pad_C, const TensorRateSpec& spec, bool has_su_sv
) {
    uint64_t words = spec.total_words;
    uint64_t sc = (uint64_t)(pad_R / 128u) * (pad_C / 128u);
    uint64_t susv = has_su_sv ? ((uint64_t)pad_R + (uint64_t)pad_C) : 0ull;
    uint64_t bm = spec.mixed_rowblk ? tfq5::rowblk_meta_bytes(pad_R / 128u) : 0ull;
    return words * 4ull + sc * 2ull + susv * 2ull + bm;
}

static inline std::vector<std::vector<size_t>> partition_tfq5_shards(
    const std::vector<tfq_generic::QuantJob>& jobs,
    const std::vector<TensorRateSpec>& specs,
    bool has_su_sv,
    uint64_t max_shard_bytes
) {
    std::vector<std::vector<size_t>> shards;
    std::vector<size_t> cur;
    uint64_t cur_bytes = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        uint64_t b = tfp5_tensor_est_bytes(jobs[i].pad_R, jobs[i].pad_C, specs[i], has_su_sv);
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

// Write TFP5 v5 shard with optional per-128-row-block metadata section.
// `rel_bmeta_offs[i]` holds the 8-byte-aligned offset within `block_meta_all` when
// `(metas[i].flags & FLAG_PER_ROWBLK_RATE) != 0`, and UINT64_MAX otherwise.
// When `block_meta_all` is empty, layout is 100% byte-identical to uniform TFP5 v5.
static inline uint64_t write_tfp5_shard(
    const std::string& path,
    std::vector<tfq5::Tfp5TensorMeta> metas,
    const std::vector<uint16_t>& scales,
    const std::vector<uint16_t>& su_sv,
    const std::vector<uint32_t>& words,
    const std::vector<uint8_t>& block_meta_all = {},
    const std::vector<uint64_t>& rel_bmeta_offs = {}
) {
    const uint64_t off_meta    = sizeof(tfq5::Tfp5Header);
    const uint64_t meta_bytes  = (uint64_t)metas.size() * sizeof(tfq5::Tfp5TensorMeta);
    const uint64_t off_scales  = tfq5::align_up_16k(off_meta + meta_bytes);
    const uint64_t sc_bytes    = (uint64_t)scales.size() * sizeof(uint16_t);
    const uint64_t off_su_sv   = tfq5::align_up_16k(off_scales + sc_bytes);
    const uint64_t susv_bytes  = (uint64_t)su_sv.size() * sizeof(uint16_t);
    const uint64_t bmeta_off   = tfq5::align_up_8(off_su_sv + susv_bytes);
    const uint64_t bmeta_bytes = (uint64_t)block_meta_all.size();
    const uint64_t off_weights = tfq5::align_up_16k(bmeta_off + bmeta_bytes);
    const uint64_t w_bytes     = (uint64_t)words.size() * sizeof(uint32_t);
    const uint64_t total_size  = tfq5::align_up_16k(off_weights + w_bytes);

    for (size_t i = 0; i < metas.size(); ++i) {
        if (metas[i].flags & tfq5::FLAG_PER_ROWBLK_RATE) {
            if (i >= rel_bmeta_offs.size() || rel_bmeta_offs[i] == UINT64_MAX) {
                fprintf(stderr, "write_tfp5_shard: missing rel_bmeta_off for '%s'\n", metas[i].name);
                std::exit(1);
            }
            metas[i].block_meta_off = bmeta_off + rel_bmeta_offs[i];
        } else {
            metas[i].block_meta_off = 0ull;
        }
    }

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
    if (bmeta_bytes) {
        write_zeros(bmeta_off - (off_su_sv + susv_bytes));
        tfq_generic::fwrite_or_die(block_meta_all.data(), (size_t)bmeta_bytes, f, path);
        write_zeros(off_weights - (bmeta_off + bmeta_bytes));
    } else {
        write_zeros(off_weights - (off_su_sv + susv_bytes));
    }
    if (w_bytes) tfq_generic::fwrite_or_die(words.data(), (size_t)w_bytes, f, path);
    write_zeros(total_size - (off_weights + w_bytes));
    tfq_generic::fclose_or_die(f, path);
    return total_size;
}

static inline void init_safetensors_input(tfq_generic::SafetensorsDir& st, const std::string& input_path) {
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
static inline void compute_equilibration_from_f32(
    const float* W_pad,
    uint32_t orig_R,
    uint32_t orig_C,
    uint32_t pad_R,
    uint32_t pad_C,
    const std::string& eq_mode,
    std::vector<uint16_t>& su_f16,
    std::vector<uint16_t>& sv_f16,
    std::vector<float>& su_f32,
    std::vector<float>& sv_f32
) {
    const uint32_t R = pad_R, C = pad_C;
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

    std::vector<double> su_mag(C, 1.0), sv_mag(R, 1.0);
    for (int step = 0; step < 4; ++step) {
        std::vector<double> row_rms(orig_R, 0.0);
        for (uint32_t r = 0; r < orig_R; ++r) {
            const float* row = W_pad + (size_t)r * C;
            double inv_sv = 1.0 / sv_mag[r];
            double ss = 0.0;
            for (uint32_t c = 0; c < orig_C; ++c) {
                double v = ((double)row[c] * inv_sv) / su_mag[c];
                ss += v * v;
            }
            row_rms[r] = std::sqrt(ss / (double)orig_C + 1e-12);
        }
        double mean_r = 0.0;
        for (uint32_t r = 0; r < orig_R; ++r) mean_r += row_rms[r];
        mean_r /= (double)orig_R;
        if (mean_r > 1e-12) {
            for (uint32_t r = 0; r < orig_R; ++r) {
                double fac = std::sqrt(row_rms[r] / mean_r);
                fac = std::min(4.0, std::max(0.25, fac));
                sv_mag[r] = std::min(8.0, std::max(0.125, sv_mag[r] * fac));
            }
        }
        std::vector<double> col_ss(orig_C, 0.0);
        for (uint32_t r = 0; r < orig_R; ++r) {
            const float* row = W_pad + (size_t)r * C;
            double inv_sv = 1.0 / sv_mag[r];
            for (uint32_t c = 0; c < orig_C; ++c) {
                double v = ((double)row[c] * inv_sv) / su_mag[c];
                col_ss[c] += v * v;
            }
        }
        std::vector<double> col_rms(orig_C, 0.0);
        double mean_c = 0.0;
        for (uint32_t c = 0; c < orig_C; ++c) {
            col_rms[c] = std::sqrt(col_ss[c] / (double)orig_R + 1e-12);
            mean_c += col_rms[c];
        }
        mean_c /= (double)orig_C;
        if (mean_c > 1e-12) {
            for (uint32_t c = 0; c < orig_C; ++c) {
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

static inline void compute_equilibration(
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
        auto ends_with = [](const std::string& s, const char* suf) {
            size_t sl = std::strlen(suf);
            return s.size() > sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        for (const char* suf : {".gate_proj", ".up_proj", ".gate", ".up"}) {
            if (ends_with(base, suf)) {
                std::string pfx = base.substr(0, base.size() - std::strlen(suf));
                if (st.has(pfx + ".gate_up")) return pfx + ".gate_up";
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

    bool load_diag(const std::string& key, uint32_t orig_C, std::vector<double>& diag_out) const {
        if (key.empty() || !st.has(key)) return false;
        const auto& ti = st.tensors.at(key);
        const uint8_t* ptr = st.data_ptr(ti);
        diag_out.assign(orig_C, 0.0);
        if (ti.shape.size() == 1 && ti.shape[0] == orig_C) {
            if (ti.dtype == "F64") {
                const double* p = reinterpret_cast<const double*>(ptr);
                for (uint32_t c = 0; c < orig_C; ++c) diag_out[c] = std::max(0.0, p[c]);
            } else {
                for (uint32_t c = 0; c < orig_C; ++c)
                    diag_out[c] = std::max(0.0, (double)tfq_generic::read_elem_f32(ptr, ti.dtype, c));
            }
            return true;
        }
        if (ti.shape.size() == 2 && ti.shape[0] == orig_C && ti.shape[1] == orig_C) {
            if (ti.dtype == "F64") {
                const double* p = reinterpret_cast<const double*>(ptr);
                for (uint32_t c = 0; c < orig_C; ++c) diag_out[c] = std::max(0.0, p[(size_t)c * orig_C + c]);
            } else {
                for (uint32_t c = 0; c < orig_C; ++c)
                    diag_out[c] = std::max(0.0, (double)tfq_generic::read_elem_f32(ptr, ti.dtype, (uint64_t)c * orig_C + c));
            }
            return true;
        }
        return false;
    }
};

static inline void fwht128_f64_inplace(double* x) {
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
    std::vector<double> H_raw;     // [C, C] symmetrized original-space Hessian
    std::vector<double> H_rot;     // [C, C]
    std::vector<double> C_chol;    // [C, C] lower triangular: H_rot = C_chol * C_chol^T
    std::vector<float>  h_col;     // [C] normalized per-16-col-block positive weights
};

static inline bool prepare_rotated_hessian(
    const std::vector<double>& H_raw,
    const std::vector<float>& su_f32,
    uint32_t C,
    PreparedHessian& out
) {
    out.C = C;
    out.H_raw.assign((size_t)C * C, 0.0);
    out.H_rot.assign((size_t)C * C, 0.0);
    for (uint32_t i = 0; i < C; ++i) {
        double si = (double)su_f32[i];
        for (uint32_t j = 0; j < C; ++j) {
            double h = 0.5 * (H_raw[(size_t)i * C + j] + H_raw[(size_t)j * C + i]);
            out.H_raw[(size_t)i * C + j] = h;
            out.H_rot[(size_t)i * C + j] = h * si * (double)su_f32[j];
        }
    }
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

static inline void invert_lower16(const double* C_chol, uint32_t C, uint32_t c0, double inv16[16][16]) {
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

// ============================================================================
// Zero-Dependency Rate-Plan JSON Loader (`tfq5-rate-plan-v1`)
// ============================================================================
struct RatePlanEntry {
    bool mixed_rowblk = false;
    uint32_t rate_x2 = 6u;
    std::vector<uint8_t> rowblk_rates;
};

struct RatePlan {
    bool loaded = false;
    std::map<std::string, RatePlanEntry> tensors;

    const RatePlanEntry* lookup(const std::string& weight_name, const std::string& tfp5_name) const {
        if (!loaded) return nullptr;
        auto it = tensors.find(tfp5_name);
        if (it != tensors.end()) return &it->second;
        it = tensors.find(weight_name);
        if (it != tensors.end()) return &it->second;
        return nullptr;
    }
};

namespace detail_json {

static inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
}

static inline bool parse_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'n') out.push_back('\n');
            else if (e == 't') out.push_back('\t');
            else if (e == 'r') out.push_back('\r');
            else out.push_back(e);
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static inline void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    char c = s[i];
    if (c == '"') {
        std::string dummy;
        parse_string(s, i, dummy);
        return;
    }
    if (c == '{' || c == '[') {
        char open_c = c, close_c = (c == '{') ? '}' : ']';
        int depth = 0;
        while (i < s.size()) {
            if (s[i] == '"') {
                std::string dummy;
                parse_string(s, i, dummy);
                continue;
            }
            if (s[i] == open_c) ++depth;
            else if (s[i] == close_c) {
                --depth;
                ++i;
                if (depth == 0) return;
                continue;
            }
            ++i;
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && !std::isspace((unsigned char)s[i])) ++i;
}

static inline bool parse_int_array(const std::string& s, size_t& i, std::vector<uint8_t>& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    out.clear();
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') { ++i; return true; }
    while (i < s.size()) {
        skip_ws(s, i);
        char* endp = nullptr;
        long v = std::strtol(s.c_str() + i, &endp, 10);
        if (endp == s.c_str() + i) return false;
        out.push_back((uint8_t)v);
        i = (size_t)(endp - s.c_str());
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

} // namespace detail_json

static inline RatePlan load_rate_plan_json(const std::string& path) {
    std::ifstream f(path);
    if (!f.good()) {
        fprintf(stderr, "Cannot open rate plan JSON: %s\n", path.c_str());
        std::exit(1);
    }
    std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    RatePlan rp;
    rp.loaded = true;

    size_t i = 0;
    detail_json::skip_ws(txt, i);
    if (i >= txt.size() || txt[i] != '{') {
        fprintf(stderr, "Invalid rate plan JSON (expected object): %s\n", path.c_str());
        std::exit(1);
    }
    ++i;
    while (i < txt.size()) {
        detail_json::skip_ws(txt, i);
        if (i < txt.size() && txt[i] == '}') break;
        std::string key;
        if (!detail_json::parse_string(txt, i, key)) break;
        detail_json::skip_ws(txt, i);
        if (i >= txt.size() || txt[i] != ':') break;
        ++i;
        detail_json::skip_ws(txt, i);
        if (key == "tensors" && i < txt.size() && txt[i] == '{') {
            ++i;
            while (i < txt.size()) {
                detail_json::skip_ws(txt, i);
                if (i < txt.size() && txt[i] == '}') { ++i; break; }
                std::string tname;
                if (!detail_json::parse_string(txt, i, tname)) break;
                detail_json::skip_ws(txt, i);
                if (i >= txt.size() || txt[i] != ':') break;
                ++i;
                detail_json::skip_ws(txt, i);
                if (i >= txt.size() || txt[i] != '{') { detail_json::skip_value(txt, i); }
                else {
                    ++i;
                    RatePlanEntry e{};
                    std::string wname;
                    while (i < txt.size()) {
                        detail_json::skip_ws(txt, i);
                        if (i < txt.size() && txt[i] == '}') { ++i; break; }
                        std::string fkey;
                        if (!detail_json::parse_string(txt, i, fkey)) break;
                        detail_json::skip_ws(txt, i);
                        if (i >= txt.size() || txt[i] != ':') break;
                        ++i;
                        detail_json::skip_ws(txt, i);
                        if (fkey == "mixed_rowblk") {
                            if (txt.compare(i, 4, "true") == 0) { e.mixed_rowblk = true; i += 4; }
                            else if (txt.compare(i, 5, "false") == 0) { e.mixed_rowblk = false; i += 5; }
                            else detail_json::skip_value(txt, i);
                        } else if (fkey == "rate_x2") {
                            char* endp = nullptr;
                            e.rate_x2 = (uint32_t)std::strtoul(txt.c_str() + i, &endp, 10);
                            i = (size_t)(endp - txt.c_str());
                        } else if (fkey == "rowblk_rates") {
                            if (!detail_json::parse_int_array(txt, i, e.rowblk_rates)) {
                                fprintf(stderr, "Bad rowblk_rates array for '%s' in %s\n", tname.c_str(), path.c_str());
                                std::exit(1);
                            }
                        } else if (fkey == "weight_name") {
                            detail_json::parse_string(txt, i, wname);
                        } else {
                            detail_json::skip_value(txt, i);
                        }
                        detail_json::skip_ws(txt, i);
                        if (i < txt.size() && txt[i] == ',') ++i;
                    }
                    rp.tensors[tname] = e;
                    if (!wname.empty() && wname != tname) rp.tensors[wname] = e;
                }
                detail_json::skip_ws(txt, i);
                if (i < txt.size() && txt[i] == ',') ++i;
            }
        } else {
            detail_json::skip_value(txt, i);
        }
        detail_json::skip_ws(txt, i);
        if (i < txt.size() && txt[i] == ',') ++i;
    }
    return rp;
}

// ============================================================================
// Built-In C++ 0.5 bpw Marginal-Utility Hessian-KL Knapsack Solver
// (Exact match to tools/tfq5_knapsack.py)
// ============================================================================
static inline double role_sensitivity_weight(const std::string& name) {
    std::string low = name;
    for (char& c : low) c = (char)std::tolower((unsigned char)c);
    if (low.find("lm_head") != std::string::npos) return 1.65;
    if (low.find("embed_tokens") != std::string::npos || low.find("wte") != std::string::npos) return 1.60;
    if (low.find("self_attn") != std::string::npos || low.find("attention") != std::string::npos ||
        low.find("q_proj") != std::string::npos || low.find("k_proj") != std::string::npos ||
        low.find("v_proj") != std::string::npos || low.find("o_proj") != std::string::npos ||
        low.find("qkv_proj") != std::string::npos) return 1.45;
    if (low.find("down_proj") != std::string::npos || low.find(".w2") != std::string::npos || low.find(".down") != std::string::npos) return 1.30;
    if (low.find("gate_proj") != std::string::npos || low.find(".w1") != std::string::npos || low.find(".gate") != std::string::npos) return 1.05;
    if (low.find("up_proj") != std::string::npos || low.find(".w3") != std::string::npos || low.find(".up") != std::string::npos) return 1.00;
    if (low.find("experts") != std::string::npos || low.find("moe") != std::string::npos) return 1.05;
    return 1.10;
}

static inline int parse_layer_index(const std::string& name) {
    size_t pos = name.find("layers.");
    if (pos == std::string::npos) return -1;
    pos += 7;
    if (pos >= name.size() || !std::isdigit((unsigned char)name[pos])) return -1;
    int v = 0;
    while (pos < name.size() && std::isdigit((unsigned char)name[pos])) {
        v = v * 10 + (name[pos] - '0');
        ++pos;
    }
    return v;
}

struct KnapsackSummary {
    double achieved_bpw = 0.0;
    double proxy_dist_uniform = 0.0;
    double proxy_dist_mixed = 0.0;
    double dist_reduction_pct = 0.0;
    bool hessian_used = false;
};

static inline KnapsackSummary solve_tfq5_knapsack(
    const tfq_generic::SafetensorsDir& st,
    const std::vector<tfq_generic::QuantJob>& jobs,
    const HessianStore& hstore,
    bool has_su_sv,
    bool mixed_rowblk,
    double target_bpw,   // > 0 if using bpw budget
    double target_gib,   // > 0 if using GiB budget
    uint32_t min_rate_x2,
    uint32_t max_rate_x2,
    std::vector<TensorRateSpec>& specs_out
) {
    struct Unit {
        std::string id;
        size_t job_idx;
        int br; // -1 for whole tensor
        double sens;
        uint64_t pad_elems;
        uint64_t step_bytes;
        uint32_t rate_x2;
        uint32_t max_r2;
    };

    int max_layer = -1;
    for (const auto& j : jobs) max_layer = std::max(max_layer, parse_layer_index(j.weight_name));
    int num_layers = (max_layer >= 0) ? (max_layer + 1) : 0;

    // Collect Hessian diagonals if available
    std::vector<std::vector<double>> h_diags(jobs.size());
    std::vector<double> mean_h_vals;
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (hstore.loaded) {
            std::string hkey = hstore.resolve_key(jobs[i].weight_name);
            if (!hkey.empty() && hstore.load_diag(hkey, jobs[i].orig_C, h_diags[i])) {
                double m = 0.0;
                for (double v : h_diags[i]) m += v;
                m /= (double)std::max<size_t>(1, h_diags[i].size());
                if (m > 0.0) mean_h_vals.push_back(m);
            }
        }
    }
    bool hessian_used = !mean_h_vals.empty();
    double fallback_h = 1.0;
    if (hessian_used) {
        std::sort(mean_h_vals.begin(), mean_h_vals.end());
        fallback_h = mean_h_vals[mean_h_vals.size() / 2];
    }

    std::vector<Unit> units;
    std::vector<std::pair<size_t, size_t>> job_unit_spans(jobs.size());
    uint64_t fixed_overhead = 0;
    std::vector<float> chunk_buf;

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        uint32_t nbr = j.pad_R / 128u;
        uint32_t nbc = j.pad_C / 128u;
        fixed_overhead += (uint64_t)nbr * nbc * 2ull;
        if (has_su_sv) fixed_overhead += ((uint64_t)j.pad_R + (uint64_t)j.pad_C) * 2ull;
        if (mixed_rowblk) fixed_overhead += tfq5::rowblk_meta_bytes(nbr);

        double role_w = role_sensitivity_weight(j.weight_name);
        int lidx = parse_layer_index(j.weight_name);
        double boundary_w = (lidx >= 0 && num_layers > 2 && (lidx == 0 || lidx == num_layers - 1)) ? 1.35 : 1.0;
        const auto& hd = h_diags[i];

        std::vector<double> rb_sens(nbr, 1e-30);
        for (uint32_t br = 0; br < nbr; ++br) {
            uint32_t r0 = br * 128u;
            uint32_t r_valid = (r0 < j.orig_R) ? std::min(128u, j.orig_R - r0) : 0u;
            if (r_valid == 0u) continue;
            tfq_generic::decode_chunk_to_f32(st, j, r0, 128u, chunk_buf);
            std::vector<double> col_e(j.orig_C, 0.0);
            for (uint32_t rr = 0; rr < r_valid; ++rr) {
                const float* row = chunk_buf.data() + (size_t)rr * j.pad_C;
                for (uint32_t c = 0; c < j.orig_C; ++c) {
                    double v = (double)row[c];
                    col_e[c] += v * v;
                }
            }
            double s_val = 0.0;
            if (!hd.empty()) {
                for (uint32_t c = 0; c < j.orig_C; ++c) s_val += col_e[c] * hd[c];
            } else {
                for (uint32_t c = 0; c < j.orig_C; ++c) s_val += col_e[c];
                s_val *= fallback_h;
                if (!hessian_used) s_val *= role_w * boundary_w;
            }
            rb_sens[br] = std::max(s_val, 1e-30);
        }

        size_t u0 = units.size();
        if (mixed_rowblk) {
            for (uint32_t br = 0; br < nbr; ++br) {
                char idbuf[96];
                snprintf(idbuf, sizeof(idbuf), "%s#br%05u", j.tfpn_name.c_str(), br);
                uint64_t pe = 128ull * (uint64_t)j.pad_C;
                units.push_back(Unit{idbuf, i, (int)br, rb_sens[br], pe, pe / 16ull, min_rate_x2, max_rate_x2});
            }
        } else {
            double tot_s = 0.0;
            for (double v : rb_sens) tot_s += v;
            uint64_t pe = (uint64_t)j.pad_R * (uint64_t)j.pad_C;
            units.push_back(Unit{j.tfpn_name, i, -1, std::max(tot_s, 1e-30), pe, pe / 16ull, min_rate_x2, max_rate_x2});
        }
        job_unit_spans[i] = {u0, units.size()};
    }

    uint64_t tot_pad_elems = 0;
    uint64_t cur_bytes = (target_gib > 0.0) ? (fixed_overhead + 64ull + (uint64_t)jobs.size() * 128ull + 4ull * tfq5::ALIGN_16K) : 0ull;
    for (const auto& u : units) {
        tot_pad_elems += u.pad_elems;
        cur_bytes += u.step_bytes * (uint64_t)u.rate_x2;
    }

    uint64_t budget_bytes = 0;
    if (target_gib > 0.0) {
        budget_bytes = (uint64_t)std::llround(target_gib * (double)(1ULL << 30));
    } else {
        budget_bytes = (uint64_t)std::floor(target_bpw * (double)tot_pad_elems / 8.0 + 1e-6);
    }

    struct HeapItem {
        double gpb;
        uint64_t step_bytes;
        std::string id;
        size_t idx;
        bool operator<(const HeapItem& o) const {
            if (gpb != o.gpb) return gpb < o.gpb; // max-heap on gpb
            if (step_bytes != o.step_bytes) return step_bytes > o.step_bytes;
            return id > o.id;
        }
    };
    std::priority_queue<HeapItem> pq;
    for (size_t ui = 0; ui < units.size(); ++ui) {
        if (units[ui].rate_x2 < units[ui].max_r2) {
            double dd = knapsack_distortion_curve(units[ui].rate_x2) - knapsack_distortion_curve(units[ui].rate_x2 + 1u);
            double gpb = (units[ui].sens * dd) / (double)units[ui].step_bytes;
            pq.push(HeapItem{gpb, units[ui].step_bytes, units[ui].id, ui});
        }
    }

    while (!pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        auto& u = units[top.idx];
        if (cur_bytes + u.step_bytes <= budget_bytes) {
            u.rate_x2 += 1u;
            cur_bytes += u.step_bytes;
            if (u.rate_x2 < u.max_r2) {
                double dd = knapsack_distortion_curve(u.rate_x2) - knapsack_distortion_curve(u.rate_x2 + 1u);
                double gpb = (u.sens * dd) / (double)u.step_bytes;
                pq.push(HeapItem{gpb, u.step_bytes, u.id, top.idx});
            }
        }
    }

    specs_out.resize(jobs.size());
    double weighted_bits = 0.0;
    double dist_mixed = 0.0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto [u0, u1] = job_unit_spans[i];
        if (mixed_rowblk) {
            std::vector<uint8_t> rb_rates;
            rb_rates.reserve(u1 - u0);
            for (size_t ui = u0; ui < u1; ++ui) rb_rates.push_back((uint8_t)units[ui].rate_x2);
            specs_out[i] = TensorRateSpec::make_mixed(jobs[i].pad_R, jobs[i].pad_C, rb_rates, false);
        } else {
            specs_out[i] = TensorRateSpec::make_uniform(jobs[i].pad_R, jobs[i].pad_C, units[u0].rate_x2);
        }
    }
    for (const auto& u : units) {
        weighted_bits += ((double)u.rate_x2 * 0.5) * (double)u.pad_elems;
        dist_mixed += u.sens * knapsack_distortion_curve(u.rate_x2);
    }
    double achieved_bpw = (tot_pad_elems > 0) ? (weighted_bits / (double)tot_pad_elems) : 0.0;
    double dist_unif = 0.0;
    double unif_curve = 0.140 * std::pow(2.0, -(2.0 * achieved_bpw - 3.0));
    for (const auto& u : units) dist_unif += u.sens * unif_curve;

    KnapsackSummary ks{};
    ks.achieved_bpw = achieved_bpw;
    ks.proxy_dist_uniform = dist_unif;
    ks.proxy_dist_mixed = dist_mixed;
    ks.dist_reduction_pct = (dist_unif > 0.0) ? 100.0 * (1.0 - dist_mixed / dist_unif) : 0.0;
    ks.hessian_used = hessian_used;
    return ks;
}

// ============================================================================
// 2-Step Post-Quant Coordinate-Descent Scale Polish (Deterministic fp64 -> fp16)
//
// Minimizes exact original-space error:
//   L(S_blk, sv) = sum_r (W_orig[r] - sv[r] * Q_unrot[r]) H (W_orig[r] - sv[r] * Q_unrot[r])^T
// over 2 alternating coordinate-descent sweeps:
//   Step A: Closed-form LS refit of each 128x128 block scale S_blk[br, bc] (rounded fp16)
//   Step B: When FLAG_HAS_SV, exact closed-form LS refit of each row scale sv[r]
//           (preserving sign, clamping step ratio to [0.25, 4.0], rounded fp16)
// Every fp16 update is guarded by an exact fp64 monotonicity check.
// ============================================================================
struct PolishStats {
    double sig_frob = 0.0;
    double err_frob_before = 0.0;
    double err_frob_after = 0.0;
    double err_h_before = 0.0;
    double err_h_after = 0.0;
    bool has_h = false;

    double snr_before_db() const {
        return (sig_frob > 0.0) ? 10.0 * std::log10(sig_frob / std::max(err_frob_before, 1e-18)) : 0.0;
    }
    double snr_after_db() const {
        return (sig_frob > 0.0) ? 10.0 * std::log10(sig_frob / std::max(err_frob_after, 1e-18)) : 0.0;
    }
};

static inline void decode_block_unrotated_f64(
    const uint32_t* blk_words,
    uint32_t rate_x2,
    const uint16_t* lut_fp16,
    double U_out[128 * 128]
) {
    const uint32_t ke = tfq5::rate_k_even(rate_x2);
    const uint32_t ko = tfq5::rate_k_odd(rate_x2);
    const uint32_t tw = tfq5::tile_u32_words(rate_x2);

    // 1. Decode 64 16x16 tiles into Q_tilde[128, 128]
    for (uint32_t tc8 = 0; tc8 < 8u; ++tc8) {
        for (uint32_t tr8 = 0; tr8 < 8u; ++tr8) {
            const uint32_t* w = blk_words + (size_t)(8u * tc8 + tr8) * tw;
            uint32_t st = 0x5A5Au;
            uint32_t bit_pos = 0u;
            for (uint32_t p = 0; p < 256u; ++p) {
                uint32_t kp = (p & 1u) ? ko : ke;
                uint32_t sym = 0u;
                for (uint32_t b = 0; b < kp; ++b) {
                    uint32_t wi = bit_pos >> 5;
                    uint32_t off = 31u - (bit_pos & 31u);
                    sym = (sym << 1) | ((w[wi] >> off) & 1u);
                    ++bit_pos;
                }
                st = ((st << kp) | sym) & 0xFFFFu;
                double qv = (double)tfq5::f16_bits_to_f32(lut_fp16[(st * 0x61C88647u) >> 21]);
                uint32_t l = p >> 3, jj = p & 7u;
                uint32_t out_r = (l >> 2) + 8u * (jj >> 2);
                uint32_t in_c  = 2u * (l & 3u) + (jj & 1u) + 8u * ((jj >> 1) & 1u);
                U_out[(size_t)(tr8 * 16u + out_r) * 128u + (tc8 * 16u + in_c)] = qv;
            }
        }
    }
    // 2. Inverse 2D FWHT-128 (rows then cols)
    for (uint32_t rr = 0; rr < 128u; ++rr) {
        fwht128_f64_inplace(&U_out[(size_t)rr * 128u]);
    }
    double col_tmp[128];
    for (uint32_t cc = 0; cc < 128u; ++cc) {
        for (uint32_t rr = 0; rr < 128u; ++rr) col_tmp[rr] = U_out[(size_t)rr * 128u + cc];
        fwht128_f64_inplace(col_tmp);
        for (uint32_t rr = 0; rr < 128u; ++rr) U_out[(size_t)rr * 128u + cc] = col_tmp[rr];
    }
}

static inline void polish_chunk_2step(
    const float* W_orig_chunk,     // [rc, C] original un-equilibrated weight chunk
    uint32_t r0,
    uint32_t rc,
    uint32_t orig_R,
    uint32_t C,
    const TensorRateSpec& spec,
    const tfq5::PwV5Tables& pwv5,
    bool has_su,
    bool has_sv,
    const std::vector<float>& su_f32,
    std::vector<uint16_t>& sv_f16, // [pad_R] updated in-place if has_sv
    std::vector<float>& sv_f32,    // [pad_R] updated in-place if has_sv
    std::vector<uint16_t>& all_scales,
    uint32_t sc_off,
    const std::vector<uint32_t>& all_words,
    uint64_t word_off,
    const double* H_raw,           // optional [C, C] symmetrized original-space Hessian, or nullptr
    PolishStats& stats_acc
) {
    const uint32_t n_br = rc / 128u;
    const uint32_t n_bc = C / 128u;
    const uint32_t br_base = r0 / 128u;
    const bool use_h = (H_raw != nullptr);
    if (use_h) stats_acc.has_h = true;

    std::vector<double> V((size_t)128u * C);         // unrotated Q_tilde * su for one row-block
    std::vector<double> W_hat((size_t)128u * C);     // current reconstructed row-block
    std::vector<double> WH, QH, A_bc;
    if (use_h) {
        WH.resize((size_t)128u * C);
        QH.resize((size_t)128u * C);
        A_bc.resize(128u * 128u);
    }
    double U_blk[128 * 128];

    for (uint32_t br = 0; br < n_br; ++br) {
        const uint32_t br_glob = br_base + br;
        const uint32_t r_glob0 = br_glob * 128u;
        const uint32_t r_valid = (r_glob0 < orig_R) ? std::min(128u, orig_R - r_glob0) : 0u;
        const uint32_t r2 = (uint32_t)spec.rowblk_rates[br_glob];
        const uint64_t rb_w_base = word_off + spec.rowblk_word_offs[br_glob];
        const uint64_t blk_words_stride = 256ull * (uint64_t)r2;

        // Decode & unrotate all n_bc blocks in this row-block once
        for (uint32_t bc = 0; bc < n_bc; ++bc) {
            decode_block_unrotated_f64(
                &all_words[rb_w_base + (uint64_t)bc * blk_words_stride],
                r2, pwv5.lut_fp16, U_blk
            );
            for (uint32_t rr = 0; rr < 128u; ++rr) {
                double* vrow = &V[(size_t)rr * C + bc * 128u];
                for (uint32_t cc = 0; cc < 128u; ++cc) {
                    double su_c = has_su ? (double)su_f32[bc * 128u + cc] : 1.0;
                    vrow[cc] = U_blk[(size_t)rr * 128u + cc] * su_c;
                }
            }
        }

        // Snapshot initial sv magnitudes for [0.25, 4.0] ratio clamping
        double sv_init[128];
        double sv_cur[128];
        for (uint32_t rr = 0; rr < 128u; ++rr) {
            double v = has_sv ? (double)sv_f32[r_glob0 + rr] : 1.0;
            sv_init[rr] = v;
            sv_cur[rr] = v;
        }
        std::vector<double> s_cur(n_bc);
        for (uint32_t bc = 0; bc < n_bc; ++bc) {
            s_cur[bc] = (double)tfq5::f16_bits_to_f32(all_scales[sc_off + (size_t)br_glob * n_bc + bc]);
        }

        const float* W_rb = W_orig_chunk + (size_t)(br * 128u) * C;
        auto rebuild_what = [&]() {
            for (uint32_t rr = 0; rr < 128u; ++rr) {
                double svr = sv_cur[rr];
                for (uint32_t bc = 0; bc < n_bc; ++bc) {
                    double sc = s_cur[bc] * svr;
                    const double* vrow = &V[(size_t)rr * C + bc * 128u];
                    double* whrow = &W_hat[(size_t)rr * C + bc * 128u];
                    for (uint32_t cc = 0; cc < 128u; ++cc) whrow[cc] = sc * vrow[cc];
                }
            }
        };
        rebuild_what();

        // Record pre-polish errors
        for (uint32_t rr = 0; rr < 128u; ++rr) {
            const float* wrow = W_rb + (size_t)rr * C;
            const double* whrow = &W_hat[(size_t)rr * C];
            for (uint32_t c = 0; c < C; ++c) {
                double wv = (double)wrow[c];
                double d = wv - whrow[c];
                stats_acc.sig_frob += wv * wv;
                stats_acc.err_frob_before += d * d;
            }
        }

        if (use_h) {
            // Compute WH = W_rb @ H_raw and QH = W_hat @ H_raw once
            for (uint32_t rr = 0; rr < 128u; ++rr) {
                const float* wrow = W_rb + (size_t)rr * C;
                const double* whrow = &W_hat[(size_t)rr * C];
                double* out_wh = &WH[(size_t)rr * C];
                double* out_qh = &QH[(size_t)rr * C];
                std::fill(out_wh, out_wh + C, 0.0);
                std::fill(out_qh, out_qh + C, 0.0);
                for (uint32_t k = 0; k < C; ++k) {
                    double wk = (double)wrow[k];
                    double qk = whrow[k];
                    const double* hk = &H_raw[(size_t)k * C];
                    for (uint32_t c = 0; c < C; ++c) {
                        out_wh[c] += wk * hk[c];
                        out_qh[c] += qk * hk[c];
                    }
                }
            }
            for (uint32_t rr = 0; rr < 128u; ++rr) {
                const float* wrow = W_rb + (size_t)rr * C;
                const double* whrow = &W_hat[(size_t)rr * C];
                const double* r_wh = &WH[(size_t)rr * C];
                const double* r_qh = &QH[(size_t)rr * C];
                for (uint32_t c = 0; c < C; ++c) {
                    stats_acc.err_h_before += ((double)wrow[c] - whrow[c]) * (r_wh[c] - r_qh[c]);
                }
            }
        }

        // 2 alternating coordinate-descent sweeps: Step A (S_blk) + Step B (sv)
        const int n_iters = has_sv ? 2 : 1;
        for (int iter = 0; iter < n_iters; ++iter) {
            // ---- Step A: Refit each 128x128 scale S_blk[br, bc] ----
            for (uint32_t bc = 0; bc < n_bc; ++bc) {
                const uint32_t c0 = bc * 128u;
                double s_old = s_cur[bc];
                double num_delta = 0.0, den = 0.0;
                if (!use_h) {
                    double num = 0.0;
                    for (uint32_t rr = 0; rr < 128u; ++rr) {
                        double svr = sv_cur[rr];
                        const float* wrow = W_rb + (size_t)rr * C + c0;
                        const double* vrow = &V[(size_t)rr * C + c0];
                        for (uint32_t cc = 0; cc < 128u; ++cc) {
                            double a = svr * vrow[cc];
                            num += (double)wrow[cc] * a;
                            den += a * a;
                        }
                    }
                    num_delta = num - s_old * den;
                } else {
                    for (uint32_t rr = 0; rr < 128u; ++rr) {
                        double svr = sv_cur[rr];
                        const double* vrow = &V[(size_t)rr * C + c0];
                        double* arow = &A_bc[(size_t)rr * 128u];
                        for (uint32_t cc = 0; cc < 128u; ++cc) arow[cc] = svr * vrow[cc];
                    }
                    for (uint32_t rr = 0; rr < 128u; ++rr) {
                        const double* arow = &A_bc[(size_t)rr * 128u];
                        const double* r_wh = &WH[(size_t)rr * C + c0];
                        const double* r_qh = &QH[(size_t)rr * C + c0];
                        for (uint32_t cc = 0; cc < 128u; ++cc) {
                            num_delta += (r_wh[cc] - r_qh[cc]) * arow[cc];
                            double ah = 0.0;
                            const double* hrow = &H_raw[(size_t)(c0 + cc) * C + c0];
                            for (uint32_t kk = 0; kk < 128u; ++kk) ah += arow[kk] * hrow[kk];
                            den += arow[cc] * ah;
                        }
                    }
                }

                if (den > 1e-18 && std::isfinite(num_delta)) {
                    double s_opt = s_old + num_delta / den;
                    if (std::isfinite(s_opt) && s_opt > 0.0) {
                        uint16_t cand_u16 = tfq5::f32_to_f16_bits((float)std::min(s_opt, 65504.0));
                        double s_cand = (double)tfq5::f16_bits_to_f32(cand_u16);
                        double ds = s_cand - s_old;
                        // Exact quadratic monotonicity guard: dL = -2*ds*num_delta + ds^2*den < 0
                        if (ds != 0.0 && (-2.0 * ds * num_delta + ds * ds * den) < 0.0) {
                            all_scales[sc_off + (size_t)br_glob * n_bc + bc] = cand_u16;
                            s_cur[bc] = s_cand;
                            for (uint32_t rr = 0; rr < 128u; ++rr) {
                                double ds_sv = ds * sv_cur[rr];
                                const double* vrow = &V[(size_t)rr * C + c0];
                                double* whrow = &W_hat[(size_t)rr * C + c0];
                                for (uint32_t cc = 0; cc < 128u; ++cc) whrow[cc] += ds_sv * vrow[cc];
                            }
                            if (use_h) {
                                for (uint32_t rr = 0; rr < 128u; ++rr) {
                                    const double* arow = &A_bc[(size_t)rr * 128u];
                                    double* r_qh = &QH[(size_t)rr * C];
                                    for (uint32_t cc = 0; cc < 128u; ++cc) {
                                        double dsa = ds * arow[cc];
                                        const double* hk = &H_raw[(size_t)(c0 + cc) * C];
                                        for (uint32_t k = 0; k < C; ++k) r_qh[k] += dsa * hk[k];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ---- Step B: Refit each row scale sv[r] when FLAG_HAS_SV ----
            if (has_sv) {
                for (uint32_t rr = 0; rr < r_valid; ++rr) {
                    double sv_o = sv_cur[rr];
                    if (std::abs(sv_o) < 1e-12) continue;
                    double inv_sv = 1.0 / sv_o;
                    const float* wrow = W_rb + (size_t)rr * C;
                    double* whrow = &W_hat[(size_t)rr * C];
                    double num = 0.0, den = 0.0;
                    if (!use_h) {
                        for (uint32_t c = 0; c < C; ++c) {
                            double q = whrow[c] * inv_sv;
                            num += (double)wrow[c] * q;
                            den += q * q;
                        }
                    } else {
                        const double* r_qh = &QH[(size_t)rr * C];
                        for (uint32_t c = 0; c < C; ++c) {
                            double q = whrow[c] * inv_sv;
                            double qh = r_qh[c] * inv_sv;
                            num += (double)wrow[c] * qh;
                            den += q * qh;
                        }
                    }
                    if (den <= 1e-18 || !std::isfinite(num)) continue;
                    double sv_opt = num / den;
                    double sgn = (sv_init[rr] < 0.0) ? -1.0 : 1.0;
                    double init_mag = std::abs(sv_init[rr]);
                    double opt_mag = sv_opt * sgn;
                    if (!(opt_mag > 0.0) || !std::isfinite(opt_mag)) continue;

                    // Clamp step ratio to [0.25, 4.0] around initial sv (exact [0.25, 4.0] when |sv_init|==1)
                    double ratio = std::min(4.0, std::max(0.25, opt_mag / std::max(init_mag, 1e-12)));
                    double new_mag = std::min(16.0, std::max(0.125, init_mag * ratio));
                    uint16_t cand_u16 = tfq5::f32_to_f16_bits((float)(sgn * new_mag));
                    double sv_cand = (double)tfq5::f16_bits_to_f32(cand_u16);
                    if (sv_cand == sv_o || std::abs(sv_cand) < 1e-12) continue;

                    double q_old = -2.0 * sv_o * num + sv_o * sv_o * den;
                    double q_new = -2.0 * sv_cand * num + sv_cand * sv_cand * den;
                    if (q_new < q_old) {
                        double mult = sv_cand / sv_o;
                        sv_cur[rr] = sv_cand;
                        sv_f16[r_glob0 + rr] = cand_u16;
                        sv_f32[r_glob0 + rr] = (float)sv_cand;
                        for (uint32_t c = 0; c < C; ++c) whrow[c] *= mult;
                        if (use_h) {
                            double* r_qh = &QH[(size_t)rr * C];
                            for (uint32_t c = 0; c < C; ++c) r_qh[c] *= mult;
                        }
                    }
                }
            }
        }

        // Record post-polish errors
        for (uint32_t rr = 0; rr < 128u; ++rr) {
            const float* wrow = W_rb + (size_t)rr * C;
            const double* whrow = &W_hat[(size_t)rr * C];
            for (uint32_t c = 0; c < C; ++c) {
                double d = (double)wrow[c] - whrow[c];
                stats_acc.err_frob_after += d * d;
            }
            if (use_h) {
                const double* r_wh = &WH[(size_t)rr * C];
                const double* r_qh = &QH[(size_t)rr * C];
                for (uint32_t c = 0; c < C; ++c) {
                    stats_acc.err_h_after += ((double)wrow[c] - whrow[c]) * (r_wh[c] - r_qh[c]);
                }
            }
        }
    }
}

} // namespace tfq5_conv
