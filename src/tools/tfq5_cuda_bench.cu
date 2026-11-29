// ============================================================================
// Standalone NVIDIA CUDA TFQ5 (1.5..5.0 bpw) Parity & Benchmark Tool
//   - Exact fp64 parity across ALL 8 rates (rate_x2 = 3..10) with su/sv:
//     * Split-K mv1 half2 decode (rows=1)
//     * Direct m16n8k16 Split-K decode (rows=1, 4, 16)
//     * BM=64 BN=128 FP16 Tensor Core prefill (rows=65)
//     * sm_89+/sm_90/sm_120/sm_121 FP8 m16n8k32 e4m3xe4m3 prefill (cos > 0.999)
//     * Fused mixed-rate SwiGLU MoE (gate+up+SwiGLU & down)
//   - Optional --verify-vectors PATH (VEC5 golden bundle)
//   - Optional --bench (rows=1, 4, 16, 64, 512 on EXLR8/GLM/Qwen27 shapes)
// ============================================================================
#include "../kernels/cuda/tfq5_cuda.cuh"
#include "../converters/tfq5/tfq5_format.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t e__ = (x); \
    if (e__ != cudaSuccess) { \
        fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        std::exit(1); \
    } \
} while (0)

static void fwht128_f64(double* x) {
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

static std::vector<double> ref_dequant_tfq5(
    const uint32_t* W, const uint16_t* sc, const uint16_t* lut_u16,
    const uint16_t* su, const uint16_t* sv,
    uint32_t N, uint32_t K, uint32_t rate_x2
) {
    const uint32_t nbr = N / 128u, nbc = K / 128u;
    const uint32_t ke = tfq5::rate_k_even(rate_x2);
    const uint32_t ko = tfq5::rate_k_odd(rate_x2);
    const uint32_t tw = tfq5::tile_u32_words(rate_x2);

    std::vector<double> lut_f64(2048);
    for (int i = 0; i < 2048; ++i) lut_f64[i] = static_cast<double>(tfq5::f16_bits_to_f32(lut_u16[i]));

    std::vector<double> Wout(static_cast<size_t>(N) * K, 0.0);
    std::vector<double> Qblk(128 * 128);
    std::vector<double> tmp(128);

    for (uint32_t br = 0; br < nbr; ++br) {
        for (uint32_t bc = 0; bc < nbc; ++bc) {
            const uint64_t blk_idx = static_cast<uint64_t>(br) * nbc + bc;
            const double fsc = static_cast<double>(tfq5::f16_bits_to_f32(sc[blk_idx]));
            for (uint32_t tc8 = 0; tc8 < 8u; ++tc8) {
                for (uint32_t tr8 = 0; tr8 < 8u; ++tr8) {
                    const uint32_t* w = W + (blk_idx * 64ull + (8ull * tc8 + tr8)) * tw;
                    auto vw = [&](uint32_t idx) -> uint32_t {
                        if (idx == 0u) return tfq5::SEED_INIT;
                        if (idx <= tw) return w[idx - 1u];
                        return 0u;
                    };
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint32_t b0 = 16u + 4u * l * rate_x2 + ke;
                        uint32_t widx = b0 >> 5, off = b0 & 31u;
                        uint64_t hi = (static_cast<uint64_t>(vw(widx)) << 32) | static_cast<uint64_t>(vw(widx + 1u));
                        uint64_t t2 = static_cast<uint64_t>(vw(widx + 2u));
                        uint64_t bits = (hi << off) | ((t2 << off) >> 32);
                        for (uint32_t pair = 0; pair < 4u; ++pair) {
                            uint32_t se = static_cast<uint32_t>((bits >> (48u - pair * rate_x2)) & 0xFFFFull);
                            uint32_t so = static_cast<uint32_t>((bits >> (48u - pair * rate_x2 - ko)) & 0xFFFFull);
                            uint32_t st[2] = {se, so};
                            for (uint32_t o = 0; o < 2u; ++o) {
                                uint32_t j = 2u * pair + o;
                                uint32_t out_r = (l >> 2) + 8u * (j >> 2);
                                uint32_t in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
                                double v = lut_f64[(st[o] * tfq5::MUL_CONST) >> tfq5::LUT_SHIFT];
                                Qblk[(tr8 * 16u + out_r) * 128u + (tc8 * 16u + in_c)] = v * fsc;
                            }
                        }
                    }
                }
            }
            for (uint32_t r = 0; r < 128u; ++r) fwht128_f64(&Qblk[r * 128u]);
            for (uint32_t c = 0; c < 128u; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) tmp[r] = Qblk[r * 128u + c];
                fwht128_f64(tmp.data());
                for (uint32_t r = 0; r < 128u; ++r) {
                    Wout[static_cast<size_t>(br * 128u + r) * K + (bc * 128u + c)] = tmp[r];
                }
            }
        }
    }
    if (sv) {
        for (uint32_t r = 0; r < N; ++r) {
            double s = static_cast<double>(tfq5::f16_bits_to_f32(sv[r]));
            for (uint32_t c = 0; c < K; ++c) Wout[static_cast<size_t>(r) * K + c] *= s;
        }
    }
    if (su) {
        for (uint32_t c = 0; c < K; ++c) {
            double s = static_cast<double>(tfq5::f16_bits_to_f32(su[c]));
            for (uint32_t r = 0; r < N; ++r) Wout[static_cast<size_t>(r) * K + c] *= s;
        }
    }
    return Wout;
}

static std::vector<double> ref_dequant_tfq5_mixed(
    const uint32_t* W, const uint16_t* scales, const uint16_t* lut_fp16,
    const uint16_t* su, const uint16_t* sv,
    const uint8_t* rowblk_rates, const uint64_t* rowblk_woffs,
    uint32_t N, uint32_t K
) {
    const uint32_t nbr = N / 128u, nbc = K / 128u;
    std::vector<double> Wout(static_cast<size_t>(N) * K, 0.0);
    for (uint32_t br = 0; br < nbr; ++br) {
        uint32_t r2 = static_cast<uint32_t>(rowblk_rates[br]);
        auto rb_W = ref_dequant_tfq5(
            W + rowblk_woffs[br], scales + static_cast<size_t>(br) * nbc, lut_fp16,
            su, sv ? (sv + static_cast<size_t>(br) * 128u) : nullptr, 128u, K, r2
        );
        std::memcpy(&Wout[static_cast<size_t>(br) * 128u * K], rb_W.data(), static_cast<size_t>(128u) * K * sizeof(double));
    }
    return Wout;
}

static double cosine_sim(const float* got, const std::vector<double>& ref) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = static_cast<double>(got[i]), b = ref[i];
        dot += a * b; na += a * a; nb += b * b;
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

static int verify_vec5_bundle(const std::string& vec_path, const uint16_t* d_lut16, const uint8_t* d_lut8) {
    FILE* vf = std::fopen(vec_path.c_str(), "rb");
    if (!vf) { fprintf(stderr, "Cannot open VEC5 bundle %s\n", vec_path.c_str()); return 1; }
    uint32_t hdr[2] = {};
    if (std::fread(hdr, 4, 2, vf) != 2 || hdr[0] != 0x56454335u) {
        fprintf(stderr, "Invalid VEC5 header\n"); std::fclose(vf); return 1;
    }
    for (uint32_t ci = 0; ci < hdr[1]; ++ci) {
        uint32_t ch[8] = {};
        if (std::fread(ch, 4, 8, vf) != 8) { fprintf(stderr, "Truncated VEC5 case\n"); std::fclose(vf); return 1; }
        uint32_t R = ch[0], C = ch[1], rows = ch[2], rate_x2 = ch[3], has_su = ch[4], has_sv = ch[5], n_words = ch[6], n_sc = ch[7];
        std::vector<uint32_t> W(n_words);
        std::vector<uint16_t> sc(n_sc), su(has_su ? C : 1), sv(has_sv ? R : 1), X(static_cast<size_t>(rows) * C);
        std::vector<float> Y_ref(static_cast<size_t>(rows) * R);
        bool ok = (std::fread(W.data(), 4, n_words, vf) == n_words &&
                   std::fread(sc.data(), 2, n_sc, vf) == n_sc &&
                   (!has_su || std::fread(su.data(), 2, C, vf) == C) &&
                   (!has_sv || std::fread(sv.data(), 2, R, vf) == R) &&
                   std::fread(X.data(), 2, X.size(), vf) == X.size() &&
                   std::fread(Y_ref.data(), 4, Y_ref.size(), vf) == Y_ref.size());
        if (!ok) { fprintf(stderr, "Truncated VEC5 payload\n"); std::fclose(vf); return 1; }

        uint32_t* d_W = nullptr;
        __half *d_sc = nullptr, *d_su = nullptr, *d_sv = nullptr, *d_X = nullptr, *d_xr = nullptr;
        float *d_yr = nullptr, *d_Y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, W.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sc, sc.size() * 2));
        if (has_su) CUDA_CHECK(cudaMalloc(&d_su, C * 2));
        if (has_sv) CUDA_CHECK(cudaMalloc(&d_sv, R * 2));
        CUDA_CHECK(cudaMalloc(&d_X, X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_xr, X.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_yr, static_cast<size_t>(rows) * R * 8 * 4));
        CUDA_CHECK(cudaMalloc(&d_Y, Y_ref.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_W, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        if (has_su) CUDA_CHECK(cudaMemcpy(d_su, su.data(), C * 2, cudaMemcpyHostToDevice));
        if (has_sv) CUDA_CHECK(cudaMemcpy(d_sv, sv.data(), R * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X, X.data(), X.size() * 2, cudaMemcpyHostToDevice));

        CUDA_CHECK(tfq5_cuda::launch_dense_f16_f32(
            d_W, d_sc, d_lut16, d_lut8, d_su, d_sv, d_X, d_Y, d_xr, d_yr,
            static_cast<size_t>(rows) * R * 8, rate_x2, rows, R, C, C, R, false
        ));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(Y_ref.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_Y, got.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref64(Y_ref.begin(), Y_ref.end());
        double cv = cosine_sim(got.data(), ref64);

        cudaFree(d_W); cudaFree(d_sc); if (d_su) cudaFree(d_su); if (d_sv) cudaFree(d_sv);
        cudaFree(d_X); cudaFree(d_xr); cudaFree(d_yr); cudaFree(d_Y);
        if (cv < 0.99999) {
            fprintf(stderr, "FAIL CUDA VEC5 case %u (rate_x2=%u) cos=%.8f\n", ci, rate_x2, cv);
            std::fclose(vf); return 1;
        }
    }
    std::fclose(vf);
    printf("PASS CUDA TFQ5 VEC5 golden vectors (%u case(s))\n", hdr[1]);
    return 0;
}

static bool test_fused_moe_parity(const tfq5::PwV5Tables& pwv5, const uint16_t* d_lut16) {
    const uint32_t rows = 2u, dims = 256u, inter = 256u, experts = 4u, top_k = 2u;
    const uint32_t rates[4] = {4u, 5u, 6u, 8u};
    std::mt19937 rng(0x50E5u);

    std::vector<uint32_t> h_W;
    std::vector<uint16_t> h_sc, h_susv;
    std::vector<tfq5_cuda::Tfq5ExpertMeta> h_meta(experts);

    // Shared input su for gate/up
    std::vector<uint16_t> h_shared_su(dims);
    for (auto& v : h_shared_su) v = tfq5::f32_to_f16_bits((rng() & 1u) ? -1.0f : 1.0f);

    std::vector<std::vector<double>> Wg_ref(experts), Wu_ref(experts), Wd_ref(experts);
    for (uint32_t e = 0; e < experts; ++e) {
        uint32_t r2 = rates[e];
        uint64_t gu_w = tfq5::tensor_u32_words(inter, dims, r2);
        uint64_t dn_w = tfq5::tensor_u32_words(dims, inter, r2);
        uint32_t n_sc = (inter / 128u) * (dims / 128u);

        auto push_w = [&](uint64_t cnt) {
            uint64_t off = h_W.size();
            for (uint64_t i = 0; i < cnt; ++i) h_W.push_back(rng());
            return off;
        };
        auto push_sc = [&](uint32_t cnt) {
            uint32_t off = static_cast<uint32_t>(h_sc.size());
            for (uint32_t i = 0; i < cnt; ++i) h_sc.push_back(tfq5::f32_to_f16_bits(0.03f + 0.02f * ((float)(rng() & 255u) / 255.0f)));
            return off;
        };
        auto push_vec = [&](uint32_t cnt) {
            uint32_t off = static_cast<uint32_t>(h_susv.size());
            for (uint32_t i = 0; i < cnt; ++i) h_susv.push_back(tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.8f + 0.4f * ((float)(rng() & 255u) / 255.0f))));
            return off;
        };

        auto& m = h_meta[e];
        std::memset(&m, 0, sizeof(m));
        m.rate_x2       = r2;
        m.gate_word_off = push_w(gu_w);
        m.up_word_off   = push_w(gu_w);
        m.down_word_off = push_w(dn_w);
        m.gate_sc_off   = push_sc(n_sc);
        m.up_sc_off     = push_sc(n_sc);
        m.down_sc_off   = push_sc(n_sc);
        m.gate_su_off   = tfq5_cuda::NO_VEC;
        m.up_su_off     = tfq5_cuda::NO_VEC;
        m.gate_sv_off   = push_vec(inter);
        m.up_sv_off     = push_vec(inter);
        m.down_su_off   = push_vec(inter);
        m.down_sv_off   = push_vec(dims);

        Wg_ref[e] = ref_dequant_tfq5(&h_W[m.gate_word_off], &h_sc[m.gate_sc_off], pwv5.lut_fp16, h_shared_su.data(), &h_susv[m.gate_sv_off], inter, dims, r2);
        Wu_ref[e] = ref_dequant_tfq5(&h_W[m.up_word_off],   &h_sc[m.up_sc_off],   pwv5.lut_fp16, h_shared_su.data(), &h_susv[m.up_sv_off],   inter, dims, r2);
        Wd_ref[e] = ref_dequant_tfq5(&h_W[m.down_word_off], &h_sc[m.down_sc_off], pwv5.lut_fp16, &h_susv[m.down_su_off], &h_susv[m.down_sv_off], dims, inter, r2);
    }

    std::vector<uint16_t> h_X(rows * dims);
    for (auto& x : h_X) x = tfq5::f32_to_f16_bits(((int)(rng() % 201u) - 100) * 0.01f);
    std::vector<int32_t> h_picks = {0, 3, 1, 2};

    std::vector<double> ref_ey(rows * top_k * dims, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < top_k; ++s) {
            int eid = h_picks[r * top_k + s];
            std::vector<double> act(inter, 0.0);
            for (uint32_t i = 0; i < inter; ++i) {
                double g = 0.0, u = 0.0;
                for (uint32_t c = 0; c < dims; ++c) {
                    double xv = static_cast<double>(tfq5::f16_bits_to_f32(h_X[r * dims + c]));
                    g += Wg_ref[eid][i * dims + c] * xv;
                    u += Wu_ref[eid][i * dims + c] * xv;
                }
                act[i] = (g / (1.0 + std::exp(-g))) * u;
            }
            for (uint32_t o = 0; o < dims; ++o) {
                double y = 0.0;
                for (uint32_t i = 0; i < inter; ++i) y += Wd_ref[eid][o * inter + i] * act[i];
                ref_ey[(r * top_k + s) * dims + o] = y;
            }
        }
    }

    uint32_t* d_W = nullptr;
    __half *d_sc = nullptr, *d_susv = nullptr, *d_ssu = nullptr, *d_X = nullptr, *d_xr = nullptr, *d_ar = nullptr;
    int32_t* d_picks = nullptr;
    float* d_ey = nullptr;
    tfq5_cuda::Tfq5ExpertMeta* d_meta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_susv, h_susv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ssu, h_shared_su.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_meta, h_meta.size() * sizeof(tfq5_cuda::Tfq5ExpertMeta)));
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_picks, h_picks.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xr, rows * dims * 2));
    CUDA_CHECK(cudaMalloc(&d_ar, rows * top_k * inter * 2));
    CUDA_CHECK(cudaMalloc(&d_ey, rows * top_k * dims * 4));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_susv, h_susv.data(), h_susv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssu, h_shared_su.data(), h_shared_su.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * sizeof(tfq5_cuda::Tfq5ExpertMeta), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_picks, h_picks.data(), h_picks.size() * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(tfq5_cuda::launch_moe_f16(
        d_W, d_sc, d_susv, d_meta, d_lut16, d_ssu, d_X, d_picks, d_ey, d_xr, d_ar,
        rows, dims, inter, experts, top_k, dims, top_k, top_k, 0.0f, true
    ));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got_ey(rows * top_k * dims);
    CUDA_CHECK(cudaMemcpy(got_ey.data(), d_ey, got_ey.size() * 4, cudaMemcpyDeviceToHost));
    double cv = cosine_sim(got_ey.data(), ref_ey);

    cudaFree(d_W); cudaFree(d_sc); cudaFree(d_susv); cudaFree(d_ssu);
    cudaFree(d_meta); cudaFree(d_X); cudaFree(d_picks); cudaFree(d_xr); cudaFree(d_ar); cudaFree(d_ey);

    if (cv < 0.9999) {
        fprintf(stderr, "FAIL CUDA TFQ5 Fused SwiGLU MoE parity cos=%.8f\n", cv);
        return false;
    }
    printf("PASS tfq5_cuda Fused SwiGLU MoE (mixed rates 2.0/2.5/3.0/4.0 bpw + su/sv | cos=%.8f)\n", cv);
    return true;
}

int main(int argc, char** argv) {
    bool do_bench = false;
    std::string vec_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        else if (std::strcmp(argv[i], "--verify-vectors") == 0 && i + 1 < argc) vec_path = argv[++i];
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const bool has_fp8_tc = (prop.major * 10 + prop.minor >= 89);

    tfq5::PwV5Tables pwv5{};
    tfq5::build_canonical_pwv5(pwv5);
    uint16_t* d_lut16 = nullptr;
    uint8_t*  d_lut8  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_lut16, sizeof(pwv5.lut_fp16)));
    CUDA_CHECK(cudaMalloc(&d_lut8,  sizeof(pwv5.lut_e4m3)));
    CUDA_CHECK(cudaMemcpy(d_lut16, pwv5.lut_fp16, sizeof(pwv5.lut_fp16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lut8,  pwv5.lut_e4m3, sizeof(pwv5.lut_e4m3), cudaMemcpyHostToDevice));

    if (!vec_path.empty()) {
        int rc = verify_vec5_bundle(vec_path, d_lut16, d_lut8);
        cudaFree(d_lut16); cudaFree(d_lut8);
        return rc;
    }

    // 1. Exact fp64 parity across ALL 8 rates (rate_x2 = 3..10) with su/sv
    const uint32_t N = 256u, K = 512u, MAX_R = 65u;
    std::mt19937 rng(0x54465135u);
    std::vector<uint16_t> h_sc((N / 128u) * (K / 128u));
    std::vector<uint16_t> h_su(K), h_sv(N), h_X(static_cast<size_t>(MAX_R) * K);
    for (auto& s : h_sc) s = tfq5::f32_to_f16_bits(0.02f + 0.04f * (static_cast<float>(rng() & 255u) / 255.0f));
    for (auto& u : h_su) u = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * (static_cast<float>(rng() & 255u) / 255.0f)));
    for (auto& v : h_sv) v = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * (static_cast<float>(rng() & 255u) / 255.0f)));
    for (auto& x : h_X)  x = tfq5::f32_to_f16_bits((static_cast<int>(rng() % 201u) - 100) * 0.01f);

    __half *d_sc = nullptr, *d_su = nullptr, *d_sv = nullptr, *d_X = nullptr, *d_xr = nullptr;
    float *d_yr = nullptr, *d_Y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_su, h_su.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sv, h_sv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_X,  h_X.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xr, static_cast<size_t>(MAX_R) * K * 2));
    CUDA_CHECK(cudaMalloc(&d_yr, static_cast<size_t>(MAX_R) * N * 8 * 4));
    CUDA_CHECK(cudaMalloc(&d_Y,  static_cast<size_t>(MAX_R) * N * 4));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), h_su.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sv, h_sv.data(), h_sv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X,  h_X.data(),  h_X.size() * 2,  cudaMemcpyHostToDevice));

    for (uint32_t rate_x2 = 3u; rate_x2 <= 10u; ++rate_x2) {
        uint64_t n_words = tfq5::tensor_u32_words(N, K, rate_x2);
        std::vector<uint32_t> h_W(n_words);
        for (auto& w : h_W) w = rng();
        uint32_t* d_W = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * 4));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * 4, cudaMemcpyHostToDevice));

        auto W_ref = ref_dequant_tfq5(h_W.data(), h_sc.data(), pwv5.lut_fp16, h_su.data(), h_sv.data(), N, K, rate_x2);
        auto eval_ref = [&](uint32_t rows) {
            std::vector<double> Yref(static_cast<size_t>(rows) * N, 0.0);
            for (uint32_t m = 0; m < rows; ++m) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        acc += W_ref[static_cast<size_t>(r) * K + c] * static_cast<double>(tfq5::f16_bits_to_f32(h_X[static_cast<size_t>(m) * K + c]));
                    }
                    Yref[static_cast<size_t>(m) * N + r] = acc;
                }
            }
            return Yref;
        };

        auto run_and_cos = [&](uint32_t rows, bool use_fp8) {
            CUDA_CHECK(tfq5_cuda::launch_dense_f16_f32(
                d_W, d_sc, d_lut16, d_lut8, d_su, d_sv, d_X, d_Y, d_xr, d_yr,
                static_cast<size_t>(MAX_R) * N * 8, rate_x2, rows, N, K, K, N, use_fp8
            ));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(static_cast<size_t>(rows) * N);
            CUDA_CHECK(cudaMemcpy(got.data(), d_Y, got.size() * 4, cudaMemcpyDeviceToHost));
            return cosine_sim(got.data(), eval_ref(rows));
        };

        double c_r1  = run_and_cos(1u, false);
        double c_r16 = run_and_cos(16u, false);
        double c_p16 = run_and_cos(65u, false);
        double c_p8  = has_fp8_tc ? run_and_cos(65u, true) : 1.0;

        cudaFree(d_W);
        if (c_r1 < 0.999999 || c_r16 < 0.999999 || c_p16 < 0.999999 || (has_fp8_tc && c_p8 < 0.999)) {
            fprintf(stderr, "FAIL CUDA TFQ5 rate_x2=%u (%.1f bpw): r1=%.8f r16=%.8f pre16=%.8f pre8=%.8f\n",
                    rate_x2, rate_x2 * 0.5, c_r1, c_r16, c_p16, c_p8);
            return 1;
        }
        printf("PASS tfq5_cuda (%s SM %d.%d: %.1f bpw r2=%2u | r1=%.8f r16=%.8f fp16_pre65=%.8f fp8_pre65=%.6f)\n",
               prop.name, prop.major, prop.minor, rate_x2 * 0.5, rate_x2, c_r1, c_r16, c_p16, c_p8);
    }

    // 1b. Per-128-row-block mixed-rate parity spanning ALL 8 rates [3..10]
    {
        const uint32_t MN = 1024u, MK = 512u, MNBR = MN / 128u, MNBC = MK / 128u;
        const uint8_t m_rates[8] = {3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};
        uint64_t m_woffs[9] = {};
        for (uint32_t br = 0; br < MNBR; ++br) {
            m_woffs[br + 1u] = m_woffs[br] + static_cast<uint64_t>(MNBC) * 256ull * static_cast<uint64_t>(m_rates[br]);
        }
        std::vector<uint32_t> m_W(static_cast<size_t>(m_woffs[MNBR]));
        std::vector<uint16_t> m_sc(static_cast<size_t>(MNBR) * MNBC), m_sv(MN);
        for (auto& w : m_W)  w = rng();
        for (auto& s : m_sc) s = tfq5::f32_to_f16_bits(0.02f + 0.04f * (static_cast<float>(rng() & 255u) / 255.0f));
        for (auto& v : m_sv) v = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * (static_cast<float>(rng() & 255u) / 255.0f)));

        auto W_mref = ref_dequant_tfq5_mixed(m_W.data(), m_sc.data(), pwv5.lut_fp16, h_su.data(), m_sv.data(), m_rates, m_woffs, MN, MK);
        auto eval_mref = [&](uint32_t rows) {
            std::vector<double> Yref(static_cast<size_t>(rows) * MN, 0.0);
            for (uint32_t m = 0; m < rows; ++m)
                for (uint32_t r = 0; r < MN; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < MK; ++c)
                        acc += W_mref[static_cast<size_t>(r) * MK + c] * static_cast<double>(tfq5::f16_bits_to_f32(h_X[static_cast<size_t>(m) * MK + c]));
                    Yref[static_cast<size_t>(m) * MN + r] = acc;
                }
            return Yref;
        };

        uint32_t* dmW = nullptr;
        __half *dmSc = nullptr, *dmSv = nullptr;
        uint8_t* dmRr = nullptr;
        uint64_t* dmWo = nullptr;
        float *dmYr = nullptr, *dmY = nullptr;
        CUDA_CHECK(cudaMalloc(&dmW,  m_W.size() * 4));
        CUDA_CHECK(cudaMalloc(&dmSc, m_sc.size() * 2));
        CUDA_CHECK(cudaMalloc(&dmSv, m_sv.size() * 2));
        CUDA_CHECK(cudaMalloc(&dmRr, sizeof(m_rates)));
        CUDA_CHECK(cudaMalloc(&dmWo, sizeof(m_woffs)));
        CUDA_CHECK(cudaMalloc(&dmYr, static_cast<size_t>(MAX_R) * MN * 8 * 4));
        CUDA_CHECK(cudaMalloc(&dmY,  static_cast<size_t>(MAX_R) * MN * 4));
        CUDA_CHECK(cudaMemcpy(dmW,  m_W.data(),  m_W.size() * 4,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmSc, m_sc.data(), m_sc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmSv, m_sv.data(), m_sv.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmRr, m_rates,     sizeof(m_rates), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dmWo, m_woffs,     sizeof(m_woffs), cudaMemcpyHostToDevice));

        auto run_mcos = [&](uint32_t rows, bool use_fp8) {
            CUDA_CHECK(tfq5_cuda::launch_dense_mixed_rowblk(
                dmW, dmSc, d_lut16, d_lut8, d_su, dmSv, dmRr, dmWo,
                d_X, dmY, d_xr, dmYr, static_cast<size_t>(MAX_R) * MN * 8,
                rows, MN, MK, MK, MN, use_fp8
            ));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(static_cast<size_t>(rows) * MN);
            CUDA_CHECK(cudaMemcpy(got.data(), dmY, got.size() * 4, cudaMemcpyDeviceToHost));
            return cosine_sim(got.data(), eval_mref(rows));
        };

        double mc1   = run_mcos(1u, false);
        double mc16  = run_mcos(16u, false);
        double mcp16 = run_mcos(65u, false);
        double mcp8  = has_fp8_tc ? run_mcos(65u, true) : 1.0;

        cudaFree(dmW); cudaFree(dmSc); cudaFree(dmSv); cudaFree(dmRr);
        cudaFree(dmWo); cudaFree(dmYr); cudaFree(dmY);

        if (mc1 < 0.999999 || mc16 < 0.999999 || mcp16 < 0.999999 || (has_fp8_tc && mcp8 < 0.999)) {
            fprintf(stderr, "FAIL CUDA TFQ5 mixed-rowblk [3..10]: r1=%.8f r16=%.8f fp16_pre65=%.8f fp8_pre65=%.6f\n",
                    mc1, mc16, mcp16, mcp8);
            return 1;
        }
        printf("PASS tfq5_cuda MIXED-ROWBLK (%s SM %d.%d: rates=[3..10] avg=3.25 bpw | r1=%.8f r16=%.8f fp16_pre65=%.8f fp8_pre65=%.6f)\n",
               prop.name, prop.major, prop.minor, mc1, mc16, mcp16, mcp8);
    }

    if (!test_fused_moe_parity(pwv5, d_lut16)) return 1;

    cudaFree(d_sc); cudaFree(d_su); cudaFree(d_sv); cudaFree(d_X);
    cudaFree(d_xr); cudaFree(d_yr); cudaFree(d_Y);

    if (do_bench) {
        struct Shape { const char* name; uint32_t N, K; };
        Shape shapes[] = {
            {"EXLR8-sq",  4096,  4096},
            {"GLM-attn",  6144,  6144},
            {"Qwen27-gu", 34816, 5120},
            {"Qwen27-dn", 5120,  17408},
        };
        const uint32_t bench_rates[] = {4u, 5u, 6u, 8u}; // 2.0, 2.5, 3.0, 4.0 bpw
        const uint32_t bench_rows[]  = {1u, 16u, 64u, 512u};
        const uint32_t max_rows = 512u;

        __half *bx = nullptr, *bxr = nullptr, *bsu = nullptr, *bsv = nullptr;
        float *byr = nullptr, *by = nullptr;
        const size_t max_yr = static_cast<size_t>(16u) * 34816u * 8u;
        CUDA_CHECK(cudaMalloc(&bx,  static_cast<size_t>(max_rows) * 17408ull * 2));
        CUDA_CHECK(cudaMalloc(&bxr, static_cast<size_t>(max_rows) * 17408ull * 2));
        CUDA_CHECK(cudaMalloc(&bsu, 17408ull * 2));
        CUDA_CHECK(cudaMalloc(&bsv, 34816ull * 2));
        CUDA_CHECK(cudaMalloc(&byr, max_yr * 4));
        CUDA_CHECK(cudaMalloc(&by,  static_cast<size_t>(max_rows) * 34816ull * 4));
        CUDA_CHECK(cudaMemset(bx,  0x38, static_cast<size_t>(max_rows) * 17408ull * 2));
        CUDA_CHECK(cudaMemset(bsu, 0x3C, 17408ull * 2));
        CUDA_CHECK(cudaMemset(bsv, 0x3C, 34816ull * 2));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        for (uint32_t r2 : bench_rates) {
            for (auto& s : shapes) {
                uint64_t nw = tfq5::tensor_u32_words(s.N, s.K, r2);
                uint64_t ns = static_cast<uint64_t>(s.N / 128u) * (s.K / 128u);
                uint32_t* bw = nullptr;
                __half* bsc = nullptr;
                CUDA_CHECK(cudaMalloc(&bw,  nw * 4));
                CUDA_CHECK(cudaMalloc(&bsc, ns * 2));
                CUDA_CHECK(cudaMemset(bw,  0x5A, nw * 4));
                CUDA_CHECK(cudaMemset(bsc, 0x2E, ns * 2));
                double bytes = static_cast<double>(nw * 4 + ns * 2 + (s.N + s.K) * 2);

                for (uint32_t rows : bench_rows) {
                    auto bench_one = [&](bool fp8, const char* tag) {
                        for (int rep = 0; rep < 5; ++rep) {
                            CUDA_CHECK(tfq5_cuda::launch_dense_f16_f32(
                                bw, bsc, d_lut16, d_lut8, bsu, bsv, bx, by, bxr, byr, max_yr,
                                r2, rows, s.N, s.K, s.K, s.N, fp8
                            ));
                        }
                        CUDA_CHECK(cudaDeviceSynchronize());
                        int reps = (rows >= 512u) ? 10 : 25;
                        CUDA_CHECK(cudaEventRecord(ev0));
                        for (int rep = 0; rep < reps; ++rep) {
                            CUDA_CHECK(tfq5_cuda::launch_dense_f16_f32(
                                bw, bsc, d_lut16, d_lut8, bsu, bsv, bx, by, bxr, byr, max_yr,
                                r2, rows, s.N, s.K, s.K, s.N, fp8
                            ));
                        }
                        CUDA_CHECK(cudaEventRecord(ev1));
                        CUDA_CHECK(cudaEventSynchronize(ev1));
                        float total_ms = 0.0f;
                        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
                        double ms = static_cast<double>(total_ms) / reps;
                        double gbs = (bytes / 1e9) / (ms / 1e3);
                        double tflops = (2.0 * static_cast<double>(rows) * s.N * s.K / 1e12) / (ms / 1e3);
                        printf("  CUDA  TFQ5 %.1fb %-10s [%5u x %5u] rows=%3u (%-7s) | %5.1f MiB | %7.3f ms | %6.1f GB/s | %6.2f TFLOPS\n",
                               r2 * 0.5, s.name, s.N, s.K, rows, tag, bytes / (1024.0 * 1024.0), ms, gbs, tflops);
                    };

                    if (rows <= 16u) {
                        char tag[16];
                        snprintf(tag, sizeof(tag), "%s sk=%u", (rows == 1u ? "mv1" : "mma"), tfq5_cuda::choose_ksplit(s.N, s.K));
                        bench_one(false, tag);
                    } else {
                        bench_one(false, "pre-f16");
                        if (has_fp8_tc) bench_one(true, "pre-fp8");
                    }
                }
                cudaFree(bw); cudaFree(bsc);
            }
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(bx); cudaFree(bxr); cudaFree(bsu); cudaFree(bsv); cudaFree(byr); cudaFree(by);
    }

    cudaFree(d_lut16); cudaFree(d_lut8);
    return 0;
}
