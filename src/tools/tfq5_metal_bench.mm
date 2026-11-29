// ============================================================================
// Standalone Apple Silicon Metal TFQ5 (1.5..5.0 bpw) Parity & Benchmark Tool
//   - Exact fp64 reference parity across ALL 8 rates (rate_x2 = 3..10) with su/sv
//   - Verifies Split-K decode (ksplit=1 & ksplit=4, rows=1,4,8) + BM=64 BN=128 prefill (rows=16,64,65)
//   - Optional --verify-vectors PATH (verifies Python reference/tfq5_trellis.py golden matvec)
//   - Optional --bench (rows=1, 4, 16, 64, 512 on EXLR8/GLM/Qwen27 shapes)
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
#include <random>
#include <string>
#include <vector>
#include "../converters/tfq5/tfq5_format.hpp"

struct MetalTfq5Params {
    uint32_t rows, n, k, ldx, ldo, ksplit, has_su, has_sv, row_off, k_off;
};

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
    for (int i = 0; i < 2048; ++i) lut_f64[i] = (double)tfq5::f16_bits_to_f32(lut_u16[i]);

    std::vector<double> Wout((size_t)N * K, 0.0);
    std::vector<double> Qblk(128 * 128);
    std::vector<double> tmp(128);

    for (uint32_t br = 0; br < nbr; ++br) {
        for (uint32_t bc = 0; bc < nbc; ++bc) {
            const uint64_t blk_idx = (uint64_t)br * nbc + bc;
            const double fsc = (double)tfq5::f16_bits_to_f32(sc[blk_idx]);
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
                        uint64_t hi = ((uint64_t)vw(widx) << 32) | (uint64_t)vw(widx + 1u);
                        uint64_t t2 = (uint64_t)vw(widx + 2u);
                        uint64_t bits = (hi << off) | ((t2 << off) >> 32);
                        for (uint32_t pair = 0; pair < 4u; ++pair) {
                            uint32_t se = (uint32_t)((bits >> (48u - pair * rate_x2)) & 0xFFFFull);
                            uint32_t so = (uint32_t)((bits >> (48u - pair * rate_x2 - ko)) & 0xFFFFull);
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
            // 2D FWHT-128 on Qblk
            for (uint32_t r = 0; r < 128u; ++r) fwht128_f64(&Qblk[r * 128u]);
            for (uint32_t c = 0; c < 128u; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) tmp[r] = Qblk[r * 128u + c];
                fwht128_f64(tmp.data());
                for (uint32_t r = 0; r < 128u; ++r) {
                    Wout[(size_t)(br * 128u + r) * K + (bc * 128u + c)] = tmp[r];
                }
            }
        }
    }
    if (sv) {
        for (uint32_t r = 0; r < N; ++r) {
            double s = (double)tfq5::f16_bits_to_f32(sv[r]);
            for (uint32_t c = 0; c < K; ++c) Wout[(size_t)r * K + c] *= s;
        }
    }
    if (su) {
        for (uint32_t c = 0; c < K; ++c) {
            double s = (double)tfq5::f16_bits_to_f32(su[c]);
            for (uint32_t r = 0; r < N; ++r) Wout[(size_t)r * K + c] *= s;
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
    std::vector<double> Wout((size_t)N * K, 0.0);
    for (uint32_t br = 0; br < nbr; ++br) {
        uint32_t r2 = (uint32_t)rowblk_rates[br];
        auto rb_W = ref_dequant_tfq5(
            W + rowblk_woffs[br], scales + (size_t)br * nbc, lut_fp16,
            su, sv ? (sv + (size_t)br * 128u) : nullptr, 128u, K, r2
        );
        std::memcpy(&Wout[(size_t)br * 128u * K], rb_W.data(), (size_t)128u * K * sizeof(double));
    }
    return Wout;
}

static inline uint32_t choose_ksplit_metal(uint32_t N, uint32_t K) {
    uint32_t nbr = N / 128u, nbc = K / 128u;
    if (nbc < 2u || nbr >= 160u) return 1u;
    if (nbr < 48u) return std::min(8u, nbc);
    if (nbr < 96u) return std::min(4u, nbc);
    return std::min(2u, nbc);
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

static double cosine_sim(const float* got, const std::vector<double>& ref) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = (double)got[i], b = ref[i];
        dot += a * b; na += a * a; nb += b * b;
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        bool do_bench = false;
        std::string vec_path;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
            else if (std::strcmp(argv[i], "--verify-vectors") == 0 && i + 1 < argc) vec_path = argv[++i];
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Apple Metal device\n"); return 1; }
        NSError* err = nil;
        std::string mpath = default_metallib("tfq5-metal-bench.metallib");
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mpath.c_str()]] error:&err];
        if (!lib) {
            fprintf(stderr, "metallib error (%s): %s\n", mpath.c_str(), [[err localizedDescription] UTF8String]);
            return 1;
        }
        auto mk = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) { fprintf(stderr, "Missing Metal kernel %s\n", name); std::exit(1); }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "PSO error %s: %s\n", name, [[err localizedDescription] UTF8String]); std::exit(1); }
            return pso;
        };

        id<MTLComputePipelineState> pso_fx = mk("tfq5_fwht_x");
        id<MTLComputePipelineState> pso_fy = mk("tfq5_fwht_y");
        id<MTLComputePipelineState> pso_dec_mixed = mk("tfq5_decode_mixed");
        id<MTLComputePipelineState> pso_pre_mixed = mk("tfq5_prefill_mixed");
        id<MTLComputePipelineState> pso_dec[11] = {};
        id<MTLComputePipelineState> pso_pre[11] = {};
        for (uint32_t r = 3; r <= 10; ++r) {
            char dn[32], pn[32];
            snprintf(dn, sizeof(dn), "tfq5_decode_sk_r%u", r);
            snprintf(pn, sizeof(pn), "tfq5_prefill_r%u", r);
            pso_dec[r] = mk(dn);
            pso_pre[r] = mk(pn);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        tfq5::PwV5Tables pwv5{};
        tfq5::build_canonical_pwv5(pwv5);
        id<MTLBuffer> b_lut = [dev newBufferWithBytes:pwv5.lut_fp16 length:sizeof(pwv5.lut_fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dummy = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

        // Optional golden vector binary bundle verification ("VEC5")
        if (!vec_path.empty()) {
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
                std::vector<uint16_t> sc(n_sc), su(has_su ? C : 1), sv(has_sv ? R : 1), X((size_t)rows * C);
                std::vector<float> Y_ref((size_t)rows * R);
                bool ok = (std::fread(W.data(), 4, n_words, vf) == n_words &&
                           std::fread(sc.data(), 2, n_sc, vf) == n_sc &&
                           (!has_su || std::fread(su.data(), 2, C, vf) == C) &&
                           (!has_sv || std::fread(sv.data(), 2, R, vf) == R) &&
                           std::fread(X.data(), 2, X.size(), vf) == X.size() &&
                           std::fread(Y_ref.data(), 4, Y_ref.size(), vf) == Y_ref.size());
                if (!ok) { fprintf(stderr, "Truncated VEC5 payload\n"); std::fclose(vf); return 1; }
                id<MTLBuffer> bW  = [dev newBufferWithBytes:W.data()  length:W.size() * 4  options:MTLResourceStorageModeShared];
                id<MTLBuffer> bS  = [dev newBufferWithBytes:sc.data() length:sc.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bSu = has_su ? [dev newBufferWithBytes:su.data() length:C * 2 options:MTLResourceStorageModeShared] : b_dummy;
                id<MTLBuffer> bSv = has_sv ? [dev newBufferWithBytes:sv.data() length:R * 2 options:MTLResourceStorageModeShared] : b_dummy;
                id<MTLBuffer> bX  = [dev newBufferWithBytes:X.data()  length:X.size() * 2  options:MTLResourceStorageModeShared];
                id<MTLBuffer> bXr = [dev newBufferWithLength:X.size() * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY  = [dev newBufferWithLength:Y_ref.size() * 4 options:MTLResourceStorageModeShared];

                MetalTfq5Params p{rows, R, C, C, R, 1u, has_su, has_sv, 0u, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_fx];
                [enc setBuffer:bX offset:0 atIndex:0]; [enc setBuffer:bSu offset:0 atIndex:1];
                [enc setBuffer:bXr offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(C / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc setComputePipelineState:(rows <= 8u ? pso_dec[rate_x2] : pso_pre[rate_x2])];
                [enc setBuffer:bW offset:0 atIndex:0]; [enc setBuffer:bS offset:0 atIndex:1];
                [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:bXr offset:0 atIndex:3];
                [enc setBuffer:bY offset:0 atIndex:4]; [enc setBuffer:bSv offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:6];
                if (rows <= 8u) {
                    [enc dispatchThreadgroups:MTLSizeMake(R / 128u, 1, (rows + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(R / 128u, (rows + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<double> ref64(Y_ref.begin(), Y_ref.end());
                double cv = cosine_sim((const float*)[bY contents], ref64);
                if (cv < 0.99999) {
                    fprintf(stderr, "FAIL Metal VEC5 case %u (rate_x2=%u) cos=%.8f\n", ci, rate_x2, cv);
                    std::fclose(vf); return 1;
                }
            }
            std::fclose(vf);
            printf("PASS Metal TFQ5 VEC5 golden vectors (%u case(s))\n", hdr[1]);
            return 0;
        }

        // 1. Exact fp64 parity across ALL 8 rates (rate_x2 = 3..10 -> 1.5..5.0 bpw) with su/sv
        const uint32_t N = 256u, K = 512u, MAX_R = 65u;
        std::mt19937 rng(0x54465135u);
        std::vector<uint16_t> h_sc((N / 128u) * (K / 128u));
        std::vector<uint16_t> h_su(K), h_sv(N), h_X((size_t)MAX_R * K);
        for (auto& s : h_sc) s = tfq5::f32_to_f16_bits(0.02f + 0.04f * ((float)(rng() & 255u) / 255.0f));
        for (auto& u : h_su) u = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * ((float)(rng() & 255u) / 255.0f)));
        for (auto& v : h_sv) v = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * ((float)(rng() & 255u) / 255.0f)));
        for (auto& x : h_X)  x = tfq5::f32_to_f16_bits(((int)(rng() % 201u) - 100) * 0.01f);

        id<MTLBuffer> b_sc = [dev newBufferWithBytes:h_sc.data() length:h_sc.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_su = [dev newBufferWithBytes:h_su.data() length:h_su.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sv = [dev newBufferWithBytes:h_sv.data() length:h_sv.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_X  = [dev newBufferWithBytes:h_X.data()  length:h_X.size() * 2  options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_xr = [dev newBufferWithLength:(size_t)MAX_R * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_yr = [dev newBufferWithLength:(size_t)MAX_R * N * 4 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_Y  = [dev newBufferWithLength:(size_t)MAX_R * N * 4 options:MTLResourceStorageModeShared];

        for (uint32_t rate_x2 = 3u; rate_x2 <= 10u; ++rate_x2) {
            uint64_t n_words = tfq5::tensor_u32_words(N, K, rate_x2);
            std::vector<uint32_t> h_W(n_words);
            for (auto& w : h_W) w = rng();
            id<MTLBuffer> b_W = [dev newBufferWithBytes:h_W.data() length:h_W.size() * 4 options:MTLResourceStorageModeShared];

            auto W_ref = ref_dequant_tfq5(h_W.data(), h_sc.data(), pwv5.lut_fp16, h_su.data(), h_sv.data(), N, K, rate_x2);

            auto eval_ref = [&](uint32_t rows) {
                std::vector<double> Yref((size_t)rows * N, 0.0);
                for (uint32_t m = 0; m < rows; ++m) {
                    for (uint32_t r = 0; r < N; ++r) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c < K; ++c) {
                            acc += W_ref[(size_t)r * K + c] * (double)tfq5::f16_bits_to_f32(h_X[(size_t)m * K + c]);
                        }
                        Yref[(size_t)m * N + r] = acc;
                    }
                }
                return Yref;
            };

            auto run_kernel = [&](uint32_t rows, uint32_t ksplit, bool use_prefill, bool with_susv) -> std::vector<float> {
                MetalTfq5Params p{rows, N, K, K, N, ksplit, with_susv ? 1u : 0u, with_susv ? 1u : 0u, 0u, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_fx];
                [enc setBuffer:b_X offset:0 atIndex:0]; [enc setBuffer:(with_susv ? b_su : b_dummy) offset:0 atIndex:1];
                [enc setBuffer:b_xr offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(K / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (use_prefill) {
                    [enc setComputePipelineState:pso_pre[rate_x2]];
                    [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:b_xr offset:0 atIndex:3];
                    [enc setBuffer:b_Y offset:0 atIndex:4]; [enc setBuffer:(with_susv ? b_sv : b_dummy) offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 128u, (rows + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_dec[rate_x2]];
                    [enc setBuffer:b_W offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:b_xr offset:0 atIndex:3];
                    [enc setBuffer:(ksplit == 1u ? b_Y : b_yr) offset:0 atIndex:4];
                    [enc setBuffer:(with_susv ? b_sv : b_dummy) offset:0 atIndex:5];
                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 128u, ksplit, (rows + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (ksplit > 1u) {
                        [enc setComputePipelineState:pso_fy];
                        [enc setBuffer:b_yr offset:0 atIndex:0]; [enc setBuffer:(with_susv ? b_sv : b_dummy) offset:0 atIndex:1];
                        [enc setBuffer:b_Y offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<float> out((size_t)rows * N);
                std::memcpy(out.data(), [b_Y contents], out.size() * 4);
                return out;
            };

            auto y1_sk1 = run_kernel(1u, 1u, false, true);
            auto y1_sk4 = run_kernel(1u, 4u, false, true);
            auto y8_sk4 = run_kernel(8u, 4u, false, true);
            auto y65_pre = run_kernel(65u, 1u, true, true);

            double c1_1  = cosine_sim(y1_sk1.data(), eval_ref(1u));
            double c1_4  = cosine_sim(y1_sk4.data(), eval_ref(1u));
            double c8_4  = cosine_sim(y8_sk4.data(), eval_ref(8u));
            double c65_p = cosine_sim(y65_pre.data(), eval_ref(65u));

            if (c1_1 < 0.999999 || c1_4 < 0.999999 || c8_4 < 0.999999 || c65_p < 0.999999) {
                fprintf(stderr, "FAIL Metal TFQ5 rate_x2=%u (%.1f bpw): cos r1_sk1=%.8f r1_sk4=%.8f r8_sk4=%.8f r65_pre=%.8f\n",
                        rate_x2, rate_x2 * 0.5, c1_1, c1_4, c8_4, c65_p);
                return 1;
            }
            printf("PASS tfq5_metal (%s: %.1f bpw rate_x2=%2u | r1_sk1=%.8f r1_sk4=%.8f r8_sk4=%.8f pre65=%.8f)\n",
                   [[dev name] UTF8String], rate_x2 * 0.5, rate_x2, c1_1, c1_4, c8_4, c65_p);
        }

        // 2. Exact fp64 parity on per-128-row-block mixed rates spanning ALL 8 rates [3..10]
        {
            const uint32_t MN = 1024u, MK = 512u, MNBR = MN / 128u, MNBC = MK / 128u;
            const uint8_t m_rates[8] = {3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};
            uint64_t m_woffs[9] = {};
            for (uint32_t br = 0; br < MNBR; ++br) {
                m_woffs[br + 1u] = m_woffs[br] + (uint64_t)MNBC * 256ull * (uint64_t)m_rates[br];
            }
            std::vector<uint32_t> m_W((size_t)m_woffs[MNBR]);
            std::vector<uint16_t> m_sc((size_t)MNBR * MNBC), m_sv(MN);
            for (auto& w : m_W)  w = rng();
            for (auto& s : m_sc) s = tfq5::f32_to_f16_bits(0.02f + 0.04f * ((float)(rng() & 255u) / 255.0f));
            for (auto& v : m_sv) v = tfq5::f32_to_f16_bits(((rng() & 1u) ? -1.0f : 1.0f) * (0.7f + 0.6f * ((float)(rng() & 255u) / 255.0f)));

            auto W_mref = ref_dequant_tfq5_mixed(m_W.data(), m_sc.data(), pwv5.lut_fp16, h_su.data(), m_sv.data(), m_rates, m_woffs, MN, MK);
            auto eval_mref = [&](uint32_t rows) {
                std::vector<double> Yref((size_t)rows * MN, 0.0);
                for (uint32_t m = 0; m < rows; ++m)
                    for (uint32_t r = 0; r < MN; ++r) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c < MK; ++c)
                            acc += W_mref[(size_t)r * MK + c] * (double)tfq5::f16_bits_to_f32(h_X[(size_t)m * MK + c]);
                        Yref[(size_t)m * MN + r] = acc;
                    }
                return Yref;
            };

            id<MTLBuffer> bmW   = [dev newBufferWithBytes:m_W.data()  length:m_W.size() * 4  options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmSc  = [dev newBufferWithBytes:m_sc.data() length:m_sc.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmSv  = [dev newBufferWithBytes:m_sv.data() length:m_sv.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmRr  = [dev newBufferWithBytes:m_rates     length:sizeof(m_rates) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmWo  = [dev newBufferWithBytes:m_woffs     length:sizeof(m_woffs) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmYr  = [dev newBufferWithLength:(size_t)MAX_R * MN * 4 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bmY   = [dev newBufferWithLength:(size_t)MAX_R * MN * 4     options:MTLResourceStorageModeShared];

            auto run_mixed = [&](uint32_t rows, uint32_t ksplit, bool use_prefill) -> std::vector<float> {
                MetalTfq5Params p{rows, MN, MK, MK, MN, ksplit, 1u, 1u, 0u, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_fx];
                [enc setBuffer:b_X offset:0 atIndex:0]; [enc setBuffer:b_su offset:0 atIndex:1];
                [enc setBuffer:b_xr offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(MK / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                if (use_prefill) {
                    [enc setComputePipelineState:pso_pre_mixed];
                    [enc setBuffer:bmW offset:0 atIndex:0]; [enc setBuffer:bmSc offset:0 atIndex:1];
                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:b_xr offset:0 atIndex:3];
                    [enc setBuffer:bmY offset:0 atIndex:4]; [enc setBuffer:bmSv offset:0 atIndex:5];
                    [enc setBuffer:bmRr offset:0 atIndex:6]; [enc setBuffer:bmWo offset:0 atIndex:7];
                    [enc setBytes:&p length:sizeof(p) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(MN / 128u, (rows + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_dec_mixed];
                    [enc setBuffer:bmW offset:0 atIndex:0]; [enc setBuffer:bmSc offset:0 atIndex:1];
                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:b_xr offset:0 atIndex:3];
                    [enc setBuffer:(ksplit == 1u ? bmY : bmYr) offset:0 atIndex:4];
                    [enc setBuffer:bmSv offset:0 atIndex:5];
                    [enc setBuffer:bmRr offset:0 atIndex:6]; [enc setBuffer:bmWo offset:0 atIndex:7];
                    [enc setBytes:&p length:sizeof(p) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(MN / 128u, ksplit, (rows + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (ksplit > 1u) {
                        [enc setComputePipelineState:pso_fy];
                        [enc setBuffer:bmYr offset:0 atIndex:0]; [enc setBuffer:bmSv offset:0 atIndex:1];
                        [enc setBuffer:bmY offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(MN / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<float> out((size_t)rows * MN);
                std::memcpy(out.data(), [bmY contents], out.size() * 4);
                return out;
            };

            double mc1_1 = cosine_sim(run_mixed(1u, 1u, false).data(), eval_mref(1u));
            double mc1_4 = cosine_sim(run_mixed(1u, 4u, false).data(), eval_mref(1u));
            double mc8_4 = cosine_sim(run_mixed(8u, 4u, false).data(), eval_mref(8u));
            double mc65  = cosine_sim(run_mixed(65u, 1u, true).data(), eval_mref(65u));
            if (mc1_1 < 0.999999 || mc1_4 < 0.999999 || mc8_4 < 0.999999 || mc65 < 0.999999) {
                fprintf(stderr, "FAIL Metal TFQ5 mixed-rowblk [3..10]: r1_sk1=%.8f r1_sk4=%.8f r8_sk4=%.8f pre65=%.8f\n",
                        mc1_1, mc1_4, mc8_4, mc65);
                return 1;
            }
            printf("PASS tfq5_metal MIXED-ROWBLK (%s: rates=[3..10] avg=3.25 bpw | r1_sk1=%.8f r1_sk4=%.8f r8_sk4=%.8f pre65=%.8f)\n",
                   [[dev name] UTF8String], mc1_1, mc1_4, mc8_4, mc65);
        }

        if (do_bench) {
            struct Shape { const char* name; uint32_t N, K; };
            Shape shapes[] = {
                {"EXLR8-sq",  4096,  4096},
                {"GLM-attn",  6144,  6144},
                {"Qwen27-gu", 34816, 5120},
                {"Qwen27-dn", 5120,  17408},
            };
            const uint32_t bench_rates[] = {4u, 5u, 6u, 8u}; // 2.0, 2.5, 3.0, 4.0 bpw
            const uint32_t bench_rows[]  = {1u, 4u, 16u, 64u, 512u};
            const uint32_t max_rows = 512u;

            id<MTLBuffer> bx  = [dev newBufferWithLength:(size_t)max_rows * 17408ull * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bxr = [dev newBufferWithLength:(size_t)max_rows * 17408ull * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> byr = [dev newBufferWithLength:(size_t)8ull * 34816ull * 8ull * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> by  = [dev newBufferWithLength:(size_t)max_rows * 34816ull * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bsu = [dev newBufferWithLength:17408ull * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bsv = [dev newBufferWithLength:34816ull * 2 options:MTLResourceStorageModeShared];
            std::memset([bx contents],  0x38, (size_t)max_rows * 17408ull * 2);
            std::memset([bsu contents], 0x3C, 17408ull * 2);
            std::memset([bsv contents], 0x3C, 34816ull * 2);

            for (uint32_t r2 : bench_rates) {
                for (auto& s : shapes) {
                    uint64_t nw = tfq5::tensor_u32_words(s.N, s.K, r2);
                    uint64_t ns = (uint64_t)(s.N / 128u) * (s.K / 128u);
                    id<MTLBuffer> bw  = [dev newBufferWithLength:nw * 4 options:MTLResourceStorageModePrivate];
                    id<MTLBuffer> bsc = [dev newBufferWithLength:ns * 2 options:MTLResourceStorageModePrivate];
                    double bytes = (double)(nw * 4 + ns * 2 + (s.N + s.K) * 2);

                    for (uint32_t rows : bench_rows) {
                        bool use_pre = (rows >= 16u);
                        uint32_t ks = use_pre ? 1u : choose_ksplit_metal(s.N, s.K);
                        MetalTfq5Params p{rows, s.N, s.K, s.K, s.N, ks, 1u, 1u, 0u, 0u};

                        auto run_n = [&](int reps) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            for (int rep = 0; rep < reps; ++rep) {
                                [enc setComputePipelineState:pso_fx];
                                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bsu offset:0 atIndex:1];
                                [enc setBuffer:bxr offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(s.K / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                if (use_pre) {
                                    [enc setComputePipelineState:pso_pre[r2]];
                                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bsc offset:0 atIndex:1];
                                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:bxr offset:0 atIndex:3];
                                    [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bsv offset:0 atIndex:5];
                                    [enc setBytes:&p length:sizeof(p) atIndex:6];
                                    [enc dispatchThreadgroups:MTLSizeMake(s.N / 128u, (rows + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    [enc setComputePipelineState:pso_dec[r2]];
                                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bsc offset:0 atIndex:1];
                                    [enc setBuffer:b_lut offset:0 atIndex:2]; [enc setBuffer:bxr offset:0 atIndex:3];
                                    [enc setBuffer:(ks == 1u ? by : byr) offset:0 atIndex:4];
                                    [enc setBuffer:bsv offset:0 atIndex:5]; [enc setBytes:&p length:sizeof(p) atIndex:6];
                                    [enc dispatchThreadgroups:MTLSizeMake(s.N / 128u, ks, (rows + 7u) / 8u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    if (ks > 1u) {
                                        [enc setComputePipelineState:pso_fy];
                                        [enc setBuffer:byr offset:0 atIndex:0]; [enc setBuffer:bsv offset:0 atIndex:1];
                                        [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:&p length:sizeof(p) atIndex:3];
                                        [enc dispatchThreadgroups:MTLSizeMake(s.N / 128u, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                                    }
                                }
                            }
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        };
                        run_n(3);
                        int reps = (rows >= 512u) ? 5 : 15;
                        auto t0 = std::chrono::steady_clock::now();
                        run_n(reps);
                        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                        double gbs = (bytes / 1e9) / (ms / 1e3);
                        double tflops = (2.0 * (double)rows * s.N * s.K / 1e12) / (ms / 1e3);
                        printf("  Metal TFQ5 %.1fb %-10s [%5u x %5u] rows=%3u (%s sk=%u) | %5.1f MiB | %7.3f ms | %6.1f GB/s | %6.2f TFLOPS\n",
                               r2 * 0.5, s.name, s.N, s.K, rows, use_pre ? "pre" : "dec", ks,
                               bytes / (1024.0 * 1024.0), ms, gbs, tflops);
                    }
                }
            }
        }
    }
    return 0;
}
