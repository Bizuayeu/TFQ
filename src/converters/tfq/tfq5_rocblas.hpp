#pragma once
// ============================================================================
// TFQ5 GPU-Accelerated BLAS/LAPACK Backend via AMD rocBLAS & rocSOLVER
//
// Included by tfq5_common.hpp ONLY when TFQ5_USE_ROCBLAS is defined.
// Provides thread-local HIP streams, rocBLAS handles, grow-only device scratch
// buffers, RAII pinned host-matrix caching (zero repeated H2D copies for
// H_raw_f32 full/row-slice GEMMs), and mathematically identical drop-in
// wrappers for row-major SGEMM/DGEMM/SSYRK and FP64 Cholesky (DPOTRF/DPOTRS).
// ============================================================================
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#ifndef TFQ5_HAS_BLAS
#include <cblas.h>
extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* a, const int* lda, double* b, const int* ldb, int* info);
}
#endif

namespace tfq5_blas {

namespace detail {

inline void hip_check(hipError_t err, const char* file, int line) {
    if (err != hipSuccess) {
        fprintf(stderr, "TFQ5 rocBLAS HIP error %s:%d: %s\n", file, line, hipGetErrorString(err));
        std::exit(1);
    }
}

inline void rocblas_check(rocblas_status st, const char* file, int line) {
    if (st != rocblas_status_success) {
        fprintf(stderr, "TFQ5 rocBLAS/rocSOLVER error %s:%d: status=%d\n", file, line, static_cast<int>(st));
        std::exit(1);
    }
}

#define TFQ5_RB_HIP_CHECK(expr) ::tfq5_blas::detail::hip_check((expr), __FILE__, __LINE__)
#define TFQ5_RB_CHECK(expr)     ::tfq5_blas::detail::rocblas_check((expr), __FILE__, __LINE__)

inline std::mutex& handle_mutex() {
    static std::mutex mu;
    return mu;
}

struct RocBlasThreadCtx {
    bool initialized = false;
    hipStream_t stream = nullptr;
    rocblas_handle handle = nullptr;

    void* d_A = nullptr;
    size_t cap_A = 0;
    void* d_B = nullptr;
    size_t cap_B = 0;
    void* d_C = nullptr;
    size_t cap_C = 0;
    rocblas_int* d_info = nullptr;

    float* d_pinned = nullptr;
    size_t cap_pinned_bytes = 0;
    const float* pinned_host_base = nullptr;
    size_t pinned_host_elems = 0;

    std::vector<uint8_t> h_pack_A;
    std::vector<uint8_t> h_pack_B;
    std::vector<uint8_t> h_pack_C;

    RocBlasThreadCtx() = default;
    RocBlasThreadCtx(const RocBlasThreadCtx&) = delete;
    RocBlasThreadCtx& operator=(const RocBlasThreadCtx&) = delete;

    void ensure_init() {
        if (initialized) return;
        TFQ5_RB_HIP_CHECK(hipStreamCreate(&stream));
        void* info_ptr = nullptr;
        TFQ5_RB_HIP_CHECK(hipMalloc(&info_ptr, sizeof(rocblas_int)));
        d_info = static_cast<rocblas_int*>(info_ptr);
        {
            std::lock_guard<std::mutex> lk(handle_mutex());
            TFQ5_RB_CHECK(rocblas_create_handle(&handle));
            TFQ5_RB_CHECK(rocblas_set_stream(handle, stream));
            TFQ5_RB_CHECK(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
        }
        initialized = true;
    }

    void ensure_buf(void*& ptr, size_t& cap, size_t need_bytes) {
        if (need_bytes == 0u) return;
        if (ptr != nullptr && cap >= need_bytes) return;
        if (ptr != nullptr) {
            TFQ5_RB_HIP_CHECK(hipStreamSynchronize(stream));
            TFQ5_RB_HIP_CHECK(hipFree(ptr));
            ptr = nullptr;
            cap = 0;
        }
        TFQ5_RB_HIP_CHECK(hipMalloc(&ptr, need_bytes));
        cap = need_bytes;
    }

    void ensure_pinned(size_t need_bytes) {
        if (need_bytes == 0u) return;
        if (d_pinned != nullptr && cap_pinned_bytes >= need_bytes) return;
        if (d_pinned != nullptr) {
            TFQ5_RB_HIP_CHECK(hipStreamSynchronize(stream));
            TFQ5_RB_HIP_CHECK(hipFree(d_pinned));
            d_pinned = nullptr;
            cap_pinned_bytes = 0;
        }
        void* tmp = nullptr;
        TFQ5_RB_HIP_CHECK(hipMalloc(&tmp, need_bytes));
        d_pinned = static_cast<float*>(tmp);
        cap_pinned_bytes = need_bytes;
    }

    void release() {
        if (!initialized) return;
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            if (stream != nullptr) (void)hipStreamSynchronize(stream);
            if (handle != nullptr) {
                std::lock_guard<std::mutex> lk(handle_mutex());
                (void)rocblas_destroy_handle(handle);
            }
            if (d_A != nullptr) (void)hipFree(d_A);
            if (d_B != nullptr) (void)hipFree(d_B);
            if (d_C != nullptr) (void)hipFree(d_C);
            if (d_pinned != nullptr) (void)hipFree(d_pinned);
            if (d_info != nullptr) (void)hipFree(d_info);
            if (stream != nullptr) (void)hipStreamDestroy(stream);
        }
        handle = nullptr;
        stream = nullptr;
        d_A = nullptr;
        cap_A = 0;
        d_B = nullptr;
        cap_B = 0;
        d_C = nullptr;
        cap_C = 0;
        d_pinned = nullptr;
        cap_pinned_bytes = 0;
        d_info = nullptr;
        pinned_host_base = nullptr;
        pinned_host_elems = 0;
        h_pack_A.clear();
        h_pack_B.clear();
        h_pack_C.clear();
        initialized = false;
    }

    ~RocBlasThreadCtx() {
        release();
    }
};

inline RocBlasThreadCtx& thread_ctx() {
    thread_local RocBlasThreadCtx ctx;
    return ctx;
}

template <typename T>
inline const void* pack_rows_if_strided(
    const T* src, int rows, int cols, int ld, std::vector<uint8_t>& scratch
) {
    if (ld == cols) return static_cast<const void*>(src);
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(T);
    const size_t tot_bytes = static_cast<size_t>(rows) * row_bytes;
    if (scratch.size() < tot_bytes) scratch.resize(tot_bytes);
    uint8_t* dst = scratch.data();
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * row_bytes,
                    src + static_cast<size_t>(r) * static_cast<size_t>(ld),
                    row_bytes);
    }
    return static_cast<const void*>(dst);
}

template <typename T>
inline void unpack_rows(
    const std::vector<uint8_t>& scratch, T* dst, int rows, int cols, int ld
) {
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(T);
    const uint8_t* src = scratch.data();
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * static_cast<size_t>(ld),
                    src + static_cast<size_t>(r) * row_bytes,
                    row_bytes);
    }
}

inline const float* lookup_pinned_f32(
    const RocBlasThreadCtx& ctx, const float* ptr, int rows, int cols, int ld
) {
    if (ctx.pinned_host_base == nullptr || ctx.d_pinned == nullptr ||
        ctx.pinned_host_elems == 0u || ptr == nullptr ||
        rows <= 0 || cols <= 0 || ld < cols) {
        return nullptr;
    }
    const uintptr_t base_u = reinterpret_cast<uintptr_t>(ctx.pinned_host_base);
    const uintptr_t ptr_u  = reinterpret_cast<uintptr_t>(ptr);
    const size_t tot_bytes = ctx.pinned_host_elems * sizeof(float);
    if (ptr_u < base_u || (ptr_u - base_u) >= tot_bytes) return nullptr;
    if (((ptr_u - base_u) % sizeof(float)) != 0u) return nullptr;
    const size_t off_elems  = (ptr_u - base_u) / sizeof(float);
    const size_t span_elems = static_cast<size_t>(rows - 1) * static_cast<size_t>(ld) + static_cast<size_t>(cols);
    if (span_elems > ctx.pinned_host_elems - off_elems) return nullptr;
    return ctx.d_pinned + off_elems;
}

} // namespace detail

inline void release_thread_resources() {
    detail::thread_ctx().release();
}

inline void pin_host_f32(const float* ptr, size_t elems) {
    if (ptr == nullptr || elems == 0u) return;
    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();
    const size_t bytes = elems * sizeof(float);
    ctx.ensure_pinned(bytes);
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_pinned, ptr, bytes, hipMemcpyHostToDevice, ctx.stream));
    ctx.pinned_host_base = ptr;
    ctx.pinned_host_elems = elems;
}

inline void unpin_host_f32() {
    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    if (!ctx.initialized) return;
    if (ctx.pinned_host_base != nullptr) {
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
        ctx.pinned_host_base = nullptr;
        ctx.pinned_host_elems = 0;
    }
}

struct ScopedGpuPinF32 {
    const float* prev_base_ = nullptr;
    size_t prev_elems_ = 0;
    bool active_ = false;

    ScopedGpuPinF32(const float* ptr, size_t elems) {
        if (ptr != nullptr && elems > 0u) {
            detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
            prev_base_ = ctx.pinned_host_base;
            prev_elems_ = ctx.pinned_host_elems;
            pin_host_f32(ptr, elems);
            active_ = true;
        }
    }

    ~ScopedGpuPinF32() {
        if (!active_) return;
        unpin_host_f32();
        if (prev_base_ != nullptr && prev_elems_ > 0u) {
            pin_host_f32(prev_base_, prev_elems_);
        }
    }

    ScopedGpuPinF32(const ScopedGpuPinF32&) = delete;
    ScopedGpuPinF32& operator=(const ScopedGpuPinF32&) = delete;
};

using ScopedPinHostMatrixF32 = ScopedGpuPinF32;

inline void sgemm_rm(
    bool transA, bool transB,
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
    if (M <= 0 || N <= 0) return;
    const uint64_t mnk = (K > 0)
        ? (static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K))
        : 0ull;
    if (K <= 0 || N < 64 || mnk < 64000000ull) {
        cblas_sgemm(
            CblasRowMajor,
            transA ? CblasTrans : CblasNoTrans,
            transB ? CblasTrans : CblasNoTrans,
            M, N, K,
            alpha, A, lda, B, ldb, beta, C, ldc
        );
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const int rowsA = transA ? K : M;
    const int colsA = transA ? M : K;
    const int rowsB = transB ? N : K;
    const int colsB = transB ? K : N;

    const float* d_A_use = detail::lookup_pinned_f32(ctx, A, rowsA, colsA, lda);
    rocblas_int lda_dev = lda;
    if (d_A_use == nullptr) {
        const size_t bytes_A = static_cast<size_t>(rowsA) * static_cast<size_t>(colsA) * sizeof(float);
        ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
        const void* src_A = detail::pack_rows_if_strided(A, rowsA, colsA, lda, ctx.h_pack_A);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_A, src_A, bytes_A, hipMemcpyHostToDevice, ctx.stream));
        d_A_use = static_cast<const float*>(ctx.d_A);
        lda_dev = colsA;
    }

    const float* d_B_use = detail::lookup_pinned_f32(ctx, B, rowsB, colsB, ldb);
    rocblas_int ldb_dev = ldb;
    if (d_B_use == nullptr) {
        const size_t bytes_B = static_cast<size_t>(rowsB) * static_cast<size_t>(colsB) * sizeof(float);
        ctx.ensure_buf(ctx.d_B, ctx.cap_B, bytes_B);
        const void* src_B = detail::pack_rows_if_strided(B, rowsB, colsB, ldb, ctx.h_pack_B);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_B, src_B, bytes_B, hipMemcpyHostToDevice, ctx.stream));
        d_B_use = static_cast<const float*>(ctx.d_B);
        ldb_dev = colsB;
    }

    const size_t bytes_C = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    ctx.ensure_buf(ctx.d_C, ctx.cap_C, bytes_C);
    float* d_C_use = static_cast<float*>(ctx.d_C);
    const rocblas_int ldc_dev = N;

    if (beta != 0.0f) {
        const void* src_C = detail::pack_rows_if_strided(C, M, N, ldc, ctx.h_pack_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_C_use, src_C, bytes_C, hipMemcpyHostToDevice, ctx.stream));
    }

    // Row-major C[M, N] = alpha * op(A)[M, K] @ op(B)[K, N] + beta * C[M, N]
    // <=> Col-major C^T[N, M] = alpha * op(B)^T[N, K] @ op(A)^T[K, M] + beta * C^T[N, M]
    TFQ5_RB_CHECK(rocblas_sgemm(
        ctx.handle,
        transB ? rocblas_operation_transpose : rocblas_operation_none,
        transA ? rocblas_operation_transpose : rocblas_operation_none,
        static_cast<rocblas_int>(N),
        static_cast<rocblas_int>(M),
        static_cast<rocblas_int>(K),
        &alpha,
        d_B_use, ldb_dev,
        d_A_use, lda_dev,
        &beta,
        d_C_use, ldc_dev
    ));

    if (ldc == N) {
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(C, d_C_use, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    } else {
        if (ctx.h_pack_C.size() < bytes_C) ctx.h_pack_C.resize(bytes_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.h_pack_C.data(), d_C_use, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
        detail::unpack_rows(ctx.h_pack_C, C, M, N, ldc);
    }
}

inline void dgemm_rm(
    bool transA, bool transB,
    int M, int N, int K,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc
) {
    if (M <= 0 || N <= 0) return;
    const uint64_t mnk = (K > 0)
        ? (static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K))
        : 0ull;
    if (K <= 0 || N < 64 || mnk < 32000000ull) {
        cblas_dgemm(
            CblasRowMajor,
            transA ? CblasTrans : CblasNoTrans,
            transB ? CblasTrans : CblasNoTrans,
            M, N, K,
            alpha, A, lda, B, ldb, beta, C, ldc
        );
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const int rowsA = transA ? K : M;
    const int colsA = transA ? M : K;
    const int rowsB = transB ? N : K;
    const int colsB = transB ? K : N;

    const size_t bytes_A = static_cast<size_t>(rowsA) * static_cast<size_t>(colsA) * sizeof(double);
    const size_t bytes_B = static_cast<size_t>(rowsB) * static_cast<size_t>(colsB) * sizeof(double);
    const size_t bytes_C = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(double);

    ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
    ctx.ensure_buf(ctx.d_B, ctx.cap_B, bytes_B);
    ctx.ensure_buf(ctx.d_C, ctx.cap_C, bytes_C);

    const void* src_A = detail::pack_rows_if_strided(A, rowsA, colsA, lda, ctx.h_pack_A);
    const void* src_B = detail::pack_rows_if_strided(B, rowsB, colsB, ldb, ctx.h_pack_B);
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_A, src_A, bytes_A, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_B, src_B, bytes_B, hipMemcpyHostToDevice, ctx.stream));

    if (beta != 0.0) {
        const void* src_C = detail::pack_rows_if_strided(C, M, N, ldc, ctx.h_pack_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_C, src_C, bytes_C, hipMemcpyHostToDevice, ctx.stream));
    }

    TFQ5_RB_CHECK(rocblas_dgemm(
        ctx.handle,
        transB ? rocblas_operation_transpose : rocblas_operation_none,
        transA ? rocblas_operation_transpose : rocblas_operation_none,
        static_cast<rocblas_int>(N),
        static_cast<rocblas_int>(M),
        static_cast<rocblas_int>(K),
        &alpha,
        static_cast<const double*>(ctx.d_B), static_cast<rocblas_int>(colsB),
        static_cast<const double*>(ctx.d_A), static_cast<rocblas_int>(colsA),
        &beta,
        static_cast<double*>(ctx.d_C), static_cast<rocblas_int>(N)
    ));

    if (ldc == N) {
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(C, ctx.d_C, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    } else {
        if (ctx.h_pack_C.size() < bytes_C) ctx.h_pack_C.resize(bytes_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.h_pack_C.data(), ctx.d_C, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
        detail::unpack_rows(ctx.h_pack_C, C, M, N, ldc);
    }
}

inline void ssyrk_upper_trans_rm(
    int N, int K,
    float alpha,
    const float* A, int lda,
    float beta,
    float* C, int ldc
) {
    if (N <= 0) return;
    if (N < 512 || K <= 0 || lda < N || ldc < N) {
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, N, K, alpha, A, lda, beta, C, ldc);
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const size_t bytes_A = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);
    const size_t bytes_C = static_cast<size_t>(N) * static_cast<size_t>(N) * sizeof(float);
    ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
    ctx.ensure_buf(ctx.d_C, ctx.cap_C, bytes_C);

    const void* src_A = detail::pack_rows_if_strided(A, K, N, lda, ctx.h_pack_A);
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_A, src_A, bytes_A, hipMemcpyHostToDevice, ctx.stream));

    if (beta != 0.0f) {
        const void* src_C = detail::pack_rows_if_strided(C, N, N, ldc, ctx.h_pack_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.d_C, src_C, bytes_C, hipMemcpyHostToDevice, ctx.stream));
    } else {
        TFQ5_RB_HIP_CHECK(hipMemsetAsync(ctx.d_C, 0, bytes_C, ctx.stream));
    }

    // Row-major A[K, N] is col-major A_cm[N, K] = A^T.
    // Col-major lower triangle of C_cm = alpha * A_cm @ A_cm^T + beta * C_cm
    // is the exact row-major upper triangle of C_rm = alpha * A^T @ A + beta * C_rm.
    TFQ5_RB_CHECK(rocblas_ssyrk(
        ctx.handle,
        rocblas_fill_lower,
        rocblas_operation_none,
        static_cast<rocblas_int>(N),
        static_cast<rocblas_int>(K),
        &alpha,
        static_cast<const float*>(ctx.d_A), static_cast<rocblas_int>(N),
        &beta,
        static_cast<float*>(ctx.d_C), static_cast<rocblas_int>(N)
    ));

    if (ldc == N) {
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(C, ctx.d_C, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    } else {
        if (ctx.h_pack_C.size() < bytes_C) ctx.h_pack_C.resize(bytes_C);
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(ctx.h_pack_C.data(), ctx.d_C, bytes_C, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
        detail::unpack_rows(ctx.h_pack_C, C, N, N, ldc);
    }
}

inline void dpotrf_upper(int n, double* A, int lda, int* info) {
    if (n <= 0) {
        if (info) *info = 0;
        return;
    }
    if (n < 1024 || lda != n) {
        char uplo = 'U';
        int nn = n, la = lda, inf = 0;
        dpotrf_(&uplo, &nn, A, &la, &inf);
        if (info) *info = inf;
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const size_t bytes_A = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
    double* d_A_f64 = static_cast<double*>(ctx.d_A);

    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_A_f64, A, bytes_A, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_CHECK(rocsolver_dpotrf(
        ctx.handle,
        rocblas_fill_upper,
        static_cast<rocblas_int>(n),
        d_A_f64,
        static_cast<rocblas_int>(n),
        ctx.d_info
    ));

    rocblas_int h_info = 0;
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(&h_info, ctx.d_info, sizeof(rocblas_int), hipMemcpyDeviceToHost, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));

    if (h_info == 0) {
        TFQ5_RB_HIP_CHECK(hipMemcpyAsync(A, d_A_f64, bytes_A, hipMemcpyDeviceToHost, ctx.stream));
        TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    }
    if (info) *info = static_cast<int>(h_info);
}

inline void dpotrs_upper(int n, int nrhs, const double* A, int lda, double* B, int ldb, int* info) {
    if (n <= 0 || nrhs <= 0) {
        if (info) *info = 0;
        return;
    }
    if (n < 1024 || lda != n || ldb != n) {
        char uplo = 'U';
        int nn = n, nr = nrhs, la = lda, lb = ldb, inf = 0;
        dpotrs_(&uplo, &nn, &nr, A, &la, B, &lb, &inf);
        if (info) *info = inf;
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const size_t bytes_A = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    const size_t bytes_B = static_cast<size_t>(n) * static_cast<size_t>(nrhs) * sizeof(double);
    ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
    ctx.ensure_buf(ctx.d_B, ctx.cap_B, bytes_B);

    double* d_A_f64 = static_cast<double*>(ctx.d_A);
    double* d_B_f64 = static_cast<double*>(ctx.d_B);

    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_A_f64, A, bytes_A, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_B_f64, B, bytes_B, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_CHECK(rocsolver_dpotrs(
        ctx.handle,
        rocblas_fill_upper,
        static_cast<rocblas_int>(n),
        static_cast<rocblas_int>(nrhs),
        d_A_f64,
        static_cast<rocblas_int>(n),
        d_B_f64,
        static_cast<rocblas_int>(n)
    ));
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(B, d_B_f64, bytes_B, hipMemcpyDeviceToHost, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    if (info) *info = 0;
}

// Fused Cholesky factor + solve (A * x = b, nrhs=1) staying resident on GPU:
// transfers A H2D once and only copies the length-n solution vector b back D2H (zero n*n D2H copy).
inline void dpotrf_solve_upper(int n, double* A, double* b, int* info) {
    if (n <= 0) {
        if (info) *info = 0;
        return;
    }
    if (n < 1024) {
        char uplo = 'U';
        int nn = n, nrhs = 1, inf = 0;
        dpotrf_(&uplo, &nn, A, &nn, &inf);
        if (inf != 0) {
            if (info) *info = inf;
            return;
        }
        dpotrs_(&uplo, &nn, &nrhs, A, &nn, b, &nn, &inf);
        if (info) *info = inf;
        return;
    }

    detail::RocBlasThreadCtx& ctx = detail::thread_ctx();
    ctx.ensure_init();

    const size_t bytes_A = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    const size_t bytes_b = static_cast<size_t>(n) * sizeof(double);
    ctx.ensure_buf(ctx.d_A, ctx.cap_A, bytes_A);
    ctx.ensure_buf(ctx.d_B, ctx.cap_B, bytes_b);

    double* d_A_f64 = static_cast<double*>(ctx.d_A);
    double* d_b_f64 = static_cast<double*>(ctx.d_B);

    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_A_f64, A, bytes_A, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(d_b_f64, b, bytes_b, hipMemcpyHostToDevice, ctx.stream));
    TFQ5_RB_CHECK(rocsolver_dpotrf(
        ctx.handle,
        rocblas_fill_upper,
        static_cast<rocblas_int>(n),
        d_A_f64,
        static_cast<rocblas_int>(n),
        ctx.d_info
    ));

    rocblas_int h_info = 0;
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(&h_info, ctx.d_info, sizeof(rocblas_int), hipMemcpyDeviceToHost, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    if (h_info != 0) {
        if (info) *info = static_cast<int>(h_info);
        return;
    }

    TFQ5_RB_CHECK(rocsolver_dpotrs(
        ctx.handle,
        rocblas_fill_upper,
        static_cast<rocblas_int>(n),
        static_cast<rocblas_int>(1),
        d_A_f64,
        static_cast<rocblas_int>(n),
        d_b_f64,
        static_cast<rocblas_int>(n)
    ));
    TFQ5_RB_HIP_CHECK(hipMemcpyAsync(b, d_b_f64, bytes_b, hipMemcpyDeviceToHost, ctx.stream));
    TFQ5_RB_HIP_CHECK(hipStreamSynchronize(ctx.stream));
    if (info) *info = 0;
}

#undef TFQ5_RB_HIP_CHECK
#undef TFQ5_RB_CHECK

} // namespace tfq5_blas
