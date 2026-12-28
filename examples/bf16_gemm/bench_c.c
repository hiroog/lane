// examples/bf16_gemm/bench_c.c — C Reference (`clang -O3 -march=znver5`) for BF16 GEMM comparison
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
#include <pthread.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x; return x;
}

static __bf16 f32_to_bf16(float f) { return (__bf16)f; }

// Standard cache-friendly ikj BF16->FP32 GEMM compiled with `clang -O3 -march=znver5 -ffast-math`
static void gemm_c_ikj(
    const __bf16 *restrict A, const __bf16 *restrict B, float *restrict C,
    size_t M, size_t N, size_t K, size_t m0, size_t m1
) {
    memset(C + m0 * N, 0, (m1 - m0) * N * sizeof(float));
    for (size_t i = m0; i < m1; i++) {
        float *restrict ci = C + i * N;
        const __bf16 *restrict ai = A + i * K;
        for (size_t k = 0; k < K; k++) {
            float a = (float)ai[k];
            const __bf16 *restrict bk = B + k * N;
            for (size_t j = 0; j < N; j++) {
                ci[j] += a * (float)bk[j];
            }
        }
    }
}

typedef struct {
    const __bf16 *A, *B;
    float *C;
    size_t M, N, K, m0, m1;
} Task;

#ifdef _WIN32
static DWORD WINAPI worker_win(LPVOID p) {
    Task *t = (Task *)p;
    gemm_c_ikj(t->A, t->B, t->C, t->M, t->N, t->K, t->m0, t->m1);
    return 0;
}
static void run_mt(const __bf16 *A, const __bf16 *B, float *C, size_t M, size_t N, size_t K, int nt) {
    HANDLE hs[32];
    Task ts[32];
    size_t chunk = (M + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        ts[t] = (Task){A, B, C, M, N, K, t * chunk, ((t + 1) * chunk < M) ? (t + 1) * chunk : M};
        hs[t] = CreateThread(NULL, 0, worker_win, &ts[t], 0, NULL);
    }
    WaitForMultipleObjects(nt, hs, TRUE, INFINITE);
    for (int t = 0; t < nt; t++) CloseHandle(hs[t]);
}
#else
static void *worker_posix(void *p) {
    Task *t = (Task *)p;
    gemm_c_ikj(t->A, t->B, t->C, t->M, t->N, t->K, t->m0, t->m1);
    return NULL;
}
static void run_mt(const __bf16 *A, const __bf16 *B, float *C, size_t M, size_t N, size_t K, int nt) {
    pthread_t hs[32];
    Task ts[32];
    size_t chunk = (M + nt - 1) / nt;
    for (int t = 0; t < nt; t++) {
        ts[t] = (Task){A, B, C, M, N, K, t * chunk, ((t + 1) * chunk < M) ? (t + 1) * chunk : M};
        pthread_create(&hs[t], NULL, worker_posix, &ts[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(hs[t], NULL);
}
#endif

int main(void) {
    const size_t M = 1536, N = 1536, K = 1536;
    const double flops = 2.0 * (double)M * (double)N * (double)K;
    __bf16 *A = (__bf16 *)malloc(M * K * sizeof(__bf16));
    __bf16 *B = (__bf16 *)malloc(K * N * sizeof(__bf16));
    float *C = (float *)malloc(M * N * sizeof(float));
    uint32_t rng = 42;
    for (size_t i = 0; i < M * K; i++) A[i] = f32_to_bf16((float)(xorshift32(&rng) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f);
    for (size_t i = 0; i < K * N; i++) B[i] = f32_to_bf16((float)(xorshift32(&rng) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f);

    // 1T
    gemm_c_ikj(A, B, C, M, N, K, 0, M);
    double best1 = 1e9;
    for (int it = 0; it < 3; it++) {
        double t0 = now_ms();
        gemm_c_ikj(A, B, C, M, N, K, 0, M);
        double dt = now_ms() - t0;
        if (dt < best1) best1 = dt;
    }

    // 8T
    run_mt(A, B, C, M, N, K, 8);
    double best8 = 1e9;
    for (int it = 0; it < 5; it++) {
        double t0 = now_ms();
        run_mt(A, B, C, M, N, K, 8);
        double dt = now_ms() - t0;
        if (dt < best8) best8 = dt;
    }
    printf("C clang -O3 -march=znver5 -ffast-math (ikj BF16->FP32, M=1536 N=1536 K=1536)\n");
    printf("  1T : %7.3f ms | %8.1f GFLOP/s (c[0]=%.4f)\n", best1, (flops / (best1 * 1e-3)) / 1e9, C[0]);
    printf("  8T : %7.3f ms | %8.1f GFLOP/s (%.2f TFLOP/s)\n", best8, (flops / (best8 * 1e-3)) / 1e9, (flops / (best8 * 1e-3)) / 1e12);
    free(A); free(B); free(C);
    return 0;
}
