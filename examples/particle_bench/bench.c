#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void lane_particles_step(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count, float dt, float gravity, float damp
);

__attribute__((noinline))
static void c_naive_step(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count, float dt, float gravity, float damp
) {
    float gdt = gravity * dt;
    for (uint64_t i = 0; i < count; i++) {
        float x = vx[i] * damp;
        float y = vy[i] * damp + gdt;
        float z = vz[i] * damp;
        vx[i] = x;
        vy[i] = y;
        vz[i] = z;
        px[i] += x * dt;
        py[i] += y * dt;
        pz[i] += z * dt;
    }
}

__attribute__((noinline))
static void c_tuned_step(
    float *restrict px_, float *restrict py_, float *restrict pz_,
    float *restrict vx_, float *restrict vy_, float *restrict vz_,
    uint64_t count, float dt, float gravity, float damp
) {
    float *px = __builtin_assume_aligned(px_, 32);
    float *py = __builtin_assume_aligned(py_, 32);
    float *pz = __builtin_assume_aligned(pz_, 32);
    float *vx = __builtin_assume_aligned(vx_, 32);
    float *vy = __builtin_assume_aligned(vy_, 32);
    float *vz = __builtin_assume_aligned(vz_, 32);
    float gdt = gravity * dt;
    for (uint64_t i = 0; i < count; i++) {
        float x = vx[i] * damp;
        float y = fmaf(vy[i], damp, gdt);
        float z = vz[i] * damp;
        vx[i] = x;
        vy[i] = y;
        vz[i] = z;
        px[i] = fmaf(x, dt, px[i]);
        py[i] = fmaf(y, dt, py[i]);
        pz[i] = fmaf(z, dt, pz[i]);
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef void (*step_fn)(
    float *, float *, float *, float *, float *, float *,
    uint64_t, float, float, float
);

static void init_data(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t n
) {
    for (uint64_t i = 0; i < n; i++) {
        float f = (float)(i & 1023) * 0.01f;
        px[i] = f;
        py[i] = f + 1.0f;
        pz[i] = f + 2.0f;
        vx[i] = 0.5f + f * 0.1f;
        vy[i] = 1.0f - f * 0.05f;
        vz[i] = -0.3f + f * 0.02f;
    }
}

static double run_bench(
    const char *label,
    step_fn fn,
    uint64_t n,
    int iters,
    float *checksum_out
) {
    size_t bytes = n * sizeof(float);
    float *px = aligned_alloc(64, bytes);
    float *py = aligned_alloc(64, bytes);
    float *pz = aligned_alloc(64, bytes);
    float *vx = aligned_alloc(64, bytes);
    float *vy = aligned_alloc(64, bytes);
    float *vz = aligned_alloc(64, bytes);

    // Warmup
    init_data(px, py, pz, vx, vy, vz, n);
    for (int w = 0; w < 5; w++) {
        fn(px, py, pz, vx, vy, vz, n, 0.016f, -9.81f, 0.999f);
    }

    // Best of 5 runs
    double best_ms = 1e30;
    float check = 0.0f;
    for (int r = 0; r < 5; r++) {
        init_data(px, py, pz, vx, vy, vz, n);
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            fn(px, py, pz, vx, vy, vz, n, 0.016f, -9.81f, 0.999f);
        }
        double dt_ms = now_ms() - t0;
        if (dt_ms < best_ms) best_ms = dt_ms;
        check = px[n / 2] + py[n / 2] + pz[n / 2];
    }

    *checksum_out = check;
    double total_particles = (double)n * (double)iters;
    double mp_per_sec = (total_particles / (best_ms * 1e-3)) * 1e-6;
    printf("  %-26s : %7.3f ms  (%8.1f M particles/sec)  [chk=%.6f]\n",
           label, best_ms, mp_per_sec, check);

    free(px); free(py); free(pz);
    free(vx); free(vy); free(vz);
    return best_ms;
}

int main(void) {
    struct { const char *name; uint64_t n; int iters; } cases[] = {
        { "L1/L2 cache (N=8,192 x 4000)",   8192,   4000 },
        { "Large buffer (N=262,144 x 200)", 262144, 200  },
    };

    for (int c = 0; c < 2; c++) {
        printf("\n=== %s ===\n", cases[c].name);
        float chk_naive = 0, chk_tuned = 0, chk_lane = 0;
        double t_naive = run_bench("C naive (clang -O3)", c_naive_step, cases[c].n, cases[c].iters, &chk_naive);
        double t_tuned = run_bench("C restrict+align (-O3)", c_tuned_step, cases[c].n, cases[c].iters, &chk_tuned);
        double t_lane  = run_bench("Lane v0.1 (explicit SIMD)", lane_particles_step, cases[c].n, cases[c].iters, &chk_lane);
        printf("  Speedup vs C naive : %.2fx | vs C tuned : %.2fx | diff=%.2e\n",
               t_naive / t_lane, t_tuned / t_lane, fabsf(chk_tuned - chk_lane));
    }
    return 0;
}
