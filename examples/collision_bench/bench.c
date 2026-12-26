#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern void lane_v1_branchless(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count,
    float dt, float gravity, float damp,
    float bounce, float friction,
    float sx, float sy, float sz, float radius
);

extern void lane_v2_hybrid_skip(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count,
    float dt, float gravity, float damp,
    float bounce, float friction,
    float sx, float sy, float sz, float radius
);

typedef struct __attribute__((aligned(64))) {
    float dt, gravity, damp, bounce, friction, sx, sy, sz, radius;
} SimParams;

extern void lane_v3_ai_tuned(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count,
    const SimParams *p
);

static void lane_v3_wrapper(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count,
    float dt, float gravity, float damp,
    float bounce, float friction,
    float sx, float sy, float sz, float radius
) {
    SimParams sp = { dt, gravity, damp, bounce, friction, sx, sy, sz, radius };
    lane_v3_ai_tuned(px, py, pz, vx, vy, vz, count, &sp);
}

__attribute__((noinline))
static void c_naive_collision(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t count,
    float dt, float gravity, float damp,
    float bounce, float friction,
    float sx, float sy, float sz, float radius
) {
    float gdt = gravity * dt;
    float r2 = radius * radius;
    float neg_1pb = -(1.0f + bounce);
    for (uint64_t i = 0; i < count; i++) {
        float cvx = vx[i] * damp;
        float cvy = vy[i] * damp + gdt;
        float cvz = vz[i] * damp;
        float cpx = px[i] + cvx * dt;
        float cpy = py[i] + cvy * dt;
        float cpz = pz[i] + cvz * dt;

        if (cpy < 0.0f) {
            cpy = 0.0f;
            cvy = fabsf(cvy) * bounce;
            cvx *= friction;
            cvz *= friction;
        }

        float dx = cpx - sx;
        float dy = cpy - sy;
        float dz = cpz - sz;
        float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < r2 && dist2 > 1.0e-8f) {
            float inv_d = 1.0f / sqrtf(dist2);
            float nx = dx * inv_d;
            float ny = dy * inv_d;
            float nz = dz * inv_d;
            cpx = sx + nx * radius;
            cpy = sy + ny * radius;
            cpz = sz + nz * radius;
            float vn = cvx * nx + cvy * ny + cvz * nz;
            if (vn < 0.0f) {
                float imp = neg_1pb * vn;
                cvx += imp * nx;
                cvy += imp * ny;
                cvz += imp * nz;
            }
        }

        px[i] = cpx; py[i] = cpy; pz[i] = cpz;
        vx[i] = cvx; vy[i] = cvy; vz[i] = cvz;
    }
}

__attribute__((noinline))
static void c_tuned_collision(
    float *restrict px_, float *restrict py_, float *restrict pz_,
    float *restrict vx_, float *restrict vy_, float *restrict vz_,
    uint64_t count,
    float dt, float gravity, float damp,
    float bounce, float friction,
    float sx, float sy, float sz, float radius
) {
    float *px = __builtin_assume_aligned(px_, 32);
    float *py = __builtin_assume_aligned(py_, 32);
    float *pz = __builtin_assume_aligned(pz_, 32);
    float *vx = __builtin_assume_aligned(vx_, 32);
    float *vy = __builtin_assume_aligned(vy_, 32);
    float *vz = __builtin_assume_aligned(vz_, 32);
    float gdt = gravity * dt;
    float r2 = radius * radius;
    float neg_1pb = -(1.0f + bounce);
    for (uint64_t i = 0; i < count; i++) {
        float cvx = vx[i] * damp;
        float cvy = fmaf(vy[i], damp, gdt);
        float cvz = vz[i] * damp;
        float cpx = fmaf(cvx, dt, px[i]);
        float cpy = fmaf(cvy, dt, py[i]);
        float cpz = fmaf(cvz, dt, pz[i]);

        if (cpy < 0.0f) {
            cpy = 0.0f;
            cvy = fabsf(cvy) * bounce;
            cvx *= friction;
            cvz *= friction;
        }

        float dx = cpx - sx;
        float dy = cpy - sy;
        float dz = cpz - sz;
        float dist2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (dist2 < r2 && dist2 > 1.0e-8f) {
            float inv_d = 1.0f / sqrtf(dist2);
            float nx = dx * inv_d;
            float ny = dy * inv_d;
            float nz = dz * inv_d;
            cpx = fmaf(nx, radius, sx);
            cpy = fmaf(ny, radius, sy);
            cpz = fmaf(nz, radius, sz);
            float vn = fmaf(cvx, nx, fmaf(cvy, ny, cvz * nz));
            if (vn < 0.0f) {
                float imp = neg_1pb * vn;
                cvx = fmaf(imp, nx, cvx);
                cvy = fmaf(imp, ny, cvy);
                cvz = fmaf(imp, nz, cvz);
            }
        }

        px[i] = cpx; py[i] = cpy; pz[i] = cpz;
        vx[i] = cvx; vy[i] = cvy; vz[i] = cvz;
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef void (*col_fn)(
    float *, float *, float *, float *, float *, float *,
    uint64_t, float, float, float, float, float, float, float, float, float
);

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float randf(uint32_t *s, float lo, float hi) {
    return lo + (float)(xorshift32(s) & 0xFFFFFF) / (float)0x1000000 * (hi - lo);
}

static void init_scene(
    float *px, float *py, float *pz,
    float *vx, float *vy, float *vz,
    uint64_t n, float spread
) {
    uint32_t seed = 0x12345678u;
    for (uint64_t i = 0; i < n; i++) {
        px[i] = randf(&seed, -spread, spread);
        py[i] = randf(&seed, 0.1f, spread * 1.5f);
        pz[i] = randf(&seed, -spread, spread);
        vx[i] = randf(&seed, -4.0f, 4.0f);
        vy[i] = randf(&seed, -6.0f, 2.0f);
        vz[i] = randf(&seed, -4.0f, 4.0f);
    }
}

static double run_case(
    const char *label,
    col_fn fn,
    uint64_t n,
    int iters,
    float spread,
    float radius,
    double *sum_out
) {
    size_t bytes = n * sizeof(float);
    float *px = aligned_alloc(64, bytes);
    float *py = aligned_alloc(64, bytes);
    float *pz = aligned_alloc(64, bytes);
    float *vx = aligned_alloc(64, bytes);
    float *vy = aligned_alloc(64, bytes);
    float *vz = aligned_alloc(64, bytes);

    init_scene(px, py, pz, vx, vy, vz, n, spread);
    for (int w = 0; w < 3; w++) {
        fn(px, py, pz, vx, vy, vz, n, 0.016f, -9.81f, 0.998f, 0.75f, 0.92f, 0.0f, 2.0f, 0.0f, radius);
    }

    double best_ms = 1e30;
    double sum = 0.0;
    for (int r = 0; r < 5; r++) {
        init_scene(px, py, pz, vx, vy, vz, n, spread);
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            fn(px, py, pz, vx, vy, vz, n, 0.016f, -9.81f, 0.998f, 0.75f, 0.92f, 0.0f, 2.0f, 0.0f, radius);
        }
        double dt_ms = now_ms() - t0;
        if (dt_ms < best_ms) best_ms = dt_ms;
        sum = 0.0;
        for (uint64_t i = 0; i < n; i++) sum += (double)px[i] + (double)py[i] + (double)pz[i];
    }

    *sum_out = sum;
    double mp_per_sec = ((double)n * (double)iters / (best_ms * 1e-3)) * 1e-6;
    printf("  %-26s : %7.3f ms  (%7.1f M particles/sec)  [sum=%.2f]\n",
           label, best_ms, mp_per_sec, sum);

    free(px); free(py); free(pz);
    free(vx); free(vy); free(vz);
    return best_ms;
}

int main(void) {
    struct { const char *name; uint64_t n; int iters; float spread; float radius; } cases[] = {
        { "Sparse collision (~5% hit, N=32,768 x 300)", 32768, 300, 8.0f, 2.2f },
        { "Dense collision (~45% hit, N=32,768 x 300)", 32768, 300, 3.2f, 2.6f },
    };

    for (int c = 0; c < 2; c++) {
        printf("\n=== %s ===\n", cases[c].name);
        double s_n = 0, s_t = 0, s_l1 = 0, s_l2 = 0, s_l3 = 0;
        double t_n  = run_case("C naive (clang -O3)",       c_naive_collision,  cases[c].n, cases[c].iters, cases[c].spread, cases[c].radius, &s_n);
        double t_t  = run_case("C restrict+align (-O3)",    c_tuned_collision,  cases[c].n, cases[c].iters, cases[c].spread, cases[c].radius, &s_t);
        double t_l1 = run_case("Lane v1 (pure branchless)", lane_v1_branchless, cases[c].n, cases[c].iters, cases[c].spread, cases[c].radius, &s_l1);
        double t_l2 = run_case("Lane v2 (hybrid any-skip)", lane_v2_hybrid_skip,cases[c].n, cases[c].iters, cases[c].spread, cases[c].radius, &s_l2);
        double t_l3 = run_case("Lane v3 (AI spill-tuned)",  lane_v3_wrapper,    cases[c].n, cases[c].iters, cases[c].spread, cases[c].radius, &s_l3);
        double best_lane = t_l1;
        if (t_l2 < best_lane) best_lane = t_l2;
        if (t_l3 < best_lane) best_lane = t_l3;
        printf("  Best Lane speedup -> vs C naive: %.2fx | vs C tuned: %.2fx\n",
               t_n / best_lane, t_t / best_lane);
        printf("  Relative checksum diff (Lane v3 vs C tuned): %.2e\n",
               fabs(s_l3 - s_t) / (fabs(s_t) + 1.0));
    }
    return 0;
}
