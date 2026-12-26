#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct __attribute__((aligned(32))) {
    float t;
    int32_t idx;
} HitResult;

extern void lane_ray_v1_branchless(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v2_any_skip(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v3_packet4(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    const float *rdx, const float *rdy, const float *rdz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v4_packet4_nospill(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    const float *rdx, const float *rdy, const float *rdz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v5_avx512_any_skip(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v6_avx512_packet4(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    const float *rdx, const float *rdy, const float *rdz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v7_avx512_packet8(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    const float *rdx, const float *rdy, const float *rdz,
    float t_min, float t_max,
    HitResult *out
);

extern void lane_ray_v8_avx512_pkt32(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    const float *rdx, const float *rdy, const float *rdz,
    float t_min, float t_max,
    HitResult *out
);

__attribute__((noinline))
static void c_ray_naive(
    const float *sx, const float *sy, const float *sz, const float *sr2,
    uint64_t count,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    HitResult *out
) {
    float best_t = t_max;
    int32_t best_idx = -1;
    for (uint64_t i = 0; i < count; i++) {
        float cox = sx[i] - ox;
        float coy = sy[i] - oy;
        float coz = sz[i] - oz;
        float b = cox * dx + coy * dy + coz * dz;
        float c = cox * cox + coy * coy + coz * coz - sr2[i];
        float disc = b * b - c;
        if (disc >= 0.0f) {
            float t = b - sqrtf(disc);
            if (t > t_min && t < best_t) {
                best_t = t;
                best_idx = (int32_t)i;
            }
        }
    }
    out->t = best_t;
    out->idx = best_idx;
}

__attribute__((noinline))
static void c_ray_tuned(
    const float *restrict sx_, const float *restrict sy_,
    const float *restrict sz_, const float *restrict sr2_,
    uint64_t count,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    HitResult *restrict out
) {
    const float *sx = __builtin_assume_aligned(sx_, 32);
    const float *sy = __builtin_assume_aligned(sy_, 32);
    const float *sz = __builtin_assume_aligned(sz_, 32);
    const float *sr2 = __builtin_assume_aligned(sr2_, 32);
    float best_t = t_max;
    int32_t best_idx = -1;
    for (uint64_t i = 0; i < count; i++) {
        float cox = sx[i] - ox;
        float coy = sy[i] - oy;
        float coz = sz[i] - oz;
        float b = fmaf(cox, dx, fmaf(coy, dy, coz * dz));
        float c = fmaf(cox, cox, fmaf(coy, coy, fmaf(coz, coz, -sr2[i])));
        float disc = fmaf(b, b, -c);
        if (disc >= 0.0f) {
            float t = b - sqrtf(disc);
            if (t > t_min && t < best_t) {
                best_t = t;
                best_idx = (int32_t)i;
            }
        }
    }
    out->t = best_t;
    out->idx = best_idx;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float randf(uint32_t *s, float lo, float hi) {
    return lo + (float)(xorshift32(s) & 0xFFFFFF) / (float)0x1000000 * (hi - lo);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef void (*ray_fn)(
    const float *, const float *, const float *, const float *,
    uint64_t, float, float, float, float, float, float, float, float, HitResult *
);

static double bench_rays(
    const char *label,
    ray_fn fn,
    const float *sx, const float *sy, const float *sz, const float *sr2, uint64_t n_spheres,
    const float *rdx, const float *rdy, const float *rdz, int n_rays,
    int64_t *id_sum_out, double *t_sum_out
) {
    HitResult hr;
    // Warmup
    for (int r = 0; r < 64; r++) {
        fn(sx, sy, sz, sr2, n_spheres, 0.0f, 0.0f, -20.0f, rdx[r], rdy[r], rdz[r], 0.001f, 1e6f, &hr);
    }

    double best_ms = 1e30;
    int64_t id_sum = 0;
    double t_sum = 0.0;
    for (int rep = 0; rep < 5; rep++) {
        id_sum = 0;
        t_sum = 0.0;
        double t0 = now_ms();
        for (int r = 0; r < n_rays; r++) {
            fn(sx, sy, sz, sr2, n_spheres, 0.0f, 0.0f, -20.0f, rdx[r], rdy[r], rdz[r], 0.001f, 1e6f, &hr);
            id_sum += hr.idx;
            if (hr.idx >= 0) t_sum += (double)hr.t;
        }
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
    }

    *id_sum_out = id_sum;
    *t_sum_out = t_sum;
    double tests = (double)n_spheres * (double)n_rays;
    double gtests_sec = (tests / (best_ms * 1e-3)) * 1e-9;
    printf("  %-28s : %7.3f ms  (%5.2f G ray-sphere/sec)  [ids=%lld, t=%.2f]\n",
           label, best_ms, gtests_sec, (long long)id_sum, t_sum);
    return best_ms;
}

typedef void (*packet4_fn)(
    const float *, const float *, const float *, const float *,
    uint64_t, float, float, float, const float *, const float *, const float *,
    float, float, HitResult *
);

static double bench_packet(
    const char *label,
    packet4_fn fn,
    int pkt_size,
    const float *sx, const float *sy, const float *sz, const float *sr2, uint64_t n_spheres,
    const float *rdx, const float *rdy, const float *rdz, int n_rays,
    int64_t *id_sum_out, double *t_sum_out
) {
    HitResult hr[32];
    for (int r = 0; r < 64; r += pkt_size) {
        fn(sx, sy, sz, sr2, n_spheres, 0.0f, 0.0f, -20.0f, rdx + r, rdy + r, rdz + r, 0.001f, 1e6f, hr);
    }

    double best_ms = 1e30;
    int64_t id_sum = 0;
    double t_sum = 0.0;
    for (int rep = 0; rep < 5; rep++) {
        id_sum = 0;
        t_sum = 0.0;
        double t0 = now_ms();
        for (int r = 0; r < n_rays; r += pkt_size) {
            fn(sx, sy, sz, sr2, n_spheres, 0.0f, 0.0f, -20.0f, rdx + r, rdy + r, rdz + r, 0.001f, 1e6f, hr);
            for (int k = 0; k < pkt_size; k++) {
                id_sum += hr[k].idx;
                if (hr[k].idx >= 0) t_sum += (double)hr[k].t;
            }
        }
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
    }

    *id_sum_out = id_sum;
    *t_sum_out = t_sum;
    double tests = (double)n_spheres * (double)n_rays;
    double gtests_sec = (tests / (best_ms * 1e-3)) * 1e-9;
    printf("  %-28s : %7.3f ms  (%5.2f G ray-sphere/sec)  [ids=%lld, t=%.2f]\n",
           label, best_ms, gtests_sec, (long long)id_sum, t_sum);
    return best_ms;
}

int main(void) {
    const uint64_t n_spheres = 4096;
    const int n_rays = 2048;

    float *sx  = aligned_alloc(64, n_spheres * sizeof(float));
    float *sy  = aligned_alloc(64, n_spheres * sizeof(float));
    float *sz  = aligned_alloc(64, n_spheres * sizeof(float));
    float *sr2 = aligned_alloc(64, n_spheres * sizeof(float));

    uint32_t seed = 0xDEADBEEFu;
    for (uint64_t i = 0; i < n_spheres; i++) {
        sx[i] = randf(&seed, -25.0f, 25.0f);
        sy[i] = randf(&seed, -25.0f, 25.0f);
        sz[i] = randf(&seed, 0.0f, 60.0f);
        float r = randf(&seed, 0.25f, 1.1f);
        sr2[i] = r * r;
    }

    float *rdx = malloc(n_rays * sizeof(float));
    float *rdy = malloc(n_rays * sizeof(float));
    float *rdz = malloc(n_rays * sizeof(float));
    for (int r = 0; r < n_rays; r++) {
        float x = randf(&seed, -0.7f, 0.7f);
        float y = randf(&seed, -0.7f, 0.7f);
        float z = 1.0f;
        float inv = 1.0f / sqrtf(x * x + y * y + z * z);
        rdx[r] = x * inv; rdy[r] = y * inv; rdz[r] = z * inv;
    }

    printf("\n=== Ray-Spheres Raycasting (4,096 spheres x 2,048 rays = 8.4M tests) ===\n");
    int64_t id_n = 0, id_t = 0, id_v1 = 0, id_v2 = 0, id_v3 = 0, id_v4 = 0, id_v5 = 0, id_v6 = 0, id_v7 = 0, id_v8 = 0;
    double ts_n = 0, ts_t = 0, ts_v1 = 0, ts_v2 = 0, ts_v3 = 0, ts_v4 = 0, ts_v5 = 0, ts_v6 = 0, ts_v7 = 0, ts_v8 = 0;
    double t_n  = bench_rays("C naive (clang -O3)",           c_ray_naive,                 sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_n,  &ts_n);
    double t_t  = bench_rays("C restrict+align (-O3)",        c_ray_tuned,                 sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_t,  &ts_t);
    double t_v1 = bench_rays("Lane v1 (AVX2 branchless)",     lane_ray_v1_branchless,      sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v1, &ts_v1);
    double t_v2 = bench_rays("Lane v2 (AVX2 any-skip)",       lane_ray_v2_any_skip,        sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v2, &ts_v2);
    double t_v3 = bench_packet("Lane v3 (AVX2 4-ray pkt)",    lane_ray_v3_packet4,      4, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v3, &ts_v3);
    double t_v4 = bench_packet("Lane v4 (AVX2 4-ray tuned)",  lane_ray_v4_packet4_nospill, 4, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v4, &ts_v4);
    double t_v5 = bench_rays("Lane v5 (AVX512 f32x16 1-ray)", lane_ray_v5_avx512_any_skip, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v5, &ts_v5);
    double t_v6 = bench_packet("Lane v6 (AVX512 4-ray pkt)",  lane_ray_v6_avx512_packet4, 4, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v6, &ts_v6);
    double t_v7 = bench_packet("Lane v7 (AVX512 8-ray pkt)",  lane_ray_v7_avx512_packet8, 8, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v7, &ts_v7);
    double t_v8 = bench_packet("Lane v8 (AVX512 32-ray pkt)", lane_ray_v8_avx512_pkt32,   32, sx, sy, sz, sr2, n_spheres, rdx, rdy, rdz, n_rays, &id_v8, &ts_v8);
    double best = t_v1;
    if (t_v2 < best) best = t_v2;
    if (t_v3 < best) best = t_v3;
    if (t_v4 < best) best = t_v4;
    if (t_v5 < best) best = t_v5;
    if (t_v6 < best) best = t_v6;
    if (t_v7 < best) best = t_v7;
    if (t_v8 < best) best = t_v8;
    int exact = (id_t == id_v1 && id_t == id_v2 && id_t == id_v3 && id_t == id_v4 &&
                 id_t == id_v5 && id_t == id_v6 && id_t == id_v7 && id_t == id_v8);
    printf("  Best Lane speedup -> vs C naive: %.2fx | vs C tuned: %.2fx | id_match=%s\n",
           t_n / best, t_t / best, exact ? "EXACT" : "DIFF");

    free(sx); free(sy); free(sz); free(sr2);
    free(rdx); free(rdy); free(rdz);
    return 0;
}
