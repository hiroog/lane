#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct __attribute__((aligned(64))) {
    float nx0, ny0, nz0, d0;
    float nx1, ny1, nz1, d1;
    float nx2, ny2, nz2, d2;
    float nx3, ny3, nz3, d3;
    float nx4, ny4, nz4, d4;
    float nx5, ny5, nz5, d5;
} Frustum;

extern uint64_t lane_cull_v1_simd_bitmask(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

extern uint64_t lane_cull_v2_ai_fastpaths(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

extern uint64_t lane_cull_v3_branchless_compact(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

extern uint64_t lane_cull_v4_avx512_vpcompress(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

extern uint64_t lane_cull_v5_avx512_early_vpcompress(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

extern uint64_t lane_cull_v6_avx512_unroll2_vpcompress(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
);

__attribute__((noinline))
static uint64_t c_cull_naive(
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t count, const Frustum *f, uint32_t *out_ids
) {
    uint64_t out_cnt = 0;
    for (uint64_t i = 0; i < count; i++) {
        float x = cx[i], y = cy[i], z = cz[i], nr = -cr[i];
        if (x * f->nx0 + y * f->ny0 + z * f->nz0 + f->d0 < nr) continue;
        if (x * f->nx1 + y * f->ny1 + z * f->nz1 + f->d1 < nr) continue;
        if (x * f->nx2 + y * f->ny2 + z * f->nz2 + f->d2 < nr) continue;
        if (x * f->nx3 + y * f->ny3 + z * f->nz3 + f->d3 < nr) continue;
        if (x * f->nx4 + y * f->ny4 + z * f->nz4 + f->d4 < nr) continue;
        if (x * f->nx5 + y * f->ny5 + z * f->nz5 + f->d5 < nr) continue;
        out_ids[out_cnt++] = (uint32_t)i;
    }
    return out_cnt;
}

__attribute__((noinline))
static uint64_t c_cull_tuned(
    const float *restrict cx_, const float *restrict cy_,
    const float *restrict cz_, const float *restrict cr_,
    uint64_t count, const Frustum *restrict f, uint32_t *restrict out_ids
) {
    const float *cx = __builtin_assume_aligned(cx_, 32);
    const float *cy = __builtin_assume_aligned(cy_, 32);
    const float *cz = __builtin_assume_aligned(cz_, 32);
    const float *cr = __builtin_assume_aligned(cr_, 32);
    uint64_t out_cnt = 0;
    for (uint64_t i = 0; i < count; i++) {
        float x = cx[i], y = cy[i], z = cz[i], nr = -cr[i];
        int ok = 1;
        ok &= (fmaf(x, f->nx0, fmaf(y, f->ny0, fmaf(z, f->nz0, f->d0))) >= nr);
        ok &= (fmaf(x, f->nx1, fmaf(y, f->ny1, fmaf(z, f->nz1, f->d1))) >= nr);
        ok &= (fmaf(x, f->nx2, fmaf(y, f->ny2, fmaf(z, f->nz2, f->d2))) >= nr);
        ok &= (fmaf(x, f->nx3, fmaf(y, f->ny3, fmaf(z, f->nz3, f->d3))) >= nr);
        ok &= (fmaf(x, f->nx4, fmaf(y, f->ny4, fmaf(z, f->nz4, f->d4))) >= nr);
        ok &= (fmaf(x, f->nx5, fmaf(y, f->ny5, fmaf(z, f->nz5, f->d5))) >= nr);
        if (ok) {
            out_ids[out_cnt++] = (uint32_t)i;
        }
    }
    return out_cnt;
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

typedef uint64_t (*cull_fn)(
    const float *, const float *, const float *, const float *,
    uint64_t, const Frustum *, uint32_t *
);

static uint64_t hash_ids(const uint32_t *ids, uint64_t cnt) {
    uint64_t h = 1469598103934665603ULL;
    for (uint64_t i = 0; i < cnt; i++) {
        h ^= (uint64_t)ids[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static double bench_cull(
    const char *label,
    cull_fn fn,
    const float *cx, const float *cy, const float *cz, const float *cr,
    uint64_t n, const Frustum *f, uint32_t *out_ids, int iters,
    uint64_t *cnt_out, uint64_t *hash_out
) {
    uint64_t cnt = fn(cx, cy, cz, cr, n, f, out_ids);
    double best_ms = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            cnt = fn(cx, cy, cz, cr, n, f, out_ids);
        }
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
    }
    *cnt_out = cnt;
    *hash_out = hash_ids(out_ids, cnt);
    double me_sec = ((double)n * (double)iters / (best_ms * 1e-3)) * 1e-6;
    printf("  %-30s : %7.3f ms  (%7.1f M entities/sec)  [vis=%llu (%.1f%%)]\n",
           label, best_ms, me_sec, (unsigned long long)cnt, 100.0 * (double)cnt / (double)n);
    return best_ms;
}

static Frustum make_frustum(void) {
    // 90 deg FOV looking down +Z, near=1, far=120
    float inv_s2 = 0.70710678f;
    Frustum f = {
        /* Left   */  inv_s2,  0.0f,  inv_s2,  0.0f,
        /* Right  */ -inv_s2,  0.0f,  inv_s2,  0.0f,
        /* Bottom */  0.0f,  inv_s2,  inv_s2,  0.0f,
        /* Top    */  0.0f, -inv_s2,  inv_s2,  0.0f,
        /* Near   */  0.0f,  0.0f,    1.0f,   -1.0f,
        /* Far    */  0.0f,  0.0f,   -1.0f,  120.0f,
    };
    return f;
}

static void init_world(float *cx, float *cy, float *cz, float *cr, uint64_t n, int clustered) {
    uint32_t seed = 0x9E3779B9u;
    if (clustered) {
        // Spatially clustered chunks of 64 entities (realistic game scene / BVH leaves)
        for (uint64_t b = 0; b < n; b += 64) {
            float bx = randf(&seed, -180.0f, 180.0f);
            float by = randf(&seed, -120.0f, 120.0f);
            float bz = randf(&seed, -100.0f, 220.0f);
            for (uint64_t k = 0; k < 64 && b + k < n; k++) {
                cx[b + k] = bx + randf(&seed, -4.0f, 4.0f);
                cy[b + k] = by + randf(&seed, -4.0f, 4.0f);
                cz[b + k] = bz + randf(&seed, -4.0f, 4.0f);
                cr[b + k] = randf(&seed, 0.5f, 2.5f);
            }
        }
    } else {
        for (uint64_t i = 0; i < n; i++) {
            cx[i] = randf(&seed, -180.0f, 180.0f);
            cy[i] = randf(&seed, -120.0f, 120.0f);
            cz[i] = randf(&seed, -100.0f, 220.0f);
            cr[i] = randf(&seed, 0.5f, 2.5f);
        }
    }
}

int main(void) {
    const uint64_t n = 262144;
    const int iters = 100;
    Frustum f = make_frustum();

    float *cx = aligned_alloc(64, n * sizeof(float));
    float *cy = aligned_alloc(64, n * sizeof(float));
    float *cz = aligned_alloc(64, n * sizeof(float));
    float *cr = aligned_alloc(64, n * sizeof(float));
    uint32_t *out_ids = aligned_alloc(64, n * sizeof(uint32_t));

    for (int mode = 0; mode < 2; mode++) {
        const char *title = mode == 0
            ? "Clustered Open-World (262,144 entities x 100 frames)"
            : "Unclustered Random World (262,144 entities x 100 frames)";
        init_world(cx, cy, cz, cr, n, mode == 0);
        printf("\n=== %s ===\n", title);

        uint64_t cn = 0, ct = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0;
        uint64_t hn = 0, ht = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0, h5 = 0, h6 = 0;
        double t_n  = bench_cull("C naive (short-circuit)",       c_cull_naive,                           cx, cy, cz, cr, n, &f, out_ids, iters, &cn, &hn);
        double t_t  = bench_cull("C tuned (restrict+fmaf)",       c_cull_tuned,                           cx, cy, cz, cr, n, &f, out_ids, iters, &ct, &ht);
        double t_v1 = bench_cull("Lane v1 (AVX2 bitmask+ctz)",    lane_cull_v1_simd_bitmask,              cx, cy, cz, cr, n, &f, out_ids, iters, &c1, &h1);
        double t_v2 = bench_cull("Lane v2 (AVX2 AI fastpaths)",   lane_cull_v2_ai_fastpaths,              cx, cy, cz, cr, n, &f, out_ids, iters, &c2, &h2);
        double t_v3 = bench_cull("Lane v3 (AVX2 branchless)",     lane_cull_v3_branchless_compact,        cx, cy, cz, cr, n, &f, out_ids, iters, &c3, &h3);
        double t_v4 = bench_cull("Lane v4 (AVX512 vpcompressd)",  lane_cull_v4_avx512_vpcompress,         cx, cy, cz, cr, n, &f, out_ids, iters, &c4, &h4);
        double t_v5 = bench_cull("Lane v5 (AVX512 early+vpcomp)", lane_cull_v5_avx512_early_vpcompress,   cx, cy, cz, cr, n, &f, out_ids, iters, &c5, &h5);
        double t_v6 = bench_cull("Lane v6 (AVX512 2x vpcomp)",    lane_cull_v6_avx512_unroll2_vpcompress, cx, cy, cz, cr, n, &f, out_ids, iters, &c6, &h6);

        double best = t_v1;
        if (t_v2 < best) best = t_v2;
        if (t_v3 < best) best = t_v3;
        if (t_v4 < best) best = t_v4;
        if (t_v5 < best) best = t_v5;
        if (t_v6 < best) best = t_v6;
        int exact = (ct == c1 && ct == c2 && ct == c3 && ct == c4 && ct == c5 && ct == c6 &&
                     ht == h1 && ht == h2 && ht == h3 && ht == h4 && ht == h5 && ht == h6);
        printf("  Best Lane speedup -> vs C naive: %.2fx | vs C tuned: %.2fx | exact_list=%s\n",
               t_n / best, t_t / best, exact ? "EXACT" : "DIFF");
    }

    free(cx); free(cy); free(cz); free(cr); free(out_ids);
    return 0;
}
