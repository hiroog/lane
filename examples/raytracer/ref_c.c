// Equivalent C99 Reference 3D Raytracer (compiled with clang -O3 -march=native)
// Renders the exact same 1280x720 4xAA, 64-sphere, 4-bounce scene as examples/raytracer/*.lane

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

typedef struct __attribute__((aligned(64))) {
    float *sx, *sy, *sz, *sr2;
    float *mr, *mg, *mb, *mrefl;
    uint64_t count;
} Scene;

typedef struct { float r, g, b; } Rgb;
typedef struct { float t; int32_t idx; } HitInfo;

static inline void set_sphere(
    Scene *s, uint64_t idx,
    float x, float y, float z, float r,
    float cr, float cg, float cb, float refl
) {
    s->sx[idx] = x; s->sy[idx] = y; s->sz[idx] = z; s->sr2[idx] = r * r;
    s->mr[idx] = cr; s->mg[idx] = cg; s->mb[idx] = cb; s->mrefl[idx] = refl;
}

static Scene scene_create(void) {
    uint64_t count = 64;
    size_t bytes = count * sizeof(float);
    Scene s = {
        aligned_alloc(64, bytes), aligned_alloc(64, bytes),
        aligned_alloc(64, bytes), aligned_alloc(64, bytes),
        aligned_alloc(64, bytes), aligned_alloc(64, bytes),
        aligned_alloc(64, bytes), aligned_alloc(64, bytes),
        count
    };
    set_sphere(&s, 0,  0.0f,  1.6f,  0.0f, 1.6f,  0.95f, 0.96f, 0.99f, 0.85f);
    set_sphere(&s, 1, -3.2f,  1.15f, 0.8f, 1.15f, 0.95f, 0.24f, 0.22f, 0.35f);
    set_sphere(&s, 2,  3.1f,  1.15f, 0.6f, 1.15f, 0.16f, 0.65f, 0.98f, 0.55f);
    set_sphere(&s, 3,  1.6f,  0.85f, -2.6f, 0.85f, 0.98f, 0.76f, 0.18f, 0.65f);

    for (uint64_t k = 0; k < 20; k++) {
        float angle = (float)k * 0.314159265f;
        float x = cosf(angle) * 5.4f;
        float z = sinf(angle) * 5.4f;
        float r = 0.42f + 0.12f * sinf(angle * 3.0f);
        float cr = 0.5f + 0.45f * sinf(angle + 0.0f);
        float cg = 0.5f + 0.45f * sinf(angle + 2.094f);
        float cb = 0.5f + 0.45f * sinf(angle + 4.188f);
        float refl = ((k & 1) == 0) ? 0.50f : 0.18f;
        set_sphere(&s, 4 + k, x, r, z, r, cr, cg, cb, refl);
    }
    for (uint64_t k = 0; k < 40; k++) {
        float kf = (float)k;
        float angle = kf * 0.47f;
        float dist = 7.2f + kf * 0.28f;
        float x = cosf(angle) * dist;
        float z = sinf(angle) * dist - 1.5f;
        float r = 0.35f + 0.25f * fabsf(sinf(kf * 0.73f));
        float float_h = ((k & 3) == 0) ? (1.3f + 0.7f * sinf(kf)) : 0.0f;
        float cr = 0.45f + 0.50f * cosf(kf * 0.41f);
        float cg = 0.45f + 0.50f * sinf(kf * 0.63f + 1.0f);
        float cb = 0.45f + 0.50f * cosf(kf * 0.87f + 2.0f);
        float refl = ((k & 3) == 0) ? 0.72f : 0.22f;
        set_sphere(&s, 24 + k, x, r + float_h, z, r, cr, cg, cb, refl);
    }
    return s;
}

static inline float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }
static inline int32_t floor_i32(float x) { int32_t ix = (int32_t)x; return x < (float)ix ? ix - 1 : ix; }

static inline HitInfo trace_closest(const Scene *restrict s, float ox, float oy, float oz, float dx, float dy, float dz) {
    float best_t = 1.0e6f;
    int32_t best_idx = -2;
    if (dy < -1.0e-5f) {
        float tg = -oy / dy;
        if (tg > 0.001f && tg < best_t) { best_t = tg; best_idx = -1; }
    }
    const float *restrict sx = __builtin_assume_aligned(s->sx, 32);
    const float *restrict sy = __builtin_assume_aligned(s->sy, 32);
    const float *restrict sz = __builtin_assume_aligned(s->sz, 32);
    const float *restrict sr2 = __builtin_assume_aligned(s->sr2, 32);
    uint64_t count = s->count;
    for (uint64_t i = 0; i < count; i++) {
        float cox = sx[i] - ox, coy = sy[i] - oy, coz = sz[i] - oz;
        float b = fmaf(cox, dx, fmaf(coy, dy, coz * dz));
        float c = fmaf(cox, cox, fmaf(coy, coy, fmaf(coz, coz, -sr2[i])));
        float disc = fmaf(b, b, -c);
        if (disc >= 0.0f) {
            float t = b - sqrtf(disc);
            if (t > 0.001f && t < best_t) { best_t = t; best_idx = (int32_t)i; }
        }
    }
    return (HitInfo){ best_t, best_idx };
}

static inline int trace_shadow_any(const Scene *restrict s, float ox, float oy, float oz, float dx, float dy, float dz) {
    const float *restrict sx = __builtin_assume_aligned(s->sx, 32);
    const float *restrict sy = __builtin_assume_aligned(s->sy, 32);
    const float *restrict sz = __builtin_assume_aligned(s->sz, 32);
    const float *restrict sr2 = __builtin_assume_aligned(s->sr2, 32);
    uint64_t count = s->count;
    for (uint64_t i = 0; i < count; i++) {
        float cox = sx[i] - ox, coy = sy[i] - oy, coz = sz[i] - oz;
        float b = fmaf(cox, dx, fmaf(coy, dy, coz * dz));
        float c = fmaf(cox, cox, fmaf(coy, coy, fmaf(coz, coz, -sr2[i])));
        float disc = fmaf(b, b, -c);
        if (disc >= 0.0f && b > 0.0f) {
            float t = b - sqrtf(disc);
            if (t > 0.002f) return 1;
        }
    }
    return 0;
}

static inline Rgb sky_color(float dy, float lx, float ly, float lz, float dx, float dz) {
    float t = clamp01(dy * 0.5f + 0.5f), inv_t = 1.0f - t;
    float r = inv_t * 0.92f + t * 0.14f;
    float g = inv_t * 0.78f + t * 0.34f;
    float b = inv_t * 0.68f + t * 0.78f;
    float sun_dot = fmaxf(dx * lx + dy * ly + dz * lz, 0.0f);
    float s2 = sun_dot * sun_dot, s4 = s2 * s2, s16 = s4 * s4 * s4 * s4;
    float glow = s16 * s16 * 1.4f;
    return (Rgb){ r + glow, g + glow * 0.85f, b + glow * 0.55f };
}

static inline Rgb shade_ray(const Scene *restrict s, float ox, float oy, float oz, float dx, float dy, float dz) {
    const float lx = 0.53452248f, ly = 0.74833148f, lz = 0.39554664f;
    float acc_r = 0, acc_g = 0, acc_b = 0;
    float att_r = 1, att_g = 1, att_b = 1;
    for (int bounce = 0; bounce < 4; bounce++) {
        HitInfo hit = trace_closest(s, ox, oy, oz, dx, dy, dz);
        if (hit.idx == -2) {
            Rgb sky = sky_color(dy, lx, ly, lz, dx, dz);
            acc_r += att_r * sky.r; acc_g += att_g * sky.g; acc_b += att_b * sky.b;
            break;
        }
        float px = fmaf(dx, hit.t, ox), py = fmaf(dy, hit.t, oy), pz = fmaf(dz, hit.t, oz);
        float nx = 0, ny = 1, nz = 0, base_r, base_g, base_b, refl;
        if (hit.idx == -1) {
            int is_light = ((floor_i32(px * 0.65f) ^ floor_i32(pz * 0.65f)) & 1) == 0;
            base_r = is_light ? 0.86f : 0.16f;
            base_g = is_light ? 0.84f : 0.19f;
            base_b = is_light ? 0.80f : 0.24f;
            refl   = is_light ? 0.22f : 0.32f;
        } else {
            uint64_t id = (uint64_t)hit.idx;
            float gx = px - s->sx[id], gy = py - s->sy[id], gz = pz - s->sz[id];
            float inv_len = 1.0f / sqrtf(fmaf(gx, gx, fmaf(gy, gy, gz * gz)));
            nx = gx * inv_len; ny = gy * inv_len; nz = gz * inv_len;
            base_r = s->mr[id]; base_g = s->mg[id]; base_b = s->mb[id]; refl = s->mrefl[id];
        }
        float sox = fmaf(nx, 0.002f, px), soy = fmaf(ny, 0.002f, py), soz = fmaf(nz, 0.002f, pz);
        int in_shadow = trace_shadow_any(s, sox, soy, soz, lx, ly, lz);
        float ndotl = fmaxf(fmaf(nx, lx, fmaf(ny, ly, nz * lz)), 0.0f);
        float diff = in_shadow ? 0.0f : ndotl;
        float hemi = 0.5f * ny + 0.5f;
        float lit_r = base_r * (0.14f * hemi + 0.06f + diff * 1.15f);
        float lit_g = base_g * (0.18f * hemi + 0.06f + diff * 1.08f);
        float lit_b = base_b * (0.26f * hemi + 0.07f + diff * 0.96f);
        if (!in_shadow && ndotl > 0.0f) {
            float hx = lx - dx, hy = ly - dy, hz = lz - dz;
            float hinv = 1.0f / sqrtf(fmaf(hx, hx, fmaf(hy, hy, hz * hz)));
            float ndoth = fmaxf(fmaf(nx, hx * hinv, fmaf(ny, hy * hinv, nz * hz * hinv)), 0.0f);
            float p2 = ndoth * ndoth, p4 = p2 * p2, p8 = p4 * p4, p32 = p8 * p8 * p8 * p8;
            float spec = p32 * (0.35f + refl * 0.85f);
            lit_r += spec; lit_g += spec * 0.96f; lit_b += spec * 0.90f;
        }
        float fog = clamp01(1.0f - hit.t * 0.011f), fog_inv = 1.0f - fog;
        Rgb sky_fog = sky_color(fmaxf(dy, 0.05f), lx, ly, lz, dx, dz);
        lit_r = fmaf(lit_r, fog, sky_fog.r * fog_inv);
        lit_g = fmaf(lit_g, fog, sky_fog.g * fog_inv);
        lit_b = fmaf(lit_b, fog, sky_fog.b * fog_inv);

        float ndotv = clamp01(-(dx * nx + dy * ny + dz * nz));
        float om = 1.0f - ndotv;
        float fresnel = refl + (1.0f - refl) * (om * om * om * om) * 0.45f;
        float eff_refl = fresnel * fog, keep = 1.0f - eff_refl;
        acc_r += att_r * keep * lit_r; acc_g += att_g * keep * lit_g; acc_b += att_b * keep * lit_b;
        if (eff_refl < 0.03f) break;
        att_r *= eff_refl * (0.35f + 0.65f * base_r);
        att_g *= eff_refl * (0.35f + 0.65f * base_g);
        att_b *= eff_refl * (0.35f + 0.65f * base_b);
        float two_dn = 2.0f * fmaf(dx, nx, fmaf(dy, ny, dz * nz));
        dx -= two_dn * nx; dy -= two_dn * ny; dz -= two_dn * nz;
        ox = sox; oy = soy; oz = soz;
    }
    return (Rgb){ acc_r, acc_g, acc_b };
}

__attribute__((noinline))
static void render_rows_c(
    const Scene *restrict s, uint64_t width, uint64_t height,
    uint64_t y_start, uint64_t y_end, uint8_t *restrict fb
) {
    const float cam_x = 0.0f, cam_y = 3.2f, cam_z = -9.2f;
    const float fwd_y = -0.2325711f, fwd_z = 0.9725794f;
    const float up_y  =  0.9725794f, up_z  = 0.2325711f;
    const float wf = (float)width, hf = (float)height, aspect = wf / hf, fov_scale = 0.62f;
    for (uint64_t y = y_start; y < y_end; y++) {
        uint64_t row_off = y * width * 3;
        for (uint64_t x = 0; x < width; x++) {
            float sr = 0, sg = 0, sb = 0;
            for (int sy_i = 0; sy_i < 2; sy_i++) {
                for (int sx_i = 0; sx_i < 2; sx_i++) {
                    float ox_sub = sx_i == 0 ? 0.25f : 0.75f;
                    float oy_sub = sy_i == 0 ? 0.25f : 0.75f;
                    float u = (((float)x + ox_sub) / wf * 2.0f - 1.0f) * aspect * fov_scale;
                    float v = (1.0f - ((float)y + oy_sub) / hf * 2.0f) * fov_scale;
                    float rdx = u, rdy = fmaf(v, up_y, fwd_y), rdz = fmaf(v, up_z, fwd_z);
                    float inv_l = 1.0f / sqrtf(fmaf(rdx, rdx, fmaf(rdy, rdy, rdz * rdz)));
                    Rgb c = shade_ray(s, cam_x, cam_y, cam_z, rdx * inv_l, rdy * inv_l, rdz * inv_l);
                    sr += c.r; sg += c.g; sb += c.b;
                }
            }
            float ar = sr * 0.25f, ag = sg * 0.25f, ab = sb * 0.25f;
            uint64_t pidx = row_off + x * 3;
            fb[pidx]     = (uint8_t)(sqrtf(clamp01(ar / (1.0f + ar * 0.35f))) * 255.0f);
            fb[pidx + 1] = (uint8_t)(sqrtf(clamp01(ag / (1.0f + ag * 0.35f))) * 255.0f);
            fb[pidx + 2] = (uint8_t)(sqrtf(clamp01(ab / (1.0f + ab * 0.35f))) * 255.0f);
        }
    }
}

typedef struct {
    _Alignas(64) atomic_uint_fast64_t next_row;
    const Scene *s;
    uint8_t *fb;
    uint64_t w, h, strip;
} CJob;

static void *c_worker(void *arg) {
    CJob *job = (CJob *)arg;
    for (;;) {
        uint64_t y0 = atomic_fetch_add_explicit(&job->next_row, job->strip, memory_order_relaxed);
        if (y0 >= job->h) break;
        uint64_t y1 = y0 + job->strip;
        if (y1 > job->h) y1 = job->h;
        render_rows_c(job->s, job->w, job->h, y0, y1, job->fb);
    }
    return NULL;
}

static void render_frame_c_mt(const Scene *s, uint64_t w, uint64_t h, uint8_t *fb, uint64_t nthreads) {
    CJob job;
    atomic_init(&job.next_row, 0);
    job.s = s; job.fb = fb; job.w = w; job.h = h; job.strip = 4;
    if (nthreads > 32) nthreads = 32;
    pthread_t tids[32];
    for (uint64_t t = 0; t + 1 < nthreads; t++) {
        pthread_create(&tids[t], NULL, c_worker, &job);
    }
    c_worker(&job);
    for (uint64_t t = 0; t + 1 < nthreads; t++) {
        pthread_join(tids[t], NULL);
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(void) {
    const uint64_t w = 1280, h = 720, fb_size = w * h * 3;
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    uint64_t ncpus = nc > 1 ? (uint64_t)nc : 1;
    Scene s = scene_create();
    uint8_t *fb = aligned_alloc(64, fb_size);

    double best_st = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now_ms();
        render_rows_c(&s, w, h, 0, h, fb);
        double dt = now_ms() - t0;
        if (dt < best_st) best_st = dt;
    }
    printf("C (1T -O3)           : %llux%llu (4xAA, 64 spheres, 4b) -> %6.2f ms (%5.2f FPS)\n",
           (unsigned long long)w, (unsigned long long)h, best_st, 1000.0 / best_st);

    render_frame_c_mt(&s, w, h, fb, ncpus); // warmup
    double best_mt = 1e30;
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        render_frame_c_mt(&s, w, h, fb, ncpus);
        double dt = now_ms() - t0;
        if (dt < best_mt) best_mt = dt;
    }
    printf("C (%lluT lock-free -O3): %llux%llu (4xAA, 64 spheres, 4b) -> %6.2f ms (%5.2f FPS)  [scaling=%.2fx]\n",
           (unsigned long long)ncpus, (unsigned long long)w, (unsigned long long)h,
           best_mt, 1000.0 / best_mt, best_st / best_mt);

    free(fb);
    free(s.sx); free(s.sy); free(s.sz); free(s.sr2);
    free(s.mr); free(s.mg); free(s.mb); free(s.mrefl);
    return 0;
}
