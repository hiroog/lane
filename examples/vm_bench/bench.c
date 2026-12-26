#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern int64_t lane_vm_switch(const uint8_t *code, int64_t init_acc);
extern int64_t lane_vm_musttail(const uint8_t *code, int64_t init_acc);
extern int64_t lane_vm_musttail_reg(const uint8_t *code, int64_t init_acc);

__attribute__((noinline))
static int64_t c_vm_switch(const uint8_t *code, int64_t init_acc) {
    uint64_t pc = 0;
    int64_t acc = init_acc;
    for (;;) {
        uint8_t op = code[pc];
        switch (op) {
            case 0: return acc;
            case 1: acc = (int64_t)((uint64_t)acc + (uint64_t)code[pc + 1]); pc += 2; break;
            case 2: acc = (int64_t)((uint64_t)acc - (uint64_t)code[pc + 1]); pc += 2; break;
            case 3: acc = (int64_t)((uint64_t)acc * (uint64_t)code[pc + 1]); pc += 2; break;
            case 4: acc = acc ^ (int64_t)code[pc + 1]; pc += 2; break;
            case 5: acc = (int64_t)((uint64_t)acc << (code[pc + 1] & 7)); pc += 2; break;
            case 6: acc = acc >> (code[pc + 1] & 7); pc += 2; break;
            case 7: acc = (int64_t)((uint64_t)acc * 33ULL) ^ (int64_t)code[pc + 1]; pc += 2; break;
            default: __builtin_unreachable();
        }
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef int64_t (*vm_fn)(const uint8_t *, int64_t);

static uint8_t *make_program(size_t n_ops, int patterned) {
    uint8_t *code = malloc(n_ops * 2 + 2);
    uint32_t s = 0xCAFEBABEu;
    // Realistic bytecode has common opcode bigrams (e.g. ADD->MUL->XOR->ROTMIX)
    // where per-handler indirect branches shine in CPU BTB predictors!
    static const uint8_t motif[] = { 1, 3, 4, 7, 2, 5, 6, 1, 7, 4, 3, 2 };
    for (size_t i = 0; i < n_ops; i++) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        uint8_t op;
        if (patterned) {
            op = motif[i % (sizeof(motif) / sizeof(motif[0]))];
        } else {
            op = (uint8_t)(1 + (s % 7));
        }
        uint8_t imm = (uint8_t)(1 + ((s >> 8) & 127));
        code[i * 2] = op;
        code[i * 2 + 1] = imm;
    }
    code[n_ops * 2] = 0;
    code[n_ops * 2 + 1] = 0;
    return code;
}

static double bench_vm(const char *label, vm_fn fn, const uint8_t *code, size_t n_ops, int iters, int64_t *res_out) {
    volatile int64_t sink = fn(code, 42);
    (void)sink;
    double best_ms = 1e30;
    int64_t res = 0;
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            res = fn(code, 42 + it);
        }
        double dt = now_ms() - t0;
        if (dt < best_ms) best_ms = dt;
    }
    *res_out = res;
    double mops = ((double)n_ops * (double)iters / (best_ms * 1e-3)) * 1e-6;
    printf("  %-26s : %7.3f ms  (%7.1f M ops/sec)  [acc=%lld]\n",
           label, best_ms, mops, (long long)res);
    return best_ms;
}

int main(void) {
    const size_t n_ops = 50000;
    const int iters = 200;

    for (int mode = 0; mode < 2; mode++) {
        const char *title = mode == 0
            ? "Structured bytecode (BTB-friendly, 50k ops x 200)"
            : "Random bytecode (unpredictable, 50k ops x 200)";
        uint8_t *code = make_program(n_ops, mode == 0);
        printf("\n=== %s ===\n", title);
        int64_t r_c = 0, r_sw = 0, r_tc = 0, r_rt = 0;
        double t_c  = bench_vm("C switch (clang -O3)",       c_vm_switch,          code, n_ops, iters, &r_c);
        double t_sw = bench_vm("Lane switch",                lane_vm_switch,       code, n_ops, iters, &r_sw);
        double t_tc = bench_vm("Lane musttail (struct Vm)",  lane_vm_musttail,     code, n_ops, iters, &r_tc);
        double t_rt = bench_vm("Lane musttail (reg-pinned)", lane_vm_musttail_reg, code, n_ops, iters, &r_rt);
        printf("  Lane reg-musttail speedup vs C switch: %.2fx | match=%s\n",
               t_c / t_rt, (r_c == r_sw && r_c == r_tc && r_c == r_rt) ? "EXACT" : "MISMATCH");
        free(code);
    }
    return 0;
}
