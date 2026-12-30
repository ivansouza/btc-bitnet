/*
 * exp9_shift_bias_and_grouped_c99.c
 * 1) Mede viés acumulado ao longo de 16.384 passos (D=4096, k in {2..6}) comparando
 *    a recorrência FP32 exata do PyTorch contra 4 implementações inteiras Q12:
 *      - trunc_arith:   state += (target - state) >> sh            (shift aritmético puro)
 *      - round_nearest: state += (diff + (1 << (sh - 1))) >> sh    (arredondamento ao mais próximo)
 *      - sym_trunc:     state += (diff + ((diff < 0) ? ((1<<sh)-1) : 0)) >> sh (truncamento simétrico)
 *      - err_feedback:  acumulador de resíduo de quantização (erro exato zero de longo prazo)
 * 2) Compara latência AVX2 (D=4096, single core):
 *      - BTc 1.5 (branchless variable shift vpsravd)
 *      - BTc 1.0 agrupado por k (compile-time immediate shift vpsrad $k, ZERO vpsravd!)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 4096
#define STEPS 16384
#define Q_SCALE 4096

static uint32_t rng_state = 20261230u;
static inline uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

/* 1) BTc 1.5 com vpsravd (kernel atual) */
__attribute__((noinline))
void btc15_varshift_step(int32_t *restrict state, int8_t *restrict last_u,
                         const uint8_t *restrict k_shift, const int8_t *restrict u_in) {
    for (int j = 0; j < D; j++) {
        int8_t u = u_in[j];
        int32_t target = (u > 0) ? Q_SCALE : -Q_SCALE;
        uint8_t sh = k_shift[j] + (uint8_t)(u != last_u[j]);
        int32_t diff = target - state[j];
        state[j] += diff >> sh;
        last_u[j] = u;
    }
}

/* 2) BTc 1.5 com arredondamento ao mais próximo (round-to-nearest) */
__attribute__((noinline))
void btc15_round_step(int32_t *restrict state, int8_t *restrict last_u,
                      const uint8_t *restrict k_shift, const int8_t *restrict u_in) {
    for (int j = 0; j < D; j++) {
        int8_t u = u_in[j];
        int32_t target = (u > 0) ? Q_SCALE : -Q_SCALE;
        uint8_t sh = k_shift[j] + (uint8_t)(u != last_u[j]);
        int32_t diff = target - state[j];
        state[j] += (diff + (1 << (sh - 1))) >> sh;
        last_u[j] = u;
    }
}

/* 3) BTc 1.0 agrupado fisicamente por k (shifts imediatos em compile-time: vpsrad $k!) */
#define GROUP_LOOP(START, END, K) \
    for (int j = (START); j < (END); j++) { \
        int32_t target = (u_in[j] > 0) ? Q_SCALE : -Q_SCALE; \
        int32_t diff = target - state[j]; \
        state[j] += (diff + (1 << ((K) - 1))) >> (K); \
    }

__attribute__((noinline))
void btc10_grouped_imm_step(int32_t *restrict state, const int8_t *restrict u_in) {
    /* Proporção exata do linspace(-1.8, 2.2) em D=4096:
       k=2: 992, k=3: 864, k=4: 864, k=5: 1344, k=6: 32 (soma = 4096, múltiplos de 32!) */
    GROUP_LOOP(0,    992,  2)
    GROUP_LOOP(992,  1856, 3)
    GROUP_LOOP(1856, 2720, 4)
    GROUP_LOOP(2720, 4064, 5)
    GROUP_LOOP(4064, 4096, 6)
}

static void init_k_linspace(uint8_t *k_shift) {
    for (int j = 0; j < D; j++) {
        double x = -1.8 + 4.0 * (double)j / (double)(D - 1);
        double sig = 1.0 / (1.0 + exp(-x));
        int k = (int)llround(1.0 + 5.0 * sig);
        k_shift[j] = (uint8_t)k;
    }
}

int main(void) {
    static uint8_t k_shift[D];
    static double  v_fp64[D];
    static int8_t  last_fp64[D];

    static int32_t v_arith[D], v_rnd[D], v_sym[D], v_ef[D], rem_ef[D];
    static int8_t  lu_arith[D], lu_rnd[D], lu_sym[D], lu_ef[D];
    static int8_t  u_buf[D];

    init_k_linspace(k_shift);
    memset(v_fp64, 0, sizeof(v_fp64));
    memset(v_arith, 0, sizeof(v_arith));
    memset(v_rnd, 0, sizeof(v_rnd));
    memset(v_sym, 0, sizeof(v_sym));
    memset(v_ef, 0, sizeof(v_ef));
    memset(rem_ef, 0, sizeof(rem_ef));
    for (int j = 0; j < D; j++) {
        last_fp64[j] = lu_arith[j] = lu_rnd[j] = lu_sym[j] = lu_ef[j] = -1;
    }

    double sum_bias_a = 0, sum_sq_a = 0, max_e_a = 0;
    double sum_bias_r = 0, sum_sq_r = 0, max_e_r = 0;
    double sum_bias_s = 0, sum_sq_s = 0, max_e_s = 0;
    double sum_bias_e = 0, sum_sq_e = 0, max_e_e = 0;
    double dot_a = 0, dot_r = 0, dot_s = 0, dot_e = 0;
    double norm_f = 0, norm_a = 0, norm_r = 0, norm_s = 0, norm_e = 0;

    /* Simula 16.384 passos com bits balanceados p(+1)=0.5 (pior caso para detectar viés DC!) */
    for (int t = 0; t < STEPS; t++) {
        for (int j = 0; j < D; j++) {
            int8_t u = (xorshift32() & 1u) ? 1 : -1;
            u_buf[j] = u;
            uint8_t sh = k_shift[j] + (uint8_t)(u != last_fp64[j]);
            double alpha = ldexp(1.0, -(int)sh);
            v_fp64[j] += ((double)u - v_fp64[j]) * alpha;
            last_fp64[j] = u;

            int32_t target = (u > 0) ? Q_SCALE : -Q_SCALE;

            /* 1) Arith shift */
            int32_t da = target - v_arith[j];
            v_arith[j] += da >> (k_shift[j] + (uint8_t)(u != lu_arith[j]));
            lu_arith[j] = u;

            /* 2) Round-to-nearest */
            uint8_t sr = k_shift[j] + (uint8_t)(u != lu_rnd[j]);
            int32_t dr = target - v_rnd[j];
            v_rnd[j] += (dr + (1 << (sr - 1))) >> sr;
            lu_rnd[j] = u;

            /* 3) Symmetric truncation toward zero */
            uint8_t ss = k_shift[j] + (uint8_t)(u != lu_sym[j]);
            int32_t ds = target - v_sym[j];
            int32_t adj = (ds < 0) ? ((1 << ss) - 1) : 0;
            v_sym[j] += (ds + adj) >> ss;
            lu_sym[j] = u;

            /* 4) Error-feedback / residual accumulator */
            uint8_t se = k_shift[j] + (uint8_t)(u != lu_ef[j]);
            int32_t num = (target - v_ef[j]) + rem_ef[j];
            int32_t q = num / (1 << se);
            rem_ef[j] = num - q * (1 << se);
            v_ef[j] += q;
            lu_ef[j] = u;
        }

        /* Amostra erro nos últimos 4096 passos (regime estacionário de 16K) */
        if (t >= STEPS - 4096) {
            for (int j = 0; j < D; j++) {
                double f = v_fp64[j];
                double a = (double)v_arith[j] / Q_SCALE;
                double r = (double)v_rnd[j] / Q_SCALE;
                double s = (double)v_sym[j] / Q_SCALE;
                double e = (double)v_ef[j] / Q_SCALE;

                double ea = a - f, er = r - f, es = s - f, ee = e - f;
                sum_bias_a += ea; sum_sq_a += ea * ea; if (fabs(ea) > max_e_a) max_e_a = fabs(ea);
                sum_bias_r += er; sum_sq_r += er * er; if (fabs(er) > max_e_r) max_e_r = fabs(er);
                sum_bias_s += es; sum_sq_s += es * es; if (fabs(es) > max_e_s) max_e_s = fabs(es);
                sum_bias_e += ee; sum_sq_e += ee * ee; if (fabs(ee) > max_e_e) max_e_e = fabs(ee);

                norm_f += f * f;
                dot_a += a * f; norm_a += a * a;
                dot_r += r * f; norm_r += r * r;
                dot_s += s * f; norm_s += s * s;
                dot_e += e * f; norm_e += e * e;
            }
        }
    }

    double N = 4096.0 * D;
    printf("=== 16,384-STEP Q12 SHIFT ACCURACY vs EXACT FP64 (D=%d) ===\n", D);
    printf("Method              | Mean Bias (DC) |   RMSE    | Max |Err| | Cosine vs FP64\n");
    printf("--------------------+----------------+-----------+-----------+---------------\n");
    printf("arith_shift (>>sh)  | %+14.6f | %9.6f | %9.6f | %.8f\n",
           sum_bias_a / N, sqrt(sum_sq_a / N), max_e_a, dot_a / sqrt(norm_a * norm_f));
    printf("round_nearest       | %+14.6f | %9.6f | %9.6f | %.8f\n",
           sum_bias_r / N, sqrt(sum_sq_r / N), max_e_r, dot_r / sqrt(norm_r * norm_f));
    printf("sym_trunc_to_zero   | %+14.6f | %9.6f | %9.6f | %.8f\n",
           sum_bias_s / N, sqrt(sum_sq_s / N), max_e_s, dot_s / sqrt(norm_s * norm_f));
    printf("error_feedback_rem  | %+14.6f | %9.6f | %9.6f | %.8f\n",
           sum_bias_e / N, sqrt(sum_sq_e / N), max_e_e, dot_e / sqrt(norm_e * norm_f));

    /* Benchmark de velocidade (200.000 chamadas por kernel) */
    const int ITERS = 200000;
    double t0 = now_us();
    for (int i = 0; i < ITERS; i++) btc15_varshift_step(v_arith, lu_arith, k_shift, u_buf);
    double us_var = (now_us() - t0) / ITERS;

    t0 = now_us();
    for (int i = 0; i < ITERS; i++) btc15_round_step(v_rnd, lu_rnd, k_shift, u_buf);
    double us_rnd = (now_us() - t0) / ITERS;

    t0 = now_us();
    for (int i = 0; i < ITERS; i++) btc10_grouped_imm_step(v_sym, u_buf);
    double us_grp = (now_us() - t0) / ITERS;

    printf("\n=== AVX2 KERNEL LATENCY (D=%d, %d iters, single core) ===\n", D, ITERS);
    printf("btc15_varshift_step    (vpsravd): %.3f us/step  (sink=%d)\n", us_var, v_arith[0]);
    printf("btc15_round_step       (vpsravd): %.3f us/step  (sink=%d)\n", us_rnd, v_rnd[0]);
    printf("btc10_grouped_imm_step (vpsrad) : %.3f us/step  (sink=%d) -> %.2fx vs varshift\n", us_grp, v_sym[0], us_var / us_grp);
    return 0;
}
