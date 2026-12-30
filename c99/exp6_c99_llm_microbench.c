/*
 * Experiment 6: Bare-Metal C99 LLM-Layer Micro-Benchmark (1K to 64K Context, 1 Core AVX2)
 * Compares 1-token autoregressive decode of a 7B-class sequence mixer (D=4096):
 *   1) Fast 2-pass AVX2+FMA+F16C GQA Attention Decode (32 Q heads, 8 KV heads, hd=128, FP16 KV)
 *   2) Fast 2-pass AVX2+FMA GQA Attention Decode (FP32 KV)
 *   3) BTc 1.5-SSM Pure Integer Shift-Add Recurrence (D=4096, Q12 int32 state, 0 mul, 0 float)
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -o exp6_c99_llm_microbench exp6_c99_llm_microbench.c -lm
 */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D_MODEL    4096
#define N_Q_HEADS  32
#define N_KV_HEADS 8
#define GQA_GROUP  (N_Q_HEADS / N_KV_HEADS)
#define HEAD_DIM   128
#define MAX_CTX    65536

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/*
 * Audited bare-metal BTc 1.5-SSM decode kernel for 1 LLM layer (D=4096).
 * Strictly integer shift-add: ZERO multiply (mul/imul) and ZERO float/SSE ops.
 */
__attribute__((noinline))
int64_t btc15_ssm_decode_step(
    const int32_t * __restrict__ u_pre,
    int32_t       * __restrict__ state,
    int8_t        * __restrict__ last_u,
    const uint8_t * __restrict__ k_shift,
    int32_t       * __restrict__ out
) {
    int64_t chk = 0;
    for (int j = 0; j < D_MODEL; j++) {
        int8_t u = (u_pre[j] >= 0) ? 1 : -1;
        int32_t target = (u > 0) ? 4096 : -4096;
        uint8_t sh = k_shift[j];
        if (u != last_u[j]) {
            sh = (uint8_t)(sh + 1); /* BTc 1.5 bit-reversal half-step */
        }
        int32_t s = state[j];
        s += (target - s) >> sh;
        state[j] = s;
        last_u[j] = u;
        out[j] = s;
        chk += s;
    }
    return chk;
}

/*
 * Fast 2-pass AVX2 + FMA + F16C GQA Attention Decode (FP16 KV cache, like llama.cpp).
 * Pass 1: vectorized Q*K^T dot products using hardware F16C (_mm256_cvtph_ps) + FMA.
 * Softmax: numerically stable 1-pass expf over scores[ctx_len].
 * Pass 2: vectorized P*V weighted sum using F16C + FMA.
 */
__attribute__((noinline))
double gqa_attn_decode_fp16_avx2(
    const float    * __restrict__ q,       /* [32, 128] */
    const uint16_t * __restrict__ k_cache, /* [8, ctx, 128] IEEE754 fp16 */
    const uint16_t * __restrict__ v_cache, /* [8, ctx, 128] IEEE754 fp16 */
    float          * __restrict__ scores,  /* scratch [ctx] */
    float          * __restrict__ out,     /* [32, 128] */
    int ctx_len
) {
    const float inv_sqrt_d = 1.0f / sqrtf((float)HEAD_DIM);
    double chk = 0.0;

    for (int kh = 0; kh < N_KV_HEADS; kh++) {
        const uint16_t *k_head = k_cache + (size_t)kh * (size_t)ctx_len * HEAD_DIM;
        const uint16_t *v_head = v_cache + (size_t)kh * (size_t)ctx_len * HEAD_DIM;

        for (int g = 0; g < GQA_GROUP; g++) {
            int qh = kh * GQA_GROUP + g;
            const float *qh_ptr = q + (size_t)qh * HEAD_DIM;
            float *oh_ptr = out + (size_t)qh * HEAD_DIM;

            float max_s = -1e30f;
            for (int t = 0; t < ctx_len; t++) {
                const uint16_t *kt = k_head + (size_t)t * HEAD_DIM;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int d = 0; d < HEAD_DIM; d += 16) {
                    __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d)));
                    __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kt + d + 8)));
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh_ptr + d), k0, acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh_ptr + d + 8), k1, acc1);
                }
                float s = hsum256_ps(_mm256_add_ps(acc0, acc1)) * inv_sqrt_d;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }

            float sum_p = 0.0f;
            for (int t = 0; t < ctx_len; t++) {
                float p = expf(scores[t] - max_s);
                scores[t] = p;
                sum_p += p;
            }
            float inv_sum = 1.0f / (sum_p + 1e-12f);

            __m256 ovec[HEAD_DIM / 8];
            for (int b = 0; b < HEAD_DIM / 8; b++) ovec[b] = _mm256_setzero_ps();

            for (int t = 0; t < ctx_len; t++) {
                __m256 pw = _mm256_set1_ps(scores[t] * inv_sum);
                const uint16_t *vt = v_head + (size_t)t * HEAD_DIM;
                for (int b = 0; b < HEAD_DIM / 8; b++) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt + b * 8)));
                    ovec[b] = _mm256_fmadd_ps(pw, vv, ovec[b]);
                }
            }
            for (int b = 0; b < HEAD_DIM / 8; b++) {
                _mm256_storeu_ps(oh_ptr + b * 8, ovec[b]);
            }
            chk += oh_ptr[0];
        }
    }
    return chk;
}

/*
 * Fast 2-pass AVX2 + FMA GQA Attention Decode (FP32 KV cache).
 */
__attribute__((noinline))
double gqa_attn_decode_fp32_avx2(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float       * __restrict__ scores,
    float       * __restrict__ out,
    int ctx_len
) {
    const float inv_sqrt_d = 1.0f / sqrtf((float)HEAD_DIM);
    double chk = 0.0;

    for (int kh = 0; kh < N_KV_HEADS; kh++) {
        const float *k_head = k_cache + (size_t)kh * (size_t)ctx_len * HEAD_DIM;
        const float *v_head = v_cache + (size_t)kh * (size_t)ctx_len * HEAD_DIM;

        for (int g = 0; g < GQA_GROUP; g++) {
            int qh = kh * GQA_GROUP + g;
            const float *qh_ptr = q + (size_t)qh * HEAD_DIM;
            float *oh_ptr = out + (size_t)qh * HEAD_DIM;

            float max_s = -1e30f;
            for (int t = 0; t < ctx_len; t++) {
                const float *kt = k_head + (size_t)t * HEAD_DIM;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int d = 0; d < HEAD_DIM; d += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh_ptr + d), _mm256_loadu_ps(kt + d), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh_ptr + d + 8), _mm256_loadu_ps(kt + d + 8), acc1);
                }
                float s = hsum256_ps(_mm256_add_ps(acc0, acc1)) * inv_sqrt_d;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }

            float sum_p = 0.0f;
            for (int t = 0; t < ctx_len; t++) {
                float p = expf(scores[t] - max_s);
                scores[t] = p;
                sum_p += p;
            }
            float inv_sum = 1.0f / (sum_p + 1e-12f);

            __m256 ovec[HEAD_DIM / 8];
            for (int b = 0; b < HEAD_DIM / 8; b++) ovec[b] = _mm256_setzero_ps();

            for (int t = 0; t < ctx_len; t++) {
                __m256 pw = _mm256_set1_ps(scores[t] * inv_sum);
                const float *vt = v_head + (size_t)t * HEAD_DIM;
                for (int b = 0; b < HEAD_DIM / 8; b++) {
                    ovec[b] = _mm256_fmadd_ps(pw, _mm256_loadu_ps(vt + b * 8), ovec[b]);
                }
            }
            for (int b = 0; b < HEAD_DIM / 8; b++) {
                _mm256_storeu_ps(oh_ptr + b * 8, ovec[b]);
            }
            chk += oh_ptr[0];
        }
    }
    return chk;
}

int main(void) {
    int32_t *u_pre = aligned_alloc(64, D_MODEL * sizeof(int32_t));
    int32_t *state = aligned_alloc(64, D_MODEL * sizeof(int32_t));
    int32_t *btc_out = aligned_alloc(64, D_MODEL * sizeof(int32_t));
    int8_t  *last_u = aligned_alloc(64, D_MODEL * sizeof(int8_t));
    uint8_t *k_shift = aligned_alloc(64, D_MODEL * sizeof(uint8_t));

    uint32_t rng = 42;
    for (int j = 0; j < D_MODEL; j++) {
        rng = rng * 1664525u + 1013904223u;
        u_pre[j] = (int32_t)(rng & 0xFFFF) - 32768;
        state[j] = 0;
        last_u[j] = -1;
        k_shift[j] = (uint8_t)(2 + (j % 4));
    }

    volatile int64_t btc_sink = 0;
    for (int i = 0; i < 2000; i++) btc_sink += btc15_ssm_decode_step(u_pre, state, last_u, k_shift, btc_out);
    int btc_iters = 100000;
    double t0 = now_us();
    for (int i = 0; i < btc_iters; i++) {
        u_pre[i & (D_MODEL - 1)] ^= 0x7FFF;
        btc_sink += btc15_ssm_decode_step(u_pre, state, last_u, k_shift, btc_out);
    }
    double btc_us = (now_us() - t0) / (double)btc_iters;

    size_t kv_elems = (size_t)N_KV_HEADS * (size_t)MAX_CTX * HEAD_DIM;
    float    *q = aligned_alloc(64, (size_t)N_Q_HEADS * HEAD_DIM * sizeof(float));
    float    *a_out = aligned_alloc(64, (size_t)N_Q_HEADS * HEAD_DIM * sizeof(float));
    float    *scores = aligned_alloc(64, (size_t)MAX_CTX * sizeof(float));
    uint16_t *k16 = aligned_alloc(64, kv_elems * sizeof(uint16_t));
    uint16_t *v16 = aligned_alloc(64, kv_elems * sizeof(uint16_t));
    float    *k32 = aligned_alloc(64, kv_elems * sizeof(float));
    float    *v32 = aligned_alloc(64, kv_elems * sizeof(float));

    for (int i = 0; i < N_Q_HEADS * HEAD_DIM; i++) {
        rng = rng * 1664525u + 1013904223u;
        q[i] = ((float)(int32_t)(rng >> 16) / 32768.0f) - 1.0f;
    }
    for (size_t i = 0; i < kv_elems; i++) {
        rng = rng * 1664525u + 1013904223u;
        float val = (((float)(int32_t)(rng >> 16) / 32768.0f) - 1.0f) * 0.25f;
        k32[i] = val;
        v32[i] = val * 0.8f;
    }
    for (size_t i = 0; i < kv_elems; i += 8) {
        _mm_storeu_si128((__m128i *)(k16 + i), _mm256_cvtps_ph(_mm256_loadu_ps(k32 + i), 0));
        _mm_storeu_si128((__m128i *)(v16 + i), _mm256_cvtps_ph(_mm256_loadu_ps(v32 + i), 0));
    }

    const int ctxs[] = {1024, 4096, 16384, 32768, 65536};
    const int iters[] = {100, 40, 12, 6, 4};
    volatile double attn_sink = 0.0;

    printf("{\n");
    printf("  \"cpu\": \"Intel Core i7-13700T (1 core, AVX2+FMA+F16C, gcc -O3 -march=native)\",\n");
    printf("  \"model_spec\": {\"d_model\": %d, \"q_heads\": %d, \"kv_heads\": %d, \"head_dim\": %d},\n",
           D_MODEL, N_Q_HEADS, N_KV_HEADS, HEAD_DIM);
    printf("  \"btc15_ssm\": {\"latency_us\": %.4f, \"state_kb\": %.2f, \"checksum\": %lld},\n",
           btc_us, (double)(D_MODEL * (sizeof(int32_t) + sizeof(int8_t) + sizeof(uint8_t))) / 1024.0,
           (long long)btc_sink);
    printf("  \"contexts\": [\n");

    for (int c = 0; c < 5; c++) {
        int L = ctxs[c];
        int N = iters[c];

        attn_sink += gqa_attn_decode_fp16_avx2(q, k16, v16, scores, a_out, L);
        double s1 = now_us();
        for (int i = 0; i < N; i++) attn_sink += gqa_attn_decode_fp16_avx2(q, k16, v16, scores, a_out, L);
        double us16 = (now_us() - s1) / (double)N;

        attn_sink += gqa_attn_decode_fp32_avx2(q, k32, v32, scores, a_out, L);
        double s2 = now_us();
        for (int i = 0; i < N; i++) attn_sink += gqa_attn_decode_fp32_avx2(q, k32, v32, scores, a_out, L);
        double us32 = (now_us() - s2) / (double)N;

        double kv16_mb = (double)(2ULL * N_KV_HEADS * L * HEAD_DIM * 2ULL) / (1024.0 * 1024.0);
        double kv32_mb = kv16_mb * 2.0;

        printf("    {\"ctx\": %d, \"kv_fp16_mb\": %.2f, \"kv_fp32_mb\": %.2f, "
               "\"attn_fp16_us\": %.2f, \"attn_fp32_us\": %.2f, "
               "\"btc15_us\": %.4f, \"speedup_vs_fp16\": %.1f, \"speedup_vs_fp32\": %.1f}%s\n",
               L, kv16_mb, kv32_mb, us16, us32, btc_us, us16 / btc_us, us32 / btc_us,
               (c < 4) ? "," : "");
    }
    printf("  ],\n");
    printf("  \"attn_checksum\": %.4f\n", (double)attn_sink);
    printf("}\n");

    free(u_pre); free(state); free(btc_out); free(last_u); free(k_shift);
    free(q); free(a_out); free(scores); free(k16); free(v16); free(k32); free(v32);
    return 0;
}
