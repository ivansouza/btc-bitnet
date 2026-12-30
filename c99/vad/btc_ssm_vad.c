/* btc_ssm_vad.c — Detector de Voz (VAD) BTc-SSM 100% em inteiros C99.
 * ZERO ponto flutuante (float/double) e ZERO multiplicacao (*) na inferencia!
 * Inspirado diretamente no algoritmo BTc 1.0 / BTc 1.5 de Roman Black.
 *
 * Compilar: gcc -O3 -Wall -Wextra -o btc_ssm_vad btc_ssm_vad.c
 */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "btc_ssm_weights.h"

typedef struct {
    /* Front-end BTc RC + codificador BTc 1.5 */
    int32_t v1, v2, v3, v4, v6;
    int32_t btc_v;
    int8_t  last_bit;
    int32_t floor[8];
    uint8_t floor_init;

    /* Estados recorrentes da camada BTc-SSM (Q12: [-4096, +4096]) */
    int32_t state[BTC_SSM_HIDDEN];
    int8_t  last_u[BTC_SSM_HIDDEN];
} BTcSSMVad;

static void btc_vad_init(BTcSSMVad *m) {
    memset(m, 0, sizeof(*m));
    m->btc_v = 32768;
    for (int j = 0; j < BTC_SSM_HIDDEN; j++) {
        m->last_u[j] = -1;
    }
}

/* log2 inteiro em ponto fixo Q8: zero float, zero multiplicacao */
static inline int32_t ilog2_q8(int32_t val) {
    if (val <= 1) return 0;
    uint32_t u = (uint32_t)val;
    int b = 31 - __builtin_clz(u);
    int32_t frac = (b >= 8) ? (int32_t)((u >> (b - 8)) & 0xFFu)
                            : (int32_t)((u << (8 - b)) & 0xFFu);
    return (b << 8) + frac;
}

/* Aplica peso diadico em {-4,-2,-1,0,+1,+2,+4} (= valor * 4) usando SO shift/negacao */
static inline int32_t apply_dyadic_shift(int32_t val, int8_t code) {
    switch (code) {
        case  4: return  val;
        case -4: return -val;
        case  2: return  (val >> 1);
        case -2: return -(val >> 1);
        case  1: return  (val >> 2);
        case -1: return -(val >> 2);
        default: return 0;
    }
}

/* Processa 1 frame de 160 amostras (10 ms @ 16 kHz) e devolve o logit Q12 (>=0 => FALA).
 * ZERO multiplicacao, ZERO ponto flutuante! */
static int32_t btc_vad_step(BTcSSMVad *m, const int16_t *pcm) {
    int32_t flips = 0, runs = 0, btc_err = 0;
    int32_t e_vh = 0, e_mh = 0, e_mid = 0, e_low = 0, e_tot = 0;

    int32_t v1 = m->v1, v2 = m->v2, v3 = m->v3, v4 = m->v4, v6 = m->v6;
    int32_t btc_v = m->btc_v;
    int8_t last_bit = m->last_bit;

    for (int i = 0; i < BTC_SSM_FRAME; i++) {
        int32_t x = (int32_t)pcm[i];

        /* 1) Codificador preditivo BTc 1.5 (Roman Black) */
        int32_t target = (x >> 1) + 32768;
        int32_t v_hi, v_lo;
        if (last_bit == 1) {
            v_hi = btc_v + ((65535 - btc_v) >> 3); /* passo cheio 1/8 */
            v_lo = btc_v - (btc_v >> 4);           /* meio passo 1/16 na inversao */
        } else {
            v_hi = btc_v + ((65535 - btc_v) >> 4); /* meio passo 1/16 na inversao */
            v_lo = btc_v - (btc_v >> 3);           /* passo cheio 1/8 */
        }
        int32_t d_hi = (v_hi >= target) ? (v_hi - target) : (target - v_hi);
        int32_t d_lo = (v_lo >= target) ? (v_lo - target) : (target - v_lo);
        int8_t bit;
        int32_t err;
        if (d_hi <= d_lo) {
            bit = 1; btc_v = v_hi; err = d_hi;
        } else {
            bit = 0; btc_v = v_lo; err = d_lo;
        }
        if (bit != last_bit) flips++; else runs++;
        last_bit = bit;
        btc_err += err;

        /* 2) Banco de filtros RC diadicos (zero FFT, zero multiplicacao) */
        v1 += (x - v1) >> 1;
        v2 += (x - v2) >> 2;
        v3 += (x - v3) >> 3;
        v4 += (x - v4) >> 4;
        v6 += (x - v6) >> 6;

        int32_t d0 = x - v1;
        int32_t d1 = v1 - v2;
        int32_t d2 = v2 - v4;
        int32_t d3 = v4 - v6;
        e_vh  += (d0 >= 0) ? d0 : -d0;
        e_mh  += (d1 >= 0) ? d1 : -d1;
        e_mid += (d2 >= 0) ? d2 : -d2;
        e_low += (d3 >= 0) ? d3 : -d3;
        e_tot += (x  >= 0) ? x  : -x;
    }

    m->v1 = v1; m->v2 = v2; m->v3 = v3; m->v4 = v4; m->v6 = v6;
    m->btc_v = btc_v; m->last_bit = last_bit;

    int32_t raw8[8];
    raw8[0] = flips << 4;
    raw8[1] = runs << 4;
    raw8[2] = ilog2_q8(btc_err >> 4);
    raw8[3] = ilog2_q8(e_vh >> 4);
    raw8[4] = ilog2_q8(e_mh >> 4);
    raw8[5] = ilog2_q8(e_mid >> 4);
    raw8[6] = ilog2_q8(e_low >> 4);
    raw8[7] = ilog2_q8(e_tot >> 4);

    if (!m->floor_init) {
        for (int c = 0; c < 8; c++) m->floor[c] = raw8[c];
        m->floor_init = 1;
    } else {
        for (int c = 0; c < 8; c++) {
            int32_t diff = raw8[c] - m->floor[c];
            m->floor[c] += (diff < 0) ? (diff >> 5) : (diff >> 8);
        }
    }

    int32_t feat[BTC_SSM_IN_DIM];
    for (int c = 0; c < 8; c++) {
        feat[c]     = (raw8[c] - 1536) >> 2;
        feat[8 + c] = (raw8[c] - m->floor[c]) >> 1;
    }

    /* 3) Camada Recorrente BTc-SSM (32 neuronios LIF/SSM shift-only) */
    int32_t out_acc = BTC_B_OUT;
    for (int j = 0; j < BTC_SSM_HIDDEN; j++) {
        int32_t acc = (int32_t)BTC_B_IN[j];
        for (int i = 0; i < BTC_SSM_IN_DIM; i++) {
            int8_t wc = BTC_W_IN[j][i];
            if (wc) acc += apply_dyadic_shift(feat[i], wc);
        }
        int8_t u = (acc >= 0) ? 1 : -1;
        int32_t target = (u > 0) ? 4096 : -4096;
        uint8_t sh = BTC_K_SHIFT[j];
#if BTC_SSM_MODE_15
        if (u != m->last_u[j]) sh++; /* BTc 1.5: meio passo na inversao! */
#endif
        m->state[j] += (target - m->state[j]) >> sh;
        m->last_u[j] = u;

        int8_t wo = BTC_W_OUT[j];
        if (wo) out_acc += apply_dyadic_shift(m->state[j], wo);
    }
    return out_acc;
}

static int16_t *read_wav_pcm16(const char *path, size_t *out_samples) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f); return NULL;
    }
    while (!feof(f)) {
        uint8_t ch[8];
        if (fread(ch, 1, 8, f) != 8) break;
        uint32_t sz = (uint32_t)ch[4] | ((uint32_t)ch[5] << 8) | ((uint32_t)ch[6] << 16) | ((uint32_t)ch[7] << 24);
        if (memcmp(ch, "data", 4) == 0) {
            int16_t *buf = (int16_t *)malloc(sz);
            if (!buf) { fclose(f); return NULL; }
            size_t got = fread(buf, 1, sz, f);
            fclose(f);
            *out_samples = got / 2;
            return buf;
        }
        fseek(f, (long)sz, SEEK_CUR);
    }
    fclose(f);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Uso: %s <arquivo_16k_mono.wav> [--bench] [--dump-logits <arquivo.txt>]\n", argv[0]);
        return 1;
    }
    size_t n_samples = 0;
    int16_t *pcm = read_wav_pcm16(argv[1], &n_samples);
    if (!pcm) {
        fprintf(stderr, "Erro lendo WAV 16-bit PCM: %s\n", argv[1]);
        return 2;
    }
    size_t n_frames = n_samples / BTC_SSM_FRAME;

    int do_bench = 0;
    const char *dump_path = NULL;
    for (int a = 2; a < argc; a++) {
        if (strcmp(argv[a], "--bench") == 0) do_bench = 1;
        else if (strcmp(argv[a], "--dump-logits") == 0 && a + 1 < argc) dump_path = argv[++a];
    }

    BTcSSMVad vad;
    btc_vad_init(&vad);
    FILE *df = dump_path ? fopen(dump_path, "w") : NULL;
    size_t speech_frames = 0;
    for (size_t t = 0; t < n_frames; t++) {
        int32_t logit = btc_vad_step(&vad, pcm + t * BTC_SSM_FRAME);
        if (logit >= 0) speech_frames++;
        if (df) fprintf(df, "%d\n", logit);
    }
    if (df) fclose(df);
    printf("WAV=%s | frames=%zu (%.2fs) | speech_frames=%zu (%.1f%%)\n",
           argv[1], n_frames, (double)n_frames * 0.01, speech_frames,
           n_frames ? (100.0 * (double)speech_frames / (double)n_frames) : 0.0);

    if (do_bench && n_frames > 0) {
        const int ITERS = 500;
        struct timespec t0, t1;
        volatile int32_t sink = 0;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int it = 0; it < ITERS; it++) {
            btc_vad_init(&vad);
            for (size_t t = 0; t < n_frames; t++) {
                sink ^= btc_vad_step(&vad, pcm + t * BTC_SSM_FRAME);
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double elapsed_s = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
        double total_frames = (double)ITERS * (double)n_frames;
        double us_per_frame = (elapsed_s * 1e6) / total_frames;
        double rtf_speedup = (total_frames * 0.01) / elapsed_s;
        printf("BENCH: %.0f frames em %.4fs | %.3f us/frame (10ms) | %.0fx mais rapido que tempo real (sink=%d)\n",
               total_frames, elapsed_s, us_per_frame, rtf_speedup, (int)sink);
    }

    free(pcm);
    return 0;
}
