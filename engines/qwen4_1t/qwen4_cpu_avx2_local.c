/*
 * qwen4_cpu_avx2_local.c — High-Speed 256-Bit AVX2 Row-Sharded Stay-Local Cold-Expert Engine
 * for Qwen4-35B-A3B (`Q4_0` 4.5-bit + `Q2LM` 2.25-bit).
 *
 * Wave Q2 Upgrades:
 *   - 4-row unrolled AVX2 `q4_q40_dot_4rows_avx2` (loads x_grps ONCE per 4 output rows,
 *     4x fewer horizontal reductions via 4-way `_mm256_hadd_epi32`, `_mm_prefetch`, 0 LUTs, 0 FMA)
 *   - Fine-grained row-sharded parallelism across ALL 5 physical cores (1..5; Core 0 free for CUDA):
 *       Phase 1: shards `n_cold * 512` gate+up rows evenly across all 5 workers (100% utilization
 *                even when n_cold = 1, 2, 3, 6, 7 — zero idle cores!).
 *       Phase 2: shards `2048` disjoint output rows directly into `target_out` (zero `partial_out`
 *                zeroing, zero final serial reduction loop in `q4_cpu_avx2_wait`!).
 *   - Workers still condvar-sleep between layers (zero AP-3 busy-spin starvation on Core 0).
 *   - Compiled with: gcc -O3 -std=c11 -mavx2 -ffp-contract=off -Wall -Wextra -Werror
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include "qwen4_cpu_avx2_local.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static inline float q4_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) {
            f = s;
        } else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t q4_f32_to_f16(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t  e = (int32_t)((f >> 23) & 0xFFu) - 127;
    uint32_t m = f & 0x7FFFFFu;
    if (e > 15) return (uint16_t)(s | 0x7BFFu);
    if (e < -14) return (uint16_t)s;
    uint32_t he = (uint32_t)(e + 15);
    uint32_t hm = (m + 0x1000u) >> 13;
    if (hm >= 0x400u) { hm = 0u; he++; }
    if (he >= 31u) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | (he << 10) | hm);
}

static inline float q4_fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

void q4_cpu_avx2_quantize_x64(const float *x, Q4Avx2ActGrp64 *out_grps, int cols) {
    const int ngrps = cols >> 6;
    for (int g = 0; g < ngrps; ++g) {
        const float *xp = x + (g << 6);
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float av = fabsf(xp[i]);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Q4Avx2ActGrp64 *dst = &out_grps[g];
        dst->scale = sc;
        int32_t sq = 0;
        for (int s = 0; s < 16; ++s) {
            int c0 = s << 2;
            int q0 = (int)lrintf(xp[c0 + 0] * inv);
            int q1 = (int)lrintf(xp[c0 + 1] * inv);
            int q2 = (int)lrintf(xp[c0 + 2] * inv);
            int q3 = (int)lrintf(xp[c0 + 3] * inv);
            if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
            if (q2 < -127) q2 = -127; else if (q2 > 127) q2 = 127;
            if (q3 < -127) q3 = -127; else if (q3 > 127) q3 = 127;
            dst->p0[s] = (int8_t)q0;
            dst->p1[s] = (int8_t)q1;
            dst->p2[s] = (int8_t)q2;
            dst->p3[s] = (int8_t)q3;
            sq += q0 + q1 + q2 + q3;
        }
        dst->sum_q = sq;
    }
}

void q4_cpu_avx2_quantize_x32(const float *x, Q4Avx2ActGrp32 *out_grps, int cols) {
    const int ngrps = cols >> 5;
    for (int g = 0; g < ngrps; ++g) {
        const float *xp = x + (g << 5);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float av = fabsf(xp[i]);
            if (av > amax) amax = av;
        }
        float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Q4Avx2ActGrp32 *dst = &out_grps[g];
        dst->scale = sc;
        int32_t sq = 0;
        for (int s = 0; s < 16; ++s) {
            int q0 = (int)lrintf(xp[2 * s + 0] * inv);
            int q1 = (int)lrintf(xp[2 * s + 1] * inv);
            if (q0 < -127) q0 = -127; else if (q0 > 127) q0 = 127;
            if (q1 < -127) q1 = -127; else if (q1 > 127) q1 = 127;
            dst->lo[s] = (int8_t)q0;
            dst->hi[s] = (int8_t)q1;
            sq += q0 + q1;
        }
        dst->sum_q = sq;
    }
}

/* 4-row unrolled 256-bit AVX2 Q4_0 dot product (0 LUTs, 0 FMA):
 * Loads x32 ONCE per group for 4 rows simultaneously and reduces all 4 rows in ONE
 * 4-way `_mm256_hadd_epi32` transpose, cutting L1d traffic & horizontal ops by 4x! */
static inline void q4_q40_dot_4rows_avx2(const uint8_t *qs0, const uint16_t *d0,
                                         const uint8_t *qs1, const uint16_t *d1,
                                         const uint8_t *qs2, const uint16_t *d2,
                                         const uint8_t *qs3, const uint16_t *d3,
                                         const Q4Avx2ActGrp32 *x_grps, int ngrps,
                                         float out4[4]) {
#ifdef __AVX2__
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m128 acc4 = _mm_setzero_ps();
    for (int g = 0; g < ngrps; ++g) {
        const size_t goff = (size_t)g << 4;
        const Q4Avx2ActGrp32 *xg = &x_grps[g];
        __m256i x32 = _mm256_loadu_si256((const __m256i *)xg->lo);
        __m128i sq8 = _mm_set1_epi32(xg->sum_q << 3);

        if (g + 2 < ngrps) {
            const size_t poff = (size_t)(g + 2) << 4;
            _mm_prefetch((const char *)(qs0 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs2 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs3 + poff), _MM_HINT_T0);
        }

        __m128i r0 = _mm_loadu_si128((const __m128i *)(qs0 + goff));
        __m128i r1 = _mm_loadu_si128((const __m128i *)(qs1 + goff));
        __m128i r2 = _mm_loadu_si128((const __m128i *)(qs2 + goff));
        __m128i r3 = _mm_loadu_si128((const __m128i *)(qs3 + goff));

        __m256i w0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r0, mask0f)),
                                             _mm_and_si128(_mm_srli_epi16(r0, 4), mask0f), 1);
        __m256i w1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r1, mask0f)),
                                             _mm_and_si128(_mm_srli_epi16(r1, 4), mask0f), 1);
        __m256i w2 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r2, mask0f)),
                                             _mm_and_si128(_mm_srli_epi16(r2, 4), mask0f), 1);
        __m256i w3 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(r3, mask0f)),
                                             _mm_and_si128(_mm_srli_epi16(r3, 4), mask0f), 1);

        __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x32), ones16);
        __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x32), ones16);
        __m256i s2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, x32), ones16);
        __m256i s3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, x32), ones16);

        /* 4-way parallel horizontal sum across s0..s3 -> single __m128i {c0, c1, c2, c3}! */
        __m256i h01 = _mm256_hadd_epi32(s0, s1);
        __m256i h23 = _mm256_hadd_epi32(s2, s3);
        __m256i h   = _mm256_hadd_epi32(h01, h23);
        __m128i c4  = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        __m128i dot4 = _mm_sub_epi32(c4, sq8);

        float xsc = xg->scale;
        __m128 sc4 = _mm_set_ps(q4_f16_to_f32(d3[g]) * xsc,
                                q4_f16_to_f32(d2[g]) * xsc,
                                q4_f16_to_f32(d1[g]) * xsc,
                                q4_f16_to_f32(d0[g]) * xsc);
        acc4 = _mm_add_ps(acc4, _mm_mul_ps(_mm_cvtepi32_ps(dot4), sc4));
    }
    _mm_storeu_ps(out4, acc4);
#else
    const uint8_t *qss[4] = { qs0, qs1, qs2, qs3 };
    const uint16_t *ds[4] = { d0, d1, d2, d3 };
    for (int k = 0; k < 4; ++k) {
        float acc = 0.0f;
        for (int g = 0; g < ngrps; ++g) {
            const uint8_t *qb = qss[k] + ((size_t)g << 4);
            const Q4Avx2ActGrp32 *xg = &x_grps[g];
            float sc = q4_f16_to_f32(ds[k][g]) * xg->scale;
            int32_t cdot = 0;
            for (int s = 0; s < 16; ++s) {
                uint8_t b = qb[s];
                cdot += (int32_t)(b & 0x0Fu) * (int32_t)xg->lo[s];
                cdot += (int32_t)(b >> 4)    * (int32_t)xg->hi[s];
            }
            acc += (float)(cdot - (xg->sum_q << 3)) * sc;
        }
        out4[k] = acc;
    }
#endif
}

static inline float q4_q40_dot_row_avx2(const uint8_t *qs_row,
                                        const uint16_t *d_row,
                                        const Q4Avx2ActGrp32 *x_grps,
                                        int ngrps) {
    float acc = 0.0f;
#ifdef __AVX2__
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp32 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;

        __m128i raw = _mm_loadu_si128((const __m128i *)qb);
        __m128i wlo = _mm_and_si128(raw, mask0f);
        __m128i whi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wlo), whi, 1);
        __m256i x32 = _mm256_loadu_si256((const __m256i *)xg->lo);

        __m256i p16 = _mm256_maddubs_epi16(w32, x32);
        __m256i s32 = _mm256_madd_epi16(p16, ones16);
        __m128i lo4 = _mm256_castsi256_si128(s32);
        __m128i hi4 = _mm256_extracti128_si256(s32, 1);
        __m128i s4  = _mm_add_epi32(lo4, hi4);
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t cdot = _mm_cvtsi128_si32(s4);
        int32_t dot  = cdot - (xg->sum_q << 3);
        acc += (float)dot * sc;
    }
#else
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp32 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;
        int32_t cdot = 0;
        for (int s = 0; s < 16; ++s) {
            uint8_t b = qb[s];
            cdot += (int32_t)(b & 0x0Fu) * (int32_t)xg->lo[s];
            cdot += (int32_t)(b >> 4)    * (int32_t)xg->hi[s];
        }
        acc += (float)(cdot - (xg->sum_q << 3)) * sc;
    }
#endif
    return acc;
}

static inline float q4_q2lm_dot_row_avx2(const uint8_t *qs_row,
                                         const uint16_t *d_row,
                                         const Q4Avx2ActGrp64 *x_grps,
                                         int ngrps) {
    float acc = 0.0f;
#ifdef __AVX2__
    const __m128i mask3_128  = _mm_set1_epi8(0x03);
    const __m128i ones16_128 = _mm_set1_epi16(1);
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp64 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;

        __m128i v  = _mm_loadu_si128((const __m128i *)qb);
        __m128i w0 = _mm_and_si128(v, mask3_128);
        __m128i w1 = _mm_and_si128(_mm_srli_epi16(v, 2), mask3_128);
        __m128i w2 = _mm_and_si128(_mm_srli_epi16(v, 4), mask3_128);
        __m128i w3 = _mm_and_si128(_mm_srli_epi16(v, 6), mask3_128);

        __m128i p0 = _mm_maddubs_epi16(w0, _mm_loadu_si128((const __m128i *)xg->p0));
        __m128i p1 = _mm_maddubs_epi16(w1, _mm_loadu_si128((const __m128i *)xg->p1));
        __m128i p2 = _mm_maddubs_epi16(w2, _mm_loadu_si128((const __m128i *)xg->p2));
        __m128i p3 = _mm_maddubs_epi16(w3, _mm_loadu_si128((const __m128i *)xg->p3));

        __m128i s16 = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
        __m128i s32 = _mm_madd_epi16(s16, ones16_128);
        s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, 0x4E));
        s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, 0xB1));
        int32_t cdot = _mm_cvtsi128_si32(s32);
        int32_t dot  = (cdot << 1) - 3 * xg->sum_q;
        acc += (float)dot * sc;
    }
#else
    for (int g = 0; g < ngrps; ++g) {
        const uint8_t *qb = qs_row + ((size_t)g << 4);
        const Q4Avx2ActGrp64 *xg = &x_grps[g];
        float sc = q4_f16_to_f32(d_row[g]) * xg->scale;
        int32_t cdot = 0;
        for (int s = 0; s < 16; ++s) {
            uint32_t b = qb[s];
            cdot += (int32_t)((b >> 0) & 3u) * (int32_t)xg->p0[s];
            cdot += (int32_t)((b >> 2) & 3u) * (int32_t)xg->p1[s];
            cdot += (int32_t)((b >> 4) & 3u) * (int32_t)xg->p2[s];
            cdot += (int32_t)((b >> 6) & 3u) * (int32_t)xg->p3[s];
        }
        acc += (float)((cdot << 1) - 3 * xg->sum_q) * sc;
    }
#endif
    return acc;
}

/* True 256-bit AVX2 H32-E8V-3.25B dot product: unpacks all 32 weights of each 12 B half-block
 * into ONE 256-bit ymm register -> ONE `_mm256_maddubs_epi16` (32 MACs/op!) + ONE horizontal sum
 * per 32 weights (~4x faster than 64-bit scalar-subblock path, 0 LUTs, 0 FMA!). */
static inline float q4_e8v_dot_row_avx2(const uint8_t *qs_row,
                                        const uint16_t *d_row,
                                        const Q4E8vActGrp32 *x_grps,
                                        int ngrps64) {
    float acc = 0.0f;
#ifdef __AVX2__
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
    for (int g = 0; g < ngrps64; ++g) {
        const uint32_t *p32 = (const uint32_t *)(qs_row + (size_t)g * 24u);
        uint32_t a0 = p32[0], a1 = p32[1], a2 = p32[2];
        uint32_t a3 = p32[3], a4 = p32[4], a5 = p32[5];
        uint32_t ws[8];
        ws[0] = a0 & 0xFFFFFFu;
        ws[1] = (a0 >> 24) | ((a1 & 0xFFFFu) << 8);
        ws[2] = (a1 >> 16) | ((a2 & 0xFFu) << 16);
        ws[3] = (a2 >> 8);
        ws[4] = a3 & 0xFFFFFFu;
        ws[5] = (a3 >> 24) | ((a4 & 0xFFFFu) << 8);
        ws[6] = (a4 >> 16) | ((a5 & 0xFFu) << 16);
        ws[7] = (a5 >> 8);
        if (g + 2 < ngrps64) {
            _mm_prefetch((const char *)(qs_row + (size_t)(g + 2) * 24u), _MM_HINT_T0);
        }
        float sw = q4_f16_to_f32(d_row[g]);
        for (int h32 = 0; h32 < 2; ++h32) {
            const Q4E8vActGrp32 *xg = &x_grps[g * 2 + h32];
            int32_t w03_0, w47_0, w03_1, w47_1, w03_2, w47_2, w03_3, w47_3;
            int hb0, hb1, hb2, hb3;
            q4_e8v_unpack24_to_u8x4(ws[h32 * 4 + 0], &w03_0, &w47_0, &hb0);
            q4_e8v_unpack24_to_u8x4(ws[h32 * 4 + 1], &w03_1, &w47_1, &hb1);
            q4_e8v_unpack24_to_u8x4(ws[h32 * 4 + 2], &w03_2, &w47_2, &hb2);
            q4_e8v_unpack24_to_u8x4(ws[h32 * 4 + 3], &w03_3, &w47_3, &hb3);
            int32_t total_cdot = 0;
#ifdef __AVX2__
            __m256i w256 = _mm256_set_epi32(w47_3, w03_3, w47_2, w03_2, w47_1, w03_1, w47_0, w03_0);
            __m256i x256 = _mm256_loadu_si256((const __m256i *)xg->q_i32);
            __m256i p16  = _mm256_maddubs_epi16(w256, x256);
            __m256i s32  = _mm256_madd_epi16(p16, ones16);
            __m128i s4   = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            total_cdot = _mm_cvtsi128_si32(s4);
#else
            int32_t warr[8] = { w03_0, w47_0, w03_1, w47_1, w03_2, w47_2, w03_3, w47_3 };
            const int8_t *xq = (const int8_t *)xg->q_i32;
            for (int w = 0; w < 8; ++w) {
                for (int k = 0; k < 4; ++k) total_cdot += (int32_t)((warr[w] >> (8 * k)) & 0xFF) * (int32_t)xq[w * 4 + k];
            }
#endif
            int32_t sum_all = xg->sum_sub[0] + xg->sum_sub[1] + xg->sum_sub[2] + xg->sum_sub[3];
            int32_t sum_hb  = (hb0 ? xg->sum_sub[0] : 0) + (hb1 ? xg->sum_sub[1] : 0)
                            + (hb2 ? xg->sum_sub[2] : 0) + (hb3 ? xg->sum_sub[3] : 0);
            float blk_acc = (float)(total_cdot - (sum_all << 2)) + 0.5f * (float)sum_hb;
            acc += blk_acc * (sw * xg->scale);
        }
    }
    return acc;
}

/* Wave Q1+Q2: 4-Row Unrolled AVX2 H32-E8V-3.25B Dot Product!
 * Loads `x256` + `sum_sub[0..3]` + `scale` ONCE per 32-weight half-block and reuses across 4 rows,
 * with combined 4-row `_mm_hadd_epi32` horizontal reduction (cuts x loads 4x and hsum ops 3x; 0 LUTs, 0 FMA!). */
static inline void q4_e8v_dot_4rows_avx2(const uint8_t *qs0, const uint16_t *d0,
                                         const uint8_t *qs1, const uint16_t *d1,
                                         const uint8_t *qs2, const uint16_t *d2,
                                         const uint8_t *qs3, const uint16_t *d3,
                                         const Q4E8vActGrp32 *x_grps, int ngrps64,
                                         float out4[4]) {
#ifdef __AVX2__
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8_t  *qsp[4] = { qs0, qs1, qs2, qs3 };
    const uint16_t *dp[4]  = { d0,  d1,  d2,  d3  };
    for (int g = 0; g < ngrps64; ++g) {
        const size_t goff = (size_t)g * 24u;
        if (g + 2 < ngrps64) {
            const size_t poff = (size_t)(g + 2) * 24u;
            _mm_prefetch((const char *)(qs0 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs1 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs2 + poff), _MM_HINT_T0);
            _mm_prefetch((const char *)(qs3 + poff), _MM_HINT_T0);
        }
        float sw0 = q4_f16_to_f32(dp[0][g]);
        float sw1 = q4_f16_to_f32(dp[1][g]);
        float sw2 = q4_f16_to_f32(dp[2][g]);
        float sw3 = q4_f16_to_f32(dp[3][g]);
        for (int h32 = 0; h32 < 2; ++h32) {
            const Q4E8vActGrp32 *xg = &x_grps[g * 2 + h32];
            __m256i x256 = _mm256_loadu_si256((const __m256i *)xg->q_i32);
            int32_t s0 = xg->sum_sub[0], s1 = xg->sum_sub[1];
            int32_t s2 = xg->sum_sub[2], s3 = xg->sum_sub[3];
            int32_t bias4 = (s0 + s1 + s2 + s3) * 4;
            float xsc = xg->scale;
            const size_t hoff = goff + (size_t)h32 * 12u;

            __m128i row_s4[4];
            int32_t hb_sum[4];
            for (int ri = 0; ri < 4; ++ri) {
                const uint32_t *p32 = (const uint32_t *)(qsp[ri] + hoff);
                uint32_t a0 = p32[0], a1 = p32[1], a2 = p32[2];
                int32_t w03_0, w47_0, w03_1, w47_1, w03_2, w47_2, w03_3, w47_3;
                int hb0, hb1, hb2, hb3;
                q4_e8v_unpack24_to_u8x4(a0 & 0xFFFFFFu, &w03_0, &w47_0, &hb0);
                q4_e8v_unpack24_to_u8x4((a0 >> 24) | ((a1 & 0xFFFFu) << 8), &w03_1, &w47_1, &hb1);
                q4_e8v_unpack24_to_u8x4((a1 >> 16) | ((a2 & 0xFFu) << 16),  &w03_2, &w47_2, &hb2);
                q4_e8v_unpack24_to_u8x4(a2 >> 8, &w03_3, &w47_3, &hb3);
                __m256i w256 = _mm256_set_epi32(w47_3, w03_3, w47_2, w03_2, w47_1, w03_1, w47_0, w03_0);
                __m256i p16  = _mm256_maddubs_epi16(w256, x256);
                __m256i v32  = _mm256_madd_epi16(p16, ones16);
                row_s4[ri]   = _mm_add_epi32(_mm256_castsi256_si128(v32), _mm256_extracti128_si256(v32, 1));
                hb_sum[ri]   = (hb0 ? s0 : 0) + (hb1 ? s1 : 0) + (hb2 ? s2 : 0) + (hb3 ? s3 : 0);
            }
            /* Single 2-instruction 4-row horizontal sum across all 4 rows simultaneously! */
            __m128i h01 = _mm_hadd_epi32(row_s4[0], row_s4[1]);
            __m128i h23 = _mm_hadd_epi32(row_s4[2], row_s4[3]);
            __m128i c4  = _mm_hadd_epi32(h01, h23);
            int32_t c0 = _mm_cvtsi128_si32(c4);
            int32_t c1 = _mm_extract_epi32(c4, 1);
            int32_t c2 = _mm_extract_epi32(c4, 2);
            int32_t c3 = _mm_extract_epi32(c4, 3);
            acc0 += ((float)(c0 - bias4) + 0.5f * (float)hb_sum[0]) * (sw0 * xsc);
            acc1 += ((float)(c1 - bias4) + 0.5f * (float)hb_sum[1]) * (sw1 * xsc);
            acc2 += ((float)(c2 - bias4) + 0.5f * (float)hb_sum[2]) * (sw2 * xsc);
            acc3 += ((float)(c3 - bias4) + 0.5f * (float)hb_sum[3]) * (sw3 * xsc);
        }
    }
    out4[0] = acc0; out4[1] = acc1; out4[2] = acc2; out4[3] = acc3;
#else
    out4[0] = q4_e8v_dot_row_avx2(qs0, d0, x_grps, ngrps64);
    out4[1] = q4_e8v_dot_row_avx2(qs1, d1, x_grps, ngrps64);
    out4[2] = q4_e8v_dot_row_avx2(qs2, d2, x_grps, ngrps64);
    out4[3] = q4_e8v_dot_row_avx2(qs3, d3, x_grps, ngrps64);
#endif
}

static void q4_cpu_avx2_quantize_x32_e8v(const float *x, Q4E8vActGrp32 *out_grps, int cols) {
    const int ngrps = cols >> 5;
    for (int g = 0; g < ngrps; ++g) {
        float h[32];
        memcpy(h, x + ((size_t)g << 5), sizeof(h));
        q4_e8v_fwht32(h);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float av = fabsf(h[i]);
            if (av > amax) amax = av;
        }
        float sc  = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        Q4E8vActGrp32 *dst = &out_grps[g];
        dst->scale = sc;
        int8_t *qdst = (int8_t *)dst->q_i32;
        for (int s = 0; s < 4; ++s) {
            int32_t s8 = 0;
            for (int k = 0; k < 8; ++k) {
                int q = (int)lrintf(h[s * 8 + k] * inv);
                if (q < -127) q = -127; else if (q > 127) q = 127;
                qdst[s * 8 + k] = (int8_t)q;
                s8 += q;
            }
            dst->sum_sub[s] = s8;
        }
    }
}

void q4_cpu_avx2_q2lm_expert_single(const uint8_t *exp_slab,
                                    const Q4Avx2ActGrp64 *x_grps,
                                    float route_weight,
                                    float *out_acc) {
    const uint8_t  *qs_gu = exp_slab + Q4_Q2LM_GU_QS_OFF;
    const uint16_t *d_gu  = (const uint16_t *)(exp_slab + Q4_Q2LM_GU_D_OFF);
    const uint8_t  *qs_dn = exp_slab + Q4_Q2LM_DN_QS_OFF;
    const uint16_t *d_dn  = (const uint16_t *)(exp_slab + Q4_Q2LM_DN_D_OFF);

    float mid[Q4_AVX_INTER];
    const int ngrps_gu = Q4_AVX_DIM >> 6;
    const size_t gu_qs_stride = Q4_AVX_DIM >> 2;
    for (int j = 0; j < Q4_AVX_INTER; ++j) {
        float g_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)j * gu_qs_stride,
                                           d_gu  + (size_t)j * (size_t)ngrps_gu,
                                           x_grps, ngrps_gu);
        float u_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)(j + Q4_AVX_INTER) * gu_qs_stride,
                                           d_gu  + (size_t)(j + Q4_AVX_INTER) * (size_t)ngrps_gu,
                                           x_grps, ngrps_gu);
        mid[j] = q4_fast_silu(g_val) * u_val;
    }

    Q4Avx2ActGrp64 mid_grps[Q4_AVX_INTER >> 6];
    q4_cpu_avx2_quantize_x64(mid, mid_grps, Q4_AVX_INTER);

    const int ngrps_dn = Q4_AVX_INTER >> 6;
    const size_t dn_qs_stride = Q4_AVX_INTER >> 2;
    for (int r = 0; r < Q4_AVX_DIM; ++r) {
        float v = q4_q2lm_dot_row_avx2(qs_dn + (size_t)r * dn_qs_stride,
                                       d_dn  + (size_t)r * (size_t)ngrps_dn,
                                       mid_grps, ngrps_dn);
        out_acc[r] += v * route_weight;
    }
}

void q4_cpu_avx2_q40_expert_single(const uint8_t *exp_slab,
                                   const Q4Avx2ActGrp32 *x_grps,
                                   float route_weight,
                                   float *out_acc) {
    const uint8_t  *qs_gu = exp_slab + 0u;
    const uint16_t *d_gu  = (const uint16_t *)(exp_slab + 1048576u);
    const uint8_t  *qs_dn = exp_slab + 1179648u;
    const uint16_t *d_dn  = (const uint16_t *)(exp_slab + 1703936u);

    float mid[Q4_AVX_INTER];
    for (int j = 0; j < Q4_AVX_INTER; j += 4) {
        float gv[4], uv[4];
        q4_q40_dot_4rows_avx2(
            qs_gu + (size_t)(j + 0) * 1024u, d_gu + (size_t)(j + 0) * 64u,
            qs_gu + (size_t)(j + 1) * 1024u, d_gu + (size_t)(j + 1) * 64u,
            qs_gu + (size_t)(j + 2) * 1024u, d_gu + (size_t)(j + 2) * 64u,
            qs_gu + (size_t)(j + 3) * 1024u, d_gu + (size_t)(j + 3) * 64u,
            x_grps, 64, gv);
        q4_q40_dot_4rows_avx2(
            qs_gu + (size_t)(j + Q4_AVX_INTER + 0) * 1024u, d_gu + (size_t)(j + Q4_AVX_INTER + 0) * 64u,
            qs_gu + (size_t)(j + Q4_AVX_INTER + 1) * 1024u, d_gu + (size_t)(j + Q4_AVX_INTER + 1) * 64u,
            qs_gu + (size_t)(j + Q4_AVX_INTER + 2) * 1024u, d_gu + (size_t)(j + Q4_AVX_INTER + 2) * 64u,
            qs_gu + (size_t)(j + Q4_AVX_INTER + 3) * 1024u, d_gu + (size_t)(j + Q4_AVX_INTER + 3) * 64u,
            x_grps, 64, uv);
        mid[j + 0] = q4_fast_silu(gv[0]) * uv[0];
        mid[j + 1] = q4_fast_silu(gv[1]) * uv[1];
        mid[j + 2] = q4_fast_silu(gv[2]) * uv[2];
        mid[j + 3] = q4_fast_silu(gv[3]) * uv[3];
    }
    Q4Avx2ActGrp32 mid_grps[Q4_AVX_INTER >> 5];
    q4_cpu_avx2_quantize_x32(mid, mid_grps, Q4_AVX_INTER);

    for (int r = 0; r < Q4_AVX_DIM; r += 4) {
        float vv[4];
        q4_q40_dot_4rows_avx2(
            qs_dn + (size_t)(r + 0) * 256u, d_dn + (size_t)(r + 0) * 16u,
            qs_dn + (size_t)(r + 1) * 256u, d_dn + (size_t)(r + 1) * 16u,
            qs_dn + (size_t)(r + 2) * 256u, d_dn + (size_t)(r + 2) * 16u,
            qs_dn + (size_t)(r + 3) * 256u, d_dn + (size_t)(r + 3) * 16u,
            mid_grps, 16, vv);
        out_acc[r + 0] += vv[0] * route_weight;
        out_acc[r + 1] += vv[1] * route_weight;
        out_acc[r + 2] += vv[2] * route_weight;
        out_acc[r + 3] += vv[3] * route_weight;
    }
}

/* ============================================================================
 * Persistent Condvar-Sleeping Row-Sharded Worker Pool (Pinned to Cores 1..5!)
 * ============================================================================ */
struct Q4CpuAvx2Pool {
    int n_threads;
    pthread_t threads[Q4_AVX_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_barrier_t mid_bar;

    const uint8_t *slabs[Q4_AVX_MAX_COLD];
    int            tok_ids[Q4_AVX_MAX_COLD];
    float          wts[Q4_AVX_MAX_COLD];
    int            n_cold;
    int            quant_mode;
    int            n_toks;
    Q4Avx2ActGrp64 x_grps64[Q4_AVX_MAX_TOK][Q4_AVX_DIM >> 6];
    Q4Avx2ActGrp32 x_grps32[Q4_AVX_MAX_TOK][Q4_AVX_DIM >> 5];
    Q4E8vActGrp32  x_e8v32[Q4_AVX_MAX_TOK][Q4_AVX_DIM >> 5];

    /* Shared intermediate activations across all n_cold experts (row-sharded in Phase 1 -> Phase 2!) */
    float          mid_f32[Q4_AVX_MAX_COLD][Q4_AVX_INTER];
    Q4Avx2ActGrp32 mid_g32[Q4_AVX_MAX_COLD][Q4_AVX_INTER >> 5];
    Q4Avx2ActGrp64 mid_g64[Q4_AVX_MAX_COLD][Q4_AVX_INTER >> 6];
    Q4E8vActGrp32  mid_e8v[Q4_AVX_MAX_COLD][Q4_AVX_INTER >> 5];

    float         *target_out;

    uint64_t job_epoch;
    int      workers_done;
    int      shutdown;
};

typedef struct {
    Q4CpuAvx2Pool *pool;
    int            tid;
} Q4WorkerArg;

static Q4WorkerArg g_worker_args[Q4_AVX_MAX_THREADS];

static void *q4_avx2_worker_main(void *arg) {
    Q4WorkerArg *wa = (Q4WorkerArg *)arg;
    Q4CpuAvx2Pool *p = wa->pool;
    const int tid = wa->tid;

    /* Pin to physical core (tid + 1) -> Cores 1..5, keeping Core 0 100% free for CUDA driver! */
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(tid + 1, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    uint64_t seen_epoch = 0ULL;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (p->job_epoch == seen_epoch && !p->shutdown) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_epoch = p->job_epoch;
        const int nc   = p->n_cold;
        const int nt   = p->n_threads;
        const int qm   = p->quant_mode;
        const int ntok = p->n_toks;
        float *dst_all = p->target_out;
        pthread_mutex_unlock(&p->mu);

        /* Phase 1: Shard ALL `nc * 128` 4-row gate+up tiles evenly across all `nt` cores!
         * Guarantees 100% core utilization even when nc = 1, 2, 3, 6, 7 (zero idle cores!). */
        const int tiles_per_exp = Q4_AVX_INTER >> 2; /* 128 tiles of 4 rows */
        const int total_gu_tiles = nc * tiles_per_exp;
        const int gu_start = (total_gu_tiles * tid) / nt;
        const int gu_end   = (total_gu_tiles * (tid + 1)) / nt;

        if (qm == 4) {
            const int ngrps_gu = Q4_AVX_DIM >> 6;
            const size_t gu_qs_stride = (size_t)(Q4_AVX_DIM >> 3) * 3u;
            for (int t = gu_start; t < gu_end; ++t) {
                int ei = t / tiles_per_exp;
                int j0 = (t % tiles_per_exp) << 2;
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_gu    = exp_slab + Q4_E8V_GU_QS_OFF;
                const uint16_t *d_gu     = (const uint16_t *)(exp_slab + Q4_E8V_GU_D_OFF);
                const Q4E8vActGrp32 *xg  = p->x_e8v32[p->tok_ids[ei]];
                float gv[4], uv[4];
                q4_e8v_dot_4rows_avx2(
                    qs_gu + (size_t)(j0 + 0) * gu_qs_stride, d_gu + (size_t)(j0 + 0) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + 1) * gu_qs_stride, d_gu + (size_t)(j0 + 1) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + 2) * gu_qs_stride, d_gu + (size_t)(j0 + 2) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + 3) * gu_qs_stride, d_gu + (size_t)(j0 + 3) * (size_t)ngrps_gu,
                    xg, ngrps_gu, gv);
                q4_e8v_dot_4rows_avx2(
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 0) * gu_qs_stride, d_gu + (size_t)(j0 + Q4_AVX_INTER + 0) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 1) * gu_qs_stride, d_gu + (size_t)(j0 + Q4_AVX_INTER + 1) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 2) * gu_qs_stride, d_gu + (size_t)(j0 + Q4_AVX_INTER + 2) * (size_t)ngrps_gu,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 3) * gu_qs_stride, d_gu + (size_t)(j0 + Q4_AVX_INTER + 3) * (size_t)ngrps_gu,
                    xg, ngrps_gu, uv);
                p->mid_f32[ei][j0 + 0] = q4_fast_silu(gv[0]) * uv[0];
                p->mid_f32[ei][j0 + 1] = q4_fast_silu(gv[1]) * uv[1];
                p->mid_f32[ei][j0 + 2] = q4_fast_silu(gv[2]) * uv[2];
                p->mid_f32[ei][j0 + 3] = q4_fast_silu(gv[3]) * uv[3];
            }
        } else if (qm == 3) {
            const int ngrps_gu = Q4_AVX_DIM >> 6;
            const size_t gu_qs_stride = Q4_AVX_DIM >> 2;
            for (int t = gu_start; t < gu_end; ++t) {
                int ei = t / tiles_per_exp;
                int j0 = (t % tiles_per_exp) << 2;
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_gu    = exp_slab + Q4_Q2LM_GU_QS_OFF;
                const uint16_t *d_gu     = (const uint16_t *)(exp_slab + Q4_Q2LM_GU_D_OFF);
                const Q4Avx2ActGrp64 *xg = p->x_grps64[p->tok_ids[ei]];
                for (int k = 0; k < 4; ++k) {
                    int j = j0 + k;
                    float g_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)j * gu_qs_stride,
                                                       d_gu  + (size_t)j * (size_t)ngrps_gu, xg, ngrps_gu);
                    float u_val = q4_q2lm_dot_row_avx2(qs_gu + (size_t)(j + Q4_AVX_INTER) * gu_qs_stride,
                                                       d_gu  + (size_t)(j + Q4_AVX_INTER) * (size_t)ngrps_gu, xg, ngrps_gu);
                    p->mid_f32[ei][j] = q4_fast_silu(g_val) * u_val;
                }
            }
        } else {
            for (int t = gu_start; t < gu_end; ++t) {
                int ei = t / tiles_per_exp;
                int j0 = (t % tiles_per_exp) << 2;
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_gu    = exp_slab + 0u;
                const uint16_t *d_gu     = (const uint16_t *)(exp_slab + 1048576u);
                const Q4Avx2ActGrp32 *xg = p->x_grps32[p->tok_ids[ei]];
                float gv[4], uv[4];
                q4_q40_dot_4rows_avx2(
                    qs_gu + (size_t)(j0 + 0) * 1024u, d_gu + (size_t)(j0 + 0) * 64u,
                    qs_gu + (size_t)(j0 + 1) * 1024u, d_gu + (size_t)(j0 + 1) * 64u,
                    qs_gu + (size_t)(j0 + 2) * 1024u, d_gu + (size_t)(j0 + 2) * 64u,
                    qs_gu + (size_t)(j0 + 3) * 1024u, d_gu + (size_t)(j0 + 3) * 64u,
                    xg, 64, gv);
                q4_q40_dot_4rows_avx2(
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 0) * 1024u, d_gu + (size_t)(j0 + Q4_AVX_INTER + 0) * 64u,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 1) * 1024u, d_gu + (size_t)(j0 + Q4_AVX_INTER + 1) * 64u,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 2) * 1024u, d_gu + (size_t)(j0 + Q4_AVX_INTER + 2) * 64u,
                    qs_gu + (size_t)(j0 + Q4_AVX_INTER + 3) * 1024u, d_gu + (size_t)(j0 + Q4_AVX_INTER + 3) * 64u,
                    xg, 64, uv);
                p->mid_f32[ei][j0 + 0] = q4_fast_silu(gv[0]) * uv[0];
                p->mid_f32[ei][j0 + 1] = q4_fast_silu(gv[1]) * uv[1];
                p->mid_f32[ei][j0 + 2] = q4_fast_silu(gv[2]) * uv[2];
                p->mid_f32[ei][j0 + 3] = q4_fast_silu(gv[3]) * uv[3];
            }
        }

        /* Intra-wave barrier: all 5 cores have finished mid_f32[0..nc-1] */
        pthread_barrier_wait(&p->mid_bar);

        /* Quantize mid_f32[ei] in parallel across cores! */
        for (int ei = tid; ei < nc; ei += nt) {
            if (qm == 4) {
                q4_cpu_avx2_quantize_x32_e8v(p->mid_f32[ei], p->mid_e8v[ei], Q4_AVX_INTER);
            } else if (qm == 3) {
                q4_cpu_avx2_quantize_x64(p->mid_f32[ei], p->mid_g64[ei], Q4_AVX_INTER);
            } else {
                q4_cpu_avx2_quantize_x32(p->mid_f32[ei], p->mid_g32[ei], Q4_AVX_INTER);
            }
        }
        pthread_barrier_wait(&p->mid_bar);

        /* Phase 2: Shard disjoint output rows `r in [r0, r1)` (4-row aligned!) across all `nt` cores!
         * Each core writes ONLY its own disjoint rows `r0..r1` directly to `dst_all[tok * 2048 + r]`
         * -> ZERO atomics, ZERO false sharing, ZERO `partial_out`, ZERO post-wait reduction! */
        const int total_r4 = Q4_AVX_DIM >> 2; /* 512 4-row strips */
        const int r0 = ((total_r4 * tid) / nt) << 2;
        const int r1 = ((total_r4 * (tid + 1)) / nt) << 2;

        for (int tok = 0; tok < ntok; ++tok) {
            memset(dst_all + (size_t)tok * Q4_AVX_DIM + r0, 0, sizeof(float) * (size_t)(r1 - r0));
        }

        if (qm == 4) {
            const int ngrps_dn = Q4_AVX_INTER >> 6;
            const size_t dn_qs_stride = (size_t)(Q4_AVX_INTER >> 3) * 3u;
            for (int ei = 0; ei < nc; ++ei) {
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_dn    = exp_slab + Q4_E8V_DN_QS_OFF;
                const uint16_t *d_dn     = (const uint16_t *)(exp_slab + Q4_E8V_DN_D_OFF);
                const Q4E8vActGrp32 *mg  = p->mid_e8v[ei];
                float wt = p->wts[ei];
                float *dst = dst_all + (size_t)p->tok_ids[ei] * Q4_AVX_DIM;
                for (int r = r0; r < r1; r += 4) {
                    float vv[4];
                    q4_e8v_dot_4rows_avx2(
                        qs_dn + (size_t)(r + 0) * dn_qs_stride, d_dn + (size_t)(r + 0) * (size_t)ngrps_dn,
                        qs_dn + (size_t)(r + 1) * dn_qs_stride, d_dn + (size_t)(r + 1) * (size_t)ngrps_dn,
                        qs_dn + (size_t)(r + 2) * dn_qs_stride, d_dn + (size_t)(r + 2) * (size_t)ngrps_dn,
                        qs_dn + (size_t)(r + 3) * dn_qs_stride, d_dn + (size_t)(r + 3) * (size_t)ngrps_dn,
                        mg, ngrps_dn, vv);
                    dst[r + 0] += vv[0] * wt;
                    dst[r + 1] += vv[1] * wt;
                    dst[r + 2] += vv[2] * wt;
                    dst[r + 3] += vv[3] * wt;
                }
            }
        } else if (qm == 3) {
            const int ngrps_dn = Q4_AVX_INTER >> 6;
            const size_t dn_qs_stride = Q4_AVX_INTER >> 2;
            for (int ei = 0; ei < nc; ++ei) {
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_dn    = exp_slab + Q4_Q2LM_DN_QS_OFF;
                const uint16_t *d_dn     = (const uint16_t *)(exp_slab + Q4_Q2LM_DN_D_OFF);
                const Q4Avx2ActGrp64 *mg = p->mid_g64[ei];
                float wt = p->wts[ei];
                float *dst = dst_all + (size_t)p->tok_ids[ei] * Q4_AVX_DIM;
                for (int r = r0; r < r1; ++r) {
                    float v = q4_q2lm_dot_row_avx2(qs_dn + (size_t)r * dn_qs_stride,
                                                   d_dn  + (size_t)r * (size_t)ngrps_dn, mg, ngrps_dn);
                    dst[r] += v * wt;
                }
            }
        } else {
            for (int ei = 0; ei < nc; ++ei) {
                const uint8_t  *exp_slab = p->slabs[ei];
                const uint8_t  *qs_dn    = exp_slab + 1179648u;
                const uint16_t *d_dn     = (const uint16_t *)(exp_slab + 1703936u);
                const Q4Avx2ActGrp32 *mg = p->mid_g32[ei];
                float wt = p->wts[ei];
                float *dst = dst_all + (size_t)p->tok_ids[ei] * Q4_AVX_DIM;
                for (int r = r0; r < r1; r += 4) {
                    float vv[4];
                    q4_q40_dot_4rows_avx2(
                        qs_dn + (size_t)(r + 0) * 256u, d_dn + (size_t)(r + 0) * 16u,
                        qs_dn + (size_t)(r + 1) * 256u, d_dn + (size_t)(r + 1) * 16u,
                        qs_dn + (size_t)(r + 2) * 256u, d_dn + (size_t)(r + 2) * 16u,
                        qs_dn + (size_t)(r + 3) * 256u, d_dn + (size_t)(r + 3) * 16u,
                        mg, 16, vv);
                    dst[r + 0] += vv[0] * wt;
                    dst[r + 1] += vv[1] * wt;
                    dst[r + 2] += vv[2] * wt;
                    dst[r + 3] += vv[3] * wt;
                }
            }
        }

        pthread_mutex_lock(&p->mu);
        p->workers_done++;
        if (p->workers_done == p->n_threads) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

Q4CpuAvx2Pool *q4_cpu_avx2_pool_create(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > Q4_AVX_MAX_THREADS) n_threads = Q4_AVX_MAX_THREADS;
    Q4CpuAvx2Pool *p = NULL;
    if (posix_memalign((void **)&p, 64, sizeof(Q4CpuAvx2Pool)) != 0 || !p) return NULL;
    memset(p, 0, sizeof(*p));
    p->n_threads = n_threads;
    p->workers_done = n_threads;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    pthread_barrier_init(&p->mid_bar, NULL, (unsigned int)n_threads);
    for (int t = 0; t < n_threads; ++t) {
        g_worker_args[t].pool = p;
        g_worker_args[t].tid  = t;
        pthread_create(&p->threads[t], NULL, q4_avx2_worker_main, &g_worker_args[t]);
    }
    return p;
}

void q4_cpu_avx2_pool_destroy(Q4CpuAvx2Pool *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int t = 0; t < p->n_threads; ++t) {
        pthread_join(p->threads[t], NULL);
    }
    pthread_barrier_destroy(&p->mid_bar);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

void q4_cpu_avx2_submit_cold_multi_tok(Q4CpuAvx2Pool *p,
                                       const uint8_t *const *slabs,
                                       const int *tok_ids,
                                       const float *wts,
                                       int n_cold,
                                       int quant_mode,
                                       const float *x_f32_all,
                                       int T,
                                       float *out_acc_all) {
    if (!p || n_cold <= 0 || T <= 0) return;
    if (n_cold > Q4_AVX_MAX_COLD) n_cold = Q4_AVX_MAX_COLD;
    if (T > Q4_AVX_MAX_TOK) T = Q4_AVX_MAX_TOK;

    uint8_t tok_seen[Q4_AVX_MAX_TOK];
    memset(tok_seen, 0, sizeof(tok_seen));
    for (int i = 0; i < n_cold; ++i) {
        int tk = tok_ids[i];
        if (tk >= 0 && tk < T) tok_seen[tk] = 1u;
    }
    for (int t = 0; t < T; ++t) {
        if (!tok_seen[t]) continue;
        const float *xt = x_f32_all + (size_t)t * Q4_AVX_DIM;
        if (quant_mode == 4) {
            q4_cpu_avx2_quantize_x32_e8v(xt, p->x_e8v32[t], Q4_AVX_DIM);
        } else if (quant_mode == 3) {
            q4_cpu_avx2_quantize_x64(xt, p->x_grps64[t], Q4_AVX_DIM);
        } else {
            q4_cpu_avx2_quantize_x32(xt, p->x_grps32[t], Q4_AVX_DIM);
        }
    }

    pthread_mutex_lock(&p->mu);
    for (int i = 0; i < n_cold; ++i) {
        p->slabs[i]   = slabs[i];
        p->tok_ids[i] = tok_ids[i];
        p->wts[i]     = wts[i];
    }
    p->n_cold       = n_cold;
    p->quant_mode   = quant_mode;
    p->n_toks       = T;
    p->target_out   = out_acc_all;
    p->workers_done = 0;
    p->job_epoch++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
}

void q4_cpu_avx2_submit_cold_batch(Q4CpuAvx2Pool *p,
                                   const uint8_t *const *slabs,
                                   const float *wts,
                                   int n_cold,
                                   int quant_mode,
                                   const float *x_f32,
                                   float *out_acc) {
    int zero_toks[Q4_AVX_MAX_COLD];
    int nc = (n_cold > Q4_AVX_MAX_COLD) ? Q4_AVX_MAX_COLD : n_cold;
    for (int i = 0; i < nc; ++i) zero_toks[i] = 0;
    q4_cpu_avx2_submit_cold_multi_tok(p, slabs, zero_toks, wts, nc, quant_mode, x_f32, 1, out_acc);
}

void q4_cpu_avx2_wait(Q4CpuAvx2Pool *p) {
    if (!p || p->n_cold <= 0) return;
    pthread_mutex_lock(&p->mu);
    while (p->workers_done < p->n_threads) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    p->n_cold = 0;
    pthread_mutex_unlock(&p->mu);
}

/* Zero-LUT Algebraic Q2LM Quantizers */
static inline void q4_quantize_group64_f32_to_q2lm(const float w[64], uint8_t qs[16], uint16_t *out_d) {
    float s2 = 0.0f;
    for (int i = 0; i < 64; ++i) s2 += w[i] * w[i];
    float rms = sqrtf(s2 * (1.0f / 64.0f));
    float d_raw = rms * 0.4978f;
    float num = 0.0f, den = 0.0f;
    float inv_d = (d_raw > 1e-12f) ? (1.0f / d_raw) : 0.0f;
    for (int i = 0; i < 64; ++i) {
        float t = w[i] * inv_d;
        uint8_t c = (t < -2.0f) ? 0u : ((t < 0.0f) ? 1u : ((t < 2.0f) ? 2u : 3u));
        float lvl = (float)((int)c * 2 - 3);
        num += w[i] * lvl;
        den += lvl * lvl;
    }
    float d_opt = (den > 0.0f) ? (num / den) : 0.0f;
    if (d_opt < 0.0f) d_opt = d_raw;
    uint16_t d_bits = q4_f32_to_f16(d_opt);
    float d_fp16 = q4_f16_to_f32(d_bits);
    float inv_opt = (d_fp16 > 1e-12f) ? (1.0f / d_fp16) : 0.0f;
    *out_d = d_bits;

    for (int s = 0; s < 16; ++s) {
        int i0 = s << 2;
        float t0 = w[i0 + 0] * inv_opt; uint8_t c0 = (t0 < -2.0f) ? 0u : ((t0 < 0.0f) ? 1u : ((t0 < 2.0f) ? 2u : 3u));
        float t1 = w[i0 + 1] * inv_opt; uint8_t c1 = (t1 < -2.0f) ? 0u : ((t1 < 0.0f) ? 1u : ((t1 < 2.0f) ? 2u : 3u));
        float t2 = w[i0 + 2] * inv_opt; uint8_t c2 = (t2 < -2.0f) ? 0u : ((t2 < 0.0f) ? 1u : ((t2 < 2.0f) ? 2u : 3u));
        float t3 = w[i0 + 3] * inv_opt; uint8_t c3 = (t3 < -2.0f) ? 0u : ((t3 < 0.0f) ? 1u : ((t3 < 2.0f) ? 2u : 3u));
        qs[s] = (uint8_t)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
}

void q4_quantize_f32_to_q2lm(const float *src, int rows, int cols,
                             uint8_t *dst_qs, uint16_t *dst_d) {
    const int ngrps = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        const float *row = src + (size_t)r * (size_t)cols;
        uint8_t  *qrow = dst_qs + (size_t)r * (size_t)(cols >> 2);
        uint16_t *drow = dst_d  + (size_t)r * (size_t)ngrps;
        for (int g = 0; g < ngrps; ++g) {
            q4_quantize_group64_f32_to_q2lm(row + ((size_t)g << 6), qrow + ((size_t)g << 4), &drow[g]);
        }
    }
}

static void q4_repack_q40_mat_to_q2lm(const uint8_t *src_qs, const uint16_t *src_d,
                                      int rows, int cols,
                                      uint8_t *dst_qs, uint16_t *dst_d) {
    const int ngrps64 = cols >> 6;
    const int ngrps32 = cols >> 5;
    float w64[64];
    for (int r = 0; r < rows; ++r) {
        const uint8_t  *sqs = src_qs + (size_t)r * (size_t)(cols >> 1);
        const uint16_t *sd  = src_d  + (size_t)r * (size_t)ngrps32;
        uint8_t        *dqs = dst_qs + (size_t)r * (size_t)(cols >> 2);
        uint16_t       *dd  = dst_d  + (size_t)r * (size_t)ngrps64;
        for (int g = 0; g < ngrps64; ++g) {
            float d0 = q4_f16_to_f32(sd[2 * g + 0]);
            float d1 = q4_f16_to_f32(sd[2 * g + 1]);
            const uint8_t *p0 = sqs + (size_t)(2 * g + 0) * 16u;
            const uint8_t *p1 = sqs + (size_t)(2 * g + 1) * 16u;
            for (int j = 0; j < 16; ++j) {
                w64[2 * j + 0]      = (float)((int)(p0[j] & 0x0Fu) - 8) * d0;
                w64[2 * j + 1]      = (float)((int)(p0[j] >> 4) - 8) * d0;
                w64[32 + 2 * j + 0] = (float)((int)(p1[j] & 0x0Fu) - 8) * d1;
                w64[32 + 2 * j + 1] = (float)((int)(p1[j] >> 4) - 8) * d1;
            }
            q4_quantize_group64_f32_to_q2lm(w64, dqs + ((size_t)g << 4), &dd[g]);
        }
    }
}

void q4_repack_q40_expert_to_q2lm(const uint8_t *src_q40, uint8_t *dst_q2lm) {
    q4_repack_q40_mat_to_q2lm(src_q40 + 0u, (const uint16_t *)(src_q40 + 1048576u),
                              Q4_AVX_GU_ROWS, Q4_AVX_DIM,
                              dst_q2lm + Q4_Q2LM_GU_QS_OFF,
                              (uint16_t *)(dst_q2lm + Q4_Q2LM_GU_D_OFF));
    q4_repack_q40_mat_to_q2lm(src_q40 + 1179648u, (const uint16_t *)(src_q40 + 1703936u),
                              Q4_AVX_DIM, Q4_AVX_INTER,
                              dst_q2lm + Q4_Q2LM_DN_QS_OFF,
                              (uint16_t *)(dst_q2lm + Q4_Q2LM_DN_D_OFF));
}
