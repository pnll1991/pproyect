#ifndef QWEN4_CPU_AVX2_LOCAL_H
#define QWEN4_CPU_AVX2_LOCAL_H

/*
 * qwen4_cpu_avx2_local.h — Stay-Local Pinned CPU AVX2 Cooperative Cold-Expert Engine
 * for Qwen4-35B-A3B (`Q4_0` 4.5-bit group-32 AND `Q2LM` 2.25-bit group-64).
 *
 * Uses true 256-bit AVX2 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` on persistent
 * condvar-sleeping worker threads pinned to physical cores 1..5 (leaving Core 0 100%
 * free for the CUDA driver and main thread — zero busy-spin starvation!).
 *
 * Supports both single-token (T=1) and multi-token (T>1, e.g., SC-051 verify & B=4
 * batched decode) M==1 cold-miss offloading with 0 B expert weight PCIe traffic.
 *
 * Strictly zero-STL C11 ABI, zero hot-loop heap allocations, zero LUTs (AP-4/AP-6).
 */

#include <stdint.h>
#include <stddef.h>
#include "qwen4_q1_pulsar_e8v.h"

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_AVX_DIM         2048
#define Q4_AVX_INTER       512
#define Q4_AVX_GU_ROWS     1024
#define Q4_AVX_MAX_COLD    64
#define Q4_AVX_MAX_TOK     16
#define Q4_AVX_MAX_THREADS 5   /* Cores 1..5 pinned; Core 0 stays 100% free for CUDA driver! */

/* Q2LM Contiguous POD Expert Slab Layout (group=64, 2.25 bits/wt, 884,736 B = 0.84375 MiB, 32 KiB aligned) */
#define Q4_Q2LM_GROUP        64u
#define Q4_Q2LM_GU_QS_BYTES  524288u
#define Q4_Q2LM_GU_D_BYTES    65536u
#define Q4_Q2LM_DN_QS_BYTES  262144u
#define Q4_Q2LM_DN_D_BYTES    32768u
#define Q4_Q2LM_GU_QS_OFF         0u
#define Q4_Q2LM_GU_D_OFF     524288u
#define Q4_Q2LM_DN_QS_OFF    589824u
#define Q4_Q2LM_DN_D_OFF     851968u
#define Q4_Q2LM_EXPERT_BYTES 884736u

/* De-interleaved int8 activation block for Q2LM 64-element group */
typedef struct {
    float   scale;
    int32_t sum_q;
    int8_t  p0[16];
    int8_t  p1[16];
    int8_t  p2[16];
    int8_t  p3[16];
} Q4Avx2ActGrp64;

/* De-interleaved int8 activation block for Q4_0 32-element group (1 single 256-bit maddubs!) */
typedef struct {
    float   scale;
    int32_t sum_q;
    int8_t  lo[16]; /* even indices 0, 2, 4, ..., 30 matching low nibble */
    int8_t  hi[16]; /* odd  indices 1, 3, 5, ..., 31 matching high nibble */
} Q4Avx2ActGrp32;

typedef struct Q4CpuAvx2Pool Q4CpuAvx2Pool;

Q4CpuAvx2Pool *q4_cpu_avx2_pool_create(int n_threads);
void           q4_cpu_avx2_pool_destroy(Q4CpuAvx2Pool *pool);

void q4_cpu_avx2_quantize_x64(const float *x, Q4Avx2ActGrp64 *out_grps, int cols);
void q4_cpu_avx2_quantize_x32(const float *x, Q4Avx2ActGrp32 *out_grps, int cols);

void q4_cpu_avx2_q2lm_expert_single(const uint8_t *exp_slab,
                                    const Q4Avx2ActGrp64 *x_grps,
                                    float route_weight,
                                    float *out_acc);

void q4_cpu_avx2_q40_expert_single(const uint8_t *exp_slab,
                                   const Q4Avx2ActGrp32 *x_grps,
                                   float route_weight,
                                   float *out_acc);

/* Single-token (T=1) async cold batch (adds all n_cold experts into out_acc[2048]) */
void q4_cpu_avx2_submit_cold_batch(Q4CpuAvx2Pool *pool,
                                   const uint8_t *const *slabs,
                                   const float *wts,
                                   int n_cold,
                                   int quant_mode,
                                   const float *x_f32,
                                   float *out_acc);

/* Multi-token (1 <= T <= Q4_AVX_MAX_TOK) async cold batch:
 * Each cold job i specifies (slabs[i], tok_ids[i], wts[i]); accumulates into out_acc[tok_ids[i] * 2048]. */
void q4_cpu_avx2_submit_cold_multi_tok(Q4CpuAvx2Pool *pool,
                                       const uint8_t *const *slabs,
                                       const int *tok_ids,
                                       const float *wts,
                                       int n_cold,
                                       int quant_mode,
                                       const float *x_f32_all,
                                       int T,
                                       float *out_acc_all);

void q4_cpu_avx2_wait(Q4CpuAvx2Pool *pool);

void q4_repack_q40_expert_to_q2lm(const uint8_t *src_q40, uint8_t *dst_q2lm);
void q4_quantize_f32_to_q2lm(const float *src, int rows, int cols,
                             uint8_t *dst_qs, uint16_t *dst_d);

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_CPU_AVX2_LOCAL_H */
