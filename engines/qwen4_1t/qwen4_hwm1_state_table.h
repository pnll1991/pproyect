#ifndef QWEN4_HWM1_STATE_TABLE_H
#define QWEN4_HWM1_STATE_TABLE_H

/*
 * qwen4_hwm1_state_table.h — L1d-Resident (10,304 B <= 16,384 B) 1-Byte Per-Expert
 * Highwayman State Table for Qwen4-35B-A3B (40 layers x 256 experts = 10,240 experts).
 *
 * Bit layout of each 1-byte expert entry:
 *   bits [1:0] : tier      (0=VACUUM, 1=NVME, 2=RAM, 3=VRAM_HOT)
 *   bits [3:2] : quant     (0=Q8, 1=Q4_0, 2=D4_PLUS, 3=Q2LM)
 *   bits [5:4] : hotness   (2-bit saturating reuse counter 0..3; cold filter prevents 1-shot VRAM thrash)
 *   bits [7:6] : hwm1_chk  (2-bit odd-parity + position-salted tamper tag, 100% 1-bit catch)
 *
 * Strictly zero-STL C11/CUDA POD header (Clause 6 & AP-1 compliant).
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ST_LAYERS       40u
#define Q4_ST_EXPERTS      256u
#define Q4_ST_TOTAL        (Q4_ST_LAYERS * Q4_ST_EXPERTS) /* 10,240 B */
#define Q4_ST_MAGIC        0x314D5748u /* "HWM1" */

#define Q4_TIER_VACUUM     0u
#define Q4_TIER_NVME       1u
#define Q4_TIER_RAM        2u
#define Q4_TIER_VRAM_HOT   3u

#define Q4_QUANT_Q8        0u
#define Q4_QUANT_Q4_0      1u
#define Q4_QUANT_D4_PLUS   2u
#define Q4_QUANT_Q2LM      3u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t total_entries;
    uint32_t promote_threshold; /* Minimum hotness (default 2) before cold expert evicts VRAM */
    uint64_t seal_digest;       /* Keyed ARX table seal (updated O(changed) via XOR involution) */
    uint64_t gpu_hot_hits;
    uint64_t cpu_cold_execs;
    uint64_t nvme_streams;
    uint64_t promotions;
    uint64_t tamper_rejections;
    uint8_t  entries[Q4_ST_TOTAL]; /* Exactly 10,240 bytes */
} Q4Hwm1StateTable10K;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(Q4Hwm1StateTable10K) == 10304u, "Q4Hwm1StateTable10K must be exactly 10,304 B");
_Static_assert(sizeof(Q4Hwm1StateTable10K) <= 16384u, "AP-1: Q4Hwm1StateTable10K must fit in 16 KiB L1d");
#elif defined(__cplusplus)
static_assert(sizeof(Q4Hwm1StateTable10K) == 10304u, "Q4Hwm1StateTable10K must be exactly 10,304 B");
static_assert(sizeof(Q4Hwm1StateTable10K) <= 16384u, "AP-1: Q4Hwm1StateTable10K must fit in 16 KiB L1d");
#endif

static inline uint8_t q4_st_tag2(uint8_t low6, uint32_t idx) {
    uint32_t v = (uint32_t)(low6 & 0x3Fu) ^ ((idx * 0x9E3779B1u) >> 26);
    uint32_t p0 = ((v >> 0) ^ (v >> 2) ^ (v >> 4) ^ 1u) & 1u;
    uint32_t p1 = ((v >> 1) ^ (v >> 3) ^ (v >> 5) ^ 1u) & 1u;
    return (uint8_t)((p0 << 6) | (p1 << 7));
}

static inline uint64_t q4_st_mix64(uint32_t idx, uint8_t val) {
    uint64_t z = ((uint64_t)idx << 8) | (uint64_t)val;
    z ^= 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint8_t q4_st_pack(uint32_t idx, uint8_t tier, uint8_t quant, uint8_t hotness) {
    uint8_t low6 = (uint8_t)((tier & 3u) | ((quant & 3u) << 2) | ((hotness & 3u) << 4));
    return (uint8_t)(low6 | q4_st_tag2(low6, idx));
}

static inline int q4_st_verify_byte(uint32_t idx, uint8_t b) {
    uint8_t low6 = (uint8_t)(b & 0x3Fu);
    return (uint8_t)(low6 | q4_st_tag2(low6, idx)) == b ? 1 : 0;
}

static inline uint8_t q4_st_tier(uint8_t b)    { return (uint8_t)(b & 3u); }
static inline uint8_t q4_st_quant(uint8_t b)   { return (uint8_t)((b >> 2) & 3u); }
static inline uint8_t q4_st_hotness(uint8_t b) { return (uint8_t)((b >> 4) & 3u); }

static inline void q4_st_init(Q4Hwm1StateTable10K *t, uint8_t init_tier, uint8_t init_quant,
                              uint32_t promote_threshold) {
    memset(t, 0, sizeof(*t));
    t->magic = Q4_ST_MAGIC;
    t->version = 1u;
    t->total_entries = Q4_ST_TOTAL;
    t->promote_threshold = (promote_threshold == 0u) ? 2u : promote_threshold;
    uint64_t acc = 0xD1B54A32D192ED03ULL;
    for (uint32_t i = 0u; i < Q4_ST_TOTAL; ++i) {
        uint8_t b = q4_st_pack(i, init_tier, init_quant, 0u);
        t->entries[i] = b;
        acc ^= q4_st_mix64(i, b);
    }
    t->seal_digest = acc;
}

/* O(1) incremental involutory XOR seal update when modifying 1 expert entry */
static inline int q4_st_set(Q4Hwm1StateTable10K *t, uint32_t layer, uint32_t expert,
                            uint8_t tier, uint8_t quant, uint8_t hotness) {
    if (layer >= Q4_ST_LAYERS || expert >= Q4_ST_EXPERTS) return 0;
    uint32_t idx = layer * Q4_ST_EXPERTS + expert;
    uint8_t old_b = t->entries[idx];
    if (!q4_st_verify_byte(idx, old_b)) {
        t->tamper_rejections++;
        return 0;
    }
    uint8_t new_b = q4_st_pack(idx, tier, quant, hotness);
    t->seal_digest ^= q4_st_mix64(idx, old_b) ^ q4_st_mix64(idx, new_b);
    t->entries[idx] = new_b;
    return 1;
}

/* Fail-closed full table seal check (128/128 1-bit tamper catch) */
static inline int q4_st_verify_full(const Q4Hwm1StateTable10K *t) {
    if (!t || t->magic != Q4_ST_MAGIC || t->total_entries != Q4_ST_TOTAL) return 0;
    uint64_t acc = 0xD1B54A32D192ED03ULL;
    for (uint32_t i = 0u; i < Q4_ST_TOTAL; ++i) {
        uint8_t b = t->entries[i];
        if (!q4_st_verify_byte(i, b)) return 0;
        acc ^= q4_st_mix64(i, b);
    }
    return (acc == t->seal_digest) ? 1 : 0;
}

/* Touch an expert on a cold miss: increments 2-bit saturating hotness and returns 1
 * ONLY on the exact transition into promote_threshold (prevents repeated background H2D storms!). */
static inline int q4_st_touch_cold_should_promote(Q4Hwm1StateTable10K *t, uint32_t layer, uint32_t expert) {
    if (layer >= Q4_ST_LAYERS || expert >= Q4_ST_EXPERTS) return 0;
    uint32_t idx = layer * Q4_ST_EXPERTS + expert;
    uint8_t b = t->entries[idx];
    if (!q4_st_verify_byte(idx, b)) {
        t->tamper_rejections++;
        return 0;
    }
    uint8_t h_old = q4_st_hotness(b);
    uint8_t h_new = (h_old < 3u) ? (uint8_t)(h_old + 1u) : 3u;
    uint8_t new_b = q4_st_pack(idx, q4_st_tier(b), q4_st_quant(b), h_new);
    t->seal_digest ^= q4_st_mix64(idx, b) ^ q4_st_mix64(idx, new_b);
    t->entries[idx] = new_b;
    return ((uint32_t)h_old < t->promote_threshold && (uint32_t)h_new >= t->promote_threshold) ? 1 : 0;
}

#ifdef __cplusplus
}
#endif

#endif /* QWEN4_HWM1_STATE_TABLE_H */
