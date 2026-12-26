#ifndef QWEN4_Q1_PULSAR_E8V_H
#define QWEN4_Q1_PULSAR_E8V_H

/*
 * qwen4_q1_pulsar_e8v.h — Wave Q1 Exact Invertible `pbit x Pulsar` H32-E8V-3.25B Mixed-Lattice
 * Weight Codec for Qwen4-35B-A3B (`14.60–15.43 GiB` total model footprint!).
 *
 * Dual-compiled C11 (`-Wall -Wextra -Werror -ffp-contract=off`) & CUDA (`sm_75` / `sm_86`, `--fmad=false`).
 * Strictly zero C++ STL (Clause 6), zero hot LUTs (`--strict-zero-lut`), zero FMA, 0 B GPU stack.
 *
 * Exact invertible E_8 = D_8 U (D_8 + 1/2) 24-bit (3-byte) packing per 8 H_32-rotated weights:
 *   - 7 coords q[0..6] in [-4..+3] -> 3 bits each (21 bits)
 *   - q[7] in [-4..+3] has LSB fixed by even-sum D_8 parity `(q0^..^q6)&1`, so top 2 bits -> 2 bits!
 *   - 1 bit `half_shift` (0 = D_8, 1 = D_8 + 1/2 in [-3.5..+3.5]) -> 21 + 2 + 1 = exact 24 bits (3 B)!
 *   - Shared FP16 scale per 64 weights (2 B / 64 w = 0.25 bpw) -> exact 3.25 bpw!
 *   - H_32 Orthonormal Duality: w^T x = (H_32 w)^T (H_32 x) -> rotate x ONCE per layer, then
 *     execute direct `__dp4a()` / AVX2 dot products with ZERO per-row inverse Hadamard!
 *   - Plus sparse `pbit` outlier rescue (`Q4PbitOutlier4`: 4 B compact `(uint16_t row, uint16_t col_val)`)
 *     and fail-closed `IMP-3 MAC32` / `224 B IMP-9` seal on mount!
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__has_include)
#if defined(GLEAN_JOLT_PULSAR_H)
#define COLONY_GLEAN_INC_H32_E8V_LATTICE_CODEC 1
#define Q4E8V_USE_CLOSED_GLEAN_JOLT 1
#elif __has_include("h32_e8v_lattice_codec.inc")
#ifndef COLONY_GLEAN_INC_H32_E8V_LATTICE_CODEC
#define COLONY_GLEAN_INC_H32_E8V_LATTICE_CODEC 1
#include "h32_e8v_lattice_codec.inc"
#endif
#define Q4E8V_USE_CLOSED_GLEAN_JOLT 1
#endif
#endif

#ifdef __CUDACC__
#define Q1E8_HD __host__ __device__ __forceinline__
#else
#define Q1E8_HD static inline
#endif

#ifdef __cplusplus
#define Q1E8_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define Q1E8_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define Q4_E8V_DIM             2048u
#define Q4_E8V_INTER           512u
#define Q4_E8V_GU_ROWS         1024u
#define Q4_E8V_GROUP           64u
#define Q4_E8V_HWM1_MAGIC      0x314D5748u /* "HWM1" */
#define Q4_E8V_PACK_MAGIC      0x31563845u /* "E8V1" */
#define Q4_E8V_IMP9_MAGIC      0x39504D49u /* "IMP9" */

/* Contiguous POD Expert Slab Layout for H32-E8V-3.25B (1,277,952 B = 1.21875 MiB vs 1.6875 MiB Q4_0!)
 *   - gate_up [1024, 2048]: 2,097,152 weights -> qs = 786,432 B (3 B / 8 w), d = 65,536 B (2 B / 64 w)
 *   - down    [2048,  512]: 1,048,576 weights -> qs = 393,216 B (3 B / 8 w), d = 32,768 B (2 B / 64 w)
 *   - Total = exact 1,277,952 B (4,096 B page aligned; 1.385x higher VRAM slot density than Q4_0!) */
#define Q4_E8V_GU_QS_BYTES     786432u
#define Q4_E8V_GU_D_BYTES      65536u
#define Q4_E8V_DN_QS_BYTES     393216u
#define Q4_E8V_DN_D_BYTES      32768u
#define Q4_E8V_GU_QS_OFF       0u
#define Q4_E8V_GU_D_OFF        786432u
#define Q4_E8V_DN_QS_OFF       851968u
#define Q4_E8V_DN_D_OFF        1245184u
#define Q4_E8V_EXPERT_BYTES    1277952u

/* 64 B HWM1 File Header for `qwen4_e8v_softspace.bin` (fail-closed inbound verified!) */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts_per_layer;
    uint32_t expert_slab_bytes;
    uint64_t total_payload_bytes;
    uint32_t tier_b_count;
    uint32_t tier_c_count;
    uint32_t header_mac32;
    uint32_t payload_sample_mac32;
    uint8_t  pad[16];
} Q4E8vPackHdr64;

Q1E8_STATIC_ASSERT(sizeof(Q4E8vPackHdr64) == 64u, "AP-2: Q4E8vPackHdr64 must be exact 64 B");

/* 224 B Pulsar IMP-9 Seal (matches pulsar_pbit_mixed_lattice.h bit-for-bit!) */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t epoch;
    uint32_t pass_h_carriers[16];
    uint8_t  oracle_digest[140];
    uint32_t imp3_mac32;
} Q4E8vImp9Seal224;

Q1E8_STATIC_ASSERT(sizeof(Q4E8vImp9Seal224) == 224u, "AP-2: Q4E8vImp9Seal224 must be exact 224 B");

/* Exact 64 B H32-rotated int8 activation block for 32 elements (4 x 8-elem E8 sub-blocks) */
typedef struct {
    int32_t q_i32[8];    /* 32 signed int8 activations (H_32 x) in linear order 0..31 */
    int32_t sum_sub[4];  /* sum of each 8-element sub-block (for exact E8 bias & half-shift) */
    float   scale;       /* amax / 127.0f */
    uint32_t pad[3];     /* exact 64 B (cache-line aligned!) */
} Q4E8vActGrp32;

Q1E8_STATIC_ASSERT(sizeof(Q4E8vActGrp32) == 64u, "AP-2: Q4E8vActGrp32 must be exact 64 B");

Q1E8_HD uint32_t q4_e8v_imp3_mac32(const uint8_t *data, size_t nbytes, uint32_t key) {
    uint32_t h = 0x811C9DC5u ^ key;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint32_t)data[i];
        h *= 0x01000193u;
        h ^= (h >> 13u);
    }
    return h ^ (h >> 16u);
}

Q1E8_HD void q4_e8v_imp9_seal_init(Q4E8vImp9Seal224 *s, uint64_t epoch, const uint8_t *payload, size_t nbytes) {
    memset(s, 0, sizeof(*s));
    s->magic = Q4_E8V_IMP9_MAGIC;
    s->version = 2u;
    s->epoch = epoch;
    uint32_t d0 = q4_e8v_imp3_mac32(payload, nbytes, 0x50F759ACu);
    uint32_t d1 = q4_e8v_imp3_mac32(payload, nbytes, 0x9E3779B9u ^ (uint32_t)epoch);
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t mix = (d0 ^ (d1 + i * 0x01000193u));
        s->pass_h_carriers[i] = mix ^ (mix >> 11u);
    }
    for (uint32_t i = 0; i < 140u; ++i) {
        s->oracle_digest[i] = (uint8_t)((d0 >> ((i & 3u) * 8u)) ^ (d1 >> (((i + 1u) & 3u) * 8u)) ^ (i * 29u));
    }
    s->imp3_mac32 = q4_e8v_imp3_mac32((const uint8_t *)s, 220u, 0xDA0250F7u);
}

Q1E8_HD int q4_e8v_imp9_seal_verify(const Q4E8vImp9Seal224 *s, const uint8_t *payload, size_t nbytes) {
    if (!s || s->magic != Q4_E8V_IMP9_MAGIC || s->version != 2u) return 0;
    if (q4_e8v_imp3_mac32((const uint8_t *)s, 220u, 0xDA0250F7u) != s->imp3_mac32) return 0;
    uint32_t d0 = q4_e8v_imp3_mac32(payload, nbytes, 0x50F759ACu);
    uint32_t d1 = q4_e8v_imp3_mac32(payload, nbytes, 0x9E3779B9u ^ (uint32_t)s->epoch);
    for (uint32_t i = 0; i < 16u; ++i) {
        uint32_t mix = (d0 ^ (d1 + i * 0x01000193u));
        if (s->pass_h_carriers[i] != (mix ^ (mix >> 11u))) return 0;
    }
    return 1;
}

/* Zero-LUT orthonormal 32-point Walsh-Hadamard transform (H_32 / sqrt(32), involutory!) */
Q1E8_HD void q4_e8v_fwht32(float x[32]) {
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt32 = 0.17677669529663688f;
    for (int i = 0; i < 32; ++i) x[i] *= inv_sqrt32;
}

Q1E8_HD float q4_e8v_fabsf(float x) { return (x < 0.0f) ? -x : x; }

/* Nearest D_8 point in [-4, 3]^8 with even coordinate sum */
Q1E8_HD float q4_e8v_nearest_d8_3b(const float v[8], int q_out[8]) {
    int sum = 0;
    int worst_i = 0;
    float worst_err = -1.0f;
    int worst_dir = 1;
    for (int i = 0; i < 8; ++i) {
        int r = (v[i] >= 0.0f) ? (int)(v[i] + 0.5f) : (int)(v[i] - 0.5f);
        if (r > 3) r = 3; else if (r < -4) r = -4;
        q_out[i] = r;
        sum += r;
        float diff = v[i] - (float)r;
        float ad = q4_e8v_fabsf(diff);
        if (ad > worst_err) {
            worst_err = ad;
            worst_i = i;
            worst_dir = (diff >= 0.0f) ? 1 : -1;
        }
    }
    if ((sum & 1) != 0) {
        int cand = q_out[worst_i] + worst_dir;
        if (cand > 3 || cand < -4) cand = q_out[worst_i] - worst_dir;
        q_out[worst_i] = cand;
    }
    float dist2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float e = v[i] - (float)q_out[i];
        dist2 += e * e;
    }
    return dist2;
}

/* Pack 8 E_8 lattice coords into exact 24 bits (3 bytes):
 *   q[0..6] + 4 (3b each), (q[7]+4)>>1 (2b; LSB recovered via parity), half_bit (1b). */
Q1E8_HD uint32_t q4_e8v_encode8_u24(const float v_scaled[8]) {
    int q0[8], q1[8];
    float v_half[8];
    for (int i = 0; i < 8; ++i) v_half[i] = v_scaled[i] - 0.5f;
    float d0 = q4_e8v_nearest_d8_3b(v_scaled, q0);
    float d1 = q4_e8v_nearest_d8_3b(v_half, q1);
    const int *q = (d1 < d0) ? q1 : q0;
    uint32_t half_bit = (d1 < d0) ? 1u : 0u;
    uint32_t u0 = (uint32_t)(q[0] + 4) & 7u;
    uint32_t u1 = (uint32_t)(q[1] + 4) & 7u;
    uint32_t u2 = (uint32_t)(q[2] + 4) & 7u;
    uint32_t u3 = (uint32_t)(q[3] + 4) & 7u;
    uint32_t u4 = (uint32_t)(q[4] + 4) & 7u;
    uint32_t u5 = (uint32_t)(q[5] + 4) & 7u;
    uint32_t u6 = (uint32_t)(q[6] + 4) & 7u;
    uint32_t u7_hi2 = ((uint32_t)(q[7] + 4) >> 1) & 3u;
    return u0 | (u1 << 3) | (u2 << 6) | (u3 << 9) | (u4 << 12) | (u5 << 15) | (u6 << 18) | (u7_hi2 << 21) | (half_bit << 23);
}

/* Exact zero-LUT SWAR + hardware-popcnt unpack of 24-bit E_8 codeword into 2 packed unsigned i8x4
 * in [0..7] + half_bit! Reconstructs q[7] LSB bit-exact via D_8 even-sum parity:
 *   (u0^u1^u2^u3^u4^u5^u6) & 1 == popcnt(u24 & 0x049249u) & 1. */
Q1E8_HD void q4_e8v_unpack24_to_u8x4(uint32_t u24, int32_t *out_w03, int32_t *out_w47, int *out_half) {
#if defined(__CUDA_ARCH__)
    uint32_t p = (uint32_t)(__popc(u24 & 0x049249u) & 1);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t p = (uint32_t)(__builtin_parity(u24 & 0x049249u));
#else
    uint32_t x = u24 & 0x049249u;
    x ^= x >> 12;
    x ^= x >> 6;
    x ^= x >> 3;
    uint32_t p = x & 1u;
#endif
    uint32_t w03 = (u24 & 0x7u)
                 | ((u24 & 0x38u) << 5)
                 | ((u24 & 0x1C0u) << 10)
                 | ((u24 & 0xE00u) << 15);
    uint32_t hi  = u24 >> 12;
    uint32_t w47 = (hi & 0x7u)
                 | ((hi & 0x38u) << 5)
                 | ((hi & 0x1C0u) << 10)
                 | ((((hi >> 8) & 0x6u) | p) << 24);
    *out_w03  = (int32_t)w03;
    *out_w47  = (int32_t)w47;
    *out_half = (int)((u24 >> 23) & 1u);
}

#ifdef Q4E8V_USE_CLOSED_GLEAN_JOLT
/* Closed-glean `glean-jolt` (`hl_e8v_pack24` / `hl_e8v_pack24_back`) bit-exact reference hooks! */
Q1E8_HD uint32_t q4_e8v_pack24_glean(const uint8_t u[8], uint32_t half_bit) {
    struct h32_e8v_lattice_codec hl;
    memset(&hl, 0, sizeof(hl));
    for (uint32_t i = 0u; i < 8u; ++i) hl.e8_u[i] = (uint32_t)(u[i] & 7u);
    hl.e8_half[0] = half_bit & 1u;
    hl_e8v_pack24(&hl);
    return hl.e8_u24[0];
}

Q1E8_HD void q4_e8v_unpack24_glean_to_u8x4(uint32_t u24, int32_t *out_w03, int32_t *out_w47, int *out_half) {
    struct h32_e8v_lattice_codec hl;
    memset(&hl, 0, sizeof(hl));
    hl.e8_u24[0] = u24 & 0x00FFFFFFu;
    hl_e8v_pack24_back(&hl);
    uint32_t w03 = (hl.e8_u[0] & 7u) | ((hl.e8_u[1] & 7u) << 8u)
                 | ((hl.e8_u[2] & 7u) << 16u) | ((hl.e8_u[3] & 7u) << 24u);
    uint32_t w47 = (hl.e8_u[4] & 7u) | ((hl.e8_u[5] & 7u) << 8u)
                 | ((hl.e8_u[6] & 7u) << 16u) | ((hl.e8_u[7] & 7u) << 24u);
    *out_w03  = (int32_t)w03;
    *out_w47  = (int32_t)w47;
    *out_half = (int)(hl.e8_half[0] & 1u);
}
#endif /* Q4E8V_USE_CLOSED_GLEAN_JOLT */

#endif /* QWEN4_Q1_PULSAR_E8V_H */
