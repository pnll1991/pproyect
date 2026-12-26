/*
 * context_vault_o1.h — Freestanding C11 Tier-2 O(1) Infinite-Context Vault Descriptor (v2)
 *
 * Pure C11 freestanding header (<stdbool.h>, <stddef.h>, <stdint.h> only).
 * Zero heap allocation, zero #pragma, zero compiler-in-the-loop dependencies,
 * zero warnings under `-O3 -std=c11 -Wall -Wextra -Werror -ffreestanding` on gcc & clang.
 *
 * v2 Upgrades (Waves 20,001-30,000: AG03, AG05, AG06, AG08, AG09):
 *   - 2-Level pbit rank64/select64 directory (`SsMacroBlockDir32`, 32 B/macro) covering
 *     65,536-token macro-blocks (16 x 4,096 tokens) + lazily allocated compact 32 B
 *     `SsSuperBlockIndex32` entries (drops redundant `token_offset = block_id * 4096`
 *     and algebraically derivable `pbit_key`): 32x smaller top-level index!
 *       * 100M tokens (     1,526 macros) =>      48,832 B ( 47.69 KiB)  [profile: 100m]
 *       *   1B tokens (    15,259 macros) =>     488,288 B (476.84 KiB)  [profile: 1b]
 *       *  10B tokens (   152,588 macros) =>   4,882,816 B (  4.66 MiB)  [profile: 10b]
 *       * 100B tokens ( 1,525,879 macros) =>  48,828,128 B ( 46.57 MiB)  [profile: 100b, sparse mmap]
 *       *   1T tokens (15,258,790 macros) => 488,281,280 B (465.66 MiB)  [profile: 1t, sparse mmap]
 *   - AG06 zero-LUT broadword `ss_sb_rank64` / `ss_sb_select64` (`select(rank(i)) == i`)
 *     and self-synchronizing Tetranacci (k=4, 100% forbidden-1111 corruption catch).
 *   - AG05 extremal w=32 banded F_2 Ribbon evaluation (<= 2 probes, <= 8 KiB L1d).
 *   - AG03 reversible integer AR(2) softshape lifting (`memcmp == 0`).
 *   - AG09 8-round reversible 64-bit HWM1 ARX seal (`ss_sb_hwm1_arx_fwd`/`inv`).
 *   - v1 `SsSuperBlockIndex64` retained intact for 100% backward compatibility.
 *
 * Bit-exact parity with `sovereign_harness/context_vault_o1.py`:
 *   - SsSuperBlockIndex64: struct.Struct("<QQQIIII20sBBH") == 64 bytes.
 *   - SsSuperBlockIndex32: struct.Struct("<IIIIHHHH6sBB")  == 32 bytes.
 *   - SsMacroBlockDir32:   struct.Struct("<QIIHHHBBII")    == 32 bytes.
 */

#ifndef SOVEREIGN_CONTEXT_VAULT_O1_H
#define SOVEREIGN_CONTEXT_VAULT_O1_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* 1. Constants, Configurable Capacity Profiles & Super-Block Flags          */
/* ------------------------------------------------------------------------- */

enum {
    SS_SB_DESCRIPTOR_BYTES      = 64u,
    SS_SB_V2_DESCRIPTOR_BYTES   = 32u,
    SS_SB_V2_MACRO_DIR_BYTES    = 32u,
    SS_SB_V2_BLOCKS_PER_MACRO   = 16u,
    SS_SB_V2_MACRO_SHIFT        = 4u,
    SS_SB_V2_MACRO_MASK         = 15u,
    SS_SB_V2_MACRO_TOKENS       = 65536u,
    SS_SB_DEFAULT_TOKENS        = 4096u,
    SS_SB_SKETCH_BYTES          = 20u,
    SS_SB_HIST_BYTES            = 12u,
    SS_SB_ANCHOR_SLOTS          = 4u,
    SS_SB_SKETCH6_BYTES         = 6u,
    SS_SB_SKETCH6_HIST_BYTES    = 2u, /* 4 x 4-bit quantized histogram bins */
    SS_SB_SKETCH6_ANCHOR_SLOTS  = 2u, /* 2 x uint16 LE salient anchors */
    SS_SB_ZECKENDORF_MOD        = 2584u, /* F_18: max 16-bit non-adjacent code = 2583 */
    SS_SB_ZECKENDORF_SHIFT      = 48u,
    SS_SB_TETRA16_MOD           = 39648u, /* T_16: 0..39647 uniquely encoded with no 1111 */
    SS_SB_BUCKET_MAX_PROBES     = 8u,
    SS_SB_RIBBON_W              = 32u,
    SS_SB_RIBBON_ROWS           = 1024u,
    SS_SB_RIBBON_MAX_BYTES      = 8192u,
    SS_SB_RIBBON_MAX_PROBES     = 2u,
    SS_SB_RANS_TABLE_BYTES      = 256u
};

/* v1 Flat 64 B-per-block capacity profiles (retained for backward compatibility) */
#define SS_VAULT_PROFILE_100M_BLOCKS  (UINT32_C(24415))
#define SS_VAULT_PROFILE_1B_BLOCKS    (UINT32_C(244141))
#define SS_VAULT_PROFILE_10B_BLOCKS   (UINT32_C(2441407))
#define SS_VAULT_PROFILE_100B_BLOCKS  (UINT32_C(24414063))
#define SS_VAULT_PROFILE_1T_BLOCKS    (UINT32_C(244140625))

#define SS_VAULT_PROFILE_100M_BYTES   ((uint64_t)SS_VAULT_PROFILE_100M_BLOCKS * 64ULL)
#define SS_VAULT_PROFILE_1B_BYTES     ((uint64_t)SS_VAULT_PROFILE_1B_BLOCKS   * 64ULL)
#define SS_VAULT_PROFILE_10B_BYTES    ((uint64_t)SS_VAULT_PROFILE_10B_BLOCKS  * 64ULL)
#define SS_VAULT_PROFILE_100B_BYTES   ((uint64_t)SS_VAULT_PROFILE_100B_BLOCKS * 64ULL)
#define SS_VAULT_PROFILE_1T_BYTES     ((uint64_t)SS_VAULT_PROFILE_1T_BLOCKS   * 64ULL)

_Static_assert(SS_VAULT_PROFILE_100M_BYTES == 1562560ULL, "100M profile index must be 1.49 MiB");
_Static_assert(SS_VAULT_PROFILE_1B_BYTES   == 15625024ULL, "1B profile index must be 14.90 MiB");
_Static_assert(SS_VAULT_PROFILE_1T_BYTES   == 15625000000ULL, "1T profile index must be 14.55 GiB (15.625 GB)");

/* v2 2-Level 64K-token macro directory profiles (16x fewer top entries x 32 B = 32x smaller!) */
#define SS_VAULT_V2_PROFILE_100M_MACROS  ((uint32_t)((SS_VAULT_PROFILE_100M_BLOCKS + 15u) / 16u))
#define SS_VAULT_V2_PROFILE_1B_MACROS    ((uint32_t)((SS_VAULT_PROFILE_1B_BLOCKS   + 15u) / 16u))
#define SS_VAULT_V2_PROFILE_10B_MACROS   ((uint32_t)((SS_VAULT_PROFILE_10B_BLOCKS  + 15u) / 16u))
#define SS_VAULT_V2_PROFILE_100B_MACROS  ((uint32_t)((SS_VAULT_PROFILE_100B_BLOCKS + 15u) / 16u))
#define SS_VAULT_V2_PROFILE_1T_MACROS    ((uint32_t)((SS_VAULT_PROFILE_1T_BLOCKS   + 15u) / 16u))

#define SS_VAULT_V2_PROFILE_100M_TOP_BYTES  ((uint64_t)SS_VAULT_V2_PROFILE_100M_MACROS * 32ULL)
#define SS_VAULT_V2_PROFILE_1B_TOP_BYTES    ((uint64_t)SS_VAULT_V2_PROFILE_1B_MACROS   * 32ULL)
#define SS_VAULT_V2_PROFILE_10B_TOP_BYTES   ((uint64_t)SS_VAULT_V2_PROFILE_10B_MACROS  * 32ULL)
#define SS_VAULT_V2_PROFILE_100B_TOP_BYTES  ((uint64_t)SS_VAULT_V2_PROFILE_100B_MACROS * 32ULL)
#define SS_VAULT_V2_PROFILE_1T_TOP_BYTES    ((uint64_t)SS_VAULT_V2_PROFILE_1T_MACROS   * 32ULL)

_Static_assert(SS_VAULT_V2_PROFILE_100M_MACROS    == 1526u,        "v2 100M macros must be 1,526");
_Static_assert(SS_VAULT_V2_PROFILE_1B_MACROS      == 15259u,       "v2 1B macros must be 15,259");
_Static_assert(SS_VAULT_V2_PROFILE_10B_MACROS     == 152588u,      "v2 10B macros must be 152,588");
_Static_assert(SS_VAULT_V2_PROFILE_100B_MACROS    == 1525879u,     "v2 100B macros must be 1,525,879");
_Static_assert(SS_VAULT_V2_PROFILE_1T_MACROS      == 15258790u,    "v2 1T macros must be 15,258,790");

_Static_assert(SS_VAULT_V2_PROFILE_100M_TOP_BYTES == 48832ULL,     "v2 100M top index must be 48,832 B (~48 KiB)");
_Static_assert(SS_VAULT_V2_PROFILE_1B_TOP_BYTES   == 488288ULL,    "v2 1B top index must be 488,288 B (~477 KiB)");
_Static_assert(SS_VAULT_V2_PROFILE_10B_TOP_BYTES  == 4882816ULL,   "v2 10B top index must be 4,882,816 B (~4.66 MiB)");
_Static_assert(SS_VAULT_V2_PROFILE_100B_TOP_BYTES == 48828128ULL,  "v2 100B top index must be 48,828,128 B (~46.57 MiB)");
_Static_assert(SS_VAULT_V2_PROFILE_1T_TOP_BYTES   == 488281280ULL, "v2 1T top index must be 488,281,280 B (~465.66 MiB)");

#define SS_SB_HILBERT48_MASK     (UINT64_C(0x0000FFFFFFFFFFFF))
#define SS_SB_HWM1_OP_TUNNEL_N4  ((uint8_t)0x06u)

typedef enum SsSuperBlockN3aTrit {
    SS_SB_N3A_VACUUM_SKIP = 0u, /* pruned in O(1) without touching .hwm1 shard */
    SS_SB_N3A_ACTIVE      = 1u, /* active searchable super-block */
    SS_SB_N3A_PINNED      = 2u  /* pinned/certified super-block */
} SsSuperBlockN3aTrit;

typedef enum SsSuperBlockFlags {
    SS_SB_FLAG_NONE          = 0u,
    SS_SB_FLAG_ZLIB          = (1u << 0u),
    SS_SB_FLAG_DEDUP         = (1u << 1u),
    SS_SB_FLAG_VIRTUAL       = (1u << 2u),
    SS_SB_FLAG_PINNED        = (1u << 3u),
    SS_SB_FLAG_HWM1_VERIFIED = (1u << 4u),
    SS_SB_FLAG_MULTI_FRAME   = (1u << 5u),
    SS_SB_FLAG_RANS256       = (1u << 6u), /* AG08 256 B L1d non-dyadic rANS */
    SS_SB_FLAG_AR2_SOFTSHAPE = (1u << 7u)  /* AG03 reversible AR(2) softshape lifting */
} SsSuperBlockFlags;

typedef enum SsMacroBlockFlags {
    SS_MACRO_FLAG_NONE         = 0u,
    SS_MACRO_FLAG_ALLOCATED    = (1u << 0u), /* compact 32 B/entry sub-slab allocated */
    SS_MACRO_FLAG_VIRTUAL_SPAN = (1u << 1u), /* macro contains virtual-span slots */
    SS_MACRO_FLAG_PINNED       = (1u << 2u), /* macro contains >= 1 pinned slot */
    SS_MACRO_FLAG_TETRA_SEALED = (1u << 3u)  /* AG06 Tetranacci tag populated */
} SsMacroBlockFlags;

typedef enum SsVaultCodecId {
    SS_VAULT_CODEC_DIRECT        = 0u, /* Honest Obstruction Thm 1 literal fallback */
    SS_VAULT_CODEC_RANS256       = 1u, /* AG08 256 B L1d non-dyadic rANS */
    SS_VAULT_CODEC_AR2_SOFTSHAPE = 2u, /* AG03 reversible integer AR(2) lifting */
    SS_VAULT_CODEC_ZLIB          = 3u  /* zlib LZ77+Huffman when strictly smaller */
} SsVaultCodecId;

/* ------------------------------------------------------------------------- */
/* 2. _Static_assert-Locked 64 B (v1) & 32 B (v2) POD Super-Block Structs    */
/* ------------------------------------------------------------------------- */

typedef struct SsSuperBlockIndex64 {
    _Alignas(64) uint64_t pbit_key;      /* [0..7]   48-bit Hilbert | 16-bit Zeckendorf */
    uint64_t token_offset;               /* [8..15]  exact global token position (0..10^12+) */
    uint64_t shard_byte_offset;          /* [16..23] byte offset inside `.hwm1` shard */
    uint32_t shard_id;                   /* [24..27] `.hwm1` shard identifier */
    uint32_t compressed_bytes;           /* [28..31] sealed `.hwm1` frame span in bytes */
    uint32_t u58_digest;                 /* [32..35] low 32 bits of U58 content digest */
    uint32_t mac32;                      /* [36..39] IMP-3 keyed ARX MAC32 tag */
    uint8_t  sketch[SS_SB_SKETCH_BYTES]; /* [40..59] 12 B hist + 4 x uint16 LE anchors */
    uint8_t  n3a_trit;                   /* [60]     0=VACUUM/skip, 1=active, 2=pinned */
    uint8_t  flags;                      /* [61]     SsSuperBlockFlags bitmask */
    uint16_t token_count;                /* [62..63] exact token count in this block */
} SsSuperBlockIndex64;

_Static_assert(sizeof(SsSuperBlockIndex64) == 64u,
               "AP-2: SsSuperBlockIndex64 must be 64 B");
_Static_assert(_Alignof(SsSuperBlockIndex64) == 64u,
               "AP-2: SsSuperBlockIndex64 must be 64 B cache-line aligned");
_Static_assert(offsetof(SsSuperBlockIndex64, pbit_key) == 0u,
               "SsSuperBlockIndex64.pbit_key offset must be 0");
_Static_assert(offsetof(SsSuperBlockIndex64, token_offset) == 8u,
               "SsSuperBlockIndex64.token_offset offset must be 8");
_Static_assert(offsetof(SsSuperBlockIndex64, shard_byte_offset) == 16u,
               "SsSuperBlockIndex64.shard_byte_offset offset must be 16");
_Static_assert(offsetof(SsSuperBlockIndex64, shard_id) == 24u,
               "SsSuperBlockIndex64.shard_id offset must be 24");
_Static_assert(offsetof(SsSuperBlockIndex64, compressed_bytes) == 28u,
               "SsSuperBlockIndex64.compressed_bytes offset must be 28");
_Static_assert(offsetof(SsSuperBlockIndex64, u58_digest) == 32u,
               "SsSuperBlockIndex64.u58_digest offset must be 32");
_Static_assert(offsetof(SsSuperBlockIndex64, mac32) == 36u,
               "SsSuperBlockIndex64.mac32 offset must be 36");
_Static_assert(offsetof(SsSuperBlockIndex64, sketch) == 40u,
               "SsSuperBlockIndex64.sketch offset must be 40");
_Static_assert(offsetof(SsSuperBlockIndex64, n3a_trit) == 60u,
               "SsSuperBlockIndex64.n3a_trit offset must be 60");
_Static_assert(offsetof(SsSuperBlockIndex64, flags) == 61u,
               "SsSuperBlockIndex64.flags offset must be 61");
_Static_assert(offsetof(SsSuperBlockIndex64, token_count) == 62u,
               "SsSuperBlockIndex64.token_count offset must be 62");

/*
 * v2 Compact 32 B Super-Block Descriptor (drops redundant `token_offset = block_id * 4096`
 * and algebraically derivable `pbit_key`, adds AG06 Tetranacci k=4 self-sync tag).
 */
typedef struct SsSuperBlockIndex32 {
    _Alignas(32) uint32_t shard_byte_offset; /* [0..3]   byte offset inside `.hwm1` shard (<= 4 GiB) */
    uint32_t compressed_bytes;               /* [4..7]   sealed `.hwm1` frame span in bytes */
    uint32_t u58_digest;                     /* [8..11]  low 32 bits of U58 content digest */
    uint32_t mac32;                          /* [12..15] IMP-3 + AG09 keyed ARX MAC32 tag */
    uint16_t shard_id;                       /* [16..17] `.hwm1` shard identifier (0..65535) */
    uint16_t tetra_tag;                      /* [18..19] AG06 16-bit Tetranacci self-sync tag (no 1111) */
    uint16_t token_count;                    /* [20..21] exact token count in this block */
    uint16_t sub_offset_meta;                /* [22..23] bits[0..11]=tok_off%4096, bits[12..15]=domain_lo */
    uint8_t  sketch6[SS_SB_SKETCH6_BYTES];   /* [24..29] 2 B 4-nibble hist + 2 x uint16 LE anchors */
    uint8_t  n3a_trit;                       /* [30]     0=VACUUM/skip, 1=active, 2=pinned */
    uint8_t  flags;                          /* [31]     SsSuperBlockFlags bitmask (incl. codec flags) */
} SsSuperBlockIndex32;

_Static_assert(sizeof(SsSuperBlockIndex32) == 32u,
               "AP-2: SsSuperBlockIndex32 must be 32 B");
_Static_assert(_Alignof(SsSuperBlockIndex32) == 32u,
               "AP-2: SsSuperBlockIndex32 must be 32 B aligned");
_Static_assert(offsetof(SsSuperBlockIndex32, shard_byte_offset) == 0u,
               "SsSuperBlockIndex32.shard_byte_offset offset must be 0");
_Static_assert(offsetof(SsSuperBlockIndex32, compressed_bytes) == 4u,
               "SsSuperBlockIndex32.compressed_bytes offset must be 4");
_Static_assert(offsetof(SsSuperBlockIndex32, u58_digest) == 8u,
               "SsSuperBlockIndex32.u58_digest offset must be 8");
_Static_assert(offsetof(SsSuperBlockIndex32, mac32) == 12u,
               "SsSuperBlockIndex32.mac32 offset must be 12");
_Static_assert(offsetof(SsSuperBlockIndex32, shard_id) == 16u,
               "SsSuperBlockIndex32.shard_id offset must be 16");
_Static_assert(offsetof(SsSuperBlockIndex32, tetra_tag) == 18u,
               "SsSuperBlockIndex32.tetra_tag offset must be 18");
_Static_assert(offsetof(SsSuperBlockIndex32, token_count) == 20u,
               "SsSuperBlockIndex32.token_count offset must be 20");
_Static_assert(offsetof(SsSuperBlockIndex32, sub_offset_meta) == 22u,
               "SsSuperBlockIndex32.sub_offset_meta offset must be 22");
_Static_assert(offsetof(SsSuperBlockIndex32, sketch6) == 24u,
               "SsSuperBlockIndex32.sketch6 offset must be 24");
_Static_assert(offsetof(SsSuperBlockIndex32, n3a_trit) == 30u,
               "SsSuperBlockIndex32.n3a_trit offset must be 30");
_Static_assert(offsetof(SsSuperBlockIndex32, flags) == 31u,
               "SsSuperBlockIndex32.flags offset must be 31");

/*
 * v2 Level-1 Macro-Block Directory Entry (32 B per 65,536-token macro = 16 super-blocks).
 * All-zero entry is a valid empty sparse mmap page (0 page faults on open).
 */
typedef struct SsMacroBlockDir32 {
    _Alignas(32) uint64_t occ_mask;          /* [0..7]   [0..15] active, [16..31] pinned, [32..47] vac, [48..63] virt */
    uint32_t sub_slab_id;                    /* [8..11]  compact 32 B/entry sub-slab index (valid if ALLOCATED) */
    uint32_t agg_u58_xor;                    /* [12..15] XOR aggregate of active sub-block u58_digest values */
    uint16_t tetra_tag;                      /* [16..17] AG06 16-bit Tetranacci self-sync tag (no 1111) */
    uint16_t active_count;                   /* [18..19] popcount(occ_mask & 0xFFFF) active sub-blocks (0..16) */
    uint16_t virtual_template_id;            /* [20..21] virtual-span template handle (valid if VIRTUAL_SPAN) */
    uint8_t  macro_n3a_trit;                 /* [22]     0=VACUUM/skip macro, 1=active, 2=pinned */
    uint8_t  macro_flags;                    /* [23]     SsMacroBlockFlags bitmask */
    uint32_t virtual_domain_id;              /* [24..27] domain id for virtual-span macros */
    uint32_t reserved_mac32;                 /* [28..31] macro integrity summary */
} SsMacroBlockDir32;

_Static_assert(sizeof(SsMacroBlockDir32) == 32u,
               "AP-2: SsMacroBlockDir32 must be 32 B");
_Static_assert(_Alignof(SsMacroBlockDir32) == 32u,
               "AP-2: SsMacroBlockDir32 must be 32 B aligned");
_Static_assert(offsetof(SsMacroBlockDir32, occ_mask) == 0u,
               "SsMacroBlockDir32.occ_mask offset must be 0");
_Static_assert(offsetof(SsMacroBlockDir32, sub_slab_id) == 8u,
               "SsMacroBlockDir32.sub_slab_id offset must be 8");
_Static_assert(offsetof(SsMacroBlockDir32, agg_u58_xor) == 12u,
               "SsMacroBlockDir32.agg_u58_xor offset must be 12");
_Static_assert(offsetof(SsMacroBlockDir32, tetra_tag) == 16u,
               "SsMacroBlockDir32.tetra_tag offset must be 16");
_Static_assert(offsetof(SsMacroBlockDir32, active_count) == 18u,
               "SsMacroBlockDir32.active_count offset must be 18");
_Static_assert(offsetof(SsMacroBlockDir32, virtual_template_id) == 20u,
               "SsMacroBlockDir32.virtual_template_id offset must be 20");
_Static_assert(offsetof(SsMacroBlockDir32, macro_n3a_trit) == 22u,
               "SsMacroBlockDir32.macro_n3a_trit offset must be 22");
_Static_assert(offsetof(SsMacroBlockDir32, macro_flags) == 23u,
               "SsMacroBlockDir32.macro_flags offset must be 23");
_Static_assert(offsetof(SsMacroBlockDir32, virtual_domain_id) == 24u,
               "SsMacroBlockDir32.virtual_domain_id offset must be 24");
_Static_assert(offsetof(SsMacroBlockDir32, reserved_mac32) == 28u,
               "SsMacroBlockDir32.reserved_mac32 offset must be 28");

/* ------------------------------------------------------------------------- */
/* 3. Fibonacci Zeckendorf (16-bit) & 48-Bit 2D Hilbert pbit Key Addressing  */
/* ------------------------------------------------------------------------- */

static inline bool ss_sb_is_valid_zeckendorf16(uint16_t code) {
    return (uint16_t)(code & (uint16_t)(code >> 1u)) == 0u;
}

static inline uint16_t ss_sb_zeckendorf16_encode(uint32_t value) {
    static const uint16_t fib16[16] = {
        1u, 2u, 3u, 5u, 8u, 13u, 21u, 34u,
        55u, 89u, 144u, 233u, 377u, 610u, 987u, 1597u
    };
    uint32_t rem = value % (uint32_t)SS_SB_ZECKENDORF_MOD;
    uint16_t code = 0u;
    int i = 15;
    while (i >= 0) {
        if (rem >= (uint32_t)fib16[i]) {
            rem -= (uint32_t)fib16[i];
            code = (uint16_t)(code | (uint16_t)(1u << (uint32_t)i));
            i -= 2; /* enforce non-adjacent Fibonacci bits */
        } else {
            i -= 1;
        }
    }
    return code;
}

static inline uint64_t ss_sb_hilbert48_xy2d(uint32_t x24, uint32_t y24) {
    uint32_t cx = x24 & 0x00FFFFFFu;
    uint32_t cy = y24 & 0x00FFFFFFu;
    uint64_t d = 0u;
    for (int bit = 23; bit >= 0; --bit) {
        uint32_t rx = (cx >> (uint32_t)bit) & 1u;
        uint32_t ry = (cy >> (uint32_t)bit) & 1u;
        d = (d << 2u) | (uint64_t)((3u * rx) ^ ry);
        if (ry == 0u) {
            if (rx == 1u) {
                cx ^= 0x00FFFFFFu;
                cy ^= 0x00FFFFFFu;
            }
            uint32_t tmp = cx;
            cx = cy;
            cy = tmp;
        }
    }
    return d & SS_SB_HILBERT48_MASK;
}

static inline uint64_t ss_sb_splitmix64_step(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30u)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27u)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31u);
}

/*
 * Compute a 64-bit `pbit_key` combining:
 *   - bits [0..47]:  48-bit 2D Hilbert curve index of (x24, y24), where
 *                    x24 encodes domain + block locality and y24 encodes sig.
 *   - bits [48..63]: 16-bit non-adjacent Fibonacci Zeckendorf code
 *                    guaranteeing zero adjacent 1-bits: (z & (z >> 1)) == 0.
 */
static inline uint64_t ss_sb_pbit_key(
    uint32_t domain_id,
    uint64_t block_id,
    uint64_t sig
) {
    uint32_t x24 = (uint32_t)(((uint64_t)(domain_id & 0xFFu) << 16u)
                 ^ (block_id & UINT64_C(0x00FFFFFF))
                 ^ ((block_id >> 24u) * UINT64_C(0x9E3779B1))) & 0x00FFFFFFu;
    uint32_t y24 = (uint32_t)((sig ^ (sig >> 24u) ^ (sig >> 48u)) & UINT64_C(0x00FFFFFF));
    uint64_t h48 = ss_sb_hilbert48_xy2d(x24, y24);

    uint64_t z_mix = ss_sb_splitmix64_step(
        ((uint64_t)domain_id << 32u) ^ block_id ^ sig
    );
    uint16_t zeck16 = ss_sb_zeckendorf16_encode((uint32_t)(z_mix % (uint64_t)SS_SB_ZECKENDORF_MOD));
    return (((uint64_t)zeck16) << (uint64_t)SS_SB_ZECKENDORF_SHIFT) | h48;
}

static inline bool ss_sb_pbit_has_valid_zeckendorf(uint64_t pbit_key) {
    uint16_t zeck16 = (uint16_t)(pbit_key >> (uint64_t)SS_SB_ZECKENDORF_SHIFT);
    return ss_sb_is_valid_zeckendorf16(zeck16);
}

/* Algebraically derive exact token_offset & pbit_key from SsSuperBlockIndex32 */
static inline uint64_t ss_sb_token_offset32(
    uint64_t block_id,
    uint32_t super_block_tokens,
    const SsSuperBlockIndex32 *entry
) {
    uint64_t base = block_id * (uint64_t)super_block_tokens;
    if (entry == NULL) {
        return base;
    }
    return base + (uint64_t)(entry->sub_offset_meta & 0x0FFFu);
}

static inline uint64_t ss_sb_pbit_key32(
    uint64_t block_id,
    const SsSuperBlockIndex32 *entry
) {
    if (entry == NULL) {
        return 0u;
    }
    uint32_t domain_id = (uint32_t)((entry->sub_offset_meta >> 12u) & 0x0Fu);
    return ss_sb_pbit_key(domain_id, block_id, (uint64_t)entry->u58_digest);
}

/* ------------------------------------------------------------------------- */
/* 4. AG06 Zero-LUT Broadword rank64/select64 & Tetranacci (k=4) Self-Sync   */
/* ------------------------------------------------------------------------- */

/* Pure SWAR zero-LUT 64-bit popcount (zero builtins, zero libc calls) */
static inline uint32_t ss_sb_popcount64(uint64_t x) {
    x = x - ((x >> 1u) & UINT64_C(0x5555555555555555));
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2u) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4u)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
    return (uint32_t)((x * UINT64_C(0x0101010101010101)) >> 56u);
}

/* AG06: Zero-LUT Broadword rank64 (count of 1-bits strictly below `pos`) */
static inline uint32_t ss_sb_rank64(uint64_t x, uint32_t pos) {
    if (pos == 0u) {
        return 0u;
    }
    uint64_t mask = (pos >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << pos) - UINT64_C(1));
    return ss_sb_popcount64(x & mask);
}

/* AG06 / C02: Zero-LUT Broadword select64 (0 PDEP, exact select(rank(i)) == i) */
static inline uint32_t ss_sb_select64(uint64_t x, uint32_t k) {
    if (k >= ss_sb_popcount64(x)) {
        return 64u;
    }
    uint32_t pos = 0u;
    uint32_t c = ss_sb_popcount64(x & UINT64_C(0xFFFFFFFF));
    if (k >= c) { k -= c; x >>= 32u; pos += 32u; }
    c = ss_sb_popcount64(x & UINT64_C(0xFFFF));
    if (k >= c) { k -= c; x >>= 16u; pos += 16u; }
    c = ss_sb_popcount64(x & UINT64_C(0xFF));
    if (k >= c) { k -= c; x >>= 8u; pos += 8u; }
    c = ss_sb_popcount64(x & UINT64_C(0xF));
    if (k >= c) { k -= c; x >>= 4u; pos += 4u; }
    c = ss_sb_popcount64(x & UINT64_C(0x3));
    if (k >= c) { k -= c; x >>= 2u; pos += 2u; }
    if (k >= (uint32_t)(x & UINT64_C(1))) { pos += 1u; }
    return pos;
}

/* AG06: Self-synchronizing Tetranacci (k=4) predicate — catches 100% of forbidden 1111 runs */
static inline bool ss_sb_is_valid_tetranacci16(uint16_t code) {
    uint16_t run4 = (uint16_t)(code & (uint16_t)(code >> 1u)
                  & (uint16_t)(code >> 2u) & (uint16_t)(code >> 3u));
    return run4 == 0u;
}

static inline uint16_t ss_sb_tetranacci16_encode(uint32_t value) {
    static const uint16_t tetra16[16] = {
        1u, 2u, 4u, 8u, 15u, 29u, 56u, 108u,
        208u, 401u, 773u, 1490u, 2872u, 5536u, 10671u, 20569u
    };
    uint32_t rem = value % (uint32_t)SS_SB_TETRA16_MOD;
    uint16_t code = 0u;
    for (int i = 15; i >= 0; --i) {
        if (rem >= (uint32_t)tetra16[i]) {
            rem -= (uint32_t)tetra16[i];
            code = (uint16_t)(code | (uint16_t)(1u << (uint32_t)i));
        }
    }
    return code;
}

static inline uint32_t ss_sb_tetranacci16_decode(uint16_t code) {
    static const uint16_t tetra16[16] = {
        1u, 2u, 4u, 8u, 15u, 29u, 56u, 108u,
        208u, 401u, 773u, 1490u, 2872u, 5536u, 10671u, 20569u
    };
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        if ((code >> i) & 1u) {
            acc += (uint32_t)tetra16[i];
        }
    }
    return acc;
}

/* Deterministic AG06 Tetranacci tag authenticating block metadata (forbidden 1111 = 0%) */
static inline uint16_t ss_sb_block_tetra_tag(
    uint64_t block_id,
    uint32_t u58_digest,
    uint32_t mac32,
    uint32_t shard_byte_offset
) {
    uint64_t mix = ss_sb_splitmix64_step(
        (block_id * UINT64_C(0x9E3779B97F4A7C15))
        ^ ((uint64_t)u58_digest << 32u)
        ^ ((uint64_t)mac32 << 16u)
        ^ (uint64_t)shard_byte_offset
    );
    return ss_sb_tetranacci16_encode((uint32_t)(mix % (uint64_t)SS_SB_TETRA16_MOD));
}

/* ------------------------------------------------------------------------- */
/* 5. AG09 Reversible 8-Round 64-Bit HWM1 ARX Seal (128/128 Tamper Catch)    */
/* ------------------------------------------------------------------------- */

static inline uint64_t ss_sb_hwm1_arx_fwd(uint64_t block, uint32_t key) {
    uint32_t x = (uint32_t)(block >> 32u);
    uint32_t y = (uint32_t)(block & 0xFFFFFFFFu);
    for (uint32_t r = 0u; r < 8u; ++r) {
        x = (((x >> 8u) | (x << 24u)) + y) ^ (key + r * 0x9E3779B9u);
        y = ((y << 3u) | (y >> 29u)) ^ x;
    }
    return ((uint64_t)x << 32u) | (uint64_t)y;
}

static inline uint64_t ss_sb_hwm1_arx_inv(uint64_t block, uint32_t key) {
    uint32_t x = (uint32_t)(block >> 32u);
    uint32_t y = (uint32_t)(block & 0xFFFFFFFFu);
    for (int r = 7; r >= 0; --r) {
        uint32_t t = y ^ x;
        y = (t >> 3u) | (t << 29u);
        uint32_t u = (x ^ (key + (uint32_t)r * 0x9E3779B9u)) - y;
        x = (u << 8u) | (u >> 24u);
    }
    return ((uint64_t)x << 32u) | (uint64_t)y;
}

/* ------------------------------------------------------------------------- */
/* 6. AG05 w=32 Banded F_2 Ribbon Eval & AG03 Reversible AR(2) Lifting       */
/* ------------------------------------------------------------------------- */

/* Branchless AG05 w=32 banded F_2 Ribbon inner product over `sol[start..start+31]` */
static inline uint8_t ss_sb_ribbon_w32_eval(
    const uint8_t *sol,
    uint32_t start,
    uint32_t coeff32
) {
    if (sol == NULL) {
        return 0u;
    }
    uint8_t acc = 0u;
    uint32_t c = coeff32;
    for (uint32_t j = 0u; j < (uint32_t)SS_SB_RIBBON_W; ++j) {
        uint8_t mask = (uint8_t)(0u - (c & 1u));
        acc ^= (uint8_t)(sol[start + j] & mask);
        c >>= 1u;
    }
    return acc;
}

/* AG03: Exact modular reversible integer AR(2) lifting (memcmp == 0 for all uint32_t) */
static inline void ss_sb_ar2_lift_u32_fwd(uint32_t *w, size_t n) {
    if (w == NULL || n < 2u) {
        return;
    }
    for (size_t i = n - 1u; i >= 2u; --i) {
        uint32_t pred = (uint32_t)((w[i - 1u] << 1u) - w[i - 2u]);
        w[i] = (uint32_t)(w[i] - pred);
    }
    w[1] = (uint32_t)(w[1] - w[0]);
}

static inline void ss_sb_ar2_lift_u32_inv(uint32_t *w, size_t n) {
    if (w == NULL || n < 2u) {
        return;
    }
    w[1] = (uint32_t)(w[1] + w[0]);
    for (size_t i = 2u; i < n; ++i) {
        uint32_t pred = (uint32_t)((w[i - 1u] << 1u) - w[i - 2u]);
        w[i] = (uint32_t)(w[i] + pred);
    }
}

/* ------------------------------------------------------------------------- */
/* 7. O(1) Sketch Scoring with N3a Vacuum-Skip Pruning (20 B v1 & 6 B v2)    */
/* ------------------------------------------------------------------------- */

static inline uint16_t ss_sb_load_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

/*
 * Score a candidate 20-byte sketch against a query 20-byte sketch with N3a pruning.
 *   - Returns 0 immediately when `n3a_trit == SS_SB_N3A_VACUUM_SKIP` (0).
 *   - Bytes [0..11]: 12-bin quantized trigram/token histogram intersection (0..3060).
 *   - Bytes [12..19]: 4 x uint16 LE salient-anchor exact matches (+1024 each, 0..4096).
 *   - Pinned certification bonus: +64 when `n3a_trit == SS_SB_N3A_PINNED` and score > 0.
 */
static inline uint32_t ss_sb_score_sketch_raw(
    const uint8_t query_sketch[SS_SB_SKETCH_BYTES],
    const uint8_t block_sketch[SS_SB_SKETCH_BYTES],
    uint8_t n3a_trit
) {
    if (query_sketch == NULL || block_sketch == NULL) {
        return 0u;
    }
    if (n3a_trit == (uint8_t)SS_SB_N3A_VACUUM_SKIP) {
        return 0u;
    }

    uint32_t score = 0u;
    for (size_t i = 0u; i < (size_t)SS_SB_HIST_BYTES; ++i) {
        uint8_t qv = query_sketch[i];
        uint8_t bv = block_sketch[i];
        score += (uint32_t)(qv < bv ? qv : bv);
    }

    uint16_t block_anchors[SS_SB_ANCHOR_SLOTS];
    for (size_t j = 0u; j < (size_t)SS_SB_ANCHOR_SLOTS; ++j) {
        block_anchors[j] = ss_sb_load_le16(block_sketch + (size_t)SS_SB_HIST_BYTES + j * 2u);
    }

    for (size_t i = 0u; i < (size_t)SS_SB_ANCHOR_SLOTS; ++i) {
        uint16_t qa = ss_sb_load_le16(query_sketch + (size_t)SS_SB_HIST_BYTES + i * 2u);
        if (qa == 0u) {
            continue;
        }
        for (size_t j = 0u; j < (size_t)SS_SB_ANCHOR_SLOTS; ++j) {
            if (qa == block_anchors[j]) {
                score += 1024u;
                break;
            }
        }
    }

    if (score > 0u && n3a_trit == (uint8_t)SS_SB_N3A_PINNED) {
        score += 64u;
    }
    return score;
}

static inline uint32_t ss_sb_score_sketch(
    const SsSuperBlockIndex64 *entry,
    const uint8_t query_sketch[SS_SB_SKETCH_BYTES]
) {
    if (entry == NULL || query_sketch == NULL) {
        return 0u;
    }
    return ss_sb_score_sketch_raw(query_sketch, entry->sketch, entry->n3a_trit);
}

/*
 * Score a compact 6-byte v2 sketch (2 B 4-nibble histogram + 2 x uint16 LE anchors)
 * with N3a vacuum-skip pruning.
 */
static inline uint32_t ss_sb_score_sketch6_raw(
    const uint8_t query_sketch6[SS_SB_SKETCH6_BYTES],
    const uint8_t block_sketch6[SS_SB_SKETCH6_BYTES],
    uint8_t n3a_trit
) {
    if (query_sketch6 == NULL || block_sketch6 == NULL) {
        return 0u;
    }
    if (n3a_trit == (uint8_t)SS_SB_N3A_VACUUM_SKIP) {
        return 0u;
    }

    uint32_t score = 0u;
    for (size_t i = 0u; i < (size_t)SS_SB_SKETCH6_HIST_BYTES; ++i) {
        uint8_t qlo = (uint8_t)(query_sketch6[i] & 0x0Fu);
        uint8_t blo = (uint8_t)(block_sketch6[i] & 0x0Fu);
        uint8_t qhi = (uint8_t)((query_sketch6[i] >> 4u) & 0x0Fu);
        uint8_t bhi = (uint8_t)((block_sketch6[i] >> 4u) & 0x0Fu);
        score += (uint32_t)(qlo < blo ? qlo : blo) * 16u;
        score += (uint32_t)(qhi < bhi ? qhi : bhi) * 16u;
    }

    uint16_t ba0 = ss_sb_load_le16(block_sketch6 + 2u);
    uint16_t ba1 = ss_sb_load_le16(block_sketch6 + 4u);
    uint16_t qa0 = ss_sb_load_le16(query_sketch6 + 2u);
    uint16_t qa1 = ss_sb_load_le16(query_sketch6 + 4u);
    if (qa0 != 0u && (qa0 == ba0 || qa0 == ba1)) {
        score += 1024u;
    }
    if (qa1 != 0u && (qa1 == ba0 || qa1 == ba1)) {
        score += 1024u;
    }

    if (score > 0u && n3a_trit == (uint8_t)SS_SB_N3A_PINNED) {
        score += 64u;
    }
    return score;
}

static inline uint32_t ss_sb_score_sketch32(
    const SsSuperBlockIndex32 *entry,
    const uint8_t query_sketch6[SS_SB_SKETCH6_BYTES]
) {
    if (entry == NULL || query_sketch6 == NULL) {
        return 0u;
    }
    return ss_sb_score_sketch6_raw(query_sketch6, entry->sketch6, entry->n3a_trit);
}

#ifdef __cplusplus
}
#endif

#endif /* SOVEREIGN_CONTEXT_VAULT_O1_H */
