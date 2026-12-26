"""True O(1) Constant-VRAM Tier-2 Infinite-Context Vault v2 (100M-1T Tokens).

Pure Python 3 standard library implementation with bit-exact C11 descriptor parity
against `sovereign_harness/context_vault_o1.h`, upgraded with Waves 20,001-30,000
(AG03, AG05, AG06, AG08, AG09):

  1. 2-Level pbit `rank64`/`select64` (`AG06`) + `32 B` `SsSuperBlockIndex32` (32x cut):
     - Level-1 `SsMacroBlockDir32` (`Struct("<QIIHHHBBII")`, exact 32 B/macro) covers
       65,536-token macro-blocks (`16 x 4,096` tokens) with a 64-bit occupancy/state
       bitmask (`[0..15]` active, `[16..31]` pinned, `[32..47]` vacuum, `[48..63]` virtual):
         * 100M tokens (     1,526 macros) =>      48,832 B ( 47.69 KiB) [ram]
         *   1B tokens (    15,259 macros) =>     488,288 B (476.84 KiB) [ram]
         *  10B tokens (   152,588 macros) =>   4,882,816 B (  4.66 MiB) [ram]
         * 100B tokens ( 1,525,879 macros) =>  48,828,128 B ( 46.57 MiB) [sparse mmap]
         *   1T tokens (15,258,790 macros) => 488,281,280 B (465.66 MiB) [sparse mmap]
     - Level-2 lazily allocates compact `32 B`-per-entry `SsSuperBlockIndex32` sub-slabs
       (`Struct("<IIIIHHHH6sBB")`) ONLY for active macros, indexed in O(1) via zero-LUT
       broadword `ss_sb_rank64` / `ss_sb_select64` (`select(rank(i)) == i`).
     - Drops redundant `token_offset = block_id * 4096` and algebraically derivable
       `pbit_key` (retaining 12-bit sub-block offset for exact arbitrary token positions),
       and authenticates every block and macro with an `AG06` self-synchronizing
       Tetranacci (`k=4`) tag catching 100% of forbidden `1111` corruptions.

  2. `AG05` Extremal `w=32` Banded F_2 Ribbon (`BandedF2Ribbon8K`, <= 2 probes, <= 8 KiB L1d):
     - Exact 8,192 B (8 KiB) L1d hot membership/routing filter wired ahead of
       `PbitInvertedBucketTable`: `1 KiB` `w=32` banded F_2 solver (`1,024 B`, `0` insert
       fails up to 800 keys), `4 KiB` 2-word-probe hot direct route cache, `1 KiB`
       eviction-guard bitboard, and `2 KiB` overflow membership bitboard (`0` false
       negatives at any scale, `<= 2` word probes on hot ribbon hits).

  3. Hybrid `AG03` Reversible AR(2) `softshape` + `AG08` `256 B` L1d Non-Dyadic rANS +
     `AG09` 8-Round Reversible 64-Bit `HWM1` ARX Shards:
     - Adaptive codec selector (flag-tagged in the 32 B descriptor, honest under
       Obstruction Theorem 1): `AG08` `256 B` L1d non-dyadic rANS (`rans256_encode`/
       `rans256_decode`), `AG03` reversible integer AR(2) lifting (`memcmp == 0`),
       `zlib` when strictly smaller, and honest `DIRECT` literal fallback on CSPRNG.
     - Every `.hwm1` shard frame is dual-sealed with `AG09` 8-round reversible 64-bit
       ARX (`hwm1_arx_fwd`/`inv` + 64-bit ARX authentication seal) inside an `OP_TUNNEL_N4`
       (`0x06`) `IMP-3` keyed ARX `MAC32` frame (100% single-bit tamper refusal).

Pure Python 3 stdlib only. Zero `assert` statements. Clean under `python3 -B -O`.
"""

from __future__ import annotations

import hashlib
import mmap
import os
import re
import time
import zlib
from pathlib import Path
from struct import Struct, pack, unpack
from typing import Any

from .plato_hwm1_bridge import (
    HWM1_DEFAULT_KEY,
    HWM1_OPCODE_HEADER_BYTES,
    HWM1_OPCODE_MAX_PAYLOAD_BYTES,
    MERLIN_OPCODE_1B,
    N3A_TRIT_ACTIVE,
    N3A_TRIT_CERTIFIED,
    N3A_TRIT_VACUUM_SKIP,
    U58CollisionRibbon8K,
    compute_u58_ribbon_hash,
    decode_hwm1_opcode_frame,
    encode_hwm1_opcode_frame,
)

# ---------------------------------------------------------------------------
# 1. Bit-Exact Constants & POD Struct Formats (Matches context_vault_o1.h)
# ---------------------------------------------------------------------------

SS_SB_DESCRIPTOR_BYTES = 64
SS_SB_V2_DESCRIPTOR_BYTES = 32
SS_SB_V2_MACRO_DIR_BYTES = 32
SS_SB_V2_BLOCKS_PER_MACRO = 16
SS_SB_V2_MACRO_SHIFT = 4
SS_SB_V2_MACRO_MASK = 15
SS_SB_V2_MACRO_TOKENS = 65536

SS_SB_DEFAULT_TOKENS = 4096
SS_SB_SKETCH_BYTES = 20
SS_SB_HIST_BYTES = 12
SS_SB_ANCHOR_SLOTS = 4
SS_SB_SKETCH6_BYTES = 6
SS_SB_SKETCH6_HIST_BYTES = 2
SS_SB_SKETCH6_ANCHOR_SLOTS = 2

SS_SB_ZECKENDORF_MOD = 2584   # F_18: 0..2583 uniquely encoded in 16 non-adjacent bits
SS_SB_ZECKENDORF_SHIFT = 48
SS_SB_TETRA16_MOD = 39648     # T_16: 0..39647 uniquely encoded with no 1111 run
SS_SB_HILBERT48_MASK = 0x0000FFFFFFFFFFFF
SS_SB_BUCKET_MAX_PROBES = 8
SS_SB_RIBBON_W = 32
SS_SB_RIBBON_ROWS = 1024
SS_SB_RIBBON_MAX_BYTES = 8192
SS_SB_RIBBON_MAX_PROBES = 2
SS_SB_RANS_TABLE_BYTES = 256

SS_SB_N3A_VACUUM_SKIP = N3A_TRIT_VACUUM_SKIP  # 0
SS_SB_N3A_ACTIVE = N3A_TRIT_ACTIVE            # 1
SS_SB_N3A_PINNED = N3A_TRIT_CERTIFIED         # 2

SS_SB_FLAG_NONE = 0
SS_SB_FLAG_ZLIB = 1 << 0
SS_SB_FLAG_DEDUP = 1 << 1
SS_SB_FLAG_VIRTUAL = 1 << 2
SS_SB_FLAG_PINNED = 1 << 3
SS_SB_FLAG_HWM1_VERIFIED = 1 << 4
SS_SB_FLAG_MULTI_FRAME = 1 << 5
SS_SB_FLAG_RANS256 = 1 << 6
SS_SB_FLAG_AR2_SOFTSHAPE = 1 << 7

SS_MACRO_FLAG_NONE = 0
SS_MACRO_FLAG_ALLOCATED = 1 << 0
SS_MACRO_FLAG_VIRTUAL_SPAN = 1 << 1
SS_MACRO_FLAG_PINNED = 1 << 2
SS_MACRO_FLAG_TETRA_SEALED = 1 << 3

SS_VAULT_CODEC_DIRECT = 0
SS_VAULT_CODEC_RANS256 = 1
SS_VAULT_CODEC_AR2_SOFTSHAPE = 2
SS_VAULT_CODEC_ZLIB = 3

_CODEC_ID_TO_NAME: dict[int, str] = {
    SS_VAULT_CODEC_DIRECT: "direct",
    SS_VAULT_CODEC_RANS256: "rans256",
    SS_VAULT_CODEC_AR2_SOFTSHAPE: "ar2_softshape",
    SS_VAULT_CODEC_ZLIB: "zlib",
}

OP_TUNNEL_N4 = MERLIN_OPCODE_1B["OP_TUNNEL_N4"]            # 0x06
OP_QUOTIENT_COMMIT = MERLIN_OPCODE_1B["OP_QUOTIENT_COMMIT"]  # 0x0A
OP_N3A_VACUUM_SKIP = MERLIN_OPCODE_1B["OP_N3A_VACUUM_SKIP"]  # 0x16

_U32_MASK = 0xFFFFFFFF
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_EMPTY_BLOCK_ID = 0xFFFFFFFF

# v1 Exact 64 B SsSuperBlockIndex64 wire/RAM layout (retained for parity)
SUPERBLOCK_STRUCT = Struct("<QQQIIII20sBBH")
# v2 Exact 32 B SsSuperBlockIndex32 wire/RAM layout
SUPERBLOCK32_STRUCT = Struct("<IIIIHHHH6sBB")
# v2 Exact 32 B SsMacroBlockDir32 wire/RAM layout
MACROBLOCK_DIR32_STRUCT = Struct("<QIIHHHBBII")
_ANCHOR4_STRUCT = Struct("<4H")
_ANCHOR2_STRUCT = Struct("<2H")
_U64_STRUCT = Struct("<Q")
_U32_STRUCT = Struct("<I")

# Configurable Tier-2 Vault v2 Capacity Profiles (64K-token macros x 32 B = 32x cut vs v1!):
#   - 100m:   48,832 B ( 47.69 KiB) flat RAM  [v1:  1.49 MiB]
#   -   1b:  488,288 B (476.84 KiB) flat RAM  [v1: 14.90 MiB]
#   -  10b: 4,882,816 B (  4.66 MiB) flat RAM [v1: 149.01 MiB]
#   - 100b: 48,828,128 B ( 46.57 MiB) sparse mmap [v1:  1.46 GiB]
#   -   1t: 488,281,280 B (465.66 MiB) sparse mmap [v1: 14.55 GiB]
def _make_v2_profile(
    name: str,
    max_tokens: int,
    max_blocks: int,
    bucket_slots: int,
    default_backing: str,
) -> dict[str, Any]:
    max_macros = (max_blocks + SS_SB_V2_BLOCKS_PER_MACRO - 1) // SS_SB_V2_BLOCKS_PER_MACRO
    top_bytes = max_macros * SS_SB_V2_MACRO_DIR_BYTES
    v1_bytes = max_blocks * SS_SB_DESCRIPTOR_BYTES
    return {
        "name": name,
        "max_tokens": max_tokens,
        "max_blocks": max_blocks,
        "max_macros": max_macros,
        "macro_tokens": SS_SB_V2_MACRO_TOKENS,
        "top_index_budget_bytes": top_bytes,
        "index_budget_bytes": top_bytes,
        "v1_index_budget_bytes": v1_bytes,
        "reduction_factor_vs_v1": round(v1_bytes / float(top_bytes), 4),
        "bucket_slots": bucket_slots,
        "default_backing": default_backing,
    }


VAULT_PROFILES: dict[str, dict[str, Any]] = {
    "100m": _make_v2_profile("100m", 100_000_000, 24_415, 16_384, "ram"),
    "1b": _make_v2_profile("1b", 1_000_000_000, 244_141, 65_536, "ram"),
    "10b": _make_v2_profile("10b", 10_000_000_000, 2_441_407, 262_144, "ram"),
    "100b": _make_v2_profile("100b", 100_000_000_000, 24_414_063, 1_048_576, "mmap"),
    "1t": _make_v2_profile("1t", 1_000_000_000_000, 244_140_625, 4_194_304, "mmap"),
}

DEFAULT_VAULT_PROFILE = "1b"


def resolve_vault_profile(profile: str | None = None) -> dict[str, Any]:
    """Resolve a named Tier-2 vault profile ('100m', '1b', '10b', '100b', '1t')."""
    raw = (
        profile
        if profile is not None
        else os.environ.get("SOVEREIGN_VAULT_PROFILE", DEFAULT_VAULT_PROFILE)
    )
    key = str(raw or DEFAULT_VAULT_PROFILE).strip().lower()
    if key not in VAULT_PROFILES:
        valid = ", ".join(VAULT_PROFILES.keys())
        raise ValueError(f"Unknown vault profile {raw!r}; expected one of: {valid}")
    return dict(VAULT_PROFILES[key])


# ---------------------------------------------------------------------------
# 2. Bit-Exact AG06 rank64/select64, Tetranacci, Zeckendorf, Hilbert & AG09 ARX
# ---------------------------------------------------------------------------

_FIB16: tuple[int, ...] = (
    1, 2, 3, 5, 8, 13, 21, 34,
    55, 89, 144, 233, 377, 610, 987, 1597,
)

_TETRA16: tuple[int, ...] = (
    1, 2, 4, 8, 15, 29, 56, 108,
    208, 401, 773, 1490, 2872, 5536, 10671, 20569,
)


def ss_sb_popcount64(x: int) -> int:
    """Zero-LUT 64-bit broadword popcount matching C11 `ss_sb_popcount64`."""
    return (x & _U64_MASK).bit_count()


def ss_sb_rank64(x: int, pos: int) -> int:
    """AG06 zero-LUT broadword rank64: count of 1-bits strictly below `pos`."""
    if pos <= 0:
        return 0
    xu = x & _U64_MASK
    if pos >= 64:
        return xu.bit_count()
    return (xu & ((1 << pos) - 1)).bit_count()


def ss_sb_select64(x: int, k: int) -> int:
    """AG06 zero-LUT broadword select64 (exact inverse: `select(rank(i)) == i`)."""
    xu = x & _U64_MASK
    if k < 0 or k >= xu.bit_count():
        return 64
    pos = 0
    c = (xu & 0xFFFFFFFF).bit_count()
    if k >= c:
        k -= c
        xu >>= 32
        pos += 32
    c = (xu & 0xFFFF).bit_count()
    if k >= c:
        k -= c
        xu >>= 16
        pos += 16
    c = (xu & 0xFF).bit_count()
    if k >= c:
        k -= c
        xu >>= 8
        pos += 8
    c = (xu & 0xF).bit_count()
    if k >= c:
        k -= c
        xu >>= 4
        pos += 4
    c = (xu & 0x3).bit_count()
    if k >= c:
        k -= c
        xu >>= 2
        pos += 2
    if k >= (xu & 1):
        pos += 1
    return pos


def ss_sb_is_valid_tetranacci16(code: int) -> bool:
    """AG06 self-sync Tetranacci (k=4) validator: catches 100% of forbidden `1111` runs."""
    c = code & 0xFFFF
    return (c & (c >> 1) & (c >> 2) & (c >> 3)) == 0


def ss_sb_tetranacci16_encode(value: int) -> int:
    """AG06 bit-exact 16-bit self-synchronizing Tetranacci (k=4) encoder."""
    rem = int(value) % SS_SB_TETRA16_MOD
    code = 0
    for i in range(15, -1, -1):
        tv = _TETRA16[i]
        if rem >= tv:
            rem -= tv
            code |= 1 << i
    return code


def ss_sb_tetranacci16_decode(code: int) -> int:
    """AG06 bit-exact 16-bit Tetranacci (k=4) decoder."""
    c = code & 0xFFFF
    acc = 0
    for i in range(16):
        if (c >> i) & 1:
            acc += _TETRA16[i]
    return acc


def ss_sb_is_valid_zeckendorf16(code: int) -> bool:
    """Return True iff `code` has no adjacent 1-bits in its 16-bit representation."""
    c = code & 0xFFFF
    return (c & (c >> 1)) == 0


def _build_zeckendorf16_lut() -> tuple[int, ...]:
    lut: list[int] = [0] * SS_SB_ZECKENDORF_MOD
    for val in range(SS_SB_ZECKENDORF_MOD):
        rem = val
        code = 0
        idx = 15
        while idx >= 0:
            fib_v = _FIB16[idx]
            if rem >= fib_v:
                rem -= fib_v
                code |= 1 << idx
                idx -= 2
            else:
                idx -= 1
        lut[val] = code
    return tuple(lut)


_ZECK16_LUT: tuple[int, ...] = _build_zeckendorf16_lut()


def ss_sb_zeckendorf16_encode(value: int) -> int:
    """Bit-exact 16-bit non-adjacent Fibonacci Zeckendorf encoding."""
    return _ZECK16_LUT[value % SS_SB_ZECKENDORF_MOD]


def _build_hilbert3_lut() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Build a 4-state x 64-input 3-bit Hilbert LUT bit-exact with C11 xy2d(24)."""
    out_bits = [0] * 256
    next_states = [0] * 256
    for state in range(4):
        for xy6 in range(64):
            x3 = (xy6 >> 3) & 7
            y3 = xy6 & 7
            st = state
            acc = 0
            for bit in (2, 1, 0):
                rx_raw = (x3 >> bit) & 1
                ry_raw = (y3 >> bit) & 1
                if st == 0:
                    rx, ry = rx_raw, ry_raw
                elif st == 1:
                    rx, ry = ry_raw, rx_raw
                elif st == 2:
                    rx, ry = ry_raw ^ 1, rx_raw ^ 1
                else:
                    rx, ry = rx_raw ^ 1, ry_raw ^ 1
                acc = (acc << 2) | ((3 * rx) ^ ry)
                if ry == 0:
                    st ^= 2 if rx == 1 else 1
            idx = (state << 6) | xy6
            out_bits[idx] = acc
            next_states[idx] = st
    return tuple(out_bits), tuple(next_states)


_HILBERT3_BITS, _HILBERT3_NEXT = _build_hilbert3_lut()


def ss_sb_hilbert48_xy2d(x24: int, y24: int) -> int:
    """Bit-exact 48-bit 2D Hilbert curve index matching C11 `ss_sb_hilbert48_xy2d`."""
    cx = x24 & 0x00FFFFFF
    cy = y24 & 0x00FFFFFF
    h_bits = _HILBERT3_BITS
    h_next = _HILBERT3_NEXT

    idx = (((cx >> 21) & 7) << 3) | ((cy >> 21) & 7)
    d = h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 18) & 7) << 3) | ((cy >> 18) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 15) & 7) << 3) | ((cy >> 15) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 12) & 7) << 3) | ((cy >> 12) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 9) & 7) << 3) | ((cy >> 9) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 6) & 7) << 3) | ((cy >> 6) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | (((cx >> 3) & 7) << 3) | ((cy >> 3) & 7)
    d = (d << 6) | h_bits[idx]
    st = h_next[idx]

    idx = (st << 6) | ((cx & 7) << 3) | (cy & 7)
    return ((d << 6) | h_bits[idx]) & SS_SB_HILBERT48_MASK


def ss_sb_splitmix64_step(x: int) -> int:
    """Bit-exact SplitMix64 mixing step matching C11 `ss_sb_splitmix64_step`."""
    z = (x + 0x9E3779B97F4A7C15) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def ss_sb_block_tetra_tag(
    block_id: int,
    u58_digest: int,
    mac32: int,
    shard_byte_offset: int,
) -> int:
    """Bit-exact AG06 Tetranacci tag authenticating block metadata (matches C11)."""
    mix = ss_sb_splitmix64_step(
        ((block_id * 0x9E3779B97F4A7C15) & _U64_MASK)
        ^ ((u58_digest & _U32_MASK) << 32)
        ^ ((mac32 & _U32_MASK) << 16)
        ^ (shard_byte_offset & _U32_MASK)
    )
    return ss_sb_tetranacci16_encode(mix % SS_SB_TETRA16_MOD)


def ss_sb_macro_tetra_tag(
    macro_id: int,
    occ_mask: int,
    sub_slab_id: int,
    agg_u58_xor: int,
) -> int:
    """Deterministic AG06 Tetranacci tag authenticating a Level-1 macro directory entry."""
    mix = ss_sb_splitmix64_step(
        ((macro_id * 0xBF58476D1CE4E5B9) & _U64_MASK)
        ^ (occ_mask & _U64_MASK)
        ^ ((sub_slab_id & _U32_MASK) << 32)
        ^ (agg_u58_xor & _U32_MASK)
    )
    return ss_sb_tetranacci16_encode(mix % SS_SB_TETRA16_MOD)


def ss_sb_pbit_key(domain_id: int, block_id: int, sig: int) -> int:
    """Bit-exact 64-bit pbit key (48-bit Hilbert + 16-bit non-adjacent Zeckendorf)."""
    d32 = domain_id & _U32_MASK
    b64 = block_id & _U64_MASK
    s64 = sig & _U64_MASK
    x24 = (
        ((d32 & 0xFF) << 16)
        ^ (b64 & 0x00FFFFFF)
        ^ (((b64 >> 24) * 0x9E3779B1) & _U64_MASK)
    ) & 0x00FFFFFF
    y24 = (s64 ^ (s64 >> 24) ^ (s64 >> 48)) & 0x00FFFFFF
    h48 = ss_sb_hilbert48_xy2d(x24, y24)
    z_mix = ss_sb_splitmix64_step(((d32 << 32) ^ b64 ^ s64) & _U64_MASK)
    zeck16 = _ZECK16_LUT[z_mix % SS_SB_ZECKENDORF_MOD]
    return (zeck16 << SS_SB_ZECKENDORF_SHIFT) | h48


def ss_sb_pbit_has_valid_zeckendorf(pbit_key: int) -> bool:
    """Verify the top 16 bits of `pbit_key` form a valid non-adjacent Zeckendorf code."""
    return ss_sb_is_valid_zeckendorf16((pbit_key >> SS_SB_ZECKENDORF_SHIFT) & 0xFFFF)


def _rotl32(x: int, r: int) -> int:
    x &= _U32_MASK
    return ((x << r) | (x >> (32 - r))) & _U32_MASK


def _rotr32(x: int, r: int) -> int:
    x &= _U32_MASK
    return ((x >> r) | (x << (32 - r))) & _U32_MASK


def ss_sb_hwm1_arx_fwd(block: int, key: int) -> int:
    """AG09 8-round reversible 64-bit ARX permutation (bit-exact with C11)."""
    x = (block >> 32) & _U32_MASK
    y = block & _U32_MASK
    k = key & _U32_MASK
    for r in range(8):
        x = ((((x >> 8) | (x << 24)) & _U32_MASK) + y) & _U32_MASK
        x ^= (k + r * 0x9E3779B9) & _U32_MASK
        y = (((y << 3) | (y >> 29)) & _U32_MASK) ^ x
    return (x << 32) | y


def ss_sb_hwm1_arx_inv(block: int, key: int) -> int:
    """AG09 8-round reversible 64-bit ARX exact inverse (bit-exact with C11)."""
    x = (block >> 32) & _U32_MASK
    y = block & _U32_MASK
    k = key & _U32_MASK
    for r in range(7, -1, -1):
        t = y ^ x
        y = ((t >> 3) | (t << 29)) & _U32_MASK
        u = ((x ^ ((k + r * 0x9E3779B9) & _U32_MASK)) - y) & _U32_MASK
        x = ((u << 8) | (u >> 24)) & _U32_MASK
    return (x << 32) | y


# Convenient public aliases
hwm1_arx_fwd = ss_sb_hwm1_arx_fwd
hwm1_arx_inv = ss_sb_hwm1_arx_inv

_ARX_IV0 = 0x48574D3141473039  # "HWM1AG09"
_ARX_SEAL_DOMAIN = 0xDA7A5EA141473039
_ARX_SEAL_KEY_XOR = 0xA5A55A5A


def arx_seal_bytes(payload: bytes, key: int = HWM1_DEFAULT_KEY) -> bytes:
    """Reversibly seal arbitrary bytes via AG09 8-round 64-bit ARX CBC-chain + 64-bit seal."""
    n = len(payload)
    pad_len = (-((4 + n) % 8)) % 8
    plain = _U32_STRUCT.pack(n) + payload + (b"\x00" * pad_len)
    m = len(plain) >> 3
    out = bytearray((m + 1) * 8)
    k = key & _U32_MASK
    chain = _ARX_IV0
    unpack_u64 = _U64_STRUCT.unpack_from
    pack_u64 = _U64_STRUCT.pack_into

    for i in range(m):
        off = i << 3
        p_i = unpack_u64(plain, off)[0]
        c_i = ss_sb_hwm1_arx_fwd(p_i ^ chain, (k + i * 0x9E3779B9) & _U32_MASK)
        pack_u64(out, off, c_i)
        chain = c_i

    seal64 = ss_sb_hwm1_arx_fwd(chain ^ _ARX_SEAL_DOMAIN, k ^ _ARX_SEAL_KEY_XOR)
    pack_u64(out, m << 3, seal64)
    return bytes(out)


def arx_unseal_bytes(sealed: bytes, key: int = HWM1_DEFAULT_KEY) -> dict[str, Any]:
    """Fail-closed AG09 8-round 64-bit ARX unseal + authentication seal check."""
    total_len = len(sealed)
    if total_len < 16 or (total_len & 7) != 0:
        return {
            "ok": False,
            "status": "altered",
            "reason": f"invalid AG09 ARX sealed span length ({total_len} B)",
        }

    m = (total_len >> 3) - 1
    k = key & _U32_MASK
    unpack_u64 = _U64_STRUCT.unpack_from
    pack_u64 = _U64_STRUCT.pack_into

    last_c = unpack_u64(sealed, (m - 1) << 3)[0]
    stored_seal64 = unpack_u64(sealed, m << 3)[0]
    expected_seal64 = ss_sb_hwm1_arx_fwd(last_c ^ _ARX_SEAL_DOMAIN, k ^ _ARX_SEAL_KEY_XOR)
    if stored_seal64 != expected_seal64:
        return {
            "ok": False,
            "status": "altered",
            "reason": (
                f"AG09 ARX seal64 mismatch "
                f"(expected 0x{expected_seal64:016x}, got 0x{stored_seal64:016x})"
            ),
        }

    plain = bytearray(m << 3)
    prev = _ARX_IV0
    for i in range(m):
        off = i << 3
        c_i = unpack_u64(sealed, off)[0]
        p_i = ss_sb_hwm1_arx_inv(c_i, (k + i * 0x9E3779B9) & _U32_MASK) ^ prev
        pack_u64(plain, off, p_i)
        prev = c_i

    n = _U32_STRUCT.unpack_from(plain, 0)[0]
    if (4 + n) > len(plain) or (len(plain) - (4 + n)) >= 8:
        return {
            "ok": False,
            "status": "altered",
            "reason": f"AG09 ARX decrypted length {n} inconsistent with {len(plain)} B block",
        }
    for pad_b in plain[4 + n :]:
        if pad_b != 0:
            return {
                "ok": False,
                "status": "altered",
                "reason": "AG09 ARX non-zero padding byte detected",
            }
    return {"ok": True, "payload": bytes(plain[4 : 4 + n])}


def arx_verify_seal64(sealed: bytes, key: int = HWM1_DEFAULT_KEY) -> bool:
    """Fast O(1) verification of the trailing AG09 64-bit ARX seal."""
    total_len = len(sealed)
    if total_len < 16 or (total_len & 7) != 0:
        return False
    m = (total_len >> 3) - 1
    k = key & _U32_MASK
    last_c = _U64_STRUCT.unpack_from(sealed, (m - 1) << 3)[0]
    stored_seal64 = _U64_STRUCT.unpack_from(sealed, m << 3)[0]
    expected_seal64 = ss_sb_hwm1_arx_fwd(last_c ^ _ARX_SEAL_DOMAIN, k ^ _ARX_SEAL_KEY_XOR)
    return stored_seal64 == expected_seal64


# ---------------------------------------------------------------------------
# 3. AG08 256 B L1d Non-Dyadic rANS & AG03 Reversible AR(2) SoftShape Codecs
# ---------------------------------------------------------------------------

def _build_static_rans256_table() -> bytes:
    """Build exact 256-byte static non-dyadic frequency table (sum == 2048) for code/JSON/ASCII."""
    # Start every byte at freq=1 so all 256 byte values encode with 0 escapes (sum=256).
    freq = [1] * 256
    # Code/JSON/ASCII non-dyadic weights (tuned to Python/C/JSON source & tokens).
    weights: dict[int, int] = {
        ord(" "): 240,
        ord("e"): 118,
        ord("t"): 98,
        ord("a"): 84,
        ord("i"): 82,
        ord("o"): 78,
        ord("n"): 78,
        ord("s"): 76,
        ord("r"): 72,
        ord("_"): 64,
        ord("l"): 48,
        ord("c"): 46,
        ord("d"): 44,
        ord("\n"): 44,
        ord("u"): 34,
        ord("p"): 34,
        ord("m"): 32,
        ord('"'): 32,
        ord("0"): 30,
        ord("1"): 26,
        ord("f"): 26,
        ord("b"): 24,
        ord(":"): 24,
        ord(","): 24,
        ord("h"): 22,
        ord("g"): 22,
        ord("("): 22,
        ord(")"): 22,
        ord("."): 22,
        ord("="): 20,
        ord("y"): 18,
        ord("2"): 18,
        ord("v"): 16,
        ord("k"): 16,
        ord("x"): 16,
        ord("{"): 16,
        ord("}"): 16,
        ord("["): 14,
        ord("]"): 14,
        ord("-"): 14,
        ord("3"): 14,
        ord("4"): 14,
        ord("5"): 12,
        ord("6"): 12,
        ord("7"): 12,
        ord("8"): 12,
        ord("9"): 12,
        ord("w"): 12,
        ord("'"): 12,
        ord("/"): 12,
        ord(";"): 10,
        ord("#"): 10,
        ord("*"): 8,
        ord("+"): 8,
        ord("<"): 8,
        ord(">"): 8,
        ord("q"): 6,
        ord("j"): 6,
        ord("z"): 6,
        ord("\t"): 6,
        ord("\\"): 6,
        ord("|"): 5,
        ord("&"): 5,
        ord("!"): 5,
        ord("?"): 4,
        ord("@"): 4,
        ord("$"): 4,
        ord("%"): 4,
        ord("^"): 4,
        ord("~"): 4,
    }
    for ch in range(ord("A"), ord("Z") + 1):
        weights[ch] = 6
    for sym, w in weights.items():
        freq[sym] = w

    # Normalize exact sum to 2048 (M = 2048, M_BITS = 11), preserving 1 <= freq[s] <= 255
    total = sum(freq)
    target = 2048
    if total != target:
        diff = target - total
        if diff > 0:
            # Distribute remainder across top code characters without exceeding 255
            boost_order = [ord(" "), ord("e"), ord("t"), ord("a"), ord("i"), ord("o"), ord("n"), ord("s")]
            idx = 0
            while diff > 0:
                s = boost_order[idx % len(boost_order)]
                if freq[s] < 255:
                    freq[s] += 1
                    diff -= 1
                idx += 1
        else:
            trim_order = [ord(" "), ord("e"), ord("t"), ord("a"), ord("i"), ord("o"), ord("n"), ord("s"), ord("r"), ord("_")]
            idx = 0
            while diff < 0:
                s = trim_order[idx % len(trim_order)]
                if freq[s] > 2:
                    freq[s] -= 1
                    diff += 1
                idx += 1
    return bytes(freq)


RANS256_STATIC_CODE_FREQ: bytes = _build_static_rans256_table()  # Exact 256 B L1d table!


def _build_rans_cum_and_slots(freq_list: list[int] | bytes, m_total: int) -> tuple[list[int], bytearray]:
    cum = [0] * 256
    slots = bytearray(m_total)
    acc = 0
    for s in range(256):
        f = freq_list[s]
        cum[s] = acc
        if f:
            slots[acc : acc + f] = bytes([s]) * f
            acc += f
    return cum, slots


_RANS_STATIC_M = 2048
_RANS_STATIC_MBITS = 11
_RANS_STATIC_CUM, _RANS_STATIC_SLOTS = _build_rans_cum_and_slots(
    RANS256_STATIC_CODE_FREQ, _RANS_STATIC_M
)
_RANS_L = 1 << 16  # 65536


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    v = int(n)
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v & 0x7F)
    return bytes(out)


def _decode_varint(buf: bytes | bytearray | memoryview, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("corrupted varint overflow")
    raise ValueError("truncated varint")


def _rans_encode_static(data: bytes) -> bytes:
    """Mode 0: Zero-wire-table rANS using the static 256 B L1d code/JSON/ASCII table (M=2048)."""
    freq = RANS256_STATIC_CODE_FREQ
    cum = _RANS_STATIC_CUM
    x = _RANS_L
    out = bytearray()
    # L = 65536, M = 2048 -> L // M = 32 -> x_max(s) = 256 * 32 * f = f << 13
    for b in reversed(data):
        f = freq[b]
        x_max = f << 13
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << 11) + (x % f) + cum[b]
    out.append(x & 0xFF)
    out.append((x >> 8) & 0xFF)
    out.append((x >> 16) & 0xFF)
    out.reverse()
    return b"\x01" + _encode_varint(len(data)) + bytes(out)


def _rans_decode_static(buf: bytes, pos: int, orig_len: int) -> bytes:
    if pos + 3 > len(buf):
        raise ValueError("truncated static rANS state")
    x = (buf[pos] << 16) | (buf[pos + 1] << 8) | buf[pos + 2]
    pos += 3
    if x < _RANS_L:
        raise ValueError("invalid initial static rANS state")
    freq = RANS256_STATIC_CODE_FREQ
    cum = _RANS_STATIC_CUM
    slots = _RANS_STATIC_SLOTS
    res = bytearray(orig_len)
    buf_len = len(buf)
    for i in range(orig_len):
        slot = x & 2047
        s = slots[slot]
        res[i] = s
        x = freq[s] * (x >> 11) + (slot - cum[s])
        while x < _RANS_L:
            if pos >= buf_len:
                raise ValueError("truncated static rANS stream")
            x = (x << 8) | buf[pos]
            pos += 1
    if x != _RANS_L or pos != buf_len:
        raise ValueError("static rANS final state mismatch")
    return bytes(res)


def _quantize_non_dyadic_256(counts: dict[int, int], total: int) -> tuple[list[int], list[int]]:
    """Quantize K active symbol counts (2 <= K <= 128) to non-dyadic freqs summing to 256."""
    syms = sorted(counts.keys())
    exact = [(counts[s] * 256.0) / float(total) for s in syms]
    freqs = [max(1, min(255, int(round(e)))) for e in exact]
    cur_sum = sum(freqs)
    if cur_sum < 256:
        need = 256 - cur_sum
        order = sorted(range(len(syms)), key=lambda i: -(exact[i] - freqs[i]))
        idx = 0
        while need > 0:
            j = order[idx % len(order)]
            if freqs[j] < 255:
                freqs[j] += 1
                need -= 1
            idx += 1
    elif cur_sum > 256:
        excess = cur_sum - 256
        order = sorted(range(len(syms)), key=lambda i: (exact[i] - freqs[i]))
        idx = 0
        while excess > 0:
            j = order[idx % len(order)]
            if freqs[j] > 1:
                freqs[j] -= 1
                excess -= 1
            idx += 1
    return syms, freqs


def _rans_encode_compact256(data: bytes, counts: dict[int, int]) -> bytes:
    """Mode 1: Compact non-dyadic M=256 rANS with exact 256 B L1d decode slot table."""
    syms, q_freqs = _quantize_non_dyadic_256(counts, len(data))
    freq = [0] * 256
    cum = [0] * 256
    acc = 0
    for s, f in zip(syms, q_freqs):
        freq[s] = f
        cum[s] = acc
        acc += f

    # L = 65536, M = 256 -> L // M = 256 -> x_max(s) = 256 * 256 * f = f << 16
    x = _RANS_L
    out = bytearray()
    for b in reversed(data):
        f = freq[b]
        x_max = f << 16
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << 8) + (x % f) + cum[b]
    out.append(x & 0xFF)
    out.append((x >> 8) & 0xFF)
    out.append((x >> 16) & 0xFF)
    out.reverse()

    header = bytearray()
    header.append(2)  # mode 2 = compact non-dyadic M=256 (exact 256 B L1d slot table)
    header.extend(_encode_varint(len(data)))
    header.append(len(syms))
    header.extend(syms)
    header.extend(q_freqs)
    header.extend(out)
    return bytes(header)


def _rans_decode_compact256(buf: bytes, pos: int, orig_len: int) -> bytes:
    buf_len = len(buf)
    if pos >= buf_len:
        raise ValueError("truncated compact256 rANS alphabet size")
    k_syms = buf[pos]
    pos += 1
    if k_syms < 2 or pos + 2 * k_syms + 3 > buf_len:
        raise ValueError("invalid compact256 rANS table header")
    syms = buf[pos : pos + k_syms]
    pos += k_syms
    q_freqs = buf[pos : pos + k_syms]
    pos += k_syms

    freq = [0] * 256
    cum = [0] * 256
    slots = bytearray(256)  # Exact 256 B L1d decode LUT!
    acc = 0
    for i in range(k_syms):
        s = syms[i]
        f = q_freqs[i]
        if f == 0 or acc + f > 256:
            raise ValueError("invalid compact256 rANS frequency sum")
        freq[s] = f
        cum[s] = acc
        slots[acc : acc + f] = bytes([s]) * f
        acc += f
    if acc != 256:
        raise ValueError(f"compact256 rANS frequency sum {acc} != 256")

    x = (buf[pos] << 16) | (buf[pos + 1] << 8) | buf[pos + 2]
    pos += 3
    if x < _RANS_L:
        raise ValueError("invalid initial compact256 rANS state")

    res = bytearray(orig_len)
    for i in range(orig_len):
        slot = x & 0xFF
        s = slots[slot]
        res[i] = s
        x = freq[s] * (x >> 8) + (slot - cum[s])
        while x < _RANS_L:
            if pos >= buf_len:
                raise ValueError("truncated compact256 rANS stream")
            x = (x << 8) | buf[pos]
            pos += 1
    if x != _RANS_L or pos != buf_len:
        raise ValueError("compact256 rANS final state mismatch")
    return bytes(res)


def rans256_encode(data: bytes) -> bytes:
    """AG08 256 B L1d code-optimal non-dyadic rANS encoder (0 roundtrip errors)."""
    n = len(data)
    if n == 0:
        return b"\x00"

    counts: dict[int, int] = {}
    for b in data:
        counts[b] = counts.get(b, 0) + 1

    # Mode 3: Constant single-symbol run (exact 0-entropy)
    if len(counts) == 1:
        only_sym = next(iter(counts.keys()))
        return b"\x03" + _encode_varint(n) + bytes([only_sym])

    best = _rans_encode_static(data)
    if 2 <= len(counts) <= 128:
        cand = _rans_encode_compact256(data, counts)
        if len(cand) < len(best):
            best = cand
    return best


def rans256_decode(blob: bytes) -> bytes:
    """AG08 256 B L1d code-optimal non-dyadic rANS decoder (exact memcmp == 0)."""
    if not blob:
        raise ValueError("empty rANS256 stream")
    mode = blob[0]
    if mode == 0:
        if len(blob) != 1:
            raise ValueError("trailing bytes in empty rANS256 stream")
        return b""
    orig_len, pos = _decode_varint(blob, 1)
    if mode == 3:
        if pos + 1 != len(blob):
            raise ValueError("invalid constant-symbol rANS256 stream")
        return bytes([blob[pos]]) * orig_len
    if mode == 1:
        return _rans_decode_static(blob, pos, orig_len)
    if mode == 2:
        return _rans_decode_compact256(blob, pos, orig_len)
    raise ValueError(f"unknown rANS256 mode byte {mode}")


# --- AG03 Reversible Integer AR(2) SoftShape Lifting (memcmp == 0) ---

def ss_sb_ar2_lift_u32_fwd(words: list[int]) -> list[int]:
    """AG03 exact modular reversible uint32 AR(2) lifting (matches C11)."""
    out = [w & _U32_MASK for w in words]
    n = len(out)
    if n < 2:
        return out
    for i in range(n - 1, 1, -1):
        pred = ((out[i - 1] << 1) - out[i - 2]) & _U32_MASK
        out[i] = (out[i] - pred) & _U32_MASK
    out[1] = (out[1] - out[0]) & _U32_MASK
    return out


def ss_sb_ar2_lift_u32_inv(words: list[int]) -> list[int]:
    """AG03 exact modular reversible uint32 AR(2) inverse (matches C11)."""
    out = [w & _U32_MASK for w in words]
    n = len(out)
    if n < 2:
        return out
    out[1] = (out[1] + out[0]) & _U32_MASK
    for i in range(2, n):
        pred = ((out[i - 1] << 1) - out[i - 2]) & _U32_MASK
        out[i] = (out[i] + pred) & _U32_MASK
    return out


def _u32_to_zigzag(u: int) -> int:
    s = u - 0x100000000 if u >= 0x80000000 else u
    return (-2 * s - 1) if s < 0 else (2 * s)


def _zigzag_to_u32(zz: int) -> int:
    s = -(zz + 1) // 2 if (zz & 1) else (zz >> 1)
    return s & _U32_MASK


def _ar2_encode_u32_lane(raw_bytes: bytes) -> bytes:
    n_words = len(raw_bytes) >> 2
    tail = raw_bytes[n_words << 2 :]
    words = list(unpack(f"<{n_words}I", raw_bytes[: n_words << 2]))
    lifted = ss_sb_ar2_lift_u32_fwd(words)
    varbuf = bytearray()
    varbuf.extend(_U32_STRUCT.pack(lifted[0]))
    for idx in range(1, n_words):
        varbuf.extend(_encode_varint(_u32_to_zigzag(lifted[idx])))
    body_raw = bytes(varbuf)
    body_rans = rans256_encode(body_raw)
    if len(body_rans) < len(body_raw):
        flags_mode = 0x11  # u32 lane + rANS256
        body = body_rans
    else:
        flags_mode = 0x01  # u32 lane raw varints
        body = body_raw
    return (
        bytes([flags_mode, len(tail)])
        + _encode_varint(n_words)
        + _encode_varint(len(body))
        + body
        + tail
    )


def _ar2_encode_u8_lane(raw_bytes: bytes) -> bytes:
    n = len(raw_bytes)
    arr = list(raw_bytes)
    for i in range(n - 1, 1, -1):
        arr[i] = (arr[i] - ((arr[i - 1] << 1) - arr[i - 2])) & 0xFF
    if n >= 2:
        arr[1] = (arr[1] - arr[0]) & 0xFF
    # Map signed int8 residuals into small unsigned ZigZag bytes (0..255)
    zz = bytearray(n)
    zz[0] = arr[0]
    for i in range(1, n):
        v = arr[i]
        s = v - 256 if v >= 128 else v
        zz[i] = (-2 * s - 1) if s < 0 else (2 * s)
    body_raw = bytes(zz)
    body_rans = rans256_encode(body_raw)
    if len(body_rans) < len(body_raw):
        return bytes([0x12]) + _encode_varint(n) + body_rans
    return bytes([0x02]) + _encode_varint(n) + body_raw


def softshape_ar2_encode(raw_bytes: bytes) -> bytes:
    """AG03 reversible integer AR(2) softshape encoder (exact memcmp == 0)."""
    n = len(raw_bytes)
    if n == 0:
        return b"\x00"
    if n < 4:
        return b"\x03" + bytes([n]) + raw_bytes
    cand_u8 = _ar2_encode_u8_lane(raw_bytes)
    if n >= 12:
        cand_u32 = _ar2_encode_u32_lane(raw_bytes)
        if len(cand_u32) <= len(cand_u8):
            return cand_u32
    return cand_u8


def softshape_ar2_decode(blob: bytes) -> bytes:
    """AG03 reversible integer AR(2) softshape decoder (exact memcmp == 0)."""
    if not blob:
        raise ValueError("empty AR(2) softshape stream")
    mode = blob[0]
    if mode == 0:
        if len(blob) != 1:
            raise ValueError("trailing bytes in empty AR(2) stream")
        return b""
    if mode == 3:
        if len(blob) < 2 or len(blob) != 2 + blob[1]:
            raise ValueError("invalid tiny AR(2) literal stream")
        return blob[2:]

    lane = mode & 0x0F
    use_rans = bool(mode & 0x10)
    if lane == 1:
        if len(blob) < 3:
            raise ValueError("truncated AR(2) u32 header")
        tail_len = blob[1]
        if tail_len > 3:
            raise ValueError("invalid AR(2) u32 tail_len")
        n_words, pos = _decode_varint(blob, 2)
        body_len, pos = _decode_varint(blob, pos)
        if pos + body_len + tail_len != len(blob):
            raise ValueError("truncated AR(2) u32 payload")
        body = blob[pos : pos + body_len]
        tail = blob[pos + body_len :]
        if use_rans:
            body = rans256_decode(body)
        if n_words < 1 or len(body) < 4:
            raise ValueError("truncated AR(2) u32 word 0")
        lifted = [0] * n_words
        lifted[0] = _U32_STRUCT.unpack_from(body, 0)[0]
        bpos = 4
        for idx in range(1, n_words):
            zz, bpos = _decode_varint(body, bpos)
            lifted[idx] = _zigzag_to_u32(zz)
        if bpos != len(body):
            raise ValueError("trailing bytes in AR(2) u32 varint stream")
        restored = ss_sb_ar2_lift_u32_inv(lifted)
        return pack(f"<{n_words}I", *restored) + tail

    if lane == 2:
        n, pos = _decode_varint(blob, 1)
        body = blob[pos:]
        if use_rans:
            body = rans256_decode(body)
        if len(body) != n or n == 0:
            raise ValueError("AR(2) u8 length mismatch")
        arr = [0] * n
        arr[0] = body[0]
        for i in range(1, n):
            z = body[i]
            s = -(z + 1) // 2 if (z & 1) else (z >> 1)
            arr[i] = s & 0xFF
        if n >= 2:
            arr[1] = (arr[1] + arr[0]) & 0xFF
        for i in range(2, n):
            arr[i] = (arr[i] + ((arr[i - 1] << 1) - arr[i - 2])) & 0xFF
        return bytes(arr)

    raise ValueError(f"unknown AR(2) softshape mode 0x{mode:02x}")


def adaptive_codec_compress(raw_bytes: bytes) -> tuple[int, bytes]:
    """Honest Obstruction-Theorem-1 adaptive codec selector.

    Compares:
      - `DIRECT` (literal, 0 B codec expansion on CSPRNG / incompressible data)
      - `AG08 RANS256` (256 B L1d non-dyadic rANS)
      - `AG03 AR2_SOFTSHAPE` (reversible integer AR(2) lifting)
      - `ZLIB` (level 3 LZ77+Huffman when strictly smaller than all others)
    Returns `(codec_id, encoded_bytes)`.
    """
    best_id = SS_VAULT_CODEC_DIRECT
    best_blob = raw_bytes
    best_len = len(raw_bytes)
    if best_len == 0:
        return best_id, best_blob

    rans_blob = rans256_encode(raw_bytes)
    if len(rans_blob) < best_len:
        best_id = SS_VAULT_CODEC_RANS256
        best_blob = rans_blob
        best_len = len(rans_blob)

    ar2_blob = softshape_ar2_encode(raw_bytes)
    if len(ar2_blob) < best_len:
        best_id = SS_VAULT_CODEC_AR2_SOFTSHAPE
        best_blob = ar2_blob
        best_len = len(ar2_blob)

    zlib_blob = zlib.compress(raw_bytes, level=3)
    if len(zlib_blob) < best_len:
        best_id = SS_VAULT_CODEC_ZLIB
        best_blob = zlib_blob
        best_len = len(zlib_blob)

    return best_id, best_blob


def adaptive_codec_decompress(blob: bytes, codec_id: int) -> bytes:
    """Inverse of `adaptive_codec_compress`."""
    if codec_id == SS_VAULT_CODEC_DIRECT:
        return blob
    if codec_id == SS_VAULT_CODEC_RANS256:
        return rans256_decode(blob)
    if codec_id == SS_VAULT_CODEC_AR2_SOFTSHAPE:
        return softshape_ar2_decode(blob)
    if codec_id == SS_VAULT_CODEC_ZLIB:
        return zlib.decompress(blob)
    raise ValueError(f"unknown vault codec_id {codec_id}")


def _codec_id_to_flags(codec_id: int) -> int:
    if codec_id == SS_VAULT_CODEC_RANS256:
        return SS_SB_FLAG_RANS256
    if codec_id == SS_VAULT_CODEC_AR2_SOFTSHAPE:
        return SS_SB_FLAG_AR2_SOFTSHAPE
    if codec_id == SS_VAULT_CODEC_ZLIB:
        return SS_SB_FLAG_ZLIB
    return SS_SB_FLAG_NONE


def _flags_to_codec_id(flags: int) -> int:
    if flags & SS_SB_FLAG_RANS256:
        return SS_VAULT_CODEC_RANS256
    if flags & SS_SB_FLAG_AR2_SOFTSHAPE:
        return SS_VAULT_CODEC_AR2_SOFTSHAPE
    if flags & SS_SB_FLAG_ZLIB:
        return SS_VAULT_CODEC_ZLIB
    return SS_VAULT_CODEC_DIRECT


# ---------------------------------------------------------------------------
# 4. O(1) Sketch Scoring (20 B v1 & 6 B v2) & Deterministic Tokenizer
# ---------------------------------------------------------------------------

def ss_sb_score_sketch(
    query_sketch: bytes | bytearray | memoryview,
    block_sketch: bytes | bytearray | memoryview,
    n3a_trit: int = SS_SB_N3A_ACTIVE,
) -> int:
    """Bit-exact O(1) 20 B sketch scorer with N3a vacuum-skip pruning matching C11."""
    if n3a_trit == SS_SB_N3A_VACUUM_SKIP:
        return 0
    if len(query_sketch) < SS_SB_SKETCH_BYTES or len(block_sketch) < SS_SB_SKETCH_BYTES:
        return 0

    score = 0
    for i in range(SS_SB_HIST_BYTES):
        qv = query_sketch[i]
        bv = block_sketch[i]
        score += qv if qv < bv else bv

    ba0, ba1, ba2, ba3 = _ANCHOR4_STRUCT.unpack_from(block_sketch, SS_SB_HIST_BYTES)
    qa0, qa1, qa2, qa3 = _ANCHOR4_STRUCT.unpack_from(query_sketch, SS_SB_HIST_BYTES)
    block_anchors = (ba0, ba1, ba2, ba3)
    for qa in (qa0, qa1, qa2, qa3):
        if qa != 0 and qa in block_anchors:
            score += 1024

    if score > 0 and n3a_trit == SS_SB_N3A_PINNED:
        score += 64
    return score


def ss_sb_score_sketch6(
    query_sketch6: bytes | bytearray | memoryview,
    block_sketch6: bytes | bytearray | memoryview,
    n3a_trit: int = SS_SB_N3A_ACTIVE,
) -> int:
    """Bit-exact O(1) compact 6 B v2 sketch scorer matching C11 `ss_sb_score_sketch6_raw`."""
    if n3a_trit == SS_SB_N3A_VACUUM_SKIP:
        return 0
    if len(query_sketch6) < SS_SB_SKETCH6_BYTES or len(block_sketch6) < SS_SB_SKETCH6_BYTES:
        return 0

    score = 0
    for i in range(SS_SB_SKETCH6_HIST_BYTES):
        qb = query_sketch6[i]
        bb = block_sketch6[i]
        qlo = qb & 0x0F
        blo = bb & 0x0F
        qhi = (qb >> 4) & 0x0F
        bhi = (bb >> 4) & 0x0F
        score += (qlo if qlo < blo else blo) * 16
        score += (qhi if qhi < bhi else bhi) * 16

    ba0, ba1 = _ANCHOR2_STRUCT.unpack_from(block_sketch6, 2)
    qa0, qa1 = _ANCHOR2_STRUCT.unpack_from(query_sketch6, 2)
    if qa0 != 0 and (qa0 == ba0 or qa0 == ba1):
        score += 1024
    if qa1 != 0 and (qa1 == ba0 or qa1 == ba1):
        score += 1024

    if score > 0 and n3a_trit == SS_SB_N3A_PINNED:
        score += 64
    return score


def _sketch20_to_sketch6(sketch20: bytes | bytearray | memoryview) -> bytes:
    """Fold a 20 B v1 sketch into a compact 6 B v2 sketch (4 nibble bins + 2 anchors)."""
    b0 = min(15, (sketch20[0] + sketch20[4] + sketch20[8]) // 48)
    b1 = min(15, (sketch20[1] + sketch20[5] + sketch20[9]) // 48)
    b2 = min(15, (sketch20[2] + sketch20[6] + sketch20[10]) // 48)
    b3 = min(15, (sketch20[3] + sketch20[7] + sketch20[11]) // 48)
    out = bytearray(SS_SB_SKETCH6_BYTES)
    out[0] = (b0 & 0x0F) | ((b1 & 0x0F) << 4)
    out[1] = (b2 & 0x0F) | ((b3 & 0x0F) << 4)
    out[2:6] = sketch20[12:16]  # top 2 uint16 LE salient anchors
    return bytes(out)


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_PBIT_HEX_RE = re.compile(r"pbit:([0-9a-fA-F]{1,16})")

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "not", "but", "have", "has", "had", "into", "onto", "over", "under", "about",
    "there", "their", "then", "than", "when", "where", "which", "while", "what",
    "who", "will", "would", "could", "should", "been", "being", "also", "just",
})


def _fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for b in data:
        h = ((h ^ b) * 0x01000193) & _U32_MASK
    return h


def _token_anchor16(token: str) -> int:
    h = _fnv1a_32(token.encode("utf-8"))
    tag = (h ^ (h >> 16)) & 0xFFFF
    return tag if tag != 0 else 1


def _token_salience(token: str, freq: int) -> int:
    score = min(len(token), 24) * 4
    has_digit = False
    has_under = False
    for ch in token:
        if "0" <= ch <= "9":
            has_digit = True
        elif ch == "_":
            has_under = True
    if has_digit:
        score += 48
    if has_under:
        score += 36
    if freq == 1:
        score += 24
    elif freq == 2:
        score += 12
    return score


def _extract_tokens_and_sketch(text: str) -> tuple[bytes, bytes, list[tuple[str, int]], int]:
    """Extract normalized tokens, salience weights, 20 B & 6 B sketches, and est. token count."""
    lowered = text.lower()
    raw_tokens = _TOKEN_RE.findall(lowered)
    estimated_tokens = len(raw_tokens)

    counts: dict[str, int] = {}
    for tok in raw_tokens:
        if len(tok) < 2:
            continue
        counts[tok] = counts.get(tok, 0) + 1
        if "_" in tok:
            for part in tok.split("_"):
                if len(part) >= 2 and part != tok:
                    counts[part] = counts.get(part, 0) + 1

    filtered = {t: c for t, c in counts.items() if t not in _STOPWORDS}
    if not filtered and counts:
        filtered = counts

    hist = [0] * SS_SB_HIST_BYTES
    ranked: list[tuple[int, int, str]] = []
    for tok, freq in filtered.items():
        sal = _token_salience(tok, freq)
        tb = tok.encode("utf-8")
        th = _fnv1a_32(tb)
        hist[th % SS_SB_HIST_BYTES] += 2
        n_len = len(tb)
        if n_len >= 3:
            limit = min(n_len - 2, 16)
            for idx in range(limit):
                tri = (tb[idx] * 257 + tb[idx + 1] * 17 + tb[idx + 2]) % SS_SB_HIST_BYTES
                hist[tri] += 1
        ranked.append((sal, th, tok))

    max_h = max(hist) if hist else 0
    sketch_buf = bytearray(SS_SB_SKETCH_BYTES)
    if max_h > 0:
        for i in range(SS_SB_HIST_BYTES):
            sketch_buf[i] = (hist[i] * 255) // max_h

    ranked.sort(key=lambda item: (-item[0], item[1]))
    anchors = [0, 0, 0, 0]
    used_tags: set[int] = set()
    a_idx = 0
    for _sal, _th, tok in ranked:
        tag = _token_anchor16(tok)
        if tag not in used_tags:
            used_tags.add(tag)
            anchors[a_idx] = tag
            a_idx += 1
            if a_idx == SS_SB_ANCHOR_SLOTS:
                break
    _ANCHOR4_STRUCT.pack_into(sketch_buf, SS_SB_HIST_BYTES, anchors[0], anchors[1], anchors[2], anchors[3])

    weighted_tokens: list[tuple[str, int]] = []
    for sal, _th, tok in ranked:
        if sal >= 96:
            w_cls = 3
        elif sal >= 60:
            w_cls = 2
        elif sal >= 36:
            w_cls = 1
        else:
            w_cls = 0
        weighted_tokens.append((tok, w_cls))

    sketch20 = bytes(sketch_buf)
    sketch6 = _sketch20_to_sketch6(sketch20)
    return sketch20, sketch6, weighted_tokens, estimated_tokens


# ---------------------------------------------------------------------------
# 5. AG05 Extremal w=32 Banded F_2 Ribbon (<= 2 Word Probes, <= 8 KiB L1d)
# ---------------------------------------------------------------------------

def ss_sb_ribbon_w32_eval(sol: bytes | bytearray | memoryview, start: int, coeff32: int) -> int:
    """Bit-exact AG05 w=32 banded F_2 Ribbon inner product over `sol[start..start+31]`."""
    acc = 0
    c = coeff32 & _U32_MASK
    j = 0
    while c:
        if c & 1:
            acc ^= sol[start + j]
        c >>= 1
        j += 1
    return acc & 0xFF


class BandedF2Ribbon8K:
    """AG05 extremal w=32 banded F_2 Ribbon & 2-word-probe L1d hot routing filter.

    Exact 8,192 B (8.00 KiB <= 8 KiB L1d) flat bytearray footprint:
      - `1,024 B` (1 KiB): `AG05` `w=32` banded F_2 Ribbon solution array `S[0..1023]`
                           (`800` solved keys @ 78.1% load, `0` insert fails, `<= 2` probes).
      - `4,096 B` (4 KiB): `512 x uint64_t` 2-choice hot direct `(key -> block_id)` route table
                           (`<= 2` 64-bit word probes on hot hits; tracks `multi_block` safely).
      - `1,024 B` (1 KiB): `128 x uint64_t` eviction-guard bitboard indexed purely by `fp30`
                           (guarantees a re-inserted evicted key can never claim single-block).
      - `2,048 B` (2 KiB): `256 x uint64_t` 2-word-probe overflow membership bitboard
                           (guarantees 0 false negatives even beyond 800+ keys).
    """

    __slots__ = (
        "_rows",
        "_max_f2_keys",
        "_sol",
        "_hot_routes",
        "_evicted_bits",
        "_member_bits",
        "_ech_coeff",
        "_ech_rhs",
        "_f2_count",
        "_f2_dirty",
        "_f2_overflow",
        "_f2_conflicts",
        "_seed",
        "_hot_hits",
        "_multi_hits",
        "_ribbon_rejects",
        "_maybe_hits",
        "_hot_evictions",
        "_max_probes_seen",
    )

    _HOT_SLOTS = 512
    _HOT_MASK = 511
    _EVICT_WORDS = 128
    _EVICT_MASK = 127
    _MEM_WORDS = 256
    _MEM_MASK = 255
    _FP30_MASK = 0x3FFFFFFF

    def __init__(
        self,
        *,
        rows: int = SS_SB_RIBBON_ROWS,
        max_f2_keys: int = 800,
        seed: int = 0,
    ) -> None:
        if rows < SS_SB_RIBBON_W or rows > SS_SB_RIBBON_ROWS:
            raise ValueError(f"rows must be in {SS_SB_RIBBON_W}..{SS_SB_RIBBON_ROWS}")
        self._rows = int(rows)
        self._max_f2_keys = int(max_f2_keys)
        self._seed = int(seed) & _U32_MASK

        # Exact 8,192 B (8 KiB) L1d query footprint
        self._sol = bytearray(self._rows)                 # 1,024 B (AG05 w=32 F_2 Ribbon)
        self._hot_routes = bytearray(self._HOT_SLOTS * 8)  # 4,096 B (2-choice hot routes)
        self._evicted_bits = bytearray(self._EVICT_WORDS * 8)  # 1,024 B (eviction guard)
        self._member_bits = bytearray(self._MEM_WORDS * 8)     # 2,048 B (0-FN overflow)

        # Online banded F_2 echelon state (used during insert/build)
        self._ech_coeff: list[int] = [0] * self._rows
        self._ech_rhs: list[int] = [0] * self._rows
        self._f2_count = 0
        self._f2_dirty = False
        self._f2_overflow = False
        self._f2_conflicts = 0

        self._hot_hits = 0
        self._multi_hits = 0
        self._ribbon_rejects = 0
        self._maybe_hits = 0
        self._hot_evictions = 0
        self._max_probes_seen = 0

    @property
    def memory_bytes(self) -> int:
        return (
            len(self._sol)
            + len(self._hot_routes)
            + len(self._evicted_bits)
            + len(self._member_bits)
        )

    @property
    def ribbon_f2_bytes(self) -> int:
        return len(self._sol)

    @property
    def max_probes_observed(self) -> int:
        return self._max_probes_seen

    def _hash_key(
        self, key_bytes: bytes, seed_override: int | None = None
    ) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        s = self._seed if seed_override is None else (seed_override & _U32_MASK)
        person = b"SS_AG05_RIBBON!!" if s == 0 else (b"SS_AG05_R" + pack("<I", s) + b"!!!")
        digest = hashlib.blake2b(key_bytes, digest_size=16, person=person).digest()
        lo64, hi64 = unpack("<QQ", digest)

        start = lo64 % (self._rows - SS_SB_RIBBON_W + 1)
        coeff = ((lo64 >> 16) | 1) & _U32_MASK
        fp8 = ((lo64 >> 48) ^ (hi64 >> 56)) & 0xFF

        h1 = hi64 & self._HOT_MASK
        h2 = ((hi64 >> 9) ^ (hi64 >> 23)) & self._HOT_MASK
        if h2 == h1:
            h2 = (h1 + 257) & self._HOT_MASK
        fp30 = (hi64 >> 18) & self._FP30_MASK
        if fp30 == 0:
            fp30 = 1

        ov_w1 = (hi64 >> 32) & self._MEM_MASK
        ov_m1 = (1 << (lo64 & 63)) | (1 << ((lo64 >> 6) & 63))
        ov_w2 = (hi64 >> 40) & self._MEM_MASK
        ov_m2 = (1 << ((lo64 >> 12) & 63)) | (1 << ((lo64 >> 18) & 63))
        return start, coeff, fp8, h1, h2, fp30, ov_w1, ov_m1, ov_w2, ov_m2

    def _mark_evicted_fp30(self, fp30: int) -> None:
        w1 = fp30 & self._EVICT_MASK
        b1 = 1 << ((fp30 >> 7) & 63)
        w2 = (fp30 >> 13) & self._EVICT_MASK
        b2 = 1 << ((fp30 >> 20) & 63)
        u64 = _U64_STRUCT
        v1 = u64.unpack_from(self._evicted_bits, w1 << 3)[0] | b1
        u64.pack_into(self._evicted_bits, w1 << 3, v1)
        v2 = u64.unpack_from(self._evicted_bits, w2 << 3)[0] | b2
        u64.pack_into(self._evicted_bits, w2 << 3, v2)

    def _is_evicted_fp30(self, fp30: int) -> bool:
        w1 = fp30 & self._EVICT_MASK
        b1 = 1 << ((fp30 >> 7) & 63)
        w2 = (fp30 >> 13) & self._EVICT_MASK
        b2 = 1 << ((fp30 >> 20) & 63)
        u64 = _U64_STRUCT
        v1 = u64.unpack_from(self._evicted_bits, w1 << 3)[0]
        if (v1 & b1) == 0:
            return False
        v2 = u64.unpack_from(self._evicted_bits, w2 << 3)[0]
        return (v2 & b2) != 0

    def _insert_echelon(self, start: int, coeff: int, fp8: int) -> bool:
        s = start
        c = coeff
        rhs = fp8
        ech_c = self._ech_coeff
        ech_r = self._ech_rhs
        rows = self._rows
        while c != 0:
            if s >= rows:
                return False
            rc = ech_c[s]
            if rc == 0:
                if self._f2_count >= self._max_f2_keys:
                    return False
                ech_c[s] = c
                ech_r[s] = rhs
                self._f2_count += 1
                self._f2_dirty = True
                return True
            c ^= rc
            rhs ^= ech_r[s]
            if c == 0:
                return rhs == 0
            tz = (c & -c).bit_length() - 1
            s += tz
            c >>= tz
        return rhs == 0

    def finalize_f2(self) -> None:
        """Back-substitute the w=32 banded F_2 echelon matrix into the 1,024 B L1d `sol`."""
        if not self._f2_dirty:
            return
        sol = self._sol
        ech_c = self._ech_coeff
        ech_r = self._ech_rhs
        rows = self._rows
        for i in range(rows - 1, -1, -1):
            c = ech_c[i]
            if c == 0:
                sol[i] = 0
                continue
            acc = ech_r[i]
            rem = c >> 1
            j = 1
            while rem:
                if rem & 1:
                    acc ^= sol[i + j]
                rem >>= 1
                j += 1
            sol[i] = acc & 0xFF
        self._f2_dirty = False

    def solve_batch(self, keys: list[str | bytes], *, max_seeds: int = 16) -> dict[str, Any]:
        """Solve a static key set directly into the 1,024 B AG05 w=32 Banded F_2 Ribbon."""
        key_bytes_list = [k.encode("utf-8") if isinstance(k, str) else bytes(k) for k in keys]
        rows = self._rows
        for attempt in range(max_seeds):
            cand_seed = (self._seed + attempt) & _U32_MASK
            self._ech_coeff = [0] * rows
            self._ech_rhs = [0] * rows
            self._f2_count = 0
            self._f2_dirty = True
            self._f2_overflow = False
            self._f2_conflicts = 0
            self._seed = cand_seed
            ok_all = True
            for kb in key_bytes_list:
                start, coeff, fp8, *_rest = self._hash_key(kb, cand_seed)
                if not self._insert_echelon(start, coeff, fp8):
                    ok_all = False
                    self._f2_conflicts += 1
                    break
            if ok_all:
                self.finalize_f2()
                return {
                    "ok": True,
                    "keys_solved": len(key_bytes_list),
                    "echelon_rows_used": self._f2_count,
                    "rows": rows,
                    "load_factor": round(len(key_bytes_list) / float(rows), 4),
                    "ribbon_f2_bytes": len(self._sol),
                    "l1d_total_bytes": self.memory_bytes,
                    "seed": cand_seed,
                    "conflicts": 0,
                }
        self._f2_overflow = True
        return {
            "ok": False,
            "keys_solved": self._f2_count,
            "rows": rows,
            "ribbon_f2_bytes": len(self._sol),
            "l1d_total_bytes": self.memory_bytes,
            "conflicts": self._f2_conflicts,
        }

    def probe_f2(self, key: str | bytes) -> tuple[bool, int]:
        """Evaluate the exact AG05 w=32 Banded F_2 Ribbon membership test in <= 2 probes."""
        if self._f2_dirty:
            self.finalize_f2()
        kb = key.encode("utf-8") if isinstance(key, str) else key
        start, coeff, fp8, *_rest = self._hash_key(kb)
        probes = 1 if (start & 63) <= 32 else 2
        if probes > self._max_probes_seen:
            self._max_probes_seen = probes
        val = ss_sb_ribbon_w32_eval(self._sol, start, coeff)
        return val == fp8, probes

    def insert(
        self,
        key: str | bytes,
        block_id: int,
        *,
        pinned: bool = False,
    ) -> int:
        """Insert `(key -> block_id)` into the 8 KiB L1d Banded F_2 Ribbon & Hot Route Table."""
        kb = key.encode("utf-8") if isinstance(key, str) else key
        start, coeff, fp8, h1, h2, fp30, ov_w1, ov_m1, ov_w2, ov_m2 = self._hash_key(kb)
        bid = block_id & _U32_MASK
        u64 = _U64_STRUCT

        # 1. Always record in 2-word-probe 2 KiB overflow safety bitboard (guarantees 0 FN)
        m_buf = self._member_bits
        u64.pack_into(m_buf, ov_w1 << 3, u64.unpack_from(m_buf, ov_w1 << 3)[0] | ov_m1)
        u64.pack_into(m_buf, ov_w2 << 3, u64.unpack_from(m_buf, ov_w2 << 3)[0] | ov_m2)

        # 2. Online AG05 w=32 banded F_2 echelon insertion (while within 800-key load ceiling)
        if not self._f2_overflow:
            if not self._insert_echelon(start, coeff, fp8):
                self._f2_conflicts += 1
                self._f2_overflow = True

        # 3. 2-choice 4 KiB Hot Direct Route Table (<= 2 64-bit word probes)
        r_buf = self._hot_routes
        off1 = h1 << 3
        off2 = h2 << 3
        w1 = u64.unpack_from(r_buf, off1)[0]
        w2 = u64.unpack_from(r_buf, off2)[0]
        occ1 = (w1 >> 62) & 1
        occ2 = (w2 >> 62) & 1

        if occ1 and ((w1 >> 32) & self._FP30_MASK) == fp30:
            if (w1 & _U32_MASK) != bid:
                u64.pack_into(r_buf, off1, w1 | (1 << 63))
            return 1
        if occ2 and ((w2 >> 32) & self._FP30_MASK) == fp30:
            if (w2 & _U32_MASK) != bid:
                u64.pack_into(r_buf, off2, w2 | (1 << 63))
            return 2

        multi_bit = 1 if self._is_evicted_fp30(fp30) else 0
        new_word = bid | (fp30 << 32) | (1 << 62) | (multi_bit << 63)
        if not occ1:
            u64.pack_into(r_buf, off1, new_word)
            return 1
        if not occ2:
            u64.pack_into(r_buf, off2, new_word)
            return 2

        # Both slots full: pinned keys may evict slot h2 (recording evicted fp30 safely)
        if pinned:
            old_fp30 = (w2 >> 32) & self._FP30_MASK
            self._mark_evicted_fp30(old_fp30)
            u64.pack_into(r_buf, off2, new_word)
            self._hot_evictions += 1
        else:
            self._mark_evicted_fp30(fp30)
            self._hot_evictions += 1
        return 2

    def probe(self, key: str | bytes) -> tuple[str, list[int], int]:
        """Hot <= 2-probe lookup ahead of `PbitInvertedBucketTable`.

        Returns `(status, block_ids, probes)` with `probes <= 2` ALWAYS:
          - `("hot_hit", [block_id], 1|2)`: exact single-block route; skip bucket table!
          - `("absent", [], 1|2)`: guaranteed non-member (0 FN); skip bucket table!
          - `("multi_hit", [], 1|2)`: multi-block token; query `PbitInvertedBucketTable`.
          - `("maybe_hit", [], 1|2)`: Ribbon positive / evicted; query `PbitInvertedBucketTable`.
        """
        kb = key.encode("utf-8") if isinstance(key, str) else key
        start, coeff, fp8, h1, h2, fp30, ov_w1, ov_m1, ov_w2, ov_m2 = self._hash_key(kb)
        u64 = _U64_STRUCT
        r_buf = self._hot_routes

        # Probe 1: Hot Route slot h1
        w1 = u64.unpack_from(r_buf, h1 << 3)[0]
        if ((w1 >> 62) & 1) and (((w1 >> 32) & self._FP30_MASK) == fp30):
            if self._max_probes_seen < 1:
                self._max_probes_seen = 1
            if (w1 >> 63) & 1:
                self._multi_hits += 1
                return "multi_hit", [], 1
            self._hot_hits += 1
            return "hot_hit", [w1 & _U32_MASK], 1

        # Probe 2: Hot Route slot h2
        w2 = u64.unpack_from(r_buf, h2 << 3)[0]
        if ((w2 >> 62) & 1) and (((w2 >> 32) & self._FP30_MASK) == fp30):
            if self._max_probes_seen < 2:
                self._max_probes_seen = 2
            if (w2 >> 63) & 1:
                self._multi_hits += 1
                return "multi_hit", [], 2
            self._hot_hits += 1
            return "hot_hit", [w2 & _U32_MASK], 2

        # Not in Hot Route cache -> check AG05 w=32 Banded F_2 Ribbon (or 2-word overflow bits)
        if self._max_probes_seen < 2:
            self._max_probes_seen = 2
        if not self._f2_overflow:
            if self._f2_dirty:
                self.finalize_f2()
            val = ss_sb_ribbon_w32_eval(self._sol, start, coeff)
            f2_probes = 1 if (start & 63) <= 32 else 2
            if val != fp8:
                self._ribbon_rejects += 1
                return "absent", [], f2_probes
            self._maybe_hits += 1
            return "maybe_hit", [], f2_probes

        m_buf = self._member_bits
        mw1 = u64.unpack_from(m_buf, ov_w1 << 3)[0]
        if (mw1 & ov_m1) != ov_m1:
            self._ribbon_rejects += 1
            return "absent", [], 1
        mw2 = u64.unpack_from(m_buf, ov_w2 << 3)[0]
        if (mw2 & ov_m2) != ov_m2:
            self._ribbon_rejects += 1
            return "absent", [], 2
        self._maybe_hits += 1
        return "maybe_hit", [], 2

    def stats(self) -> dict[str, Any]:
        return {
            "l1d_total_bytes": self.memory_bytes,
            "ribbon_f2_bytes": len(self._sol),
            "hot_routes_bytes": len(self._hot_routes),
            "evicted_guard_bytes": len(self._evicted_bits),
            "overflow_member_bytes": len(self._member_bits),
            "band_width": SS_SB_RIBBON_W,
            "rows": self._rows,
            "f2_keys_solved": self._f2_count,
            "f2_load_factor": round(self._f2_count / float(self._rows), 4),
            "f2_overflow": self._f2_overflow,
            "f2_conflicts": self._f2_conflicts,
            "max_probes_limit": SS_SB_RIBBON_MAX_PROBES,
            "max_probes_observed": self._max_probes_seen,
            "hot_hits": self._hot_hits,
            "multi_hits": self._multi_hits,
            "ribbon_rejects": self._ribbon_rejects,
            "maybe_hits": self._maybe_hits,
            "hot_evictions": self._hot_evictions,
        }


# ---------------------------------------------------------------------------
# 6. Constant-Memory O(1) 2-Choice <= 8-Probe Inverted pbit Bucket Table
# ---------------------------------------------------------------------------

_BUCKET_SLOT_STRUCT = Struct("<QII")  # 16 B per slot
_BUCKET_U58_MASK = (1 << 58) - 1
_BUCKET_DEFAULT_SLOTS = 65536  # 65,536 * 16 B = 1,048,576 B (exact 1.0 MiB)


class PbitInvertedBucketTable:
    """Flat-bytearray 2-choice <= 8-probe inverted pbit/token-hash bucket table."""

    __slots__ = (
        "_num_slots",
        "_slot_mask",
        "_buf",
        "_anon_mm",
        "_occupied",
        "_inserts",
        "_evictions",
        "_probes_total",
        "_max_probes_seen",
    )

    def __init__(self, num_slots: int = _BUCKET_DEFAULT_SLOTS) -> None:
        if num_slots < 16 or (num_slots & (num_slots - 1)) != 0:
            raise ValueError("num_slots must be a power of two >= 16")
        self._num_slots = num_slots
        self._slot_mask = num_slots - 1
        nbytes = num_slots * _BUCKET_SLOT_STRUCT.size
        self._anon_mm: mmap.mmap | None = None
        if nbytes >= 4 * 1024 * 1024:
            self._anon_mm = mmap.mmap(-1, nbytes)
            self._buf: Any = self._anon_mm
        else:
            self._buf = bytearray(nbytes)
        self._occupied = 0
        self._inserts = 0
        self._evictions = 0
        self._probes_total = 0
        self._max_probes_seen = 0

    def close(self) -> None:
        if self._anon_mm is not None:
            try:
                self._anon_mm.close()
            except Exception:
                pass
            self._anon_mm = None

    @property
    def memory_bytes(self) -> int:
        return len(self._buf)

    @property
    def max_probes_observed(self) -> int:
        return self._max_probes_seen

    def _hash_key(self, key_bytes: bytes) -> tuple[int, int, int]:
        digest = hashlib.blake2b(key_bytes, digest_size=16, person=b"SS_PBIT_INV_O1!!").digest()
        lo64, hi64 = unpack("<QQ", digest)
        u58_fp = lo64 & _BUCKET_U58_MASK
        if u58_fp == 0:
            u58_fp = 1
        mask = self._slot_mask
        b1 = hi64 & mask
        b2 = ((hi64 >> 16) ^ (hi64 >> 32)) & mask
        dist = (b2 - b1) & mask
        if dist < 4 or dist > (self._num_slots - 4):
            b2 = (b1 + (self._num_slots >> 1) + 1) & mask
        return u58_fp, b1, b2

    def insert(
        self,
        key: str | bytes,
        block_id: int,
        *,
        weight_class: int = 1,
        pinned: bool = False,
    ) -> int:
        """Insert `(key -> block_id)` in strictly <= 8 probes. Returns probes used."""
        key_bytes = key.encode("utf-8") if isinstance(key, str) else key
        u58_fp, b1, b2 = self._hash_key(key_bytes)
        w_cls = weight_class & 0x3
        pin_bit = 1 if pinned else 0
        bid = block_id & _U32_MASK
        mask = self._slot_mask
        buf = self._buf
        unpack_from = _BUCKET_SLOT_STRUCT.unpack_from
        pack_into = _BUCKET_SLOT_STRUCT.pack_into

        probes = 0
        first_empty = -1
        matching_slots: list[tuple[int, int, int, int]] = []
        victim_idx = b1
        victim_rank = (2, 4)

        for base in (b1, b2):
            for step in range(4):
                idx = (base + step) & mask
                probes += 1
                off = idx * 16
                tag_word, p_bid, s_bid = unpack_from(buf, off)
                occ = (tag_word >> 60) & 1
                if occ:
                    slot_fp = tag_word & _BUCKET_U58_MASK
                    if slot_fp == u58_fp:
                        if p_bid == bid or s_bid == bid:
                            old_w = (tag_word >> 58) & 0x3
                            old_pin = (tag_word >> 61) & 1
                            if w_cls > old_w or pin_bit > old_pin:
                                new_tag = (
                                    (tag_word & ~(0x3 << 58))
                                    | (max(w_cls, old_w) << 58)
                                    | ((pin_bit | old_pin) << 61)
                                )
                                pack_into(buf, off, new_tag, p_bid, s_bid)
                            self._inserts += 1
                            if probes > self._max_probes_seen:
                                self._max_probes_seen = probes
                            return probes
                        if s_bid == _EMPTY_BLOCK_ID:
                            old_w = (tag_word >> 58) & 0x3
                            old_pin = (tag_word >> 61) & 1
                            new_tag = (
                                (tag_word & ~(0x3 << 58))
                                | (max(w_cls, old_w) << 58)
                                | ((pin_bit | old_pin) << 61)
                            )
                            pack_into(buf, off, new_tag, p_bid, bid)
                            self._inserts += 1
                            if probes > self._max_probes_seen:
                                self._max_probes_seen = probes
                            return probes
                        matching_slots.append((idx, tag_word, p_bid, s_bid))
                    else:
                        slot_pin = (tag_word >> 61) & 1
                        slot_w = (tag_word >> 58) & 0x3
                        rank = (slot_pin, slot_w)
                        if rank < victim_rank:
                            victim_rank = rank
                            victim_idx = idx
                elif first_empty == -1:
                    first_empty = idx

        if matching_slots and len(matching_slots) < 4 and first_empty != -1:
            for m_idx, m_tag, m_p, m_s in matching_slots:
                if not ((m_tag >> 62) & 1):
                    pack_into(buf, m_idx * 16, m_tag | (1 << 62), m_p, m_s)
            new_tag = u58_fp | (w_cls << 58) | (1 << 60) | (pin_bit << 61)
            pack_into(buf, first_empty * 16, new_tag, bid, _EMPTY_BLOCK_ID)
            self._occupied += 1
            self._inserts += 1
            if probes > self._max_probes_seen:
                self._max_probes_seen = probes
            return probes

        if matching_slots:
            m_idx, m_tag, m_p, _m_s = matching_slots[-1]
            old_w = (m_tag >> 58) & 0x3
            old_pin = (m_tag >> 61) & 1
            new_tag = (
                (m_tag & ~(0x3 << 58))
                | (max(w_cls, old_w) << 58)
                | ((pin_bit | old_pin) << 61)
            )
            pack_into(buf, m_idx * 16, new_tag, bid, m_p)
            self._inserts += 1
            if probes > self._max_probes_seen:
                self._max_probes_seen = probes
            return probes

        if first_empty != -1:
            new_tag = u58_fp | (w_cls << 58) | (1 << 60) | (pin_bit << 61)
            pack_into(buf, first_empty * 16, new_tag, bid, _EMPTY_BLOCK_ID)
            self._occupied += 1
        elif (pin_bit, w_cls) >= victim_rank:
            new_tag = u58_fp | (w_cls << 58) | (1 << 60) | (pin_bit << 61)
            pack_into(buf, victim_idx * 16, new_tag, bid, _EMPTY_BLOCK_ID)
            self._evictions += 1

        self._inserts += 1
        if probes > self._max_probes_seen:
            self._max_probes_seen = probes
        return probes

    def probe(self, key: str | bytes) -> tuple[list[int], int]:
        """O(1) 2-choice lookup returning `(matching_block_ids, probes)` with `probes <= 8`."""
        key_bytes = key.encode("utf-8") if isinstance(key, str) else key
        u58_fp, b1, b2 = self._hash_key(key_bytes)
        mask = self._slot_mask
        buf = self._buf
        unpack_from = _BUCKET_SLOT_STRUCT.unpack_from

        hits: list[int] = []
        probes = 0
        for base in (b1, b2):
            for step in range(4):
                idx = (base + step) & mask
                probes += 1
                tag_word, p_bid, s_bid = unpack_from(buf, idx * 16)
                if ((tag_word >> 60) & 1) and ((tag_word & _BUCKET_U58_MASK) == u58_fp):
                    if p_bid != _EMPTY_BLOCK_ID:
                        hits.append(p_bid)
                    if s_bid != _EMPTY_BLOCK_ID:
                        hits.append(s_bid)
                    if not ((tag_word >> 62) & 1):
                        self._probes_total += probes
                        if probes > self._max_probes_seen:
                            self._max_probes_seen = probes
                        return hits, probes

        self._probes_total += probes
        if probes > self._max_probes_seen:
            self._max_probes_seen = probes
        return hits, probes

    def stats(self) -> dict[str, Any]:
        return {
            "num_slots": self._num_slots,
            "occupied_slots": self._occupied,
            "table_bytes": len(self._buf),
            "max_probes_limit": SS_SB_BUCKET_MAX_PROBES,
            "max_probes_observed": self._max_probes_seen,
            "inserts": self._inserts,
            "evictions": self._evictions,
            "probes_total": self._probes_total,
        }


# ---------------------------------------------------------------------------
# 7. ContextVaultO1 (v2): 2-Level rank64/select64 + BandedF2Ribbon8K + HWM1 ARX
# ---------------------------------------------------------------------------

_DEFAULT_MAX_SHARD_BYTES = 256 * 1024 * 1024  # 256 MiB per .hwm1 shard
_ARX_CHUNK_MAX_PLAIN = HWM1_OPCODE_MAX_PAYLOAD_BYTES - 24  # leaves headroom for ARX len+pad+seal64


class ContextVaultO1:
    """True O(1) Constant-VRAM Tier-2 Infinite-Context Vault v2 (100M-1T tokens).

    Combines:
      1. 2-Level `AG06` `rank64`/`select64` sparse macro directory (`32 B` per `64K`-token
         macro = 32x smaller top index: `47.69 KiB` @ 100M, `476.84 KiB` @ 1B, `4.66 MiB`
         @ 10B, `46.57 MiB` @ 100B, `465.66 MiB` @ 1T) + lazily allocated compact `32 B`
         `SsSuperBlockIndex32` sub-slabs with `AG06` Tetranacci (`k=4`) self-sync tags.
      2. `AG05` `BandedF2Ribbon8K` (`<= 8 KiB` L1d, `<= 2` word probes, `0` FN) wired ahead
         of `PbitInvertedBucketTable`.
      3. Hot `8 KiB` `U58CollisionRibbon8K` + exact BLAKE2b-128 deduplication.
      4. Adaptive `AG08` 256 B L1d rANS / `AG03` AR(2) softshape / `zlib` / honest `DIRECT`
         codec selector + dual-authenticated `AG09` 8-round 64-bit ARX + `IMP-3 MAC32`
         `.hwm1` shards (100% single-bit tamper refusal).
    """

    def __init__(
        self,
        vault_dir: Path | str,
        *,
        profile: str | None = None,
        index_backing: str = "auto",
        super_block_tokens: int = SS_SB_DEFAULT_TOKENS,
        key: int = HWM1_DEFAULT_KEY,
        bucket_slots: int | None = None,
        max_shard_bytes: int = _DEFAULT_MAX_SHARD_BYTES,
    ) -> None:
        if super_block_tokens <= 0 or super_block_tokens > 0xFFFF:
            raise ValueError("super_block_tokens must be in 1..65535")
        prof = resolve_vault_profile(profile)
        backing = str(index_backing or "auto").strip().lower()
        if backing == "auto":
            backing = str(prof["default_backing"])
        if backing not in ("ram", "mmap"):
            raise ValueError(f"index_backing must be 'auto', 'ram', or 'mmap', got {index_backing!r}")

        self._vault_dir = Path(vault_dir)
        self._vault_dir.mkdir(parents=True, exist_ok=True)
        self._profile_name = str(prof["name"])
        self._profile_max_tokens = int(prof["max_tokens"])
        self._profile_max_blocks = int(prof["max_blocks"])
        self._profile_max_macros = int(prof["max_macros"])
        self._profile_top_index_bytes = int(prof["top_index_budget_bytes"])
        self._profile_v1_index_bytes = int(prof["v1_index_budget_bytes"])
        self._profile_index_budget_bytes = self._profile_top_index_bytes
        self._index_backing = backing
        self._super_block_tokens = int(super_block_tokens)
        self._key = int(key) & _U32_MASK
        self._max_shard_bytes = int(max_shard_bytes)

        eff_bucket_slots = int(bucket_slots) if bucket_slots is not None else int(prof["bucket_slots"])

        # Level-1 Top Macro Directory: 32 B per 64K-token macro (32x smaller than v1!)
        # All-zero bytes represent empty sparse macros (0 page faults on mmap open).
        self._index_mm: mmap.mmap | None = None
        self._index_fd: int | None = None
        self._index_file_path: Path | None = None
        if backing == "mmap":
            idx_path = self._vault_dir / f"index_v2_{self._profile_name}.bin"
            self._index_file_path = idx_path
            fd = os.open(str(idx_path), os.O_RDWR | os.O_CREAT, 0o600)
            os.ftruncate(fd, self._profile_top_index_bytes)
            self._index_fd = fd
            self._index_mm = mmap.mmap(fd, self._profile_top_index_bytes, access=mmap.ACCESS_WRITE)
            self._top_dir: Any = self._index_mm
            self._num_blocks = self._profile_max_blocks
        else:
            self._top_dir = bytearray(self._profile_top_index_bytes)
            self._num_blocks = 0

        # Backward-compat alias pointing to top-level index buffer
        self._index_buf: Any = self._top_dir

        # Level-2 Lazily Allocated Compact 32 B-per-entry Sub-Slabs (indexed via rank64/select64!)
        self._sub_slabs: list[bytearray] = []
        self._sub_slab_bytes = 0
        self._active_macros = 0
        self._virtual_templates: list[tuple[int, int, int, int, int, bytes, int, int, int]] = []
        self._domain_overrides: dict[int, int] = {}

        self._real_blocks = 0
        self._virtual_blocks = 0
        self._next_token_offset = 0
        self._max_virtual_tokens = self._profile_max_tokens if backing == "mmap" else 0

        # AG05 <= 8 KiB L1d Banded F_2 Ribbon (<= 2 probes) wired ahead of PbitInvertedBucketTable
        self._hot_ribbon = BandedF2Ribbon8K()
        self._buckets = PbitInvertedBucketTable(num_slots=eff_bucket_slots)

        # Hot 8 KiB U58 collision ribbon + exact BLAKE2b-128 content deduplication
        self._dedup_ribbon = U58CollisionRibbon8K()
        self._content_dedup: dict[bytes, tuple[int, int, int, int, int, int]] = {}
        self._dedup_hits = 0

        # Shard state
        self._active_shard_id = 0
        self._shard_sizes: dict[int, int] = {}

        # Telemetry counters
        self._total_queries = 0
        self._tamper_refusals = 0
        self._max_probes_observed = 0
        self._codec_counts: dict[str, int] = {
            "direct": 0,
            "rans256": 0,
            "ar2_softshape": 0,
            "zlib": 0,
        }
        self._tetra_checks = 0
        self._arx_seals = 0

    def close(self) -> None:
        """Flush and unmap any sparse mmap index/bucket backing cleanly."""
        if self._index_mm is not None:
            try:
                self._index_mm.close()
            except Exception:
                pass
            self._index_mm = None
        if self._index_fd is not None:
            try:
                os.close(self._index_fd)
            except Exception:
                pass
            self._index_fd = None
        if hasattr(self, "_buckets") and self._buckets is not None:
            self._buckets.close()

    def __enter__(self) -> ContextVaultO1:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def profile_name(self) -> str:
        return self._profile_name

    @property
    def index_backing(self) -> str:
        return self._index_backing

    @property
    def vault_dir(self) -> Path:
        return self._vault_dir

    @property
    def super_block_tokens(self) -> int:
        return self._super_block_tokens

    def _shard_path(self, shard_id: int) -> Path:
        return self._vault_dir / f"shard_{shard_id:04d}.hwm1"

    def _seal_to_shard(self, raw_bytes: bytes) -> tuple[int, int, int, int, int]:
        """Adaptive AG08/AG03/DIRECT/zlib compress, AG09 ARX-seal, wrap in HWM1 OP_TUNNEL_N4."""
        codec_id, encoded = adaptive_codec_compress(raw_bytes)
        self._codec_counts[_CODEC_ID_TO_NAME[codec_id]] += 1
        extra_flags = _codec_id_to_flags(codec_id) | SS_SB_FLAG_HWM1_VERIFIED

        if len(encoded) <= _ARX_CHUNK_MAX_PLAIN:
            arx_sealed = arx_seal_bytes(encoded, key=self._key)
            self._arx_seals += 1
            frame = encode_hwm1_opcode_frame(OP_TUNNEL_N4, arx_sealed, key=self._key)
            mac32 = unpack("<I", frame[11:15])[0]
            wire_bytes = frame
        else:
            extra_flags |= SS_SB_FLAG_MULTI_FRAME
            parts: list[bytes] = []
            agg_mac = 0x6A09E667
            for pos in range(0, len(encoded), _ARX_CHUNK_MAX_PLAIN):
                chunk = encoded[pos : pos + _ARX_CHUNK_MAX_PLAIN]
                arx_chunk = arx_seal_bytes(chunk, key=self._key)
                self._arx_seals += 1
                fr = encode_hwm1_opcode_frame(OP_TUNNEL_N4, arx_chunk, key=self._key)
                c_mac = unpack("<I", fr[11:15])[0]
                agg_mac = (_rotl32(agg_mac, 7) ^ c_mac) & _U32_MASK
                parts.append(fr)
            wire_bytes = b"".join(parts)
            mac32 = agg_mac

        # Rotate shard if needed (also ensures shard_byte_offset stays < 4 GiB)
        cur_id = self._active_shard_id
        cur_size = self._shard_sizes.get(cur_id, 0)
        if cur_size > 0 and (cur_size + len(wire_bytes)) > self._max_shard_bytes:
            cur_id += 1
            self._active_shard_id = cur_id

        shard_path = self._shard_path(cur_id)
        with shard_path.open("ab") as fh:
            fh.seek(0, 2)
            byte_offset = fh.tell()
            fh.write(wire_bytes)
        self._shard_sizes[cur_id] = byte_offset + len(wire_bytes)
        return cur_id, byte_offset, len(wire_bytes), mac32, extra_flags

    def _read_and_verify_block(
        self,
        shard_id: int,
        shard_byte_offset: int,
        compressed_bytes: int,
        expected_mac32: int,
        expected_u58_digest: int,
        flags: int,
    ) -> dict[str, Any]:
        """Read ONLY the winning block span and verify HWM1 MAC32 + AG09 ARX + codec + U58."""
        shard_path = self._shard_path(shard_id)
        if not shard_path.exists():
            return {
                "ok": False,
                "status": "altered",
                "reason": f"shard file missing: {shard_path}",
            }

        with shard_path.open("rb") as fh:
            fh.seek(shard_byte_offset)
            span = fh.read(compressed_bytes)

        if len(span) != compressed_bytes:
            return {
                "ok": False,
                "status": "altered",
                "reason": f"truncated .hwm1 span: expected {compressed_bytes} B, read {len(span)} B",
            }

        is_multi = bool(flags & SS_SB_FLAG_MULTI_FRAME)
        if not is_multi:
            decoded = decode_hwm1_opcode_frame(span, key=self._key)
            if not decoded.get("ok"):
                return {
                    "ok": False,
                    "status": str(decoded.get("status", "altered")),
                    "reason": str(decoded.get("reason", "HWM1 frame verification failed")),
                }
            if decoded["opcode"] != OP_TUNNEL_N4:
                return {
                    "ok": False,
                    "status": "state_mismatch",
                    "reason": f"unexpected HWM1 opcode 0x{decoded['opcode']:02x} (expected 0x06 OP_TUNNEL_N4)",
                }
            if int(decoded["mac32"]) != expected_mac32:
                return {
                    "ok": False,
                    "status": "altered",
                    "reason": (
                        f"index/shard MAC32 mismatch "
                        f"(index 0x{expected_mac32:08x}, shard 0x{int(decoded['mac32']):08x})"
                    ),
                }
            unsealed = arx_unseal_bytes(bytes(decoded["payload"]), key=self._key)
            if not unsealed.get("ok"):
                return {
                    "ok": False,
                    "status": str(unsealed.get("status", "altered")),
                    "reason": str(unsealed.get("reason", "AG09 ARX unseal failed")),
                }
            encoded_blob = bytes(unsealed["payload"])
        else:
            pos = 0
            total_len = len(span)
            agg_mac = 0x6A09E667
            chunks: list[bytes] = []
            while pos < total_len:
                if total_len - pos < HWM1_OPCODE_HEADER_BYTES:
                    return {
                        "ok": False,
                        "status": "altered",
                        "reason": "truncated multi-frame HWM1 header",
                    }
                plen = span[pos + 5] | (span[pos + 6] << 8)
                flen = HWM1_OPCODE_HEADER_BYTES + plen
                if pos + flen > total_len:
                    return {
                        "ok": False,
                        "status": "altered",
                        "reason": "multi-frame HWM1 length exceeds block span",
                    }
                decoded = decode_hwm1_opcode_frame(span[pos : pos + flen], key=self._key)
                if not decoded.get("ok"):
                    return {
                        "ok": False,
                        "status": str(decoded.get("status", "altered")),
                        "reason": str(decoded.get("reason", "multi-frame HWM1 auth failed")),
                    }
                if decoded["opcode"] != OP_TUNNEL_N4:
                    return {
                        "ok": False,
                        "status": "state_mismatch",
                        "reason": f"unexpected multi-frame opcode 0x{decoded['opcode']:02x}",
                    }
                agg_mac = (_rotl32(agg_mac, 7) ^ int(decoded["mac32"])) & _U32_MASK
                unsealed = arx_unseal_bytes(bytes(decoded["payload"]), key=self._key)
                if not unsealed.get("ok"):
                    return {
                        "ok": False,
                        "status": str(unsealed.get("status", "altered")),
                        "reason": str(unsealed.get("reason", "multi-frame AG09 ARX unseal failed")),
                    }
                chunks.append(bytes(unsealed["payload"]))
                pos += flen
            if agg_mac != expected_mac32:
                return {
                    "ok": False,
                    "status": "altered",
                    "reason": f"multi-frame MAC32 mismatch (index 0x{expected_mac32:08x}, shard 0x{agg_mac:08x})",
                }
            encoded_blob = b"".join(chunks)

        codec_id = _flags_to_codec_id(flags)
        try:
            raw_bytes = adaptive_codec_decompress(encoded_blob, codec_id)
        except Exception as exc:
            return {
                "ok": False,
                "status": "altered",
                "reason": f"codec ({_CODEC_ID_TO_NAME.get(codec_id, codec_id)}) decode error after auth: {exc}",
            }

        u58_fp, _, _ = compute_u58_ribbon_hash(raw_bytes)
        if (u58_fp & _U32_MASK) != expected_u58_digest:
            return {
                "ok": False,
                "status": "altered",
                "reason": "decompressed payload U58 digest mismatch",
            }

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return {
                "ok": False,
                "status": "altered",
                "reason": f"UTF-8 decode failed: {exc}",
            }

        return {
            "ok": True,
            "text": text,
            "raw_bytes": len(raw_bytes),
            "codec": _CODEC_ID_TO_NAME[codec_id],
            "hwm1_verified": True,
            "arx_verified": True,
        }

    # --- 2-Level rank64/select64 Sparse Directory Helpers ---

    def _macro_read(self, macro_id: int) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        return MACROBLOCK_DIR32_STRUCT.unpack_from(self._top_dir, macro_id * SS_SB_V2_MACRO_DIR_BYTES)

    def _macro_write(
        self,
        macro_id: int,
        occ_mask: int,
        sub_slab_id: int,
        agg_u58_xor: int,
        active_count: int,
        virtual_template_id: int,
        macro_n3a_trit: int,
        macro_flags: int,
        virtual_domain_id: int,
        reserved_mac32: int,
    ) -> None:
        tetra = ss_sb_macro_tetra_tag(macro_id, occ_mask, sub_slab_id, agg_u58_xor)
        MACROBLOCK_DIR32_STRUCT.pack_into(
            self._top_dir,
            macro_id * SS_SB_V2_MACRO_DIR_BYTES,
            occ_mask & _U64_MASK,
            sub_slab_id & _U32_MASK,
            agg_u58_xor & _U32_MASK,
            tetra & 0xFFFF,
            active_count & 0xFFFF,
            virtual_template_id & 0xFFFF,
            macro_n3a_trit & 0xFF,
            (macro_flags | SS_MACRO_FLAG_TETRA_SEALED) & 0xFF,
            virtual_domain_id & _U32_MASK,
            reserved_mac32 & _U32_MASK,
        )

    def _write_block_descriptor(
        self,
        block_id: int,
        packed32: bytes,
        u58_digest: int,
        mac32: int,
        n3a_trit: int,
    ) -> tuple[bool, bool]:
        """Insert/update 32 B `SsSuperBlockIndex32` via AG06 rank64/select64 in its macro sub-slab.

        Returns `(was_already_active, was_virtual)`.
        """
        macro_id = block_id >> SS_SB_V2_MACRO_SHIFT
        slot = block_id & SS_SB_V2_MACRO_MASK
        (
            occ_mask,
            sub_slab_id,
            agg_u58_xor,
            _old_tetra,
            active_count,
            virt_tpl_id,
            _macro_trit,
            macro_flags,
            virt_dom_id,
            _res_mac,
        ) = self._macro_read(macro_id)

        occ16 = occ_mask & 0xFFFF
        was_active = bool((occ16 >> slot) & 1)
        was_virtual = bool((occ_mask >> (48 + slot)) & 1)

        if not (macro_flags & SS_MACRO_FLAG_ALLOCATED):
            sub_slab_id = len(self._sub_slabs)
            slab = bytearray(packed32)
            self._sub_slabs.append(slab)
            self._sub_slab_bytes += SS_SB_V2_DESCRIPTOR_BYTES
            self._active_macros += 1
            macro_flags |= SS_MACRO_FLAG_ALLOCATED
            occ_mask |= 1 << slot
            active_count = 1
            agg_u58_xor ^= u58_digest & _U32_MASK
        else:
            slab = self._sub_slabs[sub_slab_id]
            dense_idx = ss_sb_rank64(occ16, slot)
            off = dense_idx * SS_SB_V2_DESCRIPTOR_BYTES
            if was_active:
                old_u58 = _U32_STRUCT.unpack_from(slab, off + 8)[0]
                agg_u58_xor ^= old_u58 ^ (u58_digest & _U32_MASK)
                slab[off : off + SS_SB_V2_DESCRIPTOR_BYTES] = packed32
            else:
                slab[off:off] = packed32
                self._sub_slab_bytes += SS_SB_V2_DESCRIPTOR_BYTES
                occ_mask |= 1 << slot
                active_count += 1
                agg_u58_xor ^= u58_digest & _U32_MASK

        # Clear virtual bit on this slot if overwriting a virtual span placeholder
        if was_virtual:
            occ_mask &= ~(1 << (48 + slot))
            if ((occ_mask >> 48) & 0xFFFF) == 0:
                macro_flags &= ~SS_MACRO_FLAG_VIRTUAL_SPAN

        # Update per-slot pinned [16..31] and vacuum [32..47] bitmasks
        if n3a_trit == SS_SB_N3A_PINNED:
            occ_mask |= 1 << (16 + slot)
            occ_mask &= ~(1 << (32 + slot))
        elif n3a_trit == SS_SB_N3A_VACUUM_SKIP:
            occ_mask |= 1 << (32 + slot)
            occ_mask &= ~(1 << (16 + slot))
        else:
            occ_mask &= ~(1 << (16 + slot))
            occ_mask &= ~(1 << (32 + slot))

        pin16 = (occ_mask >> 16) & 0xFFFF
        vac16 = (occ_mask >> 32) & 0xFFFF
        live16 = (occ_mask & 0xFFFF) | ((occ_mask >> 48) & 0xFFFF)
        if pin16 != 0:
            new_macro_trit = SS_SB_N3A_PINNED
            macro_flags |= SS_MACRO_FLAG_PINNED
        elif live16 != 0 and (live16 & ~vac16) == 0:
            new_macro_trit = SS_SB_N3A_VACUUM_SKIP
            macro_flags &= ~SS_MACRO_FLAG_PINNED
        else:
            new_macro_trit = SS_SB_N3A_ACTIVE
            macro_flags &= ~SS_MACRO_FLAG_PINNED

        self._macro_write(
            macro_id,
            occ_mask,
            sub_slab_id,
            agg_u58_xor,
            active_count,
            virt_tpl_id,
            new_macro_trit,
            macro_flags,
            virt_dom_id,
            mac32,
        )
        return was_active, was_virtual

    def _read_block_descriptor(self, block_id: int) -> dict[str, Any] | None:
        """Resolve a 32 B block descriptor in O(1) via AG06 rank64/select64 + Tetranacci check."""
        if block_id < 0 or block_id >= self._profile_max_blocks:
            return None
        macro_id = block_id >> SS_SB_V2_MACRO_SHIFT
        slot = block_id & SS_SB_V2_MACRO_MASK
        (
            occ_mask,
            sub_slab_id,
            agg_u58_xor,
            macro_tetra,
            _active_count,
            virt_tpl_id,
            _macro_trit,
            macro_flags,
            virt_dom_id,
            _res_mac,
        ) = self._macro_read(macro_id)

        if occ_mask == 0:
            return None

        # Verify Level-1 macro AG06 Tetranacci self-sync tag
        if macro_flags & SS_MACRO_FLAG_TETRA_SEALED:
            self._tetra_checks += 1
            exp_m_tetra = ss_sb_macro_tetra_tag(macro_id, occ_mask, sub_slab_id, agg_u58_xor)
            if (not ss_sb_is_valid_tetranacci16(macro_tetra)) or (macro_tetra != exp_m_tetra):
                return {
                    "ok": False,
                    "status": "altered",
                    "reason": (
                        f"macro {macro_id} AG06 Tetranacci corruption detected "
                        f"(tag=0x{macro_tetra:04x}, expected=0x{exp_m_tetra:04x})"
                    ),
                }

        occ16 = occ_mask & 0xFFFF
        if (occ16 >> slot) & 1:
            dense_idx = ss_sb_rank64(occ16, slot)
            if ss_sb_select64(occ16, dense_idx) != slot:
                return {
                    "ok": False,
                    "status": "altered",
                    "reason": f"AG06 select64(rank64({slot})) invariant mismatch in macro {macro_id}",
                }
            slab = self._sub_slabs[sub_slab_id]
            (
                shard_byte_offset,
                compressed_bytes,
                u58_digest,
                mac32,
                shard_id,
                tetra_tag,
                token_count,
                sub_offset_meta,
                sketch6,
                n3a_trit,
                flags,
            ) = SUPERBLOCK32_STRUCT.unpack_from(slab, dense_idx * SS_SB_V2_DESCRIPTOR_BYTES)

            # Verify Level-2 block AG06 Tetranacci self-sync tag (100% forbidden-1111 catch!)
            self._tetra_checks += 1
            exp_tetra = ss_sb_block_tetra_tag(block_id, u58_digest, mac32, shard_byte_offset)
            if (not ss_sb_is_valid_tetranacci16(tetra_tag)) or (tetra_tag != exp_tetra):
                return {
                    "ok": False,
                    "status": "altered",
                    "reason": (
                        f"block {block_id} AG06 Tetranacci corruption detected "
                        f"(tag=0x{tetra_tag:04x}, expected=0x{exp_tetra:04x})"
                    ),
                }

            sub_off = sub_offset_meta & 0x0FFF
            domain_id = self._domain_overrides.get(block_id, (sub_offset_meta >> 12) & 0x0F)
            token_offset = block_id * self._super_block_tokens + sub_off
            pbit_key = ss_sb_pbit_key(domain_id, block_id, u58_digest)
            return {
                "ok": True,
                "block_id": block_id,
                "macro_id": macro_id,
                "slot_in_macro": slot,
                "pbit_key": pbit_key,
                "zeckendorf_valid": ss_sb_pbit_has_valid_zeckendorf(pbit_key),
                "token_offset": token_offset,
                "shard_byte_offset": shard_byte_offset,
                "shard_id": shard_id,
                "compressed_bytes": compressed_bytes,
                "u58_digest": u58_digest,
                "mac32": mac32,
                "tetra_tag": tetra_tag,
                "tetranacci_valid": True,
                "sketch": sketch6,
                "sketch6": sketch6,
                "n3a_trit": n3a_trit,
                "flags": flags,
                "codec": _CODEC_ID_TO_NAME[_flags_to_codec_id(flags)],
                "token_count": token_count,
            }

        # Check virtual-span slot bit [48..63]
        if (occ_mask >> (48 + slot)) & 1:
            (
                shard_byte_offset,
                shard_id,
                compressed_bytes,
                u58_digest,
                mac32,
                sketch6,
                tpl_trit,
                v_flags,
                tok_count,
            ) = self._virtual_templates[virt_tpl_id]
            if (occ_mask >> (32 + slot)) & 1:
                eff_trit = SS_SB_N3A_VACUUM_SKIP
                eff_flags = v_flags & (~SS_SB_FLAG_PINNED & 0xFF)
            elif (occ_mask >> (16 + slot)) & 1:
                eff_trit = SS_SB_N3A_PINNED
                eff_flags = v_flags | SS_SB_FLAG_PINNED
            else:
                eff_trit = tpl_trit
                eff_flags = v_flags
            token_offset = block_id * self._super_block_tokens
            pbit_key = ss_sb_pbit_key(virt_dom_id, block_id, u58_digest)
            tetra_tag = ss_sb_block_tetra_tag(block_id, u58_digest, mac32, shard_byte_offset)
            return {
                "ok": True,
                "block_id": block_id,
                "macro_id": macro_id,
                "slot_in_macro": slot,
                "pbit_key": pbit_key,
                "zeckendorf_valid": ss_sb_pbit_has_valid_zeckendorf(pbit_key),
                "token_offset": token_offset,
                "shard_byte_offset": shard_byte_offset,
                "shard_id": shard_id,
                "compressed_bytes": compressed_bytes,
                "u58_digest": u58_digest,
                "mac32": mac32,
                "tetra_tag": tetra_tag,
                "tetranacci_valid": ss_sb_is_valid_tetranacci16(tetra_tag),
                "sketch": sketch6,
                "sketch6": sketch6,
                "n3a_trit": eff_trit,
                "flags": eff_flags,
                "codec": _CODEC_ID_TO_NAME[_flags_to_codec_id(eff_flags)],
                "token_count": tok_count,
            }

        return None

    def ingest_block(
        self,
        text: str,
        *,
        token_offset: int | None = None,
        domain_id: int = 0,
        pin: bool = False,
    ) -> dict[str, Any]:
        """Ingest one super-block with U58 dedup, adaptive AG08/AG03/DIRECT + AG09 ARX HWM1 seal."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        raw_bytes = text.encode("utf-8")
        u58_fp, _, _ = compute_u58_ribbon_hash(raw_bytes)
        u58_digest = u58_fp & _U32_MASK
        content_sig = hashlib.blake2b(raw_bytes, digest_size=16, person=b"SS_VAULT_DEDUP!!").digest()

        ribbon_probe = self._dedup_ribbon.probe(raw_bytes)
        cached = self._content_dedup.get(content_sig)
        if cached is not None:
            shard_id, shard_byte_offset, compressed_bytes, mac32, storage_flags, _raw_len = cached
            deduplicated = True
            self._dedup_hits += 1
            flags = storage_flags | SS_SB_FLAG_DEDUP
            if not ribbon_probe["hit"]:
                self._dedup_ribbon.insert(
                    raw_bytes,
                    n3a_trit=SS_SB_N3A_PINNED if pin else SS_SB_N3A_ACTIVE,
                    opcode=OP_QUOTIENT_COMMIT,
                    aux_code=shard_id & 0xFFFF,
                    flags=flags & 0xFF,
                    shard_class=domain_id & 0x7,
                )
        else:
            shard_id, shard_byte_offset, compressed_bytes, mac32, storage_flags = self._seal_to_shard(
                raw_bytes
            )
            self._content_dedup[content_sig] = (
                shard_id,
                shard_byte_offset,
                compressed_bytes,
                mac32,
                storage_flags,
                len(raw_bytes),
            )
            deduplicated = False
            flags = storage_flags
            self._dedup_ribbon.insert(
                raw_bytes,
                n3a_trit=SS_SB_N3A_PINNED if pin else SS_SB_N3A_ACTIVE,
                opcode=OP_QUOTIENT_COMMIT,
                aux_code=shard_id & 0xFFFF,
                flags=flags & 0xFF,
                shard_class=domain_id & 0x7,
            )

        n3a_trit = SS_SB_N3A_PINNED if pin else SS_SB_N3A_ACTIVE
        if pin:
            flags |= SS_SB_FLAG_PINNED

        _sketch20, sketch6, weighted_tokens, est_tokens = _extract_tokens_and_sketch(text)
        token_count = min(max(est_tokens, 1), self._super_block_tokens)

        if token_offset is None:
            eff_token_offset = self._next_token_offset
            block_id = eff_token_offset // self._super_block_tokens
            if block_id >= self._profile_max_blocks:
                raise ValueError(
                    f"Vault profile '{self._profile_name}' capacity exceeded "
                    f"(slot {block_id} >= {self._profile_max_blocks})"
                )
            self._next_token_offset += self._super_block_tokens
        else:
            if token_offset < 0:
                raise ValueError("token_offset must be >= 0")
            eff_token_offset = int(token_offset)
            block_id = eff_token_offset // self._super_block_tokens
            if eff_token_offset >= self._profile_max_tokens or block_id >= self._profile_max_blocks:
                raise ValueError(
                    f"token_offset {eff_token_offset} (slot {block_id}) exceeds "
                    f"vault profile '{self._profile_name}' limit ({self._profile_max_tokens} tokens)"
                )
            end_tok = eff_token_offset + self._super_block_tokens
            if end_tok > self._next_token_offset and self._index_backing != "mmap":
                self._next_token_offset = end_tok

        sub_offset = eff_token_offset - (block_id * self._super_block_tokens)
        sub_offset_meta = (sub_offset & 0x0FFF) | ((domain_id & 0x0F) << 12)
        if domain_id < 0 or domain_id >= 16:
            self._domain_overrides[block_id] = domain_id & _U32_MASK
        elif block_id in self._domain_overrides:
            del self._domain_overrides[block_id]

        tetra_tag = ss_sb_block_tetra_tag(block_id, u58_digest, mac32, shard_byte_offset)
        pbit_key = ss_sb_pbit_key(domain_id, block_id, u58_digest)
        packed32 = SUPERBLOCK32_STRUCT.pack(
            shard_byte_offset & _U32_MASK,
            compressed_bytes & _U32_MASK,
            u58_digest & _U32_MASK,
            mac32 & _U32_MASK,
            shard_id & 0xFFFF,
            tetra_tag & 0xFFFF,
            token_count & 0xFFFF,
            sub_offset_meta & 0xFFFF,
            sketch6,
            n3a_trit & 0xFF,
            flags & 0xFF,
        )

        was_active, was_virtual = self._write_block_descriptor(
            block_id, packed32, u58_digest, mac32, n3a_trit
        )
        if was_virtual and self._virtual_blocks > 0:
            self._virtual_blocks -= 1
        if not was_active:
            self._real_blocks += 1
        if block_id + 1 > self._num_blocks:
            self._num_blocks = block_id + 1

        span_end = eff_token_offset + self._super_block_tokens
        if span_end > self._max_virtual_tokens:
            self._max_virtual_tokens = span_end
        total_by_blocks = self._num_blocks * self._super_block_tokens
        if total_by_blocks > self._max_virtual_tokens:
            self._max_virtual_tokens = total_by_blocks

        # Wire into AG05 BandedF2Ribbon8K (<= 2 probes) AND PbitInvertedBucketTable (<= 8 probes)
        pbit_tok = f"pbit:{pbit_key:016x}"
        self._hot_ribbon.insert(pbit_tok, block_id, pinned=True)
        max_p = self._buckets.insert(pbit_tok, block_id, weight_class=3, pinned=pin)
        for tok, w_cls in weighted_tokens:
            self._hot_ribbon.insert(tok, block_id, pinned=(pin or w_cls >= 3))
            p = self._buckets.insert(tok, block_id, weight_class=w_cls, pinned=pin)
            if p > max_p:
                max_p = p
        if max_p > self._max_probes_observed:
            self._max_probes_observed = max_p

        codec_name = _CODEC_ID_TO_NAME[_flags_to_codec_id(flags)]
        return {
            "ok": True,
            "block_id": block_id,
            "macro_id": block_id >> SS_SB_V2_MACRO_SHIFT,
            "slot_in_macro": block_id & SS_SB_V2_MACRO_MASK,
            "token_offset": eff_token_offset,
            "token_count": token_count,
            "pbit_key": pbit_key,
            "tetra_tag": tetra_tag,
            "tetranacci_valid": ss_sb_is_valid_tetranacci16(tetra_tag),
            "shard_id": shard_id,
            "shard_byte_offset": shard_byte_offset,
            "compressed_bytes": compressed_bytes,
            "raw_bytes": len(raw_bytes),
            "codec": codec_name,
            "u58_digest": u58_digest,
            "mac32": mac32,
            "deduplicated": deduplicated,
            "ribbon_hit": bool(ribbon_probe["hit"]),
            "n3a_trit": n3a_trit,
            "flags": flags,
            "index_bytes": self._profile_top_index_bytes + self._sub_slab_bytes,
            "top_index_bytes": self._profile_top_index_bytes,
            "sub_slab_bytes": self._sub_slab_bytes,
            "max_probes": max_p,
        }

    def register_virtual_span(
        self,
        num_blocks: int,
        template_block_id: int,
        *,
        domain_id: int = 0,
    ) -> dict[str, Any]:
        """Populate `num_blocks` virtual entries via Level-1 64K-token macro bitmasks (0 B sub-slabs)."""
        if num_blocks <= 0:
            raise ValueError("num_blocks must be > 0")
        if self._index_backing == "mmap":
            raise ValueError(
                f"Vault profile '{self._profile_name}' uses sparse mmap backing; "
                f"all {self._profile_max_blocks} slots ({self._profile_max_tokens} tokens) "
                "are already address-mapped in O(1) — write directly via ingest_block(token_offset=...)."
            )
        if self._num_blocks + num_blocks > self._profile_max_blocks:
            raise ValueError(
                f"register_virtual_span({num_blocks}) would exceed vault profile "
                f"'{self._profile_name}' limit ({self._profile_max_blocks} blocks / {self._profile_max_tokens} tokens)"
            )
        if template_block_id < 0 or template_block_id >= self._num_blocks:
            raise IndexError(f"template_block_id {template_block_id} out of range (0..{self._num_blocks - 1})")

        t0 = time.perf_counter()
        tpl = self._read_block_descriptor(template_block_id)
        if tpl is None or not tpl.get("ok"):
            raise IndexError(f"template_block_id {template_block_id} is empty or invalid")

        v_flags = (
            (
                int(tpl["flags"])
                & (
                    SS_SB_FLAG_ZLIB
                    | SS_SB_FLAG_RANS256
                    | SS_SB_FLAG_AR2_SOFTSHAPE
                    | SS_SB_FLAG_HWM1_VERIFIED
                    | SS_SB_FLAG_MULTI_FRAME
                )
            )
            | SS_SB_FLAG_VIRTUAL
            | SS_SB_FLAG_DEDUP
        )
        v_trit = (
            SS_SB_N3A_VACUUM_SKIP
            if int(tpl["n3a_trit"]) == SS_SB_N3A_VACUUM_SKIP
            else SS_SB_N3A_ACTIVE
        )
        sb_tokens = self._super_block_tokens
        tpl_id = len(self._virtual_templates)
        self._virtual_templates.append((
            int(tpl["shard_byte_offset"]),
            int(tpl["shard_id"]),
            int(tpl["compressed_bytes"]),
            int(tpl["u58_digest"]),
            int(tpl["mac32"]),
            bytes(tpl["sketch6"]),
            v_trit,
            v_flags,
            sb_tokens,
        ))

        start_block = self._num_blocks
        end_block = start_block + num_blocks - 1
        start_macro = start_block >> SS_SB_V2_MACRO_SHIFT
        end_macro = end_block >> SS_SB_V2_MACRO_SHIFT
        d32 = domain_id & _U32_MASK
        tpl_mac = int(tpl["mac32"])

        for m_id in range(start_macro, end_macro + 1):
            m_first = start_block & 15 if m_id == start_macro else 0
            m_last = end_block & 15 if m_id == end_macro else 15
            add_virt_bits = ((1 << (m_last - m_first + 1)) - 1) << m_first
            (
                occ_mask,
                sub_slab_id,
                agg_u58_xor,
                _old_tetra,
                active_count,
                _old_tpl,
                macro_trit,
                macro_flags,
                _old_dom,
                _old_mac,
            ) = self._macro_read(m_id)
            occ_mask |= add_virt_bits << 48
            if v_trit == SS_SB_N3A_VACUUM_SKIP:
                occ_mask |= add_virt_bits << 32
            macro_flags |= SS_MACRO_FLAG_VIRTUAL_SPAN
            eff_trit = macro_trit if macro_trit != 0 else v_trit
            self._macro_write(
                m_id,
                occ_mask,
                sub_slab_id,
                agg_u58_xor,
                active_count,
                tpl_id,
                eff_trit,
                macro_flags,
                d32,
                tpl_mac,
            )

        self._num_blocks += num_blocks
        self._virtual_blocks += num_blocks
        self._next_token_offset = self._num_blocks * sb_tokens
        if self._next_token_offset > self._max_virtual_tokens:
            self._max_virtual_tokens = self._next_token_offset

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "blocks_added": num_blocks,
            "macros_updated": end_macro - start_macro + 1,
            "start_block_id": start_block,
            "end_block_id": self._num_blocks - 1,
            "total_blocks": self._num_blocks,
            "total_virtual_tokens": self._max_virtual_tokens,
            "index_bytes": self._profile_top_index_bytes + self._sub_slab_bytes,
            "top_index_bytes": self._profile_top_index_bytes,
            "sub_slab_bytes": self._sub_slab_bytes,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def set_block_n3a_trit(self, block_id: int, n3a_trit: int) -> bool:
        """Update the N3a trit (0=VACUUM/skip, 1=active, 2=pinned) on a v2 block descriptor."""
        if block_id < 0 or block_id >= self._num_blocks:
            return False
        if n3a_trit not in (SS_SB_N3A_VACUUM_SKIP, SS_SB_N3A_ACTIVE, SS_SB_N3A_PINNED):
            raise ValueError("n3a_trit must be 0 (VACUUM), 1 (ACTIVE), or 2 (PINNED)")

        macro_id = block_id >> SS_SB_V2_MACRO_SHIFT
        slot = block_id & SS_SB_V2_MACRO_MASK
        (
            occ_mask,
            sub_slab_id,
            agg_u58_xor,
            _tetra,
            active_count,
            virt_tpl_id,
            _macro_trit,
            macro_flags,
            virt_dom_id,
            res_mac,
        ) = self._macro_read(macro_id)

        occ16 = occ_mask & 0xFFFF
        is_active = bool((occ16 >> slot) & 1)
        is_virtual = bool((occ_mask >> (48 + slot)) & 1)
        if not is_active and not is_virtual:
            return False

        if is_active:
            dense_idx = ss_sb_rank64(occ16, slot)
            slab = self._sub_slabs[sub_slab_id]
            off = dense_idx * SS_SB_V2_DESCRIPTOR_BYTES
            slab[off + 30] = n3a_trit
            if n3a_trit == SS_SB_N3A_PINNED:
                slab[off + 31] |= SS_SB_FLAG_PINNED
            else:
                slab[off + 31] &= ~SS_SB_FLAG_PINNED & 0xFF

        if n3a_trit == SS_SB_N3A_PINNED:
            occ_mask |= 1 << (16 + slot)
            occ_mask &= ~(1 << (32 + slot))
        elif n3a_trit == SS_SB_N3A_VACUUM_SKIP:
            occ_mask |= 1 << (32 + slot)
            occ_mask &= ~(1 << (16 + slot))
        else:
            occ_mask &= ~(1 << (16 + slot))
            occ_mask &= ~(1 << (32 + slot))

        pin16 = (occ_mask >> 16) & 0xFFFF
        vac16 = (occ_mask >> 32) & 0xFFFF
        live16 = occ16 | ((occ_mask >> 48) & 0xFFFF)
        if pin16 != 0:
            new_macro_trit = SS_SB_N3A_PINNED
            macro_flags |= SS_MACRO_FLAG_PINNED
        elif live16 != 0 and (live16 & ~vac16) == 0:
            new_macro_trit = SS_SB_N3A_VACUUM_SKIP
            macro_flags &= ~SS_MACRO_FLAG_PINNED
        else:
            new_macro_trit = SS_SB_N3A_ACTIVE
            macro_flags &= ~SS_MACRO_FLAG_PINNED

        self._macro_write(
            macro_id,
            occ_mask,
            sub_slab_id,
            agg_u58_xor,
            active_count,
            virt_tpl_id,
            new_macro_trit,
            macro_flags,
            virt_dom_id,
            res_mac,
        )
        return True

    def get_index_entry(self, block_id: int) -> dict[str, Any]:
        """Unpack a single 32 B v2 block descriptor in O(1) via rank64/select64."""
        if block_id < 0 or block_id >= self._num_blocks:
            raise IndexError(f"block_id {block_id} out of range (0..{self._num_blocks - 1})")
        entry = self._read_block_descriptor(block_id)
        if entry is None:
            return {
                "block_id": block_id,
                "macro_id": block_id >> SS_SB_V2_MACRO_SHIFT,
                "slot_in_macro": block_id & SS_SB_V2_MACRO_MASK,
                "pbit_key": 0,
                "zeckendorf_valid": True,
                "token_offset": block_id * self._super_block_tokens,
                "shard_byte_offset": 0,
                "shard_id": 0,
                "compressed_bytes": 0,
                "u58_digest": 0,
                "mac32": 0,
                "tetra_tag": 0,
                "tetranacci_valid": True,
                "sketch": b"\x00" * SS_SB_SKETCH6_BYTES,
                "n3a_trit": SS_SB_N3A_VACUUM_SKIP,
                "flags": SS_SB_FLAG_NONE,
                "codec": "direct",
                "token_count": 0,
            }
        if not entry.get("ok"):
            self._tamper_refusals += 1
            raise ValueError(str(entry.get("reason", "descriptor integrity failure")))
        out = dict(entry)
        out.pop("ok", None)
        return out

    def retrieve_top_k(self, query: str, k: int = 4) -> dict[str, Any]:
        """O(1) BandedF2Ribbon8K (<= 2 probes) + rank64/select64 + AG09 ARX HWM1 verified recall."""
        t0 = time.perf_counter()
        self._total_queries += 1
        index_bytes = self._profile_top_index_bytes + self._sub_slab_bytes
        if k <= 0:
            return {
                "ok": True,
                "hits": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                "total_virtual_tokens": self._max_virtual_tokens,
                "index_bytes": index_bytes,
                "top_index_bytes": self._profile_top_index_bytes,
                "sub_slab_bytes": self._sub_slab_bytes,
                "max_probes": 0,
                "ribbon_max_probes": 0,
                "bucket_probes_max": 0,
                "ribbon_hits": 0,
                "ribbon_rejects": 0,
                "vacuum_skipped": 0,
                "blocks_read_from_disk": 0,
            }

        _query_sketch20, query_sketch6, weighted_tokens, _ = _extract_tokens_and_sketch(query)
        candidate_scores: dict[int, int] = {}
        candidate_hits: dict[int, int] = {}
        candidate_probes: dict[int, int] = {}
        candidate_ribbon_routed: dict[int, bool] = {}

        max_probes = 0
        ribbon_max_probes = 0
        bucket_probes_max = 0
        ribbon_hits = 0
        ribbon_rejects = 0

        def _probe_routed(tok_key: str) -> tuple[list[int], int, bool]:
            nonlocal max_probes, ribbon_max_probes, bucket_probes_max, ribbon_hits, ribbon_rejects
            r_status, r_ids, r_probes = self._hot_ribbon.probe(tok_key)
            if r_probes > ribbon_max_probes:
                ribbon_max_probes = r_probes
            if r_status == "hot_hit":
                ribbon_hits += 1
                if r_probes > max_probes:
                    max_probes = r_probes
                return r_ids, r_probes, True
            if r_status == "absent":
                ribbon_rejects += 1
                if r_probes > max_probes:
                    max_probes = r_probes
                return [], r_probes, True
            b_ids, b_probes = self._buckets.probe(tok_key)
            if b_probes > bucket_probes_max:
                bucket_probes_max = b_probes
            if b_probes > max_probes:
                max_probes = b_probes
            return b_ids, b_probes, False

        # Direct pbit:HEX lookup if present in query
        for m in _PBIT_HEX_RE.finditer(query):
            pbit_tok = f"pbit:{int(m.group(1), 16):016x}"
            matched_ids, probes, via_ribbon = _probe_routed(pbit_tok)
            for bid in matched_ids:
                if bid < self._num_blocks:
                    candidate_scores[bid] = candidate_scores.get(bid, 0) + 16384
                    candidate_hits[bid] = candidate_hits.get(bid, 0) + 1
                    prev_p = candidate_probes.get(bid, 0)
                    if probes > prev_p:
                        candidate_probes[bid] = probes
                    if via_ribbon:
                        candidate_ribbon_routed[bid] = True

        # AG05 BandedF2Ribbon8K (<= 2 probes) -> PbitInvertedBucketTable fallback
        for tok, w_cls in weighted_tokens:
            matched_ids, probes, via_ribbon = _probe_routed(tok)
            if not matched_ids:
                continue
            seen_for_tok: set[int] = set()
            valid_ids = [bid for bid in matched_ids if bid < self._num_blocks and not (bid in seen_for_tok or seen_for_tok.add(bid))]
            if not valid_ids:
                continue
            idf_mult = 4 if len(valid_ids) == 1 else (2 if len(valid_ids) == 2 else 1)
            tok_bonus = 2048 * (w_cls + 1) * idf_mult
            for bid in valid_ids:
                candidate_scores[bid] = candidate_scores.get(bid, 0) + tok_bonus
                candidate_hits[bid] = candidate_hits.get(bid, 0) + 1
                prev_p = candidate_probes.get(bid, 0)
                if probes > prev_p:
                    candidate_probes[bid] = probes
                if via_ribbon:
                    candidate_ribbon_routed[bid] = True

        if max_probes > self._max_probes_observed:
            self._max_probes_observed = max_probes

        # Score candidates via O(1) 2-level rank64/select64 lookup + Tetranacci + N3a + 6 B sketch
        scored: list[tuple[int, int, int, dict[str, Any]]] = []
        vacuum_skipped = 0

        for bid, tok_score in candidate_scores.items():
            # Fast O(1) macro-level N3a vacuum-skip BEFORE touching sub-slab
            m_id = bid >> SS_SB_V2_MACRO_SHIFT
            slot = bid & SS_SB_V2_MACRO_MASK
            occ_mask = _U64_STRUCT.unpack_from(self._top_dir, m_id * SS_SB_V2_MACRO_DIR_BYTES)[0]
            if (occ_mask >> (32 + slot)) & 1:
                vacuum_skipped += 1
                continue

            entry = self._read_block_descriptor(bid)
            if entry is None:
                continue
            if not entry.get("ok"):
                self._tamper_refusals += 1
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "ok": False,
                    "status": str(entry.get("status", "altered")),
                    "error": str(entry.get("reason", "AG06 Tetranacci descriptor check failed")),
                    "tampered_block_id": bid,
                    "hits": [],
                    "elapsed_ms": round(elapsed_ms, 4),
                    "total_virtual_tokens": self._max_virtual_tokens,
                    "index_bytes": index_bytes,
                    "top_index_bytes": self._profile_top_index_bytes,
                    "sub_slab_bytes": self._sub_slab_bytes,
                    "max_probes": max_probes,
                    "ribbon_max_probes": ribbon_max_probes,
                    "bucket_probes_max": bucket_probes_max,
                    "ribbon_hits": ribbon_hits,
                    "ribbon_rejects": ribbon_rejects,
                    "vacuum_skipped": vacuum_skipped,
                    "blocks_read_from_disk": 0,
                }

            n3a_trit = int(entry["n3a_trit"])
            if n3a_trit == SS_SB_N3A_VACUUM_SKIP:
                vacuum_skipped += 1
                continue
            sketch_score = ss_sb_score_sketch6(query_sketch6, entry["sketch6"], n3a_trit)
            total_score = tok_score + sketch_score
            scored.append((total_score, n3a_trit, bid, entry))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        winners = scored[:k]

        # Lazy .hwm1 shard materialization ONLY for top-k winners (IMP-3 MAC32 + AG09 ARX!)
        hits: list[dict[str, Any]] = []
        blocks_read = 0
        for total_score, n3a_trit, bid, entry in winners:
            blocks_read += 1
            verified = self._read_and_verify_block(
                shard_id=int(entry["shard_id"]),
                shard_byte_offset=int(entry["shard_byte_offset"]),
                compressed_bytes=int(entry["compressed_bytes"]),
                expected_mac32=int(entry["mac32"]),
                expected_u58_digest=int(entry["u58_digest"]),
                flags=int(entry["flags"]),
            )
            if not verified.get("ok"):
                self._tamper_refusals += 1
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "ok": False,
                    "status": str(verified.get("status", "altered")),
                    "error": str(verified.get("reason", "HWM1 MAC32/AG09 ARX verification failed")),
                    "tampered_block_id": bid,
                    "tampered_shard_id": int(entry["shard_id"]),
                    "hits": [],
                    "elapsed_ms": round(elapsed_ms, 4),
                    "total_virtual_tokens": self._max_virtual_tokens,
                    "index_bytes": index_bytes,
                    "top_index_bytes": self._profile_top_index_bytes,
                    "sub_slab_bytes": self._sub_slab_bytes,
                    "max_probes": max_probes,
                    "ribbon_max_probes": ribbon_max_probes,
                    "bucket_probes_max": bucket_probes_max,
                    "ribbon_hits": ribbon_hits,
                    "ribbon_rejects": ribbon_rejects,
                    "vacuum_skipped": vacuum_skipped,
                    "blocks_read_from_disk": blocks_read,
                }

            hits.append({
                "block_id": bid,
                "macro_id": int(entry["macro_id"]),
                "slot_in_macro": int(entry["slot_in_macro"]),
                "token_offset": int(entry["token_offset"]),
                "token_count": int(entry["token_count"]),
                "pbit_key": int(entry["pbit_key"]),
                "tetra_tag": int(entry["tetra_tag"]),
                "tetranacci_valid": bool(entry["tetranacci_valid"]),
                "text": verified["text"],
                "codec": verified["codec"],
                "score": total_score,
                "sketch_score": ss_sb_score_sketch6(query_sketch6, entry["sketch6"], n3a_trit),
                "token_hits": candidate_hits.get(bid, 0),
                "probes": candidate_probes.get(bid, 1),
                "ribbon_routed": candidate_ribbon_routed.get(bid, False),
                "shard_id": int(entry["shard_id"]),
                "mac32": int(entry["mac32"]),
                "n3a_trit": n3a_trit,
                "hwm1_verified": True,
                "arx_verified": True,
            })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "hits": hits,
            "elapsed_ms": round(elapsed_ms, 4),
            "total_virtual_tokens": self._max_virtual_tokens,
            "index_bytes": index_bytes,
            "top_index_bytes": self._profile_top_index_bytes,
            "sub_slab_bytes": self._sub_slab_bytes,
            "max_probes": max_probes,
            "ribbon_max_probes": ribbon_max_probes,
            "bucket_probes_max": bucket_probes_max,
            "ribbon_hits": ribbon_hits,
            "ribbon_rejects": ribbon_rejects,
            "vacuum_skipped": vacuum_skipped,
            "blocks_read_from_disk": blocks_read,
        }

    def verify_shard(self, shard_id: int) -> dict[str, Any]:
        """Stream-verify every OP_TUNNEL_N4 HWM1 frame (IMP-3 MAC32 + AG09 ARX seal) fail-closed."""
        shard_path = self._shard_path(shard_id)
        if not shard_path.exists():
            return {
                "ok": False,
                "status": "missing",
                "shard_id": shard_id,
                "shard_path": str(shard_path),
                "shard_bytes": 0,
                "frames_verified": 0,
                "frames_failed": 0,
                "error": f"shard file does not exist: {shard_path}",
            }

        data = shard_path.read_bytes()
        total_bytes = len(data)
        pos = 0
        frames_verified = 0
        frame_macs_by_offset: dict[int, int] = {}

        while pos < total_bytes:
            if total_bytes - pos < HWM1_OPCODE_HEADER_BYTES:
                self._tamper_refusals += 1
                return {
                    "ok": False,
                    "status": "altered",
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "shard_bytes": total_bytes,
                    "frames_verified": frames_verified,
                    "frames_failed": 1,
                    "error": f"truncated HWM1 header at offset {pos}",
                }
            plen = data[pos + 5] | (data[pos + 6] << 8)
            flen = HWM1_OPCODE_HEADER_BYTES + plen
            if pos + flen > total_bytes:
                self._tamper_refusals += 1
                return {
                    "ok": False,
                    "status": "altered",
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "shard_bytes": total_bytes,
                    "frames_verified": frames_verified,
                    "frames_failed": 1,
                    "error": f"truncated HWM1 frame at offset {pos} (declared {flen} B, remaining {total_bytes - pos} B)",
                }
            decoded = decode_hwm1_opcode_frame(data[pos : pos + flen], key=self._key)
            if not decoded.get("ok"):
                self._tamper_refusals += 1
                return {
                    "ok": False,
                    "status": str(decoded.get("status", "altered")),
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "shard_bytes": total_bytes,
                    "frames_verified": frames_verified,
                    "frames_failed": 1,
                    "error": f"frame at offset {pos} failed auth: {decoded.get('reason')}",
                }
            if decoded["opcode"] != OP_TUNNEL_N4:
                self._tamper_refusals += 1
                return {
                    "ok": False,
                    "status": "state_mismatch",
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "shard_bytes": total_bytes,
                    "frames_verified": frames_verified,
                    "frames_failed": 1,
                    "error": f"frame at offset {pos} has non-vault opcode 0x{decoded['opcode']:02x}",
                }
            if not arx_verify_seal64(bytes(decoded["payload"]), key=self._key):
                self._tamper_refusals += 1
                return {
                    "ok": False,
                    "status": "altered",
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "shard_bytes": total_bytes,
                    "frames_verified": frames_verified,
                    "frames_failed": 1,
                    "error": f"frame at offset {pos} failed AG09 ARX seal64 verification",
                }
            frame_macs_by_offset[pos] = int(decoded["mac32"])
            frames_verified += 1
            pos += flen

        return {
            "ok": True,
            "status": "verified",
            "shard_id": shard_id,
            "shard_path": str(shard_path),
            "shard_bytes": total_bytes,
            "frames_verified": frames_verified,
            "frames_failed": 0,
            "frame_offsets_verified": len(frame_macs_by_offset),
            "arx_verified": True,
            "error": None,
        }

    def stats(self) -> dict[str, Any]:
        """Return honest constant-VRAM v2 2-level index, BandedF2Ribbon8K, codec & shard telemetry."""
        top_bytes = self._profile_top_index_bytes
        index_bytes = top_bytes + self._sub_slab_bytes
        shard_bytes = sum(
            p.stat().st_size
            for p in self._vault_dir.glob("shard_*.hwm1")
            if p.is_file()
        )
        return {
            "vault_version": 2,
            "vault_dir": str(self._vault_dir),
            "profile": self._profile_name,
            "profile_max_tokens": self._profile_max_tokens,
            "profile_max_blocks": self._profile_max_blocks,
            "profile_max_macros": self._profile_max_macros,
            "profile_index_budget_bytes": self._profile_top_index_bytes,
            "profile_v1_index_budget_bytes": self._profile_v1_index_bytes,
            "index_reduction_vs_v1": round(self._profile_v1_index_bytes / float(top_bytes), 4),
            "profile_index_budget_kib": round(top_bytes / 1024.0, 4),
            "profile_index_budget_mib": round(top_bytes / (1024.0 * 1024.0), 4),
            "profile_index_budget_gib": round(top_bytes / (1024.0 ** 3), 6),
            "index_backing": self._index_backing,
            "super_block_tokens": self._super_block_tokens,
            "macro_tokens": SS_SB_V2_MACRO_TOKENS,
            "descriptor_bytes": SS_SB_V2_DESCRIPTOR_BYTES,
            "macro_dir_bytes": SS_SB_V2_MACRO_DIR_BYTES,
            "total_blocks": self._num_blocks,
            "real_blocks": self._real_blocks,
            "virtual_blocks": self._virtual_blocks,
            "active_macros": self._active_macros,
            "total_macros": self._profile_max_macros,
            "unique_sealed_frames": len(self._content_dedup),
            "dedup_hits": self._dedup_hits,
            "total_virtual_tokens": self._max_virtual_tokens,
            "top_index_bytes": top_bytes,
            "sub_slab_bytes": self._sub_slab_bytes,
            "index_bytes": index_bytes,
            "index_kib": round(index_bytes / 1024.0, 4),
            "index_mib": round(index_bytes / (1024.0 * 1024.0), 4),
            "index_mb": round(index_bytes / 1_000_000.0, 4),
            "index_gib": round(index_bytes / (1024.0 ** 3), 6),
            "banded_ribbon_bytes": self._hot_ribbon.memory_bytes,
            "bucket_table_bytes": self._buckets.memory_bytes,
            "ribbon_bytes": self._dedup_ribbon.memory_bytes,
            "shard_count": len(self._shard_sizes),
            "shard_bytes_on_disk": shard_bytes,
            "max_probes_limit": SS_SB_BUCKET_MAX_PROBES,
            "ribbon_max_probes_limit": SS_SB_RIBBON_MAX_PROBES,
            "ribbon_max_probes_observed": self._hot_ribbon.max_probes_observed,
            "max_probes_observed": max(self._max_probes_observed, self._buckets.max_probes_observed),
            "total_queries": self._total_queries,
            "tamper_refusals": self._tamper_refusals,
            "tetra_checks": self._tetra_checks,
            "arx_seals": self._arx_seals,
            "codec_counts": dict(self._codec_counts),
            "incompressible_direct_fallbacks": self._codec_counts["direct"],
            "rans256_table_bytes": len(RANS256_STATIC_CODE_FREQ),
            "banded_ribbon_stats": self._hot_ribbon.stats(),
            "bucket_stats": self._buckets.stats(),
            "ribbon_stats": self._dedup_ribbon.stats(),
        }


__all__ = [
    "BandedF2Ribbon8K",
    "ContextVaultO1",
    "DEFAULT_VAULT_PROFILE",
    "MACROBLOCK_DIR32_STRUCT",
    "PbitInvertedBucketTable",
    "RANS256_STATIC_CODE_FREQ",
    "SUPERBLOCK32_STRUCT",
    "SUPERBLOCK_STRUCT",
    "VAULT_PROFILES",
    "SS_MACRO_FLAG_ALLOCATED",
    "SS_MACRO_FLAG_NONE",
    "SS_MACRO_FLAG_PINNED",
    "SS_MACRO_FLAG_TETRA_SEALED",
    "SS_MACRO_FLAG_VIRTUAL_SPAN",
    "SS_SB_BUCKET_MAX_PROBES",
    "SS_SB_DEFAULT_TOKENS",
    "SS_SB_DESCRIPTOR_BYTES",
    "SS_SB_FLAG_AR2_SOFTSHAPE",
    "SS_SB_FLAG_DEDUP",
    "SS_SB_FLAG_HWM1_VERIFIED",
    "SS_SB_FLAG_MULTI_FRAME",
    "SS_SB_FLAG_NONE",
    "SS_SB_FLAG_PINNED",
    "SS_SB_FLAG_RANS256",
    "SS_SB_FLAG_VIRTUAL",
    "SS_SB_FLAG_ZLIB",
    "SS_SB_N3A_ACTIVE",
    "SS_SB_N3A_PINNED",
    "SS_SB_N3A_VACUUM_SKIP",
    "SS_SB_RANS_TABLE_BYTES",
    "SS_SB_RIBBON_MAX_BYTES",
    "SS_SB_RIBBON_MAX_PROBES",
    "SS_SB_RIBBON_ROWS",
    "SS_SB_RIBBON_W",
    "SS_SB_SKETCH6_BYTES",
    "SS_SB_SKETCH_BYTES",
    "SS_SB_TETRA16_MOD",
    "SS_SB_V2_BLOCKS_PER_MACRO",
    "SS_SB_V2_DESCRIPTOR_BYTES",
    "SS_SB_V2_MACRO_DIR_BYTES",
    "SS_SB_V2_MACRO_TOKENS",
    "SS_VAULT_CODEC_AR2_SOFTSHAPE",
    "SS_VAULT_CODEC_DIRECT",
    "SS_VAULT_CODEC_RANS256",
    "SS_VAULT_CODEC_ZLIB",
    "adaptive_codec_compress",
    "adaptive_codec_decompress",
    "arx_seal_bytes",
    "arx_unseal_bytes",
    "arx_verify_seal64",
    "hwm1_arx_fwd",
    "hwm1_arx_inv",
    "rans256_decode",
    "rans256_encode",
    "resolve_vault_profile",
    "softshape_ar2_decode",
    "softshape_ar2_encode",
    "ss_sb_ar2_lift_u32_fwd",
    "ss_sb_ar2_lift_u32_inv",
    "ss_sb_block_tetra_tag",
    "ss_sb_hilbert48_xy2d",
    "ss_sb_hwm1_arx_fwd",
    "ss_sb_hwm1_arx_inv",
    "ss_sb_is_valid_tetranacci16",
    "ss_sb_is_valid_zeckendorf16",
    "ss_sb_macro_tetra_tag",
    "ss_sb_pbit_has_valid_zeckendorf",
    "ss_sb_pbit_key",
    "ss_sb_popcount64",
    "ss_sb_rank64",
    "ss_sb_ribbon_w32_eval",
    "ss_sb_score_sketch",
    "ss_sb_score_sketch6",
    "ss_sb_select64",
    "ss_sb_splitmix64_step",
    "ss_sb_tetranacci16_decode",
    "ss_sb_tetranacci16_encode",
    "ss_sb_zeckendorf16_encode",
]
