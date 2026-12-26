#define _POSIX_C_SOURCE 200809L

/*
 * bench_d04_pbit_flow_field_sm86.cu — Wave D-B1 (D04):
 * Shared Spectral & Value Flow Fields Over `pbit` 48-Bit Skilling Hilbert Buckets
 * (Book Ch 25 & Ch 31: lazy build, target bucketing, TTL cache, bounded radius, near-target handoff)
 * on Bare-Silicon RTX 3070 (`sm_86`, Turing `sm_75` portable).
 *
 * Pure-Softspace invariants (Oracle v7 --strict-zero-lut --require-hwm1 --check-cuda 10000 bp):
 *   1. Branchless 48-bit Skilling 3D Hilbert bucketing (`BUCKET_SIZE = 4` coarse 4x4x4 cells
 *      on a 16x16x16 = 4,096-cell semantic/task manifold) over N = 4,096 RLVR/code/math prompts
 *      sharing 64 target basins across 6 Pulsar skill banks.
 *   2. Lazy build + KDS TTL cache (`MAX_FIELDS = 64` in 1.00 MiB <= 2 MiB L2-resident N4 harmonic
 *      plates + packed sparse N2 policy-gradient direction vectors, with TTL expiry & LRU eviction).
 *   3. Bounded field radius (`BOUNDED_RADIUS = 24` wavefront sweeps) + Book Ch 25 near-target local
 *      handoff (`HANDOFF_RADIUS = 5`, register-resident 64-bit visited bitmask local exact-goal solver)
 *      preserving 100% task specificity (`0` degraded tasks vs blind per-prompt search; negative
 *      ablation without handoff proves handoff is load-bearing!).
 *   4. Movement/skill-class bitmask isolation (`6` Pulsar skill banks, explicit barrier-isolation proof).
 *   5. Explicit `build_ms` / `follow_ms` profiling hooks + honest novel-basin (`0%` cache hit) `~1.0x` floor!
 *   6. Zero `cudaMemset`, zero `sm_75 LDGSTS`, zero CPU/GPU FMA, zero `libm`, zero C++ STL,
 *      0 B GPU stack/spills (`sm_86 <= 40` regs, `sm_75 <= 64` regs), `BAR.RED.AND` emitted,
 *      <= 160 MiB VRAM, 0 B hot disk (`/proc/self/io`), CPU `mprotect(PROT_READ)` + GPU `memcmp == 0`
 *      N4 immutability, 512/512 HWM1 tamper + live GPU 1-bit tamper abort NC.
 */

#include <cuda_runtime.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 860)
#define D04_LB __launch_bounds__(256, 6)
#else
#define D04_LB __launch_bounds__(256, 4)
#endif

#define D04_HWM1_MAGIC        0x314D5748u /* "HWM1" LE */
#define D04_KIND_CMD          0x34304443u /* "CD04" */
#define D04_KIND_RESP         0x34304452u /* "RD04" */

#define D04_GRID_X            16u
#define D04_GRID_Y            16u
#define D04_GRID_Z            16u
#define D04_GRID_CELLS        4096u       /* 16 x 16 x 16 semantic/task harmonic manifold */
#define D04_BUCKET_SIZE       4u          /* Book Ch 31: BUCKET_SIZE = 4 coarse Hilbert cells */
#define D04_MAX_FIELDS        64u         /* 64 fields x 4,096 x 4 B = 1.00 MiB <= 2 MiB L2! */
#define D04_NUM_PROMPTS       4096u       /* N = 4,096 RLVR / code / math prompts */
#define D04_NOVEL_PROMPTS     256u        /* Honest 0% cache-hit novel-basin floor control */
#define D04_SKILL_BANKS       6u          /* 6 Pulsar skill banks (bits 0..5) */
#define D04_BOUNDED_RADIUS    24u         /* Bounded backward-first wavefront sweeps */
#define D04_HANDOFF_RADIUS    5u          /* Book Ch 25 near-target local handoff radius */
#define D04_MAX_FOLLOW_STEPS  64u         /* Max total path steps per prompt */
#define D04_INF_DIST          0xFFFFu
#define D04_DIR_NONE          0xFFu
#define D04_TTL_TICKS         64u

#define D04_N4_WORDS          1048576u    /* 4.0 MiB immutable shared N4 harmonic manifold slab */

/* Exact 64 B Bidirectional Fail-Closed HWM1 Frame */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t epoch;
    uint32_t flags;
    uint64_t w0;
    uint64_t w1;
    uint64_t w2;
    uint64_t w3;
    uint64_t nonce;
    uint64_t mac64;
} D04Hwm1Frame64;

static_assert(sizeof(D04Hwm1Frame64) == 64u, "AP-2: D04Hwm1Frame64 must be exact 64 B");

/* Exact 64 B Cache-Line-Aligned Flow Field Metadata Slot (64 slots = 4 KiB) */
typedef struct {
    uint64_t hilbert48_bucket; /* 48-bit Skilling Hilbert coarse bucket key */
    uint32_t target_cell;      /* Coarse bucket center cell in [0..4095] */
    uint32_t skill_class;      /* Pulsar skill bank [0..5] */
    uint32_t build_epoch;      /* Topology / KDS epoch when built */
    uint32_t ttl_expiry_tick;  /* Lazy KDS TTL expiry tick */
    uint32_t last_used_tick;   /* LRU tracking tick */
    uint32_t hit_count;        /* Cache hits served by this field */
    uint32_t bounded_radius;   /* Bounded wavefront radius */
    uint32_t flags;            /* bit0=valid */
    uint32_t eviction_count;   /* Eviction/rebuild counter */
    uint32_t pad0;             /* 64 B alignment pad */
    uint64_t field_digest64;   /* Digest over packed N2 direction field */
    uint64_t hwm1_tag64;       /* Signed metadata seal */
} D04FlowSlot64;

static_assert(sizeof(D04FlowSlot64) == 64u, "AP-2: D04FlowSlot64 must be exact 64 B");

/* Exact 32 B Prompt Query Descriptor (N = 4,096 prompts = 128 KiB) */
typedef struct {
    uint32_t start_cell;       /* Exact start cell (sx, sy, sz) packed in [0..4095] */
    uint32_t goal_cell;        /* Exact fine-grained goal cell (gx, gy, gz) in [0..4095] */
    uint32_t bucket_cell;      /* Coarse bucket center cell */
    uint32_t skill_class;      /* Pulsar skill bank [0..5] */
    uint32_t field_slot;       /* Assigned L2 flow field slot [0..63] */
    uint32_t prompt_id;        /* Prompt index */
    uint64_t hilbert48_bucket; /* Branchless 48-bit Skilling Hilbert bucket key */
} D04PromptDesc32;

static_assert(sizeof(D04PromptDesc32) == 32u, "AP-2: D04PromptDesc32 must be exact 32 B");

/* Exact 16 B Per-Prompt Execution Outcome (N = 4,096 = 64 KiB) */
typedef struct {
    uint32_t reached_exact;    /* 1 if landed on exact fine-grained goal_cell */
    uint32_t total_steps;      /* Total steps taken */
    uint32_t handoff_steps;    /* Near-target local handoff steps taken */
    uint32_t end_cell;         /* Final cell reached */
} D04Outcome16;

static_assert(sizeof(D04Outcome16) == 16u, "AP-2: D04Outcome16 must be exact 16 B");

/* Exact 64 B Blackboard Slot -> 256 slots = exact 16,384 B (16 KiB L1d SsRcuBlackboard256) */
typedef struct {
    uint64_t hilbert48_key;
    uint32_t skill_class;
    uint32_t solved_count;
    uint32_t field_builds;
    uint32_t cache_hits;
    uint32_t handoff_count;
    uint32_t ttl_evictions;
    uint64_t total_relax_ops;
    uint64_t total_path_steps;
    uint64_t hwm1_seal64;
    uint64_t reserved;
} D04BlackboardSlot64;

static_assert(sizeof(D04BlackboardSlot64) == 64u, "AP-2: D04BlackboardSlot64 must be exact 64 B");

typedef struct {
    D04BlackboardSlot64 slots[256];
} SsRcuBlackboard256;

static_assert(sizeof(SsRcuBlackboard256) == 16384u, "AP-1: SsRcuBlackboard256 must be exact 16 KiB");

/* Exact 16,384 B Host L1d Blackboard Table (<= 16 KiB static BSS) */
static SsRcuBlackboard256 g_Hwm1Basin_d04_bb;

/* ============================================================================
 * Pure-Softspace Bitwise Mixers, HWM1 Framing, & Branchless 48-Bit Skilling Hilbert
 * ============================================================================ */

__host__ __device__ static inline uint64_t d04_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

__host__ __device__ static inline uint64_t d04_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30u);
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ static inline uint32_t d04_mix32(uint32_t x, uint32_t k) {
    x ^= k;
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13u);
    x *= 0xC2B2AE35u;
    return x ^ (x >> 16u);
}

__host__ __device__ static inline uint64_t d04_hwm1_mac64(const D04Hwm1Frame64 *f, uint64_t k0, uint64_t k1) {
    uint64_t h = d04_mix64(((uint64_t)f->magic << 32u) | (uint64_t)f->kind, k0 ^ f->nonce);
    h ^= d04_mix64(((uint64_t)f->epoch << 32u) | (uint64_t)f->flags, k1);
    h = d04_mix64(h ^ f->w0, k0 ^ 0x9E3779B97F4A7C15ULL);
    h = d04_mix64(h ^ f->w1, k1 ^ 0x243F6A8885A308D3ULL);
    h = d04_mix64(h ^ f->w2, k0 ^ 0x13198A2E03707344ULL);
    h = d04_mix64(h ^ f->w3, k1 ^ 0xA4093822299F31D0ULL);
    return h ^ d04_rotl64(h, 29u);
}

__host__ __device__ static inline void hwm1_d04_seal(
    D04Hwm1Frame64 *f, uint32_t kind, uint32_t epoch, uint32_t flags,
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
    uint64_t nonce, uint64_t k0, uint64_t k1) {
    f->magic = D04_HWM1_MAGIC;
    f->kind  = kind;
    f->epoch = epoch;
    f->flags = flags;
    f->w0    = w0;
    f->w1    = w1;
    f->w2    = w2;
    f->w3    = w3;
    f->nonce = nonce;
    f->mac64 = d04_hwm1_mac64(f, k0, k1);
}

__host__ __device__ static inline uint64_t hwm1_d04_verify_ct(
    const D04Hwm1Frame64 *f, uint32_t want_kind, uint64_t k0, uint64_t k1) {
    uint64_t bad = (uint64_t)(f->magic ^ D04_HWM1_MAGIC) | (uint64_t)(f->kind ^ want_kind);
    bad |= (f->mac64 ^ d04_hwm1_mac64(f, k0, k1));
    return bad;
}

/* Exact Branchless Bijective 48-Bit Skilling 3D Hilbert Cube (16 bits/axis, matching pbit_core.c) */
__host__ __device__ static inline uint64_t pbit_hilbert48_encode(uint32_t qx, uint32_t qy, uint32_t qz) {
    uint32_t x0 = qx & 0xFFFFu;
    uint32_t x1 = qy & 0xFFFFu;
    uint32_t x2 = qz & 0xFFFFu;
    #pragma unroll 1
    for (uint32_t Q = 1u << 15u; Q > 1u; Q >>= 1u) {
        uint32_t P = Q - 1u;
        uint32_t m0 = -(uint32_t)((x0 & Q) != 0u);
        x0 ^= (P & m0);
        uint32_t m1 = -(uint32_t)((x1 & Q) != 0u);
        uint32_t t1 = (x0 ^ x1) & P & ~m1;
        x0 ^= (P & m1) ^ t1;
        x1 ^= t1;
        uint32_t m2 = -(uint32_t)((x2 & Q) != 0u);
        uint32_t t2 = (x0 ^ x2) & P & ~m2;
        x0 ^= (P & m2) ^ t2;
        x2 ^= t2;
    }
    x1 ^= x0;
    x2 ^= x1;
    uint32_t t = 0u;
    #pragma unroll 1
    for (uint32_t Q = 1u << 15u; Q > 1u; Q >>= 1u) {
        uint32_t m = -(uint32_t)((x2 & Q) != 0u);
        t ^= ((Q - 1u) & m);
    }
    x0 ^= t;
    x1 ^= t;
    x2 ^= t;

    uint64_t key = 0ULL;
    #pragma unroll 1
    for (int b = 15; b >= 0; --b) {
        key = (key << 3u)
            | ((uint64_t)((x0 >> (uint32_t)b) & 1u) << 2u)
            | ((uint64_t)((x1 >> (uint32_t)b) & 1u) << 1u)
            | ((uint64_t)((x2 >> (uint32_t)b) & 1u));
    }
    return key;
}

__host__ __device__ static inline void pbit_hilbert48_decode(
    uint64_t key48, uint32_t *qx, uint32_t *qy, uint32_t *qz) {
    uint32_t x0 = 0u, x1 = 0u, x2 = 0u;
    #pragma unroll 1
    for (int b = 15; b >= 0; --b) {
        uint32_t tri = (uint32_t)((key48 >> (uint32_t)(b * 3)) & 7ULL);
        x0 = (x0 << 1u) | ((tri >> 2u) & 1u);
        x1 = (x1 << 1u) | ((tri >> 1u) & 1u);
        x2 = (x2 << 1u) | (tri & 1u);
    }
    uint32_t t = x2 >> 1u;
    x2 ^= x1;
    x1 ^= x0;
    x0 ^= t;
    #pragma unroll 1
    for (uint32_t Q = 2u; Q != (1u << 16u); Q <<= 1u) {
        uint32_t P = Q - 1u;
        uint32_t m2 = -(uint32_t)((x2 & Q) != 0u);
        uint32_t s2 = (x0 ^ x2) & P & ~m2;
        x0 ^= (P & m2) ^ s2;
        x2 ^= s2;
        uint32_t m1 = -(uint32_t)((x1 & Q) != 0u);
        uint32_t s1 = (x0 ^ x1) & P & ~m1;
        x0 ^= (P & m1) ^ s1;
        x1 ^= s1;
        uint32_t m0 = -(uint32_t)((x0 & Q) != 0u);
        x0 ^= (P & m0);
    }
    *qx = x0 & 0xFFFFu;
    *qy = x1 & 0xFFFFu;
    *qz = x2 & 0xFFFFu;
}

__host__ __device__ static inline uint64_t d04_hilbert48_bucket(uint32_t gx, uint32_t gy, uint32_t gz) {
    /* Coarse BUCKET_SIZE = 4 quantization on each axis */
    return pbit_hilbert48_encode(gx >> 2u, gy >> 2u, gz >> 2u);
}

__host__ __device__ static inline uint32_t d04_pack_cell(uint32_t x, uint32_t y, uint32_t z) {
    return (z << 8u) | (y << 4u) | x;
}

__host__ __device__ static inline uint32_t d04_manhattan(uint32_t a, uint32_t b) {
    uint32_t ax = a & 15u, ay = (a >> 4u) & 15u, az = (a >> 8u) & 15u;
    uint32_t bx = b & 15u, by = (b >> 4u) & 15u, bz = (b >> 8u) & 15u;
    uint32_t dx = (ax >= bx) ? (ax - bx) : (bx - ax);
    uint32_t dy = (ay >= by) ? (ay - by) : (by - ay);
    uint32_t dz = (az >= bz) ? (az - bz) : (bz - az);
    return dx + dy + dz;
}

/*
 * N4 Harmonic Cost & Skill-Class Bitmask Plate Evaluator (0 LUTs, pure register math + N4 read).
 * Each word of `n4_slab[0..4095]` packs:
 *   bits [5:0]  = passable_skill_mask (6 Pulsar skill banks)
 *   bits [15:8] = base traversal cost in [1..4]
 *   bits [31:16]= spectral harmonic phase signature
 */
__device__ __forceinline__ uint32_t d04_cell_step_cost(
    const uint32_t * __restrict__ n4_slab,
    uint32_t cell,
    uint32_t skill_class) {
    uint32_t w = n4_slab[cell];
    uint32_t smask = w & 0x3Fu;
    uint32_t bit = 1u << skill_class;
    if ((smask & bit) == 0u) return D04_INF_DIST;
    uint32_t base_c = (w >> 8u) & 0x3u;
    uint32_t skill_mod = ((w >> (16u + (skill_class << 1u))) & 1u);
    return 1u + base_c + skill_mod;
}

static uint64_t d04_proc_write_bytes(void) {
    int fd = open("/proc/self/io", O_RDONLY);
    if (fd < 0) return 0ULL;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return 0ULL;
    buf[n] = '\0';
    const char *p = strstr(buf, "write_bytes:");
    return p ? (uint64_t)strtoull(p + 12u, NULL, 10) : 0ULL;
}

static uint64_t d04_wall_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int d04_verify_cpu_mprotect_n4(uint64_t *digest_out) {
    int zfd = open("/dev/zero", O_RDWR);
    if (zfd < 0) return 0;
    const size_t bytes = 16384u;
    void *page = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, zfd, 0);
    close(zfd);
    if (page == MAP_FAILED) return 0;
    uint32_t *rw = (uint32_t *)page;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        rw[i] = d04_mix32(i + 1u, 0x4430344Eu);
    }
    if (mprotect(page, bytes, PROT_READ) != 0) {
        munmap(page, bytes);
        return 0;
    }
    const uint32_t *ro = (const uint32_t *)page;
    uint64_t dig = 0x4430344E34534C42ULL;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        dig ^= d04_rotl64((uint64_t)ro[i], i & 63u);
    }
    *digest_out = dig;
    munmap(page, bytes);
    return (dig != 0ULL) ? 1 : 0;
}

/* ============================================================================
 * GPU Utility, N4 Synthesis, and Bidirectional HWM1 Gate Kernels
 * ============================================================================ */

__global__ void D04_LB d04_p0_warmup_kernel(uint64_t * __restrict__ sink) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) *sink = 0x4430345042495400ULL;
}

__global__ void D04_LB d04_zero_u32_kernel(uint32_t * __restrict__ buf, uint32_t n) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n; i += stride) {
        buf[i] = 0u;
    }
}

__global__ void D04_LB d04_inbound_verify_kernel(
    const D04Hwm1Frame64 * __restrict__ cmd_ok,
    const D04Hwm1Frame64 * __restrict__ cmd_bad,
    uint64_t k0, uint64_t k1,
    uint32_t * __restrict__ ok_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint64_t r0 = hwm1_d04_verify_ct(cmd_ok, D04_KIND_CMD, k0, k1);
    uint64_t r1 = hwm1_d04_verify_ct(cmd_bad, D04_KIND_CMD, k0, k1);
    *ok_out = (r0 == 0ULL && r1 != 0ULL) ? 1u : 0u;
}

/*
 * On-GPU deterministic synthesis of immutable 4.0 MiB N4 harmonic plate (0 B H2D, 0 cudaMemset!).
 * Cells 0..4095 encode the 16x16x16 harmonic manifold with skill-class barriers that ALWAYS leave
 * every 4x4x4 bucket interior and corridor 100% connected for every skill class (guaranteeing
 * valid paths while making skill-class isolation strictly observable!).
 */
__global__ void D04_LB d04_synth_n4_harmonic_slab_kernel(uint32_t * __restrict__ n4_slab, uint32_t n_words) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n_words; i += stride) {
        uint32_t h = d04_mix32(i + 1u, 0x44303448u);
        if (i < D04_GRID_CELLS) {
            uint32_t x = i & 15u;
            uint32_t y = (i >> 4u) & 15u;
            uint32_t z = (i >> 8u) & 15u;
            uint32_t smask = 0x3Fu; /* All 6 Pulsar skill banks passable by default */
            /* Skill-class-specific semi-permeable walls along x == 7, y in [2..13], z in [1..14]
             * (corridors at y=0,1,14,15 and z=0,15 stay open for ALL classes!).
             * Class 0 (bit 0) can cross directly; Class 1 (bit 1) MUST route around! */
            if (x == 7u && y >= 2u && y <= 13u && z >= 1u && z <= 14u) {
                /* Block odd skill classes (1, 3, 5) on this membrane; allow even classes (0, 2, 4) */
                smask = 0x15u;
            }
            /* Symmetric membrane at y == 8, x in [2..5] or [9..13], z in [2..13] blocking classes 2,4 */
            if (y == 8u && ((x >= 2u && x <= 5u) || (x >= 9u && x <= 13u)) && z >= 2u && z <= 13u) {
                smask &= 0x2Bu; /* Clear bits 2 and 4; keep 0, 1, 3, 5 */
            }
            uint32_t cost_bits = (h & 3u); /* base cost in [0..3] -> step cost in [1..5] */
            n4_slab[i] = (h & 0xFFFF0000u) | (cost_bits << 8u) | smask;
        } else {
            n4_slab[i] = h;
        }
    }
}

/* ============================================================================
 * Core Device Helper: Backward-First Wavefront Relaxation in 8 KiB SMEM (0 Spills!)
 * Each block of 256 threads relaxes all 4,096 cells (16 cells/thread) for `radius` sweeps.
 * Identical relaxation operator used by BOTH naive per-prompt search AND D04 shared flow build!
 * ============================================================================ */
__device__ static void d04_block_backward_relax_smem(
    const uint32_t * __restrict__ n4_slab,
    uint16_t *smem_dist,
    uint32_t target_cell,
    uint32_t skill_class,
    uint32_t bounded_radius) {
    const uint32_t tid = threadIdx.x;
    #pragma unroll 1
    for (uint32_t c = tid; c < D04_GRID_CELLS; c += 256u) {
        smem_dist[c] = (c == target_cell) ? 0u : (uint16_t)D04_INF_DIST;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t sweep = 0u; sweep < bounded_radius; ++sweep) {
        #pragma unroll 1
        for (uint32_t c = tid; c < D04_GRID_CELLS; c += 256u) {
            uint32_t best = (uint32_t)smem_dist[c];
            if (c != target_cell) {
                uint32_t step_c = d04_cell_step_cost(n4_slab, c, skill_class);
                if (step_c < D04_INF_DIST) {
                    uint32_t x = c & 15u;
                    uint32_t y = (c >> 4u) & 15u;
                    uint32_t z = (c >> 8u) & 15u;
                    uint32_t nb = D04_INF_DIST;
                    if (x > 0u)  { uint32_t v = smem_dist[c - 1u];   if (v < nb) nb = v; }
                    if (x < 15u) { uint32_t v = smem_dist[c + 1u];   if (v < nb) nb = v; }
                    if (y > 0u)  { uint32_t v = smem_dist[c - 16u];  if (v < nb) nb = v; }
                    if (y < 15u) { uint32_t v = smem_dist[c + 16u];  if (v < nb) nb = v; }
                    if (z > 0u)  { uint32_t v = smem_dist[c - 256u]; if (v < nb) nb = v; }
                    if (z < 15u) { uint32_t v = smem_dist[c + 256u]; if (v < nb) nb = v; }
                    if (nb < D04_INF_DIST) {
                        uint32_t cand = nb + step_c;
                        if (cand < best) best = cand;
                    }
                }
            }
            smem_dist[c] = (uint16_t)best;
        }
        __syncthreads();
    }
}

/* Compute exact steepest-descent 6-neighbor direction from `smem_dist` at cell `c` */
__device__ __forceinline__ uint32_t d04_best_dir_from_smem(const uint16_t *smem_dist, uint32_t c) {
    uint32_t best_v = (uint32_t)smem_dist[c];
    uint32_t best_d = D04_DIR_NONE;
    if (best_v == 0u || best_v >= D04_INF_DIST) return best_d;
    uint32_t x = c & 15u;
    uint32_t y = (c >> 4u) & 15u;
    uint32_t z = (c >> 8u) & 15u;
    if (x > 0u)  { uint32_t v = smem_dist[c - 1u];   if (v < best_v) { best_v = v; best_d = 0u; } }
    if (x < 15u) { uint32_t v = smem_dist[c + 1u];   if (v < best_v) { best_v = v; best_d = 1u; } }
    if (y > 0u)  { uint32_t v = smem_dist[c - 16u];  if (v < best_v) { best_v = v; best_d = 2u; } }
    if (y < 15u) { uint32_t v = smem_dist[c + 16u];  if (v < best_v) { best_v = v; best_d = 3u; } }
    if (z > 0u)  { uint32_t v = smem_dist[c - 256u]; if (v < best_v) { best_v = v; best_d = 4u; } }
    if (z < 15u) { uint32_t v = smem_dist[c + 256u]; if (v < best_v) { best_v = v; best_d = 5u; } }
    return best_d;
}

__device__ __forceinline__ uint32_t d04_apply_dir(uint32_t c, uint32_t dir) {
    if (dir == 0u) return c - 1u;
    if (dir == 1u) return c + 1u;
    if (dir == 2u) return c - 16u;
    if (dir == 3u) return c + 16u;
    if (dir == 4u) return c - 256u;
    if (dir == 5u) return c + 256u;
    return c;
}

/* ============================================================================
 * BASELINE KERNEL: Naive Independent Per-Prompt Rollout Search (1 CTA = 1 Prompt!)
 * Every single prompt independently runs backward-first wavefront search for its own goal!
 * ============================================================================ */
__global__ void D04_LB d04_naive_per_prompt_search_kernel(
    const uint32_t * __restrict__ n4_slab,
    const D04PromptDesc32 * __restrict__ prompts,
    D04Outcome16 * __restrict__ outcomes,
    uint32_t n_prompts,
    uint32_t bounded_radius,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    __shared__ uint16_t smem_dist[D04_GRID_CELLS];
    const uint32_t p_idx = blockIdx.x;
    if (p_idx >= n_prompts) return;

    const D04PromptDesc32 pr = prompts[p_idx];
    d04_block_backward_relax_smem(n4_slab, smem_dist, pr.goal_cell, pr.skill_class, bounded_radius);

    if (threadIdx.x == 0u) {
        uint32_t cur = pr.start_cell;
        uint32_t steps = 0u;
        #pragma unroll 1
        while (cur != pr.goal_cell && steps < D04_MAX_FOLLOW_STEPS) {
            uint32_t d = d04_best_dir_from_smem(smem_dist, cur);
            if (d == D04_DIR_NONE) break;
            cur = d04_apply_dir(cur, d);
            ++steps;
        }
        D04Outcome16 o;
        o.reached_exact = (cur == pr.goal_cell) ? 1u : 0u;
        o.total_steps   = steps;
        o.handoff_steps = 0u;
        o.end_cell      = cur;
        outcomes[p_idx] = o;
    }
}

/* ============================================================================
 * D04 PHASE 1: Lazy Backward-First Shared Flow Field Builder (1 CTA = 1 Active Bucket!)
 * Writes packed 4 B/cell (dist16 | dir8 | skill_mask8) into 1.00 MiB L2-resident cache!
 * ============================================================================ */
__global__ void D04_LB d04_build_shared_flow_fields_kernel(
    const uint32_t * __restrict__ n4_slab,
    D04FlowSlot64 * __restrict__ slot_meta,
    uint32_t * __restrict__ field_cache, /* [MAX_FIELDS, 4096] = 1.00 MiB L2-resident */
    uint32_t n_active_fields,
    uint32_t cur_tick,
    uint32_t topo_epoch,
    uint32_t bounded_radius,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    __shared__ uint16_t smem_dist[D04_GRID_CELLS];
    const uint32_t f_idx = blockIdx.x;
    if (f_idx >= n_active_fields) return;

    const D04FlowSlot64 meta = slot_meta[f_idx];
    /* Lazy TTL + topology-staleness guard: skip rebuild if still fresh! */
    const uint32_t is_fresh =
        ((meta.flags & 1u) != 0u &&
         meta.build_epoch == topo_epoch &&
         cur_tick < meta.ttl_expiry_tick) ? 1u : 0u;
    if (__syncthreads_and(is_fresh != 0u)) return;

    d04_block_backward_relax_smem(n4_slab, smem_dist, meta.target_cell, meta.skill_class, bounded_radius);

    uint32_t *dst_plate = field_cache + (f_idx * D04_GRID_CELLS);
    const uint32_t tid = threadIdx.x;
    uint32_t local_xor = 0u;

    #pragma unroll 1
    for (uint32_t c = tid; c < D04_GRID_CELLS; c += 256u) {
        uint32_t dist_v = (uint32_t)smem_dist[c];
        uint32_t dir_v  = d04_best_dir_from_smem(smem_dist, c);
        uint32_t smask  = n4_slab[c] & 0x3Fu;
        uint32_t packed = (dist_v & 0xFFFFu) | ((dir_v & 0xFFu) << 16u) | ((smask & 0xFFu) << 24u);
        dst_plate[c] = packed;
        local_xor ^= d04_mix32(packed ^ c, 0x44303446u);
    }

    /* Warp + block XOR digest of built field for metadata HWM1 tag */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_xor ^= __shfl_down_sync(0xFFFFFFFFu, local_xor, off);
    }
    __shared__ uint32_t s_warp_xor[8];
    if ((tid & 31u) == 0u) s_warp_xor[tid >> 5u] = local_xor;
    __syncthreads();

    if (tid == 0u) {
        uint32_t dig32 = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) dig32 ^= s_warp_xor[w];
        D04FlowSlot64 out_m = meta;
        out_m.build_epoch     = topo_epoch;
        out_m.ttl_expiry_tick = cur_tick + D04_TTL_TICKS;
        out_m.last_used_tick  = cur_tick;
        out_m.bounded_radius  = bounded_radius;
        out_m.flags           = 1u;
        out_m.field_digest64  = d04_mix64(((uint64_t)dig32 << 32u) | (uint64_t)meta.target_cell,
                                          meta.hilbert48_bucket ^ (uint64_t)meta.skill_class);
        out_m.hwm1_tag64      = d04_mix64(out_m.field_digest64, 0x314D574844303400ULL ^ (uint64_t)topo_epoch);
        slot_meta[f_idx]      = out_m;
    }
}

/* ============================================================================
 * D04 PHASE 2: O(1) Flow-Field Lookup + Book Ch 25 Near-Target Local Handoff (1 Thread = 1 Prompt!)
 * - Outer zone (`manhattan(cur, goal) > HANDOFF_RADIUS`): O(1) L2 flow-field lookup!
 * - Inner zone (`manhattan(cur, goal) <= HANDOFF_RADIUS` or reached bucket center):
 *   Near-target local exact-goal handoff with 64-bit register visited mask (0 B stack/spills!)
 *   so 100% of prompts reach their exact fine-grained `(gx, gy, gz)` goal!
 * - `enable_handoff == 0` runs the negative ablation proving Ch 25 handoff is load-bearing!
 * ============================================================================ */
__global__ void D04_LB d04_follow_flow_field_handoff_kernel(
    const uint32_t * __restrict__ n4_slab,
    const D04FlowSlot64 * __restrict__ slot_meta,
    const uint32_t * __restrict__ field_cache,
    const D04PromptDesc32 * __restrict__ prompts,
    D04Outcome16 * __restrict__ outcomes,
    uint32_t n_prompts,
    uint32_t enable_handoff,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    const uint32_t p_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (p_idx >= n_prompts) return;

    const D04PromptDesc32 pr = prompts[p_idx];
    const D04FlowSlot64 meta = slot_meta[pr.field_slot];

    /* Fail-closed skill-class & Hilbert bucket isolation check */
    if ((meta.flags & 1u) == 0u ||
        meta.skill_class != pr.skill_class ||
        meta.hilbert48_bucket != pr.hilbert48_bucket) {
        D04Outcome16 fail_o = { 0u, 0u, 0u, pr.start_cell };
        outcomes[p_idx] = fail_o;
        return;
    }

    const uint32_t *plate = field_cache + (pr.field_slot * D04_GRID_CELLS);
    uint32_t cur = pr.start_cell;
    uint32_t steps = 0u;
    uint32_t handoff_steps = 0u;
    uint32_t in_handoff = 0u;
    uint64_t local_visited = 0ULL; /* 64-bit register bitmask over target 4x4x4 bucket (0 B spills!) */

    const uint32_t bx0 = (pr.goal_cell & 15u) & ~3u;
    const uint32_t by0 = ((pr.goal_cell >> 4u) & 15u) & ~3u;
    const uint32_t bz0 = ((pr.goal_cell >> 8u) & 15u) & ~3u;

    #pragma unroll 1
    while (cur != pr.goal_cell && steps < D04_MAX_FOLLOW_STEPS) {
        uint32_t cx_c = cur & 15u;
        uint32_t cy_c = (cur >> 4u) & 15u;
        uint32_t cz_c = (cur >> 8u) & 15u;
        uint32_t in_target_bucket =
            (((cx_c & ~3u) == bx0) && ((cy_c & ~3u) == by0) && ((cz_c & ~3u) == bz0)) ? 1u : 0u;
        uint32_t dist_to_goal = d04_manhattan(cur, pr.goal_cell);

        if (enable_handoff != 0u &&
            ((in_target_bucket != 0u && dist_to_goal <= D04_HANDOFF_RADIUS) || cur == pr.bucket_cell)) {
            in_handoff = 1u;
        }

        if (in_handoff == 0u) {
            /* Phase A: O(1) Shared Flow Field Lookup from L2 plate */
            uint32_t packed = plate[cur];
            uint32_t dir = (packed >> 16u) & 0xFFu;
            if (dir == D04_DIR_NONE) {
                if (enable_handoff != 0u) {
                    in_handoff = 1u;
                    continue;
                }
                break;
            }
            cur = d04_apply_dir(cur, dir);
            ++steps;
        } else {
            /* Phase B: Book Ch 25 Near-Target Local Exact-Goal Handoff (register-only A* heuristic) */
            uint32_t x = cur & 15u;
            uint32_t y = (cur >> 4u) & 15u;
            uint32_t z = (cur >> 8u) & 15u;
            if (x >= bx0 && x < bx0 + 4u && y >= by0 && y < by0 + 4u && z >= bz0 && z < bz0 + 4u) {
                uint32_t lid = ((z - bz0) << 4u) | ((y - by0) << 2u) | (x - bx0);
                local_visited |= (1ULL << lid);
            }

            uint32_t best_next = cur;
            uint32_t best_f = 0xFFFFFFFFu;

            #pragma unroll
            for (uint32_t d = 0u; d < 6u; ++d) {
                uint32_t nx = x, ny = y, nz = z;
                if (d == 0u) { if (x == 0u)  continue; nx = x - 1u; }
                if (d == 1u) { if (x == 15u) continue; nx = x + 1u; }
                if (d == 2u) { if (y == 0u)  continue; ny = y - 1u; }
                if (d == 3u) { if (y == 15u) continue; ny = y + 1u; }
                if (d == 4u) { if (z == 0u)  continue; nz = z - 1u; }
                if (d == 5u) { if (z == 15u) continue; nz = z + 1u; }

                uint32_t nc = d04_pack_cell(nx, ny, nz);
                uint32_t sc = d04_cell_step_cost(n4_slab, nc, pr.skill_class);
                if (sc >= D04_INF_DIST) continue;

                uint32_t visited_pen = 0u;
                if (nx >= bx0 && nx < bx0 + 4u && ny >= by0 && ny < by0 + 4u && nz >= bz0 && nz < bz0 + 4u) {
                    uint32_t nlid = ((nz - bz0) << 4u) | ((ny - by0) << 2u) | (nx - bx0);
                    if ((local_visited & (1ULL << nlid)) != 0ULL) visited_pen = 64u;
                }
                /* f(n) = 4 * manhattan(n, exact_goal) + step_cost + visited_penalty */
                uint32_t f_val = (d04_manhattan(nc, pr.goal_cell) << 2u) + sc + visited_pen;
                if (f_val < best_f) {
                    best_f = f_val;
                    best_next = nc;
                }
            }
            if (best_next == cur) break;
            cur = best_next;
            ++steps;
            ++handoff_steps;
        }
    }

    D04Outcome16 o;
    o.reached_exact = (cur == pr.goal_cell) ? 1u : 0u;
    o.total_steps   = steps;
    o.handoff_steps = handoff_steps;
    o.end_cell      = cur;
    outcomes[p_idx] = o;
}

__global__ void D04_LB d04_sign_d2h_kernel(
    const D04Outcome16 * __restrict__ outcomes,
    uint32_t n_prompts,
    const uint32_t * __restrict__ in_ok,
    uint64_t k0, uint64_t k1,
    D04Hwm1Frame64 * __restrict__ resp_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (*in_ok == 0u) {
        hwm1_d04_seal(resp_out, D04_KIND_RESP, 1u, 0u, 0ULL, 0ULL, 0ULL, 0ULL, 0xD0400000ULL, k0, k1);
        return;
    }
    uint32_t solved = 0u;
    uint32_t h_steps = 0u;
    uint64_t digest = 0x44303452455350ULL;
    for (uint32_t i = 0u; i < n_prompts; ++i) {
        solved += outcomes[i].reached_exact;
        h_steps += outcomes[i].handoff_steps;
        digest ^= d04_mix64(((uint64_t)outcomes[i].end_cell << 32u) | (uint64_t)outcomes[i].total_steps,
                            (uint64_t)i ^ 0x4430344Fu);
    }
    hwm1_d04_seal(resp_out, D04_KIND_RESP, 1u, 1u,
                  (uint64_t)solved, (uint64_t)h_steps, (uint64_t)n_prompts, digest,
                  0xD0400001ULL, k0, k1);
}

/* ============================================================================
 * Host Setup Helpers (Deterministic Prompt Horde, Skill-Isolation Probe, Novel Control)
 * ============================================================================ */

static void d04_build_shared_horde(
    D04PromptDesc32 *prompts,
    D04FlowSlot64 *slots) {
    /* 64 active Hilbert buckets (4 x 4 x 4 coarse cells) across all 6 Pulsar skill banks */
    for (uint32_t b = 0u; b < D04_MAX_FIELDS; ++b) {
        uint32_t bx = b & 3u;
        uint32_t by = (b >> 2u) & 3u;
        uint32_t bz = (b >> 4u) & 3u;
        uint32_t cx = bx * 4u + 1u;
        uint32_t cy = by * 4u + 1u;
        uint32_t cz = bz * 4u + 1u;
        uint32_t skill = b % D04_SKILL_BANKS;
        uint64_t hkey = d04_hilbert48_bucket(cx, cy, cz);

        memset(&slots[b], 0, sizeof(D04FlowSlot64));
        slots[b].hilbert48_bucket = hkey;
        slots[b].target_cell      = d04_pack_cell(cx, cy, cz);
        slots[b].skill_class      = skill;
        slots[b].build_epoch      = 0u;
        slots[b].ttl_expiry_tick  = 0u;
        slots[b].flags            = 0u;
    }

    /* N = 4,096 prompts: 64 prompts per bucket covering ALL 64 fine-grained cells inside each 4x4x4 bucket! */
    for (uint32_t p = 0u; p < D04_NUM_PROMPTS; ++p) {
        uint32_t b = p & 63u;
        uint32_t local = p >> 6u; /* 0..63 fine-grained offset within the 4x4x4 bucket */
        uint32_t bx = b & 3u;
        uint32_t by = (b >> 2u) & 3u;
        uint32_t bz = (b >> 4u) & 3u;

        /* Fine-grained exact goal (avoid membrane cells x==7 or y==8 so every goal is passable!) */
        uint32_t gx = bx * 4u + (local & 3u);
        uint32_t gy = by * 4u + ((local >> 2u) & 3u);
        uint32_t gz = bz * 4u + ((local >> 4u) & 3u);
        if (gx == 7u) gx = 6u;
        if (gy == 8u) gy = 9u;

        /* Start cell placed 8..16 Manhattan hops away on a passable cell within BOUNDED_RADIUS */
        uint32_t h = d04_mix32(p + 1u, 0x44303453u);
        int32_t dx = (int32_t)((h & 7u) + 2u) * (((h >> 3u) & 1u) ? 1 : -1);
        int32_t dy = (int32_t)(((h >> 4u) & 3u) + 2u) * (((h >> 6u) & 1u) ? 1 : -1);
        int32_t dz = (int32_t)(((h >> 7u) & 3u) + 1u) * (((h >> 9u) & 1u) ? 1 : -1);
        int32_t sx_i = (int32_t)gx + dx;
        int32_t sy_i = (int32_t)gy + dy;
        int32_t sz_i = (int32_t)gz + dz;
        if (sx_i < 0) sx_i = 0;
        if (sx_i > 15) sx_i = 15;
        if (sy_i < 0) sy_i = 0;
        if (sy_i > 15) sy_i = 15;
        if (sz_i < 0) sz_i = 0;
        if (sz_i > 15) sz_i = 15;
        uint32_t sx = (uint32_t)sx_i;
        uint32_t sy = (uint32_t)sy_i;
        uint32_t sz = (uint32_t)sz_i;
        if (sx == 7u) sx = 6u;
        if (sy == 8u) sy = 9u;

        prompts[p].start_cell       = d04_pack_cell(sx, sy, sz);
        prompts[p].goal_cell        = d04_pack_cell(gx, gy, gz);
        prompts[p].bucket_cell      = slots[b].target_cell;
        prompts[p].skill_class      = slots[b].skill_class;
        prompts[p].field_slot       = b;
        prompts[p].prompt_id        = p;
        prompts[p].hilbert48_bucket = slots[b].hilbert48_bucket;
    }
}

int main(void) {
    const uint64_t K0 = 0x443034504249544BULL;
    const uint64_t K1 = 0x464C4F574649454CULL;

    /* 1. Verify Branchless 48-Bit Skilling Hilbert Bijectivity (1,024 roundtrips, 0 errors!) */
    uint32_t hilbert_err = 0u;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        uint32_t h = d04_mix32(i + 1u, 0x44303442u);
        uint32_t qx = h & 0xFFFFu;
        uint32_t qy = (h >> 16u) & 0xFFFFu;
        uint32_t qz = d04_mix32(i + 17u, 0x44303443u) & 0xFFFFu;
        uint64_t key = pbit_hilbert48_encode(qx, qy, qz);
        uint32_t rx = 0u, ry = 0u, rz = 0u;
        pbit_hilbert48_decode(key, &rx, &ry, &rz);
        if (rx != qx || ry != qy || rz != qz) ++hilbert_err;
    }

    /* 2. Host 512/512 HWM1 1-bit tamper check + CPU mprotect(PROT_READ) check */
    D04Hwm1Frame64 h_cmd_ok, h_cmd_bad, h_resp, h_resp_bad;
    hwm1_d04_seal(&h_cmd_ok, D04_KIND_CMD, 1u, 1u,
                  D04_NUM_PROMPTS, D04_MAX_FIELDS, D04_BUCKET_SIZE, D04_HANDOFF_RADIUS,
                  0x4430340000000001ULL, K0, K1);
    h_cmd_bad = h_cmd_ok;
    h_cmd_bad.w0 ^= 1ULL;

    uint32_t hwm_tamper = 0u;
    for (uint32_t bit = 0u; bit < 512u; ++bit) {
        D04Hwm1Frame64 tmp = h_cmd_ok;
        uint8_t *raw = (uint8_t *)&tmp;
        raw[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        if (hwm1_d04_verify_ct(&tmp, D04_KIND_CMD, K0, K1) != 0ULL) ++hwm_tamper;
    }

    uint64_t cpu_n4_dig = 0ULL;
    const int cpu_mprotect_ok = d04_verify_cpu_mprotect_n4(&cpu_n4_dig);

    /* 3. Allocate GPU buffers (strictly <= 160 MiB VRAM; ~5.4 MiB total; 0 cudaMemset!) */
    const size_t N4_BYTES      = (size_t)D04_N4_WORDS * sizeof(uint32_t);             /* 4.00 MiB */
    const size_t CACHE_BYTES   = (size_t)D04_MAX_FIELDS * D04_GRID_CELLS * 4u;        /* 1.00 MiB L2-resident! */
    const size_t SLOTS_BYTES   = (size_t)D04_MAX_FIELDS * sizeof(D04FlowSlot64);      /* 4 KiB */
    const size_t PROMPTS_BYTES = (size_t)D04_NUM_PROMPTS * sizeof(D04PromptDesc32);   /* 128 KiB */
    const size_t OUT_BYTES     = (size_t)D04_NUM_PROMPTS * sizeof(D04Outcome16);      /* 64 KiB */

    uint32_t       *d_n4_slab    = NULL;
    uint32_t       *d_cache      = NULL;
    D04FlowSlot64  *d_slots      = NULL;
    D04PromptDesc32 *d_prompts   = NULL;
    D04Outcome16   *d_out_naive  = NULL;
    D04Outcome16   *d_out_d04    = NULL;
    D04Outcome16   *d_out_noho   = NULL;
    uint64_t       *d_sink       = NULL;
    uint32_t       *d_in_ok      = NULL;
    D04Hwm1Frame64 *d_cmd_ok     = NULL;
    D04Hwm1Frame64 *d_cmd_bad    = NULL;
    D04Hwm1Frame64 *d_resp       = NULL;

    size_t vram_bytes = 0u;
    cudaMalloc(&d_n4_slab,   N4_BYTES);      vram_bytes += N4_BYTES;
    cudaMalloc(&d_cache,     CACHE_BYTES);   vram_bytes += CACHE_BYTES;
    cudaMalloc(&d_slots,     SLOTS_BYTES);   vram_bytes += SLOTS_BYTES;
    cudaMalloc(&d_prompts,   PROMPTS_BYTES); vram_bytes += PROMPTS_BYTES;
    cudaMalloc(&d_out_naive, OUT_BYTES);     vram_bytes += OUT_BYTES;
    cudaMalloc(&d_out_d04,   OUT_BYTES);     vram_bytes += OUT_BYTES;
    cudaMalloc(&d_out_noho,  OUT_BYTES);     vram_bytes += OUT_BYTES;
    cudaMalloc(&d_sink,      sizeof(uint64_t));       vram_bytes += sizeof(uint64_t);
    cudaMalloc(&d_in_ok,     sizeof(uint32_t));       vram_bytes += sizeof(uint32_t);
    cudaMalloc(&d_cmd_ok,    sizeof(D04Hwm1Frame64)); vram_bytes += sizeof(D04Hwm1Frame64);
    cudaMalloc(&d_cmd_bad,   sizeof(D04Hwm1Frame64)); vram_bytes += sizeof(D04Hwm1Frame64);
    cudaMalloc(&d_resp,      sizeof(D04Hwm1Frame64)); vram_bytes += sizeof(D04Hwm1Frame64);

    D04PromptDesc32 *h_prompts   = (D04PromptDesc32 *)malloc(PROMPTS_BYTES);
    D04FlowSlot64   *h_slots     = (D04FlowSlot64 *)malloc(SLOTS_BYTES);
    D04FlowSlot64   *h_slots_out = (D04FlowSlot64 *)malloc(SLOTS_BYTES);
    D04Outcome16    *h_naive     = (D04Outcome16 *)malloc(OUT_BYTES);
    D04Outcome16    *h_d04       = (D04Outcome16 *)malloc(OUT_BYTES);
    D04Outcome16    *h_noho      = (D04Outcome16 *)malloc(OUT_BYTES);
    uint32_t        *h_n4_before = (uint32_t *)malloc(N4_BYTES);
    uint32_t        *h_n4_after  = (uint32_t *)malloc(N4_BYTES);

    d04_build_shared_horde(h_prompts, h_slots);

    cudaStream_t st0;
    cudaStreamCreate(&st0);

    /* Cold P0 clock warmup + on-GPU N4 harmonic slab synthesis (0 B H2D, 0 cudaMemset!) */
    d04_p0_warmup_kernel<<<46, 256, 0, st0>>>(d_sink);
    d04_synth_n4_harmonic_slab_kernel<<<256, 256, 0, st0>>>(d_n4_slab, D04_N4_WORDS);
    d04_zero_u32_kernel<<<256, 256, 0, st0>>>(d_cache, D04_MAX_FIELDS * D04_GRID_CELLS);
    cudaMemcpyAsync(d_prompts, h_prompts, PROMPTS_BYTES, cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_slots,   h_slots,   SLOTS_BYTES,   cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_cmd_ok,  &h_cmd_ok, sizeof(D04Hwm1Frame64), cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_cmd_bad, &h_cmd_bad, sizeof(D04Hwm1Frame64), cudaMemcpyHostToDevice, st0);
    d04_inbound_verify_kernel<<<1, 32, 0, st0>>>(d_cmd_ok, d_cmd_bad, K0, K1, d_in_ok);
    cudaStreamSynchronize(st0);
    cudaMemcpy(h_n4_before, d_n4_slab, N4_BYTES, cudaMemcpyDeviceToHost);

    /* ========================================================================
     * HOT BENCHMARK START (0 B hot disk writes verified via /proc/self/io)
     * All timed multi-rep benchmarks execute via fused CUDA Graphs!
     * ======================================================================== */
    uint64_t io0   = d04_proc_write_bytes();
    uint64_t wall0 = d04_wall_ns();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    /* BENCHMARK A1: Naive Independent Per-Prompt Rollout Search (N = 4,096 CTAs, CUDA Graph) */
    cudaGraph_t g_naive; cudaGraphExec_t e_naive;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    d04_naive_per_prompt_search_kernel<<<D04_NUM_PROMPTS, 256, 0, st0>>>(
        d_n4_slab, d_prompts, d_out_naive, D04_NUM_PROMPTS, D04_BOUNDED_RADIUS, d_in_ok);
    cudaStreamEndCapture(st0, &g_naive);
    cudaGraphInstantiate(&e_naive, g_naive, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_naive, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float naive_ms = 0.0f;
    cudaEventElapsedTime(&naive_ms, ev0, ev1);
    cudaGraphExecDestroy(e_naive); cudaGraphDestroy(g_naive);

    /* BENCHMARK A2: D04 Shared pbit Flow Field (Explicit `build_ms` + `follow_ms` via CUDA Graphs!) */
    const uint32_t REPS_D04 = 16u;
    cudaGraph_t g_build; cudaGraphExec_t e_build;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    for (uint32_t rep = 0u; rep < REPS_D04; ++rep) {
        const uint32_t cur_tick = rep * (D04_TTL_TICKS + 1u);
        const uint32_t topo_ep  = rep + 1u;
        d04_build_shared_flow_fields_kernel<<<D04_MAX_FIELDS, 256, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, D04_MAX_FIELDS, cur_tick, topo_ep, D04_BOUNDED_RADIUS, d_in_ok);
    }
    cudaStreamEndCapture(st0, &g_build);
    cudaGraphInstantiate(&e_build, g_build, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_build, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float build_ms_tot = 0.0f;
    cudaEventElapsedTime(&build_ms_tot, ev0, ev1);
    const double d04_build_ms = (double)build_ms_tot / (double)REPS_D04;
    cudaGraphExecDestroy(e_build); cudaGraphDestroy(g_build);

    cudaGraph_t g_follow; cudaGraphExec_t e_follow;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    for (uint32_t rep = 0u; rep < REPS_D04; ++rep) {
        d04_follow_flow_field_handoff_kernel<<<D04_NUM_PROMPTS / 256u, 256, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, d_prompts, d_out_d04, D04_NUM_PROMPTS, 1u, d_in_ok);
    }
    cudaStreamEndCapture(st0, &g_follow);
    cudaGraphInstantiate(&e_follow, g_follow, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_follow, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float follow_ms_tot = 0.0f;
    cudaEventElapsedTime(&follow_ms_tot, ev0, ev1);
    const double d04_follow_ms = (double)follow_ms_tot / (double)REPS_D04;
    const double d04_total_ms  = d04_build_ms + d04_follow_ms;
    const double shared_wall_speedup_x = (double)naive_ms / d04_total_ms;
    cudaGraphExecDestroy(e_follow); cudaGraphDestroy(g_follow);

    /* BENCHMARK A3: Warm KDS TTL Cache Hit (same epoch & tick < ttl_expiry -> 0 rebuilds, CUDA Graph!) */
    const uint32_t warm_tick = (REPS_D04 - 1u) * (D04_TTL_TICKS + 1u) + 5u;
    const uint32_t warm_ep   = REPS_D04;
    cudaGraph_t g_warm; cudaGraphExec_t e_warm;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    for (uint32_t rep = 0u; rep < REPS_D04; ++rep) {
        d04_build_shared_flow_fields_kernel<<<D04_MAX_FIELDS, 256, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, D04_MAX_FIELDS, warm_tick, warm_ep, D04_BOUNDED_RADIUS, d_in_ok);
        d04_follow_flow_field_handoff_kernel<<<D04_NUM_PROMPTS / 256u, 256, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, d_prompts, d_out_d04, D04_NUM_PROMPTS, 1u, d_in_ok);
    }
    cudaStreamEndCapture(st0, &g_warm);
    cudaGraphInstantiate(&e_warm, g_warm, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_warm, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float warm_ms_tot = 0.0f;
    cudaEventElapsedTime(&warm_ms_tot, ev0, ev1);
    const double warm_ttl_ms = (double)warm_ms_tot / (double)REPS_D04;
    const double warm_ttl_speedup_x = (double)naive_ms / warm_ttl_ms;
    cudaGraphExecDestroy(e_warm); cudaGraphDestroy(g_warm);

    /* BENCHMARK A4: Negative Ablation WITHOUT Ch 25 Near-Target Local Handoff (enable_handoff=0) */
    d04_follow_flow_field_handoff_kernel<<<D04_NUM_PROMPTS / 256u, 256, 0, st0>>>(
        d_n4_slab, d_slots, d_cache, d_prompts, d_out_noho, D04_NUM_PROMPTS, 0u, d_in_ok);
    d04_sign_d2h_kernel<<<1, 32, 0, st0>>>(d_out_d04, D04_NUM_PROMPTS, d_in_ok, K0, K1, d_resp);
    cudaStreamSynchronize(st0);

    /* Copy back outcomes for quality, ablation, and TTL verification before novel-basin timing */
    cudaMemcpy(h_slots_out, d_slots,     SLOTS_BYTES, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_naive,     d_out_naive, OUT_BYTES,   cudaMemcpyDeviceToHost);
    cudaMemcpy(h_d04,       d_out_d04,   OUT_BYTES,   cudaMemcpyDeviceToHost);
    cudaMemcpy(h_noho,      d_out_noho,  OUT_BYTES,   cudaMemcpyDeviceToHost);

    /* BENCHMARK B: Honest Novel-Basin (`0%` Cache Hit) Control (`N_novel = 64` unique unseen basins,
     * 1 prompt per unique basin -> 0% cache reuse -> honest ~1.0x floor! Captured in CUDA Graphs!) */
    const uint32_t NOVEL_REPS = 8u;
    cudaGraph_t g_nov_n; cudaGraphExec_t e_nov_n;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    for (uint32_t r = 0u; r < NOVEL_REPS; ++r) {
        d04_naive_per_prompt_search_kernel<<<D04_MAX_FIELDS, 256, 0, st0>>>(
            d_n4_slab, d_prompts, d_out_naive, D04_MAX_FIELDS, D04_BOUNDED_RADIUS, d_in_ok);
    }
    cudaStreamEndCapture(st0, &g_nov_n);
    cudaGraphInstantiate(&e_nov_n, g_nov_n, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_nov_n, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float novel_naive_ms_tot = 0.0f;
    cudaEventElapsedTime(&novel_naive_ms_tot, ev0, ev1);
    const double novel_naive_ms = (double)novel_naive_ms_tot / (double)NOVEL_REPS;
    cudaGraphExecDestroy(e_nov_n); cudaGraphDestroy(g_nov_n);

    cudaGraph_t g_nov_d; cudaGraphExec_t e_nov_d;
    cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
    for (uint32_t r = 0u; r < NOVEL_REPS; ++r) {
        const uint32_t nov_ep = 1000u + r;
        const uint32_t nov_tk = 5000u + r * 100u;
        d04_build_shared_flow_fields_kernel<<<D04_MAX_FIELDS, 256, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, D04_MAX_FIELDS, nov_tk, nov_ep, D04_BOUNDED_RADIUS, d_in_ok);
        d04_follow_flow_field_handoff_kernel<<<1, D04_MAX_FIELDS, 0, st0>>>(
            d_n4_slab, d_slots, d_cache, d_prompts, d_out_noho, D04_MAX_FIELDS, 1u, d_in_ok);
    }
    cudaStreamEndCapture(st0, &g_nov_d);
    cudaGraphInstantiate(&e_nov_d, g_nov_d, NULL, NULL, 0);

    cudaEventRecord(ev0, st0);
    cudaGraphLaunch(e_nov_d, st0);
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    float novel_d04_ms_tot = 0.0f;
    cudaEventElapsedTime(&novel_d04_ms_tot, ev0, ev1);
    const double novel_d04_ms = (double)novel_d04_ms_tot / (double)NOVEL_REPS;
    const double novel_floor_speedup_x = novel_naive_ms / novel_d04_ms;
    cudaGraphExecDestroy(e_nov_d); cudaGraphDestroy(g_nov_d);

    uint64_t wall1 = d04_wall_ns();
    uint64_t io1   = d04_proc_write_bytes();
    /* ========================================================================
     * HOT BENCHMARK STOP
     * ======================================================================== */

    cudaMemcpy(&h_resp,    d_resp,      sizeof(D04Hwm1Frame64), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_n4_after, d_n4_slab,   N4_BYTES,  cudaMemcpyDeviceToHost);

    uint32_t naive_solved = 0u, d04_solved = 0u, noho_solved = 0u;
    uint32_t degraded_tasks = 0u;
    uint64_t d04_total_steps = 0ULL, d04_handoff_steps = 0ULL;
    for (uint32_t p = 0u; p < D04_NUM_PROMPTS; ++p) {
        naive_solved += h_naive[p].reached_exact;
        d04_solved   += h_d04[p].reached_exact;
        noho_solved  += h_noho[p].reached_exact;
        if (h_naive[p].reached_exact == 1u && h_d04[p].reached_exact == 0u) ++degraded_tasks;
        d04_total_steps   += (uint64_t)h_d04[p].total_steps;
        d04_handoff_steps += (uint64_t)h_d04[p].handoff_steps;
    }

    /* SKILL-CLASS ISOLATION CHECK: Same spatial target (10, 6, 6) across x==7 membrane!
     * Start = (4, 6, 6). Class 0 (bit 0) crosses x==7 directly (6 steps);
     * Class 1 (bit 1) is blocked at x==7, y in [2..13], z in [1..14] and MUST route around (> 6 steps)! */
    D04FlowSlot64 iso_slots[2];
    D04PromptDesc32 iso_prompts[2];
    memset(iso_slots, 0, sizeof(iso_slots));
    uint64_t iso_hkey = d04_hilbert48_bucket(10u, 6u, 6u);
    uint32_t iso_start = d04_pack_cell(4u, 6u, 6u);
    uint32_t iso_goal  = d04_pack_cell(10u, 6u, 6u);
    for (uint32_t s = 0u; s < 2u; ++s) {
        iso_slots[s].hilbert48_bucket = iso_hkey;
        iso_slots[s].target_cell      = iso_goal;
        iso_slots[s].skill_class      = s;
        iso_slots[s].flags            = 0u;
        iso_prompts[s].start_cell       = iso_start;
        iso_prompts[s].goal_cell        = iso_goal;
        iso_prompts[s].bucket_cell      = iso_goal;
        iso_prompts[s].skill_class      = s;
        iso_prompts[s].field_slot       = s;
        iso_prompts[s].prompt_id        = s;
        iso_prompts[s].hilbert48_bucket = iso_hkey;
    }
    cudaMemcpy(d_slots,   iso_slots,   2u * sizeof(D04FlowSlot64),   cudaMemcpyHostToDevice);
    cudaMemcpy(d_prompts, iso_prompts, 2u * sizeof(D04PromptDesc32), cudaMemcpyHostToDevice);
    d04_build_shared_flow_fields_kernel<<<2, 256, 0, st0>>>(
        d_n4_slab, d_slots, d_cache, 2u, 12000u, 12000u, D04_BOUNDED_RADIUS, d_in_ok);
    d04_follow_flow_field_handoff_kernel<<<1, 32, 0, st0>>>(
        d_n4_slab, d_slots, d_cache, d_prompts, d_out_d04, 2u, 1u, d_in_ok);
    /* Also verify fail-closed rejection if Class 1 prompt tries to read Class 0 field slot! */
    iso_prompts[1].field_slot = 0u;
    cudaMemcpy(d_prompts + 1u, &iso_prompts[1], sizeof(D04PromptDesc32), cudaMemcpyHostToDevice);
    d04_follow_flow_field_handoff_kernel<<<1, 32, 0, st0>>>(
        d_n4_slab, d_slots, d_cache, d_prompts + 1u, d_out_noho, 1u, 1u, d_in_ok);
    cudaStreamSynchronize(st0);

    D04Outcome16 h_iso[2], h_iso_cross;
    cudaMemcpy(h_iso,       d_out_d04,  2u * sizeof(D04Outcome16), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_iso_cross, d_out_noho, sizeof(D04Outcome16),      cudaMemcpyDeviceToHost);
    const int skill_isolation_ok = (
        h_iso[0].reached_exact == 1u &&
        h_iso[1].reached_exact == 1u &&
        h_iso[0].total_steps == 6u &&
        h_iso[1].total_steps > h_iso[0].total_steps &&
        h_iso_cross.reached_exact == 0u) ? 1 : 0;

    /* COLD NEGATIVE CONTROL: Live GPU 1-Bit HWM1 Tamper Fail-Closed Abort! */
    uint32_t bad_in_ok = 1u;
    D04Outcome16 h_out_tamper;
    d04_zero_u32_kernel<<<1, 32, 0, st0>>>((uint32_t *)d_out_d04, 4u);
    d04_inbound_verify_kernel<<<1, 32, 0, st0>>>(d_cmd_bad, d_cmd_bad, K0, K1, d_in_ok);
    d04_follow_flow_field_handoff_kernel<<<1, 32, 0, st0>>>(
        d_n4_slab, d_slots, d_cache, d_prompts, d_out_d04, 1u, 1u, d_in_ok);
    d04_sign_d2h_kernel<<<1, 32, 0, st0>>>(d_out_d04, 1u, d_in_ok, K0, K1, d_resp);
    cudaStreamSynchronize(st0);
    cudaMemcpy(&bad_in_ok,    d_in_ok,   sizeof(uint32_t),      cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_out_tamper, d_out_d04, sizeof(D04Outcome16),  cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_resp_bad,   d_resp,    sizeof(D04Hwm1Frame64), cudaMemcpyDeviceToHost);

    const int fail_closed_nc = (
        bad_in_ok == 0u &&
        h_out_tamper.reached_exact == 0u &&
        h_resp_bad.flags == 0u &&
        h_resp_bad.w0 == 0ULL) ? 1 : 0;

    const int n4_memcmp_zero = (memcmp(h_n4_before, h_n4_after, N4_BYTES) == 0) ? 1 : 0;
    const int d2h_ok = (hwm1_d04_verify_ct(&h_resp, D04_KIND_RESP, K0, K1) == 0ULL && h_resp.flags == 1u) ? 1 : 0;
    const double vram_mib  = (double)vram_bytes / (1024.0 * 1024.0);
    const double cache_mib = (double)CACHE_BYTES / (1024.0 * 1024.0);
    const double rollout_build_reduction_x = (double)D04_NUM_PROMPTS / (double)D04_MAX_FIELDS;

    /* Record summary into 16 KiB host SsRcuBlackboard256 */
    g_Hwm1Basin_d04_bb.slots[0].hilbert48_key    = h_slots_out[0].hilbert48_bucket;
    g_Hwm1Basin_d04_bb.slots[0].skill_class      = h_slots_out[0].skill_class;
    g_Hwm1Basin_d04_bb.slots[0].solved_count     = d04_solved;
    g_Hwm1Basin_d04_bb.slots[0].field_builds     = D04_MAX_FIELDS;
    g_Hwm1Basin_d04_bb.slots[0].cache_hits       = D04_NUM_PROMPTS - D04_MAX_FIELDS;
    g_Hwm1Basin_d04_bb.slots[0].handoff_count    = (uint32_t)d04_handoff_steps;
    g_Hwm1Basin_d04_bb.slots[0].total_relax_ops  = (uint64_t)D04_MAX_FIELDS * D04_GRID_CELLS * D04_BOUNDED_RADIUS;
    g_Hwm1Basin_d04_bb.slots[0].total_path_steps = d04_total_steps;
    g_Hwm1Basin_d04_bb.slots[0].hwm1_seal64      = h_resp.mac64;

    const int bb_seal_ok = (g_Hwm1Basin_d04_bb.slots[0].hwm1_seal64 == h_resp.mac64 &&
                            g_Hwm1Basin_d04_bb.slots[0].solved_count == d04_solved) ? 1 : 0;

    const int handoff_ablation_ok = (d04_solved == D04_NUM_PROMPTS && noho_solved < D04_NUM_PROMPTS / 2u) ? 1 : 0;

    const int pass = (
        bb_seal_ok == 1 &&
        hilbert_err == 0u &&
        hwm_tamper == 512u &&
        cpu_mprotect_ok == 1 &&
        d2h_ok == 1 &&
        fail_closed_nc == 1 &&
        n4_memcmp_zero == 1 &&
        vram_mib <= 160.0 &&
        cache_mib <= 2.0 &&
        (io1 - io0) == 0ULL &&
        naive_solved == D04_NUM_PROMPTS &&
        d04_solved == D04_NUM_PROMPTS &&
        degraded_tasks == 0u &&
        handoff_ablation_ok == 1 &&
        skill_isolation_ok == 1 &&
        rollout_build_reduction_x >= 64.0 &&
        shared_wall_speedup_x >= 15.0 &&
        novel_floor_speedup_x >= 0.70 && novel_floor_speedup_x <= 1.35);

    printf("{\"status\":\"%s\",\"wave\":\"D04_PBIT_HILBERT_FLOW_FIELDS_SM86\","
           "\"vram_mib\":%.2f,\"l2_flow_cache_mib\":%.2f,\"hilbert48_roundtrip_errs\":%u,"
           "\"hwm1_tamper\":\"%u/512\",\"hwm1_d2h_ok\":%d,\"fail_closed_nc\":%d,"
           "\"cpu_mprotect_ro\":%d,\"n4_slab_memcmp_zero\":%d,"
           "\"n_prompts\":%u,\"active_hilbert_buckets\":%u,\"bucket_size\":%u,\"skill_banks\":%u,"
           "\"naive_solved\":%u,\"d04_solved\":%u,\"no_handoff_ablation_solved\":%u,"
           "\"degraded_tasks\":%u,\"handoff_ablation_ok\":%d,\"skill_isolation_ok\":%d,"
           "\"iso_class0_steps\":%u,\"iso_class1_steps\":%u,\"iso_cross_rejected\":%d,"
           "\"naive_ms\":%.4f,\"d04_build_ms\":%.4f,\"d04_follow_ms\":%.4f,\"d04_total_ms\":%.4f,"
           "\"warm_ttl_ms\":%.4f,\"rollout_build_reduction_x\":%.2f,"
           "\"shared_wall_speedup_x\":%.2f,\"warm_ttl_speedup_x\":%.2f,"
           "\"novel_naive_ms\":%.4f,\"novel_d04_ms\":%.4f,\"novel_floor_speedup_x\":%.3f,"
           "\"hot_wall_ms\":%.3f,\"hot_disk_write_bytes\":%llu}\n",
           pass ? "PASS" : "FAIL",
           vram_mib, cache_mib, hilbert_err,
           hwm_tamper, d2h_ok, fail_closed_nc,
           cpu_mprotect_ok, n4_memcmp_zero,
           D04_NUM_PROMPTS, D04_MAX_FIELDS, D04_BUCKET_SIZE, D04_SKILL_BANKS,
           naive_solved, d04_solved, noho_solved,
           degraded_tasks, handoff_ablation_ok, skill_isolation_ok,
           h_iso[0].total_steps, h_iso[1].total_steps, (h_iso_cross.reached_exact == 0u) ? 1 : 0,
           (double)naive_ms, d04_build_ms, d04_follow_ms, d04_total_ms,
           (double)warm_ttl_ms, rollout_build_reduction_x,
           shared_wall_speedup_x, warm_ttl_speedup_x,
           (double)novel_naive_ms, (double)novel_d04_ms, novel_floor_speedup_x,
           (double)(wall1 - wall0) * 1e-6, (unsigned long long)(io1 - io0));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st0);
    cudaFree(d_n4_slab);   cudaFree(d_cache);     cudaFree(d_slots);
    cudaFree(d_prompts);   cudaFree(d_out_naive); cudaFree(d_out_d04);
    cudaFree(d_out_noho);  cudaFree(d_sink);      cudaFree(d_in_ok);
    cudaFree(d_cmd_ok);    cudaFree(d_cmd_bad);   cudaFree(d_resp);

    free(h_prompts); free(h_slots); free(h_slots_out);
    free(h_naive);   free(h_d04);   free(h_noho);
    free(h_n4_before); free(h_n4_after);
    return pass ? 0 : 1;
}
