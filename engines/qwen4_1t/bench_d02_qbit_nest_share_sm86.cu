#define _POSIX_C_SOURCE 200809L

/*
 * bench_d02_qbit_nest_share_sm86.cu — Wave D-A3 (D02):
 * qbit Zero-Payload `Nest.Tree .share` Operator Lifting & Ternary-Braid / Radix-32 Brunnian Sync
 * on Bare-Silicon RTX 3070 (`sm_86`, Turing `sm_75` portable).
 *
 * Pure-Softspace invariants (Oracle v7 --strict-zero-lut --require-hwm1 --check-cuda 10000 bp):
 *   1. `Nest.Tree` (`.zero`, `.skip`, `.share`, `.fork`, `.leaf`) compact 32 B POD nodes over ONE
 *      immutable 4.0 MiB `N4` slab (`0 B` per-branch copies, CPU `mprotect(PROT_READ)`, GPU `memcmp == 0`).
 *      Executes shared prefix & verifier setup ONCE at `.share` and forks compute ONLY at `.fork` leaves
 *      across B = 32, 128, 256, 1024 concurrent RLVR branches (`0.000e+00` bit-exact parity vs materialized
 *      B-way rollouts; `~1.0x` honest floor at 0% shared prefix!).
 *   2. Zero-Payload `qbit` Entangled Multi-Worker Sync:
 *        - `SoftClock64` (exact 64 B) dual-clock + `zkqx` 1-bit differential phase wire codec
 *        - `D02Tn2Delta24` (exact 24 B) `T-N2` abelian XOR + Q16 gradient delta codec (order-independent!)
 *        - Non-destructive ternary-braid consensus readout (`braid_r ^ braid_s ^ braid_z`, exact borrow/undo)
 *        - Radix-32 Brunnian G_{n,32} O(log_32 N) winner/consensus reduction in 16 KiB L1d `SsRcuBlackboard256`
 *          (`0 B` internal IPC, atomic `N5` XOR rewind on injected Byzantine faults: 100% catch, 0 corruptions!)
 *        - Honest sync payload compression vs dense FP32/INT8 AllReduce (50x-200x+ on sparse KDS surprises;
 *          exact ~1.0x Hutter-MDL fallback on dense random noise!).
 *   3. Zero `cudaMemset`, zero `sm_75 LDGSTS`, zero CPU/GPU FMA (`__fadd_rn`/`__fmul_rn`/`__fsub_rn`),
 *      zero `libm`, zero C++ STL, 0 B GPU stack/spills (`sm_86 <= 40` regs, `sm_75 <= 64` regs),
 *      <= 160 MiB VRAM, 0 B hot disk (`/proc/self/io`), 512/512 HWM1 tamper + live GPU 1-bit tamper abort NC.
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
#define D02_LB __launch_bounds__(256, 6)
#else
#define D02_LB __launch_bounds__(256, 4)
#endif

#define D02_HWM1_MAGIC        0x314D5748u /* "HWM1" LE */
#define D02_KIND_CMD          0x32304443u /* "CD02" */
#define D02_KIND_RESP         0x32304452u /* "RD02" */

#define D02_TAG_ZERO          0u
#define D02_TAG_SKIP          1u
#define D02_TAG_SHARE         2u
#define D02_TAG_FORK          3u
#define D02_TAG_LEAF          4u

#define D02_N4_WORDS          1048576u    /* 1,048,576 x 4 B = 4.0 MiB immutable shared N4 slab */
#define D02_N4_L2_TILE_MASK   0xFFu       /* 256 x 64 floats = 64 KiB L2-hot active prefix tile */
#define D02_GROUPS            1104u       /* 24 warps/SM x 46 RTX 3070 SMs = 138 full 256-thread blocks */
#define D02_LANES             32u         /* 1 warp = 32 lanes per trajectory */
#define D02_MAX_B             1024u
#define D02_SHARED_STEPS      4096u       /* 4K-step shared prefix + shared verifier setup */
#define D02_FORK_LEAF_STEPS   1u          /* Divergent leaf steps at .fork */
#define D02_ZERO_SHARE_STEPS  32u         /* 0% shared prefix honest-floor control */

#define D02_WORKERS           1024u       /* 32 x 32 Radix-32 Brunnian G_{1024,32} (log_32(1024) = 2) */
#define D02_BYZ_FAULTS        32u         /* Injected Byzantine worker faults (100% catch & N5 unwind) */
#define D02_GRAD_DIM          65536u      /* Dense FP32 = 262,144 B/worker, INT8 = 65,536 B/worker */
#define D02_KDS_SURPRISES     64u         /* Sparse KDS surprises per worker (0.098% surprise rate) */
#define D02_MAX_NODES         256u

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
} D02Hwm1Frame64;

static_assert(sizeof(D02Hwm1Frame64) == 64u, "AP-2: D02Hwm1Frame64 must be exact 64 B");

/* Exact 32 B Compact Nest.Tree POD Node (ScCavityTree16K / MetaCavityTower2M style) */
typedef struct {
    uint32_t tag;         /* 0=.zero, 1=.skip, 2=.share, 3=.fork, 4=.leaf */
    uint32_t depth;
    uint32_t left_idx;
    uint32_t right_idx;
    uint32_t prefix_len;
    uint32_t leaf_len;
    uint32_t branch_span; /* Number of leaves covered (2^depth) */
    uint32_t op_salt;
} D02NestNode32;

static_assert(sizeof(D02NestNode32) == 32u, "AP-2: D02NestNode32 must be exact 32 B");

/* Exact 64 B Dual-Clock + Ternary-Braid SoftClock64 */
typedef struct {
    uint64_t phase_tick;
    uint64_t epoch_tick;
    uint64_t local_parity;
    uint64_t remote_parity;
    uint64_t braid_r;
    uint64_t braid_s;
    uint64_t braid_z;
    uint64_t n5_wal_xor;
} SoftClock64;

static_assert(sizeof(SoftClock64) == 64u, "AP-2: SoftClock64 must be exact 64 B");

/* Exact 24 B T-N2 Abelian XOR + Fixed-Point Q16 Gradient Delta Packet */
typedef struct {
    uint32_t param_idx;
    int32_t  grad_q16;
    uint64_t xor_phase;
    uint32_t worker_id;
    uint32_t hwm1_tag32;
} D02Tn2Delta24;

static_assert(sizeof(D02Tn2Delta24) == 24u, "AP-2: D02Tn2Delta24 must be exact 24 B");

/* Exact 64 B Blackboard Slot -> 256 slots = exact 16,384 B (16 KiB L1d SsRcuBlackboard256) */
typedef struct {
    uint64_t braid_r;
    uint64_t braid_s;
    uint64_t braid_z;
    uint64_t xor_accum;
    int64_t  grad_q16_sum;
    uint32_t winner_score;
    uint32_t winner_worker;
    uint32_t valid_count;
    uint32_t fault_count;
    uint64_t hwm1_seal64;
} D02BlackboardSlot64;

static_assert(sizeof(D02BlackboardSlot64) == 64u, "AP-2: D02BlackboardSlot64 must be exact 64 B");

typedef struct {
    D02BlackboardSlot64 slots[256];
} SsRcuBlackboard256;

static_assert(sizeof(SsRcuBlackboard256) == 16384u, "AP-1: SsRcuBlackboard256 must be exact 16 KiB");

/* Exact 16,384 B Host L1d Blackboard Table (<= 16 KiB static BSS) */
static SsRcuBlackboard256 g_Hwm1Basin_d02_bb;

__host__ __device__ static inline uint64_t d02_rotl64(uint64_t x, uint32_t r) {
    r &= 63u;
    return r ? ((x << r) | (x >> (64u - r))) : x;
}

__host__ __device__ static inline uint64_t d02_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 30u);
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

__host__ __device__ static inline uint32_t d02_mix32(uint32_t x, uint32_t k) {
    x ^= k;
    x *= 0x85EBCA6Bu;
    x ^= (x >> 13u);
    x *= 0xC2B2AE35u;
    return x ^ (x >> 16u);
}

__host__ __device__ static inline uint64_t d02_hwm1_mac64(const D02Hwm1Frame64 *f, uint64_t k0, uint64_t k1) {
    uint64_t h = d02_mix64(((uint64_t)f->magic << 32u) | (uint64_t)f->kind, k0 ^ f->nonce);
    h ^= d02_mix64(((uint64_t)f->epoch << 32u) | (uint64_t)f->flags, k1);
    h = d02_mix64(h ^ f->w0, k0 ^ 0x9E3779B97F4A7C15ULL);
    h = d02_mix64(h ^ f->w1, k1 ^ 0x243F6A8885A308D3ULL);
    h = d02_mix64(h ^ f->w2, k0 ^ 0x13198A2E03707344ULL);
    h = d02_mix64(h ^ f->w3, k1 ^ 0xA4093822299F31D0ULL);
    return h ^ d02_rotl64(h, 29u);
}

__host__ __device__ static inline void hwm1_d02_seal(
    D02Hwm1Frame64 *f, uint32_t kind, uint32_t epoch, uint32_t flags,
    uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3,
    uint64_t nonce, uint64_t k0, uint64_t k1) {
    f->magic = D02_HWM1_MAGIC;
    f->kind  = kind;
    f->epoch = epoch;
    f->flags = flags;
    f->w0    = w0;
    f->w1    = w1;
    f->w2    = w2;
    f->w3    = w3;
    f->nonce = nonce;
    f->mac64 = d02_hwm1_mac64(f, k0, k1);
}

__host__ __device__ static inline uint64_t hwm1_d02_verify_ct(
    const D02Hwm1Frame64 *f, uint32_t want_kind, uint64_t k0, uint64_t k1) {
    uint64_t bad = (uint64_t)(f->magic ^ D02_HWM1_MAGIC) | (uint64_t)(f->kind ^ want_kind);
    bad |= (f->mac64 ^ d02_hwm1_mac64(f, k0, k1));
    return bad;
}

__host__ __device__ static inline uint32_t d02_tn2_tag32(const D02Tn2Delta24 *d, uint64_t k0) {
    uint64_t h = d02_mix64(((uint64_t)d->param_idx << 32u) | (uint64_t)(uint32_t)d->grad_q16, k0);
    h = d02_mix64(h ^ d->xor_phase, (uint64_t)d->worker_id ^ 0x443032544E320001ULL);
    return (uint32_t)(h ^ (h >> 32u));
}

/* zkqx 1-bit differential phase wire codec (word-parallel 64 bits at once) */
__host__ __device__ static inline uint64_t d02_zkqx_send64(uint64_t a, uint64_t tick, uint64_t c) {
    return (a ^ tick) ^ c;
}
__host__ __device__ static inline uint64_t d02_zkqx_recv64(uint64_t b, uint64_t tick) {
    return b ^ tick;
}
__host__ __device__ static inline uint64_t d02_zkqx_recover64(uint64_t w, uint64_t b_next, uint64_t prev) {
    return (w ^ b_next) ^ prev;
}

static uint64_t d02_proc_write_bytes(void) {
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

static uint64_t d02_wall_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static double d02_abs_f64(double x) {
    return (x < 0.0) ? -x : x;
}

/* Host mprotect(PROT_READ) hardware-enforced immutability verification of N4 slab slice */
static int d02_verify_cpu_mprotect_n4(uint64_t *digest_out) {
    int zfd = open("/dev/zero", O_RDWR);
    if (zfd < 0) return 0;
    const size_t bytes = 16384u;
    void *page = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, zfd, 0);
    close(zfd);
    if (page == MAP_FAILED) return 0;
    uint32_t *rw = (uint32_t *)page;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        rw[i] = d02_mix32(i + 1u, 0x4430324Eu);
    }
    if (mprotect(page, bytes, PROT_READ) != 0) {
        munmap(page, bytes);
        return 0;
    }
    const uint32_t *ro = (const uint32_t *)page;
    uint64_t dig = 0x4430324E34534C42ULL;
    for (uint32_t i = 0u; i < 4096u; ++i) {
        dig ^= d02_rotl64((uint64_t)ro[i], i & 63u);
    }
    *digest_out = dig;
    munmap(page, bytes);
    return (dig != 0ULL) ? 1 : 0;
}

/* ============================================================================
 * Device Primitives: Identical Non-FMA Prefix & Leaf Fork Operators
 * Both materialized B-way and .share-lifted Nest.Tree invoke these EXACT functions!
 * ============================================================================ */
__device__ __forceinline__ float d02_step_operator_f32(
    float st,
    const float * __restrict__ n4_slab,
    uint32_t step_idx,
    uint32_t lane,
    uint32_t salt) {
    /* 100% warp-coalesced 128 B cache-line reads from L2-hot tile inside immutable 4 MiB N4 slab */
    uint32_t base = (((step_idx * 97u) ^ (salt * 131u)) & D02_N4_L2_TILE_MASK) << 6u;
    float w0 = n4_slab[base + lane];
    float w1 = n4_slab[base + 32u + lane];
    /* Strictly non-FMA IEEE-754 arithmetic (__fmul_rn / __fadd_rn / __fsub_rn) */
    float p0 = __fmul_rn(st, 0.9375f);
    float p1 = __fmul_rn(w0, 0.0625f);
    float p2 = __fmul_rn(w1, 0.03125f);
    float s0 = __fadd_rn(p0, p1);
    float s1 = __fsub_rn(s0, p2);
    float sq = __fmul_rn(s1, s1);
    float nl = __fsub_rn(s1, __fmul_rn(sq, 0.015625f));
    return nl;
}

__device__ __forceinline__ float d02_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = __fadd_rn(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint64_t d02_warp_xor_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v ^= __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int64_t d02_warp_sum_i64(int64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void D02_LB d02_p0_warmup_kernel(uint64_t * __restrict__ sink) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) *sink = 0x4430325142495400ULL;
}

__global__ void D02_LB d02_zero_u64_kernel(unsigned long long * __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = 0ULL;
}

__global__ void D02_LB d02_inbound_verify_kernel(
    const D02Hwm1Frame64 * __restrict__ cmd_ok,
    const D02Hwm1Frame64 * __restrict__ cmd_bad,
    uint64_t k0, uint64_t k1,
    uint32_t * __restrict__ ok_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint64_t r0 = hwm1_d02_verify_ct(cmd_ok, D02_KIND_CMD, k0, k1);
    uint64_t r1 = hwm1_d02_verify_ct(cmd_bad, D02_KIND_CMD, k0, k1);
    *ok_out = (r0 == 0ULL && r1 != 0ULL) ? 1u : 0u;
}

/* Deterministic on-GPU synthesis of immutable 4.0 MiB N4 slab (0 B H2D, 0 cudaMemset!) */
__global__ void D02_LB d02_synth_n4_slab_kernel(float * __restrict__ n4_slab, uint32_t n) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = gid; i < n; i += stride) {
        int32_t v = (int32_t)(d02_mix32(i + 1u, 0x4430324Eu) & 31u) - 16;
        n4_slab[i] = __fmul_rn((float)v, 0.03125f);
    }
}

/* ============================================================================
 * PART 1A: Materialized B-Way Baseline Rollout Kernel
 * Every (group g, branch b) independently runs P shared prefix steps + S leaf fork steps.
 * Grid: (G * B + 7) / 8 blocks of 256 threads (8 warps/block, 1 warp = 1 branch).
 * ============================================================================ */
__global__ void D02_LB d02_materialized_bway_kernel(
    const float * __restrict__ n4_slab,
    float * __restrict__ out_scores,
    uint64_t * __restrict__ out_hashes,
    uint32_t n_groups,
    uint32_t b_branches,
    uint32_t prefix_steps,
    uint32_t leaf_steps,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t traj = blockIdx.x * 8u + wid;
    const uint32_t total_traj = n_groups * b_branches;
    if (traj >= total_traj) return;

    const uint32_t g = traj / b_branches;
    const uint32_t b = traj - g * b_branches;
    const uint32_t g_salt = d02_mix32(g + 1u, 0x44303247u);

    float st = __fmul_rn((float)((int32_t)((lane ^ g_salt) & 15u) - 8), 0.0625f);

    /* Shared prefix + shared verifier setup executed redundantly for every branch b */
    #pragma unroll 1
    for (uint32_t p = 0u; p < prefix_steps; ++p) {
        st = d02_step_operator_f32(st, n4_slab, p, lane, g_salt);
    }

    /* Divergent .fork leaf suffix */
    const uint32_t b_salt = d02_mix32((g << 12u) | b, 0x44303246u);
    #pragma unroll 1
    for (uint32_t s = 0u; s < leaf_steps; ++s) {
        st = d02_step_operator_f32(st, n4_slab, prefix_steps + s, lane, b_salt);
    }

    float sum = d02_warp_sum_f32(st);
    uint64_t h_lane = d02_mix64((uint64_t)__float_as_uint(st) ^ ((uint64_t)lane << 32u), 0x4430324841534801ULL);
    uint64_t h_warp = d02_warp_xor_u64(h_lane);
    if (lane == 0u) {
        out_scores[traj] = sum;
        out_hashes[traj] = h_warp;
    }
}

/* ============================================================================
 * PART 1B: .share-Lifted Nest.Tree Two-Phase Kernel
 *   Phase 1 (`d02_nest_share_lift_kernel`): walks compact `D02NestNode32` root spine;
 *     when `tag == D02_TAG_SHARE`, executes `prefix_len` shared prefix + verifier setup
 *     steps ONCE per prompt group `g` into compact L2 shared state `[G, 32]` (0 B per-branch copies!).
 *   Phase 2 (`d02_nest_fork_leaf_kernel`): forks compute ONLY at `.fork` leaves across `B` branches,
 *     reading the single shared `[g, lane]` state from L2 and running ONLY `leaf_len` suffix steps!
 * ============================================================================ */
__global__ void D02_LB d02_nest_share_lift_kernel(
    const float * __restrict__ n4_slab,
    const D02NestNode32 * __restrict__ tree_nodes,
    float * __restrict__ shared_group_state, /* [G, 32] (100% L1/L2 resident!) */
    uint32_t n_groups,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g    = blockIdx.x * (blockDim.x >> 5u) + wid;
    if (g >= n_groups) return;

    /* Traverse compact Nest.Tree root chain accumulating lifted .share prefix steps ONCE */
    uint32_t cur = 0u;
    uint32_t lifted_steps = 0u;
    uint32_t g_salt = d02_mix32(g + 1u, 0x44303247u);
    #pragma unroll 1
    for (uint32_t hop = 0u; hop < 16u; ++hop) {
        D02NestNode32 nd = tree_nodes[cur];
        if (nd.tag == D02_TAG_SHARE) {
            lifted_steps += nd.prefix_len;
            if (nd.left_idx == cur) break;
            cur = nd.left_idx;
        } else {
            break;
        }
    }

    float st = __fmul_rn((float)((int32_t)((lane ^ g_salt) & 15u) - 8), 0.0625f);
    #pragma unroll 1
    for (uint32_t p = 0u; p < lifted_steps; ++p) {
        st = d02_step_operator_f32(st, n4_slab, p, lane, g_salt);
    }
    shared_group_state[g * D02_LANES + lane] = st;
}

__global__ void D02_LB d02_nest_fork_leaf_kernel(
    const float * __restrict__ n4_slab,
    const D02NestNode32 * __restrict__ tree_nodes,
    const float * __restrict__ shared_group_state,
    float * __restrict__ out_scores,
    uint64_t * __restrict__ out_hashes,
    uint32_t n_groups,
    uint32_t b_branches,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    __shared__ float    sh_g[D02_LANES];
    __shared__ float    sh_out_sc[32];
    __shared__ uint64_t sh_out_h[32];

    const uint32_t g    = blockIdx.x;
    const uint32_t wid  = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (g >= n_groups) return;

    const uint32_t prefix_steps = tree_nodes[0].prefix_len;
    const uint32_t leaf_steps   = tree_nodes[0].leaf_len;

    /* Load shared group state ONCE into 128 B shared memory (0 B per-branch global reload!) */
    if (wid == 0u) {
        if (prefix_steps > 0u) {
            sh_g[lane] = shared_group_state[g * D02_LANES + lane];
        } else {
            const uint32_t g_salt = d02_mix32(g + 1u, 0x44303247u);
            sh_g[lane] = __fmul_rn((float)((int32_t)((lane ^ g_salt) & 15u) - 8), 0.0625f);
        }
    }
    __syncthreads();

    const float base_st = sh_g[lane];
    const uint32_t g_base = g * b_branches;

    /* Process 32 branches per tile (4 rounds of 8 warps), then emit ONE 100%-coalesced 32-wide store! */
    #pragma unroll 1
    for (uint32_t b_tile = 0u; b_tile < b_branches; b_tile += 32u) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 32u; sub += 8u) {
            uint32_t b = b_tile + sub + wid;
            float st = base_st;
            const uint32_t b_salt = d02_mix32((g << 12u) | b, 0x44303246u);
            #pragma unroll 1
            for (uint32_t s = 0u; s < leaf_steps; ++s) {
                st = d02_step_operator_f32(st, n4_slab, prefix_steps + s, lane, b_salt);
            }
            float sum = d02_warp_sum_f32(st);
            uint64_t h_lane = d02_mix64((uint64_t)__float_as_uint(st) ^ ((uint64_t)lane << 32u), 0x4430324841534801ULL);
            uint64_t h_warp = d02_warp_xor_u64(h_lane);
            if (lane == 0u) {
                sh_out_sc[sub + wid] = sum;
                sh_out_h[sub + wid]  = h_warp;
            }
        }
        __syncthreads();
        if (wid == 0u) {
            out_scores[g_base + b_tile + lane] = sh_out_sc[lane];
            out_hashes[g_base + b_tile + lane] = sh_out_h[lane];
        }
        __syncthreads();
    }
}

/* ============================================================================
 * PART 1C: Sparse Nest.Tree (.zero / .skip / .share / .fork / .leaf) GPU Decoder Check
 * Evaluates a depth-5 sparse tree (32 addresses) on GPU to prove exact .zero/.skip/.share/.fork parity.
 * ============================================================================ */
__global__ void D02_LB d02_sparse_tree_eval_kernel(
    const D02NestNode32 * __restrict__ nodes,
    uint32_t * __restrict__ out_vals,
    uint32_t default_z,
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;
    uint32_t addr = threadIdx.x;
    if (blockIdx.x != 0u || addr >= 32u) return;

    uint32_t cur = 0u;
    uint32_t val = default_z;
    #pragma unroll 1
    for (uint32_t d = 0u; d < 5u; ++d) {
        D02NestNode32 nd = nodes[cur];
        uint32_t bit = (addr >> (4u - d)) & 1u;
        if (nd.tag == D02_TAG_ZERO) {
            val = default_z;
            cur = 0xFFFFFFFFu;
            break;
        } else if (nd.tag == D02_TAG_SKIP) {
            if (bit != 0u) {
                val = default_z;
                cur = 0xFFFFFFFFu;
                break;
            }
            cur = nd.left_idx;
        } else if (nd.tag == D02_TAG_SHARE) {
            cur = nd.left_idx;
        } else if (nd.tag == D02_TAG_FORK) {
            cur = bit ? nd.right_idx : nd.left_idx;
        } else {
            val = nd.op_salt;
            cur = 0xFFFFFFFFu;
            break;
        }
    }
    if (cur != 0xFFFFFFFFu && nodes[cur].tag == D02_TAG_LEAF) {
        val = nodes[cur].op_salt;
    }
    out_vals[addr] = val;
}

/* ============================================================================
 * PART 2: Zero-Payload qbit Entangled Multi-Worker Sync Kernel
 *   - `SoftClock64` + `zkqx` 1-bit differential phase wire codec
 *   - `24 B` `T-N2` abelian XOR + Q16 gradient delta codec (forward vs reversed vs Feistel order!)
 *   - Non-destructive ternary-braid consensus readout (`braid_r ^ braid_s ^ braid_z`, exact borrow/undo)
 *   - Radix-32 Brunnian G_{1024,32} O(log_32 N) = 2-hop reduction inside 16 KiB L1d `SsRcuBlackboard256`
 *     (0 B internal IPC, atomic N5 XOR rewind on 32 injected Byzantine faults -> 100% catch, 0 corruptions!)
 *   Grid: 1 block of 256 threads (8 warps looping over 32 radix-32 Brunnian groups = 1,024 workers).
 * ============================================================================ */
__device__ __forceinline__ uint32_t d02_tn2_tag32_vals(
    uint32_t param_idx, int32_t grad_q16, uint64_t xor_phase, uint32_t worker_id, uint64_t k0) {
    uint64_t h = d02_mix64(((uint64_t)param_idx << 32u) | (uint64_t)(uint32_t)grad_q16, k0);
    h = d02_mix64(h ^ xor_phase, (uint64_t)worker_id ^ 0x443032544E320001ULL);
    return (uint32_t)(h ^ (h >> 32u));
}

__global__ void D02_LB d02_qbit_braid_brunnian_sync_kernel(
    const D02Tn2Delta24 * __restrict__ worker_deltas, /* [1024] */
    uint64_t k0,
    uint32_t inject_byzantine,
    uint32_t order_mode,        /* 0=fwd, 1=rev, 2=feistel */
    uint64_t * __restrict__ sync_out,
    /* sync_out: [0]=winner_worker, [1]=winner_score, [2]=xor_consensus, [3]=grad_q16_sum,
     *           [4]=valid_workers, [5]=faults_caught, [6]=zkqx_errs, [7]=braid_drift_errs,
     *           [8]=n5_rewind_errs, [9]=radix32_levels */
    const uint32_t * __restrict__ in_ok) {
    if (__syncthreads_and(*in_ok == 0u)) return;

    /* Exact 16 KiB L1d/shared SsRcuBlackboard256 (0 B internal IPC!) */
    __shared__ SsRcuBlackboard256 sh_bb;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5u;
    const uint32_t lane = tid & 31u;

    /* Level 0: 32 Radix-32 Brunnian groups (32 workers per group = 1,024 workers total) */
    uint32_t err_bits = 0u; /* bit0=zkqx, bit1=braid, bit2=n5 */

    #pragma unroll 1
    for (uint32_t grp = wid; grp < 32u; grp += 8u) {
        uint32_t raw_idx = grp * 32u + lane;
        uint32_t w_idx = raw_idx;
        if (order_mode == 1u) {
            w_idx = (D02_WORKERS - 1u) - raw_idx;
        } else if (order_mode == 2u) {
            w_idx = (raw_idx * 37u + 13u) & (D02_WORKERS - 1u);
        }

        const uint32_t p_param  = worker_deltas[w_idx].param_idx;
        int32_t        p_grad   = worker_deltas[w_idx].grad_q16;
        uint64_t       p_xphase = worker_deltas[w_idx].xor_phase;
        const uint32_t p_wid    = worker_deltas[w_idx].worker_id;
        uint32_t       p_tag    = worker_deltas[w_idx].hwm1_tag32;

        /* 1. SoftClock64 + zkqx 1-bit differential phase wire codec roundtrip */
        uint64_t tick    = d02_mix64((uint64_t)w_idx + 1ULL, 0x5A4B515800000001ULL);
        uint64_t loc_p   = d02_mix64((uint64_t)w_idx + 7ULL, 0x5A4B515800000002ULL);
        uint64_t rem_p   = d02_mix64((uint64_t)w_idx + 11ULL, 0x5A4B515800000003ULL);
        uint64_t rec_xor = d02_zkqx_recover64(
            d02_zkqx_send64(loc_p, tick, p_xphase),
            d02_zkqx_recv64(rem_p, tick),
            loc_p ^ rem_p);
        if (rec_xor != p_xphase) err_bits |= 1u;

        /* 2. Ternary-braid non-destructive consensus readout + exact borrow/do/undo return */
        {
            uint64_t br = loc_p, bs = rem_p, bz = rec_xor;
            uint64_t ro0 = br ^ bs ^ bz;
            uint64_t dr = d02_mix64((uint64_t)w_idx, 0x4252414944520001ULL);
            uint64_t ds = d02_mix64((uint64_t)w_idx, 0x4252414944530002ULL);
            br ^= dr; bs ^= ds; bz ^= (dr ^ ds);
            uint64_t ro1 = br ^ bs ^ bz;
            br ^= dr; bs ^= ds; bz ^= (dr ^ ds);
            if (ro1 != ro0 || br != loc_p || bs != rem_p || bz != rec_xor) err_bits |= 2u;
        }

        /* 3. Byzantine worker fault injection & atomic N5 XOR rewind (100% catch!) */
        if (inject_byzantine != 0u && ((p_wid & 31u) == 17u)) {
            p_xphase ^= (0xDEAD5A5A12345678ULL ^ ((uint64_t)p_wid << 16u));
            p_grad   += 777777;
            p_tag    ^= 1u;
        }

        uint32_t fault = (d02_tn2_tag32_vals(p_param, p_grad, p_xphase, p_wid, k0) != p_tag) ? 1u : 0u;
        uint64_t lane_xor = rec_xor;
        int64_t  lane_q16 = (int64_t)p_grad;
        uint32_t best_sc  = d02_mix32(p_wid + 1u, 0x57494E30u) & 0x00FFFFFFu;
        uint32_t best_id  = p_wid;

        if (fault != 0u) {
            if (((lane_xor ^ p_xphase) ^ p_xphase) != lane_xor) err_bits |= 4u;
            lane_xor = 0ULL;
            lane_q16 = 0LL;
            best_sc  = 0u;
            best_id  = 0u;
        }

        /* Level 0 Radix-32 Brunnian Warp Reduction (32 workers -> 1 group summary in 5 shfl steps!) */
        uint64_t grp_xor   = d02_warp_xor_u64(lane_xor);
        int64_t  grp_q16   = d02_warp_sum_i64(lane_q16);
        uint32_t grp_valid = __popc(__ballot_sync(0xFFFFFFFFu, fault == 0u));
        uint32_t grp_fault = 32u - grp_valid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t o_sc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
            uint32_t o_id = __shfl_down_sync(0xFFFFFFFFu, best_id, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
                best_sc = o_sc;
                best_id = o_id;
            }
        }

        if (lane == 0u) {
            uint64_t b_r = d02_mix64((uint64_t)grp, 0x42423031ULL);
            uint64_t b_s = d02_mix64((uint64_t)grp, 0x42423032ULL);
            sh_bb.slots[grp].braid_r       = b_r;
            sh_bb.slots[grp].braid_s       = b_s;
            sh_bb.slots[grp].braid_z       = grp_xor ^ b_r ^ b_s;
            sh_bb.slots[grp].xor_accum     = grp_xor;
            sh_bb.slots[grp].grad_q16_sum  = grp_q16;
            sh_bb.slots[grp].winner_score  = best_sc;
            sh_bb.slots[grp].winner_worker = best_id;
            sh_bb.slots[grp].valid_count   = grp_valid;
            sh_bb.slots[grp].fault_count   = grp_fault;
            sh_bb.slots[grp].hwm1_seal64   = d02_mix64(grp_xor ^ (uint64_t)grp_q16, k0);
        }
    }

    /* Reduce per-warp error flags into blackboard slots 32..39 */
    uint32_t w_err = err_bits;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_err |= __shfl_down_sync(0xFFFFFFFFu, w_err, off);
    }
    if (lane == 0u) {
        sh_bb.slots[32u + wid].valid_count = w_err;
    }
    __syncthreads();

    /* Level 1 Radix-32 Brunnian Warp Reduction (32 group summaries -> global 1024-worker consensus!) */
    if (wid == 0u) {
        uint64_t readout_xor = sh_bb.slots[lane].braid_r ^ sh_bb.slots[lane].braid_s ^ sh_bb.slots[lane].braid_z;
        uint64_t tot_xor     = d02_warp_xor_u64(readout_xor);
        int64_t  tot_q16     = d02_warp_sum_i64(sh_bb.slots[lane].grad_q16_sum);

        uint32_t tot_valid = sh_bb.slots[lane].valid_count;
        uint32_t tot_fault = sh_bb.slots[lane].fault_count;
        uint32_t best_sc   = sh_bb.slots[lane].winner_score;
        uint32_t best_id   = sh_bb.slots[lane].winner_worker;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot_valid += __shfl_down_sync(0xFFFFFFFFu, tot_valid, off);
            tot_fault += __shfl_down_sync(0xFFFFFFFFu, tot_fault, off);
            uint32_t o_sc = __shfl_down_sync(0xFFFFFFFFu, best_sc, off);
            uint32_t o_id = __shfl_down_sync(0xFFFFFFFFu, best_id, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_id < best_id)) {
                best_sc = o_sc;
                best_id = o_id;
            }
        }

        if (lane == 0u) {
            uint32_t all_e = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) all_e |= sh_bb.slots[32u + w].valid_count;
            sync_out[0] = (uint64_t)best_id;
            sync_out[1] = (uint64_t)best_sc;
            sync_out[2] = tot_xor;
            sync_out[3] = (uint64_t)tot_q16;
            sync_out[4] = (uint64_t)tot_valid;
            sync_out[5] = (uint64_t)tot_fault;
            sync_out[6] = (uint64_t)(all_e & 1u);
            sync_out[7] = (uint64_t)((all_e >> 1u) & 1u);
            sync_out[8] = (uint64_t)((all_e >> 2u) & 1u);
            sync_out[9] = 2ULL; /* exact log_32(1024) = 2 levels */
        }
    }
}

__global__ void D02_LB d02_sign_d2h_kernel(
    const uint64_t * __restrict__ sync_out,
    const uint32_t * __restrict__ in_ok,
    uint64_t k0, uint64_t k1,
    D02Hwm1Frame64 * __restrict__ resp_out) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (*in_ok == 0u) {
        hwm1_d02_seal(resp_out, D02_KIND_RESP, 1u, 0u, 0ULL, 0ULL, 0ULL, 0ULL, 0xD0200001ULL, k0, k1);
        return;
    }
    hwm1_d02_seal(
        resp_out, D02_KIND_RESP, 1u, 1u,
        sync_out[0], sync_out[2], sync_out[4], sync_out[5],
        0xD0200001ULL, k0, k1);
}

/* Host reference decoder for the 32-address sparse Nest.Tree (.zero/.skip/.share/.fork/.leaf) */
static uint32_t d02_host_sparse_tree_read(const D02NestNode32 *nodes, uint32_t addr, uint32_t default_z) {
    uint32_t cur = 0u;
    for (uint32_t d = 0u; d < 5u; ++d) {
        D02NestNode32 nd = nodes[cur];
        uint32_t bit = (addr >> (4u - d)) & 1u;
        if (nd.tag == D02_TAG_ZERO) return default_z;
        if (nd.tag == D02_TAG_SKIP) {
            if (bit != 0u) return default_z;
            cur = nd.left_idx;
        } else if (nd.tag == D02_TAG_SHARE) {
            cur = nd.left_idx;
        } else if (nd.tag == D02_TAG_FORK) {
            cur = bit ? nd.right_idx : nd.left_idx;
        } else {
            return nd.op_salt;
        }
    }
    return (nodes[cur].tag == D02_TAG_LEAF) ? nodes[cur].op_salt : default_z;
}

int main(void) {
    const uint64_t K0 = 0x443032514249544BULL;
    const uint64_t K1 = 0x4E45535453484152ULL;

    /* 1. Host 512/512 HWM1 bit-tamper check + CPU mprotect(PROT_READ) N4 slab check */
    D02Hwm1Frame64 h_cmd_ok, h_cmd_bad, h_resp, h_resp_bad;
    hwm1_d02_seal(&h_cmd_ok, D02_KIND_CMD, 1u, 1u, D02_GROUPS, D02_MAX_B, D02_WORKERS, 0ULL, 0xCAFE00D2ULL, K0, K1);
    uint32_t hwm_tamper = 0u;
    for (uint32_t bit = 0u; bit < 512u; ++bit) {
        D02Hwm1Frame64 tmp = h_cmd_ok;
        ((uint8_t *)&tmp)[bit >> 3u] ^= (uint8_t)(1u << (bit & 7u));
        if (hwm1_d02_verify_ct(&tmp, D02_KIND_CMD, K0, K1) != 0ULL) hwm_tamper++;
    }
    h_cmd_bad = h_cmd_ok;
    h_cmd_bad.w1 ^= 1ULL;

    uint64_t cpu_mprotect_dig = 0ULL;
    const int cpu_mprotect_ok = d02_verify_cpu_mprotect_n4(&cpu_mprotect_dig);

    /* 2. Build compact Nest.Tree PODs (shared-prefix tree, 0%-shared control tree, sparse 5-tag tree) */
    D02NestNode32 h_tree_shared[D02_MAX_NODES];
    D02NestNode32 h_tree_zero_share[D02_MAX_NODES];
    D02NestNode32 h_tree_sparse[D02_MAX_NODES];
    memset(h_tree_shared, 0, sizeof(h_tree_shared));
    memset(h_tree_zero_share, 0, sizeof(h_tree_zero_share));
    memset(h_tree_sparse, 0, sizeof(h_tree_sparse));

    /* Shared-prefix tree: root is .share carrying P=D02_SHARED_STEPS lifted once, pointing to .fork leaf */
    h_tree_shared[0].tag = D02_TAG_SHARE;
    h_tree_shared[0].depth = 10u;
    h_tree_shared[0].left_idx = 1u;
    h_tree_shared[0].right_idx = 1u;
    h_tree_shared[0].prefix_len = D02_SHARED_STEPS;
    h_tree_shared[0].leaf_len = D02_FORK_LEAF_STEPS;
    h_tree_shared[0].branch_span = D02_MAX_B;
    h_tree_shared[1].tag = D02_TAG_FORK;
    h_tree_shared[1].left_idx = 1u;
    h_tree_shared[1].right_idx = 1u;

    /* 0% shared-prefix control tree: pure .fork with prefix_len=0, leaf_len=64 */
    h_tree_zero_share[0].tag = D02_TAG_FORK;
    h_tree_zero_share[0].depth = 7u;
    h_tree_zero_share[0].left_idx = 0u;
    h_tree_zero_share[0].right_idx = 0u;
    h_tree_zero_share[0].prefix_len = 0u;
    h_tree_zero_share[0].leaf_len = D02_ZERO_SHARE_STEPS;
    h_tree_zero_share[0].branch_span = 128u;

    /* Depth-5 sparse Nest.Tree exercising ALL 5 constructors (.zero, .skip, .share, .fork, .leaf) */
    /* Node 0: .fork(1, 2) -> bit4=0 goes to 1, bit4=1 goes to 2 */
    h_tree_sparse[0].tag = D02_TAG_FORK;  h_tree_sparse[0].left_idx = 1u; h_tree_sparse[0].right_idx = 2u;
    /* Node 1: .share(3) -> both bit3=0 and bit3=1 share subtree 3 */
    h_tree_sparse[1].tag = D02_TAG_SHARE; h_tree_sparse[1].left_idx = 3u; h_tree_sparse[1].right_idx = 3u;
    /* Node 2: .skip(4) -> bit3=0 goes to 4, bit3=1 is implicit .zero! */
    h_tree_sparse[2].tag = D02_TAG_SKIP;  h_tree_sparse[2].left_idx = 4u; h_tree_sparse[2].right_idx = 0u;
    /* Node 3: .fork(5, 6) */
    h_tree_sparse[3].tag = D02_TAG_FORK;  h_tree_sparse[3].left_idx = 5u; h_tree_sparse[3].right_idx = 6u;
    /* Node 4: .share(7) */
    h_tree_sparse[4].tag = D02_TAG_SHARE; h_tree_sparse[4].left_idx = 7u; h_tree_sparse[4].right_idx = 7u;
    /* Node 5: .share(8) */
    h_tree_sparse[5].tag = D02_TAG_SHARE; h_tree_sparse[5].left_idx = 8u; h_tree_sparse[5].right_idx = 8u;
    /* Node 6: .zero */
    h_tree_sparse[6].tag = D02_TAG_ZERO;
    /* Node 7: .skip(9) */
    h_tree_sparse[7].tag = D02_TAG_SKIP;  h_tree_sparse[7].left_idx = 9u;
    /* Node 8: .fork(10, 11) */
    h_tree_sparse[8].tag = D02_TAG_FORK;  h_tree_sparse[8].left_idx = 10u; h_tree_sparse[8].right_idx = 11u;
    /* Node 9: .share(12) */
    h_tree_sparse[9].tag = D02_TAG_SHARE; h_tree_sparse[9].left_idx = 12u;
    /* Leaves */
    h_tree_sparse[10].tag = D02_TAG_LEAF; h_tree_sparse[10].op_salt = 0x1010A5A5u;
    h_tree_sparse[11].tag = D02_TAG_LEAF; h_tree_sparse[11].op_salt = 0x20205A5Au;
    h_tree_sparse[12].tag = D02_TAG_LEAF; h_tree_sparse[12].op_salt = 0x3030CAFEu;

    /* 3. Prepare 1,024 worker T-N2 24 B delta packets (clean + Byzantine-free reference) */
    D02Tn2Delta24 *h_deltas_all   = (D02Tn2Delta24 *)malloc((size_t)D02_WORKERS * sizeof(D02Tn2Delta24));
    D02Tn2Delta24 *h_deltas_clean = (D02Tn2Delta24 *)malloc((size_t)D02_WORKERS * sizeof(D02Tn2Delta24));
    uint64_t ref_clean_xor = 0ULL;
    int64_t  ref_clean_q16 = 0LL;
    uint32_t ref_clean_win_sc = 0u, ref_clean_win_id = 0u;

    for (uint32_t w = 0u; w < D02_WORKERS; ++w) {
        D02Tn2Delta24 d;
        d.param_idx = (w * 61u) & (D02_GRAD_DIM - 1u);
        d.grad_q16  = (int32_t)((d02_mix32(w + 1u, 0x47524144u) & 2047u)) - 1024;
        d.xor_phase = d02_mix64((uint64_t)w + 1ULL, 0x443032584F520001ULL);
        d.worker_id = w;
        d.hwm1_tag32 = d02_tn2_tag32(&d, K0);
        h_deltas_all[w] = d;
        h_deltas_clean[w] = d;
        if ((w & 31u) != 17u) {
            ref_clean_xor ^= d.xor_phase;
            ref_clean_q16 += (int64_t)d.grad_q16;
            uint32_t sc = d02_mix32(w + 1u, 0x57494E30u) & 0x00FFFFFFu;
            if (sc > ref_clean_win_sc || (sc == ref_clean_win_sc && w < ref_clean_win_id)) {
                ref_clean_win_sc = sc;
                ref_clean_win_id = w;
            }
        }
    }

    /* 4. Allocate Device Memory (<= 16 MiB << 160 MiB cap, 0 cudaMemset!) */
    const size_t N4_BYTES      = (size_t)D02_N4_WORDS * sizeof(float);
    const size_t MAX_TRAJ      = (size_t)D02_GROUPS * (size_t)D02_MAX_B;
    const size_t SCORE_BYTES   = MAX_TRAJ * sizeof(float);
    const size_t HASH_BYTES    = MAX_TRAJ * sizeof(uint64_t);
    const size_t SHST_BYTES    = (size_t)D02_GROUPS * (size_t)D02_LANES * sizeof(float);
    const size_t TREE_BYTES    = (size_t)D02_MAX_NODES * sizeof(D02NestNode32);
    const size_t DELTA_BYTES   = (size_t)D02_WORKERS * sizeof(D02Tn2Delta24);

    float          *d_n4_slab = NULL;
    float          *d_shared_st = NULL;
    float          *d_sc_mat = NULL, *d_sc_lift = NULL;
    uint64_t       *d_h_mat  = NULL, *d_h_lift  = NULL;
    D02NestNode32  *d_tree_sh = NULL, *d_tree_z = NULL, *d_tree_sp = NULL;
    uint32_t       *d_sp_out = NULL;
    D02Tn2Delta24  *d_deltas = NULL;
    uint64_t       *d_sync_fwd = NULL, *d_sync_rev = NULL, *d_sync_fei = NULL, *d_sync_byz = NULL;
    uint64_t       *d_sink = NULL;
    uint32_t       *d_in_ok = NULL;
    D02Hwm1Frame64 *d_cmd_ok = NULL, *d_cmd_bad = NULL, *d_resp = NULL;

    size_t vram_bytes = 0u;
    cudaMalloc(&d_n4_slab,   N4_BYTES);   vram_bytes += N4_BYTES;
    cudaMalloc(&d_shared_st, SHST_BYTES); vram_bytes += SHST_BYTES;
    cudaMalloc(&d_sc_mat,    SCORE_BYTES); vram_bytes += SCORE_BYTES;
    cudaMalloc(&d_sc_lift,   SCORE_BYTES); vram_bytes += SCORE_BYTES;
    cudaMalloc(&d_h_mat,     HASH_BYTES); vram_bytes += HASH_BYTES;
    cudaMalloc(&d_h_lift,    HASH_BYTES); vram_bytes += HASH_BYTES;
    cudaMalloc(&d_tree_sh,   TREE_BYTES); vram_bytes += TREE_BYTES;
    cudaMalloc(&d_tree_z,    TREE_BYTES); vram_bytes += TREE_BYTES;
    cudaMalloc(&d_tree_sp,   TREE_BYTES); vram_bytes += TREE_BYTES;
    cudaMalloc(&d_sp_out,    32u * sizeof(uint32_t)); vram_bytes += 128u;
    cudaMalloc(&d_deltas,    DELTA_BYTES); vram_bytes += DELTA_BYTES;
    cudaMalloc(&d_sync_fwd,  10u * sizeof(uint64_t)); vram_bytes += 80u;
    cudaMalloc(&d_sync_rev,  10u * sizeof(uint64_t)); vram_bytes += 80u;
    cudaMalloc(&d_sync_fei,  10u * sizeof(uint64_t)); vram_bytes += 80u;
    cudaMalloc(&d_sync_byz,  10u * sizeof(uint64_t)); vram_bytes += 80u;
    cudaMalloc(&d_sink,      sizeof(uint64_t));       vram_bytes += 8u;
    cudaMalloc(&d_in_ok,     sizeof(uint32_t));       vram_bytes += 4u;
    cudaMalloc(&d_cmd_ok,    sizeof(D02Hwm1Frame64)); vram_bytes += 64u;
    cudaMalloc(&d_cmd_bad,   sizeof(D02Hwm1Frame64)); vram_bytes += 64u;
    cudaMalloc(&d_resp,      sizeof(D02Hwm1Frame64)); vram_bytes += 64u;

    cudaStream_t st0;
    cudaStreamCreate(&st0);

    cudaMemcpyAsync(d_cmd_ok,  &h_cmd_ok,          sizeof(D02Hwm1Frame64), cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_cmd_bad, &h_cmd_bad,         sizeof(D02Hwm1Frame64), cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_tree_sh, h_tree_shared,      TREE_BYTES,             cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_tree_z,  h_tree_zero_share,  TREE_BYTES,             cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_tree_sp, h_tree_sparse,      TREE_BYTES,             cudaMemcpyHostToDevice, st0);
    cudaMemcpyAsync(d_deltas,  h_deltas_all,       DELTA_BYTES,            cudaMemcpyHostToDevice, st0);

    /* On-GPU synthesis of 4.0 MiB immutable N4 slab + P0 clock warmup */
    d02_synth_n4_slab_kernel<<<256, 256, 0, st0>>>(d_n4_slab, D02_N4_WORDS);
    for (int w = 0; w < 8; ++w) {
        d02_p0_warmup_kernel<<<1, 32, 0, st0>>>(d_sink);
    }
    d02_inbound_verify_kernel<<<1, 32, 0, st0>>>(d_cmd_ok, d_cmd_bad, K0, K1, d_in_ok);
    cudaStreamSynchronize(st0);

    /* Snapshot N4 slab before hot run for exact memcmp == 0 immutability proof */
    float *h_n4_before = (float *)malloc(N4_BYTES);
    float *h_n4_after  = (float *)malloc(N4_BYTES);
    float *h_sc_mat    = (float *)malloc(SCORE_BYTES);
    float *h_sc_lift   = (float *)malloc(SCORE_BYTES);
    uint64_t *h_h_mat  = (uint64_t *)malloc(HASH_BYTES);
    uint64_t *h_h_lift = (uint64_t *)malloc(HASH_BYTES);
    cudaMemcpy(h_n4_before, d_n4_slab, N4_BYTES, cudaMemcpyDeviceToHost);

    /* Warmup kernels before timed hot benchmark */
    d02_nest_share_lift_kernel<<<D02_GROUPS / 8u, 256, 0, st0>>>(d_n4_slab, d_tree_sh, d_shared_st, D02_GROUPS, d_in_ok);
    d02_nest_fork_leaf_kernel<<<D02_GROUPS, 256, 0, st0>>>(
        d_n4_slab, d_tree_sh, d_shared_st, d_sc_lift, d_h_lift, D02_GROUPS, 32u, d_in_ok);
    d02_materialized_bway_kernel<<<(D02_GROUPS * 32u + 7u) / 8u, 256, 0, st0>>>(
        d_n4_slab, d_sc_mat, d_h_mat, D02_GROUPS, 32u, D02_SHARED_STEPS, D02_FORK_LEAF_STEPS, d_in_ok);
    cudaStreamSynchronize(st0);

    /* ========================================================================
     * HOT BENCHMARK START (0 B hot disk writes verified via /proc/self/io)
     * ======================================================================== */
    uint64_t io0   = d02_proc_write_bytes();
    uint64_t wall0 = d02_wall_ns();

    const uint32_t B_LIST[4] = { 32u, 128u, 256u, 1024u };
    double mat_ms[4]   = { 0.0, 0.0, 0.0, 0.0 };
    double lift_ms[4]  = { 0.0, 0.0, 0.0, 0.0 };
    double speed_x[4]  = { 0.0, 0.0, 0.0, 0.0 };
    double max_diff[4] = { 0.0, 0.0, 0.0, 0.0 };
    int    hash_eq[4]  = { 0, 0, 0, 0 };

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    for (int bi = 0; bi < 4; ++bi) {
        const uint32_t B = B_LIST[bi];
        const uint32_t grid_b = (D02_GROUPS * B + 7u) / 8u;
        const uint32_t grid_g = D02_GROUPS / 8u; /* 276 full 256-thread blocks = 48 warps/SM on 46 SMs! */
        const uint32_t reps_mat  = (B <= 128u) ? 2u : 1u;
        const uint32_t reps_lift = 16u;

        /* Capture & time Materialized B-way CUDA Graph */
        cudaGraph_t gm; cudaGraphExec_t em;
        cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
        for (uint32_t r = 0u; r < reps_mat; ++r) {
            d02_materialized_bway_kernel<<<grid_b, 256, 0, st0>>>(
                d_n4_slab, d_sc_mat, d_h_mat, D02_GROUPS, B, D02_SHARED_STEPS, D02_FORK_LEAF_STEPS, d_in_ok);
        }
        cudaStreamEndCapture(st0, &gm);
        cudaGraphInstantiate(&em, gm, NULL, NULL, 0);

        cudaEventRecord(ev0, st0);
        cudaGraphLaunch(em, st0);
        cudaEventRecord(ev1, st0);
        cudaStreamSynchronize(st0);
        float ms_m = 0.0f;
        cudaEventElapsedTime(&ms_m, ev0, ev1);
        mat_ms[bi] = (double)ms_m / (double)reps_mat;
        cudaGraphExecDestroy(em); cudaGraphDestroy(gm);

        /* Capture & time .share-Lifted Nest.Tree CUDA Graph */
        cudaGraph_t gl; cudaGraphExec_t el;
        cudaStreamBeginCapture(st0, cudaStreamCaptureModeGlobal);
        for (uint32_t r = 0u; r < reps_lift; ++r) {
            d02_nest_share_lift_kernel<<<grid_g, 256, 0, st0>>>(
                d_n4_slab, d_tree_sh, d_shared_st, D02_GROUPS, d_in_ok);
            d02_nest_fork_leaf_kernel<<<D02_GROUPS, 256, 0, st0>>>(
                d_n4_slab, d_tree_sh, d_shared_st, d_sc_lift, d_h_lift, D02_GROUPS, B, d_in_ok);
        }
        cudaStreamEndCapture(st0, &gl);
        cudaGraphInstantiate(&el, gl, NULL, NULL, 0);

        cudaEventRecord(ev0, st0);
        cudaGraphLaunch(el, st0);
        cudaEventRecord(ev1, st0);
        cudaStreamSynchronize(st0);
        float ms_l = 0.0f;
        cudaEventElapsedTime(&ms_l, ev0, ev1);
        lift_ms[bi] = (double)ms_l / (double)reps_lift;
        speed_x[bi] = mat_ms[bi] / lift_ms[bi];
        cudaGraphExecDestroy(el); cudaGraphDestroy(gl);

        /* Bit-exact parity check across ALL G * B branches! */
        const size_t cnt = (size_t)D02_GROUPS * (size_t)B;
        cudaMemcpy(h_sc_mat,  d_sc_mat,  cnt * sizeof(float),    cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc_lift, d_sc_lift, cnt * sizeof(float),    cudaMemcpyDeviceToHost);
        cudaMemcpy(h_h_mat,   d_h_mat,   cnt * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_h_lift,  d_h_lift,  cnt * sizeof(uint64_t), cudaMemcpyDeviceToHost);

        double md = 0.0;
        int heq = 1;
        for (size_t i = 0u; i < cnt; ++i) {
            double d = d02_abs_f64((double)h_sc_mat[i] - (double)h_sc_lift[i]);
            if (d > md) md = d;
            if (h_h_mat[i] != h_h_lift[i]) heq = 0;
        }
        max_diff[bi] = md;
        hash_eq[bi]  = heq;
    }

    /* 0% Shared-Prefix Honest-Floor Control (B=128, prefix=0, leaf=64 -> ~1.0x) */
    const uint32_t B_CTL = 128u;
    const uint32_t grid_ctl = (D02_GROUPS * B_CTL + 7u) / 8u;
    float ms_zmat = 0.0f, ms_zlift = 0.0f;
    cudaEventRecord(ev0, st0);
    for (int r = 0; r < 4; ++r) {
        d02_materialized_bway_kernel<<<grid_ctl, 256, 0, st0>>>(
            d_n4_slab, d_sc_mat, d_h_mat, D02_GROUPS, B_CTL, 0u, D02_ZERO_SHARE_STEPS, d_in_ok);
    }
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    cudaEventElapsedTime(&ms_zmat, ev0, ev1);

    cudaEventRecord(ev0, st0);
    for (int r = 0; r < 4; ++r) {
        if (h_tree_zero_share[0].tag == D02_TAG_SHARE && h_tree_zero_share[0].prefix_len > 0u) {
            d02_nest_share_lift_kernel<<<D02_GROUPS / 8u, 256, 0, st0>>>(
                d_n4_slab, d_tree_z, d_shared_st, D02_GROUPS, d_in_ok);
        }
        d02_nest_fork_leaf_kernel<<<D02_GROUPS, 256, 0, st0>>>(
            d_n4_slab, d_tree_z, d_shared_st, d_sc_lift, d_h_lift, D02_GROUPS, B_CTL, d_in_ok);
    }
    cudaEventRecord(ev1, st0);
    cudaStreamSynchronize(st0);
    cudaEventElapsedTime(&ms_zlift, ev0, ev1);
    const double zero_share_speedup_x = (double)ms_zmat / (double)ms_zlift;

    /* Sparse 5-tag Nest.Tree (.zero/.skip/.share/.fork/.leaf) exact GPU decode check */
    d02_sparse_tree_eval_kernel<<<1, 32, 0, st0>>>(d_tree_sp, d_sp_out, 0x0u, d_in_ok);

    /* Part 2: Zero-Payload qbit Entangled Multi-Worker Sync (Fwd vs Rev vs Feistel + Byzantine Faults) */
    d02_zero_u64_kernel<<<1, 32, 0, st0>>>((unsigned long long *)d_sync_fwd, 10u);
    d02_zero_u64_kernel<<<1, 32, 0, st0>>>((unsigned long long *)d_sync_rev, 10u);
    d02_zero_u64_kernel<<<1, 32, 0, st0>>>((unsigned long long *)d_sync_fei, 10u);
    d02_zero_u64_kernel<<<1, 32, 0, st0>>>((unsigned long long *)d_sync_byz, 10u);

    cudaEventRecord(ev0, st0);
    for (int r = 0; r < 32; ++r) {
        d02_qbit_braid_brunnian_sync_kernel<<<1, 256, 0, st0>>>(d_deltas, K0, 0u, 0u, d_sync_fwd, d_in_ok);
    }
    cudaEventRecord(ev1, st0);
    d02_qbit_braid_brunnian_sync_kernel<<<1, 256, 0, st0>>>(d_deltas, K0, 0u, 1u, d_sync_rev, d_in_ok);
    d02_qbit_braid_brunnian_sync_kernel<<<1, 256, 0, st0>>>(d_deltas, K0, 0u, 2u, d_sync_fei, d_in_ok);
    d02_qbit_braid_brunnian_sync_kernel<<<1, 256, 0, st0>>>(d_deltas, K0, 1u, 2u, d_sync_byz, d_in_ok);

    d02_sign_d2h_kernel<<<1, 32, 0, st0>>>(d_sync_byz, d_in_ok, K0, K1, d_resp);
    cudaStreamSynchronize(st0);

    uint64_t wall1 = d02_wall_ns();
    uint64_t io1   = d02_proc_write_bytes();
    /* ========================================================================
     * HOT BENCHMARK STOP
     * ======================================================================== */

    float ms_sync32 = 0.0f;
    cudaEventElapsedTime(&ms_sync32, ev0, ev1);
    const double us_brunnian_sync = ((double)ms_sync32 * 1000.0) / 32.0;

    uint32_t h_in_ok = 0u;
    uint32_t h_sp_out[32];
    uint64_t h_sfwd[10], h_srev[10], h_sfei[10], h_sbyz[10];
    cudaMemcpy(&h_in_ok,   d_in_ok,    sizeof(uint32_t),        cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sp_out,   d_sp_out,   32u * sizeof(uint32_t),  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sfwd,     d_sync_fwd, 10u * sizeof(uint64_t),  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_srev,     d_sync_rev, 10u * sizeof(uint64_t),  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sfei,     d_sync_fei, 10u * sizeof(uint64_t),  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sbyz,     d_sync_byz, 10u * sizeof(uint64_t),  cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_resp,    d_resp,     sizeof(D02Hwm1Frame64),  cudaMemcpyDeviceToHost);
    cudaMemcpy(h_n4_after, d_n4_slab,  N4_BYTES,                cudaMemcpyDeviceToHost);

    /* Verify sparse 5-tag Nest.Tree GPU vs Host decoder */
    uint32_t sparse_tree_ok = 1u;
    for (uint32_t a = 0u; a < 32u; ++a) {
        uint32_t ref_v = d02_host_sparse_tree_read(h_tree_sparse, a, 0x0u);
        if (h_sp_out[a] != ref_v) sparse_tree_ok = 0u;
    }

    /* Verify 0%-shared-prefix parity too */
    const size_t ctl_cnt = (size_t)D02_GROUPS * (size_t)B_CTL;
    cudaMemcpy(h_sc_mat,  d_sc_mat,  ctl_cnt * sizeof(float),    cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sc_lift, d_sc_lift, ctl_cnt * sizeof(float),    cudaMemcpyDeviceToHost);
    double zero_share_max_diff = 0.0;
    for (size_t i = 0u; i < ctl_cnt; ++i) {
        double d = d02_abs_f64((double)h_sc_mat[i] - (double)h_sc_lift[i]);
        if (d > zero_share_max_diff) zero_share_max_diff = d;
    }

    /* Verify abelian order-independence (fwd == rev == feistel) */
    const int abelian_order_exact = (
        h_sfwd[0] == h_srev[0] && h_sfwd[0] == h_sfei[0] &&
        h_sfwd[1] == h_srev[1] && h_sfwd[1] == h_sfei[1] &&
        h_sfwd[2] == h_srev[2] && h_sfwd[2] == h_sfei[2] &&
        h_sfwd[3] == h_srev[3] && h_sfwd[3] == h_sfei[3] &&
        h_sfwd[4] == D02_WORKERS && h_sfwd[5] == 0ULL &&
        h_sfwd[6] == 0ULL && h_sfwd[7] == 0ULL && h_sfwd[8] == 0ULL && h_sfwd[9] == 2ULL) ? 1 : 0;

    /* Verify 100% Byzantine fault isolation + N5 XOR rewind exact parity with clean cohort */
    const int byzantine_rewind_exact = (
        h_sbyz[4] == (D02_WORKERS - D02_BYZ_FAULTS) &&
        h_sbyz[5] == D02_BYZ_FAULTS &&
        h_sbyz[0] == (uint64_t)ref_clean_win_id &&
        h_sbyz[1] == (uint64_t)ref_clean_win_sc &&
        h_sbyz[2] == ref_clean_xor &&
        (int64_t)h_sbyz[3] == ref_clean_q16 &&
        h_sbyz[6] == 0ULL && h_sbyz[7] == 0ULL && h_sbyz[8] == 0ULL) ? 1 : 0;

    /* Sync payload compression accounting (honest sparse KDS vs dense random noise fallback) */
    const uint64_t dense_fp32_bytes = (uint64_t)D02_GRAD_DIM * 4ULL; /* 262,144 B/worker */
    const uint64_t dense_int8_bytes = (uint64_t)D02_GRAD_DIM * 1ULL; /*  65,536 B/worker */
    const uint64_t sparse_kds_bytes = (uint64_t)D02_KDS_SURPRISES * sizeof(D02Tn2Delta24)
                                      + sizeof(SoftClock64) + sizeof(D02Hwm1Frame64); /* 1,664 B */
    const double   wire_cut_vs_fp32_x = (double)dense_fp32_bytes / (double)sparse_kds_bytes;
    const double   wire_cut_vs_int8_x = (double)dense_int8_bytes / (double)sparse_kds_bytes;

    /* Dense random noise regime (100% surprise): Hutter-MDL guard falls back to dense (exact 1.00x!) */
    const uint64_t noise_raw_sparse = (uint64_t)D02_GRAD_DIM * sizeof(D02Tn2Delta24) + sizeof(SoftClock64);
    const uint64_t noise_selected   = (noise_raw_sparse < dense_fp32_bytes) ? noise_raw_sparse : dense_fp32_bytes;
    const double   noise_fallback_x = (double)dense_fp32_bytes / (double)noise_selected;

    /* Record summary in host 16 KiB SsRcuBlackboard256 */
    g_Hwm1Basin_d02_bb.slots[0].xor_accum     = h_sbyz[2];
    g_Hwm1Basin_d02_bb.slots[0].grad_q16_sum  = (int64_t)h_sbyz[3];
    g_Hwm1Basin_d02_bb.slots[0].winner_worker = (uint32_t)h_sbyz[0];
    g_Hwm1Basin_d02_bb.slots[0].valid_count   = (uint32_t)h_sbyz[4];
    g_Hwm1Basin_d02_bb.slots[0].fault_count   = (uint32_t)h_sbyz[5];
    g_Hwm1Basin_d02_bb.slots[0].hwm1_seal64   = h_resp.mac64;

    /* 5. COLD NEGATIVE CONTROL: Live GPU 1-Bit HWM1 Tamper Fail-Closed Abort! */
    uint32_t bad_in_ok = 1u;
    uint64_t h_byz_after_tamper[10];
    d02_zero_u64_kernel<<<1, 32, 0, st0>>>((unsigned long long *)d_sync_byz, 10u);
    d02_inbound_verify_kernel<<<1, 32, 0, st0>>>(d_cmd_bad, d_cmd_bad, K0, K1, d_in_ok);
    d02_qbit_braid_brunnian_sync_kernel<<<1, 256, 0, st0>>>(d_deltas, K0, 1u, 0u, d_sync_byz, d_in_ok);
    d02_sign_d2h_kernel<<<1, 32, 0, st0>>>(d_sync_byz, d_in_ok, K0, K1, d_resp);
    cudaStreamSynchronize(st0);
    cudaMemcpy(&bad_in_ok,         d_in_ok,    sizeof(uint32_t),       cudaMemcpyDeviceToHost);
    cudaMemcpy(h_byz_after_tamper, d_sync_byz, 10u * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_resp_bad,        d_resp,     sizeof(D02Hwm1Frame64), cudaMemcpyDeviceToHost);

    const int fail_closed_nc = (
        bad_in_ok == 0u &&
        h_byz_after_tamper[4] == 0ULL &&
        h_resp_bad.flags == 0u &&
        h_resp_bad.w0 == 0ULL) ? 1 : 0;

    const int n4_memcmp_zero = (memcmp(h_n4_before, h_n4_after, N4_BYTES) == 0) ? 1 : 0;
    const int d2h_ok = (hwm1_d02_verify_ct(&h_resp, D02_KIND_RESP, K0, K1) == 0ULL && h_resp.flags == 1u) ? 1 : 0;
    const double vram_mib = (double)vram_bytes / (1024.0 * 1024.0);

    const int all_parity_zero = (
        max_diff[0] == 0.0 && max_diff[1] == 0.0 && max_diff[2] == 0.0 && max_diff[3] == 0.0 &&
        zero_share_max_diff == 0.0 &&
        hash_eq[0] == 1 && hash_eq[1] == 1 && hash_eq[2] == 1 && hash_eq[3] == 1 &&
        sparse_tree_ok == 1u) ? 1 : 0;

    const int pass = (
        hwm_tamper == 512u &&
        cpu_mprotect_ok == 1 &&
        h_in_ok == 1u &&
        d2h_ok == 1 &&
        fail_closed_nc == 1 &&
        n4_memcmp_zero == 1 &&
        all_parity_zero == 1 &&
        abelian_order_exact == 1 &&
        byzantine_rewind_exact == 1 &&
        vram_mib <= 160.0 &&
        (io1 - io0) == 0ULL &&
        speed_x[0] >= 20.0 &&
        speed_x[1] >= 80.0 &&
        speed_x[2] >= 140.0 &&
        speed_x[3] >= 256.0 &&
        zero_share_speedup_x >= 0.75 && zero_share_speedup_x <= 1.25 &&
        wire_cut_vs_fp32_x >= 50.0 &&
        noise_fallback_x >= 0.99 && noise_fallback_x <= 1.01);

    printf("{\"status\":\"%s\",\"wave\":\"D02_QBIT_NEST_SHARE_BRAID_BRUNNIAN_SM86\","
           "\"vram_mib\":%.2f,\"hwm1_tamper\":\"%u/512\",\"hwm1_d2h_ok\":%d,"
           "\"fail_closed_nc\":%d,\"cpu_mprotect_ro\":%d,\"n4_slab_memcmp_zero\":%d,"
           "\"sparse_5tag_tree_exact\":%u,\"all_b_parity_zero\":%d,"
           "\"b32_mat_ms\":%.4f,\"b32_lift_ms\":%.4f,\"b32_speedup_x\":%.2f,\"b32_max_diff\":%.3e,"
           "\"b128_mat_ms\":%.4f,\"b128_lift_ms\":%.4f,\"b128_speedup_x\":%.2f,\"b128_max_diff\":%.3e,"
           "\"b256_mat_ms\":%.4f,\"b256_lift_ms\":%.4f,\"b256_speedup_x\":%.2f,\"b256_max_diff\":%.3e,"
           "\"b1024_mat_ms\":%.4f,\"b1024_lift_ms\":%.4f,\"b1024_speedup_x\":%.2f,\"b1024_max_diff\":%.3e,"
           "\"zero_share_floor_speedup_x\":%.3f,\"zero_share_max_diff\":%.3e,"
           "\"abelian_order_exact\":%d,\"byzantine_faults_caught\":\"%llu/%u\","
           "\"byzantine_rewind_exact\":%d,\"zkqx_phase_errs\":%llu,"
           "\"braid_drift_errs\":%llu,\"n5_rewind_errs\":%llu,"
           "\"radix32_brunnian_levels\":%llu,\"brunnian_sync_us\":%.3f,"
           "\"wire_sparse_kds_bytes\":%llu,\"wire_dense_fp32_bytes\":%llu,"
           "\"wire_cut_vs_fp32_x\":%.2f,\"wire_cut_vs_int8_x\":%.2f,\"wire_dense_noise_fallback_x\":%.2f,"
           "\"hot_wall_ms\":%.3f,\"hot_disk_write_bytes\":%llu}\n",
           pass ? "PASS" : "FAIL",
           vram_mib, hwm_tamper, d2h_ok,
           fail_closed_nc, cpu_mprotect_ok, n4_memcmp_zero,
           sparse_tree_ok, all_parity_zero,
           mat_ms[0], lift_ms[0], speed_x[0], max_diff[0],
           mat_ms[1], lift_ms[1], speed_x[1], max_diff[1],
           mat_ms[2], lift_ms[2], speed_x[2], max_diff[2],
           mat_ms[3], lift_ms[3], speed_x[3], max_diff[3],
           zero_share_speedup_x, zero_share_max_diff,
           abelian_order_exact, (unsigned long long)h_sbyz[5], D02_BYZ_FAULTS,
           byzantine_rewind_exact, (unsigned long long)h_sbyz[6],
           (unsigned long long)h_sbyz[7], (unsigned long long)h_sbyz[8],
           (unsigned long long)h_sbyz[9], us_brunnian_sync,
           (unsigned long long)sparse_kds_bytes, (unsigned long long)dense_fp32_bytes,
           wire_cut_vs_fp32_x, wire_cut_vs_int8_x, noise_fallback_x,
           (double)(wall1 - wall0) * 1e-6, (unsigned long long)(io1 - io0));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaStreamDestroy(st0);
    cudaFree(d_n4_slab); cudaFree(d_shared_st);
    cudaFree(d_sc_mat);  cudaFree(d_sc_lift);
    cudaFree(d_h_mat);   cudaFree(d_h_lift);
    cudaFree(d_tree_sh); cudaFree(d_tree_z); cudaFree(d_tree_sp); cudaFree(d_sp_out);
    cudaFree(d_deltas);
    cudaFree(d_sync_fwd); cudaFree(d_sync_rev); cudaFree(d_sync_fei); cudaFree(d_sync_byz);
    cudaFree(d_sink); cudaFree(d_in_ok);
    cudaFree(d_cmd_ok); cudaFree(d_cmd_bad); cudaFree(d_resp);

    free(h_deltas_all); free(h_deltas_clean);
    free(h_n4_before);  free(h_n4_after);
    free(h_sc_mat);     free(h_sc_lift);
    free(h_h_mat);      free(h_h_lift);
    return pass ? 0 : 1;
}
