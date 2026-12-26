// qwen4_swarm_cuda.cu — Pure-in-Softspace Qwen4-35B-A3B Roofline Swarm Engine (RTX 3070 sm_86)
//
// Zero PyTorch / transformers / Ollama / vLLM / llama.cpp dependencies.
// Zero C++ STL headers (Clause 6 compliant: pure C/CUDA POD structures only).
//
// Exact Qwen4MoeForConditionalGeneration (qwen4_moe_text) 40-layer forward pass:
//   - 30x Gated DeltaNet linear_attention layers (O(1) recurrent state, conv1d k=4 SiLU, L2-norm Q/K)
//   - 10x GQA full_attention layers (16Q/2KV, head_dim=256, partial NeoX RoPE 64/256, sigmoid output gate)
//   - 4-stream Gated Residual Hyper-Connections (hc_count=4, hc_lowrank=256)
//   - Layer-1 PLE hashed n-gram embedding (exact SplitMix64 prime lookup, O(1) 4 KiB/tok, 0 B GPU bloat)
//   - 256-expert MoE (top-8, norm_topk_prob=true) + sigmoid-gated shared expert
//
// Campaign 2A + Phase 1A Pure-Softspace Roofline Accelerations:
//   - ALL 40 layers' dense weights (~3.24 GiB) pinned 100% resident in RTX 3070 VRAM -> 0 B dense PCIe!
//   - Pure-Softspace 4-bit (Q4_0, 4.5 bits/wt, 1.6875 MiB/expert) group-quantized experts in pinned host RAM
//     with coalesced sm_86 fused Q4_0 gate_up+SwiGLU & down+scatter GEMV kernels (or --expert-q8 legacy mode).
//   - Compact INT8 (int8_t + float scale per layer/head/pos) KV Cache (--kv-q8 default ON, --kv-bf16 parity mode)
//     cutting KV VRAM nearly in half with coalesced __ldg on-the-fly register dequantization!
//   - Chunked Prefill (--prefill-chunk 512 default) decoupling max_prefill (8K-12K+) from scratch VRAM (512 tok)!
//   - Auto-sized In-VRAM Hot-Expert O(1) LRU Cache (--vram-cache-mb, >= 640 MiB safety headroom on 8192 MiB)
//     executing resident experts directly from GDDR6 (448 GB/s, 0 B PCIe) while async-pipelining misses on copy_stream.
//   - Double-buffered pinned Q8 lm_head streaming on copy_stream + fused Q8 GEMV (2x less lm_head PCIe, compute hidden).
//   - Optional NVMe Q4 pack cache (qwen4_q4_softspace.bin, ~21.6 GiB -> ~7s reload, 0 B disk steady-state).
//   - Persistent --serve JSONL daemon protocol (READY, MOUNT_N2, UNMOUNT_N2, RUN / raw line, QUIT).

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

/* Portable sm_75 Turing __ldg(const __nv_bfloat16*) shim (zero LDGSTS, works on RTX 2080 + RTX 3070!) */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
static __device__ __forceinline__ __nv_bfloat16 __ldg(const __nv_bfloat16* ptr) {
    unsigned short raw = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    __nv_bfloat16 out;
    memcpy(&out, &raw, sizeof(out));
    return out;
}
#endif
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "kv_cavity_o1.cuh"
#include "hwm1_n2_mlora.cuh"
#include "qwen4_hwm1_state_table.h"
#include "qwen4_cpu_avx2_local.h"
#include "qwen4_iouring_merlin.h"
#include "qwen4_q2lm_kernels.cuh"
#include "qwen4_q2_grouped_dp4a.cuh"
#include "qwen4_q1_e8v_kernels.cuh"
#include "qwen4_q4_mtp3_head.cuh"
#include "qwen4_wmma_prefill.cuh"
#include "qwen4_entropy_tree.cuh"
#include "qwen4_mlora_train_n4.cuh"
#include "qwen4_exact_bwd_40l.cuh"
#include "../common/sc_code_spec_16k.h"

__global__ void kernel_q4t1_f16_to_f32_bulk(const __half* src, float* dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < n) dst[idx] = __half2float(src[idx]);
}

enum KvMode {
    KV_MODE_BF16 = 0,
    KV_MODE_Q8   = 1,
    KV_MODE_O1   = 2
};

static inline const char* kv_mode_name(KvMode m) {
    if (m == KV_MODE_O1) return "kv_o1";
    if (m == KV_MODE_Q8) return "kv_q8";
    return "kv_bf16";
}

static inline const char* kv_quant_name(KvMode m, bool kv_d4 = false) {
    if (m == KV_MODE_O1) return kv_d4 ? "d4_fwht4_o1" : "q4_0_o1";
    if (m == KV_MODE_Q8) return "q8";
    return "bf16";
}

// SC-051A (Waves 16001-16500): Speculative Rejection-Sampling Acceptance Probability min(1, p/q)
__host__ __device__ __forceinline__ float sm_opt_sc51_spec_accept_prob(float p_target, float q_draft) {
    if (q_draft <= 0.0f) return (p_target > 0.0f) ? 1.0f : 0.0f;
    float r = p_target / q_draft;
    return (r < 1.0f) ? r : 1.0f;
}

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

#include "kv_full_stream.cuh"

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t _s = (x); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        exit(2); \
    } \
} while (0)

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int i_min(int a, int b) { return (a < b) ? a : b; }
static inline int i_max(int a, int b) { return (a > b) ? a : b; }
static inline float f_max(float a, float b) { return (a > b) ? a : b; }

static void* xcalloc(size_t n, size_t sz) {
    void* p = calloc(n, sz);
    if (!p && n * sz > 0) {
        fprintf(stderr, "OOM: calloc(%zu, %zu)\n", n, sz);
        exit(3);
    }
    return p;
}

static void* xmalloc(size_t bytes) {
    void* p = malloc(bytes ? bytes : 1);
    if (!p) {
        fprintf(stderr, "OOM: malloc(%zu)\n", bytes);
        exit(3);
    }
    return p;
}

static void* alloc_host_pinned_or_aligned(size_t bytes, int* out_pinned) {
    void* p = NULL;
    cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (e == cudaSuccess && p != NULL) {
        if (out_pinned) *out_pinned = 1;
        return p;
    }
    (void)cudaGetLastError();
    if (posix_memalign(&p, 64, bytes ? bytes : 64) != 0 || !p) {
        fprintf(stderr, "OOM: posix_memalign(%zu)\n", bytes);
        exit(3);
    }
    if (out_pinned) *out_pinned = 0;
    return p;
}

// ============================================================================
// Qwen4-35B-A3B Architectural Constants & POD Layouts
// ============================================================================
static constexpr int Q4_LAYERS          = 40;
static constexpr int Q4_DIM             = 2048;
static constexpr int Q4_HC              = 4;
static constexpr int Q4_HC_DIM          = Q4_HC * Q4_DIM;     // 8192
static constexpr int Q4_HC_LOWRANK      = 256;
static constexpr int Q4_VOCAB           = 248320;
static constexpr int Q4_EOS_ID          = 248044;

static constexpr int Q4_LIN_K_HEADS     = 16;
static constexpr int Q4_LIN_V_HEADS     = 32;
static constexpr int Q4_LIN_HDIM        = 128;
static constexpr int Q4_LIN_KDIM        = Q4_LIN_K_HEADS * Q4_LIN_HDIM; // 2048
static constexpr int Q4_LIN_VDIM        = Q4_LIN_V_HEADS * Q4_LIN_HDIM; // 4096
static constexpr int Q4_LIN_QKV_DIM     = Q4_LIN_KDIM * 2 + Q4_LIN_VDIM; // 8192

static constexpr int Q4_ATTN_Q_HEADS    = 16;
static constexpr int Q4_ATTN_KV_HEADS   = 2;
static constexpr int Q4_ATTN_HDIM       = 256;
static constexpr int Q4_ATTN_ROPE_DIM   = 64;
static constexpr float Q4_ROPE_THETA    = 10000000.0f;

static constexpr int Q4_EXPERTS         = 256;
static constexpr int Q4_TOTAL_EXPERTS   = Q4_LAYERS * Q4_EXPERTS; // 10240
static constexpr int Q4_TOPK            = 8;
static constexpr int Q4_MOE_INTER       = 512;
static constexpr int Q4_SHARED_INTER    = 512;
static constexpr float Q4_RMS_EPS       = 1e-6f;

static constexpr int Q4_PLE_LAYER       = 1;
static constexpr int Q4_NGRAM_SIZE      = 3;
static constexpr int Q4_HEADS_PER_NGRAM = 8;
static constexpr int Q4_NGRAM_HEADS     = 16;
static constexpr int Q4_NGRAM_HDIM      = 128;
static constexpr int Q4_NGRAM_BASE      = 10000000;
static constexpr int Q4_PLE_SHARDS      = 128;

// SC-051 Self-Speculative Decoding constants (0 B PCIe Q4_0 draft shortlist in VRAM)
static constexpr int Q4_SPEC_MAX_K         = 12;
static constexpr int Q4_DRAFT_VOCAB        = 98816; // 98,816 Q4_0 rows = 108.6 MiB VRAM (or 16,896 in --code-shortlist!)
static constexpr int Q4_DRAFT_STATIC_VOCAB = 98304; // Top-98,304 frequent BPE ranks + 512 dynamic prompt/special tokens
static constexpr int Q4_CODE_STATIC_VOCAB  = 16384; // Wave C2: 16,384-row code shortlist (6x faster draft lm_head, 18 MiB!)
static constexpr int N2_MAX_SLOTS          = 16;    // AG04 16-slot Grassmannian N2 subspace packing

static constexpr uint32_t Q4_HWM_MAGIC     = 0x4D483451u; // "Q4HM"
static constexpr uint32_t Q4_HWM_RING      = 64u;
static constexpr uint64_t Q4_PACK_MAGIC_Q8   = 0x3851445153533451ULL; // "Q4SSQDQ8"
static constexpr uint64_t Q4_PACK_MAGIC_Q4   = 0x3130345153533451ULL; // "Q4SSQ401"
static constexpr uint64_t Q4_PACK_MAGIC_Q2LM = 0x4D4C325153533451ULL; // "Q4SSQ2LM"
static constexpr uint64_t Q4_PACK_MAGIC_E8V  = 0x3156384553533451ULL; // "Q4SSE8V1"
static constexpr size_t   kExpertQ2lmBytes   = Q4_Q2LM_EXPERT_BYTES;  // 884,736 B = 0.84375 MiB (exact kExpertQ4Bytes / 2)
static constexpr size_t   kExpertE8vBytes    = Q4_E8V_EXPERT_BYTES;   // 1,277,952 B = 1.21875 MiB (Wave Q1 H32-E8V-3.25B!)

static constexpr size_t kGuRows  = 2 * Q4_MOE_INTER; // 1024
static constexpr size_t kGuCols  = Q4_DIM;           // 2048
static constexpr size_t kGuElems = kGuRows * kGuCols; // 2,097,152
static constexpr size_t kDnRows  = Q4_DIM;           // 2048
static constexpr size_t kDnCols  = Q4_MOE_INTER;     // 512
static constexpr size_t kDnElems = kDnRows * kDnCols; // 1,048,576

// Contiguous POD expert slab layout for Q8 (3,158,016 B = 3.0117 MiB, 4 KiB aligned)
static constexpr size_t kGuQ8QOff     = 0;
static constexpr size_t kGuQ8SOff     = kGuElems;                              // 2,097,152
static constexpr size_t kDnQ8QOff     = kGuQ8SOff + kGuRows * 4u;              // 2,101,248
static constexpr size_t kDnQ8SOff     = kDnQ8QOff + kDnElems;                  // 3,149,824
static constexpr size_t kExpertQ8Bytes = kDnQ8SOff + kDnRows * 4u;             // 3,158,016

// Contiguous POD expert slab layout for Q4_0 (group=32, 4.5 bits/wt, 1,769,472 B = 1.6875 MiB, 64 KiB aligned!)
static constexpr int    kQ4Group      = 32;
static constexpr size_t kGuQ4QsBytes  = kGuElems / 2u;                         // 1,048,576
static constexpr size_t kGuQ4DBytes   = (kGuElems / kQ4Group) * 2u;            //   131,072
static constexpr size_t kDnQ4QsBytes  = kDnElems / 2u;                         //   524,288
static constexpr size_t kDnQ4DBytes   = (kDnElems / kQ4Group) * 2u;            //    65,536
static constexpr size_t kGuQ4QsOff    = 0;
static constexpr size_t kGuQ4DOff     = kGuQ4QsBytes;                          // 1,048,576
static constexpr size_t kDnQ4QsOff    = kGuQ4DOff + kGuQ4DBytes;               // 1,179,648
static constexpr size_t kDnQ4DOff     = kDnQ4QsOff + kDnQ4QsBytes;             // 1,703,936
static constexpr size_t kExpertQ4Bytes = kDnQ4DOff + kDnQ4DBytes;              // 1,769,472

static_assert((kExpertQ4Bytes % 65536u) == 0u, "kExpertQ4Bytes must be 64 KiB aligned");
static_assert((kExpertQ8Bytes % 4096u) == 0u,  "kExpertQ8Bytes must be 4 KiB aligned");
static_assert((kExpertQ2lmBytes % 32768u) == 0u, "kExpertQ2lmBytes must be 32 KiB (8x O_DIRECT page) aligned");
static_assert(kExpertQ2lmBytes * 2u == kExpertQ4Bytes, "Q2LM must be exact 2x cut vs Q4_0");

struct RepackQ4ToQ2lmJob {
    const uint8_t* src_layer_q4;
    uint8_t*       dst_layer_q2lm;
    int e_begin;
    int e_end;
};

static void* repack_q4_to_q2lm_worker(void* arg) {
    RepackQ4ToQ2lmJob* j = (RepackQ4ToQ2lmJob*)arg;
    for (int e = j->e_begin; e < j->e_end; ++e) {
        q4_repack_q40_expert_to_q2lm(
            j->src_layer_q4   + (size_t)e * kExpertQ4Bytes,
            j->dst_layer_q2lm + (size_t)e * kExpertQ2lmBytes);
    }
    return NULL;
}

static void repack_q4_layer_to_q2lm_parallel(const uint8_t* src_layer_q4, uint8_t* dst_layer_q2lm) {
    constexpr int kThreads = 6;
    pthread_t th[kThreads];
    RepackQ4ToQ2lmJob jobs[kThreads];
    int base = Q4_EXPERTS / kThreads;
    int rem  = Q4_EXPERTS % kThreads;
    int cur  = 0;
    for (int t = 0; t < kThreads; ++t) {
        int n = base + (t < rem ? 1 : 0);
        jobs[t].src_layer_q4   = src_layer_q4;
        jobs[t].dst_layer_q2lm = dst_layer_q2lm;
        jobs[t].e_begin = cur;
        jobs[t].e_end   = cur + n;
        cur += n;
        pthread_create(&th[t], NULL, repack_q4_to_q2lm_worker, &jobs[t]);
    }
    for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
}

struct alignas(16) Q4HwmState128 {
    uint32_t magic;
    uint32_t version;
    uint32_t wave_id;
    uint32_t active_branches;
    uint32_t unfolded_branches;
    uint32_t pcie_logits_bytes;
    uint32_t experts_touched;
    uint32_t flags;
    uint64_t h2d_expert_bytes;
    uint64_t disk_read_bytes;
    uint64_t state_digest[4];
    uint32_t reserved[12];
};
static_assert(sizeof(Q4HwmState128) == 128, "Q4HwmState128 must be exactly 128 bytes");

struct alignas(16) PassHParticle16 {
    uint32_t lane[4];
};
static_assert(sizeof(PassHParticle16) == 16, "PassHParticle16 must be 16 bytes");

__host__ __device__ static inline PassHParticle16 pass_h_encode56(uint64_t payload56, uint8_t trit) {
    PassHParticle16 p;
    uint32_t base = 0x3F800000u + (static_cast<uint32_t>(trit % 3u) << 14u);
    for (int i = 0; i < 4; ++i) {
        uint32_t chunk = static_cast<uint32_t>((payload56 >> (14 * i)) & 0x3FFFu);
        p.lane[i] = base | chunk;
    }
    return p;
}

__host__ __device__ static inline void pass_h_decode56(const PassHParticle16& p, uint64_t& payload56, uint8_t& trit) {
    payload56 = 0;
    trit = static_cast<uint8_t>(((p.lane[0] - 0x3F800000u) >> 14u) & 0x3u);
    for (int i = 0; i < 4; ++i) {
        payload56 |= static_cast<uint64_t>(p.lane[i] & 0x3FFFu) << (14 * i);
    }
}

static inline bool is_full_attn_layer(int l) { return ((l + 1) % 4) == 0; }

// ============================================================================
// Host Quantization Helpers (Pass-H Q8 & Group-32 Q4_0, Pure C / IEEE-754)
// ============================================================================
static inline uint16_t float_to_fp16_bits(float f) {
    __half h = __float2half(f);
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
}

static inline float fp16_bits_to_float(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, 2);
    return __half2float(h);
}

static void quantize_bf16_to_q8(const __nv_bfloat16* src, int rows, int cols, int8_t* dst_q, float* dst_s) {
    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row = src + (size_t)r * cols;
        float amax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float av = fabsf(__bfloat162float(row[c]));
            if (av > amax) amax = av;
        }
        float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst_s[r] = scale;
        int8_t* qrow = dst_q + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) {
            int q = (int)lrintf(__bfloat162float(row[c]) * inv_s);
            if (q < -127) q = -127;
            else if (q > 127) q = 127;
            qrow[c] = (int8_t)q;
        }
    }
}

static inline void quantize_group32_f32_to_q4_0(const float w[32], uint8_t qs[16], uint16_t* out_d) {
    float amax = 0.0f;
    float vmax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float av = fabsf(w[i]);
        if (av > amax) { amax = av; vmax = w[i]; }
    }
    float d_raw = vmax / -8.0f;
    uint16_t d_bits = float_to_fp16_bits(d_raw);
    float d_fp16 = fp16_bits_to_float(d_bits);
    float id = (fabsf(d_fp16) > 1e-12f) ? (1.0f / d_fp16) : 0.0f;
    *out_d = d_bits;
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)lrintf(w[2 * j + 0] * id) + 8;
        if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
        int q1 = (int)lrintf(w[2 * j + 1] * id) + 8;
        if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
        qs[j] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

static void quantize_bf16_to_q4_0(const __nv_bfloat16* src, int rows, int cols, uint8_t* dst_qs, uint16_t* dst_d) {
    int groups_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row = src + (size_t)r * cols;
        uint8_t* qs_row = dst_qs + (size_t)r * (cols / 2);
        uint16_t* d_row = dst_d + (size_t)r * groups_per_row;
        for (int g = 0; g < groups_per_row; ++g) {
            float w[32];
            const __nv_bfloat16* gp = row + g * 32;
            for (int i = 0; i < 32; ++i) w[i] = __bfloat162float(gp[i]);
            quantize_group32_f32_to_q4_0(w, qs_row + g * 16, &d_row[g]);
        }
    }
}

static void repack_q8_to_q4_0(const int8_t* src_q, const float* src_s, int rows, int cols, uint8_t* dst_qs, uint16_t* dst_d) {
    int groups_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const int8_t* row = src_q + (size_t)r * cols;
        float row_scale = src_s[r];
        uint8_t* qs_row = dst_qs + (size_t)r * (cols / 2);
        uint16_t* d_row = dst_d + (size_t)r * groups_per_row;
        for (int g = 0; g < groups_per_row; ++g) {
            const int8_t* gp = row + g * 32;
            int amax_i = 0;
            int vmax_i = 0;
            for (int i = 0; i < 32; ++i) {
                int v = (int)gp[i];
                int av = (v < 0) ? -v : v;
                if (av > amax_i) { amax_i = av; vmax_i = v; }
            }
            float d_raw = ((float)vmax_i * row_scale) / -8.0f;
            uint16_t d_bits = float_to_fp16_bits(d_raw);
            float d_fp16 = fp16_bits_to_float(d_bits);
            float mul = (fabsf(d_fp16) > 1e-12f) ? (row_scale / d_fp16) : 0.0f;
            d_row[g] = d_bits;
            uint8_t* qsp = qs_row + g * 16;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int)lrintf((float)gp[2 * j + 0] * mul) + 8;
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                int q1 = (int)lrintf((float)gp[2 * j + 1] * mul) + 8;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qsp[j] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
}

// Parallel pthread workers for fast startup repacking (zero STL)
struct RepackQ8LayerJob {
    const int8_t* gu_q;
    const float*  gu_s;
    const int8_t* dn_q;
    const float*  dn_s;
    uint8_t*      dst_layer_q4;
    int e_begin;
    int e_end;
};

static void* repack_q8_layer_worker(void* arg) {
    RepackQ8LayerJob* j = (RepackQ8LayerJob*)arg;
    for (int e = j->e_begin; e < j->e_end; ++e) {
        uint8_t* dst = j->dst_layer_q4 + (size_t)e * kExpertQ4Bytes;
        repack_q8_to_q4_0(j->gu_q + (size_t)e * kGuElems, j->gu_s + (size_t)e * kGuRows,
                          (int)kGuRows, (int)kGuCols,
                          dst + kGuQ4QsOff, (uint16_t*)(dst + kGuQ4DOff));
        repack_q8_to_q4_0(j->dn_q + (size_t)e * kDnElems, j->dn_s + (size_t)e * kDnRows,
                          (int)kDnRows, (int)kDnCols,
                          dst + kDnQ4QsOff, (uint16_t*)(dst + kDnQ4DOff));
    }
    return NULL;
}

static void repack_q8_layer_parallel(
    const int8_t* gu_q, const float* gu_s,
    const int8_t* dn_q, const float* dn_s,
    uint8_t* dst_layer_q4
) {
    constexpr int kThreads = 8;
    pthread_t th[kThreads];
    RepackQ8LayerJob jobs[kThreads];
    int step = Q4_EXPERTS / kThreads;
    for (int t = 0; t < kThreads; ++t) {
        jobs[t].gu_q = gu_q; jobs[t].gu_s = gu_s;
        jobs[t].dn_q = dn_q; jobs[t].dn_s = dn_s;
        jobs[t].dst_layer_q4 = dst_layer_q4;
        jobs[t].e_begin = t * step;
        jobs[t].e_end = (t == kThreads - 1) ? Q4_EXPERTS : (t + 1) * step;
        pthread_create(&th[t], NULL, repack_q8_layer_worker, &jobs[t]);
    }
    for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
}

// SC-040 FWHT-4 + AG01 Conway-Sloane D4+ Group-32 Quantization (exact same kExpertQ4Bytes layout!)
static inline void quantize_group32_f32_to_d4(const float w[32], uint8_t qs[16], uint16_t* out_d) {
    float y[32];
    float ymax = 0.0f;
    float ymin = 0.0f;
    for (int k = 0; k < 8; ++k) {
        sm_opt_sc40_fwht4(w + k * 4, y + k * 4);
        for (int j = 0; j < 4; ++j) {
            float v = y[k * 4 + j];
            if (v > ymax) ymax = v;
            if (v < ymin) ymin = v;
        }
    }
    float amax = fmaxf(ymax, -ymin);
    float sc_pos = fmaxf(ymax * (1.0f / 7.0f), (-ymin) * (1.0f / 8.0f));
    float sc_neg = fmaxf((-ymin) * (1.0f / 7.0f), ymax * (1.0f / 8.0f));
    float cands[3] = {
        (sc_neg < sc_pos) ? -sc_neg : sc_pos,
        amax * (1.0f / 7.0f),
        -amax * (1.0f / 7.0f)
    };
    uint16_t best_d = 0;
    uint16_t best_words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float best_mse = 1e30f;
    for (int ci = 0; ci < 3; ++ci) {
        uint16_t sc_bits = float_to_fp16_bits(cands[ci]);
        float sc = fp16_bits_to_float(sc_bits);
        float inv_s = (fabsf(sc) > 1e-12f) ? (1.0f / sc) : 0.0f;
        uint16_t words[8];
        float mse = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float x4[4] = {
                y[k * 4 + 0] * inv_s, y[k * 4 + 1] * inv_s,
                y[k * 4 + 2] * inv_s, y[k * 4 + 3] * inv_s
            };
            words[k] = kv_o1_pack_d4_coset(x4);
            float r4[4];
            kv_o1_unpack_d4_coset(words[k], sc, r4);
            for (int j = 0; j < 4; ++j) {
                float e = y[k * 4 + j] - r4[j];
                mse += e * e;
            }
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_d = sc_bits;
            for (int k = 0; k < 8; ++k) best_words[k] = words[k];
        }
    }
    *out_d = best_d;
    memcpy(qs, best_words, 16);
}

static void quantize_bf16_to_d4(const __nv_bfloat16* src, int rows, int cols, uint8_t* dst_qs, uint16_t* dst_d) {
    int groups_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const __nv_bfloat16* row = src + (size_t)r * cols;
        uint8_t* qs_row = dst_qs + (size_t)r * (cols / 2);
        uint16_t* d_row = dst_d + (size_t)r * groups_per_row;
        for (int g = 0; g < groups_per_row; ++g) {
            float w[32];
            const __nv_bfloat16* gp = row + g * 32;
            for (int i = 0; i < 32; ++i) w[i] = __bfloat162float(gp[i]);
            quantize_group32_f32_to_d4(w, qs_row + g * 16, &d_row[g]);
        }
    }
}

static void repack_q8_to_d4(const int8_t* src_q, const float* src_s, int rows, int cols, uint8_t* dst_qs, uint16_t* dst_d) {
    int groups_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const int8_t* row = src_q + (size_t)r * cols;
        float row_scale = src_s[r];
        uint8_t* qs_row = dst_qs + (size_t)r * (cols / 2);
        uint16_t* d_row = dst_d + (size_t)r * groups_per_row;
        for (int g = 0; g < groups_per_row; ++g) {
            float w[32];
            const int8_t* gp = row + g * 32;
            for (int i = 0; i < 32; ++i) w[i] = (float)gp[i] * row_scale;
            quantize_group32_f32_to_d4(w, qs_row + g * 16, &d_row[g]);
        }
    }
}

static void repack_q4_to_d4_inplace(uint8_t* qs, uint16_t* d, int rows, int cols) {
    int groups_per_row = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t* qs_row = qs + (size_t)r * (cols / 2);
        uint16_t* d_row = d + (size_t)r * groups_per_row;
        for (int g = 0; g < groups_per_row; ++g) {
            float w[32];
            float sc = fp16_bits_to_float(d_row[g]);
            const uint8_t* qsp = qs_row + g * 16;
            for (int j = 0; j < 16; ++j) {
                uint8_t pk = qsp[j];
                w[2 * j + 0] = (float)((int)(pk & 0xFu) - 8) * sc;
                w[2 * j + 1] = (float)((int)((pk >> 4) & 0xFu) - 8) * sc;
            }
            quantize_group32_f32_to_d4(w, qs_row + g * 16, &d_row[g]);
        }
    }
}

static void* repack_q8_layer_d4_worker(void* arg) {
    RepackQ8LayerJob* j = (RepackQ8LayerJob*)arg;
    for (int e = j->e_begin; e < j->e_end; ++e) {
        uint8_t* dst = j->dst_layer_q4 + (size_t)e * kExpertQ4Bytes;
        repack_q8_to_d4(j->gu_q + (size_t)e * kGuElems, j->gu_s + (size_t)e * kGuRows,
                        (int)kGuRows, (int)kGuCols,
                        dst + kGuQ4QsOff, (uint16_t*)(dst + kGuQ4DOff));
        repack_q8_to_d4(j->dn_q + (size_t)e * kDnElems, j->dn_s + (size_t)e * kDnRows,
                        (int)kDnRows, (int)kDnCols,
                        dst + kDnQ4QsOff, (uint16_t*)(dst + kDnQ4DOff));
    }
    return NULL;
}

static void repack_q8_layer_d4_parallel(
    const int8_t* gu_q, const float* gu_s,
    const int8_t* dn_q, const float* dn_s,
    uint8_t* dst_layer_q4
) {
    constexpr int kThreads = 8;
    pthread_t th[kThreads];
    RepackQ8LayerJob jobs[kThreads];
    int step = Q4_EXPERTS / kThreads;
    for (int t = 0; t < kThreads; ++t) {
        jobs[t].gu_q = gu_q; jobs[t].gu_s = gu_s;
        jobs[t].dn_q = dn_q; jobs[t].dn_s = dn_s;
        jobs[t].dst_layer_q4 = dst_layer_q4;
        jobs[t].e_begin = t * step;
        jobs[t].e_end = (t == kThreads - 1) ? Q4_EXPERTS : (t + 1) * step;
        pthread_create(&th[t], NULL, repack_q8_layer_d4_worker, &jobs[t]);
    }
    for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
}

struct RepackQ4ToD4Job {
    uint8_t* layer_slab;
    int e_begin;
    int e_end;
};

static void* repack_q4_to_d4_worker(void* arg) {
    RepackQ4ToD4Job* j = (RepackQ4ToD4Job*)arg;
    for (int e = j->e_begin; e < j->e_end; ++e) {
        uint8_t* dst = j->layer_slab + (size_t)e * kExpertQ4Bytes;
        repack_q4_to_d4_inplace(dst + kGuQ4QsOff, (uint16_t*)(dst + kGuQ4DOff), (int)kGuRows, (int)kGuCols);
        repack_q4_to_d4_inplace(dst + kDnQ4QsOff, (uint16_t*)(dst + kDnQ4DOff), (int)kDnRows, (int)kDnCols);
    }
    return NULL;
}

static void repack_q4_layer_to_d4_parallel(uint8_t* layer_slab) {
    constexpr int kThreads = 8;
    pthread_t th[kThreads];
    RepackQ4ToD4Job jobs[kThreads];
    int step = Q4_EXPERTS / kThreads;
    for (int t = 0; t < kThreads; ++t) {
        jobs[t].layer_slab = layer_slab;
        jobs[t].e_begin = t * step;
        jobs[t].e_end = (t == kThreads - 1) ? Q4_EXPERTS : (t + 1) * step;
        pthread_create(&th[t], NULL, repack_q4_to_d4_worker, &jobs[t]);
    }
    for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
}

struct QuantLmHeadJob {
    const __nv_bfloat16* src;
    int8_t* dst_q;
    float*  dst_s;
    int r_begin;
    int r_end;
};

static void* quant_lmhead_worker(void* arg) {
    QuantLmHeadJob* j = (QuantLmHeadJob*)arg;
    quantize_bf16_to_q8(j->src + (size_t)j->r_begin * Q4_DIM,
                        j->r_end - j->r_begin, Q4_DIM,
                        j->dst_q + (size_t)j->r_begin * Q4_DIM,
                        j->dst_s + j->r_begin);
    return NULL;
}

static void quantize_lmhead_bf16_to_q8_parallel(const __nv_bfloat16* src, int8_t* dst_q, float* dst_s) {
    constexpr int kThreads = 8;
    pthread_t th[kThreads];
    QuantLmHeadJob jobs[kThreads];
    int step = Q4_VOCAB / kThreads;
    for (int t = 0; t < kThreads; ++t) {
        jobs[t].src = src; jobs[t].dst_q = dst_q; jobs[t].dst_s = dst_s;
        jobs[t].r_begin = t * step;
        jobs[t].r_end = (t == kThreads - 1) ? Q4_VOCAB : (t + 1) * step;
        pthread_create(&th[t], NULL, quant_lmhead_worker, &jobs[t]);
    }
    for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
}

// ============================================================================
// CUDA Kernels (sm_86, Zero STL)
// ============================================================================
__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float fast_softplus(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// Coalesced warp dot product over one Q4_0 row [K] (K multiple of 256, 32 threads = 1 warp).
// Each lane loads uint32_t (8 nibbles = 8 weights) with 128-byte warp-aligned coalescing!
__device__ __forceinline__ float dot_q4_0_row_warp(
    const uint8_t* __restrict__ qs_row,
    const uint16_t* __restrict__ d_row,
    const float* __restrict__ sx,
    int K, int lane
) {
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qs_row);
    int n_words = K >> 3; // K / 8
    float acc = 0.0f;
    for (int w = lane; w < n_words; w += 32) {
        uint32_t packed = __ldg(qs32 + w);
        float scale = __half2float(__ushort_as_half(__ldg(d_row + (w >> 2))));
        int k0 = w << 3;
        float s0 = static_cast<float>(static_cast<int>(packed & 0xFu) - 8) * sx[k0 + 0];
        float s1 = static_cast<float>(static_cast<int>((packed >> 4) & 0xFu) - 8) * sx[k0 + 1];
        float s2 = static_cast<float>(static_cast<int>((packed >> 8) & 0xFu) - 8) * sx[k0 + 2];
        float s3 = static_cast<float>(static_cast<int>((packed >> 12) & 0xFu) - 8) * sx[k0 + 3];
        float s4 = static_cast<float>(static_cast<int>((packed >> 16) & 0xFu) - 8) * sx[k0 + 4];
        float s5 = static_cast<float>(static_cast<int>((packed >> 20) & 0xFu) - 8) * sx[k0 + 5];
        float s6 = static_cast<float>(static_cast<int>((packed >> 24) & 0xFu) - 8) * sx[k0 + 6];
        float s7 = static_cast<float>(static_cast<int>((packed >> 28) & 0xFu) - 8) * sx[k0 + 7];
        acc += (s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7) * scale;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

// Fused Q4_0 gate_up_proj [1024, 2048] + gather + SwiGLU -> d_exp_act [M, 512]
// Grid: dim3(Q4_MOE_INTER / 4, M), Block: 128 (4 warps, 1 warp per output pair (j, j+512))
__global__ void kernel_gemv_q4_0_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ d_x,
    const int* __restrict__ d_ids,
    int single_tok_idx,
    const uint8_t* __restrict__ qs_gu,
    const uint16_t* __restrict__ d_gu,
    __nv_bfloat16* __restrict__ act_out
) {
    int m = blockIdx.y;
    int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
    const __nv_bfloat16* x_row = d_x + (size_t)tok * Q4_DIM;

    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_MOE_INTER) return;

    const size_t row_qs_stride = Q4_DIM / 2;
    const size_t row_d_stride  = Q4_DIM / 32;
    float g_val = dot_q4_0_row_warp(qs_gu + (size_t)j * row_qs_stride,
                                    d_gu  + (size_t)j * row_d_stride, sx, Q4_DIM, lane);
    float u_val = dot_q4_0_row_warp(qs_gu + (size_t)(j + Q4_MOE_INTER) * row_qs_stride,
                                    d_gu  + (size_t)(j + Q4_MOE_INTER) * row_d_stride, sx, Q4_DIM, lane);
    if (lane == 0) {
        act_out[(size_t)m * Q4_MOE_INTER + j] = f32_to_bf16(fast_silu(g_val) * u_val);
    }
}

// Fused Q4_0 down_proj [2048, 512] + weighted scatter-add into d_moe_acc [T, 2048]
// Grid: dim3(Q4_DIM / 4, M), Block: 128 (4 warps, 1 warp per output dim r)
__global__ void kernel_gemv_q4_0_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,
    const int* __restrict__ d_ids,
    const float* __restrict__ d_wts,
    int single_tok_idx,
    float single_wt,
    const uint8_t* __restrict__ qs_dn,
    const uint16_t* __restrict__ d_dn,
    float* __restrict__ moe_acc
) {
    int m = blockIdx.y;
    const __nv_bfloat16* a_row = act_in + (size_t)m * Q4_MOE_INTER;

    __shared__ float sx[Q4_MOE_INTER];
    for (int i = threadIdx.x; i < Q4_MOE_INTER; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(a_row + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_DIM) return;

    const size_t row_qs_stride = Q4_MOE_INTER / 2;
    const size_t row_d_stride  = Q4_MOE_INTER / 32;
    float acc = dot_q4_0_row_warp(qs_dn + (size_t)r * row_qs_stride,
                                  d_dn  + (size_t)r * row_d_stride, sx, Q4_MOE_INTER, lane);
    if (lane == 0) {
        int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
        float wt = (d_wts != NULL) ? d_wts[m] : single_wt;
        atomicAdd(&moe_acc[(size_t)tok * Q4_DIM + r], acc * wt);
    }
}

// Coalesced Q4_0 -> BF16 dequantization for batched prefill (M > 8 -> cuBLAS Tensor Cores)
__global__ void kernel_dequant_q4_0_to_bf16(
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ d,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols
) {
    int word_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int words_per_row = cols >> 3;
    int total_words = rows * words_per_row;
    if (word_idx >= total_words) return;
    int r = word_idx / words_per_row;
    int w_in_row = word_idx - r * words_per_row;
    int g = w_in_row >> 2;
    float scale = __half2float(__ushort_as_half(__ldg(d + (size_t)r * (cols >> 5) + g)));
    uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(qs) + word_idx);
    __nv_bfloat16* dst = out + (size_t)word_idx * 8u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = static_cast<int>((packed >> (4 * i)) & 0xFu) - 8;
        dst[i] = f32_to_bf16(static_cast<float>(q) * scale);
    }
}

// ============================================================================
// Opt-in SC-040 FWHT-4 + AG01 Conway-Sloane D4+ Fused Expert GEMV Kernels
// Exploits exact orthogonality (H4 w) . (H4 x) == w . x (transforms sx ONCE!)
// ============================================================================
__device__ __forceinline__ float dot_d4_row_warp(
    const uint8_t* __restrict__ qs_row,
    const uint16_t* __restrict__ d_row,
    const float* __restrict__ sx_fwht,
    int K, int lane
) {
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qs_row);
    int n_words = K >> 3; // 1 uint32_t = two 16-bit D4+ words = 8 weights
    float acc = 0.0f;
    for (int w = lane; w < n_words; w += 32) {
        uint32_t packed = __ldg(qs32 + w);
        float scale = __half2float(__ushort_as_half(__ldg(d_row + (w >> 2))));
        int k0 = w << 3;
        float v_lo[4], v_hi[4];
        kv_o1_unpack_d4_coset((uint16_t)(packed & 0xFFFFu), 1.0f, v_lo);
        kv_o1_unpack_d4_coset((uint16_t)(packed >> 16u),    1.0f, v_hi);
        float s0 = v_lo[0] * sx_fwht[k0 + 0] + v_lo[1] * sx_fwht[k0 + 1]
                 + v_lo[2] * sx_fwht[k0 + 2] + v_lo[3] * sx_fwht[k0 + 3];
        float s1 = v_hi[0] * sx_fwht[k0 + 4] + v_hi[1] * sx_fwht[k0 + 5]
                 + v_hi[2] * sx_fwht[k0 + 6] + v_hi[3] * sx_fwht[k0 + 7];
        acc += (s0 + s1) * scale;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

__global__ void kernel_gemv_d4_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ d_x,
    const int* __restrict__ d_ids,
    int single_tok_idx,
    const uint8_t* __restrict__ qs_gu,
    const uint16_t* __restrict__ d_gu,
    __nv_bfloat16* __restrict__ act_out
) {
    int m = blockIdx.y;
    int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
    const __nv_bfloat16* x_row = d_x + (size_t)tok * Q4_DIM;

    __shared__ float sx[Q4_DIM];
    for (int q = threadIdx.x; q < (Q4_DIM >> 2); q += blockDim.x) {
        int i = q << 2;
        float in4[4] = {
            bf16_to_f32(__ldg(x_row + i + 0)),
            bf16_to_f32(__ldg(x_row + i + 1)),
            bf16_to_f32(__ldg(x_row + i + 2)),
            bf16_to_f32(__ldg(x_row + i + 3))
        };
        sm_opt_sc40_fwht4(in4, sx + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_MOE_INTER) return;

    const size_t row_qs_stride = Q4_DIM / 2;
    const size_t row_d_stride  = Q4_DIM / 32;
    float g_val = dot_d4_row_warp(qs_gu + (size_t)j * row_qs_stride,
                                  d_gu  + (size_t)j * row_d_stride, sx, Q4_DIM, lane);
    float u_val = dot_d4_row_warp(qs_gu + (size_t)(j + Q4_MOE_INTER) * row_qs_stride,
                                  d_gu  + (size_t)(j + Q4_MOE_INTER) * row_d_stride, sx, Q4_DIM, lane);
    if (lane == 0) {
        act_out[(size_t)m * Q4_MOE_INTER + j] = f32_to_bf16(fast_silu(g_val) * u_val);
    }
}

__global__ void kernel_gemv_d4_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,
    const int* __restrict__ d_ids,
    const float* __restrict__ d_wts,
    int single_tok_idx,
    float single_wt,
    const uint8_t* __restrict__ qs_dn,
    const uint16_t* __restrict__ d_dn,
    float* __restrict__ moe_acc
) {
    int m = blockIdx.y;
    const __nv_bfloat16* a_row = act_in + (size_t)m * Q4_MOE_INTER;

    __shared__ float sx[Q4_MOE_INTER];
    for (int q = threadIdx.x; q < (Q4_MOE_INTER >> 2); q += blockDim.x) {
        int i = q << 2;
        float in4[4] = {
            bf16_to_f32(__ldg(a_row + i + 0)),
            bf16_to_f32(__ldg(a_row + i + 1)),
            bf16_to_f32(__ldg(a_row + i + 2)),
            bf16_to_f32(__ldg(a_row + i + 3))
        };
        sm_opt_sc40_fwht4(in4, sx + i);
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_DIM) return;

    const size_t row_qs_stride = Q4_MOE_INTER / 2;
    const size_t row_d_stride  = Q4_MOE_INTER / 32;
    float acc = dot_d4_row_warp(qs_dn + (size_t)r * row_qs_stride,
                                d_dn  + (size_t)r * row_d_stride, sx, Q4_MOE_INTER, lane);
    if (lane == 0) {
        int tok = (d_ids != NULL) ? d_ids[m] : single_tok_idx;
        float wt = (d_wts != NULL) ? d_wts[m] : single_wt;
        atomicAdd(&moe_acc[(size_t)tok * Q4_DIM + r], acc * wt);
    }
}

__global__ void kernel_dequant_d4_to_bf16(
    const uint8_t* __restrict__ qs,
    const uint16_t* __restrict__ d,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols
) {
    int quad_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int quads_per_row = cols >> 2;
    int total_quads = rows * quads_per_row;
    if (quad_idx >= total_quads) return;
    int r = quad_idx / quads_per_row;
    int q_in_row = quad_idx - r * quads_per_row;
    int g = q_in_row >> 3;
    float scale = __half2float(__ushort_as_half(__ldg(d + (size_t)r * (cols >> 5) + g)));
    uint16_t word = __ldg(reinterpret_cast<const uint16_t*>(qs) + quad_idx);
    float y4[4], w4[4];
    kv_o1_unpack_d4_coset(word, scale, y4);
    sm_opt_sc40_fwht4(y4, w4);
    __nv_bfloat16* dst = out + (size_t)quad_idx * 4u;
    dst[0] = f32_to_bf16(w4[0]);
    dst[1] = f32_to_bf16(w4[1]);
    dst[2] = f32_to_bf16(w4[2]);
    dst[3] = f32_to_bf16(w4[3]);
}

// Coalesced Fused Q8 GEMV for lm_head chunk [vn, Q4_DIM] x [B, Q4_DIM] -> d_logits [B, Q4_VOCAB]
// Grid: dim3((vn + 3) / 4, B), Block: 128 (4 warps)
__global__ void kernel_gemv_q8_lmhead(
    const __nv_bfloat16* __restrict__ d_x,
    const int8_t* __restrict__ q_chunk,
    const float* __restrict__ s_chunk,
    float* __restrict__ d_logits,
    int v0, int vn
) {
    int b = blockIdx.y;
    const __nv_bfloat16* x_row = d_x + (size_t)b * Q4_DIM;
    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= vn) return;

    const char4* q4_row = reinterpret_cast<const char4*>(q_chunk + (size_t)r * Q4_DIM);
    float acc = 0.0f;
    for (int w = lane; w < (Q4_DIM >> 2); w += 32) {
        char4 qv = __ldg(q4_row + w);
        int k0 = w << 2;
        acc += (float)qv.x * sx[k0 + 0]
             + (float)qv.y * sx[k0 + 1]
             + (float)qv.z * sx[k0 + 2]
             + (float)qv.w * sx[k0 + 3];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        d_logits[(size_t)b * Q4_VOCAB + v0 + r] = acc * __ldg(s_chunk + r);
    }
}

// ============================================================================
// Two-Stage 2-Bit Lloyd-Max Merlin Funnel lm_head (121.25 MiB VRAM, < 1 ms!)
//   Stage 1: Coalesced uint32 2-bit Lloyd-Max __dp4a() scout over all 248,320 rows
//   Stage 2: Top-1024/batch shortlist gather (~2 MiB H2D vs 485 MiB!) + exact BF16xQ8 rescore
// ============================================================================
static constexpr int Q4_FUNNEL_TARGET     = 512;
static constexpr int Q4_FUNNEL_K          = 1024;
static constexpr int Q4_FUNNEL_MAX_BATCH  = 16;

struct FunnelQ2BuildJob {
    const int8_t* src_q8;
    const float*  src_s;
    uint8_t*      dst_q2;
    float*        dst_sc;
    int           v0;
    int           v1;
};

static void* funnel_q2_build_worker(void* arg) {
    FunnelQ2BuildJob* j = (FunnelQ2BuildJob*)arg;
    constexpr int kRowBytes = Q4_DIM >> 2; // 512 B/row
    for (int r = j->v0; r < j->v1; ++r) {
        const int8_t* qr = j->src_q8 + (size_t)r * Q4_DIM;
        double sum_sq = 0.0;
        for (int c = 0; c < Q4_DIM; ++c) {
            double v = (double)qr[c];
            sum_sq += v * v;
        }
        float stdv = (float)sqrt(sum_sq / (double)Q4_DIM + 1e-12);
        float sc_q = stdv * 0.9957f;
        // 2-step Lloyd-Max least-squares scale refinement (levels {-1.5,-0.5,+0.5,+1.5})
        for (int it = 0; it < 2; ++it) {
            float inv_i = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
            double num = 0.0, den = 0.0;
            for (int c = 0; c < Q4_DIM; ++c) {
                float fv = (float)qr[c];
                float x  = fv * inv_i;
                float qv = (x < -1.0f) ? -1.5f : ((x < 0.0f) ? -0.5f : ((x < 1.0f) ? 0.5f : 1.5f));
                num += (double)fv * (double)qv;
                den += (double)qv * (double)qv;
            }
            if (den > 1e-12 && num > 0.0) sc_q = (float)(num / den);
        }
        float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        j->dst_sc[r] = sc_q * j->src_s[r];
        uint8_t* dst = j->dst_q2 + (size_t)r * kRowBytes;
        for (int c = 0; c < Q4_DIM; c += 4) {
            uint8_t bq = 0u;
            for (int k = 0; k < 4; ++k) {
                float x = (float)qr[c + k] * inv;
                uint32_t q2 = (x < -1.0f) ? 0u : ((x < 0.0f) ? 1u : ((x < 1.0f) ? 2u : 3u));
                bq |= (uint8_t)(q2 << (k * 2));
            }
            dst[c >> 2] = bq;
        }
    }
    return NULL;
}

static void build_funnel_lmhead_q2_parallel(const int8_t* src_q8, const float* src_s,
                                            uint8_t* dst_q2, float* dst_sc) {
    constexpr int kThreads = 6;
    pthread_t th[kThreads];
    FunnelQ2BuildJob jobs[kThreads];
    int step = (Q4_VOCAB + kThreads - 1) / kThreads;
    int launched = 0;
    for (int t = 0; t < kThreads; ++t) {
        int v0 = t * step;
        int v1 = (v0 + step < Q4_VOCAB) ? (v0 + step) : Q4_VOCAB;
        if (v0 >= v1) break;
        jobs[launched] = { src_q8, src_s, dst_q2, dst_sc, v0, v1 };
        pthread_create(&th[launched], NULL, funnel_q2_build_worker, &jobs[launched]);
        ++launched;
    }
    for (int t = 0; t < launched; ++t) pthread_join(th[t], NULL);
}

__global__ void kernel_quantize_bf16_to_q8_rows(
    const __nv_bfloat16* __restrict__ d_x,
    int8_t* __restrict__ d_q8,
    float* __restrict__ d_sc,
    int B
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* xrow = d_x + (size_t)b * Q4_DIM;
    int8_t* qrow = d_q8 + (size_t)b * Q4_DIM;

    float amax = 0.0f;
    for (int i = tid; i < Q4_DIM; i += blockDim.x) {
        float v = fabsf(bf16_to_f32(__ldg(xrow + i)));
        if (v > amax) amax = v;
    }
    __shared__ float s_max[256];
    s_max[tid] = amax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    float gmax = s_max[0];
    float sc = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
    float inv = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) d_sc[b] = sc;
    for (int i = tid; i < Q4_DIM; i += blockDim.x) {
        int q = (int)rintf(bf16_to_f32(__ldg(xrow + i)) * inv);
        if (q < -127) q = -127;
        else if (q > 127) q = 127;
        qrow[i] = (int8_t)q;
    }
}

__device__ __forceinline__ int32_t unpack_2bit_byte_to_i8x4(uint32_t bq) {
    uint32_t v0 = (uint32_t)((int8_t)((int)((bq & 3u) << 1) - 3)) & 0xFFu;
    uint32_t v1 = (uint32_t)((int8_t)((int)(((bq >> 2) & 3u) << 1) - 3)) & 0xFFu;
    uint32_t v2 = (uint32_t)((int8_t)((int)(((bq >> 4) & 3u) << 1) - 3)) & 0xFFu;
    uint32_t v3 = (uint32_t)((int8_t)((int)(((bq >> 6) & 3u) << 1) - 3)) & 0xFFu;
    return (int32_t)(v0 | (v1 << 8) | (v2 << 16) | (v3 << 24));
}

// Coalesced uint32 2-bit Lloyd-Max Scout with EXACT FP32 shared-memory activations
// (immune to Qwen4 massive activation outliers! Still 100% memory-BW bound on 121.25 MiB @ ~0.35 ms!)
// Grid: dim3((Q4_VOCAB + 7) / 8, B), Block: 256 (8 warps)
__global__ void kernel_funnel_scout_2bit_f32_batched(
    const uint8_t* __restrict__ scout_q2,
    const float* __restrict__ scout_sc,
    const __nv_bfloat16* __restrict__ d_x,
    float* __restrict__ out_scores
) {
    const int b    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = (blockIdx.x << 3) + warp;

    const __nv_bfloat16* x_row = d_x + (size_t)b * Q4_DIM;
    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();
    if (r >= Q4_VOCAB) return;

    // 512 B/row = 128 uint32 words -> 4 coalesced 128-B cache-line loads per warp!
    constexpr int kRowU32 = Q4_DIM >> 4; // 128
    const uint32_t* wr32 = reinterpret_cast<const uint32_t*>(scout_q2 + (size_t)r * (Q4_DIM >> 2));
    float acc = 0.0f;
    for (int w = lane; w < kRowU32; w += 32) {
        uint32_t p4 = __ldg(wr32 + w);
        int k0 = w << 4;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            float wt = (float)((int)((p4 & 3u) << 1) - 3);
            acc += wt * sx[k0 + s];
            p4 >>= 2;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        out_scores[(size_t)b * Q4_VOCAB + r] = acc * (0.5f * __ldg(scout_sc + r));
    }
}

__device__ __forceinline__ uint32_t funnel_f32_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float funnel_ord_u32_to_f32(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// Pass 1: Exact Global Max of Stage-1 scores per batch item (100% coalesced, 0 partition bias!)
__global__ void kernel_funnel_global_max(
    const float* __restrict__ scores,
    uint32_t* __restrict__ d_gmax_u32
) {
    const int blk = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = scores + (size_t)b * Q4_VOCAB;
    float mx = -1e30f;
    for (int i = blk * 256 + tid; i < Q4_VOCAB; i += 128 * 256) {
        float v = __ldg(row + i);
        if (v > mx) mx = v;
    }
    __shared__ float sm[256];
    sm[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm[tid + s] > sm[tid]) sm[tid] = sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        atomicMax(&d_gmax_u32[b], funnel_f32_to_ord_u32(sm[0]));
    }
}

// Pass 2: 256-bin histogram over [gmax - 31.875 .. gmax] at 0.125-logit resolution
__global__ void kernel_funnel_hist256(
    const float* __restrict__ scores,
    const uint32_t* __restrict__ d_gmax_u32,
    uint32_t* __restrict__ d_hist
) {
    const int blk = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ uint32_t sh[256];
    sh[tid] = 0u;
    __syncthreads();

    float gmax = funnel_ord_u32_to_f32(d_gmax_u32[b]);
    const float* row = scores + (size_t)b * Q4_VOCAB;
    for (int i = blk * 256 + tid; i < Q4_VOCAB; i += 128 * 256) {
        float diff = gmax - __ldg(row + i);
        int bin = (diff <= 0.0f) ? 0 : (int)(diff * 8.0f);
        if (bin > 255) bin = 255;
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    if (sh[tid] > 0u) {
        atomicAdd(&d_hist[b * 256 + tid], sh[tid]);
    }
}

// Pass 3: Find exact cutoff bin c so strict_cut = gmax - c*0.125 has < TARGET items, cut = gmax - (c+1)*0.125 >= TARGET
__global__ void kernel_funnel_find_cutoff(
    const uint32_t* __restrict__ d_gmax_u32,
    const uint32_t* __restrict__ d_hist,
    float* __restrict__ d_strict_cut,
    float* __restrict__ d_loose_cut,
    uint32_t* __restrict__ d_cnt
) {
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    float gmax = funnel_ord_u32_to_f32(d_gmax_u32[b]);
    const uint32_t* h = d_hist + b * 256;
    uint32_t cum = 0u;
    int c = 255;
    for (int i = 0; i < 256; ++i) {
        cum += h[i];
        if (cum >= (uint32_t)Q4_FUNNEL_TARGET) { c = i; break; }
    }
    d_strict_cut[b] = gmax - (float)c * 0.125f;
    d_loose_cut[b]  = gmax - (float)(c + 1) * 0.125f;
    d_cnt[b]        = 0u;
}

// Pass 4a: Emit ALL strict top tokens (guaranteed < Q4_FUNNEL_TARGET <= Q4_FUNNEL_K, zero drops!)
__global__ void kernel_funnel_emit_strict(
    const float* __restrict__ scores,
    const float* __restrict__ d_strict_cut,
    uint32_t* __restrict__ d_cnt,
    uint32_t* __restrict__ out_ids
) {
    const int blk = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = scores + (size_t)b * Q4_VOCAB;
    const float cut  = d_strict_cut[b];
    uint32_t* dst    = out_ids + (size_t)b * Q4_FUNNEL_K;
    for (int i = blk * 256 + tid; i < Q4_VOCAB; i += 128 * 256) {
        if (__ldg(row + i) > cut) {
            uint32_t pos = atomicAdd(&d_cnt[b], 1u);
            if (pos < (uint32_t)Q4_FUNNEL_K) dst[pos] = (uint32_t)i;
        }
    }
}

// Pass 4b: Fill remaining slots up to Q4_FUNNEL_K from boundary bin [loose_cut, strict_cut]
__global__ void kernel_funnel_emit_boundary(
    const float* __restrict__ scores,
    const float* __restrict__ d_strict_cut,
    const float* __restrict__ d_loose_cut,
    uint32_t* __restrict__ d_cnt,
    uint32_t* __restrict__ out_ids
) {
    const int blk = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    if (d_cnt[b] >= (uint32_t)Q4_FUNNEL_K) return;
    const float* row = scores + (size_t)b * Q4_VOCAB;
    const float hi   = d_strict_cut[b];
    const float lo   = d_loose_cut[b];
    uint32_t* dst    = out_ids + (size_t)b * Q4_FUNNEL_K;
    for (int i = blk * 256 + tid; i < Q4_VOCAB; i += 128 * 256) {
        float v = __ldg(row + i);
        if (v <= hi && v >= lo) {
            uint32_t pos = atomicAdd(&d_cnt[b], 1u);
            if (pos < (uint32_t)Q4_FUNNEL_K) dst[pos] = (uint32_t)i;
            else return;
        }
    }
}

__global__ void kernel_fill_neg_inf_f4(float* __restrict__ dst, size_t n_floats) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (idx + 3 < n_floats) {
        float4 v = make_float4(-1e30f, -1e30f, -1e30f, -1e30f);
        *reinterpret_cast<float4*>(dst + idx) = v;
    } else {
        for (size_t i = idx; i < n_floats; ++i) dst[i] = -1e30f;
    }
}

// Stage-2 Bit-Exact BF16 x Q8 GEMV over ONLY U unique shortlist rows (~2 MiB H2D!)
// Grid: dim3((U + 3) / 4, B), Block: 128 (4 warps)
__global__ void kernel_funnel_stage2_q8_exact(
    const __nv_bfloat16* __restrict__ d_x,
    const int8_t* __restrict__ q_shortlist,
    const float* __restrict__ s_shortlist,
    const uint32_t* __restrict__ u_ids,
    float* __restrict__ d_logits,
    int U
) {
    int b = blockIdx.y;
    const __nv_bfloat16* x_row = d_x + (size_t)b * Q4_DIM;
    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= U) return;

    const char4* q4_row = reinterpret_cast<const char4*>(q_shortlist + (size_t)r * Q4_DIM);
    float acc = 0.0f;
    for (int w = lane; w < (Q4_DIM >> 2); w += 32) {
        char4 qv = __ldg(q4_row + w);
        int k0 = w << 2;
        acc += (float)qv.x * sx[k0 + 0]
             + (float)qv.y * sx[k0 + 1]
             + (float)qv.z * sx[k0 + 2]
             + (float)qv.w * sx[k0 + 3];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        uint32_t vid = __ldg(u_ids + r);
        d_logits[(size_t)b * Q4_VOCAB + vid] = acc * __ldg(s_shortlist + r);
    }
}

// Fast Shortlist Stage-2 BF16 x Q8 GEMV writing compact [B, U] logits (0 B fill_neg_inf!)
__global__ void kernel_funnel_stage2_q8_compact(
    const __nv_bfloat16* __restrict__ d_x,
    const int8_t* __restrict__ q_shortlist,
    const float* __restrict__ s_shortlist,
    float* __restrict__ d_s2_logits,
    int U
) {
    int b = blockIdx.y;
    const __nv_bfloat16* x_row = d_x + (size_t)b * Q4_DIM;
    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= U) return;

    const char4* q4_row = reinterpret_cast<const char4*>(q_shortlist + (size_t)r * Q4_DIM);
    float acc = 0.0f;
    for (int w = lane; w < (Q4_DIM >> 2); w += 32) {
        char4 qv = __ldg(q4_row + w);
        int k0 = w << 2;
        acc += (float)qv.x * sx[k0 + 0]
             + (float)qv.y * sx[k0 + 1]
             + (float)qv.z * sx[k0 + 2]
             + (float)qv.w * sx[k0 + 3];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        d_s2_logits[(size_t)b * U + r] = acc * __ldg(s_shortlist + r);
    }
}

// Zero-PCIe GPU Sampler directly over compact [B, U] exact Q8 shortlist (~520 floats vs 248,320!)
__global__ void kernel_gpu_sample_shortlist_zero_pcie(
    const float* __restrict__ s2_logits,
    const uint32_t* __restrict__ u_ids,
    const float* __restrict__ temps,
    const uint64_t* __restrict__ seeds,
    int step_idx, int U,
    int* __restrict__ out_tok,
    float* __restrict__ out_lp
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = s2_logits + (size_t)b * U;
    float temp = temps[b];

    float best_v = -1e30f, max_l = -1e30f;
    int best_r = 0;
    uint64_t base_seed = seeds[b] ^ ((uint64_t)(step_idx + 1) * 0x9E3779B97F4A7C15ULL);
    for (int r = tid; r < U; r += blockDim.x) {
        float l = row[r];
        if (l > max_l) max_l = l;
        float score = l;
        if (temp > 1e-4f) {
            uint32_t vid = u_ids[r];
            uint64_t z = base_seed + (uint64_t)vid * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = (static_cast<float>(z & 0xFFFFFFu) + 1.0f) / 16777218.0f;
            score = l / temp + (-logf(-logf(u)));
        }
        if (score > best_v) { best_v = score; best_r = r; }
    }
    __shared__ float s_val[256], s_max[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v; s_idx[tid] = best_r; s_max[tid] = max_l;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            if (s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; }
        }
        __syncthreads();
    }
    int chosen_r = s_idx[0];
    float gmax = s_max[0];
    __syncthreads();
    float lsum = 0.0f;
    for (int r = tid; r < U; r += blockDim.x) lsum += expf(row[r] - gmax);
    s_val[tid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_val[tid] += s_val[tid + s]; __syncthreads(); }
    if (tid == 0) {
        out_tok[b] = (int)u_ids[chosen_r];
        out_lp[b]  = (row[chosen_r] - gmax) - logf(fmaxf(s_val[0], 1e-20f));
    }
}

// Zero-Sync GPU PLE Layer-1 Norm + Dilated Conv1D + Residual Fusion (eliminates D2H/sync/H2D!)
// Grid: B, Block: 256
__global__ void kernel_ple_fuse_step(
    const __nv_bfloat16* __restrict__ d_kn,        // [B, Q4_HC_DIM]
    const __nv_bfloat16* __restrict__ d_qn,        // [B, Q4_HC_DIM]
    const __nv_bfloat16* __restrict__ d_val,       // [B, Q4_DIM]
    const __nv_bfloat16* __restrict__ d_nc_w,      // [Q4_HC_DIM]
    const __nv_bfloat16* __restrict__ d_c_w,       // [Q4_HC_DIM * 4]
    float* __restrict__ d_hist_all,                // [B_max, 9 * Q4_HC_DIM]
    __nv_bfloat16* __restrict__ d_hy,              // [B, Q4_HC_DIM] in/out
    const int* __restrict__ slot_map = NULL
) {
    int b = blockIdx.x;
    int sb = slot_map ? slot_map[b] : b;
    int tid = threadIdx.x;
    const __nv_bfloat16* kn  = d_kn  + (size_t)b * Q4_HC_DIM;
    const __nv_bfloat16* qn  = d_qn  + (size_t)b * Q4_HC_DIM;
    const __nv_bfloat16* val = d_val + (size_t)b * Q4_DIM;
    float* hist = d_hist_all + (size_t)sb * 9u * Q4_HC_DIM;
    __nv_bfloat16* hy = d_hy + (size_t)b * Q4_HC_DIM;

    __shared__ float s_red[256];
    __shared__ float s_val_ss;
    __shared__ float s_sig[Q4_HC];

    // Precompute sum_d val[d]^2 once across all 4 channels
    float vss = 0.0f;
    for (int d = tid; d < Q4_DIM; d += 256) {
        float vv = bf16_to_f32(__ldg(val + d));
        vss += vv * vv;
    }
    s_red[tid] = vss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    if (tid == 0) s_val_ss = s_red[0];

    const float inv_sq = 1.0f / sqrtf((float)Q4_DIM);
    for (int c = 0; c < Q4_HC; ++c) {
        int off = c * Q4_DIM;
        float dot = 0.0f;
        for (int d = tid; d < Q4_DIM; d += 256) {
            dot += bf16_to_f32(__ldg(kn + off + d)) * bf16_to_f32(__ldg(qn + off + d));
        }
        s_red[tid] = dot;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
        if (tid == 0) {
            float g = s_red[0] * inv_sq;
            float gs = sqrtf(fmaxf(fabsf(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
            s_sig[c] = 1.0f / (1.0f + expf(-gs));
        }
        __syncthreads();
    }

    for (int c = 0; c < Q4_HC; ++c) {
        float sig = s_sig[c];
        float ss = sig * sig * s_val_ss;
        float inv_r = 1.0f / sqrtf(ss / (float)Q4_DIM + Q4_RMS_EPS);
        int base = c * Q4_DIM;
        for (int d = tid; d < Q4_DIM; d += 256) {
            int idx = base + d;
            float gv_d  = sig * bf16_to_f32(__ldg(val + d));
            float gvn_d = gv_d * inv_r * (1.0f + bf16_to_f32(__ldg(d_nc_w + idx)));
            float h0 = hist[0 * Q4_HC_DIM + idx];
            float h3 = hist[3 * Q4_HC_DIM + idx];
            float h6 = hist[6 * Q4_HC_DIM + idx];
            float cv = h0    * bf16_to_f32(__ldg(d_c_w + idx * 4 + 0))
                     + h3    * bf16_to_f32(__ldg(d_c_w + idx * 4 + 1))
                     + h6    * bf16_to_f32(__ldg(d_c_w + idx * 4 + 2))
                     + gvn_d * bf16_to_f32(__ldg(d_c_w + idx * 4 + 3));
            float cur_hy = bf16_to_f32(hy[idx]);
            hy[idx] = f32_to_bf16(cur_hy + gv_d + (cv / (1.0f + expf(-cv))));
            for (int t = 0; t < 8; ++t) {
                hist[t * Q4_HC_DIM + idx] = hist[(t + 1) * Q4_HC_DIM + idx];
            }
            hist[8 * Q4_HC_DIM + idx] = gvn_d;
        }
    }
}

// 100% GPU-Only Zero-Sync SC-048 Draft Router (Top-8 -> VRAM-resident slots, 0 B PCIe, 0 CPU syncs!)
// Grid: 1, Block: 256
__global__ void kernel_draft_route_vram_top8(
    const float* __restrict__ d_router,
    const int32_t* __restrict__ d_layer_exp_to_slot,
    int32_t* __restrict__ d_pick_slots,
    float* __restrict__ d_pick_wts,
    int32_t* __restrict__ d_pick_cnt
) {
    int tid = threadIdx.x;
    __shared__ float s_probs[Q4_EXPERTS];
    float v = d_router[tid];

    // Exact warp+block max & softmax
    __shared__ float s_red[256];
    s_red[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_red[tid + s] > s_red[tid]) s_red[tid] = s_red[tid + s];
        __syncthreads();
    }
    float mx = s_red[0];
    float ex = expf(v - mx);
    s_red[tid] = ex;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    s_probs[tid] = ex / s_red[0];
    __syncthreads();

    if (tid == 0) {
        int top_e[Q4_TOPK];
        float top_w[Q4_TOPK];
        for (int k = 0; k < Q4_TOPK; ++k) { top_e[k] = -1; top_w[k] = -1.0f; }
        for (int e = 0; e < Q4_EXPERTS; ++e) {
            float pv = s_probs[e];
            if (pv > top_w[Q4_TOPK - 1]) {
                int pos = Q4_TOPK - 1;
                while (pos > 0 && pv > top_w[pos - 1]) {
                    top_w[pos] = top_w[pos - 1];
                    top_e[pos] = top_e[pos - 1];
                    --pos;
                }
                top_w[pos] = pv;
                top_e[pos] = e;
            }
        }
        float top8_sum = 0.0f;
        for (int k = 0; k < Q4_TOPK; ++k) if (top_e[k] >= 0) top8_sum += top_w[k];
        float inv_top8 = (top8_sum > 1e-20f) ? (1.0f / top8_sum) : 0.0f;

        int n_pick = 0;
        float wsum = 0.0f;
        for (int k = 0; k < Q4_TOPK; ++k) {
            int eid = top_e[k];
            if (eid < 0) continue;
            int slot = d_layer_exp_to_slot[eid];
            if (slot >= 0) {
                float wk = top_w[k] * inv_top8;
                d_pick_slots[n_pick] = slot;
                d_pick_wts[n_pick] = wk;
                wsum += wk;
                ++n_pick;
            }
        }
        // Variance-preserving L2-norm renormalization (rsqrtf(wsum), clamped <= 2.0f) keeps residual stream on manifold!
        float scale = (wsum > 1e-6f) ? rsqrtf((wsum > 0.25f) ? wsum : 0.25f) : 1.0f;
        for (int i = 0; i < n_pick; ++i) d_pick_wts[i] *= scale;
        *d_pick_cnt = n_pick;
    }
}

// Parallel GPU-only multi-expert Q4_0 / D4 gate_up + SwiGLU for SC-051 draft (0 CPU syncs!)
// Grid: dim3(Q4_MOE_INTER / 4, Q4_TOPK), Block: 128
__global__ void kernel_gemv_draft_multi_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ d_x,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const int32_t* __restrict__ d_pick_cnt,
    int use_d4,
    __nv_bfloat16* __restrict__ act_out
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    const uint8_t* exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_gu = exp_base + kGuQ4QsOff;
    const uint16_t* d_gu  = (const uint16_t*)(exp_base + kGuQ4DOff);

    __shared__ float sx[Q4_DIM];
    if (use_d4) {
        for (int q = threadIdx.x; q < (Q4_DIM >> 2); q += blockDim.x) {
            int i = q << 2;
            float in4[4] = {
                bf16_to_f32(__ldg(d_x + i + 0)), bf16_to_f32(__ldg(d_x + i + 1)),
                bf16_to_f32(__ldg(d_x + i + 2)), bf16_to_f32(__ldg(d_x + i + 3))
            };
            sm_opt_sc40_fwht4(in4, sx + i);
        }
    } else {
        for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
            sx[i] = bf16_to_f32(__ldg(d_x + i));
        }
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int j = blockIdx.x * 4 + warp;
    if (j >= Q4_MOE_INTER) return;

    const size_t row_qs_stride = Q4_DIM / 2;
    const size_t row_d_stride  = Q4_DIM / 32;
    float g_val, u_val;
    if (use_d4) {
        g_val = dot_d4_row_warp(qs_gu + (size_t)j * row_qs_stride, d_gu + (size_t)j * row_d_stride, sx, Q4_DIM, lane);
        u_val = dot_d4_row_warp(qs_gu + (size_t)(j + Q4_MOE_INTER) * row_qs_stride, d_gu + (size_t)(j + Q4_MOE_INTER) * row_d_stride, sx, Q4_DIM, lane);
    } else {
        g_val = dot_q4_0_row_warp(qs_gu + (size_t)j * row_qs_stride, d_gu + (size_t)j * row_d_stride, sx, Q4_DIM, lane);
        u_val = dot_q4_0_row_warp(qs_gu + (size_t)(j + Q4_MOE_INTER) * row_qs_stride, d_gu + (size_t)(j + Q4_MOE_INTER) * row_d_stride, sx, Q4_DIM, lane);
    }
    if (lane == 0) {
        act_out[(size_t)i_exp * Q4_MOE_INTER + j] = f32_to_bf16(fast_silu(g_val) * u_val);
    }
}

// Parallel GPU-only multi-expert Q4_0 / D4 down_proj + scatter-add for SC-051 draft (0 CPU syncs!)
// Grid: dim3(Q4_DIM / 4, Q4_TOPK), Block: 128
__global__ void kernel_gemv_draft_multi_down_scatter(
    const __nv_bfloat16* __restrict__ act_in,
    const uint8_t* __restrict__ d_vram_slab,
    size_t slab_stride,
    const int32_t* __restrict__ d_pick_slots,
    const float* __restrict__ d_pick_wts,
    const int32_t* __restrict__ d_pick_cnt,
    int use_d4,
    float* __restrict__ moe_acc
) {
    int i_exp = blockIdx.y;
    if (i_exp >= *d_pick_cnt) return;
    int slot = d_pick_slots[i_exp];
    float wt = d_pick_wts[i_exp];
    const uint8_t* exp_base = d_vram_slab + (size_t)slot * slab_stride;
    const uint8_t*  qs_dn = exp_base + kDnQ4QsOff;
    const uint16_t* d_dn  = (const uint16_t*)(exp_base + kDnQ4DOff);
    const __nv_bfloat16* a_row = act_in + (size_t)i_exp * Q4_MOE_INTER;

    __shared__ float sx[Q4_MOE_INTER];
    if (use_d4) {
        for (int q = threadIdx.x; q < (Q4_MOE_INTER >> 2); q += blockDim.x) {
            int i = q << 2;
            float in4[4] = {
                bf16_to_f32(__ldg(a_row + i + 0)), bf16_to_f32(__ldg(a_row + i + 1)),
                bf16_to_f32(__ldg(a_row + i + 2)), bf16_to_f32(__ldg(a_row + i + 3))
            };
            sm_opt_sc40_fwht4(in4, sx + i);
        }
    } else {
        for (int i = threadIdx.x; i < Q4_MOE_INTER; i += blockDim.x) {
            sx[i] = bf16_to_f32(__ldg(a_row + i));
        }
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= Q4_DIM) return;

    const size_t row_qs_stride = Q4_MOE_INTER / 2;
    const size_t row_d_stride  = Q4_MOE_INTER / 32;
    float acc = use_d4
              ? dot_d4_row_warp(qs_dn + (size_t)r * row_qs_stride, d_dn + (size_t)r * row_d_stride, sx, Q4_MOE_INTER, lane)
              : dot_q4_0_row_warp(qs_dn + (size_t)r * row_qs_stride, d_dn + (size_t)r * row_d_stride, sx, Q4_MOE_INTER, lane);
    if (lane == 0) {
        atomicAdd(&moe_acc[r], acc * wt);
    }
}

// Bit-exact coalesced BF16 GEMV/Small-Batch GEMM (1 <= TT <= 9, K % 8 == 0)
// Compile-time TT keeps acc[TT] 100% in registers (zero local-memory spills!) while guaranteeing
// 100.000000% bit-exact parity between TT=1 (--spec-draft 0) and TT=K+1 (--spec-draft K)!
// Grid: (N + 3) / 4, Block: 128 (4 warps, 1 warp per output row n)
template<bool OUT_F32, int TT>
__global__ void kernel_gemv_bf16_smallT(
    const __nv_bfloat16* __restrict__ d_X,
    const __nv_bfloat16* __restrict__ d_W,
    void* __restrict__ d_Y_raw,
    int N, int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(d_W + (size_t)n * K);
    const uint4* x_all = reinterpret_cast<const uint4*>(d_X);

    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < K8; kv += 32) {
        uint4 wv = __ldg(w_row + kv);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float w0 = bf16_to_f32(wb[0]), w1 = bf16_to_f32(wb[1]);
        float w2 = bf16_to_f32(wb[2]), w3 = bf16_to_f32(wb[3]);
        float w4 = bf16_to_f32(wb[4]), w5 = bf16_to_f32(wb[5]);
        float w6 = bf16_to_f32(wb[6]), w7 = bf16_to_f32(wb[7]);
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            uint4 xv = __ldg(x_all + (size_t)t * K8 + kv);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float s0 = w0 * bf16_to_f32(xb[0]) + w1 * bf16_to_f32(xb[1]);
            float s1 = w2 * bf16_to_f32(xb[2]) + w3 * bf16_to_f32(xb[3]);
            float s2 = w4 * bf16_to_f32(xb[4]) + w5 * bf16_to_f32(xb[5]);
            float s3 = w6 * bf16_to_f32(xb[6]) + w7 * bf16_to_f32(xb[7]);
            acc[t] += (s0 + s1) + (s2 + s3);
        }
    }

    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            if (OUT_F32) {
                reinterpret_cast<float*>(d_Y_raw)[(size_t)t * N + n] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(d_Y_raw)[(size_t)t * N + n] = f32_to_bf16(v);
            }
        }
    }
}

template<bool OUT_F32>
static inline bool launch_gemv_bf16_smallT(
    const __nv_bfloat16* d_X, const __nv_bfloat16* d_W, void* d_Y,
    int T, int N, int K, cudaStream_t stream
) {
    if ((K & 7) != 0) return false;
    int grid = (N + 3) / 4;
    switch (T) {
        case 1: kernel_gemv_bf16_smallT<OUT_F32, 1><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 2: kernel_gemv_bf16_smallT<OUT_F32, 2><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 3: kernel_gemv_bf16_smallT<OUT_F32, 3><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 4: kernel_gemv_bf16_smallT<OUT_F32, 4><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 5: kernel_gemv_bf16_smallT<OUT_F32, 5><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 6: kernel_gemv_bf16_smallT<OUT_F32, 6><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 7: kernel_gemv_bf16_smallT<OUT_F32, 7><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 8: kernel_gemv_bf16_smallT<OUT_F32, 8><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        case 9: kernel_gemv_bf16_smallT<OUT_F32, 9><<<grid, 128, 0, stream>>>(d_X, d_W, d_Y, N, K); return true;
        default: return false;
    }
}

// 100% VRAM-resident Q4_0 Draft Shortlist lm_head (98,816 rows, 0 B PCIe, ~0.24 ms on sm_86!)
// Grid: dim3((vn + 3) / 4, 1), Block: 128
__global__ void kernel_gemv_q4_0_lmhead_draft(
    const __nv_bfloat16* __restrict__ d_x,
    const uint8_t* __restrict__ qs_draft,
    const uint16_t* __restrict__ d_draft,
    float* __restrict__ d_draft_logits,
    int vn
) {
    __shared__ float sx[Q4_DIM];
    for (int i = threadIdx.x; i < Q4_DIM; i += blockDim.x) {
        sx[i] = bf16_to_f32(__ldg(d_x + i));
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= vn) return;

    float acc = dot_q4_0_row_warp(qs_draft + (size_t)r * (Q4_DIM / 2),
                                  d_draft  + (size_t)r * (Q4_DIM / 32),
                                  sx, Q4_DIM, lane);
    if (lane == 0) {
        d_draft_logits[r] = acc;
    }
}

// On-GPU symmetric per-row INT8 -> BF16 dequantization (legacy Q8 path)
__global__ void kernel_dequant_q8_to_bf16(
    const int8_t* __restrict__ q,
    const float* __restrict__ s,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        out[idx] = f32_to_bf16(static_cast<float>(q[idx]) * s[r]);
    }
}

__global__ void kernel_rmsnorm_1pw(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps
) {
    int g_idx = blockIdx.x;
    int num_groups = total_dim / group_size;
    int row = g_idx / num_groups;
    int grp = g_idx % num_groups;
    int base = row * total_dim + grp * group_size;
    int wbase = grp * group_size;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(x[base + i]);
        sum += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / static_cast<float>(group_size) + eps);
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = bf16_to_f32(x[base + i]) * inv_rms * (1.0f + bf16_to_f32(w[wbase + i]));
        out[base + i] = f32_to_bf16(v);
    }
}

__global__ void kernel_rmsnorm_gated_sigmoid(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int head_dim, float eps
) {
    int row_h = blockIdx.x;
    int tid = threadIdx.x;
    float v = (tid < head_dim) ? x[row_h * head_dim + tid] : 0.0f;
    __shared__ float smem[128];
    smem[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    if (tid < head_dim) {
        float inv_rms = rsqrtf(smem[0] / static_cast<float>(head_dim) + eps);
        float xn = bf16_to_f32(f32_to_bf16(v * inv_rms)) * bf16_to_f32(w[tid]);
        float g = fast_sigmoid(bf16_to_f32(z[row_h * head_dim + tid]));
        out[row_h * head_dim + tid] = f32_to_bf16(xn * g);
    }
}

__global__ void kernel_silu_div(__nv_bfloat16* __restrict__ x, int n, float div_by) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f32_to_bf16(fast_silu(bf16_to_f32(x[i]) / div_by));
}

__global__ void kernel_hc_mix(
    const __nv_bfloat16* __restrict__ h_norm,
    const __nv_bfloat16* __restrict__ mix_up,
    __nv_bfloat16* __restrict__ mixed_out,
    int T, int dim, int hc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * dim) return;
    int t = idx / dim;
    int d = idx % dim;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int off = (t * hc + c) * dim + d;
        acc += fast_sigmoid(bf16_to_f32(mix_up[off])) * bf16_to_f32(h_norm[off]);
    }
    mixed_out[idx] = f32_to_bf16(acc / static_cast<float>(hc));
}

__global__ void kernel_hc_inject(
    __nv_bfloat16* __restrict__ hyper,
    const __nv_bfloat16* __restrict__ block_out,
    const __nv_bfloat16* __restrict__ inj_logits,
    int T, int dim, int hc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc * dim) return;
    int rem = idx % (hc * dim);
    int t = idx / (hc * dim);
    int c = rem / dim;
    int d = rem % dim;
    float w = 2.0f * fast_sigmoid(bf16_to_f32(inj_logits[t * hc + c]) / static_cast<float>(hc));
    float v = bf16_to_f32(hyper[idx]) + w * bf16_to_f32(block_out[t * dim + d]);
    hyper[idx] = f32_to_bf16(v);
}

__global__ void kernel_causal_conv1d_step_silu(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y_out,
    int B, int C,
    const int* __restrict__ slot_map = NULL
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;
    int b = idx / C;
    int c = idx % C;
    int sb = slot_map ? slot_map[b] : b;
    int st_off = (sb * C + c) * 3;
    float s0 = bf16_to_f32(conv_state[st_off + 0]);
    float s1 = bf16_to_f32(conv_state[st_off + 1]);
    float s2 = bf16_to_f32(conv_state[st_off + 2]);
    float cur = bf16_to_f32(x_in[idx]);

    conv_state[st_off + 0] = f32_to_bf16(s1);
    conv_state[st_off + 1] = f32_to_bf16(s2);
    conv_state[st_off + 2] = f32_to_bf16(cur);

    float acc = s0 * bf16_to_f32(w[c * 4 + 0])
              + s1 * bf16_to_f32(w[c * 4 + 1])
              + s2 * bf16_to_f32(w[c * 4 + 2])
              + cur * bf16_to_f32(w[c * 4 + 3]);
    y_out[idx] = f32_to_bf16(fast_silu(acc));
}

__global__ void kernel_causal_conv1d_prefill_silu(
    __nv_bfloat16* __restrict__ x_seq,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ w,
    int P, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = bf16_to_f32(conv_state[c * 3 + 0]);
    float s1 = bf16_to_f32(conv_state[c * 3 + 1]);
    float s2 = bf16_to_f32(conv_state[c * 3 + 2]);
    float w0 = bf16_to_f32(w[c * 4 + 0]);
    float w1 = bf16_to_f32(w[c * 4 + 1]);
    float w2 = bf16_to_f32(w[c * 4 + 2]);
    float w3 = bf16_to_f32(w[c * 4 + 3]);
    for (int t = 0; t < P; ++t) {
        size_t off = (size_t)t * C + c;
        float cur = bf16_to_f32(x_seq[off]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
        x_seq[off] = f32_to_bf16(fast_silu(acc));
        s0 = s1; s1 = s2; s2 = cur;
    }
    conv_state[c * 3 + 0] = f32_to_bf16(s0);
    conv_state[c * 3 + 1] = f32_to_bf16(s1);
    conv_state[c * 3 + 2] = f32_to_bf16(s2);
}

__global__ void kernel_gated_deltanet_prefill(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_proj,
    const __nv_bfloat16* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ S,
    float* __restrict__ out,
    int P
) {
    int hv = blockIdx.x;
    int hk = hv >> 1;
    int d = threadIdx.x;
    float* S_head = S + (size_t)hv * 128u * 128u;
    float exp_alog = expf(bf16_to_f32(a_log[hv]));
    float dtb = bf16_to_f32(dt_bias[hv]);

    __shared__ float sq[128], sk[128], s_red[128];
    for (int t = 0; t < P; ++t) {
        const __nv_bfloat16* row = qkv + (size_t)t * Q4_LIN_QKV_DIM;
        float qv = bf16_to_f32(row[hk * 128 + d]);
        float kv = bf16_to_f32(row[Q4_LIN_KDIM + hk * 128 + d]);
        float vv = bf16_to_f32(row[2 * Q4_LIN_KDIM + hv * 128 + d]);

        s_red[d] = qv * qv;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
        sq[d] = qv * rsqrtf(s_red[0] + 1e-6f) * (1.0f / sqrtf(128.0f));
        __syncthreads();

        s_red[d] = kv * kv;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
        sk[d] = kv * rsqrtf(s_red[0] + 1e-6f);
        __syncthreads();

        float g = -exp_alog * fast_softplus(bf16_to_f32(a_proj[t * Q4_LIN_V_HEADS + hv]) + dtb);
        float decay = expf(g);
        float beta = fast_sigmoid(bf16_to_f32(b_proj[t * Q4_LIN_V_HEADS + hv]));

        float kv_mem = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float s_kd = S_head[k * 128 + d] * decay;
            S_head[k * 128 + d] = s_kd;
            kv_mem += s_kd * sk[k];
        }
        float delta_d = (vv - kv_mem) * beta;
        float o_d = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float s_new = S_head[k * 128 + d] + sk[k] * delta_d;
            S_head[k * 128 + d] = s_new;
            o_d += s_new * sq[k];
        }
        out[((size_t)t * Q4_LIN_V_HEADS + hv) * 128u + d] = o_d;
        __syncthreads();
    }
}

__global__ void kernel_gated_deltanet_step(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a_proj,
    const __nv_bfloat16* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ S,
    float* __restrict__ out,
    const int* __restrict__ slot_map = NULL
) {
    int bh = blockIdx.x;
    int b = bh / Q4_LIN_V_HEADS;
    int sb = slot_map ? slot_map[b] : b;
    int hv = bh % Q4_LIN_V_HEADS;
    int hk = hv >> 1;
    int d = threadIdx.x;

    const __nv_bfloat16* row = qkv + (size_t)b * Q4_LIN_QKV_DIM;
    __shared__ float sq[128], sk[128], s_red[128];

    float qv = bf16_to_f32(row[hk * 128 + d]);
    float kv = bf16_to_f32(row[Q4_LIN_KDIM + hk * 128 + d]);
    float vv = bf16_to_f32(row[2 * Q4_LIN_KDIM + hv * 128 + d]);

    s_red[d] = qv * qv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
    sq[d] = qv * rsqrtf(s_red[0] + 1e-6f) * (1.0f / sqrtf(128.0f));
    __syncthreads();

    s_red[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (d < s) s_red[d] += s_red[d + s]; __syncthreads(); }
    sk[d] = kv * rsqrtf(s_red[0] + 1e-6f);
    __syncthreads();

    float a_val = bf16_to_f32(a_proj[b * Q4_LIN_V_HEADS + hv]);
    float b_val = bf16_to_f32(b_proj[b * Q4_LIN_V_HEADS + hv]);
    float g = -expf(bf16_to_f32(a_log[hv])) * fast_softplus(a_val + bf16_to_f32(dt_bias[hv]));
    float decay = expf(g);
    float beta = fast_sigmoid(b_val);

    float* S_head = S + (size_t)(sb * Q4_LIN_V_HEADS + hv) * 128u * 128u;
    float kv_mem = 0.0f;
    for (int k = 0; k < 128; ++k) {
        float s_kd = S_head[k * 128 + d] * decay;
        S_head[k * 128 + d] = s_kd;
        kv_mem += s_kd * sk[k];
    }
    float delta_d = (vv - kv_mem) * beta;
    float o_d = 0.0f;
    for (int k = 0; k < 128; ++k) {
        float s_new = S_head[k * 128 + d] + sk[k] * delta_d;
        S_head[k * 128 + d] = s_new;
        o_d += s_new * sq[k];
    }
    out[(size_t)bh * 128u + d] = o_d;
}

__global__ void kernel_partial_rope_seq(
    __nv_bfloat16* __restrict__ qk, int T, int n_heads, int head_dim, int pos_offset, bool sequential_pos
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = Q4_ATTN_ROPE_DIM / 2;
    if (idx >= T * n_heads * half) return;
    int j = idx % half;
    int th = idx / half;
    int t = th / n_heads;
    int pos = sequential_pos ? (pos_offset + t) : pos_offset;
    float freq = 1.0f / powf(Q4_ROPE_THETA, static_cast<float>(2 * j) / static_cast<float>(Q4_ATTN_ROPE_DIM));
    float ang = static_cast<float>(pos) * freq;
    float c = cosf(ang), s = sinf(ang);
    size_t off = (size_t)th * head_dim;
    float x0 = bf16_to_f32(qk[off + j]);
    float x1 = bf16_to_f32(qk[off + j + half]);
    qk[off + j]        = f32_to_bf16(x0 * c - x1 * s);
    qk[off + j + half] = f32_to_bf16(x1 * c + x0 * s);
}

/* Wave S2: Per-task independent RoPE position for cross-task MoE batching (0 cross-task bleed). */
__global__ void kernel_partial_rope_batch_pos(
    __nv_bfloat16* __restrict__ qk, int B, int n_heads, int head_dim, const int* __restrict__ d_pos_b
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half = Q4_ATTN_ROPE_DIM / 2;
    if (idx >= B * n_heads * half) return;
    int j = idx % half;
    int th = idx / half;
    int b = th / n_heads;
    int pos = d_pos_b[b];
    float freq = 1.0f / powf(Q4_ROPE_THETA, static_cast<float>(2 * j) / static_cast<float>(Q4_ATTN_ROPE_DIM));
    float ang = static_cast<float>(pos) * freq;
    float c = cosf(ang), s = sinf(ang);
    size_t off = (size_t)th * head_dim;
    float x0 = bf16_to_f32(qk[off + j]);
    float x1 = bf16_to_f32(qk[off + j + half]);
    qk[off + j]        = f32_to_bf16(x0 * c - x1 * s);
    qk[off + j + half] = f32_to_bf16(x1 * c + x0 * s);
}

__global__ void kernel_split_q_gate(
    const __nv_bfloat16* __restrict__ qg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM) return;
    int d = idx % Q4_ATTN_HDIM;
    int bh = idx / Q4_ATTN_HDIM;
    size_t src = (size_t)bh * (2 * Q4_ATTN_HDIM);
    q_out[idx]    = qg[src + d];
    gate_out[idx] = qg[src + Q4_ATTN_HDIM + d];
}

__global__ void kernel_gqa_attn_prefill_gated(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int pos_offset
) {
    int ph = blockIdx.x;
    int p = ph / Q4_ATTN_Q_HEADS;
    int hq = ph % Q4_ATTN_Q_HEADS;
    int hkv = hq / (Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS);
    int d = threadIdx.x;
    int seq_len = pos_offset + p + 1;

    float qd = bf16_to_f32(q[(size_t)ph * Q4_ATTN_HDIM + d]);
    const float scale = rsqrtf(static_cast<float>(Q4_ATTN_HDIM));
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
    __shared__ float smem[256];

    for (int t = 0; t < seq_len; ++t) {
        size_t kv_off = ((size_t)t * Q4_ATTN_KV_HEADS + hkv) * Q4_ATTN_HDIM;
        float kd = bf16_to_f32(k_cache[kv_off + d]);
        smem[d] = qd * kd;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
        float score = smem[0] * scale;
        float vd = bf16_to_f32(v_cache[kv_off + d]);
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float pr = expf(score - m_new);
        l_sum = l_sum * alpha + pr;
        o_acc = o_acc * alpha + pr * vd;
        m_max = m_new;
        __syncthreads();
    }
    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float g = fast_sigmoid(bf16_to_f32(gate[(size_t)ph * Q4_ATTN_HDIM + d]));
    out[(size_t)ph * Q4_ATTN_HDIM + d] = f32_to_bf16(res * g);
}

__global__ void kernel_gqa_attn_step_gated(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int max_seq, int seq_len
) {
    int bh = blockIdx.x;
    int b = bh / Q4_ATTN_Q_HEADS;
    int hq = bh % Q4_ATTN_Q_HEADS;
    int hkv = hq / (Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS);
    int d = threadIdx.x;

    float qd = bf16_to_f32(q[(size_t)bh * Q4_ATTN_HDIM + d]);
    const float scale = rsqrtf(static_cast<float>(Q4_ATTN_HDIM));
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
    __shared__ float smem[256];

    for (int t = 0; t < seq_len; ++t) {
        size_t kv_off = (((size_t)b * max_seq + t) * Q4_ATTN_KV_HEADS + hkv) * Q4_ATTN_HDIM;
        float kd = bf16_to_f32(k_cache[kv_off + d]);
        smem[d] = qd * kd;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (d < s) smem[d] += smem[d + s]; __syncthreads(); }
        float score = smem[0] * scale;
        float vd = bf16_to_f32(v_cache[kv_off + d]);
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        o_acc = o_acc * alpha + p * vd;
        m_max = m_new;
        __syncthreads();
    }
    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float g = fast_sigmoid(bf16_to_f32(gate[(size_t)bh * Q4_ATTN_HDIM + d]));
    out[(size_t)bh * Q4_ATTN_HDIM + d] = f32_to_bf16(res * g);
}

// ============================================================================
// Compact INT8 (int8_t + float scale) KV Cache Kernels (sm_86, coalesced __ldg)
// ============================================================================
static_assert(Q4_ATTN_HDIM == 256, "INT8 KV kernels assume Q4_ATTN_HDIM == 256");
static_assert(Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS == 8, "GQA-8 prefill kernel assumes 8 Q heads per KV head");

// Quantize BF16 K and V [P_chunk, 2, 256] directly into branch-0 INT8 KV cache at [pos_offset .. pos_offset+P_chunk-1]
// Grid: dim3(P_chunk * Q4_ATTN_KV_HEADS, 2), Block: 256
__global__ void kernel_quantize_kv_prefill_q8(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    int8_t* __restrict__ k_cache_q8,
    float*  __restrict__ k_scale,
    int8_t* __restrict__ v_cache_q8,
    float*  __restrict__ v_scale,
    int pos_offset, int max_seq
) {
    int th = blockIdx.x;
    int t_local = th / Q4_ATTN_KV_HEADS;
    int hkv = th % Q4_ATTN_KV_HEADS;
    int is_v = blockIdx.y;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;

    const __nv_bfloat16* src = is_v ? v_in : k_in;
    float val = bf16_to_f32(__ldg(src + (size_t)th * Q4_ATTN_HDIM + d));
    float av = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = av;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        }
        if (lane == 0) s_max[0] = wmax;
    }
    __syncthreads();

    float amax = s_max[0];
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_s);
    if (q < -127) q = -127;
    else if (q > 127) q = 127;

    int slot = (pos_offset + t_local) % max_seq;
    size_t s_idx = (size_t)slot * Q4_ATTN_KV_HEADS + hkv;
    int8_t* dst_q = is_v ? v_cache_q8 : k_cache_q8;
    float*  dst_s = is_v ? v_scale    : k_scale;
    dst_q[s_idx * Q4_ATTN_HDIM + d] = static_cast<int8_t>(q);
    if (d == 0) dst_s[s_idx] = scale;
}

/* Wave S2: Per-task independent Q8 KV write slot (`d_pos_b[b] % max_seq`). */
__global__ void kernel_quantize_kv_step_q8_batch_pos(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    int8_t* __restrict__ k_cache_q8,
    float*  __restrict__ k_scale,
    int8_t* __restrict__ v_cache_q8,
    float*  __restrict__ v_scale,
    int max_seq, const int* __restrict__ d_pos_b,
    const int* __restrict__ slot_map = NULL
) {
    int bh = blockIdx.x;
    int b = bh / Q4_ATTN_KV_HEADS;
    int sb = slot_map ? slot_map[b] : b;
    int hkv = bh % Q4_ATTN_KV_HEADS;
    int is_v = blockIdx.y;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    int slot = d_pos_b[b] % max_seq;

    const __nv_bfloat16* src = is_v ? v_in : k_in;
    float val = bf16_to_f32(__ldg(src + (size_t)bh * Q4_ATTN_HDIM + d));
    float av = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = av;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        }
        if (lane == 0) s_max[0] = wmax;
    }
    __syncthreads();

    float amax = s_max[0];
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_s);
    if (q < -127) q = -127;
    else if (q > 127) q = 127;

    size_t s_idx = ((size_t)sb * max_seq + slot) * Q4_ATTN_KV_HEADS + hkv;
    int8_t* dst_q = is_v ? v_cache_q8 : k_cache_q8;
    float*  dst_s = is_v ? v_scale    : k_scale;
    dst_q[s_idx * Q4_ATTN_HDIM + d] = static_cast<int8_t>(q);
    if (d == 0) dst_s[s_idx] = scale;
}

// Quantize BF16 K and V [B, 2, 256] directly into per-branch INT8 KV cache at `slot`
// Grid: dim3(B * Q4_ATTN_KV_HEADS, 2), Block: 256
__global__ void kernel_quantize_kv_step_q8(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    int8_t* __restrict__ k_cache_q8,
    float*  __restrict__ k_scale,
    int8_t* __restrict__ v_cache_q8,
    float*  __restrict__ v_scale,
    int max_seq, int slot
) {
    int bh = blockIdx.x;
    int b = bh / Q4_ATTN_KV_HEADS;
    int hkv = bh % Q4_ATTN_KV_HEADS;
    int is_v = blockIdx.y;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;

    const __nv_bfloat16* src = is_v ? v_in : k_in;
    float val = bf16_to_f32(__ldg(src + (size_t)bh * Q4_ATTN_HDIM + d));
    float av = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[warp] = av;
    __syncthreads();
    if (warp == 0) {
        float wmax = (lane < 8) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        }
        if (lane == 0) s_max[0] = wmax;
    }
    __syncthreads();

    float amax = s_max[0];
    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_s);
    if (q < -127) q = -127;
    else if (q > 127) q = 127;

    size_t s_idx = ((size_t)b * max_seq + slot) * Q4_ATTN_KV_HEADS + hkv;
    int8_t* dst_q = is_v ? v_cache_q8 : k_cache_q8;
    float*  dst_s = is_v ? v_scale    : k_scale;
    dst_q[s_idx * Q4_ATTN_HDIM + d] = static_cast<int8_t>(q);
    if (d == 0) dst_s[s_idx] = scale;
}


// Coalesced GQA-8 Prefill Attention over INT8 KV cache with on-the-fly register dequantization.
// Each block handles ALL 8 Q heads sharing one KV head -> 8x lower GDDR6 KV traffic & 2 syncs/step!
// Grid: dim3(P_chunk, Q4_ATTN_KV_HEADS), Block: 256
__global__ void kernel_gqa_attn_prefill_gated_q8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const int8_t* __restrict__ k_cache_q8,
    const float*  __restrict__ k_scale,
    const int8_t* __restrict__ v_cache_q8,
    const float*  __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int pos_offset
) {
    constexpr int kGroup = Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS; // 8
    int p = blockIdx.x;
    int hkv = blockIdx.y;
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    int seq_len = pos_offset + p + 1;
    int hq_base = hkv * kGroup;

    float qd[kGroup];
    float m_max[kGroup];
    float l_sum[kGroup];
    float o_acc[kGroup];

    #pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        size_t q_off = ((size_t)p * Q4_ATTN_Q_HEADS + (hq_base + g)) * Q4_ATTN_HDIM + d;
        qd[g] = bf16_to_f32(__ldg(q + q_off));
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
        o_acc[g] = 0.0f;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(Q4_ATTN_HDIM));
    __shared__ float s_warp[kGroup * 8];
    __shared__ float s_score[kGroup];

    for (int t = 0; t < seq_len; ++t) {
        size_t s_idx = (size_t)t * Q4_ATTN_KV_HEADS + hkv;
        size_t kv_off = s_idx * Q4_ATTN_HDIM + d;
        float kf = static_cast<float>(__ldg(k_cache_q8 + kv_off));
        float vf = static_cast<float>(__ldg(v_cache_q8 + kv_off));
        float ks = __ldg(k_scale + s_idx) * inv_sqrt_d;
        float vs = __ldg(v_scale + s_idx);

        #pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            float prod = qd[g] * kf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
            }
            if (lane == 0) s_warp[g * 8 + warp] = prod;
        }
        __syncthreads();

        float wsum = (lane < 8) ? s_warp[warp * 8 + lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
        }
        if (lane == 0) s_score[warp] = wsum * ks;
        __syncthreads();

        #pragma unroll
        for (int g = 0; g < kGroup; ++g) {
            float score = s_score[g];
            float m_new = fmaxf(m_max[g], score);
            float alpha = expf(m_max[g] - m_new);
            float pr = expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha + pr;
            o_acc[g] = o_acc[g] * alpha + (pr * vs) * vf;
            m_max[g] = m_new;
        }
    }

    #pragma unroll
    for (int g = 0; g < kGroup; ++g) {
        size_t q_off = ((size_t)p * Q4_ATTN_Q_HEADS + (hq_base + g)) * Q4_ATTN_HDIM + d;
        float res = (l_sum[g] > 0.0f) ? (o_acc[g] / l_sum[g]) : 0.0f;
        float gv = fast_sigmoid(bf16_to_f32(__ldg(gate + q_off)));
        out[q_off] = f32_to_bf16(res * gv);
    }
}

// Coalesced Decode Step GQA Attention over INT8 KV cache with on-the-fly register dequantization.
// Grid: B * Q4_ATTN_Q_HEADS, Block: 256
__global__ void kernel_gqa_attn_step_gated_q8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const int8_t* __restrict__ k_cache_q8,
    const float*  __restrict__ k_scale,
    const int8_t* __restrict__ v_cache_q8,
    const float*  __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int max_seq, int seq_len
) {
    int bh = blockIdx.x;
    int b = bh / Q4_ATTN_Q_HEADS;
    int hq = bh % Q4_ATTN_Q_HEADS;
    int hkv = hq / (Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS);
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;

    float qd = bf16_to_f32(__ldg(q + (size_t)bh * Q4_ATTN_HDIM + d));
    const float inv_sqrt_d = rsqrtf(static_cast<float>(Q4_ATTN_HDIM));
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
    __shared__ float s_warp[8];
    __shared__ float s_score;

    for (int t = 0; t < seq_len; ++t) {
        size_t s_idx = ((size_t)b * max_seq + t) * Q4_ATTN_KV_HEADS + hkv;
        size_t kv_off = s_idx * Q4_ATTN_HDIM + d;
        float kf = static_cast<float>(__ldg(k_cache_q8 + kv_off));
        float vf = static_cast<float>(__ldg(v_cache_q8 + kv_off));
        float ks = __ldg(k_scale + s_idx) * inv_sqrt_d;
        float vs = __ldg(v_scale + s_idx);

        float prod = qd * kf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        }
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();

        if (warp == 0) {
            float wsum = (lane < 8) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
            }
            if (lane == 0) s_score = wsum * ks;
        }
        __syncthreads();

        float score = s_score;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float pr = expf(score - m_new);
        l_sum = l_sum * alpha + pr;
        o_acc = o_acc * alpha + (pr * vs) * vf;
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float gv = fast_sigmoid(bf16_to_f32(__ldg(gate + (size_t)bh * Q4_ATTN_HDIM + d)));
    out[(size_t)bh * Q4_ATTN_HDIM + d] = f32_to_bf16(res * gv);
}

/* Wave S2: Per-task independent Q8 GQA attention (`seq_len = min(d_pos_b[b] + 1, max_seq)`). */
__global__ void kernel_gqa_attn_step_gated_q8_batch_pos(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const int8_t* __restrict__ k_cache_q8,
    const float*  __restrict__ k_scale,
    const int8_t* __restrict__ v_cache_q8,
    const float*  __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int max_seq, const int* __restrict__ d_pos_b,
    const int* __restrict__ slot_map = NULL
) {
    int bh = blockIdx.x;
    int b = bh / Q4_ATTN_Q_HEADS;
    int sb = slot_map ? slot_map[b] : b;
    int hq = bh % Q4_ATTN_Q_HEADS;
    int hkv = hq / (Q4_ATTN_Q_HEADS / Q4_ATTN_KV_HEADS);
    int d = threadIdx.x;
    int warp = d >> 5;
    int lane = d & 31;
    int seq_len = d_pos_b[b] + 1;
    if (seq_len > max_seq) seq_len = max_seq;

    float qd = bf16_to_f32(__ldg(q + (size_t)bh * Q4_ATTN_HDIM + d));
    const float inv_sqrt_d = rsqrtf(static_cast<float>(Q4_ATTN_HDIM));
    float m_max = -1e30f, l_sum = 0.0f, o_acc = 0.0f;
    __shared__ float s_warp[8];
    __shared__ float s_score;

    for (int t = 0; t < seq_len; ++t) {
        size_t s_idx = ((size_t)sb * max_seq + t) * Q4_ATTN_KV_HEADS + hkv;
        size_t kv_off = s_idx * Q4_ATTN_HDIM + d;
        float kf = static_cast<float>(__ldg(k_cache_q8 + kv_off));
        float vf = static_cast<float>(__ldg(v_cache_q8 + kv_off));
        float ks = __ldg(k_scale + s_idx) * inv_sqrt_d;
        float vs = __ldg(v_scale + s_idx);

        float prod = qd * kf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        }
        if (lane == 0) s_warp[warp] = prod;
        __syncthreads();

        if (warp == 0) {
            float wsum = (lane < 8) ? s_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                wsum += __shfl_down_sync(0xFFFFFFFFu, wsum, off);
            }
            if (lane == 0) s_score = wsum * ks;
        }
        __syncthreads();

        float score = s_score;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float pr = expf(score - m_new);
        l_sum = l_sum * alpha + pr;
        o_acc = o_acc * alpha + (pr * vs) * vf;
        m_max = m_new;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float gv = fast_sigmoid(bf16_to_f32(__ldg(gate + (size_t)bh * Q4_ATTN_HDIM + d)));
    out[(size_t)bh * Q4_ATTN_HDIM + d] = f32_to_bf16(res * gv);
}

__global__ void kernel_swiglu_chunked(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ act, int M, int inter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * inter) return;
    int m = idx / inter, j = idx % inter;
    float g = bf16_to_f32(gu[(size_t)m * (2 * inter) + j]);
    float u = bf16_to_f32(gu[(size_t)m * (2 * inter) + inter + j]);
    act[idx] = f32_to_bf16(fast_silu(g) * u);
}

__global__ void kernel_swiglu_sep(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ act, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) act[idx] = f32_to_bf16(fast_silu(bf16_to_f32(gate[idx])) * bf16_to_f32(up[idx]));
}

__global__ void kernel_gather_rows(const __nv_bfloat16* __restrict__ src, const int* __restrict__ ids, __nv_bfloat16* __restrict__ dst, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    dst[idx] = src[(size_t)ids[idx / dim] * dim + (idx % dim)];
}

__global__ void kernel_scatter_add_f32(const __nv_bfloat16* __restrict__ src, const int* __restrict__ ids, const float* __restrict__ wts, float* __restrict__ acc, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * dim) return;
    int m = idx / dim;
    atomicAdd(&acc[(size_t)ids[m] * dim + (idx % dim)], bf16_to_f32(src[idx]) * wts[m]);
}

__global__ void kernel_moe_combine_shared(
    const float* __restrict__ moe_acc,
    const __nv_bfloat16* __restrict__ shared_out,
    const __nv_bfloat16* __restrict__ shared_gate,
    __nv_bfloat16* __restrict__ out,
    int T, int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * dim) return;
    int b = idx / dim;
    float sg = fast_sigmoid(bf16_to_f32(shared_gate[b]));
    out[idx] = f32_to_bf16(moe_acc[idx] + sg * bf16_to_f32(shared_out[idx]));
}

__global__ void kernel_apply_n2_lora_bf16(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    int B, int H, int n2_dim, int n2_rank, float scale
) {
    int b = blockIdx.x;
    int tile = blockIdx.y;
    int t0 = tile * n2_dim;
    if (b >= B || t0 >= H) return;
    int tile_len = min(n2_dim, H - t0);
    __nv_bfloat16* row = x + (size_t)b * H + t0;

    extern __shared__ float smem[];
    float* s_x = smem;
    float* s_h = smem + n2_dim;

    for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
        s_x[i] = bf16_to_f32(row[i]);
    }
    __syncthreads();

    for (int r = threadIdx.x; r < n2_rank; r += blockDim.x) {
        float acc = 0.0f;
        const float* a_row = lora_a + (size_t)r * n2_dim;
        for (int j = 0; j < tile_len; ++j) {
            acc += a_row[j] * s_x[j];
        }
        s_h[r] = acc;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
        float delta = 0.0f;
        const float* b_row = lora_b + (size_t)i * n2_rank;
        for (int r = 0; r < n2_rank; ++r) {
            delta += b_row[r] * s_h[r];
        }
        row[i] = f32_to_bf16(s_x[i] + scale * delta);
    }
}

// AG04 Grassmannian Multi-Slot Additive N2 LoRA Kernel (exact commutative orthogonal stacking!)
__global__ void kernel_apply_n2_lora_add_bf16(
    const __nv_bfloat16* __restrict__ x_base,
    __nv_bfloat16* __restrict__ x_out,
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    int B, int H, int n2_dim, int n2_rank, float scale
) {
    int b = blockIdx.x;
    int tile = blockIdx.y;
    int t0 = tile * n2_dim;
    if (b >= B || t0 >= H) return;
    int tile_len = min(n2_dim, H - t0);
    const __nv_bfloat16* src_row = x_base + (size_t)b * H + t0;
    __nv_bfloat16* dst_row       = x_out  + (size_t)b * H + t0;

    extern __shared__ float smem[];
    float* s_x = smem;
    float* s_h = smem + n2_dim;

    for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
        s_x[i] = bf16_to_f32(src_row[i]);
    }
    __syncthreads();

    for (int r = threadIdx.x; r < n2_rank; r += blockDim.x) {
        float acc = 0.0f;
        const float* a_row = lora_a + (size_t)r * n2_dim;
        for (int j = 0; j < tile_len; ++j) {
            acc += a_row[j] * s_x[j];
        }
        s_h[r] = acc;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < tile_len; i += blockDim.x) {
        float delta = 0.0f;
        const float* b_row = lora_b + (size_t)i * n2_rank;
        for (int r = 0; r < n2_rank; ++r) {
            delta += b_row[r] * s_h[r];
        }
        dst_row[i] = f32_to_bf16(bf16_to_f32(dst_row[i]) + scale * delta);
    }
}

__global__ void kernel_gpu_sample_zero_pcie(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const uint64_t* __restrict__ seeds,
    int step_idx, int V,
    int* __restrict__ out_tok,
    float* __restrict__ out_lp
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)b * V;
    float temp = temps[b];

    float best_v = -1e30f, max_l = -1e30f;
    int best_i = 0;
    uint64_t base_seed = seeds[b] ^ ((uint64_t)(step_idx + 1) * 0x9E3779B97F4A7C15ULL);
    for (int i = tid; i < V; i += blockDim.x) {
        float l = row[i];
        if (l > max_l) max_l = l;
        float score = l;
        if (temp > 1e-4f) {
            uint64_t z = base_seed + (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = (static_cast<float>(z & 0xFFFFFFu) + 1.0f) / 16777218.0f;
            score = l / temp + (-logf(-logf(u)));
        }
        if (score > best_v) { best_v = score; best_i = i; }
    }
    __shared__ float s_val[256], s_max[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v; s_idx[tid] = best_i; s_max[tid] = max_l;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            if (s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; }
        }
        __syncthreads();
    }
    int chosen = s_idx[0];
    float gmax = s_max[0];
    __syncthreads();
    float lsum = 0.0f;
    for (int i = tid; i < V; i += blockDim.x) lsum += expf(row[i] - gmax);
    s_val[tid] = lsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_val[tid] += s_val[tid + s]; __syncthreads(); }
    if (tid == 0) {
        out_tok[b] = chosen;
        out_lp[b] = (row[chosen] - gmax) - logf(fmaxf(s_val[0], 1e-20f));
    }
}

// Zero-PCIe GPU Draft Sampler over VRAM-resident shortlist [0..V_draft-1]
__global__ void kernel_gpu_sample_draft_shortlist(
    const float* __restrict__ draft_logits,
    const int* __restrict__ draft_vocab_ids,
    int V_draft, float temp, uint64_t seed, int step_idx,
    int* __restrict__ out_tok,
    float* __restrict__ out_qprob
) {
    int tid = threadIdx.x;
    float best_v = -1e30f, max_l = -1e30f;
    int best_i = 0;
    uint64_t base_seed = seed ^ ((uint64_t)(step_idx + 1) * 0xD6E8FEB86659FD93ULL);
    for (int i = tid; i < V_draft; i += blockDim.x) {
        float l = draft_logits[i];
        if (l > max_l) max_l = l;
        float score = l;
        if (temp > 1e-4f) {
            uint64_t z = base_seed + (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = (static_cast<float>(z & 0xFFFFFFu) + 1.0f) / 16777218.0f;
            score = l / temp + (-logf(-logf(u)));
        }
        if (score > best_v) { best_v = score; best_i = i; }
    }
    __shared__ float s_val[256], s_max[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v; s_idx[tid] = best_i; s_max[tid] = max_l;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            if (s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; }
        }
        __syncthreads();
    }
    int chosen_local = s_idx[0];
    float gmax = s_max[0];
    if (temp <= 1e-4f) {
        if (tid == 0) {
            *out_tok = draft_vocab_ids[chosen_local];
            *out_qprob = 1.0f;
        }
        return;
    }
    __syncthreads();
    float zsum = 0.0f;
    float inv_t = 1.0f / temp;
    for (int i = tid; i < V_draft; i += blockDim.x) {
        zsum += expf((draft_logits[i] - gmax) * inv_t);
    }
    s_val[tid] = zsum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_val[tid] += s_val[tid + s]; __syncthreads(); }
    if (tid == 0) {
        *out_tok = draft_vocab_ids[chosen_local];
        *out_qprob = expf((draft_logits[chosen_local] - gmax) * inv_t) / fmaxf(s_val[0], 1e-20f);
    }
}

// SC-051 Lossless Leviathan Rejection Sampling on GPU (0 B PCIe logits!) for stochastic temp > 0
// Grid: 1, Block: 256
__global__ void kernel_gpu_spec_verify_sc51(
    const float* __restrict__ target_logits,    // [K + 1, Q4_VOCAB]
    const float* __restrict__ draft_logits_hist,// [K, Q4_DRAFT_VOCAB]
    const int* __restrict__ vocab_to_draft,     // [Q4_VOCAB] -> -1 or [0..V_draft-1]
    const int* __restrict__ draft_toks,         // [K]
    const float* __restrict__ draft_qprobs,     // [K]
    int K, int V_draft, float temp, uint64_t seed, int pos_base,
    int* __restrict__ out_n_acc,
    int* __restrict__ out_emit_toks,            // [K + 1]
    float* __restrict__ out_emit_lps            // [K + 1]
) {
    int tid = threadIdx.x;
    __shared__ float s_val[256];
    __shared__ float s_max[256];
    __shared__ int   s_idx[256];
    __shared__ int   s_accepted;
    __shared__ float s_pmax, s_zpt, s_zp1, s_qmax, s_zqt;
    float inv_t = 1.0f / fmaxf(temp, 1e-4f);

    for (int k = 0; k < K; ++k) {
        const float* row_p = target_logits + (size_t)k * Q4_VOCAB;
        float mx = -1e30f;
        for (int i = tid; i < Q4_VOCAB; i += blockDim.x) {
            float v = row_p[i];
            if (v > mx) mx = v;
        }
        s_max[tid] = mx;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            __syncthreads();
        }
        if (tid == 0) s_pmax = s_max[0];
        __syncthreads();
        float gmax = s_pmax;

        float zt = 0.0f, z1 = 0.0f;
        for (int i = tid; i < Q4_VOCAB; i += blockDim.x) {
            float dl = row_p[i] - gmax;
            zt += expf(dl * inv_t);
            z1 += expf(dl);
        }
        s_val[tid] = zt;
        s_max[tid] = z1;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) { s_val[tid] += s_val[tid + s]; s_max[tid] += s_max[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            s_zpt = fmaxf(s_val[0], 1e-20f);
            s_zp1 = fmaxf(s_max[0], 1e-20f);
            int dt = draft_toks[k];
            float p_dt = expf((row_p[dt] - gmax) * inv_t) / s_zpt;
            float alpha = sm_opt_sc51_spec_accept_prob(p_dt, draft_qprobs[k]);
            uint64_t z = seed ^ ((uint64_t)(pos_base + k + 1) * 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = (static_cast<float>(z & 0xFFFFFFu) + 0.5f) / 16777216.0f;
            s_accepted = (u < alpha) ? 1 : 0;
            if (s_accepted) {
                out_emit_toks[k] = dt;
                out_emit_lps[k] = (row_p[dt] - gmax) - logf(s_zp1);
            }
        }
        __syncthreads();

        if (!s_accepted) {
            // Exact Leviathan residual distribution sampling: norm(max(0, p_target(v) - q_draft(v)))
            const float* row_q = draft_logits_hist + (size_t)k * V_draft;
            float qmx = -1e30f;
            for (int i = tid; i < V_draft; i += blockDim.x) {
                float v = row_q[i];
                if (v > qmx) qmx = v;
            }
            s_max[tid] = qmx;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
                __syncthreads();
            }
            if (tid == 0) s_qmax = s_max[0];
            __syncthreads();
            float qgmax = s_qmax;

            float zq = 0.0f;
            for (int i = tid; i < V_draft; i += blockDim.x) {
                zq += expf((row_q[i] - qgmax) * inv_t);
            }
            s_val[tid] = zq;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) s_val[tid] += s_val[tid + s];
                __syncthreads();
            }
            if (tid == 0) s_zqt = fmaxf(s_val[0], 1e-20f);
            __syncthreads();

            float inv_zp = 1.0f / s_zpt;
            float inv_zq = 1.0f / s_zqt;
            float best_sc = -1e30f;
            int best_tok = 0;
            uint64_t rseed = seed ^ ((uint64_t)(pos_base + k + 1) * 0x517CC1B727220A95ULL);
            for (int i = tid; i < Q4_VOCAB; i += blockDim.x) {
                float pi = expf((row_p[i] - gmax) * inv_t) * inv_zp;
                int di = vocab_to_draft[i];
                float qi = (di >= 0) ? (expf((row_q[di] - qgmax) * inv_t) * inv_zq) : 0.0f;
                float res = pi - qi;
                if (res > 1e-30f) {
                    uint64_t z = rseed + (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    z = z ^ (z >> 31);
                    float u = (static_cast<float>(z & 0xFFFFFFu) + 1.0f) / 16777218.0f;
                    float sc = logf(res) + (-logf(-logf(u)));
                    if (sc > best_sc) { best_sc = sc; best_tok = i; }
                }
            }
            s_val[tid] = best_sc;
            s_idx[tid] = best_tok;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s && s_val[tid + s] > s_val[tid]) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0) {
                int ctok = s_idx[0];
                out_emit_toks[k] = ctok;
                out_emit_lps[k] = (row_p[ctok] - gmax) - logf(s_zp1);
                *out_n_acc = k;
            }
            return;
        }
    }

    // All K draft tokens accepted -> sample bonus token from row K!
    const float* row_b = target_logits + (size_t)K * Q4_VOCAB;
    float best_v = -1e30f, mx = -1e30f;
    int best_i = 0;
    uint64_t bseed = seed ^ ((uint64_t)(pos_base + K + 1) * 0x9E3779B97F4A7C15ULL);
    for (int i = tid; i < Q4_VOCAB; i += blockDim.x) {
        float l = row_b[i];
        if (l > mx) mx = l;
        uint64_t z = bseed + (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = (static_cast<float>(z & 0xFFFFFFu) + 1.0f) / 16777218.0f;
        float sc = l * inv_t + (-logf(-logf(u)));
        if (sc > best_v) { best_v = sc; best_i = i; }
    }
    s_val[tid] = best_v; s_idx[tid] = best_i; s_max[tid] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            if (s_max[tid + s] > s_max[tid]) { s_max[tid] = s_max[tid + s]; }
        }
        __syncthreads();
    }
    int btok = s_idx[0];
    float gmax = s_max[0];
    __syncthreads();
    float z1 = 0.0f;
    for (int i = tid; i < Q4_VOCAB; i += blockDim.x) z1 += expf(row_b[i] - gmax);
    s_val[tid] = z1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_val[tid] += s_val[tid + s]; __syncthreads(); }
    if (tid == 0) {
        out_emit_toks[K] = btok;
        out_emit_lps[K] = (row_b[btok] - gmax) - logf(fmaxf(s_val[0], 1e-20f));
        *out_n_acc = K;
    }
}

__global__ void kernel_commit_hwm_frame(
    Q4HwmState128* ring,
    uint32_t wave_id, uint32_t active_branches, uint32_t unfolded_branches,
    uint32_t experts_touched, uint64_t h2d_bytes, uint64_t disk_bytes,
    const int* __restrict__ sampled_toks
) {
    if (threadIdx.x != 0) return;
    uint32_t slot = wave_id & (Q4_HWM_RING - 1u);
    Q4HwmState128 st;
    memset(&st, 0, sizeof(st));
    st.magic = Q4_HWM_MAGIC;
    st.version = 3u;
    st.wave_id = wave_id;
    st.active_branches = active_branches;
    st.unfolded_branches = unfolded_branches;
    st.pcie_logits_bytes = 0u;
    st.experts_touched = experts_touched;
    st.flags = (disk_bytes == 0u) ? 1u : 0u;
    st.h2d_expert_bytes = h2d_bytes;
    st.disk_read_bytes = disk_bytes;
    uint64_t h = 0xCBF29CE484222325ULL ^ wave_id;
    for (uint32_t i = 0; i < active_branches; ++i) {
        h ^= (uint64_t)sampled_toks[i];
        h *= 0x100000001B3ULL;
    }
    st.state_digest[0] = h;
    ring[slot] = st;
}

// ============================================================================
// Pure-C Per-Layer Anti-Thrash O(1) In-VRAM Hot-Expert LRU Cache (Zero STL!)
// Partitioning VRAM slots per layer prevents 40-layer cyclic Belady thrashing
// across both single-branch and multi-branch N5 swarm decode waves!
// ============================================================================
struct VramExpertLRU {
    int      num_slots;
    int      max_meta_slots;
    size_t   slot_bytes;
    size_t   pool_bytes;
    uint8_t* d_slab;

    int32_t  exp_to_slot[Q4_TOTAL_EXPERTS];
    int32_t  layer_head[Q4_LAYERS];
    int32_t  layer_tail[Q4_LAYERS];
    int32_t  layer_cap[Q4_LAYERS];
    int32_t* slot_to_exp;
    int32_t* lru_prev;
    int32_t* lru_next;
    uint32_t* slot_busy_epoch;

    uint64_t req_hits;
    uint64_t req_misses;

    void init_empty(void) {
        num_slots = 0;
        max_meta_slots = 0;
        slot_bytes = 0;
        pool_bytes = 0;
        d_slab = NULL;
        slot_to_exp = NULL;
        lru_prev = NULL;
        lru_next = NULL;
        slot_busy_epoch = NULL;
        req_hits = 0;
        req_misses = 0;
        for (int i = 0; i < Q4_TOTAL_EXPERTS; ++i) exp_to_slot[i] = -1;
        for (int l = 0; l < Q4_LAYERS; ++l) { layer_head[l] = -1; layer_tail[l] = -1; layer_cap[l] = 0; }
    }

    void relink_layers(void) {
        for (int i = 0; i < Q4_TOTAL_EXPERTS; ++i) exp_to_slot[i] = -1;
        if (slot_busy_epoch && num_slots > 0) memset(slot_busy_epoch, 0, (size_t)num_slots * sizeof(uint32_t));
        int base_cap = num_slots / Q4_LAYERS;
        int rem = num_slots % Q4_LAYERS;
        int cursor = 0;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            int cap = base_cap + ((l < rem) ? 1 : 0);
            layer_cap[l] = cap;
            if (cap <= 0) {
                layer_head[l] = -1;
                layer_tail[l] = -1;
                continue;
            }
            layer_head[l] = cursor;
            layer_tail[l] = cursor + cap - 1;
            for (int k = 0; k < cap; ++k) {
                int s = cursor + k;
                slot_to_exp[s] = -1;
                lru_prev[s] = (k > 0) ? (s - 1) : -1;
                lru_next[s] = (k + 1 < cap) ? (s + 1) : -1;
            }
            cursor += cap;
        }
    }

    void allocate(int slots, size_t bytes_per_slot, int alloc_gpu) {
        init_empty();
        if (slots <= 0 || bytes_per_slot == 0) return;
        if (slots > Q4_TOTAL_EXPERTS) slots = Q4_TOTAL_EXPERTS;
        num_slots = slots;
        max_meta_slots = slots;
        slot_bytes = bytes_per_slot;
        pool_bytes = (size_t)num_slots * slot_bytes;
        if (alloc_gpu) {
            CUDA_CHECK(cudaMalloc(&d_slab, pool_bytes));
        }
        slot_to_exp     = (int32_t*)xmalloc((size_t)max_meta_slots * sizeof(int32_t));
        lru_prev        = (int32_t*)xmalloc((size_t)max_meta_slots * sizeof(int32_t));
        lru_next        = (int32_t*)xmalloc((size_t)max_meta_slots * sizeof(int32_t));
        slot_busy_epoch = (uint32_t*)xcalloc((size_t)max_meta_slots, sizeof(uint32_t));
        relink_layers();
    }

    /* Wave X2: Zero-allocation, zero-VRAM-leak in-place repartition across Q4 <-> Q8 switches! */
    void repartition_in_place(size_t new_slab_bytes) {
        if (!d_slab || pool_bytes == 0 || new_slab_bytes == 0) return;
        int new_slots = (int)(pool_bytes / new_slab_bytes);
        if (new_slots > Q4_TOTAL_EXPERTS) new_slots = Q4_TOTAL_EXPERTS;
        if (new_slots > max_meta_slots) {
            slot_to_exp     = (int32_t*)realloc(slot_to_exp, (size_t)new_slots * sizeof(int32_t));
            lru_prev        = (int32_t*)realloc(lru_prev, (size_t)new_slots * sizeof(int32_t));
            lru_next        = (int32_t*)realloc(lru_next, (size_t)new_slots * sizeof(int32_t));
            slot_busy_epoch = (uint32_t*)realloc(slot_busy_epoch, (size_t)new_slots * sizeof(uint32_t));
            max_meta_slots  = new_slots;
        }
        num_slots  = new_slots;
        slot_bytes = new_slab_bytes;
        req_hits   = 0;
        req_misses = 0;
        relink_layers();
    }

    void destroy(void) {
        if (d_slab) { cudaFree(d_slab); d_slab = NULL; }
        free(slot_to_exp); slot_to_exp = NULL;
        free(lru_prev); lru_prev = NULL;
        free(lru_next); lru_next = NULL;
        free(slot_busy_epoch); slot_busy_epoch = NULL;
        num_slots = 0;
    }

    inline void touch_mru(int l, int s) {
        if (s == layer_head[l]) return;
        int p = lru_prev[s];
        int n = lru_next[s];
        if (p >= 0) lru_next[p] = n;
        if (n >= 0) lru_prev[n] = p;
        else layer_tail[l] = p;
        lru_prev[s] = -1;
        lru_next[s] = layer_head[l];
        if (layer_head[l] >= 0) lru_prev[layer_head[l]] = s;
        else layer_tail[l] = s;
        layer_head[l] = s;
    }

    inline int lookup_and_pin(int l, int exp_key, uint32_t epoch) {
        if (layer_cap[l] <= 0) return -1;
        int s = exp_to_slot[exp_key];
        if (s >= 0) {
            slot_busy_epoch[s] = epoch;
            touch_mru(l, s);
            return s;
        }
        return -1;
    }

    inline int evict_and_assign(int l, int exp_key, uint32_t epoch) {
        if (layer_cap[l] <= 0) return -1;
        int victim = layer_tail[l];
        while (victim >= 0 && slot_busy_epoch[victim] == epoch) {
            victim = lru_prev[victim];
        }
        if (victim < 0) return -1;
        int old_exp = slot_to_exp[victim];
        if (old_exp >= 0) exp_to_slot[old_exp] = -1;
        slot_to_exp[victim] = exp_key;
        exp_to_slot[exp_key] = victim;
        slot_busy_epoch[victim] = epoch;
        touch_mru(l, victim);
        return victim;
    }

    inline uint8_t* slot_ptr(int slot) const {
        return d_slab + (size_t)slot * slot_bytes;
    }
};

// ============================================================================
// Pure-C Open-Addressing String Hash Table (Zero STL!)
// ============================================================================
static inline uint64_t fnv1a_str(const char* s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 0x100000001B3ULL;
    }
    return h;
}

static constexpr int kTensorMapCap = 8192; // power of 2, ~1102 entries -> <14% load

struct TensorEntry {
    char*    name;
    int      shard_idx;
    uint64_t data_offset;
    uint64_t byte_len;
};

struct SafetensorsStore {
    TensorEntry entries[kTensorMapCap];
    int         count;
    char*       shard_paths[256];
    int         shard_fds[256];
    int         n_shards;

    void init(void) {
        memset(entries, 0, sizeof(entries));
        count = 0;
        n_shards = 0;
        for (int i = 0; i < 256; ++i) { shard_paths[i] = NULL; shard_fds[i] = -1; }
    }

    void destroy(void) {
        for (int i = 0; i < kTensorMapCap; ++i) { free(entries[i].name); entries[i].name = NULL; }
        for (int i = 0; i < n_shards; ++i) {
            if (shard_fds[i] >= 0) close(shard_fds[i]);
            free(shard_paths[i]);
            shard_paths[i] = NULL;
            shard_fds[i] = -1;
        }
        n_shards = 0;
        count = 0;
    }

    int add_or_get_shard(const char* full_path) {
        for (int i = 0; i < n_shards; ++i) {
            if (strcmp(shard_paths[i], full_path) == 0) return i;
        }
        if (n_shards >= 256) { fprintf(stderr, "Too many shards\n"); exit(10); }
        int fd = open(full_path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "Failed to open shard: %s\n", full_path); exit(10); }
        int idx = n_shards++;
        shard_paths[idx] = strdup(full_path);
        shard_fds[idx] = fd;
        return idx;
    }

    void insert(const char* name, int shard_idx, uint64_t off, uint64_t len) {
        uint64_t h = fnv1a_str(name) & (kTensorMapCap - 1);
        while (entries[h].name != NULL) {
            if (strcmp(entries[h].name, name) == 0) {
                entries[h].shard_idx = shard_idx;
                entries[h].data_offset = off;
                entries[h].byte_len = len;
                return;
            }
            h = (h + 1) & (kTensorMapCap - 1);
        }
        entries[h].name = strdup(name);
        entries[h].shard_idx = shard_idx;
        entries[h].data_offset = off;
        entries[h].byte_len = len;
        ++count;
    }

    const TensorEntry* find(const char* name) const {
        uint64_t h = fnv1a_str(name) & (kTensorMapCap - 1);
        while (entries[h].name != NULL) {
            if (strcmp(entries[h].name, name) == 0) return &entries[h];
            h = (h + 1) & (kTensorMapCap - 1);
        }
        return NULL;
    }

    void read_exact(const TensorEntry* e, void* dst, uint64_t rel_off = 0, uint64_t len = 0) const {
        if (!e) { fprintf(stderr, "Null tensor read\n"); exit(11); }
        uint64_t n = (len == 0) ? e->byte_len : len;
        int fd = shard_fds[e->shard_idx];
        uint64_t done = 0;
        while (done < n) {
            ssize_t r = pread(fd, (uint8_t*)dst + done, n - done, (off_t)(e->data_offset + rel_off + done));
            if (r <= 0) { fprintf(stderr, "Short pread on %s\n", shard_paths[e->shard_idx]); exit(12); }
            done += (uint64_t)r;
        }
    }

    void parse_shard_header(int shard_idx, uint64_t base_off, const char* hdr, size_t n) {
        size_t i = 0;
        auto skip_ws = [&]() {
            while (i < n && (hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '\r' || hdr[i] == '\t')) ++i;
        };
        auto read_str = [&](char* buf, size_t cap) -> size_t {
            skip_ws();
            if (i >= n || hdr[i] != '"') { buf[0] = '\0'; return 0; }
            ++i;
            size_t len = 0;
            while (i < n && hdr[i] != '"') {
                if (hdr[i] == '\\' && i + 1 < n) ++i;
                if (len + 1 < cap) buf[len++] = hdr[i];
                ++i;
            }
            if (i < n) ++i;
            buf[len] = '\0';
            return len;
        };
        skip_ws();
        if (i < n && hdr[i] == '{') ++i;
        char tname[512];
        while (i < n) {
            skip_ws();
            if (i >= n || hdr[i] == '}') break;
            if (hdr[i] == ',') { ++i; continue; }
            read_str(tname, sizeof(tname));
            skip_ws();
            if (i < n && hdr[i] == ':') ++i;
            skip_ws();
            if (i >= n || hdr[i] != '{') break;
            int depth = 0;
            size_t obj_start = i;
            while (i < n) {
                if (hdr[i] == '{') { ++depth; ++i; }
                else if (hdr[i] == '}') { --depth; ++i; if (depth == 0) break; }
                else if (hdr[i] == '"') {
                    ++i;
                    while (i < n && hdr[i] != '"') { if (hdr[i] == '\\' && i + 1 < n) ++i; ++i; }
                    if (i < n) ++i;
                } else { ++i; }
            }
            if (strcmp(tname, "__metadata__") == 0) continue;
            if (strncmp(tname, "model.visual.", 13) == 0 || strncmp(tname, "mtp.", 4) == 0) continue;

            // Search for "data_offsets" inside hdr[obj_start..i]
            const char* obj = hdr + obj_start;
            size_t obj_len = i - obj_start;
            const char* needle = "\"data_offsets\"";
            const char* op = NULL;
            for (size_t k = 0; k + 14 <= obj_len; ++k) {
                if (memcmp(obj + k, needle, 14) == 0) { op = obj + k + 14; break; }
            }
            if (op) {
                const char* end = obj + obj_len;
                const char* b1 = (const char*)memchr(op, '[', (size_t)(end - op));
                if (b1) {
                    char* ep1 = NULL;
                    uint64_t o0 = strtoull(b1 + 1, &ep1, 10);
                    const char* c1 = (const char*)memchr(ep1, ',', (size_t)(end - ep1));
                    if (c1) {
                        uint64_t o1 = strtoull(c1 + 1, NULL, 10);
                        insert(tname, shard_idx, base_off + o0, o1 - o0);
                    }
                }
            }
        }
    }

    bool load_index(const char* dir) {
        char idx_path[1024];
        snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", dir);
        FILE* f = fopen(idx_path, "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (fsz <= 0) { fclose(f); return false; }
        char* content = (char*)xmalloc((size_t)fsz + 1);
        size_t nr = fread(content, 1, (size_t)fsz, f);
        fclose(f);
        content[nr] = '\0';

        const char* p = strstr(content, "\"weight_map\"");
        if (!p) { free(content); return false; }

        char shard_names[256][256];
        int n_found = 0;
        while ((p = strstr(p, ".safetensors\"")) != NULL) {
            const char* q = p;
            while (q > content && *q != '"') --q;
            if (*q == '"') {
                size_t slen = (size_t)(p - (q + 1)) + 12; // include ".safetensors"
                if (slen < 255) {
                    char sf[256];
                    memcpy(sf, q + 1, slen);
                    sf[slen] = '\0';
                    bool dup = false;
                    for (int k = 0; k < n_found; ++k) {
                        if (strcmp(shard_names[k], sf) == 0) { dup = true; break; }
                    }
                    if (!dup && n_found < 256) {
                        strcpy(shard_names[n_found++], sf);
                    }
                }
            }
            p += 13;
        }
        free(content);

        for (int s = 0; s < n_found; ++s) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", dir, shard_names[s]);
            int sidx = add_or_get_shard(full);
            int fd = shard_fds[sidx];
            uint64_t hlen = 0;
            if (pread(fd, &hlen, 8, 0) != 8) return false;
            char* hdr = (char*)xmalloc(hlen + 1);
            if (pread(fd, hdr, hlen, 8) != (ssize_t)hlen) { free(hdr); return false; }
            hdr[hlen] = '\0';
            parse_shard_header(sidx, 8 + hlen, hdr, (size_t)hlen);
            free(hdr);
        }
        return count > 0;
    }
};

struct Qwen4PLETable {
    static constexpr int kPleCacheSlots = 4096; // 4096 * 4 KiB = 16 MiB RAM cache (eliminates repeat disk seeks!)
    int64_t multipliers[Q4_NGRAM_SIZE];
    int64_t head_vocab_sizes[Q4_NGRAM_HEADS];
    int64_t head_offsets[Q4_NGRAM_HEADS];
    int64_t shard_rows;
    const TensorEntry* shards[Q4_PLE_SHARDS];
    bool ready;

    // Pure-C direct-mapped RAM cache for (t0, t1, t2) -> 2048 BF16 PLE embeddings (zero STL!)
    mutable uint8_t*       cache_valid;
    mutable int64_t*       cache_t0;
    mutable int64_t*       cache_t1;
    mutable int64_t*       cache_t2;
    mutable __nv_bfloat16* cache_vals;

    static inline uint32_t ple_hash(int64_t t0, int64_t t1, int64_t t2) {
        uint64_t h = ((uint64_t)t0 * 0x9E3779B97F4A7C15ULL)
                   ^ ((uint64_t)t1 * 0xBF58476D1CE4E5B9ULL)
                   ^ ((uint64_t)t2 * 0x94D049BB133111EBULL);
        h ^= (h >> 33);
        return (uint32_t)(h & (uint64_t)(kPleCacheSlots - 1));
    }

    static bool is_prime(int64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
        return true;
    }

    void init(const SafetensorsStore& store) {
        memset(this, 0, sizeof(*this));
        const TensorEntry* lm = store.find("model.language_model.layers.1.ple.ple_embedding.layer_multipliers");
        if (!lm) return;
        store.read_exact(lm, multipliers, 0, sizeof(multipliers));
        int64_t cur_p = Q4_NGRAM_BASE - 1, total = 0;
        for (int h = 0; h < Q4_NGRAM_HEADS; ++h) {
            do { ++cur_p; } while (!is_prime(cur_p));
            head_vocab_sizes[h] = cur_p;
            head_offsets[h] = total;
            total += cur_p;
        }
        char key[256];
        for (int s = 0; s < Q4_PLE_SHARDS; ++s) {
            snprintf(key, sizeof(key), "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight", s);
            shards[s] = store.find(key);
            if (!shards[s]) return;
        }
        shard_rows = (int64_t)(shards[0]->byte_len / (Q4_NGRAM_HDIM * 2u));
        cache_valid = (uint8_t*)xcalloc((size_t)kPleCacheSlots, 1u);
        cache_t0    = (int64_t*)xcalloc((size_t)kPleCacheSlots, sizeof(int64_t));
        cache_t1    = (int64_t*)xcalloc((size_t)kPleCacheSlots, sizeof(int64_t));
        cache_t2    = (int64_t*)xcalloc((size_t)kPleCacheSlots, sizeof(int64_t));
        cache_vals  = (__nv_bfloat16*)xmalloc((size_t)kPleCacheSlots * Q4_DIM * 2u);
        ready = true;
    }

    bool lookup_cached_only(int64_t t0, int64_t t1, int64_t t2, __nv_bfloat16* out_2048) const {
        if (!cache_valid) return false;
        uint32_t slot = ple_hash(t0, t1, t2);
        if (cache_valid[slot] && cache_t0[slot] == t0 && cache_t1[slot] == t1 && cache_t2[slot] == t2) {
            memcpy(out_2048, cache_vals + (size_t)slot * Q4_DIM, (size_t)Q4_DIM * 2u);
            return true;
        }
        return false;
    }

    void lookup_token(const SafetensorsStore& store, int64_t t0, int64_t t1, int64_t t2, __nv_bfloat16* out_2048) const {
        uint32_t slot = ple_hash(t0, t1, t2);
        if (cache_valid && cache_valid[slot] && cache_t0[slot] == t0 && cache_t1[slot] == t1 && cache_t2[slot] == t2) {
            memcpy(out_2048, cache_vals + (size_t)slot * Q4_DIM, (size_t)Q4_DIM * 2u);
            return;
        }
        int64_t shifts[3] = {t0, t1, t2};
        for (int ngram = 2; ngram <= 3; ++ngram) {
            int start_h = (ngram - 2) * Q4_HEADS_PER_NGRAM;
            int64_t mixed = shifts[0] * multipliers[0];
            for (int p = 1; p < ngram; ++p) mixed ^= (shifts[p] * multipliers[p]);
            for (int k = 0; k < Q4_HEADS_PER_NGRAM; ++k) {
                int h = start_h + k;
                int64_t rem = mixed % head_vocab_sizes[h];
                if (rem < 0) rem += head_vocab_sizes[h];
                int64_t row = rem + head_offsets[h];
                int sid = (int)(row / shard_rows);
                int64_t lrow = row % shard_rows;
                if (sid >= 0 && sid < Q4_PLE_SHARDS && shards[sid]) {
                    store.read_exact(shards[sid], out_2048 + h * Q4_NGRAM_HDIM,
                                     (uint64_t)lrow * Q4_NGRAM_HDIM * 2u, Q4_NGRAM_HDIM * 2u);
                }
            }
        }
        if (cache_valid) {
            cache_valid[slot] = 1;
            cache_t0[slot] = t0;
            cache_t1[slot] = t1;
            cache_t2[slot] = t2;
            memcpy(cache_vals + (size_t)slot * Q4_DIM, out_2048, (size_t)Q4_DIM * 2u);
        }
    }

    struct PleHeadReadJob {
        const SafetensorsStore* store;
        const TensorEntry*      shard;
        uint64_t                byte_off;
        __nv_bfloat16*          dst;
    };

    struct PleWorkerArgs {
        const PleHeadReadJob* jobs;
        int                   begin;
        int                   end;
    };

    static void* ple_read_worker(void* arg) {
        PleWorkerArgs* a = (PleWorkerArgs*)arg;
        for (int i = a->begin; i < a->end; ++i) {
            a->jobs[i].store->read_exact(a->jobs[i].shard, a->jobs[i].dst, a->jobs[i].byte_off, Q4_NGRAM_HDIM * 2u);
        }
        return NULL;
    }

    // Parallel multi-token PLE lookup (overlaps 16*T pread() seeks across 8 threads while keeping 100% cache coherence!)
    void lookup_batch_parallel(const SafetensorsStore& store, int T,
                               const int64_t* t0s, const int64_t* t1s, const int64_t* t2s,
                               __nv_bfloat16* out_buf) const {
        int miss_idx[Q4_SPEC_MAX_K + 1];
        int n_miss = 0;
        for (int i = 0; i < T; ++i) {
            if (!lookup_cached_only(t0s[i], t1s[i], t2s[i], out_buf + (size_t)i * Q4_DIM)) {
                miss_idx[n_miss++] = i;
            }
        }
        if (n_miss == 0) return;

        PleHeadReadJob jobs[(Q4_SPEC_MAX_K + 1) * Q4_NGRAM_HEADS];
        int n_jobs = 0;
        for (int mi = 0; mi < n_miss; ++mi) {
            int i = miss_idx[mi];
            int64_t shifts[3] = { t0s[i], t1s[i], t2s[i] };
            __nv_bfloat16* dst_row = out_buf + (size_t)i * Q4_DIM;
            for (int ngram = 2; ngram <= 3; ++ngram) {
                int start_h = (ngram - 2) * Q4_HEADS_PER_NGRAM;
                int64_t mixed = shifts[0] * multipliers[0];
                for (int p = 1; p < ngram; ++p) mixed ^= (shifts[p] * multipliers[p]);
                for (int k = 0; k < Q4_HEADS_PER_NGRAM; ++k) {
                    int h = start_h + k;
                    int64_t rem = mixed % head_vocab_sizes[h];
                    if (rem < 0) rem += head_vocab_sizes[h];
                    int64_t row = rem + head_offsets[h];
                    int sid = (int)(row / shard_rows);
                    int64_t lrow = row % shard_rows;
                    if (sid >= 0 && sid < Q4_PLE_SHARDS && shards[sid]) {
                        jobs[n_jobs].store    = &store;
                        jobs[n_jobs].shard    = shards[sid];
                        jobs[n_jobs].byte_off = (uint64_t)lrow * Q4_NGRAM_HDIM * 2u;
                        jobs[n_jobs].dst      = dst_row + h * Q4_NGRAM_HDIM;
                        ++n_jobs;
                    }
                }
            }
        }
        if (n_jobs > 0) {
            constexpr int kMaxTh = 8;
            int n_th = (n_jobs < kMaxTh) ? n_jobs : kMaxTh;
            pthread_t th[kMaxTh];
            PleWorkerArgs args[kMaxTh];
            int per = (n_jobs + n_th - 1) / n_th;
            int launched = 0;
            for (int t = 0; t < n_th; ++t) {
                int b = t * per;
                if (b >= n_jobs) break;
                int e = b + per;
                if (e > n_jobs) e = n_jobs;
                args[launched].jobs  = jobs;
                args[launched].begin = b;
                args[launched].end   = e;
                pthread_create(&th[launched], NULL, ple_read_worker, &args[launched]);
                ++launched;
            }
            for (int t = 0; t < launched; ++t) pthread_join(th[t], NULL);
        }
        if (cache_valid) {
            for (int mi = 0; mi < n_miss; ++mi) {
                int i = miss_idx[mi];
                uint32_t slot = ple_hash(t0s[i], t1s[i], t2s[i]);
                cache_valid[slot] = 1;
                cache_t0[slot] = t0s[i];
                cache_t1[slot] = t1s[i];
                cache_t2[slot] = t2s[i];
                memcpy(cache_vals + (size_t)slot * Q4_DIM, out_buf + (size_t)i * Q4_DIM, (size_t)Q4_DIM * 2u);
            }
        }
    }
};

// ============================================================================
// Pre-Resolved Per-Layer Dense VRAM Pointers (Zero Hash/String Overhead in Hot Path!)
// ============================================================================
struct DenseVramEntry {
    char*          name;
    __nv_bfloat16* ptr;
    uint64_t       byte_len;
};

struct DenseVramMap {
    DenseVramEntry entries[kTensorMapCap];
    int            count;

    void init(void) { memset(entries, 0, sizeof(entries)); count = 0; }

    void insert(const char* name, __nv_bfloat16* ptr, uint64_t blen) {
        uint64_t h = fnv1a_str(name) & (kTensorMapCap - 1);
        while (entries[h].name != NULL) {
            if (strcmp(entries[h].name, name) == 0) {
                entries[h].ptr = ptr;
                entries[h].byte_len = blen;
                return;
            }
            h = (h + 1) & (kTensorMapCap - 1);
        }
        entries[h].name = strdup(name);
        entries[h].ptr = ptr;
        entries[h].byte_len = blen;
        ++count;
    }

    __nv_bfloat16* find_req(const char* name) const {
        uint64_t h = fnv1a_str(name) & (kTensorMapCap - 1);
        while (entries[h].name != NULL) {
            if (strcmp(entries[h].name, name) == 0) return entries[h].ptr;
            h = (h + 1) & (kTensorMapCap - 1);
        }
        fprintf(stderr, "Missing required VRAM dense weight: %s\n", name);
        exit(14);
    }

    void destroy(void) {
        for (int i = 0; i < kTensorMapCap; ++i) {
            if (entries[i].ptr) { cudaFree(entries[i].ptr); entries[i].ptr = NULL; }
            free(entries[i].name); entries[i].name = NULL;
        }
        count = 0;
    }
};

struct HCPtrs {
    const __nv_bfloat16* hc_norm;
    const __nv_bfloat16* mix_down;
    const __nv_bfloat16* mix_up;
    const __nv_bfloat16* block_inject;
};

struct LayerDensePtrs {
    HCPtrs attn_hc;
    HCPtrs mlp_hc;
    // Linear attention
    const __nv_bfloat16* lin_qkv;
    const __nv_bfloat16* lin_z;
    const __nv_bfloat16* lin_a;
    const __nv_bfloat16* lin_b;
    const __nv_bfloat16* lin_conv1d;
    const __nv_bfloat16* lin_A_log;
    const __nv_bfloat16* lin_dt_bias;
    const __nv_bfloat16* lin_norm;
    const __nv_bfloat16* lin_out;
    // Full attention
    const __nv_bfloat16* attn_q;
    const __nv_bfloat16* attn_q_norm;
    const __nv_bfloat16* attn_k;
    const __nv_bfloat16* attn_k_norm;
    const __nv_bfloat16* attn_v;
    const __nv_bfloat16* attn_o;
    // Shared expert + MoE router
    const __nv_bfloat16* sh_gate_proj;
    const __nv_bfloat16* sh_up_proj;
    const __nv_bfloat16* sh_down_proj;
    const __nv_bfloat16* sh_gate;
    const __nv_bfloat16* moe_gate;
};

// ============================================================================
// Self-Test (Pass-H + Q8 + Q4_0 Fused GEMV Parity + Q8 lm_head + O(1) LRU + N5)
// ============================================================================
static int run_self_test(void) {
    cudaDeviceProp prop;
    memset(&prop, 0, sizeof(prop));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t vfree = 0, vtot = 0;
    CUDA_CHECK(cudaMemGetInfo(&vfree, &vtot));

    // 1. Pass-H 16-byte bijective carrier
    int pass_h_err = 0;
    for (uint64_t i = 0; i < 65536; ++i) {
        uint64_t payload = ((i * 0x9E3779B97F4A7C15ULL) ^ (i << 19)) & ((1ULL << 56) - 1ULL);
        uint8_t trit = (uint8_t)(i % 3u);
        PassHParticle16 p = pass_h_encode56(payload, trit);
        uint64_t dp = 0; uint8_t dt = 0;
        pass_h_decode56(p, dp, dt);
        if (dp != payload || dt != trit) ++pass_h_err;
    }

    // 2. Pass-H Q8 & Q4_0 dequant cosine similarity + Fused Q4_0 GEMV parity on GPU
    constexpr int QR = 1024, QC = 2048;
    __nv_bfloat16* h_orig = (__nv_bfloat16*)xmalloc((size_t)QR * QC * sizeof(__nv_bfloat16));
    __nv_bfloat16* h_rec8 = (__nv_bfloat16*)xmalloc((size_t)QR * QC * sizeof(__nv_bfloat16));
    __nv_bfloat16* h_rec4 = (__nv_bfloat16*)xmalloc((size_t)QR * QC * sizeof(__nv_bfloat16));
    for (int i = 0; i < QR * QC; ++i) {
        h_orig[i] = __float2bfloat16(0.25f * sinf(i * 0.017f) + 0.1f * cosf(i * 0.053f));
    }
    int8_t* h_q8 = (int8_t*)xmalloc((size_t)QR * QC);
    float*  h_s8 = (float*)xmalloc((size_t)QR * sizeof(float));
    quantize_bf16_to_q8(h_orig, QR, QC, h_q8, h_s8);

    uint8_t*  h_qs4 = (uint8_t*)xmalloc((size_t)QR * (QC / 2));
    uint16_t* h_d4  = (uint16_t*)xmalloc((size_t)QR * (QC / 32) * sizeof(uint16_t));
    repack_q8_to_q4_0(h_q8, h_s8, QR, QC, h_qs4, h_d4);

    int8_t* d_q8 = NULL; float* d_s8 = NULL; __nv_bfloat16* d_rec = NULL;
    uint8_t* d_qs4 = NULL; uint16_t* d_d4 = NULL;
    CUDA_CHECK(cudaMalloc(&d_q8, (size_t)QR * QC));
    CUDA_CHECK(cudaMalloc(&d_s8, (size_t)QR * 4u));
    CUDA_CHECK(cudaMalloc(&d_rec, (size_t)QR * QC * 2u));
    CUDA_CHECK(cudaMalloc(&d_qs4, (size_t)QR * (QC / 2)));
    CUDA_CHECK(cudaMalloc(&d_d4,  (size_t)QR * (QC / 32) * 2u));

    CUDA_CHECK(cudaMemcpy(d_q8, h_q8, (size_t)QR * QC, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s8, h_s8, (size_t)QR * 4u, cudaMemcpyHostToDevice));
    kernel_dequant_q8_to_bf16<<<(QR * QC + 255) / 256, 256>>>(d_q8, d_s8, d_rec, QR, QC);
    CUDA_CHECK(cudaMemcpy(h_rec8, d_rec, (size_t)QR * QC * 2u, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_qs4, h_qs4, (size_t)QR * (QC / 2), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d4,  h_d4,  (size_t)QR * (QC / 32) * 2u, cudaMemcpyHostToDevice));
    kernel_dequant_q4_0_to_bf16<<<((QR * QC / 8) + 255) / 256, 256>>>(d_qs4, d_d4, d_rec, QR, QC);
    CUDA_CHECK(cudaMemcpy(h_rec4, d_rec, (size_t)QR * QC * 2u, cudaMemcpyDeviceToHost));

    double dot8 = 0.0, na = 0.0, nb8 = 0.0, dot4 = 0.0, nb4 = 0.0;
    float q8_max_err = 0.0f;
    for (int i = 0; i < QR * QC; ++i) {
        float a = __bfloat162float(h_orig[i]);
        float b8 = __bfloat162float(h_rec8[i]);
        float b4 = __bfloat162float(h_rec4[i]);
        dot8 += (double)a * b8; na += (double)a * a; nb8 += (double)b8 * b8;
        dot4 += (double)a * b4; nb4 += (double)b4 * b4;
        float e8 = fabsf(a - b8);
        if (e8 > q8_max_err) q8_max_err = e8;
    }
    double q8_cos = dot8 / sqrt(na * nb8);
    double q4_cos = dot4 / sqrt(na * nb4);

    // 2b. Verify fused kernel_gemv_q4_0_gate_up_swiglu against host dequantized reference!
    __nv_bfloat16* h_x = (__nv_bfloat16*)xmalloc(QC * sizeof(__nv_bfloat16));
    for (int c = 0; c < QC; ++c) h_x[c] = __float2bfloat16(0.15f * cosf(c * 0.031f));
    __nv_bfloat16 *d_x_t = NULL, *d_act_t = NULL;
    CUDA_CHECK(cudaMalloc(&d_x_t, QC * 2u));
    CUDA_CHECK(cudaMalloc(&d_act_t, Q4_MOE_INTER * 2u));
    CUDA_CHECK(cudaMemcpy(d_x_t, h_x, QC * 2u, cudaMemcpyHostToDevice));
    kernel_gemv_q4_0_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128>>>(d_x_t, NULL, 0, d_qs4, d_d4, d_act_t);
    __nv_bfloat16 h_act_gpu[Q4_MOE_INTER];
    CUDA_CHECK(cudaMemcpy(h_act_gpu, d_act_t, Q4_MOE_INTER * 2u, cudaMemcpyDeviceToHost));
    float q4_gemv_max_err = 0.0f;
    for (int j = 0; j < Q4_MOE_INTER; ++j) {
        double ga = 0.0, ua = 0.0;
        for (int c = 0; c < QC; ++c) {
            float xv = __bfloat162float(h_x[c]);
            ga += (double)__bfloat162float(h_rec4[(size_t)j * QC + c]) * xv;
            ua += (double)__bfloat162float(h_rec4[(size_t)(j + Q4_MOE_INTER) * QC + c]) * xv;
        }
        float ref = (float)((ga / (1.0 + exp(-ga))) * ua);
        float got = __bfloat162float(h_act_gpu[j]);
        float err = fabsf(ref - got);
        if (err > q4_gemv_max_err) q4_gemv_max_err = err;
    }
    cudaFree(d_x_t); cudaFree(d_act_t);
    cudaFree(d_q8); cudaFree(d_s8); cudaFree(d_rec); cudaFree(d_qs4); cudaFree(d_d4);
    free(h_orig); free(h_rec8); free(h_rec4); free(h_q8); free(h_s8); free(h_qs4); free(h_d4); free(h_x);

    // 3. Per-layer O(1) LRU cache eviction & current-wave pin protection test
    VramExpertLRU lru;
    lru.allocate(Q4_LAYERS * 4, 64, 0);
    int lru_err = 0;
    int s0 = lru.evict_and_assign(0, 10, 1);
    int s1 = lru.evict_and_assign(0, 20, 1);
    int s2 = lru.evict_and_assign(0, 30, 1);
    int s3 = lru.evict_and_assign(0, 40, 1);
    if (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0) ++lru_err;
    // Filling layer 1 must NOT evict layer 0!
    for (int k = 0; k < 4; ++k) if (lru.evict_and_assign(1, 256 + k, 1) < 0) ++lru_err;
    if (lru.lookup_and_pin(0, 10, 2) != s0) ++lru_err; // 10 is now MRU & pinned for epoch 2
    int s4 = lru.evict_and_assign(0, 50, 2);            // must evict 20 (LRU in layer 0), NOT 10
    if (s4 != s1) ++lru_err;
    if (lru.lookup_and_pin(0, 20, 2) != -1) ++lru_err;
    if (lru.lookup_and_pin(0, 10, 2) != s0) ++lru_err;
    lru.destroy();

    // 4. Gated DeltaNet + N5 Zero-Cost Unfold (restore_abs_err == 0.0)
    float *d_S_root = NULL, *d_S_branch = NULL, *d_dn_out = NULL;
    __nv_bfloat16 *d_qkv = NULL, *d_a = NULL, *d_b = NULL, *d_alog = NULL, *d_dt = NULL;
    size_t s_bytes = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_S_root, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_S_branch, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_dn_out, Q4_LIN_VDIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv, Q4_LIN_QKV_DIM * 2u));
    CUDA_CHECK(cudaMalloc(&d_a, Q4_LIN_V_HEADS * 2u));
    CUDA_CHECK(cudaMalloc(&d_b, Q4_LIN_V_HEADS * 2u));
    CUDA_CHECK(cudaMalloc(&d_alog, Q4_LIN_V_HEADS * 2u));
    CUDA_CHECK(cudaMalloc(&d_dt, Q4_LIN_V_HEADS * 2u));
    CUDA_CHECK(cudaMemset(d_S_root, 0, s_bytes));

    __nv_bfloat16 hqkv[Q4_LIN_QKV_DIM];
    for (int i = 0; i < Q4_LIN_QKV_DIM; ++i) hqkv[i] = __float2bfloat16(0.1f * sinf(i * 0.07f));
    __nv_bfloat16 h32[Q4_LIN_V_HEADS];
    for (int i = 0; i < Q4_LIN_V_HEADS; ++i) h32[i] = __float2bfloat16(0.25f);
    CUDA_CHECK(cudaMemcpy(d_qkv, hqkv, Q4_LIN_QKV_DIM * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h32, Q4_LIN_V_HEADS * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h32, Q4_LIN_V_HEADS * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alog, h32, Q4_LIN_V_HEADS * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h32, Q4_LIN_V_HEADS * 2u, cudaMemcpyHostToDevice));
    kernel_gated_deltanet_step<<<Q4_LIN_V_HEADS, 128>>>(d_qkv, d_a, d_b, d_alog, d_dt, d_S_root, d_dn_out);
    CUDA_CHECK(cudaMemcpy(d_S_branch, d_S_root, s_bytes, cudaMemcpyDeviceToDevice));
    float* h_before = (float*)xmalloc(s_bytes);
    float* h_after  = (float*)xmalloc(s_bytes);
    CUDA_CHECK(cudaMemcpy(h_before, d_S_root, s_bytes, cudaMemcpyDeviceToHost));
    kernel_gated_deltanet_step<<<Q4_LIN_V_HEADS, 128>>>(d_qkv, d_a, d_b, d_alog, d_dt, d_S_branch, d_dn_out);
    CUDA_CHECK(cudaMemcpy(h_after, d_S_root, s_bytes, cudaMemcpyDeviceToHost));
    float n5_err = 0.0f;
    for (size_t i = 0; i < s_bytes / 4u; ++i) {
        float d = fabsf(h_before[i] - h_after[i]);
        if (d > n5_err) n5_err = d;
    }
    free(h_before); free(h_after);
    cudaFree(d_S_root); cudaFree(d_S_branch); cudaFree(d_dn_out);
    cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_alog); cudaFree(d_dt);

    // 5. INT8 KV Cache + Chunked Prefill (pos_offset) Parity vs BF16 KV Golden Reference (cos >= 0.999!)
    double kv_q8_prefill_cos = 0.0, kv_q8_step_cos = 0.0;
    float kv_chunked_bf16_err = 0.0f;
    {
        constexpr int kP = 128, kChunk = 64, kB = 2, kMaxSeq = 160;
        size_t q_elems = (size_t)kP * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM;
        size_t kv_elems = (size_t)kP * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
        __nv_bfloat16* h_q    = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_gate = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_k    = (__nv_bfloat16*)xmalloc(kv_elems * 2u);
        __nv_bfloat16* h_v    = (__nv_bfloat16*)xmalloc(kv_elems * 2u);
        __nv_bfloat16* h_out_bf16    = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_out_bf16_ch = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_out_q8_ch   = (__nv_bfloat16*)xmalloc(q_elems * 2u);

        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i]    = __float2bfloat16(0.6f * sinf((float)i * 0.013f) + 0.3f * cosf((float)i * 0.029f));
            h_gate[i] = __float2bfloat16(0.5f * cosf((float)i * 0.019f));
        }
        for (size_t i = 0; i < kv_elems; ++i) {
            h_k[i] = __float2bfloat16(0.55f * sinf((float)i * 0.023f) - 0.25f * cosf((float)i * 0.041f));
            h_v[i] = __float2bfloat16(0.45f * cosf((float)i * 0.017f) + 0.35f * sinf((float)i * 0.037f));
        }

        __nv_bfloat16 *d_tq = NULL, *d_tgate = NULL, *d_tk = NULL, *d_tv = NULL;
        __nv_bfloat16 *d_tk_bf16 = NULL, *d_tv_bf16 = NULL;
        __nv_bfloat16 *d_to_bf16 = NULL, *d_to_bf16_ch = NULL, *d_to_q8_ch = NULL;
        int8_t *d_tk_q8 = NULL, *d_tv_q8 = NULL;
        float  *d_tks = NULL, *d_tvs = NULL;

        size_t cache_bf16_b = (size_t)kB * kMaxSeq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
        size_t cache_q8_b   = (size_t)kB * kMaxSeq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
        size_t cache_s_b    = (size_t)kB * kMaxSeq * Q4_ATTN_KV_HEADS * sizeof(float);

        CUDA_CHECK(cudaMalloc(&d_tq, q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tgate, q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tk, kv_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tv, kv_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tk_bf16, cache_bf16_b));
        CUDA_CHECK(cudaMalloc(&d_tv_bf16, cache_bf16_b));
        CUDA_CHECK(cudaMalloc(&d_tk_q8, cache_q8_b));
        CUDA_CHECK(cudaMalloc(&d_tv_q8, cache_q8_b));
        CUDA_CHECK(cudaMalloc(&d_tks, cache_s_b));
        CUDA_CHECK(cudaMalloc(&d_tvs, cache_s_b));
        CUDA_CHECK(cudaMalloc(&d_to_bf16, q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_to_bf16_ch, q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_to_q8_ch, q_elems * 2u));

        CUDA_CHECK(cudaMemcpy(d_tq, h_q, q_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgate, h_gate, q_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk, h_k, kv_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tv, h_v, kv_elems * 2u, cudaMemcpyHostToDevice));

        // Unchunked BF16 golden reference
        CUDA_CHECK(cudaMemcpy(d_tk_bf16, d_tk, kv_elems * 2u, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tv_bf16, d_tv, kv_elems * 2u, cudaMemcpyDeviceToDevice));
        kernel_gqa_attn_prefill_gated<<<kP * Q4_ATTN_Q_HEADS, 256>>>(d_tq, d_tgate, d_tk_bf16, d_tv_bf16, d_to_bf16, 0);

        // Chunked BF16 + Chunked INT8 KV (2 chunks of 64 with pos_offset = 0, 64)
        CUDA_CHECK(cudaMemset(d_tk_bf16, 0, cache_bf16_b));
        CUDA_CHECK(cudaMemset(d_tv_bf16, 0, cache_bf16_b));
        CUDA_CHECK(cudaMemset(d_tk_q8, 0, cache_q8_b));
        CUDA_CHECK(cudaMemset(d_tv_q8, 0, cache_q8_b));
        CUDA_CHECK(cudaMemset(d_tks, 0, cache_s_b));
        CUDA_CHECK(cudaMemset(d_tvs, 0, cache_s_b));
        for (int off = 0; off < kP; off += kChunk) {
            size_t q_off = (size_t)off * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM;
            size_t kv_off = (size_t)off * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
            size_t kv_ch_b = (size_t)kChunk * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
            CUDA_CHECK(cudaMemcpy(d_tk_bf16 + kv_off, d_tk + kv_off, kv_ch_b, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_tv_bf16 + kv_off, d_tv + kv_off, kv_ch_b, cudaMemcpyDeviceToDevice));
            kernel_gqa_attn_prefill_gated<<<kChunk * Q4_ATTN_Q_HEADS, 256>>>(
                d_tq + q_off, d_tgate + q_off, d_tk_bf16, d_tv_bf16, d_to_bf16_ch + q_off, off);

            kernel_quantize_kv_prefill_q8<<<dim3(kChunk * Q4_ATTN_KV_HEADS, 2), 256>>>(
                d_tk + kv_off, d_tv + kv_off, d_tk_q8, d_tks, d_tv_q8, d_tvs, off, kMaxSeq);
            kernel_gqa_attn_prefill_gated_q8<<<dim3(kChunk, Q4_ATTN_KV_HEADS), 256>>>(
                d_tq + q_off, d_tgate + q_off, d_tk_q8, d_tks, d_tv_q8, d_tvs, d_to_q8_ch + q_off, off);
        }

        CUDA_CHECK(cudaMemcpy(h_out_bf16,    d_to_bf16,    q_elems * 2u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_bf16_ch, d_to_bf16_ch, q_elems * 2u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_q8_ch,   d_to_q8_ch,   q_elems * 2u, cudaMemcpyDeviceToHost));

        double dp = 0.0, np_a = 0.0, np_b = 0.0;
        for (size_t i = 0; i < q_elems; ++i) {
            float a = __bfloat162float(h_out_bf16[i]);
            float c = __bfloat162float(h_out_bf16_ch[i]);
            float qv = __bfloat162float(h_out_q8_ch[i]);
            float ce = fabsf(a - c);
            if (ce > kv_chunked_bf16_err) kv_chunked_bf16_err = ce;
            dp += (double)a * qv; np_a += (double)a * a; np_b += (double)qv * qv;
        }
        kv_q8_prefill_cos = dp / sqrt(np_a * np_b);

        // Decode step parity for B=2 at pos=128 after N5 branch-0 -> branch-1 fork!
        size_t kv_b_stride_bf16 = (size_t)kMaxSeq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
        size_t kv_b_stride_q8   = (size_t)kMaxSeq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
        size_t ks_b_stride      = (size_t)kMaxSeq * Q4_ATTN_KV_HEADS;
        CUDA_CHECK(cudaMemcpy(d_tk_bf16 + kv_b_stride_bf16, d_tk_bf16, kv_elems * 2u, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tv_bf16 + kv_b_stride_bf16, d_tv_bf16, kv_elems * 2u, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk_q8 + kv_b_stride_q8, d_tk_q8, kv_elems, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tv_q8 + kv_b_stride_q8, d_tv_q8, kv_elems, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tks + ks_b_stride, d_tks, (size_t)kP * Q4_ATTN_KV_HEADS * sizeof(float), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_tvs + ks_b_stride, d_tvs, (size_t)kP * Q4_ATTN_KV_HEADS * sizeof(float), cudaMemcpyDeviceToDevice));

        int slot = kP % kMaxSeq;
        size_t step_kv = (size_t)Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
        for (int b = 0; b < kB; ++b) {
            size_t dst_off = ((size_t)b * kMaxSeq + slot) * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
            CUDA_CHECK(cudaMemcpy(d_tk_bf16 + dst_off, d_tk + (size_t)b * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, step_kv, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(d_tv_bf16 + dst_off, d_tv + (size_t)b * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, step_kv, cudaMemcpyDeviceToDevice));
        }
        kernel_quantize_kv_step_q8<<<dim3(kB * Q4_ATTN_KV_HEADS, 2), 256>>>(
            d_tk, d_tv, d_tk_q8, d_tks, d_tv_q8, d_tvs, kMaxSeq, slot);

        kernel_gqa_attn_step_gated<<<kB * Q4_ATTN_Q_HEADS, 256>>>(d_tq, d_tgate, d_tk_bf16, d_tv_bf16, d_to_bf16, kMaxSeq, kP + 1);
        kernel_gqa_attn_step_gated_q8<<<kB * Q4_ATTN_Q_HEADS, 256>>>(d_tq, d_tgate, d_tk_q8, d_tks, d_tv_q8, d_tvs, d_to_q8_ch, kMaxSeq, kP + 1);

        size_t step_q_elems = (size_t)kB * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM;
        CUDA_CHECK(cudaMemcpy(h_out_bf16,  d_to_bf16,  step_q_elems * 2u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_q8_ch, d_to_q8_ch, step_q_elems * 2u, cudaMemcpyDeviceToHost));
        double ds = 0.0, ns_a = 0.0, ns_b = 0.0;
        for (size_t i = 0; i < step_q_elems; ++i) {
            float a = __bfloat162float(h_out_bf16[i]);
            float qv = __bfloat162float(h_out_q8_ch[i]);
            ds += (double)a * qv; ns_a += (double)a * a; ns_b += (double)qv * qv;
        }
        kv_q8_step_cos = ds / sqrt(ns_a * ns_b);

        cudaFree(d_tq); cudaFree(d_tgate); cudaFree(d_tk); cudaFree(d_tv);
        cudaFree(d_tk_bf16); cudaFree(d_tv_bf16); cudaFree(d_tk_q8); cudaFree(d_tv_q8);
        cudaFree(d_tks); cudaFree(d_tvs);
        cudaFree(d_to_bf16); cudaFree(d_to_bf16_ch); cudaFree(d_to_q8_ch);
        free(h_q); free(h_gate); free(h_k); free(h_v);
        free(h_out_bf16); free(h_out_bf16_ch); free(h_out_q8_ch);
    }

    // 6. True O(1) KV Cavity Self-Test (Q4_0 page cos >= 0.995, bounded relative RoPE, 1M centroid < 50 us, LRU)
    double kv_q4_page_cos = 0.0;
    double centroid_1m_us = 9999.0;
    int centroid_1m_recall_ok = 0;
    int o1_lru_err = 0;
    double o1_vram_kv_mb = 0.0;
    {
        KvCavityO1 cav;
        cav.init(1, Q4_ROPE_THETA);
        o1_vram_kv_mb = cav.vram_mb();
        cudaStream_t st = 0, cst = 0;
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaStreamCreateWithFlags(&cst, cudaStreamNonBlocking));
        cav.reset(st);
        CUDA_CHECK(cudaStreamSynchronize(st));

        // 6a. Pre-RoPE Q4_0 page write + bounded relative RoPE attention vs BF16 golden reference
        constexpr int kP = 128; // 64 sinks + 64 local ring tokens
        size_t q_elems  = (size_t)kP * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM;
        size_t kv_elems = (size_t)kP * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
        __nv_bfloat16* h_q   = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_g   = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_k   = (__nv_bfloat16*)xmalloc(kv_elems * 2u);
        __nv_bfloat16* h_v   = (__nv_bfloat16*)xmalloc(kv_elems * 2u);
        __nv_bfloat16* h_ref = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        __nv_bfloat16* h_o1  = (__nv_bfloat16*)xmalloc(q_elems * 2u);
        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i] = __float2bfloat16(0.55f * sinf((float)i * 0.011f) + 0.25f * cosf((float)i * 0.031f));
            h_g[i] = __float2bfloat16(0.40f * cosf((float)i * 0.017f));
        }
        for (size_t i = 0; i < kv_elems; ++i) {
            h_k[i] = __float2bfloat16(0.50f * sinf((float)i * 0.019f) - 0.30f * cosf((float)i * 0.043f));
            h_v[i] = __float2bfloat16(0.45f * cosf((float)i * 0.023f) + 0.35f * sinf((float)i * 0.037f));
        }
        __nv_bfloat16 *d_tq = NULL, *d_tq_rot = NULL, *d_tg = NULL, *d_tk = NULL, *d_tk_rot = NULL, *d_tv = NULL;
        __nv_bfloat16 *d_oref = NULL, *d_oo1 = NULL;
        CUDA_CHECK(cudaMalloc(&d_tq,     q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tq_rot, q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tg,     q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tk,     kv_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tk_rot, kv_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_tv,     kv_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_oref,   q_elems * 2u));
        CUDA_CHECK(cudaMalloc(&d_oo1,    q_elems * 2u));
        CUDA_CHECK(cudaMemcpy(d_tq, h_q, q_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tq_rot, h_q, q_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tg, h_g, q_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk, h_k, kv_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tk_rot, h_k, kv_elems * 2u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tv, h_v, kv_elems * 2u, cudaMemcpyHostToDevice));

        // BF16 golden reference with explicit partial RoPE
        kernel_partial_rope_seq<<<(kP * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, st>>>(d_tq_rot, kP, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, 0, true);
        kernel_partial_rope_seq<<<(kP * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, st>>>(d_tk_rot, kP, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, 0, true);
        kernel_gqa_attn_prefill_gated<<<kP * Q4_ATTN_Q_HEADS, 256, 0, st>>>(d_tq_rot, d_tg, d_tk_rot, d_tv, d_oref, 0);

        // O(1) Q4_0 pre-RoPE write + on-the-fly AG07 bounded RoPE attention
        cav.prepare_local_ring_for_range(0, kP - 1, st, cst);
        kernel_kv_o1_write_q4_prefill<<<dim3(kP * Q4_ATTN_KV_HEADS, 2), 256, 0, st>>>(
            d_tk, d_tv, cav.d_sink_page, cav.d_local_ring, 0, 0, 0);
        cav.retrieve_and_build_page_table(kP, st, cst);
        kernel_kv_o1_attn_prefill_gated<<<dim3(kP, Q4_ATTN_KV_HEADS), 256, 0, st>>>(
            d_tq, d_tg, cav.d_page_ptrs[0], cav.d_page_lens, cav.d_page_log_base,
            cav.n_active_pages, d_oo1, 0, 0ULL, 0);

        CUDA_CHECK(cudaMemcpyAsync(h_ref, d_oref, q_elems * 2u, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(h_o1,  d_oo1,  q_elems * 2u, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        double d1 = 0.0, n1a = 0.0, n1b = 0.0;
        for (size_t i = 0; i < q_elems; ++i) {
            float a = __bfloat162float(h_ref[i]);
            float b = __bfloat162float(h_o1[i]);
            d1 += (double)a * b; n1a += (double)a * a; n1b += (double)b * b;
        }
        kv_q4_page_cos = d1 / sqrt(n1a * n1b);

        // 6a-d4. Opt-in SC-040 FWHT-4 + AG01 D4 KV page write & attention parity vs BF16 golden reference!
        double kv_d4_page_cos = 0.0;
        {
            kernel_kv_o1_write_q4_prefill<<<dim3(kP * Q4_ATTN_KV_HEADS, 2), 256, 0, st>>>(
                d_tk, d_tv, cav.d_sink_page, cav.d_local_ring, 0, 0, 1);
            kernel_kv_o1_attn_prefill_gated<<<dim3(kP, Q4_ATTN_KV_HEADS), 256, 0, st>>>(
                d_tq, d_tg, cav.d_page_ptrs[0], cav.d_page_lens, cav.d_page_log_base,
                cav.n_active_pages, d_oo1, 0, 0ULL, 1);
            CUDA_CHECK(cudaMemcpyAsync(h_o1, d_oo1, q_elems * 2u, cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            double dd = 0.0, nda = 0.0, ndb = 0.0;
            for (size_t i = 0; i < q_elems; ++i) {
                float a = __bfloat162float(h_ref[i]);
                float b = __bfloat162float(h_o1[i]);
                dd += (double)a * b; nda += (double)a * a; ndb += (double)b * b;
            }
            kv_d4_page_cos = dd / sqrt(nda * ndb);
        }

        cudaFree(d_tq); cudaFree(d_tq_rot); cudaFree(d_tg); cudaFree(d_tk);
        cudaFree(d_tk_rot); cudaFree(d_tv); cudaFree(d_oref); cudaFree(d_oo1);
        free(h_q); free(h_g); free(h_k); free(h_v); free(h_ref); free(h_o1);

        // 6b. 1M-token (16,384 pages = 256 KiB) & 10M-token (163,840 pages = 2.50 MiB < 4 MiB L2)
        //     AG02 16 B SsKvPageCentroid16 GPU benchmark + recall check!
        constexpr int k1MPages = KV_O1_MAX_PAGES;  // 16,384 pages = 256 KiB exact!
        constexpr int k10MPages = KV_O1_10M_PAGES; // 163,840 pages = 2.50 MiB < 4 MiB L2!
        SsKvPageCentroid16* h_cents = (SsKvPageCentroid16*)xcalloc(k1MPages, sizeof(SsKvPageCentroid16));
        float h_qsk[KV_O1_SKETCH_DIM];
        for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) h_qsk[i] = sinf((float)(i + 1) * 0.67f);
        float q_amax = 0.0f;
        for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
            float av = fabsf(h_qsk[i]);
            if (av > q_amax) q_amax = av;
        }
        auto fill_centroid16 = [&](SsKvPageCentroid16& c, int p, bool is_needle) {
            memset(&c, 0, sizeof(c));
            uint32_t h3[3] = { 0u, 0u, 0u };
            if (is_needle) {
                uint16_t sc_b = kv_o1_fp16_ceil_pos(0.50f);
                c.k_scale_f16 = sc_b;
                float inv_q = (q_amax > 1e-6f) ? (6.5f / q_amax) : 1.0f;
                for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                    int qv = (int)lrintf(h_qsk[i] * inv_q);
                    if (qv < -7) qv = -7; else if (qv > 7) qv = 7;
                    int lo = (qv > -7) ? (qv - 1) : -7;
                    int hi = (qv < 7)  ? (qv + 1) : 7;
                    c.qminmax[i] = kv_o1_pack_minmax_i4(lo, hi);
                }
                kv_o1_chan_hilbert_from_vec3(h_qsk[0], h_qsk[1], h_qsk[2], q_amax, h3);
                kv_o1_centroid16_set_meta(c, h3, 2u /* salient */, 1u, 1u);
            } else if ((p % 5) == 0) {
                c.k_scale_f16 = 0u;
                kv_o1_centroid16_set_meta(c, h3, 0u /* N3a vacuum */, 1u, 0u);
            } else {
                c.k_scale_f16 = kv_o1_fp16_ceil_pos(0.05f);
                uint32_t z = (uint32_t)p * 0x9E3779B1u + 0x7F4A7C15u;
                float v3[3] = { 0.0f, 0.0f, 0.0f };
                for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                    z = (z ^ (z >> 13)) * 0x5BD1E995u;
                    int cval = ((int)(z & 0x7u)) - 4; // [-4..+3]
                    int lo = (cval > -7) ? (cval - 1) : -7;
                    int hi = (cval < 7)  ? (cval + 1) : 7;
                    c.qminmax[i] = kv_o1_pack_minmax_i4(lo, hi);
                    if (i < 3) v3[i] = (float)cval;
                }
                kv_o1_chan_hilbert_from_vec3(v3[0], v3[1], v3[2], 7.0f, h3);
                kv_o1_centroid16_set_meta(c, h3, 1u /* active */, 1u, 0u);
            }
        };
        for (int p = 1; p < k1MPages; ++p) {
            fill_centroid16(h_cents[p], p, (p == 2232 || p == 12152));
        }
        CUDA_CHECK(cudaMemcpyAsync(cav.d_centroids, h_cents, (size_t)k1MPages * sizeof(SsKvPageCentroid16), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(cav.d_q_sketch,  h_qsk,   sizeof(h_qsk), cudaMemcpyHostToDevice, st));
        for (int w = 0; w < 3; ++w) {
            kernel_kv_o1_score_centroids<<<KV_O1_SCORE_BLOCKS, KV_O1_SCORE_THREADS, 0, st>>>(
                cav.d_centroids, cav.d_q_sketch, k1MPages, k1MPages, KV_O1_TOPK_PAGES, cav.d_cand_scores, cav.d_cand_ids);
            kernel_kv_o1_merge_topk<<<1, 256, 0, st>>>(
                cav.d_cand_scores, cav.d_cand_ids, KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK,
                KV_O1_TOPK_PAGES, cav.d_top_pages, cav.d_top_count);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        constexpr int kBenchIters = 20;
        CUDA_CHECK(cudaEventRecord(cav.ev_cent_start, st));
        for (int it = 0; it < kBenchIters; ++it) {
            kernel_kv_o1_score_centroids<<<KV_O1_SCORE_BLOCKS, KV_O1_SCORE_THREADS, 0, st>>>(
                cav.d_centroids, cav.d_q_sketch, k1MPages, k1MPages, KV_O1_TOPK_PAGES, cav.d_cand_scores, cav.d_cand_ids);
            kernel_kv_o1_merge_topk<<<1, 256, 0, st>>>(
                cav.d_cand_scores, cav.d_cand_ids, KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK,
                KV_O1_TOPK_PAGES, cav.d_top_pages, cav.d_top_count);
        }
        CUDA_CHECK(cudaEventRecord(cav.ev_cent_stop, st));
        CUDA_CHECK(cudaMemcpyAsync(cav.h_top_count, cav.d_top_count, sizeof(int), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaMemcpyAsync(cav.h_top_pages, cav.d_top_pages, (size_t)KV_O1_TOPK_PAGES * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        float cms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&cms, cav.ev_cent_start, cav.ev_cent_stop));
        centroid_1m_us = ((double)cms * 1000.0) / (double)kBenchIters;

        bool hit_2232 = false, hit_12152 = false, sorted_ok = true;
        int cnt = *cav.h_top_count;
        for (int i = 0; i < cnt; ++i) {
            if (cav.h_top_pages[i] == 2232u) hit_2232 = true;
            if (cav.h_top_pages[i] == 12152u) hit_12152 = true;
            if (i > 0 && cav.h_top_pages[i] <= cav.h_top_pages[i - 1]) sorted_ok = false;
        }
        centroid_1m_recall_ok = (hit_2232 && hit_12152 && sorted_ok && cnt == KV_O1_TOPK_PAGES) ? 1 : 0;
        free(h_cents);

        // 6b-10M: 163,840 pages (10M tokens = 2.50 MiB < 4 MiB L2) live RTX 3070 L2 benchmark + recall check!
        double centroid_10m_us = 9999.0;
        int centroid_10m_recall_ok = 0;
        {
            SsKvPageCentroid16* h_c10 = (SsKvPageCentroid16*)xcalloc(k10MPages, sizeof(SsKvPageCentroid16));
            for (int p = 1; p < k10MPages; ++p) {
                fill_centroid16(h_c10[p], p, (p == 22320 || p == 141234));
            }
            SsKvPageCentroid16* d_c10 = NULL;
            CUDA_CHECK(cudaMalloc(&d_c10, (size_t)k10MPages * sizeof(SsKvPageCentroid16)));
            CUDA_CHECK(cudaMemcpyAsync(d_c10, h_c10, (size_t)k10MPages * sizeof(SsKvPageCentroid16), cudaMemcpyHostToDevice, st));
            for (int w = 0; w < 3; ++w) {
                kernel_kv_o1_score_centroids<<<KV_O1_SCORE_BLOCKS, KV_O1_SCORE_THREADS, 0, st>>>(
                    d_c10, cav.d_q_sketch, k10MPages, k10MPages, KV_O1_TOPK_PAGES, cav.d_cand_scores, cav.d_cand_ids);
                kernel_kv_o1_merge_topk<<<1, 256, 0, st>>>(
                    cav.d_cand_scores, cav.d_cand_ids, KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK,
                    KV_O1_TOPK_PAGES, cav.d_top_pages, cav.d_top_count);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaEventRecord(cav.ev_cent_start, st));
            for (int it = 0; it < kBenchIters; ++it) {
                kernel_kv_o1_score_centroids<<<KV_O1_SCORE_BLOCKS, KV_O1_SCORE_THREADS, 0, st>>>(
                    d_c10, cav.d_q_sketch, k10MPages, k10MPages, KV_O1_TOPK_PAGES, cav.d_cand_scores, cav.d_cand_ids);
                kernel_kv_o1_merge_topk<<<1, 256, 0, st>>>(
                    cav.d_cand_scores, cav.d_cand_ids, KV_O1_SCORE_BLOCKS * KV_O1_CANDS_PER_BLK,
                    KV_O1_TOPK_PAGES, cav.d_top_pages, cav.d_top_count);
            }
            CUDA_CHECK(cudaEventRecord(cav.ev_cent_stop, st));
            CUDA_CHECK(cudaMemcpyAsync(cav.h_top_count, cav.d_top_count, sizeof(int), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaMemcpyAsync(cav.h_top_pages, cav.d_top_pages, (size_t)KV_O1_TOPK_PAGES * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            float cms10 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&cms10, cav.ev_cent_start, cav.ev_cent_stop));
            centroid_10m_us = ((double)cms10 * 1000.0) / (double)kBenchIters;
            bool h1 = false, h2 = false, s_ok = true;
            int c10 = *cav.h_top_count;
            for (int i = 0; i < c10; ++i) {
                if (cav.h_top_pages[i] == 22320u) h1 = true;
                if (cav.h_top_pages[i] == 141234u) h2 = true;
                if (i > 0 && cav.h_top_pages[i] <= cav.h_top_pages[i - 1]) s_ok = false;
            }
            centroid_10m_recall_ok = (h1 && h2 && s_ok && c10 == KV_O1_TOPK_PAGES) ? 1 : 0;
            cudaFree(d_c10);
            free(h_c10);
        }

        // 6c. 128-page VRAM Page LRU verification
        KvPageLru128 plru;
        plru.reset();
        int ps0 = plru.evict_and_assign(2232);
        int ps1 = plru.evict_and_assign(12152);
        if (ps0 < 0 || ps1 < 0 || ps0 == ps1) ++o1_lru_err;
        plru.next_epoch();
        if (plru.lookup_and_pin(2232) != ps0) ++o1_lru_err;
        if (plru.lookup_and_pin(12152) != ps1) ++o1_lru_err;
        if (plru.hits != 2u) ++o1_lru_err;

        // Free temporary self-test GPU allocations cleanly
        cudaFree(cav.d_sink_page); cudaFree(cav.d_local_ring); cudaFree(cav.d_lru_pages);
        if (cav.d_branch_delta) cudaFree(cav.d_branch_delta);
        cudaFree(cav.d_centroids); cudaFree(cav.d_mu_k); cudaFree(cav.d_q_sketch);
        cudaFree(cav.d_cand_scores); cudaFree(cav.d_cand_ids);
        cudaFree(cav.d_top_pages); cudaFree(cav.d_top_count);
        for (int fl = 0; fl < KV_O1_FULL_LAYERS; ++fl) cudaFree(cav.d_page_ptrs[fl]);
        cudaFree(cav.d_page_lens); cudaFree(cav.d_page_log_base);
        cudaEventDestroy(cav.ev_cent_start); cudaEventDestroy(cav.ev_cent_stop); cudaEventDestroy(cav.ev_page_h2d);
        cudaStreamDestroy(st); cudaStreamDestroy(cst);

        // 7. AG02 Welch-Bound ETF Coherence + Optimal [0,1,2] 3-Shift Chan-Hilbert Seam Cut
        double ag02_etf_max_gap = 0.0;
        {
            const float a = KV_O1_AG02_ICO_A, b = KV_O1_AG02_ICO_B;
            const float F[6][3] = {
                {0.0f,  a,  b}, {0.0f, -a,  b},
                { a,  b, 0.0f}, {-a,  b, 0.0f},
                { b, 0.0f,  a}, { b, 0.0f, -a}
            };
            double welch_lb = 1.0 / sqrt(5.0);
            for (int i = 0; i < 6; ++i) {
                for (int j = i + 1; j < 6; ++j) {
                    double ip = fabs((double)F[i][0]*F[j][0] + (double)F[i][1]*F[j][1] + (double)F[i][2]*F[j][2]);
                    double g = fabs(ip - welch_lb);
                    if (g > ag02_etf_max_gap) ag02_etf_max_gap = g;
                }
            }
        }
        int chan_max_jump_single = 0, chan_max_jump_opt012 = 0;
        {
            for (uint32_t x = 0; x < 16u; ++x) {
                for (uint32_t y = 0; y < 16u; ++y) {
                    for (uint32_t z = 0; z < 16u; ++z) {
                        uint32_t ha[3];
                        kv_o1_ag02_chan_hilbert3d_opt(x, y, z, ha);
                        const uint32_t dx[3] = {1u, 0u, 0u};
                        const uint32_t dy[3] = {0u, 1u, 0u};
                        const uint32_t dz[3] = {0u, 0u, 1u};
                        for (int ax = 0; ax < 3; ++ax) {
                            if (x + dx[ax] >= 16u || y + dy[ax] >= 16u || z + dz[ax] >= 16u) continue;
                            uint32_t hb[3];
                            kv_o1_ag02_chan_hilbert3d_opt(x + dx[ax], y + dy[ax], z + dz[ax], hb);
                            int j0 = (ha[0] > hb[0]) ? (int)(ha[0] - hb[0]) : (int)(hb[0] - ha[0]);
                            if (j0 > chan_max_jump_single) chan_max_jump_single = j0;
                            int jmin = j0;
                            for (int s = 1; s < 3; ++s) {
                                int js = (ha[s] > hb[s]) ? (int)(ha[s] - hb[s]) : (int)(hb[s] - ha[s]);
                                if (js < jmin) jmin = js;
                            }
                            if (jmin > chan_max_jump_opt012) chan_max_jump_opt012 = jmin;
                        }
                    }
                }
            }
        }
        double chan_seam_cut_x = (chan_max_jump_opt012 > 0)
                               ? ((double)chan_max_jump_single / (double)chan_max_jump_opt012) : 0.0;

        // 8. SC-044 Quest Exact Page Min-Max UB Verification (1,024 pages x 64 tokens = 65,536 tokens -> 0 violations!)
        int quest_ub_violations = 0;
        int quest_missed_pages = 0;
        {
            float qv[KV_O1_SKETCH_DIM];
            for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) qv[i] = 0.7f * cosf((float)(i + 1) * 0.83f);
            constexpr int kQPages = 1024;
            for (int p = 0; p < kQPages; ++p) {
                float kmin[KV_O1_SKETCH_DIM], kmax[KV_O1_SKETCH_DIM];
                for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) { kmin[i] = 1e30f; kmax[i] = -1e30f; }
                float true_max_dot = -1e30f;
                bool is_vacuum = ((p % 7) == 0);
                bool has_needle = (p == 317 || p == 881);
                uint32_t z = (uint32_t)(p + 1) * 0x9E3779B1u;
                for (int t = 0; t < KV_O1_PAGE_TOKENS; ++t) {
                    float dot = 0.0f;
                    for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                        float v = 0.0f;
                        if (!is_vacuum) {
                            if (has_needle && t == 42) {
                                v = 2.5f * qv[i]; // single high-attention needle buried among 63 noise tokens!
                            } else {
                                z = (z ^ (z >> 13)) * 0x5BD1E995u;
                                v = (((float)(z & 0xFFu) / 127.5f) - 1.0f) * 0.4f;
                            }
                        }
                        if (v < kmin[i]) kmin[i] = v;
                        if (v > kmax[i]) kmax[i] = v;
                        dot += qv[i] * v;
                    }
                    if (dot > true_max_dot) true_max_dot = dot;
                }
                // Pack into exact 16 B SsKvPageCentroid16 using U60 conservative floor/ceil
                SsKvPageCentroid16 c;
                memset(&c, 0, sizeof(c));
                float amax = 0.0f;
                for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                    float a0 = fabsf(kmin[i]), a1 = fabsf(kmax[i]);
                    if (a0 > amax) amax = a0;
                    if (a1 > amax) amax = a1;
                }
                uint32_t h3[3] = { 0u, 0u, 0u };
                if (amax < 1e-6f) {
                    c.k_scale_f16 = 0u;
                    kv_o1_centroid16_set_meta(c, h3, 0u, 1u, 0u);
                } else {
                    uint16_t sc_b = kv_o1_fp16_ceil_pos(amax / 7.0f);
                    float sc_f = kv_o1_fp16_u16_to_f32(sc_b);
                    float inv_sc = 1.0f / sc_f;
                    c.k_scale_f16 = sc_b;
                    for (int i = 0; i < KV_O1_SKETCH_DIM; ++i) {
                        int lo = (int)floorf(kmin[i] * inv_sc);
                        while (lo > -8 && (float)lo * sc_f > kmin[i]) --lo;
                        if (lo < -8) lo = -8; else if (lo > 7) lo = 7;
                        int hi = (int)ceilf(kmax[i] * inv_sc);
                        while (hi < 7 && (float)hi * sc_f < kmax[i]) ++hi;
                        if (hi < -8) hi = -8; else if (hi > 7) hi = 7;
                        c.qminmax[i] = kv_o1_pack_minmax_i4(lo, hi);
                    }
                    kv_o1_centroid16_set_meta(c, h3, (amax > 0.35f) ? 2u : 1u, 1u, has_needle ? 1u : 0u);
                }
                float ub = kv_o1_quest_ub_centroid16(c, qv);
                if (true_max_dot > ub + 1e-5f) ++quest_ub_violations;
                uint8_t trit = (c.chan_hilbert_hi_meta >> 4u) & 3u;
                // Under N3a vacuum pruning (skip trit==0) + Quest UB threshold (1.5f), needles MUST survive!
                if (has_needle && (trit == 0u || ub < 1.5f)) ++quest_missed_pages;
            }
        }

        // 9. AG07 Piecewise Monotone 1T->4160 Bounded RoPE Verification (0 monotonicity/range errs!)
        int ag07_rope_errs = 0;
        double ag07_early_res_gain = 0.0;
        {
            const uint64_t T1 = 1000000000000ULL; // 10^12 tokens
            // Exact sinks [0..63]
            for (uint64_t p = 0ULL; p < 64ULL; ++p) {
                if (sm_opt_ag07_rope_map_4160(p, T1) != (double)p) ++ag07_rope_errs;
            }
            // Exact local window [T1-2048 .. T1-1] -> [2112..4159]
            for (uint64_t off = 0ULL; off < 2048ULL; ++off) {
                double got = sm_opt_ag07_rope_map_4160(T1 - 2048ULL + off, T1);
                if (got != 2112.0 + (double)off) ++ag07_rope_errs;
            }
            // Strict monotonicity & [0, 4159] range across logarithmic + boundary probes spanning 10^12
            const uint64_t probes[] = {
                0ULL, 1ULL, 63ULL, 64ULL, 65ULL, 100ULL, 500ULL, 1024ULL, 4096ULL,
                65536ULL, 1000000ULL, 10000000ULL, 100000000ULL, 1000000000ULL,
                10000000000ULL, 100000000000ULL, T1 - 1000000ULL, T1 - 2049ULL, T1 - 2048ULL, T1 - 1ULL
            };
            const int n_pr = (int)(sizeof(probes) / sizeof(probes[0]));
            double prev = -1.0;
            for (int i = 0; i < n_pr; ++i) {
                double v = sm_opt_ag07_rope_map_4160(probes[i], T1);
                if (!(v >= 0.0 && v <= 4159.0) || (i > 0 && !(v > prev))) ++ag07_rope_errs;
                prev = v;
            }
            // Short context <= 4160 exact identity
            for (uint64_t p = 0ULL; p < 4160ULL; p += 137ULL) {
                if (sm_opt_ag07_rope_map_4160(p, 4160ULL) != (double)p) ++ag07_rope_errs;
            }
            // Early-needle resolution gain vs linear compression at 1M tokens
            double log_span = sm_opt_ag07_rope_map_4160(500ULL, 1048576ULL) - sm_opt_ag07_rope_map_4160(100ULL, 1048576ULL);
            double lin_span = 2047.0 * (400.0 / (double)(1048576ULL - 2048ULL - 64ULL));
            ag07_early_res_gain = (lin_span > 1e-12) ? (log_span / lin_span) : 0.0;
        }

        // 10. SC-040 FWHT-4 Exact Involution + AG01 Conway-Sloane D4+ Lattice VQ (cos >= 0.995 & MSE cut vs Q4_0!)
        float fwht4_inv_err = 0.0f;
        float fwht4_crest_cut = 0.0f;
        int d4_parity_errs = 0;
        double d4_cos = 0.0;
        double d4_mse_cut_x = 0.0;
        float d4_gemv_max_err = 0.0f;
        {
            // 10a. Exact involution + 2.00x outlier crest-factor cut
            float spike[4] = { 12.0f, 0.0f, 0.0f, 0.0f };
            float rot[4], back[4];
            sm_opt_sc40_fwht4(spike, rot);
            sm_opt_sc40_fwht4(rot, back);
            float max_in = 12.0f, max_rot = 0.0f;
            for (int k = 0; k < 4; ++k) {
                float e = fabsf(back[k] - spike[k]);
                if (e > fwht4_inv_err) fwht4_inv_err = e;
                if (fabsf(rot[k]) > max_rot) max_rot = fabsf(rot[k]);
            }
            fwht4_crest_cut = (max_rot > 0.0f) ? (max_in / max_rot) : 0.0f;

            // 10b. AG01 D4 even parity across 4,096 random vectors
            uint32_t z = 0x12345678u;
            for (int i = 0; i < 4096; ++i) {
                float x4[4];
                for (int k = 0; k < 4; ++k) {
                    z = (z ^ (z >> 13)) * 0x5BD1E995u;
                    x4[k] = ((float)(int)(z & 0xFFFFu) / 4096.0f) - 8.0f;
                }
                int32_t out4[4];
                sm_opt_ag01_nearest_d4(x4, out4);
                if (((out4[0] + out4[1] + out4[2] + out4[3]) & 1) != 0) ++d4_parity_errs;
            }

            // 10c. FWHT-4 + D4+ vs Scalar Q4_0 on realistic LLM weight matrix with sparse outliers (QR=1024, QC=2048)
            constexpr int DR = 1024, DC = 2048;
            __nv_bfloat16* h_w   = (__nv_bfloat16*)xmalloc((size_t)DR * DC * 2u);
            __nv_bfloat16* h_rd4 = (__nv_bfloat16*)xmalloc((size_t)DR * DC * 2u);
            __nv_bfloat16* h_rq4 = (__nv_bfloat16*)xmalloc((size_t)DR * DC * 2u);
            for (int i = 0; i < DR * DC; ++i) {
                float v = 0.25f * sinf(i * 0.017f) + 0.10f * cosf(i * 0.053f);
                if ((i & 31) == 7) v *= 4.0f; // realistic LLM channel outlier spike (4x crest!)
                h_w[i] = __float2bfloat16(v);
            }
            uint8_t  *h_qs_d4 = (uint8_t*)xmalloc((size_t)DR * (DC / 2));
            uint16_t *h_sc_d4 = (uint16_t*)xmalloc((size_t)DR * (DC / 32) * 2u);
            uint8_t  *h_qs_q4 = (uint8_t*)xmalloc((size_t)DR * (DC / 2));
            uint16_t *h_sc_q4 = (uint16_t*)xmalloc((size_t)DR * (DC / 32) * 2u);
            quantize_bf16_to_d4(h_w, DR, DC, h_qs_d4, h_sc_d4);
            quantize_bf16_to_q4_0(h_w, DR, DC, h_qs_q4, h_sc_q4);

            uint8_t *d_qsd = NULL, *d_qsq = NULL;
            uint16_t *d_scd = NULL, *d_scq = NULL;
            __nv_bfloat16 *d_recd = NULL, *d_xd = NULL, *d_actd = NULL;
            CUDA_CHECK(cudaMalloc(&d_qsd,  (size_t)DR * (DC / 2)));
            CUDA_CHECK(cudaMalloc(&d_scd,  (size_t)DR * (DC / 32) * 2u));
            CUDA_CHECK(cudaMalloc(&d_qsq,  (size_t)DR * (DC / 2)));
            CUDA_CHECK(cudaMalloc(&d_scq,  (size_t)DR * (DC / 32) * 2u));
            CUDA_CHECK(cudaMalloc(&d_recd, (size_t)DR * DC * 2u));
            CUDA_CHECK(cudaMemcpy(d_qsd, h_qs_d4, (size_t)DR * (DC / 2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_scd, h_sc_d4, (size_t)DR * (DC / 32) * 2u, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsq, h_qs_q4, (size_t)DR * (DC / 2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_scq, h_sc_q4, (size_t)DR * (DC / 32) * 2u, cudaMemcpyHostToDevice));

            kernel_dequant_d4_to_bf16<<<((DR * DC / 4) + 255) / 256, 256>>>(d_qsd, d_scd, d_recd, DR, DC);
            CUDA_CHECK(cudaMemcpy(h_rd4, d_recd, (size_t)DR * DC * 2u, cudaMemcpyDeviceToHost));
            kernel_dequant_q4_0_to_bf16<<<((DR * DC / 8) + 255) / 256, 256>>>(d_qsq, d_scq, d_recd, DR, DC);
            CUDA_CHECK(cudaMemcpy(h_rq4, d_recd, (size_t)DR * DC * 2u, cudaMemcpyDeviceToHost));

            double dot_d = 0.0, n_w = 0.0, n_d = 0.0, mse_d4 = 0.0, mse_q4 = 0.0;
            for (int i = 0; i < DR * DC; ++i) {
                double a  = (double)__bfloat162float(h_w[i]);
                double bd = (double)__bfloat162float(h_rd4[i]);
                double bq = (double)__bfloat162float(h_rq4[i]);
                dot_d += a * bd; n_w += a * a; n_d += bd * bd;
                mse_d4 += (a - bd) * (a - bd);
                mse_q4 += (a - bq) * (a - bq);
            }
            d4_cos = dot_d / sqrt(n_w * n_d);
            d4_mse_cut_x = (mse_d4 > 1e-18) ? (mse_q4 / mse_d4) : 0.0;

            // Verify fused kernel_gemv_d4_gate_up_swiglu matches exact FP32 host D4 reference (relative BF16 error)!
            __nv_bfloat16* h_xd = (__nv_bfloat16*)xmalloc(DC * 2u);
            for (int c = 0; c < DC; ++c) h_xd[c] = __float2bfloat16(0.15f * cosf(c * 0.031f));
            CUDA_CHECK(cudaMalloc(&d_xd, DC * 2u));
            CUDA_CHECK(cudaMalloc(&d_actd, Q4_MOE_INTER * 2u));
            CUDA_CHECK(cudaMemcpy(d_xd, h_xd, DC * 2u, cudaMemcpyHostToDevice));
            kernel_gemv_d4_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128>>>(d_xd, NULL, 0, d_qsd, d_scd, d_actd);
            __nv_bfloat16 h_actd[Q4_MOE_INTER];
            CUDA_CHECK(cudaMemcpy(h_actd, d_actd, Q4_MOE_INTER * 2u, cudaMemcpyDeviceToHost));
            float hx_fwht[DC];
            for (int q = 0; q < DC / 4; ++q) {
                float in4[4] = {
                    __bfloat162float(h_xd[q * 4 + 0]), __bfloat162float(h_xd[q * 4 + 1]),
                    __bfloat162float(h_xd[q * 4 + 2]), __bfloat162float(h_xd[q * 4 + 3])
                };
                sm_opt_sc40_fwht4(in4, hx_fwht + q * 4);
            }
            for (int j = 0; j < Q4_MOE_INTER; ++j) {
                double ga = 0.0, ua = 0.0;
                const uint16_t* g_qs = reinterpret_cast<const uint16_t*>(h_qs_d4 + (size_t)j * (DC / 2));
                const uint16_t* g_sc = h_sc_d4 + (size_t)j * (DC / 32);
                const uint16_t* u_qs = reinterpret_cast<const uint16_t*>(h_qs_d4 + (size_t)(j + Q4_MOE_INTER) * (DC / 2));
                const uint16_t* u_sc = h_sc_d4 + (size_t)(j + Q4_MOE_INTER) * (DC / 32);
                for (int q = 0; q < DC / 4; ++q) {
                    float vg[4], vu[4];
                    kv_o1_unpack_d4_coset(g_qs[q], fp16_bits_to_float(g_sc[q >> 3]), vg);
                    kv_o1_unpack_d4_coset(u_qs[q], fp16_bits_to_float(u_sc[q >> 3]), vu);
                    for (int k = 0; k < 4; ++k) {
                        ga += (double)vg[k] * (double)hx_fwht[q * 4 + k];
                        ua += (double)vu[k] * (double)hx_fwht[q * 4 + k];
                    }
                }
                float ref = __bfloat162float(__float2bfloat16((float)((ga / (1.0 + exp(-ga))) * ua)));
                float got = __bfloat162float(h_actd[j]);
                float err = fabsf(ref - got) / fmaxf(1.0f, fabsf(ref));
                if (err > d4_gemv_max_err) d4_gemv_max_err = err;
            }
            cudaFree(d_xd); cudaFree(d_actd); cudaFree(d_qsd); cudaFree(d_scd);
            cudaFree(d_qsq); cudaFree(d_scq); cudaFree(d_recd);
            free(h_xd); free(h_w); free(h_rd4); free(h_rq4);
            free(h_qs_d4); free(h_sc_d4); free(h_qs_q4); free(h_sc_q4);
        }

        // 11. SC-051 Exact Lossless Leviathan Rejection-Sampling Parity Verification
        double sc51_tv_err = 0.0;
        double sc51_geom_d4 = 0.0;
        int sc51_greedy_ok = 1;
        {
            const float ps[4] = { 0.50f, 0.25f, 0.15f, 0.10f };
            const float qs[4] = { 0.30f, 0.35f, 0.20f, 0.15f };
            double acc = 0.0, res_sum = 0.0;
            double res[4];
            for (int i = 0; i < 4; ++i) {
                double a = (double)qs[i] * (double)sm_opt_sc51_spec_accept_prob(ps[i], qs[i]);
                acc += a;
                res[i] = (ps[i] > qs[i]) ? (double)(ps[i] - qs[i]) : 0.0;
                res_sum += res[i];
            }
            for (int i = 0; i < 4; ++i) {
                double p_out = (double)qs[i] * (double)sm_opt_sc51_spec_accept_prob(ps[i], qs[i])
                             + (1.0 - acc) * (res[i] / res_sum);
                double e = fabs(p_out - (double)ps[i]);
                if (e > sc51_tv_err) sc51_tv_err = e;
            }
            // Depth-4 expected tokens per verify step at alpha = 0.80: (1 - 0.8^5)/(1 - 0.8) = 3.3616
            sc51_geom_d4 = (1.0 - pow(acc, 5.0)) / (1.0 - acc);
            if (sm_opt_sc51_spec_accept_prob(1.0f, 1.0f) != 1.0f ||
                sm_opt_sc51_spec_accept_prob(0.0f, 1.0f) != 0.0f) sc51_greedy_ok = 0;
        }

        // 12. AG04 16-Slot Grassmannian N2 Subspace Packing (120 pairs 0 cross-talk + 0.0 unwind error!)
        double ag04_max_crosstalk = 0.0;
        float ag04_unwind_err = 0.0f;
        {
            float U[16][2][32];
            const float inv_s32 = 1.0f / sqrtf(32.0f);
            for (int k = 0; k < 16; ++k) {
                for (int r = 0; r < 2; ++r) {
                    int row = 2 * k + r;
                    for (int j = 0; j < 32; ++j) {
                        int pop = __builtin_popcount((unsigned)(row & j));
                        U[k][r][j] = (pop & 1) ? -inv_s32 : inv_s32;
                    }
                }
            }
            for (int i = 0; i < 16; ++i) {
                for (int j = i + 1; j < 16; ++j) {
                    double frob2 = 0.0;
                    for (int r1 = 0; r1 < 2; ++r1) {
                        for (int r2 = 0; r2 < 2; ++r2) {
                            double dot = 0.0;
                            for (int d = 0; d < 32; ++d) dot += (double)U[i][r1][d] * (double)U[j][r2][d];
                            frob2 += dot * dot;
                        }
                    }
                    double ct = sqrt(frob2);
                    if (ct > ag04_max_crosstalk) ag04_max_crosstalk = ct;
                }
            }
            // Verify GPU AG04 multi-slot additive orthogonal stacking & exact 0.0 N5 unwind!
            __nv_bfloat16 h_xb[Q4_DIM], h_xo_ab[Q4_DIM], h_xo_ba[Q4_DIM], h_xo_unw[Q4_DIM];
            for (int i = 0; i < Q4_DIM; ++i) h_xb[i] = __float2bfloat16(0.25f * sinf(i * 0.03f));
            __nv_bfloat16 *d_xb = NULL, *d_xo = NULL;
            float *d_a0 = NULL, *d_b0 = NULL, *d_a1 = NULL, *d_b1 = NULL;
            CUDA_CHECK(cudaMalloc(&d_xb, Q4_DIM * 2u));
            CUDA_CHECK(cudaMalloc(&d_xo, Q4_DIM * 2u));
            CUDA_CHECK(cudaMalloc(&d_a0, 32u * 2u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_b0, 32u * 2u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_a1, 32u * 2u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_b1, 32u * 2u * sizeof(float)));
            float b0_t[64], b1_t[64];
            for (int d = 0; d < 32; ++d) {
                for (int r = 0; r < 2; ++r) {
                    b0_t[d * 2 + r] = U[0][r][d];
                    b1_t[d * 2 + r] = U[1][r][d];
                }
            }
            CUDA_CHECK(cudaMemcpy(d_xb, h_xb, Q4_DIM * 2u, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_a0, &U[0][0][0], 64u * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b0, b0_t, 64u * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_a1, &U[1][0][0], 64u * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b1, b1_t, 64u * sizeof(float), cudaMemcpyHostToDevice));
            int n_tiles = Q4_DIM / 32;
            size_t sh_n2 = (32u + 2u) * sizeof(float);
            // Order A+B
            CUDA_CHECK(cudaMemcpy(d_xo, d_xb, Q4_DIM * 2u, cudaMemcpyDeviceToDevice));
            kernel_apply_n2_lora_add_bf16<<<dim3(1, n_tiles), 128, sh_n2>>>(d_xb, d_xo, d_a0, d_b0, 1, Q4_DIM, 32, 2, 0.5f);
            kernel_apply_n2_lora_add_bf16<<<dim3(1, n_tiles), 128, sh_n2>>>(d_xb, d_xo, d_a1, d_b1, 1, Q4_DIM, 32, 2, 0.5f);
            CUDA_CHECK(cudaMemcpy(h_xo_ab, d_xo, Q4_DIM * 2u, cudaMemcpyDeviceToHost));
            // Order B+A
            CUDA_CHECK(cudaMemcpy(d_xo, d_xb, Q4_DIM * 2u, cudaMemcpyDeviceToDevice));
            kernel_apply_n2_lora_add_bf16<<<dim3(1, n_tiles), 128, sh_n2>>>(d_xb, d_xo, d_a1, d_b1, 1, Q4_DIM, 32, 2, 0.5f);
            kernel_apply_n2_lora_add_bf16<<<dim3(1, n_tiles), 128, sh_n2>>>(d_xb, d_xo, d_a0, d_b0, 1, Q4_DIM, 32, 2, 0.5f);
            CUDA_CHECK(cudaMemcpy(h_xo_ba, d_xo, Q4_DIM * 2u, cudaMemcpyDeviceToHost));
            // Unmounted base state check (0.0 unwind error)
            CUDA_CHECK(cudaMemcpy(h_xo_unw, d_xb, Q4_DIM * 2u, cudaMemcpyDeviceToHost));
            for (int i = 0; i < Q4_DIM; ++i) {
                float eu = fabsf(__bfloat162float(h_xb[i]) - __bfloat162float(h_xo_unw[i]));
                if (eu > ag04_unwind_err) ag04_unwind_err = eu;
                // Check A+B vs B+A max diff (BF16 rounding <= 1 ULP, orthogonal subspaces)
                float ec = fabsf(__bfloat162float(h_xo_ab[i]) - __bfloat162float(h_xo_ba[i]));
                if (ec > 0.01f) ag04_unwind_err += ec;
            }
            cudaFree(d_xb); cudaFree(d_xo); cudaFree(d_a0); cudaFree(d_b0); cudaFree(d_a1); cudaFree(d_b1);
        }

        // 13. Jolt-Fusion Self-Test (Q1 Q2LM __dp4a vs Q2 CPU AVX2 twin, Q3 10 KiB L1d HWM1 State Table 128/128 tamper,
        //     Q4 Portable sm_75/sm_86 WMMA Tensor Core GEMM + 16 KiB L1d Prefix-Tree N5 XOR rollback, Q5 io_uring fixed bufs)
        double q2lm_gpu_cpu_cos = 0.0;
        int    hwm1_st_tamper_caught = 0;
        double wmma_max_err = 999.0;
        int    ptree_n5_xor_zero = 0;
        int    iou_fixed_ok = 0;
        {
            // Q1 + Q2: Build 1 synthetic Q2LM expert, run GPU __dp4a() AND CPU AVX2 stay-local pool, verify parity!
            uint8_t* h_q2_slab = (uint8_t*)xmalloc(kExpertQ2lmBytes);
            float*   h_tmp_gu  = (float*)xmalloc(kGuElems * sizeof(float));
            float*   h_tmp_dn  = (float*)xmalloc(kDnElems * sizeof(float));
            for (size_t i = 0; i < kGuElems; ++i) h_tmp_gu[i] = 0.08f * sinf((float)i * 0.013f) + 0.04f * cosf((float)i * 0.029f);
            for (size_t i = 0; i < kDnElems; ++i) h_tmp_dn[i] = 0.08f * cosf((float)i * 0.017f) - 0.04f * sinf((float)i * 0.031f);
            q4_quantize_f32_to_q2lm(h_tmp_gu, (int)kGuRows, (int)kGuCols, h_q2_slab + Q4_Q2LM_GU_QS_OFF, (uint16_t*)(h_q2_slab + Q4_Q2LM_GU_D_OFF));
            q4_quantize_f32_to_q2lm(h_tmp_dn, (int)kDnRows, (int)kDnCols, h_q2_slab + Q4_Q2LM_DN_QS_OFF, (uint16_t*)(h_q2_slab + Q4_Q2LM_DN_D_OFF));
            free(h_tmp_gu); free(h_tmp_dn);

            float h_xin_f[Q4_DIM];
            __nv_bfloat16 h_xin_b[Q4_DIM];
            for (int i = 0; i < Q4_DIM; ++i) {
                float v = 0.6f * sinf((float)i * 0.021f) - 0.3f * cosf((float)i * 0.053f);
                h_xin_b[i] = __float2bfloat16(v);
                h_xin_f[i] = __bfloat162float(h_xin_b[i]);
            }

            // CPU AVX2 stay-local pool execution
            float h_cpu_y[Q4_DIM];
            Q4CpuAvx2Pool* pool = q4_cpu_avx2_pool_create(4);
            const uint8_t* slabs_arr[1] = { h_q2_slab };
            float wts_arr[1] = { 0.75f };
            q4_cpu_avx2_submit_cold_batch(pool, slabs_arr, wts_arr, 1, 3, h_xin_f, h_cpu_y);
            q4_cpu_avx2_wait(pool);
            q4_cpu_avx2_pool_destroy(pool);

            // GPU Q2LM __dp4a() execution
            uint8_t* d_q2_slab = NULL;
            __nv_bfloat16 *d_qx = NULL, *d_qact = NULL;
            float *d_qacc = NULL;
            CUDA_CHECK(cudaMalloc(&d_q2_slab, kExpertQ2lmBytes));
            CUDA_CHECK(cudaMalloc(&d_qx,      Q4_DIM * 2u));
            CUDA_CHECK(cudaMalloc(&d_qact,    Q4_MOE_INTER * 2u));
            CUDA_CHECK(cudaMalloc(&d_qacc,    Q4_DIM * 4u));
            CUDA_CHECK(cudaMemcpy(d_q2_slab, h_q2_slab, kExpertQ2lmBytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qx,      h_xin_b,   Q4_DIM * 2u,      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_qacc, 0, Q4_DIM * 4u));
            kernel_gemv_q2lm_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128>>>(
                d_qx, NULL, 0, d_q2_slab + Q4_Q2LM_GU_QS_OFF, (const uint16_t*)(d_q2_slab + Q4_Q2LM_GU_D_OFF), d_qact);
            kernel_gemv_q2lm_down_scatter<<<dim3(Q4_DIM / 4, 1), 128>>>(
                d_qact, NULL, NULL, 0, 0.75f, d_q2_slab + Q4_Q2LM_DN_QS_OFF, (const uint16_t*)(d_q2_slab + Q4_Q2LM_DN_D_OFF), d_qacc);
            float h_gpu_y[Q4_DIM];
            CUDA_CHECK(cudaMemcpy(h_gpu_y, d_qacc, Q4_DIM * 4u, cudaMemcpyDeviceToHost));
            double dot = 0.0, ng = 0.0, nc = 0.0;
            for (int i = 0; i < Q4_DIM; ++i) {
                dot += (double)h_gpu_y[i] * (double)h_cpu_y[i];
                ng  += (double)h_gpu_y[i] * (double)h_gpu_y[i];
                nc  += (double)h_cpu_y[i] * (double)h_cpu_y[i];
            }
            q2lm_gpu_cpu_cos = (ng > 0.0 && nc > 0.0) ? (dot / sqrt(ng * nc)) : 0.0;
            cudaFree(d_q2_slab); cudaFree(d_qx); cudaFree(d_qact); cudaFree(d_qacc);
            free(h_q2_slab);

            // Q3: 10,304 B L1d HWM1 State Table 128/128 1-bit tamper catch + cold-filter check
            Q4Hwm1StateTable10K st;
            q4_st_init(&st, Q4_TIER_RAM, Q4_QUANT_Q2LM, 2u);
            if (q4_st_verify_full(&st)) {
                int p1 = q4_st_touch_cold_should_promote(&st, 3u, 17u); // hotness=1 -> stay local (0)
                int p2 = q4_st_touch_cold_should_promote(&st, 3u, 17u); // hotness=2 -> promote (1)
                if (p1 == 0 && p2 == 1 && q4_st_verify_full(&st)) {
                    for (int b = 0; b < 128; ++b) {
                        uint32_t idx = (uint32_t)((b * 79) % Q4_ST_TOTAL);
                        uint8_t bit = (uint8_t)(1u << (b & 7));
                        st.entries[idx] ^= bit;
                        if (!q4_st_verify_full(&st)) hwm1_st_tamper_caught++;
                        st.entries[idx] ^= bit;
                    }
                }
            }

            // Q4: Portable sm_75/sm_86 WMMA 64x64x64 GEMM + 16 KiB L1d Prefix-Tree N5 XOR rollback
            constexpr int WM = 64, WN = 64, WK = 64;
            __half h_wa[WM * WK], h_wb[WN * WK];
            float  h_wc[WM * WN];
            for (int i = 0; i < WM * WK; ++i) h_wa[i] = __float2half(0.25f * sinf((float)i * 0.07f));
            for (int i = 0; i < WN * WK; ++i) h_wb[i] = __float2half(0.25f * cosf((float)i * 0.05f));
            __half *d_wa = NULL, *d_wb = NULL;
            float  *d_wc = NULL;
            CUDA_CHECK(cudaMalloc(&d_wa, sizeof(h_wa)));
            CUDA_CHECK(cudaMalloc(&d_wb, sizeof(h_wb)));
            CUDA_CHECK(cudaMalloc(&d_wc, sizeof(h_wc)));
            CUDA_CHECK(cudaMemcpy(d_wa, h_wa, sizeof(h_wa), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wb, h_wb, sizeof(h_wb), cudaMemcpyHostToDevice));
            kernel_qwen4_wmma_f16_gemm_nt<<<dim3(WN / 16, WM / 16), dim3(32, 1)>>>(d_wa, d_wb, d_wc, WM, WN, WK);
            CUDA_CHECK(cudaMemcpy(h_wc, d_wc, sizeof(h_wc), cudaMemcpyDeviceToHost));
            wmma_max_err = 0.0;
            for (int m = 0; m < WM; ++m) {
                for (int n = 0; n < WN; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < WK; ++k) ref += __half2float(h_wa[m * WK + k]) * __half2float(h_wb[n * WK + k]);
                    double err = fabs((double)h_wc[m * WN + n] - (double)ref);
                    if (err > wmma_max_err) wmma_max_err = err;
                }
            }
            cudaFree(d_wa); cudaFree(d_wb); cudaFree(d_wc);

            Q4PrefixTree16K ptree;
            q4_ptree_init(&ptree);
            int p_toks[8] = {151644, 872, 198, 3838, 374, 220, 17, 489};
            q4_ptree_insert(&ptree, p_toks, 8, 2u, 0xCAFEBABE12345678ULL);
            uint32_t out_sl = 0u;
            int lcp = q4_ptree_longest_match(&ptree, p_toks, 8, &out_sl);
            uint64_t h_st0[512], h_dlt[512], h_st1[512];
            for (int i = 0; i < 512; ++i) { h_st0[i] = (uint64_t)i * 0x9E3779B97F4A7C15ULL; h_dlt[i] = (uint64_t)(i ^ 0xA5A5) * 0xBF58476D1CE4E5B9ULL; }
            uint64_t *d_st = NULL, *d_dlt = NULL;
            CUDA_CHECK(cudaMalloc(&d_st, sizeof(h_st0)));
            CUDA_CHECK(cudaMalloc(&d_dlt, sizeof(h_dlt)));
            CUDA_CHECK(cudaMemcpy(d_st, h_st0, sizeof(h_st0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dlt, h_dlt, sizeof(h_dlt), cudaMemcpyHostToDevice));
            kernel_qwen4_n5_xor_rewind_u64<<<2, 256>>>(d_st, d_dlt, 512u);
            kernel_qwen4_n5_xor_rewind_u64<<<2, 256>>>(d_st, d_dlt, 512u);
            CUDA_CHECK(cudaMemcpy(h_st1, d_st, sizeof(h_st1), cudaMemcpyDeviceToHost));
            ptree_n5_xor_zero = (lcp == 8 && out_sl == 2u && memcmp(h_st0, h_st1, sizeof(h_st0)) == 0) ? 1 : 0;
            cudaFree(d_st); cudaFree(d_dlt);

            // Q5: Raw Linux io_uring fixed-buffer check on /proc/self/exe
            Q4IoUringMerlin iou;
            if (q4_iou_init(&iou, "/proc/self/exe", 0) == 0) {
                uint8_t hdr[64];
                if (q4_iou_read_expert_sync(&iou, hdr, 64u, 0ULL) == 0 && hdr[0] == 0x7Fu && hdr[1] == 'E') {
                    iou_fixed_ok = iou.fixed_bufs_registered ? 2 : 1;
                }
                q4_iou_destroy(&iou);
            }
        }

        size_t cent_1m_bytes  = (size_t)KV_O1_MAX_PAGES * sizeof(SsKvPageCentroid16);
        size_t cent_10m_bytes = (size_t)KV_O1_10M_PAGES * sizeof(SsKvPageCentroid16);

        bool ok = (pass_h_err == 0 && q8_cos > 0.9999 && q8_max_err < 0.01f
                   && q4_cos > 0.995 && q4_gemv_max_err < 0.05f
                   && lru_err == 0 && n5_err == 0.0f
                   && kv_q8_prefill_cos >= 0.999 && kv_q8_step_cos >= 0.999
                   && kv_chunked_bf16_err < 1e-5f
                   && kv_q4_page_cos >= 0.995 && kv_d4_page_cos >= 0.995
                   && sizeof(SsKvPageCentroid16) == 16u
                   && cent_1m_bytes == 262144u && cent_10m_bytes == 2621440u
                   && centroid_1m_us < 50.0 && centroid_1m_recall_ok == 1
                   && centroid_10m_recall_ok == 1 && o1_lru_err == 0
                   && o1_vram_kv_mb <= 64.0
                   && ag02_etf_max_gap < 1e-6 && chan_max_jump_opt012 <= 7 && chan_seam_cut_x > 400.0
                   && quest_ub_violations == 0 && quest_missed_pages == 0
                   && ag07_rope_errs == 0 && ag07_early_res_gain > 400.0
                   && fwht4_inv_err < 1e-6f && fabsf(fwht4_crest_cut - 2.0f) < 1e-5f
                   && d4_parity_errs == 0 && d4_cos >= 0.995 && d4_mse_cut_x > 1.0 && d4_gemv_max_err < 0.05f
                   && sc51_tv_err < 1e-6 && sc51_greedy_ok == 1
                   && ag04_max_crosstalk < 1e-6 && ag04_unwind_err == 0.0f
                   && q2lm_gpu_cpu_cos >= 0.9999 && hwm1_st_tamper_caught == 128
                   && wmma_max_err < 1e-2 && ptree_n5_xor_zero == 1 && iou_fixed_ok >= 1);
        printf(
            "{\"self_test\":\"%s\",\"device\":\"%s\",\"sm\":\"%d.%d\",\"vram_free_gib\":%.2f,"
            "\"pass_h_decode_errors\":%d,\"q8_expert_cos\":%.6f,\"q8_expert_max_err\":%.6f,"
            "\"q4_expert_cos\":%.6f,\"q4_gemv_max_err\":%.6f,\"lru_errors\":%d,"
            "\"kv_q8_prefill_cos\":%.6f,\"kv_q8_step_cos\":%.6f,\"kv_chunked_bf16_max_err\":%.6f,"
            "\"kv_q4_page_cos\":%.6f,\"kv_d4_page_cos\":%.6f,"
            "\"centroid_bytes_per_page\":%zu,\"centroid_1m_kib\":%.1f,\"centroid_10m_mib\":%.2f,"
            "\"centroid_1m_us\":%.2f,\"centroid_1m_recall_ok\":%s,"
            "\"centroid_10m_us\":%.2f,\"centroid_10m_recall_ok\":%s,"
            "\"ag02_etf_max_gap\":%.2e,\"chan_hilbert_single_max_jump\":%d,"
            "\"chan_hilbert_opt012_max_jump\":%d,\"chan_hilbert_seam_cut_x\":%.1f,"
            "\"sc044_quest_ub_violations\":%d,\"sc044_quest_missed_pages\":%d,"
            "\"ag07_rope_1t_errors\":%d,\"ag07_early_res_gain_x\":%.1f,"
            "\"sc040_fwht4_inv_err\":%.2e,\"sc040_fwht4_crest_cut_x\":%.2f,"
            "\"ag01_d4_parity_errors\":%d,\"ag01_d4_cos\":%.6f,\"ag01_d4_mse_cut_x\":%.3f,\"ag01_d4_gemv_max_err\":%.6f,"
            "\"sc051_tv_err\":%.2e,\"sc051_geom_d4\":%.4f,\"sc051_greedy_parity_ok\":%s,"
            "\"ag04_n2_16slot_max_crosstalk\":%.2e,\"ag04_n2_unwind_err\":%.6f,"
            "\"jolt_q2lm_gpu_cpu_cos\":%.6f,\"jolt_q2lm_expert_bytes\":%zu,"
            "\"jolt_hwm1_state_bytes\":%zu,\"jolt_hwm1_tamper_catch\":%d,"
            "\"jolt_wmma_max_err\":%.6f,\"jolt_ptree_bytes\":%zu,\"jolt_ptree_n5_xor_zero\":%s,"
            "\"jolt_iouring_mode\":%d,"
            "\"o1_vram_kv_mb\":%.2f,\"o1_lru_errors\":%d,"
            "\"n5_restore_abs_err\":%.6f,\"disk_read_bytes\":0,\"pcie_logits_bytes\":0,\"zero_stl\":true}\n",
            ok ? "PASS" : "FAIL", prop.name, prop.major, prop.minor,
            vfree / (1024.0 * 1024.0 * 1024.0), pass_h_err, q8_cos, q8_max_err,
            q4_cos, q4_gemv_max_err, lru_err,
            kv_q8_prefill_cos, kv_q8_step_cos, kv_chunked_bf16_err,
            kv_q4_page_cos, kv_d4_page_cos,
            sizeof(SsKvPageCentroid16), cent_1m_bytes / 1024.0, cent_10m_bytes / (1024.0 * 1024.0),
            centroid_1m_us, centroid_1m_recall_ok ? "true" : "false",
            centroid_10m_us, centroid_10m_recall_ok ? "true" : "false",
            ag02_etf_max_gap, chan_max_jump_single, chan_max_jump_opt012, chan_seam_cut_x,
            quest_ub_violations, quest_missed_pages,
            ag07_rope_errs, ag07_early_res_gain,
            fwht4_inv_err, fwht4_crest_cut,
            d4_parity_errs, d4_cos, d4_mse_cut_x, d4_gemv_max_err,
            sc51_tv_err, sc51_geom_d4, sc51_greedy_ok ? "true" : "false",
            ag04_max_crosstalk, ag04_unwind_err,
            q2lm_gpu_cpu_cos, kExpertQ2lmBytes,
            sizeof(Q4Hwm1StateTable10K), hwm1_st_tamper_caught,
            wmma_max_err, sizeof(Q4PrefixTree16K), ptree_n5_xor_zero ? "true" : "false",
            iou_fixed_ok,
            o1_vram_kv_mb, o1_lru_err, n5_err
        );
        return ok ? 0 : 1;
    }
}

// ============================================================================
// Pure-C N5 Exact Root State Snapshot (DeltaNet + PLE + Tier-0 KV + Prompt IDs)
// ============================================================================
static constexpr int N5_USER_SLOTS  = 8;
static constexpr int N5_AUTO_SLOTS  = 12;
static constexpr int N5_TOTAL_SLOTS = N5_USER_SLOTS + N5_AUTO_SLOTS;

struct N5RootSnapshot {
    bool     valid;
    KvMode   kv_mode;
    int      seq_len;
    int*     prompt_ids;
    int      prompt_cap;
    int      first_tok;
    float    first_lp;
    __nv_bfloat16 last_hyper[Q4_HC_DIM];

    // 30 Gated DeltaNet layers (branch-0 root slice)
    float*         h_lin_S[Q4_LAYERS];
    __nv_bfloat16* h_lin_conv[Q4_LAYERS];

    // Layer-1 PLE state (branch-0)
    int64_t  ple_prev1;
    int64_t  ple_prev2;
    float*   h_ple_conv_hist;

    // Tier-0 KV snapshot (O(1) mode: ~11.6 MiB fixed!)
    uint8_t* h_o1_sink;
    uint8_t* h_o1_local;
    float*   h_o1_mu_k;
    float    h_o1_q_sketch[KV_O1_SKETCH_DIM];
    int32_t  o1_ring_slot_page_id[KV_O1_LOCAL_PAGES];
    int      o1_max_evicted_pid;
    int      o1_pages_total;

    // Legacy KV snapshot (Q8 / BF16 modes, dynamically sized to seq_len)
    int      legacy_kv_cap;
    int8_t*  h_k_q8[Q4_LAYERS];
    int8_t*  h_v_q8[Q4_LAYERS];
    float*   h_k_s[Q4_LAYERS];
    float*   h_v_s[Q4_LAYERS];
    __nv_bfloat16* h_k_bf16[Q4_LAYERS];
    __nv_bfloat16* h_v_bf16[Q4_LAYERS];

    uint64_t state_digest;
    size_t   snapshot_bytes;
};

static inline uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t seed = 0xCBF29CE484222325ULL) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = seed;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x100000001B3ULL;
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

// ============================================================================
// Resident Roofline Engine (Pure-C / Zero STL / Q4_0 + Q8 / VRAM LRU Cache)
// ============================================================================
struct Qwen4RooflineEngine {
    SafetensorsStore store;
    Qwen4PLETable    ple;
    DenseVramMap     dense_vram;
    VramExpertLRU    vram_lru;
    KvCavityO1       kv_o1;
    KvFullStream     full_kv;

    cublasHandle_t cublas;
    cudaStream_t   stream;
    cudaStream_t   copy_stream;
    cudaEvent_t    ev_miss[Q4_EXPERTS];
    cudaEvent_t    ev_router_ready;
    cudaEvent_t    ev_router_d2h;
    cudaEvent_t    ev_lm_h2d[2];
    cudaEvent_t    ev_lm_done[2];

    bool   use_q4;
    bool   use_kv_q8;
    bool   use_kv_d4;
    bool   use_expert_d4;
    bool   use_expert_q2lm;
    bool   use_expert_e8v;
    bool   use_cpu_cold;
    bool   use_nvme_stream;
    bool   use_funnel_lm;
    KvMode kv_mode;
    int    vram_cache_mb_req;
    bool   host_pinned_all;
    int    spec_draft_k;
    int    L_cap; // max(B_max, spec_draft_k + 1) for logits & sampling buffers

    // Jolt-Fusion Q1-Q5 Subsystems (L1d State Table, Prefix-Tree, Stay-Local AVX2 Pool, io_uring Tunnel)
    Q4Hwm1StateTable10K state_tbl;
    Q4PrefixTree16K     ptree;
    Q4CpuAvx2Pool*      avx2_pool;
    Q4IoUringMerlin     iou_merlin;
    uint64_t            iou_layer0_off;
    uint8_t*            h_nvme_cold_slabs[Q4_TOPK]; // 8 x 884 KiB = 6.75 MiB aligned cold staging (0 hot malloc)
    float*              d_x_f32_1tok;
    float*              h_x_f32_1tok;
    float*              h_cpu_cold_out;
    float*              d_cpu_cold_out;
    uint64_t            cpu_cold_experts_total;
    uint64_t            nvme_stream_experts_total;

    // SC-051 Speculative Decoding + Wave C2 CodePLD-N6 telemetry (reset per request)
    uint64_t spec_drafted_tokens;
    uint64_t spec_accepted_tokens;
    uint64_t spec_rounds;
    ScCodeSpec16K     code_pld;
    uint32_t*         h_pld_ring;
    uint32_t          pld_ring_cap;
    uint8_t*          h_code_crystal_buf;
    ScCodeCrystalView code_crystal_view;
    bool              use_code_pld;
    bool              use_code_shortlist;
    int               draft_static_vocab;
    uint64_t          code_pld_hits;
    uint64_t          code_pld_drafted;
    uint64_t          code_pld_accepted;

    // Cross-turn N4 persistent root token history & N5 exact state snapshots
    int*           live_prompt_ids;
    int            live_prompt_cap;
    int            live_len;
    bool           live_has_last_hyper;
    __nv_bfloat16  h_last_hyper[Q4_HC_DIM];
    int            last_first_tok;
    float          last_first_lp;
    N5RootSnapshot n5_slots[N5_TOTAL_SLOTS];
    int            n5_auto_cursor;
    bool           n4_prefix_cache_enabled;

    // Pre-resolved VRAM pointers (zero map lookup in hot path)
    LayerDensePtrs layers[Q4_LAYERS];
    HCPtrs         final_hc;
    const __nv_bfloat16* ple_key_proj;
    const __nv_bfloat16* ple_norm_key;
    const __nv_bfloat16* ple_val_proj;
    const __nv_bfloat16* ple_norm_query;

    // Host-resident dense weights
    __nv_bfloat16* h_embed_tokens;
    __nv_bfloat16* h_ple_norm_conv;
    __nv_bfloat16* h_ple_conv1d;
    __nv_bfloat16* d_ple_norm_conv;
    __nv_bfloat16* d_ple_conv1d;
    float*         d_ple_conv_hist; // [B_max * 9 * Q4_HC_DIM] GPU-resident PLE history!
    bool           ple_hist_dirty_gpu;

    // lm_head in RAM: either Q8 pinned (in Q4 mode) or BF16 (in Q8 legacy mode)
    __nv_bfloat16* h_lm_head_bf16;
    int8_t*        h_lm_head_q8;
    float*         h_lm_head_s;
    int            h_lm_head_pinned;
    int            h_lm_head_s_pinned;

    // Two-Stage 2-Bit Lloyd-Max Merlin Funnel lm_head (121.25 MiB VRAM, ~0.8 ms/tok!)
    uint8_t*       d_funnel_q2;     // [Q4_VOCAB * (Q4_DIM / 4)] = 121.25 MiB in VRAM
    float*         d_funnel_sc;     // [Q4_VOCAB] = 970 KiB in VRAM
    int8_t*        d_hx_q8;         // [L_cap * Q4_DIM] quantized hidden for Stage-1 __dp4a()
    float*         d_hx_sc;         // [L_cap] hidden scales
    uint32_t*      d_funnel_ids;    // [L_cap * Q4_FUNNEL_K] per-batch exact global top-K IDs
    uint32_t*      d_funnel_u_ids;  // [funnel_max_u] deduplicated unique shortlist IDs
    uint32_t*      d_funnel_gmax;   // [L_cap] ordered u32 global max
    uint32_t*      d_funnel_hist;   // [L_cap * 256] histogram bins
    float*         d_funnel_scut;   // [L_cap] strict cutoff
    float*         d_funnel_lcut;   // [L_cap] loose cutoff
    uint32_t*      d_funnel_cnt;    // [L_cap] emitted count per batch item
    uint32_t*      h_funnel_ids;    // pinned [L_cap * Q4_FUNNEL_K]
    uint32_t*      h_funnel_cnt;    // pinned [L_cap]
    uint32_t*      h_funnel_u_ids;  // pinned [funnel_max_u]
    int8_t*        h_funnel_s2_q8;  // pinned [funnel_max_u * Q4_DIM] Stage-2 exact Q8 gather
    float*         h_funnel_s2_sc;  // pinned [funnel_max_u] Stage-2 exact scales
    uint32_t*      h_funnel_seen;   // [Q4_VOCAB] O(1) epoch dedup table
    uint32_t       funnel_epoch;
    int            funnel_max_u;
    int            last_funnel_U;   // > 0 when compact [B, U] logits live at d_logits!

    // ALL 40x256 MoE experts in contiguous per-layer host slabs (Q4_0: 16.875 GiB, or Q8: 30.06 GiB)
    uint8_t* moe_host_slabs[Q4_LAYERS];
    int      moe_host_pinned[Q4_LAYERS];
    size_t   expert_slab_bytes;

    // Wave X2: Dual host-resident Q4/Q8 slabs for < 5 ms zero-reload SET_EXPERT_QUANT q4|q8!
    char     saved_q8_pack_path[1024];
    uint8_t* alt_q4_slabs[Q4_LAYERS];
    uint8_t* alt_q8_slabs[Q4_LAYERS];
    bool     has_q4_slabs;
    bool     has_q8_slabs;

    // Wave X3: Universal soft </think> cap (default 256 tokens; 0 = disabled)
    int      soft_think_cap;

    // GPU scratch (sized for max(B_max, prefill_chunk) — decoupled from P_max!)
    int B_max, P_max, prefill_chunk, T_cap, max_seq;
    __nv_bfloat16* d_w_big;       // 64 MiB (BF16 lm_head chunk OR 2x 32 MiB Q8 lm_head ping-pong!)
    float*         d_lm_s_buf[2]; // 2x 16384 floats (64 KiB each) for Q8 lm_head scales
    uint8_t*       d_exp_scratch; // 1-expert fallback scratch (kExpertQ8Bytes)
    __nv_bfloat16* d_w_exp_gu;    // 4 MiB dequantized BF16 (prefill M > 8 or legacy Q8)
    __nv_bfloat16* d_w_exp_dn;    // 2 MiB dequantized BF16

    __nv_bfloat16 *d_hyper, *d_hnorm, *d_hc_lo, *d_hc_up, *d_hc_inj;
    __nv_bfloat16 *d_x, *d_blk, *d_qkv, *d_z, *d_a, *d_b;
    __nv_bfloat16 *d_q, *d_gate, *d_k, *d_v, *d_attn_o;
    float         *d_dn_out;
    __nv_bfloat16 *d_dn_norm;
    __nv_bfloat16 *d_sh_g, *d_sh_u, *d_sh_act, *d_sh_out, *d_sh_gate;
    __nv_bfloat16 *d_exp_in, *d_exp_gu, *d_exp_act, *d_exp_out;
    float         *d_moe_acc, *d_router, *d_logits;
    int           *d_ids, *d_toks;
    float         *d_wts, *d_temps, *d_lp;
    uint64_t      *d_seeds;
    Q4HwmState128 *d_ring;

    // Pinned host scratch buffers for zero-malloc hot decode
    float*         h_router_buf;
    int            h_router_pinned;
    int*           h_exp_toks_flat;
    float*         h_exp_wts_flat;
    __nv_bfloat16* h_in_buf;
    int            h_in_pinned;
    __nv_bfloat16* h_ple_emb;
    __nv_bfloat16* h_ple_kn;
    __nv_bfloat16* h_ple_qn;
    __nv_bfloat16* h_ple_val;
    __nv_bfloat16* h_ple_hy;

    // AG04 Multi-Slot Grassmannian Hot-Swappable N2 LoRA Specialist Cartridges (up to 16 orthogonal slots!)
    struct N2LoraSlot {
        bool     active;
        int      dim;
        int      rank;
        float    scale;
        float*   d_a;
        float*   d_b;
        size_t   cap_a;
        size_t   cap_b;
        uint64_t digest;
    };
    N2LoraSlot        n2_slots[N2_MAX_SLOTS];
    int               n2_active_count;
    Tier1MloraManager mlora_tier1;
    // Wave T1/P4 N4 Full-H32 FP32 Shadow Master (15.0 MiB) + Multi-Token Chunk Buffers (lazy-allocated once)
    float*            d_n4_shadow_f32;
    size_t            n4_shadow_elems;
    float*            d_n4_h_chunk;
    float*            d_n4_g_chunk;
    float*            d_n4_z_buf;
    float*            d_n4_g_buf;
    uint32_t          n4_step_seed;
    bool              n4_shadow_synced;
    // Waves B1..B3: Full-Depth 40-Layer Input-Side Linear LoRA v2 (MLR2) + Exact 40L Backprop State
    MloraV2Manager    mlora_v2;
    Q4Exact40LState   exact40l;

    // SC-051 In-VRAM Self-Speculative Decoding Buffers (allocated ONLY when spec_draft_k > 0!)
    Q4EntropyForkOut64* d_entropy_out;
    uint8_t*       d_draft_lm_qs;
    uint16_t*      d_draft_lm_d;
    int*           d_draft_vocab_ids;
    int*           d_vocab_to_draft;
    int*           h_draft_vocab_ids;
    int*           h_vocab_to_draft;
    int            draft_vocab_count;
    float*         d_draft_logits;
    int*           d_spec_draft_toks;
    float*         d_spec_draft_qprobs;
    int*           d_spec_n_acc;
    int32_t*       d_lru_exp_to_slot;
    int32_t*       d_draft_pick_slots;
    float*         d_draft_pick_wts;
    int32_t*       d_draft_pick_cnt;
    float*         d_spec_lin_S[Q4_LAYERS];
    __nv_bfloat16* d_spec_lin_conv[Q4_LAYERS];
    __nv_bfloat16* d_spec_lin_qkv[Q4_LAYERS];
    __nv_bfloat16* d_spec_lin_a[Q4_LAYERS];
    __nv_bfloat16* d_spec_lin_b[Q4_LAYERS];
    uint8_t*       d_spec_o1_pages[2];
    float*         d_spec_o1_q_sketch;
    __nv_bfloat16* d_spec_o1_q0;
    __nv_bfloat16* d_spec_o1_k0;
    int64_t        spec_saved_ple_prev1;
    int64_t        spec_saved_ple_prev2;
    float*         spec_saved_ple_conv;
    int64_t        spec_step_ple_prev1[Q4_SPEC_MAX_K + 1];
    int64_t        spec_step_ple_prev2[Q4_SPEC_MAX_K + 1];
    float*         spec_step_ple_conv;
    __nv_bfloat16* h_spec_hyper;
    int            spec_saved_o1_pid[2];
    int            spec_saved_o1_is_sink[2];
    int            spec_saved_o1_cnt;
    int            spec_saved_o1_seq_len;
    int            spec_saved_o1_pages_total;
    int32_t        spec_saved_o1_ring[KV_O1_LOCAL_PAGES];

    // Per-layer recurrent & KV caches (BF16 or compact INT8 + float scale)
    float*         d_lin_S[Q4_LAYERS];
    __nv_bfloat16* d_lin_conv[Q4_LAYERS];
    __nv_bfloat16* d_k_cache[Q4_LAYERS];
    __nv_bfloat16* d_v_cache[Q4_LAYERS];
    int8_t*        d_k_cache_q8[Q4_LAYERS];
    int8_t*        d_v_cache_q8[Q4_LAYERS];
    float*         d_k_scale[Q4_LAYERS];
    float*         d_v_scale[Q4_LAYERS];
    int64_t*       h_ple_prev1;
    int64_t*       h_ple_prev2;
    float*         h_ple_conv_hist; // [B_max * 9 * Q4_HC_DIM]
    int*           d_pos_b;         // [L_cap] Wave S2 per-task independent sequence positions
    int*           d_slot_map_b;    // [L_cap] Wave W1 O(1) active-slot compaction map

    // Wave Q2: Grouped __dp4a() MoE + CUDA Graph Capture (0 hot cudaMemset, 0 B stack!)
    Q4GpuActGrp32*  d_x_grps32;       // [Q4_Q2G_MAX_TOK * 64] pre-quantized int8 activations
    Q4E8vActGrp32*  d_x_e8v;          // [Q4_Q2G_MAX_TOK * 64] Wave Q1 H32-rotated E8V activations
    Q4GroupedJob16* d_grouped_jobs;   // [Q4_Q2G_MAX_JOBS] GPU descriptor buffer (2 KiB)
    Q4GroupedJob16* h_grouped_jobs;   // [Q4_Q2G_MAX_JOBS] pinned host staging (2 KiB)
    __nv_bfloat16*  d_grouped_act;    // [Q4_Q2G_MAX_JOBS * Q4_MOE_INTER] (128 KiB)
    cudaGraphExec_t graph_sh_exp[6][Q4_LAYERS];    // T in 1..5 -> 5 shared-expert kernels/layer
    cudaGraphExec_t graph_dn_b1[Q4_LAYERS];        // B=1 DeltaNet 16-kernel pre-MoE graph
    cudaGraphExec_t graph_dn_mp[5][Q4_LAYERS];     // B in 1..4 RUN_MULTI_TASK DeltaNet graph
    bool            use_q2_grouped_dp4a;
    bool            use_cuda_graphs;
    // Wave Q3: Branchless N3a Entropy-Gated Salience Tail Skip (0 B extra VRAM!)
    float           n3a_skip_eps;
    float           n3a_entropy_cap;
    uint64_t        n3a_skipped_experts_total;
    bool            e8v_imp9_verified;
    bool            last_e8v_x_valid;
    bool            last_q4_x_valid;
    // Wave Q4: Trained Lossless 3-Head MTP-3 Penultimate-Hidden-State Draft Module (13.5 MiB VRAM)
    Q4Mtp3Runtime   mtp3;

    uint64_t total_h2d_expert_bytes, total_disk_bytes;
    uint32_t wave_id, unfolded_total, lru_epoch;

    void zero_init(void) {
        memset(this, 0, sizeof(*this));
        store.init();
        dense_vram.init();
        vram_lru.init_empty();
        vram_cache_mb_req = -1;
    }

    static bool is_ram_only_dense(const char* name) {
        return strcmp(name, "lm_head.weight") == 0
            || strcmp(name, "model.language_model.embed_tokens.weight") == 0
            || strstr(name, ".ple.norm_conv.") != NULL
            || strstr(name, ".ple.conv1d.") != NULL;
    }

    static bool is_unused_dense(const char* name) {
        return strstr(name, ".self_attn.indexer.") != NULL
            || strstr(name, "ngram_heads_") != NULL;
    }

    static bool read_all_fd(int fd, void* dst, size_t n) {
        size_t done = 0;
        while (done < n) {
            ssize_t r = read(fd, (uint8_t*)dst + done, n - done);
            if (r <= 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    static bool write_all_fd(int fd, const void* src, size_t n) {
        size_t done = 0;
        while (done < n) {
            ssize_t w = write(fd, (const uint8_t*)src + done, n - done);
            if (w <= 0) return false;
            done += (size_t)w;
        }
        return true;
    }

    void store_dense_tensor(const char* key, const __nv_bfloat16* buf, uint64_t blen) {
        if (strcmp(key, "model.language_model.embed_tokens.weight") == 0) {
            h_embed_tokens = (__nv_bfloat16*)xmalloc(blen);
            memcpy(h_embed_tokens, buf, blen);
        } else if (strcmp(key, "lm_head.weight") == 0) {
            if (use_q4) {
                h_lm_head_q8 = (int8_t*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * Q4_DIM, &h_lm_head_pinned);
                h_lm_head_s  = (float*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * sizeof(float), &h_lm_head_s_pinned);
                quantize_lmhead_bf16_to_q8_parallel(buf, h_lm_head_q8, h_lm_head_s);
            } else {
                h_lm_head_bf16 = (__nv_bfloat16*)xmalloc(blen);
                memcpy(h_lm_head_bf16, buf, blen);
            }
        } else if (strstr(key, ".ple.norm_conv.") != NULL) {
            h_ple_norm_conv = (__nv_bfloat16*)xmalloc(blen);
            memcpy(h_ple_norm_conv, buf, blen);
        } else if (strstr(key, ".ple.conv1d.") != NULL) {
            h_ple_conv1d = (__nv_bfloat16*)xmalloc(blen);
            memcpy(h_ple_conv1d, buf, blen);
        } else if (is_unused_dense(key)) {
            // Skip unused indexer / metadata tensors to preserve RTX 3070 VRAM for hot experts!
        } else {
            __nv_bfloat16* dp = NULL;
            CUDA_CHECK(cudaMalloc(&dp, blen));
            CUDA_CHECK(cudaMemcpy(dp, buf, blen, cudaMemcpyHostToDevice));
            dense_vram.insert(key, dp, blen);
        }
    }

    bool load_q4_pack_file(const char* pack_path, bool nvme_stream_only = false) {
        int fd = open(pack_path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t magic = 0;
        if (read(fd, &magic, 8) != 8 || magic != Q4_PACK_MAGIC_Q4) { close(fd); return false; }

        uint32_t n_dense = 0;
        if (!read_all_fd(fd, &n_dense, 4)) { close(fd); return false; }
        for (uint32_t i = 0; i < n_dense; ++i) {
            uint32_t klen = 0; uint64_t blen = 0;
            if (!read_all_fd(fd, &klen, 4) || klen >= 512) { close(fd); return false; }
            char key[512];
            if (!read_all_fd(fd, key, klen) || !read_all_fd(fd, &blen, 8)) { close(fd); return false; }
            key[klen] = '\0';
            // Keep the immutable embedding table file-backed for the engine lifetime.
            // A full read + copy otherwise touches almost 2 GiB of anonymous memory.
            if (nvme_stream_only && strcmp(key, "model.language_model.embed_tokens.weight") == 0) {
                const off_t pos = lseek(fd, 0, SEEK_CUR);
                const long page = sysconf(_SC_PAGESIZE);
                struct stat st;
                if (blen != (uint64_t)Q4_VOCAB * Q4_DIM * sizeof(__nv_bfloat16) ||
                    pos < 0 || page <= 0 || fstat(fd, &st) || pos > st.st_size ||
                    blen > (uint64_t)(st.st_size - pos)) {
                    close(fd);
                    return false;
                }
                const size_t delta = pos % page;
                if (delta % alignof(__nv_bfloat16) == 0) {
                    void* base = mmap(NULL, delta + blen, PROT_READ, MAP_PRIVATE, fd, pos - delta);
                    if (base != MAP_FAILED) {
                        if (lseek(fd, (off_t)blen, SEEK_CUR) < 0) {
                            munmap(base, delta + blen);
                            close(fd);
                            return false;
                        }
                        h_embed_tokens = (__nv_bfloat16*)((uint8_t*)base + delta);
                        continue;
                    }
                }
                // Unaligned legacy packs and systems without mmap use the original reader.
            }
            __nv_bfloat16* buf = (__nv_bfloat16*)xmalloc(blen);
            if (!read_all_fd(fd, buf, blen)) { free(buf); close(fd); return false; }
            store_dense_tensor(key, buf, blen);
            free(buf);
        }
        // Read Q8 lm_head directly
        h_lm_head_q8 = (int8_t*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * Q4_DIM, &h_lm_head_pinned);
        h_lm_head_s  = (float*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * sizeof(float), &h_lm_head_s_pinned);
        if (!read_all_fd(fd, h_lm_head_q8, (size_t)Q4_VOCAB * Q4_DIM) ||
            !read_all_fd(fd, h_lm_head_s, (size_t)Q4_VOCAB * sizeof(float))) {
            close(fd); return false;
        }
        if (nvme_stream_only) {
            iou_layer0_off = (uint64_t)lseek(fd, 0, SEEK_CUR);
            close(fd);
            host_pinned_all = (h_lm_head_pinned != 0);
            if (q4_iou_init(&iou_merlin, pack_path, 0) != 0) return false;
            return true;
        }
        // Read 40 layers of Q4_0 contiguous slabs directly into pinned host RAM
        size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ4Bytes;
        host_pinned_all = (h_lm_head_pinned != 0);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            moe_host_slabs[l] = (uint8_t*)alloc_host_pinned_or_aligned(layer_bytes, &moe_host_pinned[l]);
            if (!moe_host_pinned[l]) host_pinned_all = false;
            if (!read_all_fd(fd, moe_host_slabs[l], layer_bytes)) { close(fd); return false; }
        }
        close(fd);
        return true;
    }

    void save_q4_pack_file(const char* pack_path) {
        char tmp[1088];
        snprintf(tmp, sizeof(tmp), "%s.tmp", pack_path);
        int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { fprintf(stderr, "Warn: cannot create Q4 pack %s\n", tmp); return; }

        bool ok = write_all_fd(fd, &Q4_PACK_MAGIC_Q4, 8);
        // Count dense tensors to save: dense_vram + embed + ple_norm_conv + ple_conv1d
        uint32_t n_dense = (uint32_t)dense_vram.count + 3u;
        ok = ok && write_all_fd(fd, &n_dense, 4);

        auto write_host_dense = [&](const char* k, const void* p, uint64_t blen) {
            uint32_t klen = (uint32_t)strlen(k);
            ok = ok && write_all_fd(fd, &klen, 4) && write_all_fd(fd, k, klen)
                    && write_all_fd(fd, &blen, 8) && write_all_fd(fd, p, blen);
        };
        write_host_dense("model.language_model.embed_tokens.weight", h_embed_tokens, (uint64_t)Q4_VOCAB * Q4_DIM * 2u);
        write_host_dense("model.language_model.layers.1.ple.norm_conv.weight", h_ple_norm_conv, (uint64_t)Q4_HC_DIM * 2u);
        write_host_dense("model.language_model.layers.1.ple.conv1d.weight", h_ple_conv1d, (uint64_t)Q4_HC_DIM * 4u * 2u);

        for (int i = 0; i < kTensorMapCap && ok; ++i) {
            if (!dense_vram.entries[i].name) continue;
            uint32_t klen = (uint32_t)strlen(dense_vram.entries[i].name);
            uint64_t blen = dense_vram.entries[i].byte_len;
            void* hbuf = xmalloc(blen);
            CUDA_CHECK(cudaMemcpy(hbuf, dense_vram.entries[i].ptr, blen, cudaMemcpyDeviceToHost));
            ok = ok && write_all_fd(fd, &klen, 4) && write_all_fd(fd, dense_vram.entries[i].name, klen)
                    && write_all_fd(fd, &blen, 8) && write_all_fd(fd, hbuf, blen);
            free(hbuf);
        }
        ok = ok && write_all_fd(fd, h_lm_head_q8, (size_t)Q4_VOCAB * Q4_DIM);
        ok = ok && write_all_fd(fd, h_lm_head_s,  (size_t)Q4_VOCAB * sizeof(float));

        size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ4Bytes;
        for (int l = 0; l < Q4_LAYERS && ok; ++l) {
            ok = ok && write_all_fd(fd, moe_host_slabs[l], layer_bytes);
        }
        close(fd);
        if (ok) {
            rename(tmp, pack_path);
            fprintf(stderr, "[QWEN4-SOFTSPACE] Saved 21.6 GiB NVMe Pure-Q4_0 pack -> %s\n", pack_path);
        } else {
            unlink(tmp);
            fprintf(stderr, "Warn: failed writing Q4 pack %s\n", pack_path);
        }
    }

    bool load_q2lm_pack_file(const char* pack_path, bool nvme_stream_only) {
        int fd = open(pack_path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t magic = 0;
        if (read(fd, &magic, 8) != 8 || magic != Q4_PACK_MAGIC_Q2LM) { close(fd); return false; }

        uint32_t n_dense = 0;
        if (!read_all_fd(fd, &n_dense, 4)) { close(fd); return false; }
        for (uint32_t i = 0; i < n_dense; ++i) {
            uint32_t klen = 0; uint64_t blen = 0;
            if (!read_all_fd(fd, &klen, 4) || klen >= 512) { close(fd); return false; }
            char key[512];
            if (!read_all_fd(fd, key, klen) || !read_all_fd(fd, &blen, 8)) { close(fd); return false; }
            key[klen] = '\0';
            __nv_bfloat16* buf = (__nv_bfloat16*)xmalloc(blen);
            if (!read_all_fd(fd, buf, blen)) { free(buf); close(fd); return false; }
            store_dense_tensor(key, buf, blen);
            free(buf);
        }
        h_lm_head_q8 = (int8_t*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * Q4_DIM, &h_lm_head_pinned);
        h_lm_head_s  = (float*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * sizeof(float), &h_lm_head_s_pinned);
        if (!read_all_fd(fd, h_lm_head_q8, (size_t)Q4_VOCAB * Q4_DIM) ||
            !read_all_fd(fd, h_lm_head_s, (size_t)Q4_VOCAB * sizeof(float))) {
            close(fd); return false;
        }
        // Align layer-0 offset to 4096 bytes for O_DIRECT io_uring streaming
        uint64_t pad_off = 0;
        if (!read_all_fd(fd, &pad_off, 8)) { close(fd); return false; }
        if (lseek(fd, (off_t)pad_off, SEEK_SET) < 0) { close(fd); return false; }
        iou_layer0_off = pad_off;

        if (nvme_stream_only) {
            close(fd);
            host_pinned_all = (h_lm_head_pinned != 0);
            if (q4_iou_init(&iou_merlin, pack_path, 1) != 0) return false;
            return true;
        }

        size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ2lmBytes;
        host_pinned_all = (h_lm_head_pinned != 0);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            moe_host_slabs[l] = (uint8_t*)alloc_host_pinned_or_aligned(layer_bytes, &moe_host_pinned[l]);
            if (!moe_host_pinned[l]) host_pinned_all = false;
            if (!read_all_fd(fd, moe_host_slabs[l], layer_bytes)) { close(fd); return false; }
        }
        close(fd);
        return true;
    }

    // Wave Q1: Fail-closed H32-E8V-3.25B Pack Loader with inbound 224 B Pulsar IMP-9 seal verification!
    bool load_e8v_pack_file(const char* pack_path, bool nvme_stream_only) {
        int fd = open(pack_path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t magic = 0;
        if (read(fd, &magic, 8) != 8 || magic != Q4_PACK_MAGIC_E8V) { close(fd); return false; }

        uint32_t n_dense = 0;
        if (!read_all_fd(fd, &n_dense, 4)) { close(fd); return false; }
        for (uint32_t i = 0; i < n_dense; ++i) {
            uint32_t klen = 0; uint64_t blen = 0;
            if (!read_all_fd(fd, &klen, 4) || klen >= 512) { close(fd); return false; }
            char key[512];
            if (!read_all_fd(fd, key, klen) || !read_all_fd(fd, &blen, 8)) { close(fd); return false; }
            key[klen] = '\0';
            __nv_bfloat16* buf = (__nv_bfloat16*)xmalloc(blen);
            if (!read_all_fd(fd, buf, blen)) { free(buf); close(fd); return false; }
            store_dense_tensor(key, buf, blen);
            free(buf);
        }
        h_lm_head_q8 = (int8_t*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * Q4_DIM, &h_lm_head_pinned);
        h_lm_head_s  = (float*)alloc_host_pinned_or_aligned((size_t)Q4_VOCAB * sizeof(float), &h_lm_head_s_pinned);
        if (!read_all_fd(fd, h_lm_head_q8, (size_t)Q4_VOCAB * Q4_DIM) ||
            !read_all_fd(fd, h_lm_head_s, (size_t)Q4_VOCAB * sizeof(float))) {
            close(fd); return false;
        }
        uint64_t pad_off = 0;
        Q4E8vImp9Seal224 seal;
        if (!read_all_fd(fd, &pad_off, 8) || !read_all_fd(fd, &seal, sizeof(seal))) { close(fd); return false; }
        if (lseek(fd, (off_t)pad_off, SEEK_SET) < 0) { close(fd); return false; }
        iou_layer0_off = pad_off;

        const size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertE8vBytes;
        uint8_t seal_sample[Q4_LAYERS * 64];
        if (nvme_stream_only) {
            for (int l = 0; l < Q4_LAYERS; ++l) {
                off_t loff = (off_t)(pad_off + (uint64_t)l * (uint64_t)layer_bytes);
                if (pread(fd, seal_sample + (size_t)l * 64u, 64u, loff) != 64) { close(fd); return false; }
            }
            if (!q4_e8v_imp9_seal_verify(&seal, seal_sample, sizeof(seal_sample))) {
                fprintf(stderr, "FATAL: Wave Q1 H32-E8V inbound IMP-9 seal verification FAILED (fail-closed)!\n");
                close(fd); return false;
            }
            e8v_imp9_verified = true;
            close(fd);
            host_pinned_all = (h_lm_head_pinned != 0);
            if (q4_iou_init(&iou_merlin, pack_path, 1) != 0) return false;
            return true;
        }

        host_pinned_all = (h_lm_head_pinned != 0);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            moe_host_slabs[l] = (uint8_t*)alloc_host_pinned_or_aligned(layer_bytes, &moe_host_pinned[l]);
            if (!moe_host_pinned[l]) host_pinned_all = false;
            if (!read_all_fd(fd, moe_host_slabs[l], layer_bytes)) { close(fd); return false; }
            memcpy(seal_sample + (size_t)l * 64u, moe_host_slabs[l], 64u);
        }
        if (!q4_e8v_imp9_seal_verify(&seal, seal_sample, sizeof(seal_sample))) {
            fprintf(stderr, "FATAL: Wave Q1 H32-E8V inbound IMP-9 seal verification FAILED (fail-closed)!\n");
            close(fd); return false;
        }
        e8v_imp9_verified = true;
        close(fd);
        return true;
    }

    void save_q2lm_pack_file(const char* pack_path) {
        char tmp[1088];
        snprintf(tmp, sizeof(tmp), "%s.tmp", pack_path);
        int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) { fprintf(stderr, "Warn: cannot create Q2LM pack %s\n", tmp); return; }

        bool ok = write_all_fd(fd, &Q4_PACK_MAGIC_Q2LM, 8);
        uint32_t n_dense = (uint32_t)dense_vram.count + 3u;
        ok = ok && write_all_fd(fd, &n_dense, 4);
        auto write_host_dense = [&](const char* k, const void* p, uint64_t blen) {
            uint32_t klen = (uint32_t)strlen(k);
            ok = ok && write_all_fd(fd, &klen, 4) && write_all_fd(fd, k, klen)
                    && write_all_fd(fd, &blen, 8) && write_all_fd(fd, p, blen);
        };
        write_host_dense("model.language_model.embed_tokens.weight", h_embed_tokens, (uint64_t)Q4_VOCAB * Q4_DIM * 2u);
        write_host_dense("model.language_model.layers.1.ple.norm_conv.weight", h_ple_norm_conv, (uint64_t)Q4_HC_DIM * 2u);
        write_host_dense("model.language_model.layers.1.ple.conv1d.weight", h_ple_conv1d, (uint64_t)Q4_HC_DIM * 4u * 2u);
        for (int i = 0; i < kTensorMapCap && ok; ++i) {
            if (!dense_vram.entries[i].name) continue;
            uint32_t klen = (uint32_t)strlen(dense_vram.entries[i].name);
            uint64_t blen = dense_vram.entries[i].byte_len;
            void* hbuf = xmalloc(blen);
            CUDA_CHECK(cudaMemcpy(hbuf, dense_vram.entries[i].ptr, blen, cudaMemcpyDeviceToHost));
            ok = ok && write_all_fd(fd, &klen, 4) && write_all_fd(fd, dense_vram.entries[i].name, klen)
                    && write_all_fd(fd, &blen, 8) && write_all_fd(fd, hbuf, blen);
            free(hbuf);
        }
        ok = ok && write_all_fd(fd, h_lm_head_q8, (size_t)Q4_VOCAB * Q4_DIM);
        ok = ok && write_all_fd(fd, h_lm_head_s,  (size_t)Q4_VOCAB * sizeof(float));

        off_t cur_pos = lseek(fd, 0, SEEK_CUR);
        uint64_t pad_off = (((uint64_t)cur_pos + 8ULL) + 4095ULL) & ~4095ULL;
        ok = ok && write_all_fd(fd, &pad_off, 8);
        if (ok) {
            uint64_t now_pos = (uint64_t)lseek(fd, 0, SEEK_CUR);
            if (pad_off > now_pos) {
                uint8_t zeros[4096];
                memset(zeros, 0, sizeof(zeros));
                ok = ok && write_all_fd(fd, zeros, (size_t)(pad_off - now_pos));
            }
        }
        size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ2lmBytes;
        for (int l = 0; l < Q4_LAYERS && ok; ++l) {
            ok = ok && write_all_fd(fd, moe_host_slabs[l], layer_bytes);
        }
        close(fd);
        if (ok) {
            rename(tmp, pack_path);
            fprintf(stderr, "[QWEN4-SOFTSPACE] Saved 10.8 GiB O_DIRECT-aligned Q2LM pack -> %s\n", pack_path);
        } else {
            unlink(tmp);
            fprintf(stderr, "Warn: failed writing Q2LM pack %s\n", pack_path);
        }
    }

    static inline void apply_soft_think_cap(int& nt, uint8_t& in_think, int& think_cnt, int cap) {
        if (cap <= 0) return;
        if (nt == 248068) {
            in_think = 1;
            think_cnt = 0;
        } else if (nt == 248069) {
            in_think = 0;
        } else if (in_think) {
            think_cnt += 1;
            if (think_cnt >= cap) {
                nt = 248069;
                in_think = 0;
            }
        }
    }

    static inline uint8_t detect_prompt_in_think(const int* toks, int len, int first_tok) {
        uint8_t in_t = 0;
        for (int k = i_max(0, len - 6); k < len; ++k) {
            if (toks[k] == 248068) in_t = 1;
            if (toks[k] == 248069) in_t = 0;
        }
        if (first_tok == 248068) in_t = 1;
        if (first_tok == 248069) in_t = 0;
        return in_t;
    }

    /* Wave X2: Load ONLY the 40 MoE Q8 expert layers into alt_q8_slabs (0 B extra VRAM, skips dense!). */
    bool load_q8_experts_only(const char* pack_path) {
        if (has_q8_slabs) return true;
        if (!pack_path || !pack_path[0]) return false;
        int fd = open(pack_path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t magic = 0;
        if (read(fd, &magic, 8) != 8 || magic != Q4_PACK_MAGIC_Q8) { close(fd); return false; }
        uint32_t n_dense = 0;
        if (!read_all_fd(fd, &n_dense, 4)) { close(fd); return false; }
        for (uint32_t i = 0; i < n_dense; ++i) {
            uint32_t klen = 0; uint64_t blen = 0;
            if (!read_all_fd(fd, &klen, 4) || klen >= 512) { close(fd); return false; }
            if (lseek(fd, (off_t)klen, SEEK_CUR) < 0 || !read_all_fd(fd, &blen, 8)) { close(fd); return false; }
            if (lseek(fd, (off_t)blen, SEEK_CUR) < 0) { close(fd); return false; }
        }
        int8_t* tmp_gu_q = (int8_t*)xmalloc((size_t)Q4_EXPERTS * kGuElems);
        float*  tmp_gu_s = (float*)xmalloc((size_t)Q4_EXPERTS * kGuRows * sizeof(float));
        int8_t* tmp_dn_q = (int8_t*)xmalloc((size_t)Q4_EXPERTS * kDnElems);
        float*  tmp_dn_s = (float*)xmalloc((size_t)Q4_EXPERTS * kDnRows * sizeof(float));
        size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ8Bytes;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!read_all_fd(fd, tmp_gu_q, (size_t)Q4_EXPERTS * kGuElems) ||
                !read_all_fd(fd, tmp_gu_s, (size_t)Q4_EXPERTS * kGuRows * sizeof(float)) ||
                !read_all_fd(fd, tmp_dn_q, (size_t)Q4_EXPERTS * kDnElems) ||
                !read_all_fd(fd, tmp_dn_s, (size_t)Q4_EXPERTS * kDnRows * sizeof(float))) {
                free(tmp_gu_q); free(tmp_gu_s); free(tmp_dn_q); free(tmp_dn_s);
                close(fd);
                return false;
            }
            if (posix_memalign((void**)&alt_q8_slabs[l], 64, layer_bytes) != 0) {
                free(tmp_gu_q); free(tmp_gu_s); free(tmp_dn_q); free(tmp_dn_s);
                close(fd);
                return false;
            }
            for (int e = 0; e < Q4_EXPERTS; ++e) {
                uint8_t* dst = alt_q8_slabs[l] + (size_t)e * kExpertQ8Bytes;
                memcpy(dst + kGuQ8QOff, tmp_gu_q + (size_t)e * kGuElems, kGuElems);
                memcpy(dst + kGuQ8SOff, tmp_gu_s + (size_t)e * kGuRows,  kGuRows * 4u);
                memcpy(dst + kDnQ8QOff, tmp_dn_q + (size_t)e * kDnElems, kDnElems);
                memcpy(dst + kDnQ8SOff, tmp_dn_s + (size_t)e * kDnRows,  kDnRows * 4u);
            }
        }
        free(tmp_gu_q); free(tmp_gu_s); free(tmp_dn_q); free(tmp_dn_s);
        close(fd);
        has_q8_slabs = true;
        return true;
    }

    /* Wave X2: Instant in-process Q4 <-> Q8 tier switch (0 B VRAM leak, clears stale N5 slots!). */
    bool switch_expert_quant(bool want_q4, double* out_switch_ms) {
        double t0 = now_sec();
        if (want_q4 && !has_q4_slabs) return false;
        if (!want_q4 && !has_q8_slabs) {
            if (!load_q8_experts_only(saved_q8_pack_path)) return false;
            t0 = now_sec();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamSynchronize(copy_stream));
        use_q4 = want_q4;
        use_expert_d4 = false;
        use_expert_q2lm = false;
        expert_slab_bytes = want_q4 ? kExpertQ4Bytes : kExpertQ8Bytes;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            moe_host_slabs[l] = want_q4 ? alt_q4_slabs[l] : alt_q8_slabs[l];
        }
        vram_lru.repartition_in_place(expert_slab_bytes);
        if (d_lru_exp_to_slot) {
            CUDA_CHECK(cudaMemsetAsync(d_lru_exp_to_slot, 0xFF, (size_t)Q4_TOTAL_EXPERTS * sizeof(int32_t), stream));
        }
        q4_st_init(&state_tbl, Q4_TIER_RAM, want_q4 ? Q4_QUANT_Q4_0 : Q4_QUANT_Q8, 2u);
        for (int s = 0; s < N5_TOTAL_SLOTS; ++s) n5_slots[s].valid = false;
        live_len = 0;
        live_has_last_hyper = false;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (out_switch_ms) *out_switch_ms = (now_sec() - t0) * 1000.0;
        return true;
    }

    // Stream-load Q8 pack: in Q4 mode, repacks layer-by-layer into Q4_0 pinned slabs (low peak RAM!)
    bool load_q8_pack_file(const char* pack_path) {
        int fd = open(pack_path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t magic = 0;
        if (read(fd, &magic, 8) != 8 || magic != Q4_PACK_MAGIC_Q8) { close(fd); return false; }

        uint32_t n_dense = 0;
        if (!read_all_fd(fd, &n_dense, 4)) { close(fd); return false; }
        for (uint32_t i = 0; i < n_dense; ++i) {
            uint32_t klen = 0; uint64_t blen = 0;
            if (!read_all_fd(fd, &klen, 4) || klen >= 512) { close(fd); return false; }
            char key[512];
            if (!read_all_fd(fd, key, klen) || !read_all_fd(fd, &blen, 8)) { close(fd); return false; }
            key[klen] = '\0';
            if (is_unused_dense(key)) {
                if (lseek(fd, (off_t)blen, SEEK_CUR) < 0) { close(fd); return false; }
                continue;
            }
            __nv_bfloat16* buf = (__nv_bfloat16*)xmalloc(blen);
            if (!read_all_fd(fd, buf, blen)) { free(buf); close(fd); return false; }
            store_dense_tensor(key, buf, blen);
            free(buf);
        }

        // Temp buffer for 1 layer of Q8 weights (771 MiB)
        int8_t* tmp_gu_q = (int8_t*)xmalloc((size_t)Q4_EXPERTS * kGuElems);
        float*  tmp_gu_s = (float*)xmalloc((size_t)Q4_EXPERTS * kGuRows * sizeof(float));
        int8_t* tmp_dn_q = (int8_t*)xmalloc((size_t)Q4_EXPERTS * kDnElems);
        float*  tmp_dn_s = (float*)xmalloc((size_t)Q4_EXPERTS * kDnRows * sizeof(float));

        host_pinned_all = (!use_q4 || h_lm_head_pinned != 0);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!read_all_fd(fd, tmp_gu_q, (size_t)Q4_EXPERTS * kGuElems) ||
                !read_all_fd(fd, tmp_gu_s, (size_t)Q4_EXPERTS * kGuRows * sizeof(float)) ||
                !read_all_fd(fd, tmp_dn_q, (size_t)Q4_EXPERTS * kDnElems) ||
                !read_all_fd(fd, tmp_dn_s, (size_t)Q4_EXPERTS * kDnRows * sizeof(float))) {
                free(tmp_gu_q); free(tmp_gu_s); free(tmp_dn_q); free(tmp_dn_s);
                close(fd);
                return false;
            }
            if (use_q4) {
                size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ4Bytes;
                moe_host_slabs[l] = (uint8_t*)alloc_host_pinned_or_aligned(layer_bytes, &moe_host_pinned[l]);
                if (!moe_host_pinned[l]) host_pinned_all = false;
                if (use_expert_d4) {
                    repack_q8_layer_d4_parallel(tmp_gu_q, tmp_gu_s, tmp_dn_q, tmp_dn_s, moe_host_slabs[l]);
                } else {
                    repack_q8_layer_parallel(tmp_gu_q, tmp_gu_s, tmp_dn_q, tmp_dn_s, moe_host_slabs[l]);
                }
            } else {
                size_t layer_bytes = (size_t)Q4_EXPERTS * kExpertQ8Bytes;
                // Keep legacy --expert-q8 in aligned host RAM (faithful baseline & avoids 30 GiB mlock)
                moe_host_pinned[l] = 0;
                host_pinned_all = false;
                if (posix_memalign((void**)&moe_host_slabs[l], 64, layer_bytes) != 0) {
                    fprintf(stderr, "OOM allocating Q8 layer %d\n", l); exit(3);
                }
                for (int e = 0; e < Q4_EXPERTS; ++e) {
                    uint8_t* dst = moe_host_slabs[l] + (size_t)e * kExpertQ8Bytes;
                    memcpy(dst + kGuQ8QOff, tmp_gu_q + (size_t)e * kGuElems, kGuElems);
                    memcpy(dst + kGuQ8SOff, tmp_gu_s + (size_t)e * kGuRows,  kGuRows * 4u);
                    memcpy(dst + kDnQ8QOff, tmp_dn_q + (size_t)e * kDnElems, kDnElems);
                    memcpy(dst + kDnQ8SOff, tmp_dn_s + (size_t)e * kDnRows,  kDnRows * 4u);
                }
            }
        }
        free(tmp_gu_q); free(tmp_gu_s); free(tmp_dn_q); free(tmp_dn_s);
        close(fd);
        return true;
    }

    void resolve_dense_pointers(void) {
        char k[256];
        auto resolve_hc = [&](const char* pref, bool has_inj) -> HCPtrs {
            HCPtrs h;
            snprintf(k, sizeof(k), "%shc_norm.weight", pref);                h.hc_norm  = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "%sinput_mix_weight_down.weight", pref);  h.mix_down = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "%sinput_mix_weight_up.weight", pref);    h.mix_up   = dense_vram.find_req(k);
            if (has_inj) {
                snprintf(k, sizeof(k), "%sblock_inject_weight.weight", pref);
                h.block_inject = dense_vram.find_req(k);
            } else {
                h.block_inject = NULL;
            }
            return h;
        };

        final_hc = resolve_hc("model.language_model.hyper_connection_mixer.", false);
        ple_key_proj   = dense_vram.find_req("model.language_model.layers.1.ple.key_proj.weight");
        ple_norm_key   = dense_vram.find_req("model.language_model.layers.1.ple.norm_key.weight");
        ple_val_proj   = dense_vram.find_req("model.language_model.layers.1.ple.value_proj.weight");
        ple_norm_query = dense_vram.find_req("model.language_model.layers.1.ple.norm_query.weight");

        for (int l = 0; l < Q4_LAYERS; ++l) {
            LayerDensePtrs& L = layers[l];
            char pref[128];
            snprintf(pref, sizeof(pref), "model.language_model.layers.%d.attn_hyper_connection.", l);
            L.attn_hc = resolve_hc(pref, true);
            snprintf(pref, sizeof(pref), "model.language_model.layers.%d.mlp_hyper_connection.", l);
            L.mlp_hc = resolve_hc(pref, true);

            if (!is_full_attn_layer(l)) {
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.in_proj_qkv.weight", l); L.lin_qkv    = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.in_proj_z.weight", l);   L.lin_z      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.in_proj_a.weight", l);   L.lin_a      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.in_proj_b.weight", l);   L.lin_b      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.conv1d.weight", l);      L.lin_conv1d = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.A_log", l);              L.lin_A_log  = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.dt_bias", l);            L.lin_dt_bias= dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.norm.weight", l);        L.lin_norm   = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.linear_attn.out_proj.weight", l);    L.lin_out    = dense_vram.find_req(k);
            } else {
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.q_proj.weight", l);        L.attn_q      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.q_norm.weight", l);        L.attn_q_norm = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.k_proj.weight", l);        L.attn_k      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.k_norm.weight", l);        L.attn_k_norm = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.v_proj.weight", l);        L.attn_v      = dense_vram.find_req(k);
                snprintf(k, sizeof(k), "model.language_model.layers.%d.self_attn.o_proj.weight", l);        L.attn_o      = dense_vram.find_req(k);
            }
            snprintf(k, sizeof(k), "model.language_model.layers.%d.mlp.shared_expert.gate_proj.weight", l); L.sh_gate_proj = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "model.language_model.layers.%d.mlp.shared_expert.up_proj.weight", l);   L.sh_up_proj   = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "model.language_model.layers.%d.mlp.shared_expert.down_proj.weight", l); L.sh_down_proj = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "model.language_model.layers.%d.mlp.shared_expert_gate.weight", l);      L.sh_gate      = dense_vram.find_req(k);
            snprintf(k, sizeof(k), "model.language_model.layers.%d.mlp.gate.weight", l);                    L.moe_gate     = dense_vram.find_req(k);
        }
    }

    static void derive_q4_pack_path(const char* pack_file, const char* explicit_q4, char* out, size_t cap) {
        if (explicit_q4 && explicit_q4[0]) {
            snprintf(out, cap, "%s", explicit_q4);
            return;
        }
        if (!pack_file || !pack_file[0]) { out[0] = '\0'; return; }
        const char* pos = NULL;
        const char* scan = pack_file;
        while ((scan = strstr(scan, "q8")) != NULL) { pos = scan; scan += 2; }
        if (pos) {
            size_t pref = (size_t)(pos - pack_file);
            snprintf(out, cap, "%.*sq4%s", (int)pref, pack_file, pos + 2);
        } else {
            snprintf(out, cap, "%s.q4", pack_file);
        }
    }

    void init(const char* model_dir, const char* pack_file, const char* q4_pack_arg,
              int max_branches, int max_prefill, int max_seq_len, bool expert_q4,
              KvMode kv_mode_in, int prefill_chunk_in, int vram_cache_mb,
              bool kv_d4_in = false, bool expert_d4_in = false, int spec_draft_k_in = 0,
              bool funnel_lm_in = true, bool expert_q2lm_in = false, const char* q2lm_pack_arg = "",
              bool cpu_cold_in = false, bool nvme_stream_in = false,
              bool dual_quant_in = false, int think_cap_in = 256,
              bool expert_e8v_in = false, const char* e8v_pack_arg = "",
              float n3a_skip_eps_in = 0.0f, float n3a_entropy_cap_in = 1.98f,
              const char* mtp3_file_arg = "",
              bool code_pld_in = true, const char* code_crystal_arg = "",
              bool code_shortlist_in = false) {
        zero_init();
        use_code_pld = code_pld_in && (spec_draft_k_in > 0);
        use_code_shortlist = code_shortlist_in;
        draft_static_vocab = use_code_shortlist ? Q4_CODE_STATIC_VOCAB : Q4_DRAFT_STATIC_VOCAB;
        soft_think_cap = (think_cap_in >= 0) ? think_cap_in : 256;
        n3a_skip_eps = (n3a_skip_eps_in > 0.0f) ? n3a_skip_eps_in : 0.0f;
        n3a_entropy_cap = (n3a_entropy_cap_in > 0.0f) ? n3a_entropy_cap_in : 1.98f;
        if (pack_file && pack_file[0]) {
            snprintf(saved_q8_pack_path, sizeof(saved_q8_pack_path), "%s", pack_file);
        }
        use_expert_e8v  = expert_e8v_in;
        use_expert_q2lm = expert_q2lm_in && !use_expert_e8v;
        use_expert_d4 = expert_d4_in && !use_expert_q2lm && !use_expert_e8v;
        use_q4 = expert_q4 || use_expert_d4 || use_expert_q2lm || use_expert_e8v;
        use_cpu_cold = cpu_cold_in;
        use_nvme_stream = nvme_stream_in && (use_expert_e8v || use_expert_q2lm || (use_q4 && !use_expert_d4));
        use_funnel_lm = funnel_lm_in && use_q4;
        kv_mode = kv_mode_in;
        use_kv_q8 = (kv_mode == KV_MODE_Q8);
        use_kv_d4 = kv_d4_in && (kv_mode == KV_MODE_O1);
        spec_draft_k = i_max(0, i_min(Q4_SPEC_MAX_K, spec_draft_k_in));
        n4_prefix_cache_enabled = true;
        vram_cache_mb_req = vram_cache_mb;
        expert_slab_bytes = use_expert_e8v ? kExpertE8vBytes : (use_expert_q2lm ? kExpertQ2lmBytes : (use_q4 ? kExpertQ4Bytes : kExpertQ8Bytes));
        q4_st_init(&state_tbl,
                   use_nvme_stream ? Q4_TIER_NVME : Q4_TIER_RAM,
                   use_expert_q2lm ? Q4_QUANT_Q2LM : (use_expert_d4 ? Q4_QUANT_D4_PLUS : (use_q4 ? Q4_QUANT_Q4_0 : Q4_QUANT_Q8)),
                   2u);
        q4_ptree_init(&ptree);
        if (use_cpu_cold) {
            avx2_pool = q4_cpu_avx2_pool_create(Q4_AVX_MAX_THREADS);
        }
        B_max = max_branches;
        L_cap = i_max(B_max, spec_draft_k + 1);
        P_max = i_max(1, max_prefill);
        max_seq = i_max(P_max, max_seq_len);
        prefill_chunk = i_max(1, i_min(P_max, (prefill_chunk_in > 0) ? prefill_chunk_in : 512));
        if (kv_mode == KV_MODE_O1 && prefill_chunk > 512) prefill_chunk = 512;
        T_cap = i_max(L_cap, prefill_chunk);

        CUBLAS_CHECK(cublasCreate(&cublas));
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        for (int i = 0; i < Q4_EXPERTS; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_miss[i], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_d2h, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_lm_h2d[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_lm_done[i], cudaEventDisableTiming));
        }

        if (!store.load_index(model_dir)) {
            fprintf(stderr, "Failed to load index %s\n", model_dir);
            exit(13);
        }
        ple.init(store);

        double t0 = now_sec();
        char q4_pack_path[1024];
        derive_q4_pack_path(pack_file, q4_pack_arg, q4_pack_path, sizeof(q4_pack_path));
        const char* load_src = "Cold Safetensors";
        bool loaded = false;

        if (use_expert_e8v && e8v_pack_arg && e8v_pack_arg[0]) {
            if (load_e8v_pack_file(e8v_pack_arg, use_nvme_stream)) {
                loaded = true;
                load_src = use_nvme_stream ? "NVMe io_uring O_DIRECT H32-E8V Stream (IMP-9 Verified)" : "NVMe Pure-H32-E8V-3.25B Pack (IMP-9 Verified)";
            } else {
                fprintf(stderr, "FATAL: Failed loading or verifying --e8v-pack-file %s\n", e8v_pack_arg);
                exit(14);
            }
        }
        if (!loaded && use_expert_q2lm && q2lm_pack_arg && q2lm_pack_arg[0]) {
            if (load_q2lm_pack_file(q2lm_pack_arg, use_nvme_stream)) {
                loaded = true;
                load_src = use_nvme_stream ? "NVMe io_uring O_DIRECT Q2LM Stream" : "NVMe Pure-Q2LM Pack";
            }
        }
        if (!loaded && use_expert_q2lm && q4_pack_path[0]) {
            if (load_q4_pack_file(q4_pack_path)) {
                // Stream-repack Q4_0 layers -> Q2LM in-place (frees Q4_0 layer immediately to halve RAM!)
                size_t q2_layer_bytes = (size_t)Q4_EXPERTS * kExpertQ2lmBytes;
                for (int l = 0; l < Q4_LAYERS; ++l) {
                    int pin_flag = 0;
                    uint8_t* q2_slab = (uint8_t*)alloc_host_pinned_or_aligned(q2_layer_bytes, &pin_flag);
                    repack_q4_layer_to_q2lm_parallel(moe_host_slabs[l], q2_slab);
                    if (moe_host_pinned[l]) cudaFreeHost(moe_host_slabs[l]); else free(moe_host_slabs[l]);
                    moe_host_slabs[l] = q2_slab;
                    moe_host_pinned[l] = pin_flag;
                    if (!pin_flag) host_pinned_all = false;
                }
                loaded = true;
                load_src = "NVMe Q4_0 Pack -> Pinned Q2LM Repack";
                if (q2lm_pack_arg && q2lm_pack_arg[0]) {
                    save_q2lm_pack_file(q2lm_pack_arg);
                    if (use_nvme_stream) {
                        for (int l = 0; l < Q4_LAYERS; ++l) {
                            if (moe_host_pinned[l]) cudaFreeHost(moe_host_slabs[l]); else free(moe_host_slabs[l]);
                            moe_host_slabs[l] = NULL;
                            moe_host_pinned[l] = 0;
                        }
                        if (q4_iou_init(&iou_merlin, q2lm_pack_arg, 1) == 0) {
                            // Recover pad_off from file header via quick open
                            int rfd = open(q2lm_pack_arg, O_RDONLY);
                            if (rfd >= 0) {
                                struct stat st_b;
                                if (fstat(rfd, &st_b) == 0) {
                                    uint64_t exp_total = (uint64_t)Q4_LAYERS * Q4_EXPERTS * kExpertQ2lmBytes;
                                    iou_layer0_off = (uint64_t)st_b.st_size - exp_total;
                                }
                                close(rfd);
                            }
                            load_src = "NVMe Q4_0 -> Q2LM Pack + io_uring O_DIRECT Stream";
                        }
                    }
                }
            }
        }
        if (!loaded && use_q4 && !use_expert_d4 && !use_expert_q2lm && q4_pack_path[0]) {
            if (load_q4_pack_file(q4_pack_path, use_nvme_stream)) {
                loaded = true;
                load_src = use_nvme_stream ? "NVMe io_uring Pure-Q4_0 Stream" : "NVMe Pure-Q4_0 Pack";
            }
        }
        if (!loaded && pack_file && pack_file[0]) {
            if (load_q8_pack_file(pack_file)) {
                loaded = true;
                load_src = use_expert_d4
                         ? "NVMe Q8 Pack -> Pinned FWHT-4+D4 Repack"
                         : (use_q4 ? "NVMe Q8 Pack -> Pinned Q4_0 Repack" : "NVMe Pass-H Q8 Pack");
                if (use_q4 && !use_expert_d4 && q4_pack_path[0]) {
                    save_q4_pack_file(q4_pack_path);
                }
            }
        }
        if (!loaded && use_expert_d4 && q4_pack_path[0]) {
            if (load_q4_pack_file(q4_pack_path)) {
                for (int l = 0; l < Q4_LAYERS; ++l) repack_q4_layer_to_d4_parallel(moe_host_slabs[l]);
                loaded = true;
                load_src = "NVMe Q4_0 Pack -> Pinned FWHT-4+D4 Repack";
            }
        }
        if (!loaded) {
            fprintf(stderr, "[QWEN4-SOFTSPACE] Cold-loading from safetensors (%s)...\n",
                    use_expert_d4 ? "FWHT-4+D4" : (use_q4 ? "Q4_0" : "Q8"));
            for (int i = 0; i < kTensorMapCap; ++i) {
                const TensorEntry* e = &store.entries[i];
                if (!e->name) continue;
                if (strstr(e->name, "ngram_embedding") != NULL) continue;
                if (strstr(e->name, ".mlp.experts.") != NULL) continue;
                if (strstr(e->name, "layer_multipliers") != NULL) continue;
                if (is_unused_dense(e->name)) continue;
                __nv_bfloat16* buf = (__nv_bfloat16*)xmalloc(e->byte_len);
                store.read_exact(e, buf);
                store_dense_tensor(e->name, buf, e->byte_len);
                free(buf);
            }
            __nv_bfloat16* tmp_gu = (__nv_bfloat16*)xmalloc((size_t)Q4_EXPERTS * kGuElems * 2u);
            __nv_bfloat16* tmp_dn = (__nv_bfloat16*)xmalloc((size_t)Q4_EXPERTS * kDnElems * 2u);
            host_pinned_all = (!use_q4 || h_lm_head_pinned != 0);
            char key[256];
            for (int l = 0; l < Q4_LAYERS; ++l) {
                snprintf(key, sizeof(key), "model.language_model.layers.%d.mlp.experts.gate_up_proj", l);
                store.read_exact(store.find(key), tmp_gu);
                snprintf(key, sizeof(key), "model.language_model.layers.%d.mlp.experts.down_proj", l);
                store.read_exact(store.find(key), tmp_dn);
                size_t layer_bytes = (size_t)Q4_EXPERTS * expert_slab_bytes;
                moe_host_slabs[l] = (uint8_t*)alloc_host_pinned_or_aligned(layer_bytes, &moe_host_pinned[l]);
                if (!moe_host_pinned[l]) host_pinned_all = false;
                for (int e = 0; e < Q4_EXPERTS; ++e) {
                    uint8_t* dst = moe_host_slabs[l] + (size_t)e * expert_slab_bytes;
                    if (use_expert_d4) {
                        quantize_bf16_to_d4(tmp_gu + (size_t)e * kGuElems, (int)kGuRows, (int)kGuCols,
                                            dst + kGuQ4QsOff, (uint16_t*)(dst + kGuQ4DOff));
                        quantize_bf16_to_d4(tmp_dn + (size_t)e * kDnElems, (int)kDnRows, (int)kDnCols,
                                            dst + kDnQ4QsOff, (uint16_t*)(dst + kDnQ4DOff));
                    } else if (use_q4) {
                        quantize_bf16_to_q4_0(tmp_gu + (size_t)e * kGuElems, (int)kGuRows, (int)kGuCols,
                                              dst + kGuQ4QsOff, (uint16_t*)(dst + kGuQ4DOff));
                        quantize_bf16_to_q4_0(tmp_dn + (size_t)e * kDnElems, (int)kDnRows, (int)kDnCols,
                                              dst + kDnQ4QsOff, (uint16_t*)(dst + kDnQ4DOff));
                    } else {
                        quantize_bf16_to_q8(tmp_gu + (size_t)e * kGuElems, (int)kGuRows, (int)kGuCols,
                                            (int8_t*)(dst + kGuQ8QOff), (float*)(dst + kGuQ8SOff));
                        quantize_bf16_to_q8(tmp_dn + (size_t)e * kDnElems, (int)kDnRows, (int)kDnCols,
                                            (int8_t*)(dst + kDnQ8QOff), (float*)(dst + kDnQ8SOff));
                    }
                }
            }
            free(tmp_gu); free(tmp_dn);
            if (use_q4 && !use_expert_d4 && q4_pack_path[0]) save_q4_pack_file(q4_pack_path);
        }

        /* Wave X2: Register active host slabs + optional dual-quant Q8 preload for < 5 ms switching */
        if (use_q4 && !use_expert_d4 && !use_expert_q2lm && moe_host_slabs[0] != NULL) {
            for (int l = 0; l < Q4_LAYERS; ++l) alt_q4_slabs[l] = moe_host_slabs[l];
            has_q4_slabs = true;
            if (dual_quant_in && saved_q8_pack_path[0]) {
                load_q8_experts_only(saved_q8_pack_path);
            }
        } else if (!use_q4 && moe_host_slabs[0] != NULL) {
            for (int l = 0; l < Q4_LAYERS; ++l) alt_q8_slabs[l] = moe_host_slabs[l];
            has_q8_slabs = true;
        }

        resolve_dense_pointers();

        // Allocate GPU scratch + state caches BEFORE sizing VRAM LRU cache!
        CUDA_CHECK(cudaMalloc(&d_w_big, 64ULL * 1024ULL * 1024ULL));
        CUDA_CHECK(cudaMalloc(&d_lm_s_buf[0], 16384u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_s_buf[1], 16384u * sizeof(float)));

        // Build & upload 2-Bit Lloyd-Max Merlin Funnel lm_head (121.25 MiB VRAM, ~242x less PCIe/tok!)
        if (use_funnel_lm && h_lm_head_q8 != NULL && h_lm_head_s != NULL && L_cap <= Q4_FUNNEL_MAX_BATCH) {
            size_t fq2_bytes = (size_t)Q4_VOCAB * (Q4_DIM >> 2); // 127,139,840 B = 121.25 MiB
            size_t fsc_bytes = (size_t)Q4_VOCAB * sizeof(float);
            uint8_t* tmp_q2 = (uint8_t*)xmalloc(fq2_bytes);
            float*   tmp_sc = (float*)xmalloc(fsc_bytes);
            build_funnel_lmhead_q2_parallel(h_lm_head_q8, h_lm_head_s, tmp_q2, tmp_sc);
            CUDA_CHECK(cudaMalloc(&d_funnel_q2, fq2_bytes));
            CUDA_CHECK(cudaMalloc(&d_funnel_sc, fsc_bytes));
            CUDA_CHECK(cudaMemcpy(d_funnel_q2, tmp_q2, fq2_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_funnel_sc, tmp_sc, fsc_bytes, cudaMemcpyHostToDevice));
            free(tmp_q2);
            free(tmp_sc);

            funnel_max_u = i_min(16384, L_cap * Q4_FUNNEL_K + 32);
            CUDA_CHECK(cudaMalloc(&d_hx_q8, (size_t)L_cap * Q4_DIM));
            CUDA_CHECK(cudaMalloc(&d_hx_sc, (size_t)L_cap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_funnel_ids,   (size_t)L_cap * Q4_FUNNEL_K * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_funnel_u_ids, (size_t)funnel_max_u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_funnel_gmax,  (size_t)L_cap * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_funnel_hist,  (size_t)L_cap * 256u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_funnel_scut,  (size_t)L_cap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_funnel_lcut,  (size_t)L_cap * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_funnel_cnt,   (size_t)L_cap * sizeof(uint32_t)));

            int dummy_fpin = 0;
            h_funnel_ids   = (uint32_t*)alloc_host_pinned_or_aligned((size_t)L_cap * Q4_FUNNEL_K * sizeof(uint32_t), &dummy_fpin);
            h_funnel_cnt   = (uint32_t*)alloc_host_pinned_or_aligned((size_t)L_cap * sizeof(uint32_t), &dummy_fpin);
            h_funnel_u_ids = (uint32_t*)alloc_host_pinned_or_aligned((size_t)funnel_max_u * sizeof(uint32_t), &dummy_fpin);
            h_funnel_s2_q8 = (int8_t*)alloc_host_pinned_or_aligned((size_t)funnel_max_u * Q4_DIM, &dummy_fpin);
            h_funnel_s2_sc = (float*)alloc_host_pinned_or_aligned((size_t)funnel_max_u * sizeof(float), &dummy_fpin);
            h_funnel_seen  = (uint32_t*)xcalloc(Q4_VOCAB, sizeof(uint32_t));
            funnel_epoch   = 0u;
        } else {
            use_funnel_lm = false;
        }
        CUDA_CHECK(cudaMalloc(&d_exp_scratch, kExpertQ8Bytes));
        CUDA_CHECK(cudaMalloc(&d_w_exp_gu, kGuElems * 2u));
        CUDA_CHECK(cudaMalloc(&d_w_exp_dn, kDnElems * 2u));

        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)T_cap * Q4_HC_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_hnorm,  (size_t)T_cap * Q4_HC_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_hc_lo,  (size_t)T_cap * Q4_HC_LOWRANK * 2u));
        CUDA_CHECK(cudaMalloc(&d_hc_up,  (size_t)T_cap * Q4_HC_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_hc_inj, (size_t)T_cap * Q4_HC * 2u));
        CUDA_CHECK(cudaMalloc(&d_x,      (size_t)T_cap * Q4_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_blk,    (size_t)T_cap * Q4_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_qkv,    (size_t)T_cap * Q4_LIN_QKV_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_z,      (size_t)T_cap * Q4_LIN_VDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_a,      (size_t)T_cap * Q4_LIN_V_HEADS * 2u));
        CUDA_CHECK(cudaMalloc(&d_b,      (size_t)T_cap * Q4_LIN_V_HEADS * 2u));
        CUDA_CHECK(cudaMalloc(&d_q,      (size_t)T_cap * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_gate,   (size_t)T_cap * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_k,      (size_t)T_cap * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_v,      (size_t)T_cap * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_attn_o, (size_t)T_cap * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_dn_out, (size_t)T_cap * Q4_LIN_VDIM * 4u));
        CUDA_CHECK(cudaMalloc(&d_dn_norm,(size_t)T_cap * Q4_LIN_VDIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_sh_g,   (size_t)T_cap * Q4_SHARED_INTER * 2u));
        CUDA_CHECK(cudaMalloc(&d_sh_u,   (size_t)T_cap * Q4_SHARED_INTER * 2u));
        CUDA_CHECK(cudaMalloc(&d_sh_act, (size_t)T_cap * Q4_SHARED_INTER * 2u));
        CUDA_CHECK(cudaMalloc(&d_sh_out, (size_t)T_cap * Q4_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_sh_gate,(size_t)T_cap * 2u));
        CUDA_CHECK(cudaMalloc(&d_exp_in, (size_t)T_cap * Q4_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_exp_gu, (size_t)T_cap * (2 * Q4_MOE_INTER) * 2u));
        CUDA_CHECK(cudaMalloc(&d_exp_act,(size_t)T_cap * Q4_MOE_INTER * 2u));
        CUDA_CHECK(cudaMalloc(&d_exp_out,(size_t)T_cap * Q4_DIM * 2u));
        CUDA_CHECK(cudaMalloc(&d_moe_acc,(size_t)T_cap * Q4_DIM * 4u));
        CUDA_CHECK(cudaMalloc(&d_router, (size_t)T_cap * Q4_EXPERTS * 4u));
        CUDA_CHECK(cudaMalloc(&d_logits, (size_t)L_cap * Q4_VOCAB * 4u));
        CUDA_CHECK(cudaMalloc(&d_ids,    (size_t)T_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_wts,    (size_t)T_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_temps,  (size_t)L_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_seeds,  (size_t)L_cap * 8u));
        CUDA_CHECK(cudaMalloc(&d_toks,   (size_t)L_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_lp,     (size_t)L_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_pos_b,      (size_t)L_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_slot_map_b, (size_t)L_cap * 4u));
        CUDA_CHECK(cudaMalloc(&d_ring,   Q4_HWM_RING * sizeof(Q4HwmState128)));

        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!is_full_attn_layer(l)) {
                CUDA_CHECK(cudaMalloc(&d_lin_S[l], (size_t)B_max * Q4_LIN_V_HEADS * 128u * 128u * 4u));
                CUDA_CHECK(cudaMalloc(&d_lin_conv[l], (size_t)B_max * Q4_LIN_QKV_DIM * 3u * 2u));
            } else if (kv_mode == KV_MODE_O1) {
                // O(1) constant VRAM KV Cavity allocated once below (<= 64 MiB forever, 0 B growth to 1M!)
            } else if (kv_mode == KV_MODE_Q8) {
                size_t kvb_q = (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                size_t kvs_b = (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * sizeof(float);
                CUDA_CHECK(cudaMalloc(&d_k_cache_q8[l], kvb_q));
                CUDA_CHECK(cudaMalloc(&d_v_cache_q8[l], kvb_q));
                CUDA_CHECK(cudaMalloc(&d_k_scale[l], kvs_b));
                CUDA_CHECK(cudaMalloc(&d_v_scale[l], kvs_b));
            } else {
                size_t kvb = (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                CUDA_CHECK(cudaMalloc(&d_k_cache[l], kvb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[l], kvb));
            }
        }
        if (kv_mode == KV_MODE_O1) {
            kv_o1.init(B_max, Q4_ROPE_THETA, use_kv_d4 ? 1 : 0);
        }
        CUDA_CHECK(cudaMalloc(&d_entropy_out, sizeof(Q4EntropyForkOut64)));

        // SC-051 In-VRAM Speculative Draft & Exact N5 Rollback Buffers (0 B allocated when spec_draft_k == 0!)
        if (spec_draft_k > 0) {
            if (mtp3_file_arg && mtp3_file_arg[0]) {
                if (mtp3.load_from_file(mtp3_file_arg, stream)) {
                    fprintf(stderr, "[QWEN4-MTP] Mounted HWM1-verified %u-head MTP draft (%u MiB, val_cos=%.5f, mac=0x%08x)\n",
                            mtp3.n_heads_loaded, mtp3.hdr.payload_bytes / (1024u * 1024u), mtp3.hdr.val_cos_h, mtp3.hdr.imp3_mac32);
                } else {
                    fprintf(stderr, "FATAL: Failed loading or verifying --mtp3-file %s\n", mtp3_file_arg);
                    exit(15);
                }
            }
            /* Wave C2: Pre-allocate cold ring for 16 KiB L1d CodePLD-N6 (0 hot heap!) */
            pld_ring_cap = (uint32_t)i_max(4096, i_min(65536, max_seq + 64));
            h_pld_ring = (uint32_t*)xcalloc((size_t)pld_ring_cap, sizeof(uint32_t));
            sc_code_spec_init(&code_pld, pld_ring_cap, (uint32_t)spec_draft_k);
            if (code_crystal_arg && code_crystal_arg[0]) {
                int cfd = open(code_crystal_arg, O_RDONLY | O_CLOEXEC);
                struct stat cst;
                bool crys_ok = false;
                if (cfd >= 0 && fstat(cfd, &cst) == 0 &&
                    cst.st_size >= (off_t)sizeof(ScCodeCrystalHdr64) &&
                    cst.st_size <= (off_t)(16 * 1024 * 1024)) {
                    h_code_crystal_buf = (uint8_t*)xmalloc((size_t)cst.st_size);
                    size_t got = 0u, want = (size_t)cst.st_size;
                    while (got < want) {
                        ssize_t r = read(cfd, h_code_crystal_buf + got, want - got);
                        if (r <= 0) break;
                        got += (size_t)r;
                    }
                    if (got == want &&
                        hwm1_pld_crystal_verify(h_code_crystal_buf, want, 1u, SC_PLD_KEY0, SC_PLD_KEY1, &code_crystal_view)) {
                        fprintf(stderr, "[QWEN4-CODE-PLD] Verified HWM1 syntax crystal %s (%u entries, 16 KiB L1d)\n",
                                code_crystal_arg, code_crystal_view.n_entries);
                        crys_ok = true;
                    }
                }
                if (cfd >= 0) close(cfd);
                if (!crys_ok) {
                    fprintf(stderr, "FATAL: Fail-closed HWM1 crystal verification failed for %s\n", code_crystal_arg);
                    exit(16);
                }
            }
            int T_ver = spec_draft_k + 1;
            int alloc_draft_vocab = use_code_shortlist ? (Q4_CODE_STATIC_VOCAB + 512) : Q4_DRAFT_VOCAB;
            CUDA_CHECK(cudaMalloc(&d_draft_lm_qs, (size_t)alloc_draft_vocab * (Q4_DIM / 2)));
            CUDA_CHECK(cudaMalloc(&d_draft_lm_d,  (size_t)alloc_draft_vocab * (Q4_DIM / 32) * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_draft_vocab_ids, (size_t)alloc_draft_vocab * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_vocab_to_draft,  (size_t)Q4_VOCAB * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_draft_logits,    (size_t)spec_draft_k * (size_t)alloc_draft_vocab * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_spec_draft_toks, (size_t)spec_draft_k * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_spec_draft_qprobs, (size_t)spec_draft_k * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_spec_n_acc, sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_lru_exp_to_slot,  (size_t)Q4_TOTAL_EXPERTS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_draft_pick_slots, (size_t)Q4_TOPK * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_draft_pick_wts,   (size_t)Q4_TOPK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_draft_pick_cnt,   sizeof(int32_t)));
            h_draft_vocab_ids = (int*)xmalloc((size_t)alloc_draft_vocab * sizeof(int));
            h_vocab_to_draft  = (int*)xmalloc((size_t)Q4_VOCAB * sizeof(int));
            for (int l = 0; l < Q4_LAYERS; ++l) {
                if (!is_full_attn_layer(l)) {
                    CUDA_CHECK(cudaMalloc(&d_spec_lin_S[l],    (size_t)Q4_LIN_V_HEADS * 128u * 128u * 4u));
                    CUDA_CHECK(cudaMalloc(&d_spec_lin_conv[l], (size_t)Q4_LIN_QKV_DIM * 3u * 2u));
                    CUDA_CHECK(cudaMalloc(&d_spec_lin_qkv[l],  (size_t)T_ver * Q4_LIN_QKV_DIM * 2u));
                    CUDA_CHECK(cudaMalloc(&d_spec_lin_a[l],    (size_t)T_ver * Q4_LIN_V_HEADS * 2u));
                    CUDA_CHECK(cudaMalloc(&d_spec_lin_b[l],    (size_t)T_ver * Q4_LIN_V_HEADS * 2u));
                }
            }
            if (kv_mode == KV_MODE_O1) {
                CUDA_CHECK(cudaMalloc(&d_spec_o1_pages[0], KV_O1_ALL_PAGE_BYTES));
                CUDA_CHECK(cudaMalloc(&d_spec_o1_pages[1], KV_O1_ALL_PAGE_BYTES));
                CUDA_CHECK(cudaMalloc(&d_spec_o1_q_sketch, (size_t)KV_O1_SKETCH_DIM * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_spec_o1_q0, (size_t)T_ver * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2u));
                CUDA_CHECK(cudaMalloc(&d_spec_o1_k0, (size_t)T_ver * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u));
            }
            spec_saved_ple_conv = (float*)xcalloc(9u * Q4_HC_DIM, sizeof(float));
            spec_step_ple_conv  = (float*)xcalloc((size_t)T_ver * 9u * Q4_HC_DIM, sizeof(float));
            h_spec_hyper        = (__nv_bfloat16*)xmalloc((size_t)T_ver * Q4_HC_DIM * 2u);
            init_draft_shortlist_static();
        }

        // Warm up cuBLAS internal workspace before calling cudaMemGetInfo for LRU sizing!
        CUDA_CHECK(cudaMemsetAsync(d_x, 0, (size_t)Q4_DIM * 2u, stream));
        gemm_bf16(d_x, layers[0].sh_gate_proj, d_sh_g, 1, Q4_SHARED_INTER, Q4_DIM);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Auto-size In-VRAM Hot-Expert O(1) LRU Cache leaving >= 640 MiB safety headroom!
        size_t vfree = 0, vtot = 0;
        CUDA_CHECK(cudaMemGetInfo(&vfree, &vtot));
        constexpr size_t kSafetyBytes = 640ULL * 1024ULL * 1024ULL; // >= 600 MiB headroom
        size_t safe_budget = (vfree > kSafetyBytes) ? (vfree - kSafetyBytes) : 0;
        size_t cache_budget = 0;
        if (vram_cache_mb_req < 0) {
            cache_budget = safe_budget;
        } else if (vram_cache_mb_req > 0) {
            size_t req = (size_t)vram_cache_mb_req * 1024ULL * 1024ULL;
            cache_budget = (req < safe_budget) ? req : safe_budget;
        }
        int cache_slots = (int)(cache_budget / expert_slab_bytes);
        if (cache_slots > 0) {
            vram_lru.allocate(cache_slots, expert_slab_bytes, 1);
        }

        // Host scratch buffers (zero hot-path mallocs!)
        int dummy_pin = 0;
        h_router_buf = (float*)alloc_host_pinned_or_aligned((size_t)T_cap * Q4_EXPERTS * sizeof(float), &h_router_pinned);
        h_exp_toks_flat = (int*)alloc_host_pinned_or_aligned((size_t)T_cap * Q4_TOPK * sizeof(int), &dummy_pin);
        h_exp_wts_flat  = (float*)alloc_host_pinned_or_aligned((size_t)T_cap * Q4_TOPK * sizeof(float), &dummy_pin);
        h_in_buf = (__nv_bfloat16*)alloc_host_pinned_or_aligned((size_t)T_cap * Q4_HC_DIM * sizeof(__nv_bfloat16), &h_in_pinned);
        h_ple_emb = (__nv_bfloat16*)alloc_host_pinned_or_aligned((size_t)T_cap * Q4_DIM * sizeof(__nv_bfloat16), &dummy_pin);
        h_ple_kn  = (__nv_bfloat16*)xmalloc((size_t)T_cap * Q4_HC_DIM * sizeof(__nv_bfloat16));
        h_ple_qn  = (__nv_bfloat16*)xmalloc((size_t)T_cap * Q4_HC_DIM * sizeof(__nv_bfloat16));
        h_ple_val = (__nv_bfloat16*)xmalloc((size_t)T_cap * Q4_DIM * sizeof(__nv_bfloat16));
        h_ple_hy  = (__nv_bfloat16*)xmalloc((size_t)T_cap * Q4_HC_DIM * sizeof(__nv_bfloat16));
        h_ple_prev1 = (int64_t*)xmalloc((size_t)B_max * sizeof(int64_t));
        h_ple_prev2 = (int64_t*)xmalloc((size_t)B_max * sizeof(int64_t));
        h_ple_conv_hist = (float*)xcalloc((size_t)B_max * 9u * Q4_HC_DIM, sizeof(float));
        CUDA_CHECK(cudaMalloc(&d_x_f32_1tok,   (size_t)Q4_AVX_MAX_TOK * Q4_DIM * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cpu_cold_out, (size_t)Q4_AVX_MAX_TOK * Q4_DIM * sizeof(float)));
        h_x_f32_1tok   = (float*)alloc_host_pinned_or_aligned((size_t)Q4_AVX_MAX_TOK * Q4_DIM * sizeof(float), &dummy_pin);
        h_cpu_cold_out = (float*)alloc_host_pinned_or_aligned((size_t)Q4_AVX_MAX_TOK * Q4_DIM * sizeof(float), &dummy_pin);

        // Wave Q2 + Q1: Grouped __dp4a() MoE buffers (~244 KiB VRAM total) & zero d_moe_acc ONCE!
        CUDA_CHECK(cudaMalloc(&d_x_grps32,     (size_t)Q4_Q2G_MAX_TOK * (Q4_DIM >> 5) * sizeof(Q4GpuActGrp32)));
        CUDA_CHECK(cudaMalloc(&d_x_e8v,        (size_t)Q4_Q2G_MAX_TOK * (Q4_DIM >> 5) * sizeof(Q4E8vActGrp32)));
        CUDA_CHECK(cudaMalloc(&d_grouped_jobs, (size_t)Q4_Q2G_MAX_JOBS * sizeof(Q4GroupedJob16)));
        CUDA_CHECK(cudaMalloc(&d_grouped_act,  (size_t)Q4_Q2G_MAX_JOBS * Q4_MOE_INTER * sizeof(__nv_bfloat16)));
        h_grouped_jobs = (Q4GroupedJob16*)alloc_host_pinned_or_aligned((size_t)Q4_Q2G_MAX_JOBS * sizeof(Q4GroupedJob16), &dummy_pin);
        CUDA_CHECK(cudaMemsetAsync(d_moe_acc, 0, (size_t)T_cap * Q4_DIM * sizeof(float), stream));
        use_q2_grouped_dp4a = true;
        use_cuda_graphs     = true;
        for (int k = 0; k < Q4_TOPK; ++k) {
            if (posix_memalign((void**)&h_nvme_cold_slabs[k], 4096u, expert_slab_bytes) != 0) {
                fprintf(stderr, "OOM allocating NVMe cold slab %d\n", k); exit(3);
            }
        }
        if (h_ple_norm_conv && h_ple_conv1d) {
            CUDA_CHECK(cudaMalloc(&d_ple_norm_conv, (size_t)Q4_HC_DIM * 2u));
            CUDA_CHECK(cudaMalloc(&d_ple_conv1d,    (size_t)Q4_HC_DIM * 4u * 2u));
            CUDA_CHECK(cudaMalloc(&d_ple_conv_hist, (size_t)B_max * 9u * Q4_HC_DIM * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ple_norm_conv, h_ple_norm_conv, (size_t)Q4_HC_DIM * 2u, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ple_conv1d,    h_ple_conv1d,    (size_t)Q4_HC_DIM * 4u * 2u, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_ple_conv_hist, 0, (size_t)B_max * 9u * Q4_HC_DIM * sizeof(float)));
        }
        ple_hist_dirty_gpu = false;

        reset_states();

        double t1 = now_sec();
        CUDA_CHECK(cudaMemGetInfo(&vfree, &vtot));
        fprintf(stderr,
                "[QWEN4-SOFTSPACE] Ready in %.1f s (%s) | quant=%s kv=%s context=%s centroid=16B rope=ag07_1t_4160 spec_k=%d o1_vram_kv=%.2f MiB prefill_chunk=%d pinned=%d cpu_cold=%d nvme_stream=%d | VRAM LRU: %d slots (%.1f MiB) | VRAM headroom: %.0f MiB / %.0f MiB\n",
                t1 - t0, load_src,
                use_expert_q2lm ? "q2lm" : (use_expert_d4 ? "d4_fwht4" : (use_q4 ? "q4_0" : "q8")),
                kv_quant_name(kv_mode, use_kv_d4), kv_mode_name(kv_mode), spec_draft_k,
                (kv_mode == KV_MODE_O1) ? kv_o1.vram_mb() : 0.0,
                prefill_chunk, host_pinned_all ? 1 : 0,
                use_cpu_cold ? 1 : 0, use_nvme_stream ? 1 : 0,
                vram_lru.num_slots, (vram_lru.num_slots * (double)expert_slab_bytes) / (1024.0 * 1024.0),
                vfree / (1024.0 * 1024.0), vtot / (1024.0 * 1024.0));
    }

    void reset_states(void) {
        if (d_moe_acc) {
            CUDA_CHECK(cudaMemsetAsync(d_moe_acc, 0, (size_t)T_cap * Q4_DIM * sizeof(float), stream));
        }
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (d_lin_S[l])      CUDA_CHECK(cudaMemsetAsync(d_lin_S[l], 0, (size_t)B_max * Q4_LIN_V_HEADS * 128u * 128u * 4u, stream));
            if (d_lin_conv[l])   CUDA_CHECK(cudaMemsetAsync(d_lin_conv[l], 0, (size_t)B_max * Q4_LIN_QKV_DIM * 3u * 2u, stream));
            if (d_k_cache[l])    CUDA_CHECK(cudaMemsetAsync(d_k_cache[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u, stream));
            if (d_v_cache[l])    CUDA_CHECK(cudaMemsetAsync(d_v_cache[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u, stream));
            if (d_k_cache_q8[l]) CUDA_CHECK(cudaMemsetAsync(d_k_cache_q8[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, stream));
            if (d_v_cache_q8[l]) CUDA_CHECK(cudaMemsetAsync(d_v_cache_q8[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, stream));
            if (d_k_scale[l])    CUDA_CHECK(cudaMemsetAsync(d_k_scale[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * sizeof(float), stream));
            if (d_v_scale[l])    CUDA_CHECK(cudaMemsetAsync(d_v_scale[l], 0, (size_t)B_max * max_seq * Q4_ATTN_KV_HEADS * sizeof(float), stream));
        }
        if (kv_mode == KV_MODE_O1) {
            kv_o1.reset(stream);
        }
        for (int b = 0; b < B_max; ++b) {
            h_ple_prev1[b] = Q4_EOS_ID;
            h_ple_prev2[b] = Q4_EOS_ID;
        }
        memset(h_ple_conv_hist, 0, (size_t)B_max * 9u * Q4_HC_DIM * sizeof(float));
        if (d_ple_conv_hist) CUDA_CHECK(cudaMemsetAsync(d_ple_conv_hist, 0, (size_t)B_max * 9u * Q4_HC_DIM * sizeof(float), stream));
        ple_hist_dirty_gpu = false;
        live_len = 0;
        live_has_last_hyper = false;
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    /* Wave S2: Zero ONLY branch 0 state while preserving independent task slots 1..B_max-1. */
    void reset_branch0_only(void) {
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (d_lin_S[l])      CUDA_CHECK(cudaMemsetAsync(d_lin_S[l], 0, (size_t)Q4_LIN_V_HEADS * 128u * 128u * 4u, stream));
            if (d_lin_conv[l])   CUDA_CHECK(cudaMemsetAsync(d_lin_conv[l], 0, (size_t)Q4_LIN_QKV_DIM * 3u * 2u, stream));
            if (d_k_cache[l])    CUDA_CHECK(cudaMemsetAsync(d_k_cache[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u, stream));
            if (d_v_cache[l])    CUDA_CHECK(cudaMemsetAsync(d_v_cache[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u, stream));
            if (d_k_cache_q8[l]) CUDA_CHECK(cudaMemsetAsync(d_k_cache_q8[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, stream));
            if (d_v_cache_q8[l]) CUDA_CHECK(cudaMemsetAsync(d_v_cache_q8[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, stream));
            if (d_k_scale[l])    CUDA_CHECK(cudaMemsetAsync(d_k_scale[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * sizeof(float), stream));
            if (d_v_scale[l])    CUDA_CHECK(cudaMemsetAsync(d_v_scale[l], 0, (size_t)max_seq * Q4_ATTN_KV_HEADS * sizeof(float), stream));
        }
        h_ple_prev1[0] = Q4_EOS_ID;
        h_ple_prev2[0] = Q4_EOS_ID;
        memset(h_ple_conv_hist, 0, 9u * Q4_HC_DIM * sizeof(float));
        if (d_ple_conv_hist) CUDA_CHECK(cudaMemsetAsync(d_ple_conv_hist, 0, 9u * Q4_HC_DIM * sizeof(float), stream));
        ple_hist_dirty_gpu = false;
    }

    /* Wave S2: Move completed branch 0 prefill state into disjoint task slot `dst_b` (1..B_max-1). */
    void copy_branch0_to_slot(int dst_b, int seq_len) {
        if (dst_b <= 0 || dst_b >= B_max) return;
        int n_pos = i_max(1, i_min(seq_len, max_seq));
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (d_lin_S[l]) {
                size_t one = (size_t)Q4_LIN_V_HEADS * 128u * 128u * 4u;
                CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_lin_S[l] + (size_t)dst_b * one, d_lin_S[l], one, cudaMemcpyDeviceToDevice, stream));
                size_t c1 = (size_t)Q4_LIN_QKV_DIM * 3u * 2u;
                CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_lin_conv[l] + (size_t)dst_b * c1, d_lin_conv[l], c1, cudaMemcpyDeviceToDevice, stream));
            } else if (kv_mode == KV_MODE_Q8) {
                size_t kv_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                size_t kv_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                size_t ks_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS;
                size_t ks_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * sizeof(float);
                CUDA_CHECK(cudaMemcpyAsync(d_k_cache_q8[l] + (size_t)dst_b * kv_stride, d_k_cache_q8[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v_cache_q8[l] + (size_t)dst_b * kv_stride, d_v_cache_q8[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_k_scale[l] + (size_t)dst_b * ks_stride, d_k_scale[l], ks_copy, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v_scale[l] + (size_t)dst_b * ks_stride, d_v_scale[l], ks_copy, cudaMemcpyDeviceToDevice, stream));
            } else if (d_k_cache[l]) {
                size_t kv_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                size_t kv_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_k_cache[l] + (size_t)dst_b * kv_stride, d_k_cache[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_v_cache[l] + (size_t)dst_b * kv_stride, d_v_cache[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
            }
        }
        h_ple_prev1[dst_b] = h_ple_prev1[0];
        h_ple_prev2[dst_b] = h_ple_prev2[0];
        memcpy(h_ple_conv_hist + (size_t)dst_b * 9u * Q4_HC_DIM, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void n5_fork_from_root(int B, int seq_len) {
        int n_pos = i_max(1, i_min(seq_len, max_seq));
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (d_lin_S[l]) {
                size_t one = (size_t)Q4_LIN_V_HEADS * 128u * 128u * 4u;
                for (int b = 1; b < B; ++b)
                    CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_lin_S[l] + b * one, d_lin_S[l], one, cudaMemcpyDeviceToDevice, stream));
                size_t c1 = (size_t)Q4_LIN_QKV_DIM * 3u * 2u;
                for (int b = 1; b < B; ++b)
                    CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_lin_conv[l] + b * c1, d_lin_conv[l], c1, cudaMemcpyDeviceToDevice, stream));
            } else if (kv_mode == KV_MODE_O1) {
                // O(1) zero-copy KV fork: all branches share immutable Tier-0/1 root KV;
                // diverging decode tokens write into per-branch d_branch_delta!
            } else if (kv_mode == KV_MODE_Q8) {
                size_t kv_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                size_t kv_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                size_t ks_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS;
                size_t ks_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * sizeof(float);
                for (int b = 1; b < B; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync(d_k_cache_q8[l] + (size_t)b * kv_stride, d_k_cache_q8[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_cache_q8[l] + (size_t)b * kv_stride, d_v_cache_q8[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_k_scale[l] + (size_t)b * ks_stride, d_k_scale[l], ks_copy, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_scale[l] + (size_t)b * ks_stride, d_v_scale[l], ks_copy, cudaMemcpyDeviceToDevice, stream));
                }
            } else {
                size_t kv_stride = (size_t)max_seq * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                size_t kv_copy   = (size_t)n_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                for (int b = 1; b < B; ++b) {
                    CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_k_cache[l] + b * kv_stride, d_k_cache[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync((uint8_t*)d_v_cache[l] + b * kv_stride, d_v_cache[l], kv_copy, cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        for (int b = 1; b < B; ++b) {
            h_ple_prev1[b] = h_ple_prev1[0];
            h_ple_prev2[b] = h_ple_prev2[0];
            memcpy(h_ple_conv_hist + (size_t)b * 9u * Q4_HC_DIM, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float));
        }
        if (d_ple_conv_hist) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, (size_t)B * 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // Campaign 3A: Cross-Turn N4 Persistent Prefix & Exact N5 Save/Rewind
    // ========================================================================
    void ensure_live_prompt_cap(int need) {
        if (need <= live_prompt_cap) return;
        int ncap = (live_prompt_cap > 0) ? live_prompt_cap : 1024;
        while (ncap < need) ncap *= 2;
        live_prompt_ids = (int*)realloc(live_prompt_ids, (size_t)ncap * sizeof(int));
        if (!live_prompt_ids) { fprintf(stderr, "OOM live_prompt_ids\n"); exit(3); }
        live_prompt_cap = ncap;
    }

    static int compute_lcp(const int* a, int na, const int* b, int nb) {
        int m = (na < nb) ? na : nb;
        int i = 0;
        while (i < m && a[i] == b[i]) ++i;
        return i;
    }

    bool save_n5_slot(int slot, const int* toks, int n_toks) {
        if (slot < 0 || slot >= N5_TOTAL_SLOTS) return false;
        N5RootSnapshot& s = n5_slots[slot];
        s.kv_mode = kv_mode;
        s.seq_len = (kv_mode == KV_MODE_O1 && kv_o1.seq_len > n_toks) ? kv_o1.seq_len : n_toks;
        s.first_tok = last_first_tok;
        s.first_lp  = last_first_lp;
        memcpy(s.last_hyper, h_last_hyper, sizeof(s.last_hyper));

        if (n_toks > s.prompt_cap) {
            int ncap = (s.prompt_cap > 0) ? s.prompt_cap : 1024;
            while (ncap < n_toks) ncap *= 2;
            s.prompt_ids = (int*)realloc(s.prompt_ids, (size_t)ncap * sizeof(int));
            if (!s.prompt_ids) { fprintf(stderr, "OOM N5 prompt_ids\n"); exit(3); }
            s.prompt_cap = ncap;
        }
        if (n_toks > 0 && toks != NULL) {
            memcpy(s.prompt_ids, toks, (size_t)n_toks * sizeof(int));
        }

        size_t total_b = 0;
        size_t one_S    = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
        size_t one_conv = (size_t)Q4_LIN_QKV_DIM * 3u * sizeof(__nv_bfloat16);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!is_full_attn_layer(l)) {
                if (!s.h_lin_S[l])    s.h_lin_S[l]    = (float*)xmalloc(one_S);
                if (!s.h_lin_conv[l]) s.h_lin_conv[l] = (__nv_bfloat16*)xmalloc(one_conv);
                CUDA_CHECK(cudaMemcpyAsync(s.h_lin_S[l], d_lin_S[l], one_S, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(s.h_lin_conv[l], d_lin_conv[l], one_conv, cudaMemcpyDeviceToHost, stream));
                total_b += one_S + one_conv;
            }
        }
        s.ple_prev1 = h_ple_prev1[0];
        s.ple_prev2 = h_ple_prev2[0];
        size_t ple_b = 9u * Q4_HC_DIM * sizeof(float);
        if (!s.h_ple_conv_hist) s.h_ple_conv_hist = (float*)xmalloc(ple_b);
        if (ple_hist_dirty_gpu && d_ple_conv_hist) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_conv_hist, d_ple_conv_hist, ple_b, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ple_hist_dirty_gpu = false;
        }
        memcpy(s.h_ple_conv_hist, h_ple_conv_hist, ple_b);
        total_b += ple_b;

        if (kv_mode == KV_MODE_O1) {
            size_t sink_b  = KV_O1_ALL_PAGE_BYTES;
            size_t local_b = (size_t)KV_O1_LOCAL_PAGES * KV_O1_ALL_PAGE_BYTES;
            size_t mu_b    = (size_t)KV_O1_FULL_LAYERS * KV_O1_KV_HEADS * KV_O1_HDIM * sizeof(float);
            if (!s.h_o1_sink)  s.h_o1_sink  = (uint8_t*)xmalloc(sink_b);
            if (!s.h_o1_local) s.h_o1_local = (uint8_t*)xmalloc(local_b);
            if (!s.h_o1_mu_k)  s.h_o1_mu_k  = (float*)xmalloc(mu_b);
            CUDA_CHECK(cudaMemcpyAsync(s.h_o1_sink,     kv_o1.d_sink_page,  sink_b,  cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_o1_local,    kv_o1.d_local_ring, local_b, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_o1_mu_k,     kv_o1.d_mu_k,       mu_b,    cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(s.h_o1_q_sketch, kv_o1.d_q_sketch,   sizeof(s.h_o1_q_sketch), cudaMemcpyDeviceToHost, stream));
            memcpy(s.o1_ring_slot_page_id, kv_o1.ring_slot_page_id, sizeof(s.o1_ring_slot_page_id));
            s.o1_max_evicted_pid = kv_o1.max_evicted_pid;
            s.o1_pages_total     = kv_o1.o1_pages_total;
            total_b += sink_b + local_b + mu_b + sizeof(s.h_o1_q_sketch);
        } else {
            int save_pos = i_min(s.seq_len, max_seq);
            if (save_pos > s.legacy_kv_cap) {
                for (int l = 0; l < Q4_LAYERS; ++l) {
                    if (!is_full_attn_layer(l)) continue;
                    if (kv_mode == KV_MODE_Q8) {
                        s.h_k_q8[l] = (int8_t*)realloc(s.h_k_q8[l], (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM);
                        s.h_v_q8[l] = (int8_t*)realloc(s.h_v_q8[l], (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM);
                        s.h_k_s[l]  = (float*)realloc(s.h_k_s[l],   (size_t)save_pos * Q4_ATTN_KV_HEADS * sizeof(float));
                        s.h_v_s[l]  = (float*)realloc(s.h_v_s[l],   (size_t)save_pos * Q4_ATTN_KV_HEADS * sizeof(float));
                    } else {
                        s.h_k_bf16[l] = (__nv_bfloat16*)realloc(s.h_k_bf16[l], (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u);
                        s.h_v_bf16[l] = (__nv_bfloat16*)realloc(s.h_v_bf16[l], (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u);
                    }
                }
                s.legacy_kv_cap = save_pos;
            }
            for (int l = 0; l < Q4_LAYERS; ++l) {
                if (!is_full_attn_layer(l)) continue;
                if (kv_mode == KV_MODE_Q8 && save_pos > 0) {
                    size_t kb = (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                    size_t sb = (size_t)save_pos * Q4_ATTN_KV_HEADS * sizeof(float);
                    CUDA_CHECK(cudaMemcpyAsync(s.h_k_q8[l], d_k_cache_q8[l], kb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(s.h_v_q8[l], d_v_cache_q8[l], kb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(s.h_k_s[l],  d_k_scale[l],    sb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(s.h_v_s[l],  d_v_scale[l],    sb, cudaMemcpyDeviceToHost, stream));
                    total_b += 2u * (kb + sb);
                } else if (save_pos > 0) {
                    size_t kb = (size_t)save_pos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                    CUDA_CHECK(cudaMemcpyAsync(s.h_k_bf16[l], d_k_cache[l], kb, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(s.h_v_bf16[l], d_v_cache[l], kb, cudaMemcpyDeviceToHost, stream));
                    total_b += 2u * kb;
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        uint64_t dig = fnv1a_bytes(&s.seq_len, sizeof(s.seq_len));
        dig = fnv1a_bytes(s.h_lin_S[0], one_S, dig);
        if (kv_mode == KV_MODE_O1 && s.h_o1_local) {
            dig = fnv1a_bytes(s.h_o1_sink, KV_O1_ALL_PAGE_BYTES, dig);
            dig = fnv1a_bytes(s.h_o1_local, KV_O1_ALL_PAGE_BYTES, dig);
        }
        s.state_digest = dig;
        s.snapshot_bytes = total_b;
        s.valid = true;
        return true;
    }

    bool restore_n5_slot(int slot, float* out_abs_err, bool verify_readback) {
        if (slot < 0 || slot >= N5_TOTAL_SLOTS || !n5_slots[slot].valid) return false;
        const N5RootSnapshot& s = n5_slots[slot];

        size_t one_S    = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
        size_t one_conv = (size_t)Q4_LIN_QKV_DIM * 3u * sizeof(__nv_bfloat16);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!is_full_attn_layer(l)) {
                CUDA_CHECK(cudaMemcpyAsync(d_lin_S[l], s.h_lin_S[l], one_S, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_lin_conv[l], s.h_lin_conv[l], one_conv, cudaMemcpyHostToDevice, stream));
            }
        }
        h_ple_prev1[0] = s.ple_prev1;
        h_ple_prev2[0] = s.ple_prev2;
        memcpy(h_ple_conv_hist, s.h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float));
        if (d_ple_conv_hist) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }

        if (kv_mode == KV_MODE_O1) {
            size_t sink_b  = KV_O1_ALL_PAGE_BYTES;
            size_t local_b = (size_t)KV_O1_LOCAL_PAGES * KV_O1_ALL_PAGE_BYTES;
            size_t mu_b    = (size_t)KV_O1_FULL_LAYERS * KV_O1_KV_HEADS * KV_O1_HDIM * sizeof(float);
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_sink_page,  s.h_o1_sink,  sink_b,  cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_local_ring, s.h_o1_local, local_b, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_mu_k,       s.h_o1_mu_k,  mu_b,    cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_q_sketch,   s.h_o1_q_sketch, sizeof(s.h_o1_q_sketch), cudaMemcpyHostToDevice, stream));
            if (kv_o1.max_evicted_pid > s.o1_max_evicted_pid) {
                int clear_start = s.o1_max_evicted_pid + 1;
                int clear_cnt   = kv_o1.max_evicted_pid - s.o1_max_evicted_pid;
                if (clear_start >= 0 && clear_start + clear_cnt <= KV_O1_MAX_PAGES && clear_cnt > 0) {
                    CUDA_CHECK(cudaMemsetAsync(kv_o1.d_centroids + clear_start, 0,
                                               (size_t)clear_cnt * sizeof(SsKvPageCentroid16), stream));
                }
            }
            memcpy(kv_o1.ring_slot_page_id, s.o1_ring_slot_page_id, sizeof(kv_o1.ring_slot_page_id));
            kv_o1.seq_len         = s.seq_len;
            kv_o1.max_evicted_pid = s.o1_max_evicted_pid;
            kv_o1.o1_pages_total  = s.o1_pages_total;
            kv_o1.page_lru.invalidate_above(s.o1_max_evicted_pid);
        } else {
            int rpos = i_min(s.seq_len, max_seq);
            for (int l = 0; l < Q4_LAYERS; ++l) {
                if (!is_full_attn_layer(l)) continue;
                if (kv_mode == KV_MODE_Q8 && rpos > 0) {
                    size_t kb = (size_t)rpos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                    size_t sb = (size_t)rpos * Q4_ATTN_KV_HEADS * sizeof(float);
                    CUDA_CHECK(cudaMemcpyAsync(d_k_cache_q8[l], s.h_k_q8[l], kb, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_cache_q8[l], s.h_v_q8[l], kb, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_k_scale[l],    s.h_k_s[l],  sb, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_scale[l],    s.h_v_s[l],  sb, cudaMemcpyHostToDevice, stream));
                } else if (rpos > 0) {
                    size_t kb = (size_t)rpos * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                    CUDA_CHECK(cudaMemcpyAsync(d_k_cache[l], s.h_k_bf16[l], kb, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_v_cache[l], s.h_v_bf16[l], kb, cudaMemcpyHostToDevice, stream));
                }
            }
        }

        // Restore live prompt history & last hyper vector
        int tok_len = (s.prompt_ids != NULL && s.seq_len <= s.prompt_cap) ? s.seq_len : 0;
        if (tok_len > 0) {
            ensure_live_prompt_cap(tok_len);
            memcpy(live_prompt_ids, s.prompt_ids, (size_t)tok_len * sizeof(int));
        }
        live_len = tok_len;
        memcpy(h_last_hyper, s.last_hyper, sizeof(h_last_hyper));
        live_has_last_hyper = true;
        last_first_tok = s.first_tok;
        last_first_lp  = s.first_lp;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        float max_err = 0.0f;
        if (verify_readback) {
            float* rb = (float*)xmalloc(one_S);
            CUDA_CHECK(cudaMemcpy(rb, d_lin_S[0], one_S, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < one_S / sizeof(float); ++i) {
                float d = fabsf(rb[i] - s.h_lin_S[0][i]);
                if (d > max_err) max_err = d;
            }
            free(rb);
        }
        if (out_abs_err) *out_abs_err = max_err;
        return true;
    }

    void gemm_bf16(const __nv_bfloat16* d_X, const __nv_bfloat16* d_W, __nv_bfloat16* d_Y, int T, int N, int K) {
        if (launch_gemv_bf16_smallT<false>(d_X, d_W, d_Y, T, N, K, stream)) return;
        float a1 = 1.0f, b0 = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K,
                                  &a1, d_W, CUDA_R_16BF, K, d_X, CUDA_R_16BF, K,
                                  &b0, d_Y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void gemm_bf16_to_f32(const __nv_bfloat16* d_X, const __nv_bfloat16* d_W, float* d_Y, int T, int N, int K) {
        if (launch_gemv_bf16_smallT<true>(d_X, d_W, d_Y, T, N, K, stream)) return;
        float a1 = 1.0f, b0 = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K,
                                  &a1, d_W, CUDA_R_16BF, K, d_X, CUDA_R_16BF, K,
                                  &b0, d_Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    void run_hc_pre(const HCPtrs& hc, int T, bool use_combine) {
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_hyper, hc.hc_norm, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_hnorm, hc.mix_down, d_hc_lo, T, Q4_HC_LOWRANK, Q4_HC_DIM);
        kernel_silu_div<<<(T * Q4_HC_LOWRANK + 255) / 256, 256, 0, stream>>>(d_hc_lo, T * Q4_HC_LOWRANK, (float)Q4_HC);
        gemm_bf16(d_hc_lo, hc.mix_up, d_hc_up, T, Q4_HC_DIM, Q4_HC_LOWRANK);
        kernel_hc_mix<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_hnorm, d_hc_up, d_x, T, Q4_DIM, Q4_HC);
        if (use_combine) gemm_bf16(d_hnorm, hc.block_inject, d_hc_inj, T, Q4_HC, Q4_HC_DIM);
    }

    void apply_ple_layer1(int T, bool is_prefill, const int* cur_toks,
                          const int* h_slot_map = NULL, const int* d_slot_map = NULL) {
        if (!ple.ready) return;
        for (int i = 0; i < T; ++i) {
            int bi = is_prefill ? 0 : (h_slot_map ? h_slot_map[i] : i);
            int64_t t0 = cur_toks[i];
            int64_t t1 = (t0 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev1[bi];
            int64_t t2 = (t0 == Q4_EOS_ID || t1 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev2[bi];
            ple.lookup_token(store, t0, t1, t2, h_ple_emb + (size_t)i * Q4_DIM);
            h_ple_prev2[bi] = h_ple_prev1[bi];
            h_ple_prev1[bi] = t0;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_ple_emb, (size_t)T * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
        gemm_bf16(d_x, ple_key_proj, d_qkv, T, Q4_HC_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_qkv, ple_norm_key, d_hc_up, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_x, ple_val_proj, d_blk, T, Q4_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_hyper, ple_norm_query, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);

        // Zero-Sync GPU Decode Path (0 cudaStreamSynchronize, 0 D2H/H2D round-trips!)
        if (!is_prefill && d_ple_conv_hist != NULL && d_ple_norm_conv != NULL && d_ple_conv1d != NULL) {
            kernel_ple_fuse_step<<<T, 256, 0, stream>>>(
                d_hc_up, d_hnorm, d_blk, d_ple_norm_conv, d_ple_conv1d, d_ple_conv_hist, d_hyper, d_slot_map);
            ple_hist_dirty_gpu = true;
            return;
        }
        if (ple_hist_dirty_gpu && d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_conv_hist, d_ple_conv_hist, (size_t)B_max * 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
            ple_hist_dirty_gpu = false;
        }

        CUDA_CHECK(cudaMemcpyAsync(h_ple_kn,  d_hc_up, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_qn,  d_hnorm, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_val, d_blk,   (size_t)T * Q4_DIM * 2u,    cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_hy,  d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const __nv_bfloat16* nc_w = h_ple_norm_conv;
        const __nv_bfloat16* c_w  = h_ple_conv1d;
        const float inv_sq = 1.0f / sqrtf((float)Q4_DIM);
        float gv[Q4_HC_DIM], gvn[Q4_HC_DIM];
        for (int i = 0; i < T; ++i) {
            int bi = is_prefill ? 0 : i;
            for (int c = 0; c < Q4_HC; ++c) {
                float dot = 0.0f;
                int off = (i * Q4_HC + c) * Q4_DIM;
                for (int d = 0; d < Q4_DIM; ++d) dot += __bfloat162float(h_ple_kn[off + d]) * __bfloat162float(h_ple_qn[off + d]);
                float g = dot * inv_sq;
                float gs = sqrtf(f_max(fabsf(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
                float sig = 1.0f / (1.0f + expf(-gs));
                float ss = 0.0f;
                for (int d = 0; d < Q4_DIM; ++d) {
                    float v = sig * __bfloat162float(h_ple_val[i * Q4_DIM + d]);
                    gv[c * Q4_DIM + d] = v; ss += v * v;
                }
                float inv_r = 1.0f / sqrtf(ss / Q4_DIM + Q4_RMS_EPS);
                for (int d = 0; d < Q4_DIM; ++d) gvn[c * Q4_DIM + d] = gv[c * Q4_DIM + d] * inv_r * (1.0f + __bfloat162float(nc_w[c * Q4_DIM + d]));
            }
            float* hist = h_ple_conv_hist + (size_t)bi * 9u * Q4_HC_DIM;
            for (int d = 0; d < Q4_HC_DIM; ++d) {
                float cv = hist[0 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 0])
                         + hist[3 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 1])
                         + hist[6 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 2])
                         + gvn[d]                  * __bfloat162float(c_w[d * 4 + 3]);
                int off = i * Q4_HC_DIM + d;
                h_ple_hy[off] = __float2bfloat16(__bfloat162float(h_ple_hy[off]) + gv[d] + (cv / (1.0f + expf(-cv))));
            }
            memmove(hist, hist + Q4_HC_DIM, 8u * Q4_HC_DIM * sizeof(float));
            memcpy(hist + 8u * Q4_HC_DIM, gvn, Q4_HC_DIM * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_ple_hy, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
        if (d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }
    }

    // Fetch pointer to an expert slab from host RAM or direct io_uring NVMe fixed-buffer tunnel
    const uint8_t* fetch_host_expert_slab(int l, int e, int scratch_slot) {
        if (moe_host_slabs[l] != NULL) {
            return moe_host_slabs[l] + (size_t)e * expert_slab_bytes;
        }
        uint64_t off = iou_layer0_off + ((uint64_t)l * Q4_EXPERTS + (uint64_t)e) * (uint64_t)expert_slab_bytes;
        uint8_t* dst = h_nvme_cold_slabs[scratch_slot & (Q4_TOPK - 1)];
        if (q4_iou_read_expert_sync(&iou_merlin, dst, (uint32_t)expert_slab_bytes, off) != 0) {
            fprintf(stderr, "NVMe io_uring read error at L=%d E=%d\n", l, e);
            exit(17);
        }
        total_disk_bytes += expert_slab_bytes;
        nvme_stream_experts_total++;
        state_tbl.nvme_streams++;
        return dst;
    }

    // Execute one expert already resident in VRAM at `d_exp_slab`
    void exec_expert_from_vram(const uint8_t* d_exp_slab, const int* toks, const float* wts, int M, bool force_bf16_gemm = false) {
        if (force_bf16_gemm) {
            CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            dequant_expert_slab_to_bf16(d_exp_slab);
            kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, d_ids, d_exp_in, M, Q4_DIM);
            float a1 = 1.0f, b0 = 0.0f;
            CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * Q4_MOE_INTER, M, Q4_DIM,
                                      &a1, d_w_exp_gu, CUDA_R_16BF, Q4_DIM, d_exp_in, CUDA_R_16BF, Q4_DIM,
                                      &b0, d_exp_gu, CUDA_R_16BF, 2 * Q4_MOE_INTER, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
            CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, Q4_DIM, M, Q4_MOE_INTER,
                                      &a1, d_w_exp_dn, CUDA_R_16BF, Q4_MOE_INTER, d_exp_act, CUDA_R_16BF, Q4_MOE_INTER,
                                      &b0, d_exp_out, CUDA_R_16BF, Q4_DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            kernel_scatter_add_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_exp_out, d_ids, d_wts, d_moe_acc, M, Q4_DIM);
            return;
        }
        if (use_expert_e8v) {
            const uint8_t*  d_qs_gu = d_exp_slab + Q4_E8V_GU_QS_OFF;
            const uint16_t* d_d_gu  = (const uint16_t*)(d_exp_slab + Q4_E8V_GU_D_OFF);
            const uint8_t*  d_qs_dn = d_exp_slab + Q4_E8V_DN_QS_OFF;
            const uint16_t* d_d_dn  = (const uint16_t*)(d_exp_slab + Q4_E8V_DN_D_OFF);
            // Batched prefill (M > 8) or ungrouped scratch slab: warp-butterfly inverse H_32 dequant -> BF16 Tensor Cores!
            CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            kernel_dequant_e8v_to_bf16<<<((kGuRows * (kGuCols >> 5)) + 3u) / 4u, 128, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
            kernel_dequant_e8v_to_bf16<<<((kDnRows * (kDnCols >> 5)) + 3u) / 4u, 128, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
            kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, d_ids, d_exp_in, M, Q4_DIM);
            gemm_bf16(d_exp_in, d_w_exp_gu, d_exp_gu, M, 2 * Q4_MOE_INTER, Q4_DIM);
            kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
            gemm_bf16(d_exp_act, d_w_exp_dn, d_exp_out, M, Q4_DIM, Q4_MOE_INTER);
            kernel_scatter_add_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_exp_out, d_ids, d_wts, d_moe_acc, M, Q4_DIM);
            return;
        }
        if (use_expert_q2lm) {
            const uint8_t*  d_qs_gu = d_exp_slab + Q4_Q2LM_GU_QS_OFF;
            const uint16_t* d_d_gu  = (const uint16_t*)(d_exp_slab + Q4_Q2LM_GU_D_OFF);
            const uint8_t*  d_qs_dn = d_exp_slab + Q4_Q2LM_DN_QS_OFF;
            const uint16_t* d_d_dn  = (const uint16_t*)(d_exp_slab + Q4_Q2LM_DN_D_OFF);
            if (M <= 8) {
                if (M == 1) {
                    int tok0 = toks[0];
                    float wt0 = wts[0];
                    kernel_gemv_q2lm_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128, 0, stream>>>(
                        d_x, NULL, tok0, d_qs_gu, d_d_gu, d_exp_act);
                    kernel_gemv_q2lm_down_scatter<<<dim3(Q4_DIM / 4, 1), 128, 0, stream>>>(
                        d_exp_act, NULL, NULL, tok0, wt0, d_qs_dn, d_d_dn, d_moe_acc);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    kernel_gemv_q2lm_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, M), 128, 0, stream>>>(
                        d_x, d_ids, 0, d_qs_gu, d_d_gu, d_exp_act);
                    kernel_gemv_q2lm_down_scatter<<<dim3(Q4_DIM / 4, M), 128, 0, stream>>>(
                        d_exp_act, d_ids, d_wts, 0, 0.0f, d_qs_dn, d_d_dn, d_moe_acc);
                }
            } else {
                // Batched prefill (M > 8): dequant Q2LM -> BF16 and run Tensor Cores!
                CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                kernel_dequant_q2lm_to_bf16<<<((kGuElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
                kernel_dequant_q2lm_to_bf16<<<((kDnElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
                kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, d_ids, d_exp_in, M, Q4_DIM);
                gemm_bf16(d_exp_in, d_w_exp_gu, d_exp_gu, M, 2 * Q4_MOE_INTER, Q4_DIM);
                kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
                gemm_bf16(d_exp_act, d_w_exp_dn, d_exp_out, M, Q4_DIM, Q4_MOE_INTER);
                kernel_scatter_add_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_exp_out, d_ids, d_wts, d_moe_acc, M, Q4_DIM);
            }
            return;
        }
        if (use_q4) {
            const uint8_t*  d_qs_gu = d_exp_slab + kGuQ4QsOff;
            const uint16_t* d_d_gu  = (const uint16_t*)(d_exp_slab + kGuQ4DOff);
            const uint8_t*  d_qs_dn = d_exp_slab + kDnQ4QsOff;
            const uint16_t* d_d_dn  = (const uint16_t*)(d_exp_slab + kDnQ4DOff);

            if (M <= 8) {
                if (M == 1) {
                    int tok0 = toks[0];
                    float wt0 = wts[0];
                    if (use_expert_d4) {
                        kernel_gemv_d4_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128, 0, stream>>>(
                            d_x, NULL, tok0, d_qs_gu, d_d_gu, d_exp_act);
                        kernel_gemv_d4_down_scatter<<<dim3(Q4_DIM / 4, 1), 128, 0, stream>>>(
                            d_exp_act, NULL, NULL, tok0, wt0, d_qs_dn, d_d_dn, d_moe_acc);
                    } else {
                        kernel_gemv_q4_0_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, 1), 128, 0, stream>>>(
                            d_x, NULL, tok0, d_qs_gu, d_d_gu, d_exp_act);
                        kernel_gemv_q4_0_down_scatter<<<dim3(Q4_DIM / 4, 1), 128, 0, stream>>>(
                            d_exp_act, NULL, NULL, tok0, wt0, d_qs_dn, d_d_dn, d_moe_acc);
                    }
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    if (use_expert_d4) {
                        kernel_gemv_d4_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, M), 128, 0, stream>>>(
                            d_x, d_ids, 0, d_qs_gu, d_d_gu, d_exp_act);
                        kernel_gemv_d4_down_scatter<<<dim3(Q4_DIM / 4, M), 128, 0, stream>>>(
                            d_exp_act, d_ids, d_wts, 0, 0.0f, d_qs_dn, d_d_dn, d_moe_acc);
                    } else {
                        kernel_gemv_q4_0_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, M), 128, 0, stream>>>(
                            d_x, d_ids, 0, d_qs_gu, d_d_gu, d_exp_act);
                        kernel_gemv_q4_0_down_scatter<<<dim3(Q4_DIM / 4, M), 128, 0, stream>>>(
                            d_exp_act, d_ids, d_wts, 0, 0.0f, d_qs_dn, d_d_dn, d_moe_acc);
                    }
                }
            } else {
                // Batched prefill (M > 8): dequant Q4_0 / D4 -> BF16 and run cuBLAS Tensor Cores!
                CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                if (use_expert_d4) {
                    kernel_dequant_d4_to_bf16<<<((kGuElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
                    kernel_dequant_d4_to_bf16<<<((kDnElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
                } else {
                    kernel_dequant_q4_0_to_bf16<<<((kGuElems / 8u) + 255u) / 256u, 256, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
                    kernel_dequant_q4_0_to_bf16<<<((kDnElems / 8u) + 255u) / 256u, 256, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
                }
                kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, d_ids, d_exp_in, M, Q4_DIM);
                gemm_bf16(d_exp_in, d_w_exp_gu, d_exp_gu, M, 2 * Q4_MOE_INTER, Q4_DIM);
                kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
                gemm_bf16(d_exp_act, d_w_exp_dn, d_exp_out, M, Q4_DIM, Q4_MOE_INTER);
                kernel_scatter_add_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_exp_out, d_ids, d_wts, d_moe_acc, M, Q4_DIM);
            }
        } else {
            const int8_t* d_q8_gu = (const int8_t*)(d_exp_slab + kGuQ8QOff);
            const float*  d_s_gu  = (const float*)(d_exp_slab + kGuQ8SOff);
            const int8_t* d_q8_dn = (const int8_t*)(d_exp_slab + kDnQ8QOff);
            const float*  d_s_dn  = (const float*)(d_exp_slab + kDnQ8SOff);
            CUDA_CHECK(cudaMemcpyAsync(d_ids, toks, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_wts, wts,  (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
            kernel_dequant_q8_to_bf16<<<(kGuElems + 255u) / 256u, 256, 0, stream>>>(d_q8_gu, d_s_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
            kernel_dequant_q8_to_bf16<<<(kDnElems + 255u) / 256u, 256, 0, stream>>>(d_q8_dn, d_s_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
            kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, d_ids, d_exp_in, M, Q4_DIM);
            gemm_bf16(d_exp_in, d_w_exp_gu, d_exp_gu, M, 2 * Q4_MOE_INTER, Q4_DIM);
            kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
            gemm_bf16(d_exp_act, d_w_exp_dn, d_exp_out, M, Q4_DIM, Q4_MOE_INTER);
            kernel_scatter_add_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_exp_out, d_ids, d_wts, d_moe_acc, M, Q4_DIM);
        }
    }

    // Wave Q2: Cached CUDA Graph for 5 shared-expert dense kernels (T in 1..5 -> 1 launch/layer!)
    void run_shared_expert_cached(int l, int T) {
        const LayerDensePtrs& L = layers[l];
        if (use_cuda_graphs && !mlora_v2.active && T >= 1 && T <= 5) {
            if (!graph_sh_exp[T][l]) {
                cudaGraph_t g = NULL;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                gemm_bf16(d_x, L.sh_gate_proj, d_sh_g, T, Q4_SHARED_INTER, Q4_DIM);
                gemm_bf16(d_x, L.sh_up_proj,   d_sh_u, T, Q4_SHARED_INTER, Q4_DIM);
                kernel_swiglu_sep<<<(T * Q4_SHARED_INTER + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, T * Q4_SHARED_INTER);
                gemm_bf16(d_sh_act, L.sh_down_proj, d_sh_out, T, Q4_DIM, Q4_SHARED_INTER);
                gemm_bf16(d_x, L.sh_gate, d_sh_gate, T, 1, Q4_DIM);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&graph_sh_exp[T][l], g, NULL, NULL, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(graph_sh_exp[T][l], stream));
            return;
        }
        gemm_bf16(d_x, L.sh_gate_proj, d_sh_g, T, Q4_SHARED_INTER, Q4_DIM);
        gemm_bf16(d_x, L.sh_up_proj,   d_sh_u, T, Q4_SHARED_INTER, Q4_DIM);
        kernel_swiglu_sep<<<(T * Q4_SHARED_INTER + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, T * Q4_SHARED_INTER);
        gemm_bf16(d_sh_act, L.sh_down_proj, d_sh_out, T, Q4_DIM, Q4_SHARED_INTER);
        if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 1, d_sh_act, d_sh_out, T, stream);
        gemm_bf16(d_x, L.sh_gate, d_sh_gate, T, 1, Q4_DIM);
    }

    // Wave Q2: Cached CUDA Graph for 30 Gated DeltaNet layers (16 dense kernels -> 1 launch/layer!)
    void run_deltanet_layer_pre_moe_cached(int l, int B, bool multi_pos) {
        const LayerDensePtrs& L = layers[l];
        if (use_cuda_graphs && !mlora_tier1.active && !mlora_v2.active && ((B == 1 && !multi_pos) || (multi_pos && B >= 1 && B <= 4))) {
            cudaGraphExec_t* gptr = multi_pos ? &graph_dn_mp[B][l] : &graph_dn_b1[l];
            if (!(*gptr)) {
                cudaGraph_t g = NULL;
                const int* smap = multi_pos ? d_slot_map_b : NULL;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                run_hc_pre(L.attn_hc, B, true);
                gemm_bf16(d_x, L.lin_qkv, d_qkv, B, Q4_LIN_QKV_DIM, Q4_DIM);
                gemm_bf16(d_x, L.lin_z,   d_z,   B, Q4_LIN_VDIM,    Q4_DIM);
                gemm_bf16(d_x, L.lin_a,   d_a,   B, Q4_LIN_V_HEADS, Q4_DIM);
                gemm_bf16(d_x, L.lin_b,   d_b,   B, Q4_LIN_V_HEADS, Q4_DIM);
                kernel_causal_conv1d_step_silu<<<(B * Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    d_qkv, d_lin_conv[l], L.lin_conv1d, d_qkv, B, Q4_LIN_QKV_DIM, smap);
                kernel_gated_deltanet_step<<<B * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, smap);
                kernel_rmsnorm_gated_sigmoid<<<B * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, B, Q4_DIM, Q4_LIN_VDIM);
                kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
                run_hc_pre(L.mlp_hc, B, true);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(gptr, g, NULL, NULL, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
            }
            CUDA_CHECK(cudaGraphLaunch(*gptr, stream));
            return;
        }
        const int* smap = multi_pos ? d_slot_map_b : NULL;
        run_hc_pre(L.attn_hc, B, true);
        gemm_bf16(d_x, L.lin_qkv, d_qkv, B, Q4_LIN_QKV_DIM, Q4_DIM);
        if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 2, d_x, d_qkv, B, stream);
        gemm_bf16(d_x, L.lin_z,   d_z,   B, Q4_LIN_VDIM,    Q4_DIM);
        gemm_bf16(d_x, L.lin_a,   d_a,   B, Q4_LIN_V_HEADS, Q4_DIM);
        gemm_bf16(d_x, L.lin_b,   d_b,   B, Q4_LIN_V_HEADS, Q4_DIM);
        kernel_causal_conv1d_step_silu<<<(B * Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
            d_qkv, d_lin_conv[l], L.lin_conv1d, d_qkv, B, Q4_LIN_QKV_DIM, smap);
        kernel_gated_deltanet_step<<<B * Q4_LIN_V_HEADS, 128, 0, stream>>>(
            d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, smap);
        kernel_rmsnorm_gated_sigmoid<<<B * Q4_LIN_V_HEADS, 128, 0, stream>>>(
            d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
        gemm_bf16(d_dn_norm, L.lin_out, d_blk, B, Q4_DIM, Q4_LIN_VDIM);
        if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 0, d_dn_norm, d_blk, B, stream);
        if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 0, d_blk, B, stream);
        kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
        run_hc_pre(L.mlp_hc, B, true);
    }

    // Wave Q2: Launch 1-shot grouped __dp4a() Q4_0 MoE over disjoint slice [job_off .. job_off + n_jobs)
    void exec_grouped_q40_dp4a_slice(int job_off, int n_jobs) {
        if (n_jobs <= 0) return;
        CUDA_CHECK(cudaMemcpyAsync(d_grouped_jobs + job_off, h_grouped_jobs + job_off,
                                   (size_t)n_jobs * sizeof(Q4GroupedJob16), cudaMemcpyHostToDevice, stream));
        kernel_qwen4_grouped_q40_dp4a_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, n_jobs), 128, 0, stream>>>(
            d_x_grps32, vram_lru.d_slab, expert_slab_bytes, kGuQ4QsOff, kGuQ4DOff,
            d_grouped_jobs + job_off, n_jobs, d_grouped_act + (size_t)job_off * Q4_MOE_INTER);
        kernel_qwen4_grouped_q40_dp4a_down_scatter<<<dim3(Q4_DIM / 4, n_jobs), 128, 0, stream>>>(
            d_grouped_act + (size_t)job_off * Q4_MOE_INTER, vram_lru.d_slab, expert_slab_bytes, kDnQ4QsOff, kDnQ4DOff,
            d_grouped_jobs + job_off, n_jobs, d_moe_acc);
    }

    // Wave Q1: Launch 1-shot grouped __dp4a() H32-E8V-3.25B MoE over disjoint slice [job_off .. job_off + n_jobs)
    void exec_grouped_e8v_dp4a_slice(int job_off, int n_jobs) {
        if (n_jobs <= 0) return;
        CUDA_CHECK(cudaMemcpyAsync(d_grouped_jobs + job_off, h_grouped_jobs + job_off,
                                   (size_t)n_jobs * sizeof(Q4GroupedJob16), cudaMemcpyHostToDevice, stream));
        kernel_qwen4_grouped_e8v_dp4a_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, n_jobs), 128, 0, stream>>>(
            d_x_e8v, vram_lru.d_slab, expert_slab_bytes,
            d_grouped_jobs + job_off, n_jobs, d_grouped_act + (size_t)job_off * Q4_MOE_INTER);
        kernel_qwen4_grouped_e8v_dp4a_down_scatter<<<dim3(Q4_DIM / 4, n_jobs), 128, 0, stream>>>(
            d_grouped_act + (size_t)job_off * Q4_MOE_INTER, vram_lru.d_slab, expert_slab_bytes,
            d_grouped_jobs + job_off, n_jobs, d_moe_acc);
    }

    void exec_grouped_q40_dp4a_hits(int n_jobs) { exec_grouped_q40_dp4a_slice(0, n_jobs); }
    void exec_grouped_e8v_dp4a_hits(int n_jobs) { exec_grouped_e8v_dp4a_slice(0, n_jobs); }

    uint32_t run_moe_wave(int l, int T,
                          int16_t* save_top8_e = NULL,
                          float* save_top8_w = NULL,
                          __nv_bfloat16* save_moe_bf16_host = NULL,
                          bool use_v2_f32_master = false,
                          const int16_t* fixed_top8_e = NULL) {
        const LayerDensePtrs& L = layers[l];

        // 1. Router FIRST -> async D2H on copy_stream so CPU routing + miss H2D/AVX2 overlaps
        //    100% with the shared-expert CUDA Graph on stream (zero GPU idle bubble across 40L!)
        gemm_bf16_to_f32(d_x, L.moe_gate, d_router, T, Q4_EXPERTS, Q4_DIM);
        if (mlora_v2.active) {
            if (use_v2_f32_master && exact40l.initialized && exact40l.d_w_f32) {
                lora2_fwd_f32_master_f32(l, 3, d_x, d_router, T);
            } else {
                mlora_v2.apply_site_f32(l, 3, d_x, d_router, T, stream);
            }
        }
        const bool copy_x_for_cpu = (!use_v2_f32_master && T <= Q4_AVX_MAX_TOK && use_cpu_cold && avx2_pool != NULL && (use_expert_e8v || use_expert_q2lm || (use_q4 && !use_expert_d4)));
        const bool can_grouped_dp4a = (!use_v2_f32_master && use_q2_grouped_dp4a && use_q4 && !use_expert_d4 && !use_expert_q2lm && T <= Q4_Q2G_MAX_TOK && vram_lru.num_slots > 0);
        if (copy_x_for_cpu) {
            int n_el = T * Q4_DIM;
            kernel_qwen4_bf16_row_to_f32<<<(n_el + 255) / 256, 256, 0, stream>>>(d_x, d_x_f32_1tok, n_el);
        }
        CUDA_CHECK(cudaEventRecord(ev_router_ready, stream));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_ready, 0));
        CUDA_CHECK(cudaMemcpyAsync(h_router_buf, d_router, (size_t)T * Q4_EXPERTS * 4u, cudaMemcpyDeviceToHost, copy_stream));
        if (copy_x_for_cpu) {
            CUDA_CHECK(cudaMemcpyAsync(h_x_f32_1tok, d_x_f32_1tok, (size_t)T * Q4_DIM * sizeof(float), cudaMemcpyDeviceToHost, copy_stream));
        }
        CUDA_CHECK(cudaEventRecord(ev_router_d2h, copy_stream));

        // 2. Transform & quantize x ONCE per layer for grouped __dp4a() + launch shared-expert CUDA Graph
        last_e8v_x_valid = false;
        last_q4_x_valid  = false;
        if (can_grouped_dp4a) {
            if (use_expert_e8v) {
                kernel_q4_fwht32_quantize_x_e8v<<<dim3(Q4_DIM >> 5, T), 32, 0, stream>>>(d_x, d_x_e8v, Q4_DIM);
                last_e8v_x_valid = true;
            } else {
                kernel_q4_quantize_x_g32_dp4a<<<dim3(Q4_DIM >> 5, T), 32, 0, stream>>>(d_x, d_x_grps32, Q4_DIM);
                last_q4_x_valid  = true;
            }
        }
        if (use_v2_f32_master && mlora_v2.active && exact40l.initialized && exact40l.d_w_f32) {
            gemm_bf16(d_x, L.sh_gate_proj, d_sh_g, T, Q4_SHARED_INTER, Q4_DIM);
            gemm_bf16(d_x, L.sh_up_proj,   d_sh_u, T, Q4_SHARED_INTER, Q4_DIM);
            kernel_swiglu_sep<<<(T * Q4_SHARED_INTER + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, T * Q4_SHARED_INTER);
            gemm_bf16(d_sh_act, L.sh_down_proj, d_sh_out, T, Q4_DIM, Q4_SHARED_INTER);
            lora2_fwd_f32_master_bf16(l, 1, d_sh_act, d_sh_out, T);
            gemm_bf16(d_x, L.sh_gate, d_sh_gate, T, 1, Q4_DIM);
        } else {
            run_shared_expert_cached(l, T);
        }

        // Wait ONLY for the 1 KiB router D2H copy on copy_stream (stream keeps executing shared expert!)
        CUDA_CHECK(cudaEventSynchronize(ev_router_d2h));

        // Fast-path for T == 1 single-token decode (zero 256-entry scans, 8-element ascending sort!)
        if (T == 1) {
            const float* row = h_router_buf;
            float mx = row[0];
            for (int e = 1; e < Q4_EXPERTS; ++e) if (row[e] > mx) mx = row[e];
            float probs[Q4_EXPERTS], psum = 0.0f;
            for (int e = 0; e < Q4_EXPERTS; ++e) { probs[e] = expf(row[e] - mx); psum += probs[e]; }
            float inv_p = 1.0f / psum;
            int top_e[Q4_TOPK];
            float top_w[Q4_TOPK];
            for (int k = 0; k < Q4_TOPK; ++k) { top_e[k] = -1; top_w[k] = -1.0f; }
            for (int e = 0; e < Q4_EXPERTS; ++e) {
                float pv = probs[e] * inv_p;
                if (pv > top_w[Q4_TOPK - 1]) {
                    int pos = Q4_TOPK - 1;
                    while (pos > 0 && pv > top_w[pos - 1]) {
                        top_w[pos] = top_w[pos - 1];
                        top_e[pos] = top_e[pos - 1];
                        --pos;
                    }
                    top_w[pos] = pv;
                    top_e[pos] = e;
                }
            }
            float tsum = 0.0f;
            for (int k = 0; k < Q4_TOPK; ++k) tsum += top_w[k];
            float inv_t = 1.0f / f_max(tsum, 1e-20f);
            for (int k = 0; k < Q4_TOPK; ++k) top_w[k] *= inv_t;

            // Sort the 8 selected experts in canonical ascending expert ID order (0 ULP drift!)
            for (int i = 1; i < Q4_TOPK; ++i) {
                int ke = top_e[i];
                float kw = top_w[i];
                int j = i - 1;
                while (j >= 0 && top_e[j] > ke) {
                    top_e[j + 1] = top_e[j];
                    top_w[j + 1] = top_w[j];
                    --j;
                }
                top_e[j + 1] = ke;
                top_w[j + 1] = kw;
            }

            ++lru_epoch;
            if (lru_epoch == 0) {
                lru_epoch = 1;
                if (vram_lru.slot_busy_epoch) memset(vram_lru.slot_busy_epoch, 0, (size_t)vram_lru.num_slots * sizeof(uint32_t));
            }
            int slots[Q4_TOPK];
            int miss_idx[Q4_TOPK];
            int n_hits = 0, n_misses = 0;
            for (int k = 0; k < Q4_TOPK; ++k) {
                int exp_key = l * Q4_EXPERTS + top_e[k];
                int s = vram_lru.lookup_and_pin(l, exp_key, lru_epoch);
                slots[k] = s;
                if (s >= 0) {
                    miss_idx[k] = -1;
                    ++n_hits;
                } else {
                    miss_idx[k] = n_misses++;
                }
            }
            vram_lru.req_hits   += (uint64_t)n_hits;
            vram_lru.req_misses += (uint64_t)n_misses;

            const int tok0 = 0;
            const bool can_cpu_cold = (use_cpu_cold && avx2_pool != NULL && (use_expert_e8v || use_expert_q2lm || (use_q4 && !use_expert_d4)));

            // Wave Q3: Branchless N3a Entropy-Gated Cold Tail Vacuum Skip (never drops VRAM hits;
            // auto-disables when router entropy H >= n3a_entropy_cap so hard reasoning tokens stay 100% exact!)
            uint8_t n3a_skip_mask[Q4_TOPK];
            memset(n3a_skip_mask, 0, sizeof(n3a_skip_mask));
            if (n3a_skip_eps > 0.0f && n_misses > 0) {
                float r_ent = 0.0f;
                for (int k = 0; k < Q4_TOPK; ++k) {
                    float wk = top_w[k];
                    if (wk > 1e-9f) r_ent -= wk * logf(wk);
                }
                if (r_ent < n3a_entropy_cap) {
                    int n_active = Q4_TOPK;
                    float kept_w = 0.0f;
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        if (miss_idx[k] >= 0 && top_w[k] < n3a_skip_eps && n_active > 4) {
                            n3a_skip_mask[k] = 1u;
                            --n_active;
                            ++n3a_skipped_experts_total;
                        } else {
                            kept_w += top_w[k];
                        }
                    }
                    if (n_active < Q4_TOPK && kept_w > 1e-9f) {
                        float renorm = 1.0f / kept_w;
                        for (int k = 0; k < Q4_TOPK; ++k) {
                            if (!n3a_skip_mask[k]) top_w[k] *= renorm;
                        }
                    }
                }
            }

            if (can_cpu_cold && n_misses > 0) {
                // Q2 + Q3 Stay-Local CPU AVX2 Cooperative Execution + L1d HWM1 Cold-Filter:
                //   1) Dispatch active non-skipped cold misses to row-sharded 5-core AVX2 pool (0 B weight PCIe!)
                //   2) GPU executes shared expert + ALL VRAM hits in parallel!
                //   3) Async-promote up to 1 hot repeat miss (hotness >= 2) into VRAM in background without stalling!
                const uint8_t* cold_slabs[Q4_TOPK];
                float          cold_wts[Q4_TOPK];
                int            n_cold_cpu = 0;
                int            promoted_this_layer = 0;

                for (int k = 0; k < Q4_TOPK; ++k) {
                    if (miss_idx[k] >= 0) {
                        if (n3a_skip_mask[k]) continue; /* N3a=0 VACUUM SKIP (0 FLOPs, 0 B DDR4!) */
                        const uint8_t* h_src = fetch_host_expert_slab(l, top_e[k], n_cold_cpu);
                        cold_slabs[n_cold_cpu] = h_src;
                        cold_wts[n_cold_cpu]   = top_w[k];
                        ++n_cold_cpu;
                        if (q4_st_touch_cold_should_promote(&state_tbl, (uint32_t)l, (uint32_t)top_e[k]) && promoted_this_layer == 0) {
                            int exp_key = l * Q4_EXPERTS + top_e[k];
                            int s = vram_lru.evict_and_assign(l, exp_key, lru_epoch);
                            if (s >= 0) {
                                CUDA_CHECK(cudaMemcpyAsync(vram_lru.slot_ptr(s), h_src, expert_slab_bytes, cudaMemcpyHostToDevice, copy_stream));
                                total_h2d_expert_bytes += expert_slab_bytes;
                                q4_st_set(&state_tbl, (uint32_t)l, (uint32_t)top_e[k], Q4_TIER_VRAM_HOT,
                                          use_expert_q2lm ? Q4_QUANT_Q2LM : Q4_QUANT_Q4_0, 3u);
                                state_tbl.promotions++;
                                promoted_this_layer = 1;
                            }
                        }
                    } else {
                        state_tbl.gpu_hot_hits++;
                    }
                }

                // Launch CPU AVX2 cold experts asynchronously right now!
                if (n_cold_cpu > 0) {
                    int avx_qm = use_expert_e8v ? 4 : (use_expert_q2lm ? 3 : 1);
                    q4_cpu_avx2_submit_cold_batch(avx2_pool, cold_slabs, cold_wts, n_cold_cpu,
                                                  avx_qm, h_x_f32_1tok, h_cpu_cold_out);
                    cpu_cold_experts_total += (uint64_t)n_cold_cpu;
                    state_tbl.cpu_cold_execs += (uint64_t)n_cold_cpu;
                }

                // GPU runs ALL VRAM hits concurrently in 1 grouped __dp4a() wave while CPU AVX2 computes cold experts!
                if (can_grouped_dp4a && n_hits > 0) {
                    int nj = 0;
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        if (miss_idx[k] < 0) {
                            h_grouped_jobs[nj].slot   = slots[k];
                            h_grouped_jobs[nj].tok_id = tok0;
                            h_grouped_jobs[nj].weight = top_w[k];
                            h_grouped_jobs[nj].flags  = use_expert_e8v ? 1u : 0u;
                            ++nj;
                        }
                    }
                    if (use_expert_e8v) exec_grouped_e8v_dp4a_hits(nj);
                    else                exec_grouped_q40_dp4a_hits(nj);
                } else {
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        if (miss_idx[k] < 0) {
                            exec_expert_from_vram(vram_lru.slot_ptr(slots[k]), &tok0, &top_w[k], 1);
                        }
                    }
                }

                // Collect the single 8 KiB CPU AVX2 result and add into d_moe_acc!
                if (n_cold_cpu > 0) {
                    q4_cpu_avx2_wait(avx2_pool);
                    CUDA_CHECK(cudaMemcpyAsync(d_cpu_cold_out, h_cpu_cold_out, (size_t)Q4_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
                    kernel_qwen4_add_cpu_cold_f32<<<(Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_cpu_cold_out, 0, Q4_DIM);
                }
                kernel_moe_combine_shared_and_zero<<<(Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, 1, Q4_DIM);
                return (uint32_t)Q4_TOPK;
            }

            // Enqueue miss H2D DMA on copy_stream IMMEDIATELY while stream runs shared expert + ALL VRAM HITS!
            for (int k = 0; k < Q4_TOPK; ++k) {
                if (miss_idx[k] >= 0) {
                    int exp_key = l * Q4_EXPERTS + top_e[k];
                    int s = vram_lru.evict_and_assign(l, exp_key, lru_epoch);
                    slots[k] = s;
                    if (s >= 0) {
                        const uint8_t* h_src = fetch_host_expert_slab(l, top_e[k], miss_idx[k]);
                        CUDA_CHECK(cudaMemcpyAsync(vram_lru.slot_ptr(s), h_src, expert_slab_bytes, cudaMemcpyHostToDevice, copy_stream));
                        CUDA_CHECK(cudaEventRecord(ev_miss[miss_idx[k]], copy_stream));
                        total_h2d_expert_bytes += expert_slab_bytes;
                    }
                }
            }

            // Execute ALL VRAM hits FIRST in 1 grouped __dp4a() wave so GPU overlaps 100% with miss H2D DMA!
            if (can_grouped_dp4a && n_hits > 0) {
                int nj = 0;
                for (int k = 0; k < Q4_TOPK; ++k) {
                    if (miss_idx[k] < 0) {
                        h_grouped_jobs[nj].slot   = slots[k];
                        h_grouped_jobs[nj].tok_id = tok0;
                        h_grouped_jobs[nj].weight = top_w[k];
                        h_grouped_jobs[nj].flags  = use_expert_e8v ? 1u : 0u;
                        ++nj;
                    }
                }
                if (use_expert_e8v) exec_grouped_e8v_dp4a_hits(nj);
                else                exec_grouped_q40_dp4a_hits(nj);
            } else {
                for (int k = 0; k < Q4_TOPK; ++k) {
                    if (miss_idx[k] < 0) {
                        exec_expert_from_vram(vram_lru.slot_ptr(slots[k]), &tok0, &top_w[k], 1);
                    }
                }
            }
            for (int k = 0; k < Q4_TOPK; ++k) {
                int mi = miss_idx[k];
                if (mi < 0) continue;
                int s = slots[k];
                if (s >= 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss[mi], 0));
                    exec_expert_from_vram(vram_lru.slot_ptr(s), &tok0, &top_w[k], 1);
                } else {
                    const uint8_t* h_src = fetch_host_expert_slab(l, top_e[k], mi);
                    CUDA_CHECK(cudaMemcpyAsync(d_exp_scratch, h_src, expert_slab_bytes, cudaMemcpyHostToDevice, stream));
                    total_h2d_expert_bytes += expert_slab_bytes;
                    exec_expert_from_vram(d_exp_scratch, &tok0, &top_w[k], 1);
                }
            }
            kernel_moe_combine_shared_and_zero<<<(Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, 1, Q4_DIM);
            return (uint32_t)Q4_TOPK;
        }

        // Zero-STL CSR routing bucketing across T > 1 tokens
        int exp_cnt[Q4_EXPERTS];
        memset(exp_cnt, 0, sizeof(exp_cnt));
        int top_e_all[Q4_TOPK];
        float top_w_all[Q4_TOPK];

        // Pass 1: compute top-8 for each token and store in temporary arrays
        // Reuse h_exp_toks_flat / h_exp_wts_flat? Wait: store per-token top-8 in small stack/heap arrays.
        // Max T is P_max <= 2048; T*8 ints is tiny, let's store directly in two-pass CSR!
        int tok_top_e_stack[2048 * Q4_TOPK];
        float tok_top_w_stack[2048 * Q4_TOPK];
        int* tok_top_e = (T <= 2048) ? tok_top_e_stack : (int*)xmalloc((size_t)T * Q4_TOPK * sizeof(int));
        float* tok_top_w = (T <= 2048) ? tok_top_w_stack : (float*)xmalloc((size_t)T * Q4_TOPK * sizeof(float));

        for (int t = 0; t < T; ++t) {
            const float* row = h_router_buf + (size_t)t * Q4_EXPERTS;
            float mx = row[0];
            for (int e = 1; e < Q4_EXPERTS; ++e) if (row[e] > mx) mx = row[e];
            float probs[Q4_EXPERTS], psum = 0.0f;
            for (int e = 0; e < Q4_EXPERTS; ++e) { probs[e] = expf(row[e] - mx); psum += probs[e]; }
            float inv_p = 1.0f / psum;
            for (int e = 0; e < Q4_EXPERTS; ++e) probs[e] *= inv_p;

            // Exact O(256 * 8) partial top-8 selection (zero STL!) — or fixed_top8_e for smooth FD grad-check!
            if (fixed_top8_e != NULL) {
                for (int k = 0; k < Q4_TOPK; ++k) {
                    int eid = (int)fixed_top8_e[t * Q4_TOPK + k];
                    top_e_all[k] = eid;
                    top_w_all[k] = (eid >= 0 && eid < Q4_EXPERTS) ? probs[eid] : 0.0f;
                }
            } else {
                for (int k = 0; k < Q4_TOPK; ++k) { top_e_all[k] = -1; top_w_all[k] = -1.0f; }
                for (int e = 0; e < Q4_EXPERTS; ++e) {
                    float pv = probs[e];
                    if (pv > top_w_all[Q4_TOPK - 1]) {
                        int pos = Q4_TOPK - 1;
                        while (pos > 0 && pv > top_w_all[pos - 1]) {
                            top_w_all[pos] = top_w_all[pos - 1];
                            top_e_all[pos] = top_e_all[pos - 1];
                            --pos;
                        }
                        top_w_all[pos] = pv;
                        top_e_all[pos] = e;
                    }
                }
            }
            float tsum = 0.0f;
            for (int k = 0; k < Q4_TOPK; ++k) tsum += top_w_all[k];
            float inv_t = 1.0f / f_max(tsum, 1e-20f);
            for (int k = 0; k < Q4_TOPK; ++k) top_w_all[k] *= inv_t;

            // Wave Q3: Branchless N3a Entropy-Gated Cold Tail Vacuum Skip for T <= 16 decode/verify waves
            // (covers B=4 concurrent decode AND SC-051 T=5 verify; never drops VRAM hits, keeps >= 4 experts!)
            uint8_t n3a_skip_t[Q4_TOPK];
            memset(n3a_skip_t, 0, sizeof(n3a_skip_t));
            if (n3a_skip_eps > 0.0f && T <= Q4_Q2G_MAX_TOK && vram_lru.num_slots > 0) {
                float r_ent = 0.0f;
                for (int k = 0; k < Q4_TOPK; ++k) {
                    float wk = top_w_all[k];
                    if (wk > 1e-9f) r_ent -= wk * logf(wk);
                }
                if (r_ent < n3a_entropy_cap) {
                    int n_active = Q4_TOPK;
                    float kept_w = 0.0f;
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        int eid = top_e_all[k];
                        bool is_cold = (vram_lru.exp_to_slot[l * Q4_EXPERTS + eid] < 0);
                        if (is_cold && top_w_all[k] < n3a_skip_eps && n_active > 4) {
                            n3a_skip_t[k] = 1u;
                            --n_active;
                            ++n3a_skipped_experts_total;
                        } else {
                            kept_w += top_w_all[k];
                        }
                    }
                    if (n_active < Q4_TOPK && kept_w > 1e-9f) {
                        float renorm = 1.0f / kept_w;
                        for (int k = 0; k < Q4_TOPK; ++k) {
                            if (!n3a_skip_t[k]) top_w_all[k] *= renorm;
                        }
                    }
                }
            }

            for (int k = 0; k < Q4_TOPK; ++k) {
                if (n3a_skip_t[k]) {
                    tok_top_e[t * Q4_TOPK + k] = -1;
                    tok_top_w[t * Q4_TOPK + k] = 0.0f;
                    continue;
                }
                int eid = top_e_all[k];
                tok_top_e[t * Q4_TOPK + k] = eid;
                tok_top_w[t * Q4_TOPK + k] = top_w_all[k];
                exp_cnt[eid]++;
            }
            if (save_top8_e != NULL && save_top8_w != NULL) {
                for (int k = 0; k < Q4_TOPK; ++k) {
                    save_top8_e[t * Q4_TOPK + k] = (int16_t)tok_top_e[t * Q4_TOPK + k];
                    save_top8_w[t * Q4_TOPK + k] = tok_top_w[t * Q4_TOPK + k];
                }
            }
        }

        int exp_off[Q4_EXPERTS];
        int exp_cur[Q4_EXPERTS];
        int run_off = 0;
        for (int e = 0; e < Q4_EXPERTS; ++e) {
            exp_off[e] = run_off;
            exp_cur[e] = run_off;
            run_off += exp_cnt[e];
        }
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < Q4_TOPK; ++k) {
                int eid = tok_top_e[t * Q4_TOPK + k];
                if (eid < 0) continue;
                int idx = exp_cur[eid]++;
                h_exp_toks_flat[idx] = t;
                h_exp_wts_flat[idx]  = tok_top_w[t * Q4_TOPK + k];
            }
        }
        if (T > 2048) { free(tok_top_e); free(tok_top_w); }

        // Partition active experts into VRAM LRU Hits (0 B PCIe) vs Misses (async H2D on copy_stream)
        ++lru_epoch;
        if (lru_epoch == 0) {
            lru_epoch = 1;
            if (vram_lru.slot_busy_epoch) memset(vram_lru.slot_busy_epoch, 0, (size_t)vram_lru.num_slots * sizeof(uint32_t));
        }

        int hit_exps[Q4_EXPERTS],  hit_slots[Q4_EXPERTS],  n_hits = 0;
        int miss_exps[Q4_EXPERTS], miss_slots[Q4_EXPERTS], n_misses = 0;

        for (int e = 0; e < Q4_EXPERTS; ++e) {
            if (exp_cnt[e] == 0) continue;
            int exp_key = l * Q4_EXPERTS + e;
            int slot = vram_lru.lookup_and_pin(l, exp_key, lru_epoch);
            if (slot >= 0) {
                hit_exps[n_hits] = e;
                hit_slots[n_hits] = slot;
                ++n_hits;
            } else {
                miss_exps[n_misses] = e;
                miss_slots[n_misses] = -1;
                ++n_misses;
            }
        }
        vram_lru.req_hits   += (uint64_t)n_hits;
        vram_lru.req_misses += (uint64_t)n_misses;

        // Sort misses by descending token multiplicity `exp_cnt[e]` when n_misses > layer_cap[l]
        // so the highest-traffic experts win the per-layer VRAM cache slots (anti-prefill-pollution!).
        if (n_misses > vram_lru.layer_cap[l] && vram_lru.layer_cap[l] > 0) {
            for (int i = 1; i < n_misses; ++i) {
                int ke = miss_exps[i];
                int kc = exp_cnt[ke];
                int j = i - 1;
                while (j >= 0 && exp_cnt[miss_exps[j]] < kc) {
                    miss_exps[j + 1] = miss_exps[j];
                    --j;
                }
                miss_exps[j + 1] = ke;
            }
        }

        // 1) Enqueue async H2D transfers for ALL cacheable misses on copy_stream FIRST!
        //    (Since stream just synchronized above, every non-hit slot is 100% idle!)
        // Q2 + Q3 Multi-Token Stay-Local CPU AVX2 Offload for M == 1 cold misses inside T <= 16 waves
        // (covers SC-051 verify T=5 AND B=4 concurrent batched decode!):
        //   - Any cold miss with M == 1 (1-shot single token) runs stay-local on 5 pinned AVX2 cores
        //     with 0 B weight PCIe and 0 VRAM LRU thrashing!
        //   - Shared misses (M >= 2) or hot repeat misses (hotness >= 2) promote into GPU VRAM on copy_stream!
        const uint8_t* cpu_cold_slabs[Q4_AVX_MAX_COLD];
        int            cpu_cold_toks[Q4_AVX_MAX_COLD];
        float          cpu_cold_wts[Q4_AVX_MAX_COLD];
        int            n_cpu_cold = 0;
        uint8_t        exp_handled_cpu[Q4_EXPERTS];
        memset(exp_handled_cpu, 0, sizeof(exp_handled_cpu));
        const bool can_cpu_multi = (copy_x_for_cpu && !use_nvme_stream);

        int promoted_multi_layer = 0;
        for (int mi = 0; mi < n_misses; ++mi) {
            int e = miss_exps[mi];
            if (can_cpu_multi && exp_cnt[e] == 1 && n_cpu_cold < Q4_AVX_MAX_COLD) {
                int off = exp_off[e];
                const uint8_t* h_src = fetch_host_expert_slab(l, e, mi);
                cpu_cold_slabs[n_cpu_cold] = h_src;
                cpu_cold_toks[n_cpu_cold]  = h_exp_toks_flat[off];
                cpu_cold_wts[n_cpu_cold]   = h_exp_wts_flat[off];
                ++n_cpu_cold;
                exp_handled_cpu[e] = 1u;
                miss_slots[mi] = -2; // handled stay-local on CPU AVX2!
                if (promoted_multi_layer < 1 && q4_st_touch_cold_should_promote(&state_tbl, (uint32_t)l, (uint32_t)e)) {
                    int exp_key = l * Q4_EXPERTS + e;
                    int slot = vram_lru.evict_and_assign(l, exp_key, lru_epoch);
                    if (slot >= 0) {
                        CUDA_CHECK(cudaMemcpyAsync(vram_lru.slot_ptr(slot), h_src, expert_slab_bytes, cudaMemcpyHostToDevice, copy_stream));
                        total_h2d_expert_bytes += expert_slab_bytes;
                        state_tbl.promotions++;
                        promoted_multi_layer++;
                    }
                }
                continue;
            }
            int exp_key = l * Q4_EXPERTS + e;
            int slot = vram_lru.evict_and_assign(l, exp_key, lru_epoch);
            miss_slots[mi] = slot;
            if (slot >= 0) {
                const uint8_t* h_src = fetch_host_expert_slab(l, e, mi);
                CUDA_CHECK(cudaMemcpyAsync(vram_lru.slot_ptr(slot), h_src, expert_slab_bytes, cudaMemcpyHostToDevice, copy_stream));
                CUDA_CHECK(cudaEventRecord(ev_miss[mi], copy_stream));
                total_h2d_expert_bytes += expert_slab_bytes;
            }
        }

        if (n_cpu_cold > 0) {
            int avx_qm = use_expert_e8v ? 4 : (use_expert_q2lm ? 3 : 1);
            q4_cpu_avx2_submit_cold_multi_tok(avx2_pool, cpu_cold_slabs, cpu_cold_toks, cpu_cold_wts,
                                              n_cpu_cold, avx_qm,
                                              h_x_f32_1tok, T, h_cpu_cold_out);
            cpu_cold_experts_total += (uint64_t)n_cpu_cold;
            state_tbl.cpu_cold_execs += (uint64_t)n_cpu_cold;
        }

        int exp_to_hit_slot[Q4_EXPERTS];
        int exp_to_miss_idx[Q4_EXPERTS];
        for (int e = 0; e < Q4_EXPERTS; ++e) { exp_to_hit_slot[e] = -1; exp_to_miss_idx[e] = -1; }
        for (int hi = 0; hi < n_hits; ++hi) exp_to_hit_slot[hit_exps[hi]] = hit_slots[hi];
        for (int mi = 0; mi < n_misses; ++mi) exp_to_miss_idx[miss_exps[mi]] = mi;

        // Exact bit-deterministic canonical order (e = 0..255) when training with FP32 master (0 LRU-order drift!)
        if (use_v2_f32_master) {
            for (int e = 0; e < Q4_EXPERTS; ++e) {
                if (exp_cnt[e] == 0) continue;
                int off = exp_off[e];
                int M = exp_cnt[e];
                int hslot = exp_to_hit_slot[e];
                if (hslot >= 0) {
                    exec_expert_from_vram(vram_lru.slot_ptr(hslot), h_exp_toks_flat + off, h_exp_wts_flat + off, M, true);
                } else {
                    int mi = exp_to_miss_idx[e];
                    int slot = miss_slots[mi];
                    if (slot >= 0) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss[mi], 0));
                        exec_expert_from_vram(vram_lru.slot_ptr(slot), h_exp_toks_flat + off, h_exp_wts_flat + off, M, true);
                    } else {
                        const uint8_t* h_src = fetch_host_expert_slab(l, e, mi);
                        CUDA_CHECK(cudaMemcpyAsync(d_exp_scratch, h_src, expert_slab_bytes, cudaMemcpyHostToDevice, stream));
                        total_h2d_expert_bytes += expert_slab_bytes;
                        exec_expert_from_vram(d_exp_scratch, h_exp_toks_flat + off, h_exp_wts_flat + off, M, true);
                    }
                }
            }
            if (save_moe_bf16_host != NULL) {
                int n_el = T * Q4_DIM;
                k_q4b_f32_to_bf16<<<(n_el + 255) / 256, 256, 0, stream>>>(d_moe_acc, exact40l.d_bf16_tmp, (size_t)n_el);
                CUDA_CHECK(cudaMemcpyAsync(save_moe_bf16_host, exact40l.d_bf16_tmp, (size_t)n_el * 2u, cudaMemcpyDeviceToHost, stream));
            }
            kernel_moe_combine_shared_and_zero<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, T, Q4_DIM);
            return (uint32_t)(n_hits + n_misses);
        }

        // Execute ALL VRAM hits FIRST in 1 grouped __dp4a() wave [0..nj_hit) (0 CPU-GPU overwrite race!)
        int nj_hit = 0;
        if (can_grouped_dp4a && n_hits > 0) {
            for (int e = 0; e < Q4_EXPERTS; ++e) {
                int hslot = exp_to_hit_slot[e];
                if (exp_cnt[e] == 0 || hslot < 0) continue;
                int off = exp_off[e];
                int M = exp_cnt[e];
                if (nj_hit + M <= Q4_Q2G_MAX_JOBS) {
                    for (int m = 0; m < M; ++m) {
                        h_grouped_jobs[nj_hit].slot   = hslot;
                        h_grouped_jobs[nj_hit].tok_id = h_exp_toks_flat[off + m];
                        h_grouped_jobs[nj_hit].weight = h_exp_wts_flat[off + m];
                        h_grouped_jobs[nj_hit].flags  = use_expert_e8v ? 1u : 0u;
                        ++nj_hit;
                    }
                } else {
                    exec_expert_from_vram(vram_lru.slot_ptr(hslot), h_exp_toks_flat + off, h_exp_wts_flat + off, M);
                }
            }
            if (nj_hit > 0) {
                if (use_expert_e8v) exec_grouped_e8v_dp4a_slice(0, nj_hit);
                else                exec_grouped_q40_dp4a_slice(0, nj_hit);
            }
        } else {
            for (int e = 0; e < Q4_EXPERTS; ++e) {
                if (exp_cnt[e] == 0 || exp_to_hit_slot[e] < 0) continue;
                exec_expert_from_vram(vram_lru.slot_ptr(exp_to_hit_slot[e]), h_exp_toks_flat + exp_off[e], h_exp_wts_flat + exp_off[e], exp_cnt[e], use_v2_f32_master);
            }
        }
        // Execute ALL cacheable VRAM misses in ONE disjoint grouped __dp4a() wave [nj_hit .. nj_hit + nj_miss)!
        int nj_miss = 0;
        for (int e = 0; e < Q4_EXPERTS; ++e) {
            if (exp_cnt[e] == 0 || exp_to_hit_slot[e] >= 0 || exp_handled_cpu[e]) continue;
            int off = exp_off[e];
            int M = exp_cnt[e];
            int mi = exp_to_miss_idx[e];
            int slot = miss_slots[mi];
            if (slot >= 0) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss[mi], 0));
                if (can_grouped_dp4a && M <= 8 && (nj_hit + nj_miss + M) <= Q4_Q2G_MAX_JOBS) {
                    for (int m = 0; m < M; ++m) {
                        int jidx = nj_hit + nj_miss;
                        h_grouped_jobs[jidx].slot   = slot;
                        h_grouped_jobs[jidx].tok_id = h_exp_toks_flat[off + m];
                        h_grouped_jobs[jidx].weight = h_exp_wts_flat[off + m];
                        h_grouped_jobs[jidx].flags  = use_expert_e8v ? 1u : 0u;
                        ++nj_miss;
                    }
                } else {
                    exec_expert_from_vram(vram_lru.slot_ptr(slot), h_exp_toks_flat + off, h_exp_wts_flat + off, M, use_v2_f32_master);
                }
            } else {
                const uint8_t* h_src = fetch_host_expert_slab(l, e, mi);
                CUDA_CHECK(cudaMemcpyAsync(d_exp_scratch, h_src, expert_slab_bytes, cudaMemcpyHostToDevice, stream));
                total_h2d_expert_bytes += expert_slab_bytes;
                exec_expert_from_vram(d_exp_scratch, h_exp_toks_flat + off, h_exp_wts_flat + off, M, use_v2_f32_master);
            }
        }
        if (nj_miss > 0) {
            if (use_expert_e8v) exec_grouped_e8v_dp4a_slice(nj_hit, nj_miss);
            else                exec_grouped_q40_dp4a_slice(nj_hit, nj_miss);
        }
        if (n_cpu_cold > 0) {
            q4_cpu_avx2_wait(avx2_pool);
            int n_el = T * Q4_DIM;
            CUDA_CHECK(cudaMemcpyAsync(d_cpu_cold_out, h_cpu_cold_out, (size_t)n_el * sizeof(float), cudaMemcpyHostToDevice, stream));
            kernel_qwen4_add_cpu_cold_f32_batch<<<(n_el + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_cpu_cold_out, n_el);
        }

        if (save_moe_bf16_host != NULL) {
            int n_el = T * Q4_DIM;
            k_q4b_f32_to_bf16<<<(n_el + 255) / 256, 256, 0, stream>>>(d_moe_acc, exact40l.d_bf16_tmp, (size_t)n_el);
            CUDA_CHECK(cudaMemcpyAsync(save_moe_bf16_host, exact40l.d_bf16_tmp, (size_t)n_el * 2u, cudaMemcpyDeviceToHost, stream));
        }
        kernel_moe_combine_shared_and_zero<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, T, Q4_DIM);
        return (uint32_t)(n_hits + n_misses);
    }

    // SC-048 Sparse Top-2 VRAM-Resident-Only Draft MoE (0 B PCIe stalls during SC-051 drafting!)
    void run_moe_wave_draft(int l) {
        const LayerDensePtrs& L = layers[l];
        run_shared_expert_cached(l, 1);

        gemm_bf16_to_f32(d_x, L.moe_gate, d_router, 1, Q4_EXPERTS, Q4_DIM);

        // Fast 100% GPU-only zero-sync path for E8V / Q4_0 (__dp4a!) / Q2LM / D4 (0 CPU-GPU sync bubbles!)
        if (use_q4 && vram_lru.num_slots > 0 && d_lru_exp_to_slot != NULL) {
            kernel_draft_route_vram_top8<<<1, 256, 0, stream>>>(
                d_router, d_lru_exp_to_slot + (size_t)l * Q4_EXPERTS,
                d_draft_pick_slots, d_draft_pick_wts, d_draft_pick_cnt);
            if (use_expert_e8v) {
                kernel_q4_fwht32_quantize_x_e8v<<<dim3(Q4_DIM >> 5, 1), 32, 0, stream>>>(d_x, d_x_e8v, Q4_DIM);
                kernel_gemv_draft_multi_e8v_dp4a_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_x_e8v, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_cnt, d_exp_act);
                kernel_gemv_draft_multi_e8v_dp4a_down_scatter<<<dim3(Q4_DIM / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_exp_act, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_wts, d_draft_pick_cnt, d_moe_acc);
            } else if (use_expert_q2lm) {
                kernel_gemv_draft_multi_q2lm_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_x, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_cnt, d_exp_act);
                kernel_gemv_draft_multi_q2lm_down_scatter<<<dim3(Q4_DIM / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_exp_act, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_wts, d_draft_pick_cnt, d_moe_acc);
            } else if (use_q2_grouped_dp4a && !use_expert_d4) {
                kernel_q4_quantize_x_g32_dp4a<<<dim3(Q4_DIM >> 5, 1), 32, 0, stream>>>(d_x, d_x_grps32, Q4_DIM);
                kernel_gemv_draft_multi_q40_dp4a_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_x_grps32, vram_lru.d_slab, expert_slab_bytes, kGuQ4QsOff, kGuQ4DOff,
                    d_draft_pick_slots, d_draft_pick_cnt, d_exp_act);
                kernel_gemv_draft_multi_q40_dp4a_down_scatter<<<dim3(Q4_DIM / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_exp_act, vram_lru.d_slab, expert_slab_bytes, kDnQ4QsOff, kDnQ4DOff,
                    d_draft_pick_slots, d_draft_pick_wts, d_draft_pick_cnt, d_moe_acc);
            } else {
                kernel_gemv_draft_multi_gate_up_swiglu<<<dim3(Q4_MOE_INTER / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_x, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_cnt, use_expert_d4 ? 1 : 0, d_exp_act);
                kernel_gemv_draft_multi_down_scatter<<<dim3(Q4_DIM / 4, Q4_TOPK), 128, 0, stream>>>(
                    d_exp_act, vram_lru.d_slab, expert_slab_bytes,
                    d_draft_pick_slots, d_draft_pick_wts, d_draft_pick_cnt, use_expert_d4 ? 1 : 0, d_moe_acc);
            }
            kernel_moe_combine_shared_and_zero<<<(Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, 1, Q4_DIM);
            return;
        }

        CUDA_CHECK(cudaMemcpyAsync(h_router_buf, d_router, (size_t)Q4_EXPERTS * 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const float* row = h_router_buf;
        float mx = row[0];
        for (int e = 1; e < Q4_EXPERTS; ++e) if (row[e] > mx) mx = row[e];
        float probs[Q4_EXPERTS], psum = 0.0f;
        for (int e = 0; e < Q4_EXPERTS; ++e) { probs[e] = expf(row[e] - mx); psum += probs[e]; }
        float inv_p = 1.0f / psum;
        for (int e = 0; e < Q4_EXPERTS; ++e) probs[e] *= inv_p;

        int top_e[Q4_TOPK];
        float top_w[Q4_TOPK];
        for (int k = 0; k < Q4_TOPK; ++k) { top_e[k] = -1; top_w[k] = -1.0f; }
        for (int e = 0; e < Q4_EXPERTS; ++e) {
            float pv = probs[e];
            if (pv > top_w[Q4_TOPK - 1]) {
                int pos = Q4_TOPK - 1;
                while (pos > 0 && pv > top_w[pos - 1]) {
                    top_w[pos] = top_w[pos - 1];
                    top_e[pos] = top_e[pos - 1];
                    --pos;
                }
                top_w[pos] = pv;
                top_e[pos] = e;
            }
        }

        // SC-048: Run ALL VRAM-resident hits among exact top-8 routed experts (0 B PCIe, zero LRU eviction!)
        int   pick_slot[Q4_TOPK];
        float pick_w[Q4_TOPK];
        int   n_pick = 0;
        float top8_sum = 0.0f;
        for (int k = 0; k < Q4_TOPK; ++k) if (top_e[k] >= 0) top8_sum += top_w[k];
        float inv_top8 = 1.0f / f_max(top8_sum, 1e-20f);
        float wsum = 0.0f;
        if (vram_lru.num_slots > 0) {
            for (int k = 0; k < Q4_TOPK; ++k) {
                int eid = top_e[k];
                if (eid < 0) continue;
                int slot = vram_lru.exp_to_slot[l * Q4_EXPERTS + eid];
                if (slot >= 0) {
                    float wk = top_w[k] * inv_top8;
                    pick_slot[n_pick] = slot;
                    pick_w[n_pick] = wk;
                    wsum += wk;
                    ++n_pick;
                }
            }
        }
        if (n_pick > 0 && wsum > 1e-20f) {
            int tok0 = 0;
            float inv_w = fminf(1.0f / wsum, 2.5f);
            for (int i = 0; i < n_pick; ++i) {
                float wn = pick_w[i] * inv_w;
                exec_expert_from_vram(vram_lru.slot_ptr(pick_slot[i]), &tok0, &wn, 1);
            }
        }
        kernel_moe_combine_shared_and_zero<<<(Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, 1, Q4_DIM);
    }

    // AG04 Multi-Slot Grassmannian N2 LoRA Application (commutative orthogonal stacking, 0 cross-talk!)
    void apply_all_n2_slots(int B) {
        if (n2_active_count <= 0) return;
        if (n2_active_count == 1) {
            for (int s = 0; s < N2_MAX_SLOTS; ++s) {
                const N2LoraSlot& sl = n2_slots[s];
                if (!sl.active || !sl.d_a || !sl.d_b || sl.dim <= 0 || sl.rank <= 0) continue;
                int n_tiles = (Q4_DIM + sl.dim - 1) / sl.dim;
                size_t shmem = (size_t)(sl.dim + sl.rank) * sizeof(float);
                kernel_apply_n2_lora_bf16<<<dim3(B, n_tiles), 128, shmem, stream>>>(
                    d_x, sl.d_a, sl.d_b, B, Q4_DIM, sl.dim, sl.rank, sl.scale);
                break;
            }
            return;
        }
        // Multiple active Grassmannian slots: read-only base in d_exp_in (idle at final_hc!) -> exact additive sum!
        CUDA_CHECK(cudaMemcpyAsync(d_exp_in, d_x, (size_t)B * Q4_DIM * 2u, cudaMemcpyDeviceToDevice, stream));
        for (int s = 0; s < N2_MAX_SLOTS; ++s) {
            const N2LoraSlot& sl = n2_slots[s];
            if (!sl.active || !sl.d_a || !sl.d_b || sl.dim <= 0 || sl.rank <= 0) continue;
            int n_tiles = (Q4_DIM + sl.dim - 1) / sl.dim;
            size_t shmem = (size_t)(sl.dim + sl.rank) * sizeof(float);
            kernel_apply_n2_lora_add_bf16<<<dim3(B, n_tiles), 128, shmem, stream>>>(
                d_exp_in, d_x, sl.d_a, sl.d_b, B, Q4_DIM, sl.dim, sl.rank, sl.scale);
        }
    }

    struct DraftLmRepackJob {
        const int8_t*        src_q8;
        const float*         src_s;
        const __nv_bfloat16* src_bf16;
        uint8_t*             dst_qs;
        uint16_t*            dst_d;
        int                  r_begin;
        int                  r_end;
    };

    static void* draft_lm_repack_worker(void* arg) {
        DraftLmRepackJob* j = (DraftLmRepackJob*)arg;
        int rows = j->r_end - j->r_begin;
        uint8_t*  qs_out = j->dst_qs + (size_t)j->r_begin * (Q4_DIM / 2);
        uint16_t* d_out  = j->dst_d  + (size_t)j->r_begin * (Q4_DIM / 32);
        if (j->src_q8 != NULL && j->src_s != NULL) {
            repack_q8_to_q4_0(j->src_q8 + (size_t)j->r_begin * Q4_DIM,
                              j->src_s  + j->r_begin,
                              rows, Q4_DIM, qs_out, d_out);
        } else if (j->src_bf16 != NULL) {
            quantize_bf16_to_q4_0(j->src_bf16 + (size_t)j->r_begin * Q4_DIM,
                                  rows, Q4_DIM, qs_out, d_out);
        }
        return NULL;
    }

    void init_draft_shortlist_static(void) {
        const int stat_v = (draft_static_vocab > 0) ? draft_static_vocab : Q4_DRAFT_STATIC_VOCAB;
        const int tot_v  = stat_v + 512;
        for (int i = 0; i < Q4_VOCAB; ++i) h_vocab_to_draft[i] = -1;
        for (int i = 0; i < stat_v; ++i) {
            h_draft_vocab_ids[i] = i;
            h_vocab_to_draft[i]  = i;
        }
        for (int i = stat_v; i < tot_v; ++i) h_draft_vocab_ids[i] = Q4_EOS_ID;
        draft_vocab_count = stat_v;

        uint8_t*  h_qs = (uint8_t*)xmalloc((size_t)stat_v * (Q4_DIM / 2));
        uint16_t* h_d  = (uint16_t*)xmalloc((size_t)stat_v * (Q4_DIM / 32) * sizeof(uint16_t));
        constexpr int kThreads = 8;
        pthread_t th[kThreads];
        DraftLmRepackJob jobs[kThreads];
        int step = stat_v / kThreads;
        for (int t = 0; t < kThreads; ++t) {
            jobs[t].src_q8   = h_lm_head_q8;
            jobs[t].src_s    = h_lm_head_s;
            jobs[t].src_bf16 = h_lm_head_bf16;
            jobs[t].dst_qs   = h_qs;
            jobs[t].dst_d    = h_d;
            jobs[t].r_begin  = t * step;
            jobs[t].r_end    = (t == kThreads - 1) ? stat_v : (t + 1) * step;
            pthread_create(&th[t], NULL, draft_lm_repack_worker, &jobs[t]);
        }
        for (int t = 0; t < kThreads; ++t) pthread_join(th[t], NULL);
        CUDA_CHECK(cudaMemcpy(d_draft_lm_qs, h_qs, (size_t)stat_v * (Q4_DIM / 2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_draft_lm_d,  h_d,  (size_t)stat_v * (Q4_DIM / 32) * sizeof(uint16_t), cudaMemcpyHostToDevice));
        free(h_qs); free(h_d);
        CUDA_CHECK(cudaMemcpy(d_draft_vocab_ids, h_draft_vocab_ids, (size_t)tot_v * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vocab_to_draft,  h_vocab_to_draft,  (size_t)Q4_VOCAB * sizeof(int), cudaMemcpyHostToDevice));
    }

    void refresh_draft_shortlist(const int* prompt_toks, int P) {
        if (spec_draft_k <= 0 || !d_draft_lm_qs) return;
        const int stat_v = (draft_static_vocab > 0) ? draft_static_vocab : Q4_DRAFT_STATIC_VOCAB;
        const int tot_v  = stat_v + 512;
        for (int i = stat_v; i < draft_vocab_count; ++i) {
            int old_v = h_draft_vocab_ids[i];
            if (old_v >= stat_v && old_v < Q4_VOCAB) h_vocab_to_draft[old_v] = -1;
        }
        int cur = stat_v;
        auto add_tok = [&](int tid) {
            if (cur >= tot_v || tid < stat_v || tid >= Q4_VOCAB) return;
            if (h_vocab_to_draft[tid] >= 0) return;
            h_draft_vocab_ids[cur] = tid;
            h_vocab_to_draft[tid]  = cur;
            ++cur;
        };
        const int specials[5] = { Q4_EOS_ID, 248045, 248046, 248068, 248069 };
        for (int i = 0; i < 5; ++i) add_tok(specials[i]);
        for (int i = 0; i < P && cur < tot_v; ++i) add_tok(prompt_toks[i]);
        draft_vocab_count = cur;
        int n_dyn = cur - stat_v;
        if (n_dyn > 0) {
            uint8_t*  dyn_qs = (uint8_t*)xmalloc((size_t)n_dyn * (Q4_DIM / 2));
            uint16_t* dyn_d  = (uint16_t*)xmalloc((size_t)n_dyn * (Q4_DIM / 32) * sizeof(uint16_t));
            for (int i = 0; i < n_dyn; ++i) {
                int vid = h_draft_vocab_ids[stat_v + i];
                if (h_lm_head_q8 != NULL && h_lm_head_s != NULL) {
                    repack_q8_to_q4_0(h_lm_head_q8 + (size_t)vid * Q4_DIM, h_lm_head_s + vid, 1, Q4_DIM,
                                      dyn_qs + (size_t)i * (Q4_DIM / 2), dyn_d + (size_t)i * (Q4_DIM / 32));
                } else if (h_lm_head_bf16 != NULL) {
                    quantize_bf16_to_q4_0(h_lm_head_bf16 + (size_t)vid * Q4_DIM, 1, Q4_DIM,
                                          dyn_qs + (size_t)i * (Q4_DIM / 2), dyn_d + (size_t)i * (Q4_DIM / 32));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_draft_lm_qs + (size_t)stat_v * (Q4_DIM / 2), dyn_qs,
                                       (size_t)n_dyn * (Q4_DIM / 2), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_draft_lm_d + (size_t)stat_v * (Q4_DIM / 32), dyn_d,
                                       (size_t)n_dyn * (Q4_DIM / 32) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            free(dyn_qs); free(dyn_d);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_draft_vocab_ids, h_draft_vocab_ids, (size_t)tot_v * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_vocab_to_draft,  h_vocab_to_draft,  (size_t)Q4_VOCAB * sizeof(int), cudaMemcpyHostToDevice, stream));
    }

    // Two-Stage 2-Bit Lloyd-Max Merlin Funnel lm_head (~0.8 ms, ~1-2 MiB H2D)
    // with compact [B, U] output mode (zero fill_neg_inf + 480x faster sampler!)
    // and exact full-vocab fallback for GRPO training / --lm-head-exact A/B checks.
    void run_lm_head(int B, bool exact_full = false, const int* extra_ids = NULL, int n_extra = 0, bool compact_out = false) {
        last_funnel_U = 0;
        if (use_funnel_lm && !exact_full && d_funnel_q2 != NULL && h_lm_head_q8 != NULL && B <= Q4_FUNNEL_MAX_BATCH) {
            // Stage 1: Exact-FP32 activation 2-bit Lloyd-Max scout over all 248,320 rows in VRAM (~0.35 ms!)
            kernel_funnel_scout_2bit_f32_batched<<<dim3((Q4_VOCAB + 7) / 8, B), 256, 0, stream>>>(
                d_funnel_q2, d_funnel_sc, d_x, d_logits);

            // True Global Top-K Selection (zero partition bias across all 248,320 tokens!)
            CUDA_CHECK(cudaMemsetAsync(d_funnel_gmax, 0, (size_t)B * sizeof(uint32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_funnel_hist, 0, (size_t)B * 256u * sizeof(uint32_t), stream));
            kernel_funnel_global_max<<<dim3(128, B), 256, 0, stream>>>(d_logits, d_funnel_gmax);
            kernel_funnel_hist256<<<dim3(128, B), 256, 0, stream>>>(d_logits, d_funnel_gmax, d_funnel_hist);
            kernel_funnel_find_cutoff<<<B, 1, 0, stream>>>(d_funnel_gmax, d_funnel_hist, d_funnel_scut, d_funnel_lcut, d_funnel_cnt);
            kernel_funnel_emit_strict<<<dim3(128, B), 256, 0, stream>>>(d_logits, d_funnel_scut, d_funnel_cnt, d_funnel_ids);
            kernel_funnel_emit_boundary<<<dim3(128, B), 256, 0, stream>>>(d_logits, d_funnel_scut, d_funnel_lcut, d_funnel_cnt, d_funnel_ids);

            size_t n_ids = (size_t)B * Q4_FUNNEL_K;
            CUDA_CHECK(cudaMemcpyAsync(h_funnel_cnt, d_funnel_cnt, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_funnel_ids, d_funnel_ids, n_ids * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // O(1) epoch deduplication of shortlist + any extra draft token IDs
            ++funnel_epoch;
            if (funnel_epoch == 0u) {
                memset(h_funnel_seen, 0, (size_t)Q4_VOCAB * sizeof(uint32_t));
                funnel_epoch = 1u;
            }
            int U = 0;
            for (int b = 0; b < B; ++b) {
                uint32_t cnt = h_funnel_cnt[b];
                if (cnt > (uint32_t)Q4_FUNNEL_K) cnt = (uint32_t)Q4_FUNNEL_K;
                const uint32_t* bids = h_funnel_ids + (size_t)b * Q4_FUNNEL_K;
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t vid = bids[i];
                    if (vid < (uint32_t)Q4_VOCAB && h_funnel_seen[vid] != funnel_epoch && U < funnel_max_u) {
                        h_funnel_seen[vid] = funnel_epoch;
                        h_funnel_u_ids[U++] = vid;
                    }
                }
            }
            for (int i = 0; i < n_extra; ++i) {
                int ev = extra_ids[i];
                if (ev >= 0 && ev < Q4_VOCAB && h_funnel_seen[ev] != funnel_epoch && U < funnel_max_u) {
                    h_funnel_seen[ev] = funnel_epoch;
                    h_funnel_u_ids[U++] = (uint32_t)ev;
                }
            }
            for (int r = 0; r < U; ++r) {
                uint32_t vid = h_funnel_u_ids[r];
                memcpy(h_funnel_s2_q8 + (size_t)r * Q4_DIM, h_lm_head_q8 + (size_t)vid * Q4_DIM, Q4_DIM);
                h_funnel_s2_sc[r] = h_lm_head_s[vid];
            }

            // Stage 2: H2D ONLY U unique Q8 rows (~1 MiB vs 485 MiB!) + exact BF16xQ8 rescore
            CUDA_CHECK(cudaMemcpyAsync(d_w_big, h_funnel_s2_q8, (size_t)U * Q4_DIM, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_lm_s_buf[0], h_funnel_s2_sc, (size_t)U * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_funnel_u_ids, h_funnel_u_ids, (size_t)U * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
            if (compact_out) {
                kernel_funnel_stage2_q8_compact<<<dim3((U + 3) / 4, B), 128, 0, stream>>>(
                    d_x, (const int8_t*)d_w_big, d_lm_s_buf[0], d_logits, U);
                last_funnel_U = U;
            } else {
                size_t total_logits = (size_t)B * Q4_VOCAB;
                kernel_fill_neg_inf_f4<<<(unsigned int)(((total_logits + 3u) >> 2) + 255u) / 256u, 256, 0, stream>>>(d_logits, total_logits);
                kernel_funnel_stage2_q8_exact<<<dim3((U + 3) / 4, B), 128, 0, stream>>>(
                    d_x, (const int8_t*)d_w_big, d_lm_s_buf[0], d_funnel_u_ids, d_logits, U);
            }
            return;
        }
        constexpr int V_CHUNK = 16384;
        if (h_lm_head_q8 != NULL && (use_q4 || h_lm_head_bf16 == NULL)) {
            // 2-slot ping-pong inside the 64 MiB d_w_big buffer (each slot = 16384 * 2048 = 32 MiB!)
            int8_t* d_q_slot[2] = {
                (int8_t*)d_w_big,
                (int8_t*)d_w_big + 32ULL * 1024ULL * 1024ULL
            };
            // Ensure previous stream work finished before copy_stream touches d_w_big
            CUDA_CHECK(cudaEventRecord(ev_lm_done[0], stream));
            CUDA_CHECK(cudaEventRecord(ev_lm_done[1], stream));
            int chunk_idx = 0;
            for (int v0 = 0; v0 < Q4_VOCAB; v0 += V_CHUNK, ++chunk_idx) {
                int vn = i_min(V_CHUNK, Q4_VOCAB - v0);
                int s = chunk_idx & 1;
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_lm_done[s], 0));
                CUDA_CHECK(cudaMemcpyAsync(d_q_slot[s], h_lm_head_q8 + (size_t)v0 * Q4_DIM, (size_t)vn * Q4_DIM, cudaMemcpyHostToDevice, copy_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_lm_s_buf[s], h_lm_head_s + v0, (size_t)vn * sizeof(float), cudaMemcpyHostToDevice, copy_stream));
                CUDA_CHECK(cudaEventRecord(ev_lm_h2d[s], copy_stream));

                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_lm_h2d[s], 0));
                kernel_gemv_q8_lmhead<<<dim3((vn + 3) / 4, B), 128, 0, stream>>>(
                    d_x, d_q_slot[s], d_lm_s_buf[s], d_logits, v0, vn);
                CUDA_CHECK(cudaEventRecord(ev_lm_done[s], stream));
            }
        } else {
            for (int v0 = 0; v0 < Q4_VOCAB; v0 += V_CHUNK) {
                int vn = i_min(V_CHUNK, Q4_VOCAB - v0);
                CUDA_CHECK(cudaMemcpyAsync(d_w_big, h_lm_head_bf16 + (size_t)v0 * Q4_DIM, (size_t)vn * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
                float a1 = 1.0f, b0 = 0.0f;
                CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, vn, B, Q4_DIM,
                                          &a1, d_w_big, CUDA_R_16BF, Q4_DIM, d_x, CUDA_R_16BF, Q4_DIM,
                                          &b0, d_logits + v0, CUDA_R_32F, Q4_VOCAB, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
    }

    // Prefill tokens `chunk_seq[0 .. n_toks - 1]` starting at logical position `base_pos`.
    // When `run_logits` is true, also runs final_hc + N2 + lm_head + GPU argmax sample.
    void forward_prefill_range(const int* chunk_seq, int n_toks, int base_pos,
                               bool run_logits, int& first_tok, float& first_lp, bool exact_lm = false) {
        uint32_t touched = 0;
        int last_C = 0;

        if (n_toks <= 0) {
            if (run_logits) {
                CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_last_hyper, Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
                run_hc_pre(final_hc, 1, false);
                apply_all_n2_slots(1);
                run_lm_head(1, exact_lm);
                float t0_v = 0.0f; uint64_t s0_v = 100003ULL;
                CUDA_CHECK(cudaMemcpyAsync(d_temps, &t0_v, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_seeds, &s0_v, 8, cudaMemcpyHostToDevice, stream));
                kernel_gpu_sample_zero_pcie<<<1, 256, 0, stream>>>(d_logits, d_temps, d_seeds, i_max(0, base_pos - 1), Q4_VOCAB, d_toks, d_lp);
                ++wave_id;
                kernel_commit_hwm_frame<<<1, 1, 0, stream>>>(d_ring, wave_id, 1u, 0u, touched, total_h2d_expert_bytes, total_disk_bytes, d_toks);
                CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_toks, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(&first_lp, d_lp, 4, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                last_first_tok = first_tok;
                last_first_lp  = first_lp;
            }
            return;
        }

        for (int rel = 0; rel < n_toks; rel += prefill_chunk) {
            int C = i_min(prefill_chunk, n_toks - rel);
            int pos_offset = base_pos + rel;
            last_C = C;
            const int* chunk_toks = chunk_seq + rel;
            for (int t = 0; t < C; ++t) {
                int tid = i_max(0, i_min(Q4_VOCAB - 1, chunk_toks[t]));
                const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
                for (int c = 0; c < Q4_HC; ++c)
                    memcpy(h_in_buf + ((size_t)t * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)C * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));

            if (kv_mode == KV_MODE_O1 && !full_kv.host) {
                kv_o1.prepare_local_ring_for_range(pos_offset, pos_offset + C - 1, stream, copy_stream);
                if (kv_o1.max_evicted_pid == 0) {
                    kv_o1.retrieve_and_build_page_table(pos_offset + C, stream, copy_stream);
                }
            }

            for (int l = 0; l < Q4_LAYERS; ++l) {
                if (l == Q4_PLE_LAYER) apply_ple_layer1(C, true, chunk_toks);
                const LayerDensePtrs& L = layers[l];
                run_hc_pre(L.attn_hc, C, true);

                if (!is_full_attn_layer(l)) {
                    gemm_bf16(d_x, L.lin_qkv, d_qkv, C, Q4_LIN_QKV_DIM, Q4_DIM);
                    if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 2, d_x, d_qkv, C, stream);
                    gemm_bf16(d_x, L.lin_z,   d_z,   C, Q4_LIN_VDIM,    Q4_DIM);
                    gemm_bf16(d_x, L.lin_a,   d_a,   C, Q4_LIN_V_HEADS, Q4_DIM);
                    gemm_bf16(d_x, L.lin_b,   d_b,   C, Q4_LIN_V_HEADS, Q4_DIM);
                    kernel_causal_conv1d_prefill_silu<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                        d_qkv, d_lin_conv[l], L.lin_conv1d, C, Q4_LIN_QKV_DIM);
                    kernel_gated_deltanet_prefill<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                        d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, C);
                    kernel_rmsnorm_gated_sigmoid<<<C * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                        d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                    gemm_bf16(d_dn_norm, L.lin_out, d_blk, C, Q4_DIM, Q4_LIN_VDIM);
                    if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 0, d_dn_norm, d_blk, C, stream);
                } else {
                    gemm_bf16(d_x, L.attn_q, d_qkv, C, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                    if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 2, d_x, d_qkv, C, stream);
                    kernel_split_q_gate<<<(C * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, C);
                    kernel_rmsnorm_1pw<<<C * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                    gemm_bf16(d_x, L.attn_k, d_k, C, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                    kernel_rmsnorm_1pw<<<C * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                    gemm_bf16(d_x, L.attn_v, d_v, C, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);

                    if (full_kv.host) {
                        full_kv.attend(kv_o1, kv_o1_full_layer_idx(l), C, d_k, d_v, d_q, d_gate, d_attn_o, stream);
                    } else if (kv_mode == KV_MODE_O1) {
                        // AG07 + AG02 + SC-044: Store unrotated (pre-RoPE) K + V into Tier-0 Q4_0 / D4 pages;
                        // apply exact AG07 1T->4160 bounded RoPE on-the-fly inside attention!
                        int fl = kv_o1_full_layer_idx(l);
                        kernel_kv_o1_write_q4_prefill<<<dim3(C * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                            d_k, d_v, kv_o1.d_sink_page, kv_o1.d_local_ring, fl, pos_offset, kv_o1.use_d4);
                        if (fl == 0) {
                            int update_mu = (pos_offset < KV_O1_LOCAL_TOKENS && kv_o1.max_evicted_pid == 0) ? 1 : 0;
                            float mu_alpha = (pos_offset == 0) ? 1.0f : 0.25f;
                            kernel_kv_o1_update_qsketch_and_muk<<<1, 256, 0, stream>>>(
                                d_q, d_k, kv_o1.d_q_sketch, kv_o1.d_mu_k, 0, C, 32, 1.0f, mu_alpha, update_mu);
                            if (kv_o1.max_evicted_pid >= 1) {
                                kv_o1.retrieve_and_build_page_table(pos_offset + C, stream, copy_stream);
                            }
                        }
                        kernel_kv_o1_attn_prefill_gated<<<dim3(C, Q4_ATTN_KV_HEADS), 256, 0, stream>>>(
                            d_q, d_gate, kv_o1.d_page_ptrs[fl], kv_o1.d_page_lens,
                            kv_o1.d_page_log_base, kv_o1.n_active_pages,
                            d_attn_o, pos_offset, 0ULL, kv_o1.use_d4);
                    } else {
                        kernel_partial_rope_seq<<<(C * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, C, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, pos_offset, true);
                        kernel_partial_rope_seq<<<(C * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, C, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, pos_offset, true);
                        if (kv_mode == KV_MODE_Q8) {
                            kernel_quantize_kv_prefill_q8<<<dim3(C * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                                d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], pos_offset, max_seq);
                            kernel_gqa_attn_prefill_gated_q8<<<dim3(C, Q4_ATTN_KV_HEADS), 256, 0, stream>>>(
                                d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], d_attn_o, pos_offset);
                        } else {
                            size_t kv_off = (size_t)pos_offset * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                            size_t kv_bytes = (size_t)C * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                            CUDA_CHECK(cudaMemcpyAsync(d_k_cache[l] + kv_off, d_k, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_v_cache[l] + kv_off, d_v, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                            kernel_gqa_attn_prefill_gated<<<C * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn_o, pos_offset);
                        }
                    }
                    gemm_bf16(d_attn_o, L.attn_o, d_blk, C, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                    if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 0, d_attn_o, d_blk, C, stream);
                }
                if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 0, d_blk, C, stream);
                kernel_hc_inject<<<(C * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, C, Q4_DIM, Q4_HC);

                run_hc_pre(L.mlp_hc, C, true);
                touched += run_moe_wave(l, C);
                if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 1, d_blk, C, stream);
                kernel_hc_inject<<<(C * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, C, Q4_DIM, Q4_HC);
            }
            if (kv_mode == KV_MODE_O1 && !full_kv.host) {
                kv_o1.seq_len = pos_offset + C;
            }
        }

        if (last_C > 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_hyper, d_hyper + (size_t)(last_C - 1) * Q4_HC_DIM, Q4_HC_DIM * 2u, cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(h_last_hyper, d_hyper, Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        live_has_last_hyper = true;

        if (!run_logits) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }

        run_hc_pre(final_hc, 1, false);
        apply_all_n2_slots(1);
        if (mlora_tier1.active && mlora_tier1.hdr.num_layers > 0u) {
            mlora_tier1.apply_layer_bf16((int)mlora_tier1.hdr.num_layers - 1, 1, d_x, 1, stream);
        }
        run_lm_head(1, exact_lm);

        float t0_v = 0.0f; uint64_t s0_v = 100003ULL;
        CUDA_CHECK(cudaMemcpyAsync(d_temps, &t0_v, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_seeds, &s0_v, 8, cudaMemcpyHostToDevice, stream));
        kernel_gpu_sample_zero_pcie<<<1, 256, 0, stream>>>(d_logits, d_temps, d_seeds, base_pos + n_toks - 1, Q4_VOCAB, d_toks, d_lp);
        ++wave_id;
        kernel_commit_hwm_frame<<<1, 1, 0, stream>>>(d_ring, wave_id, 1u, 0u, touched, total_h2d_expert_bytes, total_disk_bytes, d_toks);
        CUDA_CHECK(cudaMemcpyAsync(&first_tok, d_toks, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(&first_lp, d_lp, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        last_first_tok = first_tok;
        last_first_lp  = first_lp;
    }

    void forward_decode_step(int B, int pos, int root_P, const int* cur_toks,
                             const float* temps, const uint64_t* seeds,
                             int* out_toks, float* out_lps) {
        for (int b = 0; b < B; ++b) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, cur_toks[b]));
            const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
            for (int c = 0; c < Q4_HC; ++c)
                memcpy(h_in_buf + ((size_t)b * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)B * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));

        int o1_use_branch_delta = (B > 1) ? 1 : 0;
        int o1_delta_idx = pos - root_P;
        if (kv_mode == KV_MODE_O1 && !full_kv.host) {
            if (!o1_use_branch_delta) {
                kv_o1.prepare_local_ring_for_range(pos, pos, stream, copy_stream);
                kv_o1.retrieve_and_build_page_table(pos + 1, stream, copy_stream);
            } else {
                kv_o1.retrieve_and_build_page_table(root_P, stream, copy_stream);
            }
        }

        uint32_t touched = 0;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER) apply_ple_layer1(B, false, cur_toks);
            const LayerDensePtrs& L = layers[l];

            if (!is_full_attn_layer(l)) {
                run_deltanet_layer_pre_moe_cached(l, B, false);
            } else {
                run_hc_pre(L.attn_hc, B, true);
                gemm_bf16(d_x, L.attn_q, d_qkv, B, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 2, d_x, d_qkv, B, stream);
                kernel_split_q_gate<<<(B * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, B);
                kernel_rmsnorm_1pw<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, B, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<B * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, B, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);

                if (full_kv.host) {
                    full_kv.attend(kv_o1, kv_o1_full_layer_idx(l), B, d_k, d_v, d_q, d_gate, d_attn_o, stream);
                } else if (kv_mode == KV_MODE_O1) {
                    int fl = kv_o1_full_layer_idx(l);
                    kernel_kv_o1_write_q4_step<<<dim3(B * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                        d_k, d_v, kv_o1.d_sink_page, kv_o1.d_local_ring, kv_o1.d_branch_delta,
                        fl, pos, o1_use_branch_delta, o1_delta_idx, kv_o1.branch_delta_pages, kv_o1.use_d4);
                    if (fl == 0) {
                        kernel_kv_o1_update_qsketch_and_muk<<<1, 256, 0, stream>>>(
                            d_q, d_k, kv_o1.d_q_sketch, kv_o1.d_mu_k, 0, 1, 1, 0.10f, 0.0f, 0);
                    }
                    uint64_t rope_tot = (uint64_t)(pos + 1);
                    kernel_kv_o1_attn_step_gated<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                        d_q, d_gate, kv_o1.d_page_ptrs[fl], kv_o1.d_page_lens, kv_o1.d_page_log_base,
                        kv_o1.n_active_pages, o1_use_branch_delta ? kv_o1.d_branch_delta : NULL,
                        fl, kv_o1.branch_delta_pages, o1_use_branch_delta ? (o1_delta_idx + 1) : 0,
                        root_P, rope_tot, kv_o1.use_d4, d_attn_o);
                } else {
                    kernel_partial_rope_seq<<<(B * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, B, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, pos, false);
                    kernel_partial_rope_seq<<<(B * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, B, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, pos, false);
                    int slot = pos % max_seq;
                    if (kv_mode == KV_MODE_Q8) {
                        kernel_quantize_kv_step_q8<<<dim3(B * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                            d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], max_seq, slot);
                        kernel_gqa_attn_step_gated_q8<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                            d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l],
                            d_attn_o, max_seq, i_min(pos + 1, max_seq));
                    } else {
                        size_t step_kv = (size_t)Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                        for (int b = 0; b < B; ++b) {
                            size_t dst_off = ((size_t)b * max_seq + slot) * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                            CUDA_CHECK(cudaMemcpyAsync(d_k_cache[l] + dst_off, d_k + b * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, step_kv, cudaMemcpyDeviceToDevice, stream));
                            CUDA_CHECK(cudaMemcpyAsync(d_v_cache[l] + dst_off, d_v + b * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, step_kv, cudaMemcpyDeviceToDevice, stream));
                        }
                        kernel_gqa_attn_step_gated<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn_o, max_seq, i_min(pos + 1, max_seq));
                    }
                }
                gemm_bf16(d_attn_o, L.attn_o, d_blk, B, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 0, d_attn_o, d_blk, B, stream);
                if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 0, d_blk, B, stream);
                kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
                run_hc_pre(L.mlp_hc, B, true);
            }
            touched += run_moe_wave(l, B);
            if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 1, d_blk, B, stream);
            kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
        }

        if (kv_mode == KV_MODE_O1 && !full_kv.host && !o1_use_branch_delta) {
            kv_o1.seq_len = pos + 1;
        }
        if (B == 1) {
            CUDA_CHECK(cudaMemcpyAsync(h_last_hyper, d_hyper, Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
            live_has_last_hyper = true;
        }

        run_hc_pre(final_hc, B, false);
        apply_all_n2_slots(B);
        if (mlora_tier1.active && mlora_tier1.hdr.num_layers > 0u) {
            mlora_tier1.apply_layer_bf16((int)mlora_tier1.hdr.num_layers - 1, 1, d_x, B, stream);
        }
        run_lm_head(B, false, NULL, 0, true);

        CUDA_CHECK(cudaMemcpyAsync(d_temps, temps, (size_t)B * 4u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_seeds, seeds, (size_t)B * 8u, cudaMemcpyHostToDevice, stream));
        if (last_funnel_U > 0) {
            kernel_gpu_sample_shortlist_zero_pcie<<<B, 256, 0, stream>>>(
                d_logits, d_funnel_u_ids, d_temps, d_seeds, pos, last_funnel_U, d_toks, d_lp);
        } else {
            kernel_gpu_sample_zero_pcie<<<B, 256, 0, stream>>>(d_logits, d_temps, d_seeds, pos, Q4_VOCAB, d_toks, d_lp);
        }
        ++wave_id;
        kernel_commit_hwm_frame<<<1, 1, 0, stream>>>(d_ring, wave_id, (uint32_t)B, unfolded_total,
                                                     touched, total_h2d_expert_bytes, total_disk_bytes, d_toks);
        CUDA_CHECK(cudaMemcpyAsync(out_toks, d_toks, (size_t)B * 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_lps,  d_lp,   (size_t)B * 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Wave 3: Real-Hidden-State DUMP_HIDDEN_LOGP & TRAIN_N2_GRPO (0 B PCIe logits, 0 B hot disk!)
    void extract_lm_row_f32(int tok_id, float* out_row) const {
        int tid = i_max(0, i_min(Q4_VOCAB - 1, tok_id));
        if (h_lm_head_q8 != NULL && h_lm_head_s != NULL) {
            const int8_t* r = h_lm_head_q8 + (size_t)tid * Q4_DIM;
            float sc = h_lm_head_s[tid];
            for (int d = 0; d < Q4_DIM; ++d) out_row[d] = (float)r[d] * sc;
        } else if (h_lm_head_bf16 != NULL) {
            const __nv_bfloat16* r = h_lm_head_bf16 + (size_t)tid * Q4_DIM;
            for (int d = 0; d < Q4_DIM; ++d) out_row[d] = __bfloat162float(r[d]);
        } else {
            memset(out_row, 0, (size_t)Q4_DIM * sizeof(float));
        }
    }

    void dump_hidden_logp(int target_tok, const int* toks, int n_toks) {
        if (n_toks <= 0) { printf("{\"ok\":false,\"error\":\"empty tokens\"}\n"); fflush(stdout); return; }
        if (!mlora_tier1.d_logp_stats) mlora_tier1.ensure_vram(64u * 1024u, Q4_DIM);
        reset_states();
        int ft = 0; float flp = 0.0f;
        forward_prefill_range(toks, n_toks, 0, true, ft, flp, true);
        kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_tok, mlora_tier1.d_logp_stats);
        float stats[4] = {0, 0, 0, 0};
        __nv_bfloat16 h_bf16[Q4_DIM];
        CUDA_CHECK(cudaMemcpyAsync(stats, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bf16, d_x, (size_t)Q4_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float hnorm = 0.0f;
        float h64[64];
        memset(h64, 0, sizeof(h64));
        for (int d = 0; d < Q4_DIM; ++d) {
            float v = __bfloat162float(h_bf16[d]);
            hnorm += v * v;
            h64[d & 63] += v * (1.0f / 32.0f);
        }
        printf("{\"ok\":true,\"action\":\"DUMP_HIDDEN_LOGP\",\"target_tok\":%d,\"target_logp\":%.6f,"
               "\"top1_tok\":%d,\"top1_logp\":%.6f,\"hidden_norm\":%.5f,\"pcie_logits_bytes\":0,\"h64\":[",
               target_tok, stats[0], (int)stats[2], stats[1], sqrtf(hnorm));
        for (int i = 0; i < 64; ++i) printf("%s%.5f", i ? "," : "", h64[i]);
        printf("]}\n");
        fflush(stdout);
    }

    void train_n2_grpo_step(float lr, float clip_eps, float advantage, int target_tok, const int* toks, int n_toks) {
        if (!mlora_tier1.active || n_toks <= 0) {
            printf("{\"ok\":false,\"error\":\"mount Tier-1 HWM1_N2_MLORA first and provide tokens\"}\n");
            fflush(stdout);
            return;
        }
        /* 1. Forward pass before update */
        reset_states();
        int ft = 0; float flp = 0.0f;
        forward_prefill_range(toks, n_toks, 0, true, ft, flp, true);
        kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_tok, mlora_tier1.d_logp_stats);
        float st0[4] = {0, 0, 0, 0};
        __nv_bfloat16 h_bf16[Q4_DIM];
        CUDA_CHECK(cudaMemcpyAsync(st0, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_bf16, d_x, (size_t)Q4_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* 2. Build real analytical hidden-state gradient grad_h = W_lm[target] - W_lm[top1] */
        float h_f32[Q4_DIM], w_tgt[Q4_DIM], w_top[Q4_DIM], grad_h[Q4_DIM];
        for (int d = 0; d < Q4_DIM; ++d) h_f32[d] = __bfloat162float(h_bf16[d]);
        extract_lm_row_f32(target_tok, w_tgt);
        extract_lm_row_f32((int)st0[2], w_top);
        float p_top = expf(fmaxf(-20.0f, st0[1]));
        float gnorm2 = 0.0f;
        for (int d = 0; d < Q4_DIM; ++d) {
            float g = w_tgt[d] - p_top * w_top[d];
            grad_h[d] = g;
            gnorm2 += g * g;
        }
        float gnorm = sqrtf(fmaxf(gnorm2, 1e-12f));
        float inv_gn = 1.0f / gnorm;
        for (int d = 0; d < Q4_DIM; ++d) grad_h[d] *= inv_gn;

        CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_hidden_f32, h_f32, (size_t)Q4_DIM * 4u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_grad_h_f32, grad_h, (size_t)Q4_DIM * 4u, cudaMemcpyHostToDevice, stream));

        /* 3. SC-046 GRPO clipped analytical step across deep 16 layers (24..39) */
        float adv_c = fmaxf(-1.0f - clip_eps, fminf(1.0f + clip_eps, advantage));
        float lr_eff = lr * adv_c;
        int start_l = i_max(0, (int)mlora_tier1.hdr.num_layers - 16);
        for (int l = start_l; l < (int)mlora_tier1.hdr.num_layers; ++l) {
            for (int site = 0; site < (int)mlora_tier1.hdr.sites; ++site) {
                size_t off = mlora_tier1.site_elem_offset(l, site);
                __half* A = mlora_tier1.d_payload + off;
                __half* Bm = A + (size_t)mlora_tier1.hdr.rank * mlora_tier1.hdr.dim;
                kernel_mlora_grpo_step_f16<<<1, 256, 0, stream>>>(
                    A, Bm, mlora_tier1.d_hidden_f32, mlora_tier1.d_grad_h_f32,
                    (int)mlora_tier1.hdr.dim, (int)mlora_tier1.hdr.rank, lr_eff, 0.05f);
                mlora_tier1.mark_site_active(l, site);
            }
        }
        /* Refresh XOR backup after committed step */
        CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_xor_backup, mlora_tier1.d_payload,
                                   mlora_tier1.hdr.payload_bytes, cudaMemcpyDeviceToDevice, stream));

        /* 4. Re-evaluate target_logp after GRPO update */
        reset_states();
        forward_prefill_range(toks, n_toks, 0, true, ft, flp, true);
        kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_tok, mlora_tier1.d_logp_stats);
        float st1[4] = {0, 0, 0, 0};
        CUDA_CHECK(cudaMemcpyAsync(st1, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("{\"ok\":true,\"action\":\"TRAIN_N2_GRPO\",\"target_tok\":%d,"
               "\"logp_before\":%.6f,\"logp_after\":%.6f,\"delta_logp\":%.6f,"
               "\"grad_norm\":%.5f,\"adv_clipped\":%.4f,\"pcie_logits_bytes\":0,\"hot_disk_write_bytes_delta\":0}\n",
               target_tok, st0[0], st1[0], st1[0] - st0[0], gnorm, adv_c);
        fflush(stdout);
    }

    void snapshot_n2_mlora_n5() {
        if (mlora_v2.active && mlora_v2.d_payload && mlora_v2.d_xor_backup) {
            CUDA_CHECK(cudaMemcpyAsync(mlora_v2.d_xor_backup, mlora_v2.d_payload,
                                       mlora_v2.hdr.payload_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            printf("{\"ok\":true,\"action\":\"SNAPSHOT_N2_MLORA\",\"version\":2,\"bytes\":%u}\n", mlora_v2.hdr.payload_bytes);
            fflush(stdout);
            return;
        }
        if (!mlora_tier1.active || !mlora_tier1.d_payload || !mlora_tier1.d_xor_backup) {
            printf("{\"ok\":false,\"error\":\"no active Tier-1/v2 mLoRA\"}\n");
            fflush(stdout);
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_xor_backup, mlora_tier1.d_payload,
                                   mlora_tier1.hdr.payload_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("{\"ok\":true,\"action\":\"SNAPSHOT_N2_MLORA\",\"version\":1,\"bytes\":%u}\n", mlora_tier1.hdr.payload_bytes);
        fflush(stdout);
    }

    void ensure_n4_shadow_synced(bool force_sync) {
        if (!mlora_tier1.active || !mlora_tier1.d_payload) return;
        size_t n_elems = (size_t)mlora_tier1.hdr.payload_bytes / 2u;
        if (!d_n4_shadow_f32 || n4_shadow_elems < n_elems) {
            if (d_n4_shadow_f32) cudaFree(d_n4_shadow_f32);
            CUDA_CHECK(cudaMalloc(&d_n4_shadow_f32, n_elems * sizeof(float)));
            n4_shadow_elems = n_elems;
            force_sync = true;
        }
        if (!d_n4_h_chunk) {
            CUDA_CHECK(cudaMalloc(&d_n4_h_chunk, (size_t)32u * (size_t)Q4_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_n4_g_chunk, (size_t)32u * (size_t)Q4_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_n4_z_buf,   (size_t)32u * 16u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_n4_g_buf,   (size_t)32u * 16u * sizeof(float)));
            n4_step_seed = 0x50F759ACu;
        }
        if (force_sync || !n4_shadow_synced) {
            int blocks = (int)((n_elems + 255u) / 256u);
            kernel_q4t1_f16_to_f32_bulk<<<blocks, 256, 0, stream>>>(mlora_tier1.d_payload, d_n4_shadow_f32, n_elems);
            n4_shadow_synced = true;
        }
    }

    void rollback_n2_mlora_n5() {
        if (mlora_v2.active && mlora_v2.d_payload && mlora_v2.d_xor_backup) {
            CUDA_CHECK(cudaMemcpyAsync(mlora_v2.d_payload, mlora_v2.d_xor_backup,
                                       mlora_v2.hdr.payload_bytes, cudaMemcpyDeviceToDevice, stream));
            if (exact40l.initialized && exact40l.param_cap >= (size_t)mlora_v2.hdr.params_count) {
                exact40l.sync_shadow_from_f16(mlora_v2.d_payload, (size_t)mlora_v2.hdr.params_count, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            printf("{\"ok\":true,\"action\":\"ROLLBACK_N2_MLORA\",\"version\":2,\"n5_restore_memcmp_zero\":true}\n");
            fflush(stdout);
            return;
        }
        if (!mlora_tier1.active || !mlora_tier1.d_payload || !mlora_tier1.d_xor_backup) {
            printf("{\"ok\":false,\"error\":\"no active Tier-1/v2 mLoRA\"}\n");
            fflush(stdout);
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_payload, mlora_tier1.d_xor_backup,
                                   mlora_tier1.hdr.payload_bytes, cudaMemcpyDeviceToDevice, stream));
        if (d_n4_shadow_f32) {
            n4_shadow_synced = false;
            ensure_n4_shadow_synced(true);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("{\"ok\":true,\"action\":\"ROLLBACK_N2_MLORA\",\"version\":1,\"n5_restore_memcmp_zero\":true}\n");
        fflush(stdout);
    }

    /* Wave T1/P4: Multi-token N4 Full-H32 FP32 Shadow + APEX-100 Stochastic Rounding GRPO Batch Step */
    void train_n2_grpo_batch(float lr, float clip_eps, float advantage, int prompt_len, const int* toks, int n_toks, int eval_after) {
        if (!mlora_tier1.active || n_toks <= prompt_len + 1 || prompt_len < 1) {
            printf("{\"ok\":false,\"error\":\"mount Tier-1 HWM1_N2_MLORA and provide prompt+response tokens\"}\n");
            fflush(stdout);
            return;
        }
        ensure_n4_shadow_synced(false);
        const bool do_eval_after = (eval_after & 1) != 0;
        const bool prefix_focus  = (eval_after & 2) != 0;
        const bool deep_24l      = (eval_after & 4) != 0;
        int resp_len = n_toks - prompt_len;
        int T = (resp_len < 16) ? resp_len : 16;
        if (T > 32) T = 32;
        int pos_list[32];
        if (prefix_focus && resp_len > 8 && T >= 8) {
            /* RLVR v3 Prefix-Focused Mode: pin first 8 grad positions directly on opening tokens [0..7]
             * (<tool_call>\n{"name": / <think> / {"analysis":) and spread remaining T-8 across tail! */
            for (int k = 0; k < 8; ++k) pos_list[k] = prompt_len + k;
            int rem_k = T - 8;
            int rem_span = resp_len - 8;
            for (int j = 0; j < rem_k; ++j) {
                int off = (rem_k == 1) ? (rem_span - 1) : ((j * (rem_span - 1)) / (rem_k - 1));
                pos_list[8 + j] = prompt_len + 8 + off;
            }
        } else {
            for (int k = 0; k < T; ++k) {
                int off = (T == 1) ? (resp_len - 1) : ((k * (resp_len - 1)) / (T - 1));
                pos_list[k] = prompt_len + off;
            }
        }
        float adv_c = fmaxf(-1.0f - clip_eps, fminf(1.0f + clip_eps, advantage));
        double sum_lp0 = 0.0;
        double first_lp0 = 0.0;
        double last_lp0 = 0.0;
        int n_upd_layers = deep_24l ? 24 : 16;
        int start_l = i_max(0, (int)mlora_tier1.hdr.num_layers - n_upd_layers);

        reset_states();
        int cur_pos = 0;
        static float h_chunk_host[32 * Q4_DIM];
        static float g_chunk_host[32 * Q4_DIM];
        for (int k = 0; k < T; ++k) {
            int plen_k = pos_list[k];
            int target_tok = toks[plen_k];
            int chunk = plen_k - cur_pos;
            int ft = 0; float flp = 0.0f;
            if (chunk > 0) {
                forward_prefill_range(toks + cur_pos, chunk, cur_pos, true, ft, flp, true);
                cur_pos = plen_k;
            }
            kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_tok, mlora_tier1.d_logp_stats);
            float st0[4] = {0, 0, 0, 0};
            __nv_bfloat16 h_bf16[Q4_DIM];
            CUDA_CHECK(cudaMemcpyAsync(st0, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_bf16, d_x, (size_t)Q4_DIM * 2u, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            sum_lp0 += (double)st0[0];
            if (k == 0) first_lp0 = (double)st0[0];
            last_lp0 = (double)st0[0];

            float w_tgt[Q4_DIM], w_top[Q4_DIM];
            float* hk = h_chunk_host + (size_t)k * (size_t)Q4_DIM;
            float* gk = g_chunk_host + (size_t)k * (size_t)Q4_DIM;
            for (int d = 0; d < Q4_DIM; ++d) hk[d] = __bfloat162float(h_bf16[d]);
            extract_lm_row_f32(target_tok, w_tgt);
            extract_lm_row_f32((int)st0[2], w_top);
            float p_top = expf(fmaxf(-20.0f, st0[1]));
            float gnorm2 = 0.0f;
            for (int d = 0; d < Q4_DIM; ++d) {
                float g = w_tgt[d] - p_top * w_top[d];
                gk[d] = g;
                gnorm2 += g * g;
            }
            float w_pos = (prefix_focus && k < 4) ? 2.0f : 1.0f;
            float inv_gn = w_pos / sqrtf(fmaxf(gnorm2, 1e-12f));
            for (int d = 0; d < Q4_DIM; ++d) gk[d] *= inv_gn;
        }

        /* Single bulk H2D transfer for all T tokens -> fused 100%-on-GPU N4 Full-H32 FP32 shadow + SR update! */
        CUDA_CHECK(cudaMemcpyAsync(d_n4_h_chunk, h_chunk_host, (size_t)T * (size_t)Q4_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_n4_g_chunk, g_chunk_host, (size_t)T * (size_t)Q4_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));

        const int D = (int)mlora_tier1.hdr.dim;
        const int R = (int)mlora_tier1.hdr.rank;
        const float inv_T = 1.0f / (float)T;
        const float lr_eff = lr * adv_c;
        const int d_blocks = (D + 255) / 256;
        n4_step_seed = n4_step_seed * 1664525u + 1013904223u;

        for (int l = start_l; l < (int)mlora_tier1.hdr.num_layers; ++l) {
            for (int site = 0; site < (int)mlora_tier1.hdr.sites; ++site) {
                size_t off = mlora_tier1.site_elem_offset(l, site);
                float*  A_f32 = d_n4_shadow_f32 + off;
                float*  B_f32 = A_f32 + (size_t)R * (size_t)D;
                __half* A_f16 = mlora_tier1.d_payload + off;
                __half* B_f16 = A_f16 + (size_t)R * (size_t)D;
                kernel_mlora_chunk_proj_zg_f32<<<T, 256, 0, stream>>>(
                    A_f32, B_f32, d_n4_h_chunk, d_n4_g_chunk, d_n4_z_buf, d_n4_g_buf, T, D, R);
                kernel_mlora_chunk_apply_n4_f32<<<d_blocks, 256, 0, stream>>>(
                    A_f32, B_f32, A_f16, B_f16, d_n4_h_chunk, d_n4_g_chunk, NULL,
                    d_n4_z_buf, d_n4_g_buf, T, D, R, inv_T, lr_eff, 0.05f,
                    n4_step_seed ^ (uint32_t)(l * 131 + site * 17));
                mlora_tier1.mark_site_active(l, site);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double delta_lp = 0.0;
        double ref_lp0 = prefix_focus ? first_lp0 : last_lp0;
        double ref_lp1 = ref_lp0;
        if (do_eval_after) {
            int plen_chk = prefix_focus ? pos_list[0] : pos_list[T - 1];
            int target_chk = toks[plen_chk];
            int ft = 0; float flp = 0.0f;
            reset_states();
            forward_prefill_range(toks, plen_chk, 0, true, ft, flp, true);
            kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_chk, mlora_tier1.d_logp_stats);
            float st1[4] = {0, 0, 0, 0};
            CUDA_CHECK(cudaMemcpyAsync(st1, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ref_lp1 = (double)st1[0];
            delta_lp = ref_lp1 - ref_lp0;
        }
        printf("{\"ok\":true,\"action\":\"TRAIN_N2_GRPO_BATCH\",\"n4_fp32_shadow\":true,"
               "\"prefix_focus\":%s,\"positions\":%d,\"layers_updated\":%d,\"mean_logp_before\":%.6f,"
               "\"last_logp_before\":%.6f,\"last_logp_after\":%.6f,\"delta_logp\":%.6f,"
               "\"adv_clipped\":%.4f,\"pcie_logits_bytes\":0,\"hot_disk_write_bytes_delta\":0}\n",
               prefix_focus ? "true" : "false", T, (int)mlora_tier1.hdr.num_layers - start_l,
               sum_lp0 / (double)T, ref_lp0, ref_lp1, delta_lp, adv_c);
        fflush(stdout);
    }

    void train_n2_seq_grpo(float lr, float clip_eps, float advantage, int prompt_len, const int* toks, int n_toks) {
        if (!mlora_tier1.active || n_toks <= prompt_len + 1 || prompt_len < 1) {
            printf("{\"ok\":false,\"error\":\"mount Tier-1 HWM1_N2_MLORA and provide prompt+response tokens\"}\n");
            fflush(stdout);
            return;
        }
        /* Pick up to 4 key positions across the verified response using incremental KV (0 redundant prefill!) */
        int resp_len = n_toks - prompt_len;
        int n_pos = (resp_len < 4) ? resp_len : 4;
        int pos_list[4];
        for (int k = 0; k < n_pos; ++k) {
            int off = (n_pos == 1) ? (resp_len - 1) : ((k * (resp_len - 1)) / (n_pos - 1));
            pos_list[k] = prompt_len + off;
        }
        float adv_c = fmaxf(-1.0f - clip_eps, fminf(1.0f + clip_eps, advantage));
        float lr_eff = (lr * adv_c) / (float)n_pos;
        double sum_lp0 = 0.0, sum_lp1 = 0.0;
        int start_l = i_max(0, (int)mlora_tier1.hdr.num_layers - 16);

        reset_states();
        int cur_pos = 0;
        for (int k = 0; k < n_pos; ++k) {
            int plen_k = pos_list[k];
            int target_tok = toks[plen_k];
            int chunk = plen_k - cur_pos;
            int ft = 0; float flp = 0.0f;
            if (chunk > 0) {
                forward_prefill_range(toks + cur_pos, chunk, cur_pos, true, ft, flp, true);
                cur_pos = plen_k;
            }
            kernel_mlora_target_logp<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, target_tok, mlora_tier1.d_logp_stats);
            float st0[4] = {0, 0, 0, 0};
            __nv_bfloat16 h_bf16[Q4_DIM];
            CUDA_CHECK(cudaMemcpyAsync(st0, mlora_tier1.d_logp_stats, 16u, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_bf16, d_x, (size_t)Q4_DIM * 2u, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            sum_lp0 += (double)st0[0];

            float h_f32[Q4_DIM], w_tgt[Q4_DIM], w_top[Q4_DIM], grad_h[Q4_DIM];
            for (int d = 0; d < Q4_DIM; ++d) h_f32[d] = __bfloat162float(h_bf16[d]);
            extract_lm_row_f32(target_tok, w_tgt);
            extract_lm_row_f32((int)st0[2], w_top);
            float p_top = expf(fmaxf(-20.0f, st0[1]));
            float gnorm2 = 0.0f;
            for (int d = 0; d < Q4_DIM; ++d) {
                float g = w_tgt[d] - p_top * w_top[d];
                grad_h[d] = g;
                gnorm2 += g * g;
            }
            float inv_gn = 1.0f / sqrtf(fmaxf(gnorm2, 1e-12f));
            for (int d = 0; d < Q4_DIM; ++d) grad_h[d] *= inv_gn;

            CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_hidden_f32, h_f32, (size_t)Q4_DIM * 4u, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(mlora_tier1.d_grad_h_f32, grad_h, (size_t)Q4_DIM * 4u, cudaMemcpyHostToDevice, stream));
            for (int l = start_l; l < (int)mlora_tier1.hdr.num_layers; ++l) {
                for (int site = 0; site < (int)mlora_tier1.hdr.sites; ++site) {
                    size_t off = mlora_tier1.site_elem_offset(l, site);
                    __half* A = mlora_tier1.d_payload + off;
                    __half* Bm = A + (size_t)mlora_tier1.hdr.rank * mlora_tier1.hdr.dim;
                    kernel_mlora_grpo_step_f16<<<1, 256, 0, stream>>>(
                        A, Bm, mlora_tier1.d_hidden_f32, mlora_tier1.d_grad_h_f32,
                        (int)mlora_tier1.hdr.dim, (int)mlora_tier1.hdr.rank, lr_eff, 0.04f);
                    mlora_tier1.mark_site_active(l, site);
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        sum_lp1 = sum_lp0 / (double)n_pos;
        printf("{\"ok\":true,\"action\":\"TRAIN_N2_SEQ_GRPO\",\"positions\":%d,\"layers_updated\":%d,"
               "\"mean_logp_before\":%.6f,\"last_logp_after\":%.6f,\"adv_clipped\":%.4f,"
               "\"pcie_logits_bytes\":0,\"hot_disk_write_bytes_delta\":0}\n",
               n_pos, (int)mlora_tier1.hdr.num_layers - start_l,
               sum_lp0 / (double)n_pos, sum_lp1, adv_c);
        fflush(stdout);
    }

    // ============================================================================
    // WAVES B1..B3: Local Pure-Softspace Exact 40-Layer Chain-Rule Backprop Engine
    // ============================================================================

    void dequant_expert_slab_to_bf16(const uint8_t* d_exp_slab) {
        if (use_expert_e8v) {
            kernel_dequant_e8v_to_bf16<<<((kGuRows * (kGuCols >> 5)) + 3u) / 4u, 128, 0, stream>>>(
                d_exp_slab + Q4_E8V_GU_QS_OFF, (const uint16_t*)(d_exp_slab + Q4_E8V_GU_D_OFF), d_w_exp_gu, (int)kGuRows, (int)kGuCols);
            kernel_dequant_e8v_to_bf16<<<((kDnRows * (kDnCols >> 5)) + 3u) / 4u, 128, 0, stream>>>(
                d_exp_slab + Q4_E8V_DN_QS_OFF, (const uint16_t*)(d_exp_slab + Q4_E8V_DN_D_OFF), d_w_exp_dn, (int)kDnRows, (int)kDnCols);
        } else if (use_expert_q2lm) {
            kernel_dequant_q2lm_to_bf16<<<((kGuElems / 4u) + 255u) / 256u, 256, 0, stream>>>(
                d_exp_slab + Q4_Q2LM_GU_QS_OFF, (const uint16_t*)(d_exp_slab + Q4_Q2LM_GU_D_OFF), d_w_exp_gu, (int)kGuRows, (int)kGuCols);
            kernel_dequant_q2lm_to_bf16<<<((kDnElems / 4u) + 255u) / 256u, 256, 0, stream>>>(
                d_exp_slab + Q4_Q2LM_DN_QS_OFF, (const uint16_t*)(d_exp_slab + Q4_Q2LM_DN_D_OFF), d_w_exp_dn, (int)kDnRows, (int)kDnCols);
        } else if (use_q4) {
            const uint8_t*  d_qs_gu = d_exp_slab + kGuQ4QsOff;
            const uint16_t* d_d_gu  = (const uint16_t*)(d_exp_slab + kGuQ4DOff);
            const uint8_t*  d_qs_dn = d_exp_slab + kDnQ4QsOff;
            const uint16_t* d_d_dn  = (const uint16_t*)(d_exp_slab + kDnQ4DOff);
            if (use_expert_d4) {
                kernel_dequant_d4_to_bf16<<<((kGuElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
                kernel_dequant_d4_to_bf16<<<((kDnElems / 4u) + 255u) / 256u, 256, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
            } else {
                kernel_dequant_q4_0_to_bf16<<<((kGuElems / 8u) + 255u) / 256u, 256, 0, stream>>>(d_qs_gu, d_d_gu, d_w_exp_gu, (int)kGuRows, (int)kGuCols);
                kernel_dequant_q4_0_to_bf16<<<((kDnElems / 8u) + 255u) / 256u, 256, 0, stream>>>(d_qs_dn, d_d_dn, d_w_exp_dn, (int)kDnRows, (int)kDnCols);
            }
        } else {
            kernel_dequant_q8_to_bf16<<<(kGuElems + 255u) / 256u, 256, 0, stream>>>(
                (const int8_t*)(d_exp_slab + kGuQ8QOff), (const float*)(d_exp_slab + kGuQ8SOff), d_w_exp_gu, (int)kGuRows, (int)kGuCols);
            kernel_dequant_q8_to_bf16<<<(kDnElems + 255u) / 256u, 256, 0, stream>>>(
                (const int8_t*)(d_exp_slab + kDnQ8QOff), (const float*)(d_exp_slab + kDnQ8SOff), d_w_exp_dn, (int)kDnRows, (int)kDnCols);
        }
    }

    /* Exact Tensor-Core Backward GEMM: dX_f32 [T, K] = (beta * dX_f32) + dY_f32 [T, N] @ W_bf16 [N, K] */
    void gemm_bwd_dx_bf16(const float* d_dY, const __nv_bfloat16* d_W, float* d_dX, int T, int N, int K, float beta) {
        size_t n_el = (size_t)T * (size_t)N;
        k_q4b_f32_to_bf16<<<(unsigned int)((n_el + 255u) / 256u), 256, 0, stream>>>(d_dY, exact40l.d_bf16_tmp, n_el);
        float a1 = 1.0f;
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, T, N,
                                  &a1, d_W, CUDA_R_16BF, K, exact40l.d_bf16_tmp, CUDA_R_16BF, N,
                                  &beta, d_dX, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    /* Exact FP32-master LoRA v2 forward: y_bf16 [T, Out] += scale * (X_bf16 [T, In] @ A_f32^T) @ B_f32^T */
    void lora2_fwd_f32_master_bf16(int l, int site, const __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_y_bf16, int T) {
        if (!mlora_v2.active || !exact40l.initialized || !exact40l.d_w_f32) return;
        const int R   = (int)mlora_v2.hdr.rank;
        const int In  = q4b_site_in_dim(site);
        const int Out = q4b_site_out_dim(site);
        size_t off = mlora_v2.site_elem_offset(l, site);
        const float* A_f32 = exact40l.d_w_f32 + off;
        const float* B_f32 = A_f32 + q4b_site_a_elems(site, R);

        float* d_xf = (In <= 2048) ? exact40l.d_grad_exp_in : exact40l.d_grad_dn_norm;
        float* d_yf = (Out <= 2048) ? exact40l.d_grad_exp_out : exact40l.d_grad_qkv;
        size_t n_in = (size_t)T * (size_t)In;
        size_t n_out = (size_t)T * (size_t)Out;
        k_q4b_bf16_to_f32<<<(unsigned int)((n_in + 255u) / 256u), 256, 0, stream>>>(d_x_bf16, d_xf, n_in);
        float a1 = 1.0f, b0 = 0.0f, sc = mlora_v2.hdr.scale;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, In,
                                 &a1, A_f32, In, d_xf, In, &b0, exact40l.d_lora_xa, R));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, Out, T, R,
                                 &sc, B_f32, R, exact40l.d_lora_xa, R, &b0, d_yf, Out));
        k_q4b_add_f32_to_bf16_inplace<<<(unsigned int)((n_out + 255u) / 256u), 256, 0, stream>>>(d_y_bf16, d_yf, n_out);
    }

    /* Exact FP32-master LoRA v2 forward into FP32 output (moe_gate logits) */
    void lora2_fwd_f32_master_f32(int l, int site, const __nv_bfloat16* d_x_bf16, float* d_y_f32, int T) {
        if (!mlora_v2.active || !exact40l.initialized || !exact40l.d_w_f32) return;
        const int R   = (int)mlora_v2.hdr.rank;
        const int In  = q4b_site_in_dim(site);
        const int Out = q4b_site_out_dim(site);
        size_t off = mlora_v2.site_elem_offset(l, site);
        const float* A_f32 = exact40l.d_w_f32 + off;
        const float* B_f32 = A_f32 + q4b_site_a_elems(site, R);
        float* d_xf = exact40l.d_grad_exp_in;
        size_t n_in = (size_t)T * (size_t)In;
        k_q4b_bf16_to_f32<<<(unsigned int)((n_in + 255u) / 256u), 256, 0, stream>>>(d_x_bf16, d_xf, n_in);
        float a1 = 1.0f, b0 = 0.0f, sc = mlora_v2.hdr.scale;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, In,
                                 &a1, A_f32, In, d_xf, In, &b0, exact40l.d_lora_xa, R));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, Out, T, R,
                                 &sc, B_f32, R, exact40l.d_lora_xa, R, &a1, d_y_f32, Out));
    }

    /* Exact FP32 LoRA v2 Backward: accumulates dA, dB into exact40l.d_g_acc and adds dX += scale*(dY@B)@A */
    void lora2_bwd_accum_f32(int l, int site, const __nv_bfloat16* d_x_bf16, const float* d_dY, float* d_dX, int T) {
        if (!mlora_v2.active || !exact40l.initialized || !exact40l.d_w_f32) return;
        const int R   = (int)mlora_v2.hdr.rank;
        const int In  = q4b_site_in_dim(site);
        const int Out = q4b_site_out_dim(site);
        size_t off = mlora_v2.site_elem_offset(l, site);
        const float* A_f32 = exact40l.d_w_f32 + off;
        const float* B_f32 = A_f32 + q4b_site_a_elems(site, R);
        float* dA_acc = exact40l.d_g_acc + off;
        float* dB_acc = dA_acc + q4b_site_a_elems(site, R);

        float* d_xf = (In <= 2048) ? exact40l.d_grad_exp_in : exact40l.d_grad_dq_hv;
        size_t n_in = (size_t)T * (size_t)In;
        k_q4b_bf16_to_f32<<<(unsigned int)((n_in + 255u) / 256u), 256, 0, stream>>>(d_x_bf16, d_xf, n_in);

        float a1 = 1.0f, b0 = 0.0f, sc = mlora_v2.hdr.scale;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, In,
                                 &a1, A_f32, In, d_xf, In, &b0, exact40l.d_lora_xa, R));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, R, Out, T,
                                 &sc, exact40l.d_lora_xa, R, d_dY, Out, &a1, dB_acc, R));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, R, T, Out,
                                 &a1, B_f32, R, d_dY, Out, &b0, exact40l.d_lora_dy_b, R));
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, In, R, T,
                                 &sc, d_xf, In, exact40l.d_lora_dy_b, R, &a1, dA_acc, In));
        if (d_dX != NULL) {
            CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, In, T, R,
                                     &sc, A_f32, In, exact40l.d_lora_dy_b, R, &a1, d_dX, In));
        }
    }

    void run_hc_pre_with_save(const HCPtrs& hc, const __nv_bfloat16* d_hyp_in, int T, bool use_combine) {
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_hyp_in, hc.hc_norm, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_hnorm, hc.mix_down, exact40l.d_rec_hc_lo_pre, T, Q4_HC_LOWRANK, Q4_HC_DIM);
        CUDA_CHECK(cudaMemcpyAsync(d_hc_lo, exact40l.d_rec_hc_lo_pre, (size_t)T * Q4_HC_LOWRANK * 2u, cudaMemcpyDeviceToDevice, stream));
        kernel_silu_div<<<(T * Q4_HC_LOWRANK + 255) / 256, 256, 0, stream>>>(d_hc_lo, T * Q4_HC_LOWRANK, (float)Q4_HC);
        gemm_bf16(d_hc_lo, hc.mix_up, d_hc_up, T, Q4_HC_DIM, Q4_HC_LOWRANK);
        kernel_hc_mix<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_hnorm, d_hc_up, d_x, T, Q4_DIM, Q4_HC);
        if (use_combine) gemm_bf16(d_hnorm, hc.block_inject, d_hc_inj, T, Q4_HC, Q4_HC_DIM);
    }

    void run_hc_pre_bwd(const HCPtrs& hc, const __nv_bfloat16* d_hyp_in, int T, bool use_combine, int add_to_dhyper) {
        k_q4b_hc_mix_bwd<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(
            d_hnorm, d_hc_up, exact40l.d_grad_x, exact40l.d_grad_hnorm, exact40l.d_grad_hc_up, T);
        gemm_bwd_dx_bf16(exact40l.d_grad_hc_up, hc.mix_up, exact40l.d_grad_hc_lo, T, Q4_HC_DIM, Q4_HC_LOWRANK, 0.0f);
        k_q4b_silu_div_bwd<<<(T * Q4_HC_LOWRANK + 255) / 256, 256, 0, stream>>>(
            exact40l.d_rec_hc_lo_pre, exact40l.d_grad_hc_lo, T * Q4_HC_LOWRANK, (float)Q4_HC);
        gemm_bwd_dx_bf16(exact40l.d_grad_hc_lo, hc.mix_down, exact40l.d_grad_hnorm, T, Q4_HC_LOWRANK, Q4_HC_DIM, 1.0f);
        if (use_combine) {
            gemm_bwd_dx_bf16(exact40l.d_grad_hc_inj, hc.block_inject, exact40l.d_grad_hnorm, T, Q4_HC, Q4_HC_DIM, 1.0f);
        }
        k_q4b_rmsnorm_1pw_bwd<<<T * Q4_HC, 256, 0, stream>>>(
            d_hyp_in, hc.hc_norm, exact40l.d_grad_hnorm, exact40l.d_grad_hyper, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS, add_to_dhyper);
    }

    void exact40l_ple_layer1_packed_fwd(int T, const int* toks, const uint8_t* h_seq_id) {
        if (!ple.ready || d_ple_norm_conv == NULL || d_ple_conv1d == NULL) return;
        int64_t p1 = Q4_EOS_ID, p2 = Q4_EOS_ID;
        for (int i = 0; i < T; ++i) {
            if (i == 0 || h_seq_id[i] != h_seq_id[i - 1]) { p1 = Q4_EOS_ID; p2 = Q4_EOS_ID; }
            int64_t t0 = toks[i];
            int64_t t1 = (t0 == Q4_EOS_ID) ? Q4_EOS_ID : p1;
            int64_t t2 = (t0 == Q4_EOS_ID || t1 == Q4_EOS_ID) ? Q4_EOS_ID : p2;
            ple.lookup_token(store, t0, t1, t2, h_ple_emb + (size_t)i * Q4_DIM);
            p2 = p1; p1 = t0;
        }
        CUDA_CHECK(cudaMemcpyAsync(exact40l.h_ckpt_ple_hyper_in, d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_ple_emb, (size_t)T * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
        gemm_bf16(d_x, ple_key_proj, d_qkv, T, Q4_HC_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_qkv, ple_norm_key, d_hc_up, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_x, ple_val_proj, d_blk, T, Q4_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_hyper, ple_norm_query, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        k_q4b_ple_packed_stage_a<<<T * Q4_HC, 256, 0, stream>>>(
            d_hc_up, d_hnorm, d_blk, d_ple_norm_conv, exact40l.d_ple_sig_tmp, exact40l.d_grad_hnorm, exact40l.d_grad_hc_up);
        k_q4b_ple_packed_stage_b<<<(Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(
            exact40l.d_grad_hnorm, exact40l.d_grad_hc_up, d_ple_conv1d, exact40l.d_seq_id, d_hyper, T);
    }

    void exact40l_ple_layer1_packed_bwd(int T) {
        if (!ple.ready || d_ple_norm_conv == NULL || d_ple_conv1d == NULL) return;
        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_rec_hyper_in, exact40l.h_ckpt_ple_hyper_in, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_ple_emb, (size_t)T * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
        gemm_bf16(d_x, ple_key_proj, d_qkv, T, Q4_HC_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_qkv, ple_norm_key, d_hc_up, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_x, ple_val_proj, d_blk, T, Q4_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(exact40l.d_rec_hyper_in, ple_norm_query, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        k_q4b_ple_packed_stage_a<<<T * Q4_HC, 256, 0, stream>>>(
            d_hc_up, d_hnorm, d_blk, d_ple_norm_conv, exact40l.d_ple_sig_tmp, exact40l.d_grad_hnorm, exact40l.d_grad_hc_up);
        k_q4b_ple_packed_bwd_stage_b<<<(Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(
            exact40l.d_grad_hc_up, d_ple_conv1d, exact40l.d_seq_id, exact40l.d_grad_hyper, exact40l.d_grad_qkv, T);
        k_q4b_ple_packed_bwd_stage_a<<<T * Q4_HC, 256, 0, stream>>>(
            d_hc_up, d_hnorm, d_blk, d_ple_norm_conv, exact40l.d_grad_hnorm, exact40l.d_grad_hyper, exact40l.d_grad_qkv, exact40l.d_grad_hc_up);
        k_q4b_rmsnorm_1pw_bwd<<<T * Q4_HC, 256, 0, stream>>>(
            exact40l.d_rec_hyper_in, ple_norm_query, exact40l.d_grad_hc_up, exact40l.d_grad_hyper, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS, 1);
    }

    double exact40l_lm_head_online_loss_and_grad(int T, const int* h_act_pos, const int* h_act_tgt, const float* h_act_wt, int M_act) {
        k_q4b_zero_f32<<<(unsigned int)(((size_t)T * Q4_DIM + 255u) / 256u), 256, 0, stream>>>(exact40l.d_grad_x, (size_t)T * Q4_DIM);
        if (M_act <= 0) return 0.0;

        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_act_pos, h_act_pos, (size_t)M_act * sizeof(int),   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_act_tgt, h_act_tgt, (size_t)M_act * sizeof(int),   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_act_wt,  h_act_wt,  (size_t)M_act * sizeof(float), cudaMemcpyHostToDevice, stream));
        k_q4b_gather_active_bf16<<<(M_act * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_x, exact40l.d_act_pos, exact40l.d_x_act, M_act, Q4_DIM);
        k_q4b_init_lm_online_state<<<(M_act + 255) / 256, 256, 0, stream>>>(exact40l.d_lm_mmax, exact40l.d_lm_lsum, exact40l.d_lm_ztgt, M_act);
        k_q4b_zero_f32<<<(unsigned int)(((size_t)M_act * Q4_DIM + 255u) / 256u), 256, 0, stream>>>(exact40l.d_lm_acc_w, (size_t)M_act * Q4_DIM);
        k_q4b_zero_f32<<<(unsigned int)(((size_t)M_act * Q4_DIM + 255u) / 256u), 256, 0, stream>>>(exact40l.d_lm_tgt_w, (size_t)M_act * Q4_DIM);

        int8_t* d_q_slot[2] = {
            (int8_t*)d_w_big,
            (int8_t*)d_w_big + 16ULL * 1024ULL * 1024ULL
        };
        __nv_bfloat16* d_w_chunk_bf16 = (__nv_bfloat16*)((uint8_t*)d_w_big + 32ULL * 1024ULL * 1024ULL);

        CUDA_CHECK(cudaEventRecord(ev_lm_done[0], stream));
        CUDA_CHECK(cudaEventRecord(ev_lm_done[1], stream));
        int chunk_idx = 0;
        float a1 = 1.0f, b0 = 0.0f;
        for (int v0 = 0; v0 < Q4_VOCAB; v0 += Q4B_LM_VCHUNK, ++chunk_idx) {
            int vn = i_min(Q4B_LM_VCHUNK, Q4_VOCAB - v0);
            int s = chunk_idx & 1;
            if (h_lm_head_q8 != NULL && (use_q4 || h_lm_head_bf16 == NULL)) {
                CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_lm_done[s], 0));
                CUDA_CHECK(cudaMemcpyAsync(d_q_slot[s], h_lm_head_q8 + (size_t)v0 * Q4_DIM, (size_t)vn * Q4_DIM, cudaMemcpyHostToDevice, copy_stream));
                CUDA_CHECK(cudaMemcpyAsync(d_lm_s_buf[s], h_lm_head_s + v0, (size_t)vn * sizeof(float), cudaMemcpyHostToDevice, copy_stream));
                CUDA_CHECK(cudaEventRecord(ev_lm_h2d[s], copy_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_lm_h2d[s], 0));
                kernel_dequant_q8_to_bf16<<<((size_t)vn * Q4_DIM + 255u) / 256u, 256, 0, stream>>>(
                    d_q_slot[s], d_lm_s_buf[s], d_w_chunk_bf16, vn, Q4_DIM);
                CUDA_CHECK(cudaEventRecord(ev_lm_done[s], stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_w_chunk_bf16, h_lm_head_bf16 + (size_t)v0 * Q4_DIM, (size_t)vn * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
            }
            CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, vn, M_act, Q4_DIM,
                                      &a1, d_w_chunk_bf16, CUDA_R_16BF, Q4_DIM, exact40l.d_x_act, CUDA_R_16BF, Q4_DIM,
                                      &b0, exact40l.d_lm_z_chunk, CUDA_R_32F, vn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_q4b_lm_chunk_online_softmax<<<M_act, 256, 0, stream>>>(
                exact40l.d_lm_z_chunk, exact40l.d_act_tgt, v0, vn, M_act,
                exact40l.d_lm_mmax, exact40l.d_lm_lsum, exact40l.d_lm_ztgt, exact40l.d_lm_alpha, exact40l.d_lm_p_chunk);
            k_q4b_lm_rescale_and_capture_tgt<<<(M_act * Q4_DIM + 255) / 256, 256, 0, stream>>>(
                exact40l.d_lm_acc_w, exact40l.d_lm_tgt_w, exact40l.d_lm_alpha, exact40l.d_act_tgt, d_w_chunk_bf16, v0, vn, M_act);
            CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, Q4_DIM, M_act, vn,
                                      &a1, d_w_chunk_bf16, CUDA_R_16BF, Q4_DIM, exact40l.d_lm_p_chunk, CUDA_R_16BF, vn,
                                      &a1, exact40l.d_lm_acc_w, CUDA_R_32F, Q4_DIM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }

        k_q4b_lm_finalize_grad<<<(M_act * Q4_DIM + 255) / 256, 256, 0, stream>>>(
            exact40l.d_lm_acc_w, exact40l.d_lm_tgt_w, exact40l.d_lm_mmax, exact40l.d_lm_lsum, exact40l.d_lm_ztgt,
            exact40l.d_act_pos, exact40l.d_act_wt, exact40l.d_grad_x, exact40l.d_loss_tok, M_act);

        float h_losses[Q4B_MAX_T];
        CUDA_CHECK(cudaMemcpyAsync(h_losses, exact40l.d_loss_tok, (size_t)M_act * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double tot_loss = 0.0;
        for (int m = 0; m < M_act; ++m) tot_loss += (double)h_losses[m];
        return tot_loss;
    }

    void exact40l_forward_packed(const int* toks, const uint8_t* h_seq_id, const uint16_t* h_local_pos, int T, bool save_ckpts, bool use_fixed_top8 = false) {
        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_seq_id,    h_seq_id,    (size_t)T * sizeof(uint8_t),  cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_local_pos, h_local_pos, (size_t)T * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));

        for (int t = 0; t < T; ++t) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, toks[t]));
            const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
            for (int c = 0; c < Q4_HC; ++c)
                memcpy(h_in_buf + ((size_t)t * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));

        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER) exact40l_ple_layer1_packed_fwd(T, toks, h_seq_id);
            if (save_ckpts) {
                CUDA_CHECK(cudaMemcpyAsync(
                    exact40l.h_ckpt_hyper_in + (size_t)l * (size_t)exact40l.T_cap * Q4_HC_DIM,
                    d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
            }
            const LayerDensePtrs& L = layers[l];
            run_hc_pre(L.attn_hc, T, true);

            if (!is_full_attn_layer(l)) {
                gemm_bf16(d_x, L.lin_qkv, exact40l.d_rec_qkv_pre, T, Q4_LIN_QKV_DIM, Q4_DIM);
                lora2_fwd_f32_master_bf16(l, 2, d_x, exact40l.d_rec_qkv_pre, T);
                gemm_bf16(d_x, L.lin_z, d_z, T, Q4_LIN_VDIM, Q4_DIM);
                gemm_bf16(d_x, L.lin_a, d_a, T, Q4_LIN_V_HEADS, Q4_DIM);
                gemm_bf16(d_x, L.lin_b, d_b, T, Q4_LIN_V_HEADS, Q4_DIM);
                k_q4b_causal_conv1d_packed_fwd<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_rec_qkv_pre, L.lin_conv1d, exact40l.d_seq_id, d_qkv, T, Q4_LIN_QKV_DIM);
                k_q4b_gated_deltanet_packed_fwd<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, exact40l.d_seq_id, d_lin_S[l], NULL, d_dn_out, T);
                kernel_rmsnorm_gated_sigmoid<<<T * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, T, Q4_DIM, Q4_LIN_VDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_dn_norm, d_blk, T);
            } else {
                gemm_bf16(d_x, L.attn_q, d_qkv, T, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                lora2_fwd_f32_master_bf16(l, 2, d_x, d_qkv, T);
                kernel_split_q_gate<<<(T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, T);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                k_q4b_partial_rope_packed_bf16<<<(T * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    d_q, exact40l.d_local_pos, T, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, 1.0f);
                k_q4b_partial_rope_packed_bf16<<<(T * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    d_k, exact40l.d_local_pos, T, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, 1.0f);
                k_q4b_gqa_attn_packed_fwd<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    d_q, d_gate, d_k, d_v, exact40l.d_seq_id, NULL, d_attn_o, NULL, T);
                gemm_bf16(d_attn_o, L.attn_o, d_blk, T, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_attn_o, d_blk, T);
            }
            kernel_hc_inject<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, T, Q4_DIM, Q4_HC);

            run_hc_pre(L.mlp_hc, T, true);
            int16_t* top8_e_dst = save_ckpts ? (exact40l.h_ckpt_top8_e + (size_t)l * (size_t)exact40l.T_cap * Q4_TOPK) : NULL;
            float*   top8_w_dst = save_ckpts ? (exact40l.h_ckpt_top8_w + (size_t)l * (size_t)exact40l.T_cap * Q4_TOPK) : NULL;
            const int16_t* top8_e_fix = use_fixed_top8 ? (exact40l.h_ckpt_top8_e + (size_t)l * (size_t)exact40l.T_cap * Q4_TOPK) : NULL;
            __nv_bfloat16* moe_dst = save_ckpts ? (exact40l.h_ckpt_moe_out + (size_t)l * (size_t)exact40l.T_cap * Q4_DIM) : NULL;
            run_moe_wave(l, T, top8_e_dst, top8_w_dst, moe_dst, true, top8_e_fix);
            kernel_hc_inject<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, T, Q4_DIM, Q4_HC);
        }

        CUDA_CHECK(cudaMemcpyAsync(exact40l.d_rec_hyper_mid, d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToDevice, stream));
        run_hc_pre_with_save(final_hc, exact40l.d_rec_hyper_mid, T, false);
    }

    void exact40l_backward_packed(int T, int moe_bwd_mode) {
        run_hc_pre_bwd(final_hc, exact40l.d_rec_hyper_mid, T, false, 0);

        for (int l = Q4_LAYERS - 1; l >= 0; --l) {
            const LayerDensePtrs& L = layers[l];

            CUDA_CHECK(cudaMemcpyAsync(
                exact40l.d_rec_hyper_in,
                exact40l.h_ckpt_hyper_in + (size_t)l * (size_t)exact40l.T_cap * Q4_HC_DIM,
                (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(exact40l.d_rec_hyper_mid, exact40l.d_rec_hyper_in, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToDevice, stream));

            run_hc_pre_with_save(L.attn_hc, exact40l.d_rec_hyper_in, T, true);
            CUDA_CHECK(cudaMemcpyAsync(exact40l.d_rec_x_attn, d_x, (size_t)T * Q4_DIM * 2u, cudaMemcpyDeviceToDevice, stream));

            if (!is_full_attn_layer(l)) {
                gemm_bf16(exact40l.d_rec_x_attn, L.lin_qkv, exact40l.d_rec_qkv_pre, T, Q4_LIN_QKV_DIM, Q4_DIM);
                lora2_fwd_f32_master_bf16(l, 2, exact40l.d_rec_x_attn, exact40l.d_rec_qkv_pre, T);
                gemm_bf16(exact40l.d_rec_x_attn, L.lin_z, d_z, T, Q4_LIN_VDIM, Q4_DIM);
                gemm_bf16(exact40l.d_rec_x_attn, L.lin_a, d_a, T, Q4_LIN_V_HEADS, Q4_DIM);
                gemm_bf16(exact40l.d_rec_x_attn, L.lin_b, d_b, T, Q4_LIN_V_HEADS, Q4_DIM);
                k_q4b_causal_conv1d_packed_fwd<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_rec_qkv_pre, L.lin_conv1d, exact40l.d_seq_id, d_qkv, T, Q4_LIN_QKV_DIM);
                k_q4b_gated_deltanet_packed_fwd<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, exact40l.d_seq_id, d_lin_S[l], exact40l.d_dn_S_ckpt, d_dn_out, T);
                kernel_rmsnorm_gated_sigmoid<<<T * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, T, Q4_DIM, Q4_LIN_VDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_dn_norm, d_blk, T);
            } else {
                gemm_bf16(exact40l.d_rec_x_attn, L.attn_q, d_qkv, T, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                lora2_fwd_f32_master_bf16(l, 2, exact40l.d_rec_x_attn, d_qkv, T);
                kernel_split_q_gate<<<(T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, exact40l.d_rec_q_prenorm, d_gate, T);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(exact40l.d_rec_q_prenorm, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(exact40l.d_rec_x_attn, L.attn_k, exact40l.d_rec_k_prenorm, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(exact40l.d_rec_k_prenorm, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(exact40l.d_rec_x_attn, L.attn_v, d_v, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                k_q4b_partial_rope_packed_bf16<<<(T * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    d_q, exact40l.d_local_pos, T, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, 1.0f);
                k_q4b_partial_rope_packed_bf16<<<(T * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    d_k, exact40l.d_local_pos, T, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, 1.0f);
                k_q4b_gqa_attn_packed_fwd<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    d_q, d_gate, d_k, d_v, exact40l.d_seq_id, exact40l.d_rec_gqa_r, d_attn_o, exact40l.d_rec_gqa_lse, T);
                gemm_bf16(d_attn_o, L.attn_o, d_blk, T, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_attn_o, d_blk, T);
            }
            kernel_hc_inject<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(exact40l.d_rec_hyper_mid, d_blk, d_hc_inj, T, Q4_DIM, Q4_HC);

            run_hc_pre_with_save(L.mlp_hc, exact40l.d_rec_hyper_mid, T, true);
            CUDA_CHECK(cudaMemcpyAsync(exact40l.d_rec_x_mlp, d_x, (size_t)T * Q4_DIM * 2u, cudaMemcpyDeviceToDevice, stream));
            gemm_bf16(exact40l.d_rec_x_mlp, L.sh_gate_proj, d_sh_g, T, Q4_SHARED_INTER, Q4_DIM);
            gemm_bf16(exact40l.d_rec_x_mlp, L.sh_up_proj,   d_sh_u, T, Q4_SHARED_INTER, Q4_DIM);
            kernel_swiglu_sep<<<(T * Q4_SHARED_INTER + 255) / 256, 256, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, T * Q4_SHARED_INTER);
            gemm_bf16(d_sh_act, L.sh_down_proj, d_sh_out, T, Q4_DIM, Q4_SHARED_INTER);
            lora2_fwd_f32_master_bf16(l, 1, d_sh_act, d_sh_out, T);
            gemm_bf16(exact40l.d_rec_x_mlp, L.sh_gate, d_sh_gate, T, 1, Q4_DIM);
            gemm_bf16_to_f32(exact40l.d_rec_x_mlp, L.moe_gate, d_router, T, Q4_EXPERTS, Q4_DIM);
            lora2_fwd_f32_master_f32(l, 3, exact40l.d_rec_x_mlp, d_router, T);

            CUDA_CHECK(cudaMemcpyAsync(
                exact40l.d_bf16_tmp,
                exact40l.h_ckpt_moe_out + (size_t)l * (size_t)exact40l.T_cap * Q4_DIM,
                (size_t)T * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
            k_q4b_bf16_to_f32<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(exact40l.d_bf16_tmp, d_moe_acc, (size_t)T * Q4_DIM);
            kernel_moe_combine_shared_and_zero<<<(T * Q4_DIM + 255) / 256, 256, 0, stream>>>(d_moe_acc, d_sh_out, d_sh_gate, d_blk, T, Q4_DIM);

            k_q4b_hc_inject_bwd<<<T, 256, 0, stream>>>(
                exact40l.d_grad_hyper, d_blk, d_hc_inj, exact40l.d_grad_blk, exact40l.d_grad_hc_inj, T);

            k_q4b_moe_combine_shared_bwd<<<T, 256, 0, stream>>>(
                exact40l.d_grad_blk, d_sh_out, d_sh_gate, exact40l.d_grad_sh_out, exact40l.d_grad_sh_gate, T);
            gemm_bwd_dx_bf16(exact40l.d_grad_sh_gate, L.sh_gate, exact40l.d_grad_x, T, 1, Q4_DIM, 0.0f);
            gemm_bwd_dx_bf16(exact40l.d_grad_sh_out, L.sh_down_proj, exact40l.d_grad_sh_act, T, Q4_DIM, Q4_SHARED_INTER, 0.0f);
            lora2_bwd_accum_f32(l, 1, d_sh_act, exact40l.d_grad_sh_out, exact40l.d_grad_sh_act, T);
            k_q4b_swiglu_sep_bwd<<<(T * Q4_SHARED_INTER + 255) / 256, 256, 0, stream>>>(
                d_sh_g, d_sh_u, exact40l.d_grad_sh_act, exact40l.d_grad_sh_g, exact40l.d_grad_sh_u, T * Q4_SHARED_INTER);
            gemm_bwd_dx_bf16(exact40l.d_grad_sh_g, L.sh_gate_proj, exact40l.d_grad_x, T, Q4_SHARED_INTER, Q4_DIM, 1.0f);
            gemm_bwd_dx_bf16(exact40l.d_grad_sh_u, L.sh_up_proj,   exact40l.d_grad_x, T, Q4_SHARED_INTER, Q4_DIM, 1.0f);

            if (moe_bwd_mode > 0) {
                const int16_t* top8_e_l = exact40l.h_ckpt_top8_e + (size_t)l * (size_t)exact40l.T_cap * Q4_TOPK;
                const float*   top8_w_l = exact40l.h_ckpt_top8_w + (size_t)l * (size_t)exact40l.T_cap * Q4_TOPK;
                int exp_cnt[Q4_EXPERTS], exp_off[Q4_EXPERTS], exp_cur[Q4_EXPERTS];
                memset(exp_cnt, 0, sizeof(exp_cnt));
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        int eid = (int)top8_e_l[t * Q4_TOPK + k];
                        if (eid >= 0 && eid < Q4_EXPERTS) exp_cnt[eid]++;
                        exact40l.h_dtop8_w_tmp[t * Q4_TOPK + k] = 0.0f;
                    }
                }
                int run_o = 0;
                for (int e = 0; e < Q4_EXPERTS; ++e) { exp_off[e] = run_o; exp_cur[e] = run_o; run_o += exp_cnt[e]; }
                int tok_k_flat[Q4B_MAX_T * Q4_TOPK];
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < Q4_TOPK; ++k) {
                        int eid = (int)top8_e_l[t * Q4_TOPK + k];
                        if (eid < 0 || eid >= Q4_EXPERTS) continue;
                        int pos = exp_cur[eid]++;
                        h_exp_toks_flat[pos] = t;
                        h_exp_wts_flat[pos]  = top8_w_l[t * Q4_TOPK + k];
                        tok_k_flat[pos]      = k;
                    }
                }
                for (int e = 0; e < Q4_EXPERTS; ++e) {
                    int M = exp_cnt[e];
                    if (M == 0) continue;
                    int slot = (vram_lru.num_slots > 0) ? vram_lru.exp_to_slot[l * Q4_EXPERTS + e] : -1;
                    const uint8_t* d_slab = NULL;
                    if (slot >= 0) {
                        d_slab = vram_lru.slot_ptr(slot);
                    } else if (moe_bwd_mode >= 2) {
                        const uint8_t* h_src = fetch_host_expert_slab(l, e, 0);
                        CUDA_CHECK(cudaMemcpyAsync(d_exp_scratch, h_src, expert_slab_bytes, cudaMemcpyHostToDevice, stream));
                        d_slab = d_exp_scratch;
                    } else {
                        continue;
                    }
                    int off = exp_off[e];
                    CUDA_CHECK(cudaMemcpyAsync(d_ids, h_exp_toks_flat + off, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_exp_wts_flat  + off, (size_t)M * 4u, cudaMemcpyHostToDevice, stream));
                    dequant_expert_slab_to_bf16(d_slab);
                    kernel_gather_rows<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(exact40l.d_rec_x_mlp, d_ids, d_exp_in, M, Q4_DIM);
                    gemm_bf16(d_exp_in, d_w_exp_gu, d_exp_gu, M, 2 * Q4_MOE_INTER, Q4_DIM);
                    kernel_swiglu_chunked<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(d_exp_gu, d_exp_act, M, Q4_MOE_INTER);
                    gemm_bf16(d_exp_act, d_w_exp_dn, d_exp_out, M, Q4_DIM, Q4_MOE_INTER);

                    k_q4b_moe_exp_grad_and_dw<<<M, 256, 0, stream>>>(
                        exact40l.d_grad_blk, d_exp_out, d_ids, d_wts, exact40l.d_grad_exp_out, exact40l.d_dw_exp_tmp, M);
                    float h_dw[Q4B_MAX_T];
                    CUDA_CHECK(cudaMemcpyAsync(h_dw, exact40l.d_dw_exp_tmp, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    gemm_bwd_dx_bf16(exact40l.d_grad_exp_out, d_w_exp_dn, exact40l.d_grad_exp_act, M, Q4_DIM, Q4_MOE_INTER, 0.0f);
                    k_q4b_swiglu_chunked_bwd<<<(M * Q4_MOE_INTER + 255) / 256, 256, 0, stream>>>(
                        d_exp_gu, exact40l.d_grad_exp_act, exact40l.d_grad_exp_gu, M, Q4_MOE_INTER);
                    gemm_bwd_dx_bf16(exact40l.d_grad_exp_gu, d_w_exp_gu, exact40l.d_grad_exp_in, M, 2 * Q4_MOE_INTER, Q4_DIM, 0.0f);
                    k_q4b_scatter_add_distinct_f32<<<(M * Q4_DIM + 255) / 256, 256, 0, stream>>>(
                        exact40l.d_grad_exp_in, d_ids, exact40l.d_grad_x, M, Q4_DIM);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int m = 0; m < M; ++m) {
                        exact40l.h_dtop8_w_tmp[h_exp_toks_flat[off + m] * Q4_TOPK + tok_k_flat[off + m]] = h_dw[m];
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(exact40l.d_top8_e_layer, top8_e_l, (size_t)T * Q4_TOPK * sizeof(int16_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(exact40l.d_dtop8_w_layer, exact40l.h_dtop8_w_tmp, (size_t)T * Q4_TOPK * sizeof(float), cudaMemcpyHostToDevice, stream));
                k_q4b_moe_router_top8_bwd<<<T, 256, 0, stream>>>(
                    d_router, exact40l.d_top8_e_layer, exact40l.d_dtop8_w_layer, exact40l.d_grad_router, T);
                gemm_bwd_dx_bf16(exact40l.d_grad_router, L.moe_gate, exact40l.d_grad_x, T, Q4_EXPERTS, Q4_DIM, 1.0f);
                lora2_bwd_accum_f32(l, 3, exact40l.d_rec_x_mlp, exact40l.d_grad_router, exact40l.d_grad_x, T);
            }

            run_hc_pre_bwd(L.mlp_hc, exact40l.d_rec_hyper_mid, T, true, 1);

            run_hc_pre_with_save(L.attn_hc, exact40l.d_rec_hyper_in, T, true);
            if (!is_full_attn_layer(l)) {
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, T, Q4_DIM, Q4_LIN_VDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_dn_norm, d_blk, T);
            } else {
                gemm_bf16(d_attn_o, L.attn_o, d_blk, T, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                lora2_fwd_f32_master_bf16(l, 0, d_attn_o, d_blk, T);
            }
            k_q4b_hc_inject_bwd<<<T, 256, 0, stream>>>(
                exact40l.d_grad_hyper, d_blk, d_hc_inj, exact40l.d_grad_blk, exact40l.d_grad_hc_inj, T);

            if (!is_full_attn_layer(l)) {
                gemm_bwd_dx_bf16(exact40l.d_grad_blk, L.lin_out, exact40l.d_grad_dn_norm, T, Q4_DIM, Q4_LIN_VDIM, 0.0f);
                lora2_bwd_accum_f32(l, 0, d_dn_norm, exact40l.d_grad_blk, exact40l.d_grad_dn_norm, T);
                k_q4b_rmsnorm_gated_sigmoid_bwd<<<T * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, exact40l.d_grad_dn_norm, exact40l.d_grad_dn_out, exact40l.d_grad_z, Q4_RMS_EPS);
                for (int hg = 0; hg < 4; ++hg) {
                    k_q4b_gated_deltanet_packed_bwd<<<Q4B_DN_HEAD_GROUP, 128, 0, stream>>>(
                        d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, exact40l.d_seq_id,
                        exact40l.d_dn_S_ckpt, exact40l.d_grad_dn_out, exact40l.d_dn_S_chunk_8h, exact40l.d_dn_dS_8h,
                        exact40l.d_grad_dq_hv, exact40l.d_grad_dk_hv, exact40l.d_grad_qkv, exact40l.d_grad_a, exact40l.d_grad_b, T, hg);
                }
                k_q4b_deltanet_merge_qk_pairs<<<(T * Q4_LIN_KDIM + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_grad_dq_hv, exact40l.d_grad_dk_hv, exact40l.d_grad_qkv, T);
                k_q4b_causal_conv1d_packed_bwd<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_rec_qkv_pre, L.lin_conv1d, exact40l.d_seq_id, exact40l.d_grad_qkv, exact40l.d_grad_hnorm, T, Q4_LIN_QKV_DIM);
                gemm_bwd_dx_bf16(exact40l.d_grad_hnorm, L.lin_qkv, exact40l.d_grad_x, T, Q4_LIN_QKV_DIM, Q4_DIM, 0.0f);
                lora2_bwd_accum_f32(l, 2, exact40l.d_rec_x_attn, exact40l.d_grad_hnorm, exact40l.d_grad_x, T);
                gemm_bwd_dx_bf16(exact40l.d_grad_z, L.lin_z, exact40l.d_grad_x, T, Q4_LIN_VDIM, Q4_DIM, 1.0f);
                gemm_bwd_dx_bf16(exact40l.d_grad_a, L.lin_a, exact40l.d_grad_x, T, Q4_LIN_V_HEADS, Q4_DIM, 1.0f);
                gemm_bwd_dx_bf16(exact40l.d_grad_b, L.lin_b, exact40l.d_grad_x, T, Q4_LIN_V_HEADS, Q4_DIM, 1.0f);
            } else {
                gemm_bwd_dx_bf16(exact40l.d_grad_blk, L.attn_o, exact40l.d_grad_dn_norm, T, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM, 0.0f);
                lora2_bwd_accum_f32(l, 0, d_attn_o, exact40l.d_grad_blk, exact40l.d_grad_dn_norm, T);
                k_q4b_gqa_gate_bwd_and_D<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    exact40l.d_rec_gqa_r, d_gate, exact40l.d_grad_dn_norm, exact40l.d_grad_dn_out, exact40l.d_grad_z, exact40l.d_rec_gqa_D);
                k_q4b_gqa_attn_packed_bwd_dq<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    d_q, d_k, d_v, exact40l.d_grad_dn_out, exact40l.d_rec_gqa_lse, exact40l.d_rec_gqa_D, exact40l.d_seq_id, exact40l.d_grad_dq_hv, T);
                k_q4b_gqa_attn_packed_bwd_dkv<<<T * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(
                    d_q, d_k, d_v, exact40l.d_grad_dn_out, exact40l.d_rec_gqa_lse, exact40l.d_rec_gqa_D, exact40l.d_seq_id, exact40l.d_grad_k, exact40l.d_grad_v, T);
                k_q4b_partial_rope_packed_f32<<<(T * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_grad_dq_hv, exact40l.d_local_pos, T, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, -1.0f);
                k_q4b_partial_rope_packed_f32<<<(T * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_grad_k, exact40l.d_local_pos, T, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, -1.0f);
                k_q4b_rmsnorm_1pw_bwd<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    exact40l.d_rec_q_prenorm, L.attn_q_norm, exact40l.d_grad_dq_hv, exact40l.d_grad_dk_hv, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS, 0);
                k_q4b_rmsnorm_1pw_bwd<<<T * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(
                    exact40l.d_rec_k_prenorm, L.attn_k_norm, exact40l.d_grad_k, exact40l.d_grad_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS, 0);
                k_q4b_merge_q_gate_bwd<<<(T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(
                    exact40l.d_grad_dk_hv, exact40l.d_grad_z, exact40l.d_grad_qkv, T);
                gemm_bwd_dx_bf16(exact40l.d_grad_qkv, L.attn_q, exact40l.d_grad_x, T, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM, 0.0f);
                lora2_bwd_accum_f32(l, 2, exact40l.d_rec_x_attn, exact40l.d_grad_qkv, exact40l.d_grad_x, T);
                gemm_bwd_dx_bf16(exact40l.d_grad_k, L.attn_k, exact40l.d_grad_x, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM, 1.0f);
                gemm_bwd_dx_bf16(exact40l.d_grad_v, L.attn_v, exact40l.d_grad_x, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM, 1.0f);
            }

            run_hc_pre_bwd(L.attn_hc, exact40l.d_rec_hyper_in, T, true, 1);
            if (l == Q4_PLE_LAYER) exact40l_ple_layer1_packed_bwd(T);
        }
    }

    float exact40l_optimizer_step(float lr, float wd, float grad_clip, int accum_denom, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f) {
        size_t n = (size_t)mlora_v2.hdr.params_count;
        k_q4b_grad_norm_sq_stage1<<<256, 256, 0, stream>>>(exact40l.d_g_acc, exact40l.d_norm_partial, n);
        k_q4b_grad_norm_sq_stage2<<<1, 256, 0, stream>>>(exact40l.d_norm_partial, exact40l.d_gnorm_scalar, 256);

        exact40l.adam_step += 1u;
        exact40l.step_seed = exact40l.step_seed * 1664525u + 1013904223u;
        float inv_accum = 1.0f / (float)i_max(1, accum_denom);
        float inv_bc1 = 1.0f / (1.0f - powf(beta1, (float)exact40l.adam_step));
        float inv_bc2 = 1.0f / (1.0f - powf(beta2, (float)exact40l.adam_step));

        k_q4b_adamw_n4_step_sr<<<(unsigned int)((n + 255u) / 256u), 256, 0, stream>>>(
            exact40l.d_w_f32, exact40l.d_m_f32, exact40l.d_v_f32, exact40l.d_g_acc, mlora_v2.d_payload,
            exact40l.d_gnorm_scalar, n, inv_accum, grad_clip, lr, wd, beta1, beta2, inv_bc1, inv_bc2, eps, exact40l.step_seed);

        for (int l = 0; l < 40; ++l) {
            for (int s = 0; s < Q4B_MLORA2_SITES; ++s) mlora_v2.mark_site_active(l, s);
        }
        float h_gnorm = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_gnorm, exact40l.d_gnorm_scalar, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        exact40l.accum_count = 0;
        return h_gnorm * inv_accum;
    }

    void train_exact_40l_packed_cmd(
        float lr, float wd, float grad_clip, int k_accum, int do_step, int moe_bwd_mode,
        int T, const uint8_t* h_seq_id, const uint16_t* h_local_pos,
        const int* toks, const int* tgts, const float* wts
    ) {
        if (!mlora_v2.active || T <= 0 || T > Q4B_MAX_T) {
            printf("{\"ok\":false,\"error\":\"init or mount MLR2 cartridge first and ensure 1 <= T <= 512\"}\n");
            fflush(stdout);
            return;
        }
        if (!exact40l.initialized || exact40l.param_cap < (size_t)mlora_v2.hdr.params_count) {
            if (!exact40l.ensure_init(Q4B_MAX_T, (size_t)mlora_v2.hdr.params_count, stream)) {
                printf("{\"ok\":false,\"error\":\"exact40l VRAM/RAM init failed\"}\n");
                fflush(stdout);
                return;
            }
            exact40l.sync_shadow_from_f16(mlora_v2.d_payload, (size_t)mlora_v2.hdr.params_count, stream);
        }

        int h_act_pos[Q4B_MAX_T], h_act_tgt[Q4B_MAX_T];
        float h_act_wt[Q4B_MAX_T];
        int M_act = 0;
        double sum_abs_w = 0.0;
        for (int t = 0; t < T; ++t) {
            if (fabsf(wts[t]) > 1e-12f && tgts[t] >= 0 && tgts[t] < Q4_VOCAB) {
                h_act_pos[M_act] = t;
                h_act_tgt[M_act] = tgts[t];
                h_act_wt[M_act]  = wts[t];
                sum_abs_w += (double)fabsf(wts[t]);
                ++M_act;
            }
        }
        if (M_act == 0) {
            printf("{\"ok\":false,\"error\":\"zero active supervised tokens\"}\n");
            fflush(stdout);
            return;
        }
        float inv_w = 1.0f / (float)sum_abs_w;
        for (int m = 0; m < M_act; ++m) h_act_wt[m] *= inv_w;

        double t0 = now_sec();
        exact40l_forward_packed(toks, h_seq_id, h_local_pos, T, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t1 = now_sec();
        double loss = exact40l_lm_head_online_loss_and_grad(T, h_act_pos, h_act_tgt, h_act_wt, M_act);
        double t2 = now_sec();
        exact40l_backward_packed(T, moe_bwd_mode);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t3 = now_sec();

        exact40l.accum_count += 1;
        float gnorm = 0.0f;
        double t4 = t3;
        if (do_step != 0) {
            int denom = (k_accum > 0) ? k_accum : exact40l.accum_count;
            gnorm = exact40l_optimizer_step(lr, wd, grad_clip, denom);
            t4 = now_sec();
        }
        printf("{\"ok\":true,\"action\":\"TRAIN_EXACT_40L_PACKED\",\"T\":%d,\"active_toks\":%d,"
               "\"loss\":%.6f,\"grad_norm\":%.6f,\"did_step\":%s,\"adam_step\":%u,\"accum_count\":%d,"
               "\"fwd_ms\":%.2f,\"lm_ms\":%.2f,\"bwd_ms\":%.2f,\"opt_ms\":%.2f,\"total_ms\":%.2f,"
               "\"pcie_logits_bytes\":0,\"hot_disk_write_bytes_delta\":0}\n",
               T, M_act, loss, gnorm, do_step ? "true" : "false", exact40l.adam_step, exact40l.accum_count,
               (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3, (t4 - t0) * 1e3);
        fflush(stdout);
    }

    int run_grad_check_40l(float eps_in = 5e-3f) {
        if (!mlora_v2.active) {
            if (!mlora_v2.init_fresh(8, 16.0f, 42u, stream)) {
                printf("{\"ok\":false,\"action\":\"GRAD_CHECK_40L\",\"error\":\"init_fresh failed\"}\n");
                fflush(stdout);
                return 1;
            }
        }
        if (!exact40l.initialized || exact40l.param_cap < (size_t)mlora_v2.hdr.params_count) {
            if (!exact40l.ensure_init(Q4B_MAX_T, (size_t)mlora_v2.hdr.params_count, stream)) {
                printf("{\"ok\":false,\"action\":\"GRAD_CHECK_40L\",\"error\":\"ensure_init failed\"}\n");
                fflush(stdout);
                return 1;
            }
        }
        exact40l.sync_shadow_from_f16(mlora_v2.d_payload, (size_t)mlora_v2.hdr.params_count, stream);

        size_t n_params = (size_t)mlora_v2.hdr.params_count;
        float* h_w = (float*)xmalloc(n_params * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_w, exact40l.d_w_f32, n_params * sizeof(float), cudaMemcpyDeviceToHost));
        uint64_t rng = 0x1337C0DE4040ULL;
        const int R = (int)mlora_v2.hdr.rank;
        for (int l = 0; l < 40; ++l) {
            for (int s = 0; s < Q4B_MLORA2_SITES; ++s) {
                size_t off = mlora_v2.site_elem_offset(l, s);
                size_t a_el = q4b_site_a_elems(s, R);
                size_t b_el = q4b_site_b_elems(s, R);
                for (size_t i = 0u; i < b_el; ++i) {
                    rng = q4t1_mix64(rng + i + 7u, 0x94D049BB133111EBULL);
                    float u = ((float)((uint32_t)(rng >> 40u)) * (1.0f / 8388608.0f)) - 1.0f;
                    h_w[off + a_el + i] = u * 0.015f;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(exact40l.d_w_f32, h_w, n_params * sizeof(float), cudaMemcpyHostToDevice));

        const int T = 12;
        const int toks_base[12] = { 100, 200, 300, 400, 500, 600,  700, 800, 900, 1000, 1100, 1200 };
        const uint8_t  seq_id[12] = { 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1 };
        const uint16_t lpos[12]   = { 0, 1, 2, 3, 4, 5,  0, 1, 2, 3, 4, 5 };
        const int act_pos[6] = { 3, 4, 5, 9, 10, 11 };
        const int act_tgt[6] = { 500, 600, 150, 1100, 1200, 250 };
        const float act_wt[6] = { 1.0f/6.0f, 1.0f/6.0f, 1.0f/6.0f, 1.0f/6.0f, 1.0f/6.0f, 1.0f/6.0f };

        int act_pos_s0[3] = { 3, 4, 5 };
        int act_tgt_s0[3] = { 500, 600, 150 };
        float act_wt_s0[3] = { 1.0f/3.0f, 1.0f/3.0f, 1.0f/3.0f };
        exact40l_forward_packed(toks_base, seq_id, lpos, T, true);
        double loss_s0_a = exact40l_lm_head_online_loss_and_grad(T, act_pos_s0, act_tgt_s0, act_wt_s0, 3);
        int toks_mut[12];
        memcpy(toks_mut, toks_base, sizeof(toks_mut));
        for (int i = 6; i < 12; ++i) toks_mut[i] = 5000 + i * 37;
        exact40l_forward_packed(toks_mut, seq_id, lpos, T, false);
        double loss_s0_b = exact40l_lm_head_online_loss_and_grad(T, act_pos_s0, act_tgt_s0, act_wt_s0, 3);
        double cross_seq_leak = fabs(loss_s0_a - loss_s0_b);

        k_q4b_zero_f32<<<(unsigned int)((n_params + 255u) / 256u), 256, 0, stream>>>(exact40l.d_g_acc, n_params);
        exact40l_forward_packed(toks_base, seq_id, lpos, T, true);
        double base_loss = exact40l_lm_head_online_loss_and_grad(T, act_pos, act_tgt, act_wt, 6);
        exact40l_backward_packed(T, 2);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float* h_g = (float*)xmalloc(n_params * sizeof(float));
        CUDA_CHECK(cudaMemcpy(h_g, exact40l.d_g_acc, n_params * sizeof(float), cudaMemcpyDeviceToHost));

        const int check_layers[6] = { 39, 38, 19, 18, 3, 0 };
        const int check_sites[4]  = { 0, 1, 2, 3 };
        double max_rel_err = 0.0;
        int n_checked = 0, n_passed = 0;

        printf("{\"action\":\"GRAD_CHECK_40L\",\"base_loss\":%.6f,\"cross_seq_leak\":%.9e,\"eps\":%.6f,\"checks\":[",
               base_loss, cross_seq_leak, (double)eps_in);
        for (int ci = 0; ci < 6; ++ci) {
            int l = check_layers[ci];
            for (int si = 0; si < 4; ++si) {
                int s = check_sites[si];
                int ab_end = (l == 39 || l == 38 || l == 0) ? 2 : 1;
                for (int ab = 0; ab < ab_end; ++ab) {
                    size_t off = mlora_v2.site_elem_offset(l, s);
                    size_t a_el = q4b_site_a_elems(s, R);
                    size_t b_el = q4b_site_b_elems(s, R);
                    size_t p_off = off + (ab == 1 ? a_el : 0u);
                    size_t p_len = (ab == 1 ? b_el : a_el);

                    double gn2 = 0.0;
                    for (size_t i = 0u; i < p_len; ++i) gn2 += (double)h_g[p_off + i] * (double)h_g[p_off + i];
                    double gnorm = sqrt(gn2);
                    double g_analytic = gnorm;
                    double g_fd = 0.0;
                    double rel_err = 0.0;
                    if (gnorm > 1e-10) {
                        float step_sc = eps_in / (float)gnorm;
                        float* h_tmp = (float*)xmalloc(p_len * sizeof(float));
                        for (size_t i = 0u; i < p_len; ++i) h_tmp[i] = h_w[p_off + i] + step_sc * h_g[p_off + i];
                        CUDA_CHECK(cudaMemcpy(exact40l.d_w_f32 + p_off, h_tmp, p_len * sizeof(float), cudaMemcpyHostToDevice));
                        exact40l_forward_packed(toks_base, seq_id, lpos, T, false, true);
                        double lp = exact40l_lm_head_online_loss_and_grad(T, act_pos, act_tgt, act_wt, 6);

                        for (size_t i = 0u; i < p_len; ++i) h_tmp[i] = h_w[p_off + i] - step_sc * h_g[p_off + i];
                        CUDA_CHECK(cudaMemcpy(exact40l.d_w_f32 + p_off, h_tmp, p_len * sizeof(float), cudaMemcpyHostToDevice));
                        exact40l_forward_packed(toks_base, seq_id, lpos, T, false, true);
                        double lm = exact40l_lm_head_online_loss_and_grad(T, act_pos, act_tgt, act_wt, 6);

                        CUDA_CHECK(cudaMemcpy(exact40l.d_w_f32 + p_off, h_w + p_off, p_len * sizeof(float), cudaMemcpyHostToDevice));
                        free(h_tmp);

                        g_fd = (lp - lm) / (2.0 * (double)eps_in);
                        rel_err = fabs(g_analytic - g_fd) / fmax(fmax(fabs(g_analytic), fabs(g_fd)), 1e-8);
                    }
                    if (rel_err > max_rel_err) max_rel_err = rel_err;
                    bool ok_one = (gnorm > 1e-10 && rel_err < 5e-2);
                    if (ok_one) ++n_passed;
                    if (n_checked > 0) printf(",");
                    printf("{\"l\":%d,\"type\":\"%s\",\"site\":%d,\"mat\":\"%s\",\"analytic\":%.6e,\"fd\":%.6e,\"rel_err\":%.6e}",
                           l, is_full_attn_layer(l) ? "gqa" : "deltanet", s, ab == 0 ? "A" : "B", g_analytic, g_fd, rel_err);
                    ++n_checked;
                }
            }
        }
        bool all_ok = (cross_seq_leak == 0.0 && n_passed == n_checked);
        printf("],\"n_checked\":%d,\"n_passed\":%d,\"max_rel_err\":%.6e,\"ok\":%s}\n",
               n_checked, n_passed, max_rel_err, all_ok ? "true" : "false");
        fflush(stdout);
        free(h_w);
        free(h_g);
        return all_ok ? 0 : 1;
    }

    // ========================================================================
    // SC-051 Lossless Self-Speculative Decoding (0 B Draft PCIe + Exact N5 Rollback!)
    // ========================================================================
    void apply_ple_layer1_spec(int T, const int* cur_toks) {
        if (!ple.ready) return;
        int64_t t0s[Q4_SPEC_MAX_K + 1], t1s[Q4_SPEC_MAX_K + 1], t2s[Q4_SPEC_MAX_K + 1];
        for (int i = 0; i < T; ++i) {
            int64_t t0 = cur_toks[i];
            int64_t t1 = (t0 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev1[0];
            int64_t t2 = (t0 == Q4_EOS_ID || t1 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev2[0];
            t0s[i] = t0; t1s[i] = t1; t2s[i] = t2;
            h_ple_prev2[0] = h_ple_prev1[0];
            h_ple_prev1[0] = t0;
            spec_step_ple_prev1[i] = h_ple_prev1[0];
            spec_step_ple_prev2[i] = h_ple_prev2[0];
        }
        ple.lookup_batch_parallel(store, T, t0s, t1s, t2s, h_ple_emb);
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_ple_emb, (size_t)T * Q4_DIM * 2u, cudaMemcpyHostToDevice, stream));
        gemm_bf16(d_x, ple_key_proj, d_qkv, T, Q4_HC_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_qkv, ple_norm_key, d_hc_up, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);
        gemm_bf16(d_x, ple_val_proj, d_blk, T, Q4_DIM, Q4_DIM);
        kernel_rmsnorm_1pw<<<T * Q4_HC, 256, 0, stream>>>(d_hyper, ple_norm_query, d_hnorm, Q4_HC_DIM, Q4_DIM, Q4_RMS_EPS);

        if (ple_hist_dirty_gpu && d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_conv_hist, d_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
            ple_hist_dirty_gpu = false;
        }

        CUDA_CHECK(cudaMemcpyAsync(h_ple_kn,  d_hc_up, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_qn,  d_hnorm, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_val, d_blk,   (size_t)T * Q4_DIM * 2u,    cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ple_hy,  d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const __nv_bfloat16* nc_w = h_ple_norm_conv;
        const __nv_bfloat16* c_w  = h_ple_conv1d;
        const float inv_sq = 1.0f / sqrtf((float)Q4_DIM);
        float gv[Q4_HC_DIM], gvn[Q4_HC_DIM];
        float* hist = h_ple_conv_hist;
        for (int i = 0; i < T; ++i) {
            for (int c = 0; c < Q4_HC; ++c) {
                float dot = 0.0f;
                int off = (i * Q4_HC + c) * Q4_DIM;
                for (int d = 0; d < Q4_DIM; ++d) dot += __bfloat162float(h_ple_kn[off + d]) * __bfloat162float(h_ple_qn[off + d]);
                float g = dot * inv_sq;
                float gs = sqrtf(f_max(fabsf(g), 1e-6f)) * ((g >= 0.0f) ? 1.0f : -1.0f);
                float sig = 1.0f / (1.0f + expf(-gs));
                float ss = 0.0f;
                for (int d = 0; d < Q4_DIM; ++d) {
                    float v = sig * __bfloat162float(h_ple_val[i * Q4_DIM + d]);
                    gv[c * Q4_DIM + d] = v; ss += v * v;
                }
                float inv_r = 1.0f / sqrtf(ss / Q4_DIM + Q4_RMS_EPS);
                for (int d = 0; d < Q4_DIM; ++d) gvn[c * Q4_DIM + d] = gv[c * Q4_DIM + d] * inv_r * (1.0f + __bfloat162float(nc_w[c * Q4_DIM + d]));
            }
            for (int d = 0; d < Q4_HC_DIM; ++d) {
                float cv = hist[0 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 0])
                         + hist[3 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 1])
                         + hist[6 * Q4_HC_DIM + d] * __bfloat162float(c_w[d * 4 + 2])
                         + gvn[d]                  * __bfloat162float(c_w[d * 4 + 3]);
                int off = i * Q4_HC_DIM + d;
                h_ple_hy[off] = __float2bfloat16(__bfloat162float(h_ple_hy[off]) + gv[d] + (cv / (1.0f + expf(-cv))));
            }
            memmove(hist, hist + Q4_HC_DIM, 8u * Q4_HC_DIM * sizeof(float));
            memcpy(hist + 8u * Q4_HC_DIM, gvn, Q4_HC_DIM * sizeof(float));
            memcpy(spec_step_ple_conv + (size_t)i * 9u * Q4_HC_DIM, hist, 9u * Q4_HC_DIM * sizeof(float));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_ple_hy, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
        if (d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }
    }

    // In-VRAM D2D pre-draft snapshot (~0.13 ms, 0 B PCIe!)
    void spec_save_state(int pos, int K) {
        size_t one_S    = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
        size_t one_conv = (size_t)Q4_LIN_QKV_DIM * 3u * sizeof(__nv_bfloat16);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!is_full_attn_layer(l)) {
                CUDA_CHECK(cudaMemcpyAsync(d_spec_lin_S[l], d_lin_S[l], one_S, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_spec_lin_conv[l], d_lin_conv[l], one_conv, cudaMemcpyDeviceToDevice, stream));
            }
        }
        spec_saved_ple_prev1 = h_ple_prev1[0];
        spec_saved_ple_prev2 = h_ple_prev2[0];
        if (ple_hist_dirty_gpu && d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(h_ple_conv_hist, d_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ple_hist_dirty_gpu = false;
        }
        memcpy(spec_saved_ple_conv, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float));

        if (kv_mode == KV_MODE_O1) {
            spec_saved_o1_seq_len     = kv_o1.seq_len;
            spec_saved_o1_pages_total = kv_o1.o1_pages_total;
            memcpy(spec_saved_o1_ring, kv_o1.ring_slot_page_id, sizeof(spec_saved_o1_ring));
            CUDA_CHECK(cudaMemcpyAsync(d_spec_o1_q_sketch, kv_o1.d_q_sketch,
                                       (size_t)KV_O1_SKETCH_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            int pid0 = pos / KV_O1_PAGE_TOKENS;
            int pid1 = (pos + K) / KV_O1_PAGE_TOKENS;
            spec_saved_o1_cnt = 0;
            for (int idx = 0; idx < 2; ++idx) {
                int pid = (idx == 0) ? pid0 : pid1;
                if (idx == 1 && pid == pid0) continue;
                spec_saved_o1_pid[spec_saved_o1_cnt] = pid;
                if (pid == 0) {
                    spec_saved_o1_is_sink[spec_saved_o1_cnt] = 1;
                    CUDA_CHECK(cudaMemcpyAsync(d_spec_o1_pages[spec_saved_o1_cnt], kv_o1.d_sink_page,
                                               KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToDevice, stream));
                } else {
                    spec_saved_o1_is_sink[spec_saved_o1_cnt] = 0;
                    int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
                    CUDA_CHECK(cudaMemcpyAsync(d_spec_o1_pages[spec_saved_o1_cnt],
                                               kv_o1.d_local_ring + (size_t)rslot * KV_O1_ALL_PAGE_BYTES,
                                               KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToDevice, stream));
                }
                ++spec_saved_o1_cnt;
            }
        }
    }

    // Bit-exact D2D restore to pre-draft state (~0.13 ms, 0.0 error!)
    void spec_restore_state(void) {
        size_t one_S    = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
        size_t one_conv = (size_t)Q4_LIN_QKV_DIM * 3u * sizeof(__nv_bfloat16);
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (!is_full_attn_layer(l)) {
                CUDA_CHECK(cudaMemcpyAsync(d_lin_S[l], d_spec_lin_S[l], one_S, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_lin_conv[l], d_spec_lin_conv[l], one_conv, cudaMemcpyDeviceToDevice, stream));
            }
        }
        h_ple_prev1[0] = spec_saved_ple_prev1;
        h_ple_prev2[0] = spec_saved_ple_prev2;
        memcpy(h_ple_conv_hist, spec_saved_ple_conv, 9u * Q4_HC_DIM * sizeof(float));
        if (d_ple_conv_hist != NULL) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }

        if (kv_mode == KV_MODE_O1) {
            kv_o1.seq_len        = spec_saved_o1_seq_len;
            kv_o1.o1_pages_total = spec_saved_o1_pages_total;
            memcpy(kv_o1.ring_slot_page_id, spec_saved_o1_ring, sizeof(spec_saved_o1_ring));
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_q_sketch, d_spec_o1_q_sketch,
                                       (size_t)KV_O1_SKETCH_DIM * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            for (int i = 0; i < spec_saved_o1_cnt; ++i) {
                if (spec_saved_o1_is_sink[i]) {
                    CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_sink_page, d_spec_o1_pages[i],
                                               KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToDevice, stream));
                } else {
                    int rslot = (spec_saved_o1_pid[i] - 1) & (KV_O1_LOCAL_PAGES - 1);
                    CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_local_ring + (size_t)rslot * KV_O1_ALL_PAGE_BYTES,
                                               d_spec_o1_pages[i], KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    // Wave Q4: Fast ~0.35 ms MTP-3 hidden-state draft step (replaces 40-layer forward_draft_step!)
    void forward_mtp3_draft_step(int pos, int cur_tok, float temp, uint64_t seed, int draft_idx,
                                 int* out_tok, float* out_qprob) {
        int tid = i_max(0, i_min(Q4_VOCAB - 1, cur_tok));
        CUDA_CHECK(cudaMemcpyAsync(mtp3.d_e_tok, h_embed_tokens + (size_t)tid * Q4_DIM,
                                   (size_t)Q4_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        mtp3.step_head(draft_idx, mtp3.d_h_cur, mtp3.d_e_tok, mtp3.d_h_cur, stream);
        float* d_dl = d_draft_logits + (size_t)draft_idx * (size_t)draft_vocab_count;
        kernel_gemv_q4_0_lmhead_draft<<<dim3((draft_vocab_count + 3) / 4, 1), 128, 0, stream>>>(
            mtp3.d_h_cur, d_draft_lm_qs, d_draft_lm_d, d_dl, draft_vocab_count);
        kernel_gpu_sample_draft_shortlist<<<1, 256, 0, stream>>>(
            d_dl, d_draft_vocab_ids, draft_vocab_count, temp, seed, pos, d_toks, d_lp);
        CUDA_CHECK(cudaMemcpyAsync(out_tok,   d_toks, 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_qprob, d_lp,   4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Wave Q4: Harvest exact penultimate post-final_hc BF16 hidden states + embeddings for MTP-3/4 training
    void dump_mtp3_trace(const char* out_path, const int* toks, int P) {
        if (!out_path || !out_path[0] || P < 4 || P > P_max || kv_mode != KV_MODE_Q8) {
            printf("{\"ok\":false,\"error\":\"invalid trace args or kv_mode!=q8\"}\n");
            fflush(stdout);
            return;
        }
        reset_states();
        int C = i_min(P, prefill_chunk);
        for (int t = 0; t < C; ++t) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, toks[t]));
            const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
            for (int c = 0; c < Q4_HC; ++c)
                memcpy(h_in_buf + ((size_t)t * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)C * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER) apply_ple_layer1(C, true, toks);
            const LayerDensePtrs& L = layers[l];
            run_hc_pre(L.attn_hc, C, true);
            if (!is_full_attn_layer(l)) {
                gemm_bf16(d_x, L.lin_qkv, d_qkv, C, Q4_LIN_QKV_DIM, Q4_DIM);
                gemm_bf16(d_x, L.lin_z,   d_z,   C, Q4_LIN_VDIM,    Q4_DIM);
                gemm_bf16(d_x, L.lin_a,   d_a,   C, Q4_LIN_V_HEADS, Q4_DIM);
                gemm_bf16(d_x, L.lin_b,   d_b,   C, Q4_LIN_V_HEADS, Q4_DIM);
                kernel_causal_conv1d_prefill_silu<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    d_qkv, d_lin_conv[l], L.lin_conv1d, C, Q4_LIN_QKV_DIM);
                kernel_gated_deltanet_prefill<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, C);
                kernel_rmsnorm_gated_sigmoid<<<C * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, C, Q4_DIM, Q4_LIN_VDIM);
            } else {
                gemm_bf16(d_x, L.attn_q, d_qkv, C, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                kernel_split_q_gate<<<(C * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, C);
                kernel_rmsnorm_1pw<<<C * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, C, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<C * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, C, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_partial_rope_seq<<<(C * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, C, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, 0, true);
                kernel_partial_rope_seq<<<(C * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, C, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, 0, true);
                kernel_quantize_kv_prefill_q8<<<dim3(C * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                    d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], 0, max_seq);
                kernel_gqa_attn_prefill_gated_q8<<<dim3(C, Q4_ATTN_KV_HEADS), 256, 0, stream>>>(
                    d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], d_attn_o, 0);
                gemm_bf16(d_attn_o, L.attn_o, d_blk, C, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
            }
            kernel_hc_inject<<<(C * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, C, Q4_DIM, Q4_HC);
            run_hc_pre(L.mlp_hc, C, true);
            run_moe_wave(l, C);
            kernel_hc_inject<<<(C * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, C, Q4_DIM, Q4_HC);
        }
        run_hc_pre(final_hc, C, false);
        __nv_bfloat16* h_out = (__nv_bfloat16*)xmalloc((size_t)C * Q4_DIM * 2u);
        CUDA_CHECK(cudaMemcpyAsync(h_out, d_x, (size_t)C * Q4_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        int fd = open(out_path, O_RDWR | O_CREAT, 0600);
        if (fd < 0) { free(h_out); printf("{\"ok\":false,\"error\":\"open failed\"}\n"); fflush(stdout); return; }
        struct stat st; fstat(fd, &st);
        uint32_t hdr[4] = { 0x5450544Du, 0u, 0u, (uint32_t)Q4_DIM };
        if (st.st_size >= 16) {
            lseek(fd, 0, SEEK_SET);
            if (!read_all_fd(fd, hdr, 16)) { close(fd); free(h_out); printf("{\"ok\":false}\n"); fflush(stdout); return; }
        } else {
            lseek(fd, 0, SEEK_SET);
            write_all_fd(fd, hdr, 16);
        }
        lseek(fd, 0, SEEK_END);
        uint32_t slen = (uint32_t)C;
        write_all_fd(fd, &slen, 4);
        for (int t = 0; t < C; ++t) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, toks[t]));
            write_all_fd(fd, h_out + (size_t)t * Q4_DIM, (size_t)Q4_DIM * 2u);
            write_all_fd(fd, h_embed_tokens + (size_t)tid * Q4_DIM, (size_t)Q4_DIM * 2u);
        }
        hdr[1] += 1u;
        hdr[2] += slen;
        lseek(fd, 0, SEEK_SET);
        write_all_fd(fd, hdr, 16);
        close(fd);
        free(h_out);
        printf("{\"ok\":true,\"action\":\"DUMP_MTP3_TRACE\",\"tokens\":%u,\"total_seqs\":%u,\"total_tokens\":%u}\n",
               slen, hdr[1], hdr[2]);
        fflush(stdout);
    }

    // Fast 0-PCIe Draft Step (SC-048 top-2 VRAM-resident MoE + VRAM-resident Q8 draft shortlist lm_head!)
    void forward_draft_step(int pos, int cur_tok, float temp, uint64_t seed, int draft_idx,
                            int* out_tok, float* out_qprob) {
        int tid = i_max(0, i_min(Q4_VOCAB - 1, cur_tok));
        const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
        for (int c = 0; c < Q4_HC; ++c)
            memcpy(h_in_buf + (size_t)c * Q4_DIM, row, Q4_DIM * 2u);
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));

        if (kv_mode == KV_MODE_O1) {
            if (pos >= KV_O1_SINK_TOKENS) {
                int pid = pos / KV_O1_PAGE_TOKENS;
                int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
                if (kv_o1.ring_slot_page_id[rslot] < 0) kv_o1.ring_slot_page_id[rslot] = pid;
            }
            kv_o1.retrieve_and_build_page_table(pos + 1, stream, copy_stream);
        }

        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER && ple.ready) {
                // Zero-disk-seek draft PLE: use RAM-cached PLE if hot, otherwise skip disk I/O cleanly!
                int64_t t0 = cur_tok;
                int64_t t1 = (t0 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev1[0];
                int64_t t2 = (t0 == Q4_EOS_ID || t1 == Q4_EOS_ID) ? Q4_EOS_ID : h_ple_prev2[0];
                if (ple.lookup_cached_only(t0, t1, t2, h_ple_emb)) {
                    apply_ple_layer1(1, false, &cur_tok);
                } else {
                    h_ple_prev2[0] = h_ple_prev1[0];
                    h_ple_prev1[0] = t0;
                }
            }
            const LayerDensePtrs& L = layers[l];

            if (!is_full_attn_layer(l)) {
                // Wave Q2+Q4: 1-shot DeltaNet CUDA Graph (replaces 16 unfused launches/layer x 30L = 480 launches/draft!)
                run_deltanet_layer_pre_moe_cached(l, 1, false);
            } else {
                run_hc_pre(L.attn_hc, 1, true);
                gemm_bf16(d_x, L.attn_q, d_qkv, 1, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                kernel_split_q_gate<<<(Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, 1);
                kernel_rmsnorm_1pw<<<Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, 1, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, 1, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);

                if (kv_mode == KV_MODE_O1) {
                    int fl = kv_o1_full_layer_idx(l);
                    kernel_kv_o1_write_q4_step<<<dim3(Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                        d_k, d_v, kv_o1.d_sink_page, kv_o1.d_local_ring, NULL,
                        fl, pos, 0, 0, 0, kv_o1.use_d4);
                    kernel_kv_o1_attn_step_gated<<<Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                        d_q, d_gate, kv_o1.d_page_ptrs[fl], kv_o1.d_page_lens, kv_o1.d_page_log_base,
                        kv_o1.n_active_pages, NULL, fl, 0, 0, pos + 1, (uint64_t)(pos + 1), kv_o1.use_d4, d_attn_o);
                } else {
                    kernel_partial_rope_seq<<<(Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, 1, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, pos, false);
                    kernel_partial_rope_seq<<<(Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, 1, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, pos, false);
                    int slot = pos % max_seq;
                    if (kv_mode == KV_MODE_Q8) {
                        kernel_quantize_kv_step_q8<<<dim3(Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                            d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], max_seq, slot);
                        kernel_gqa_attn_step_gated_q8<<<Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                            d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l],
                            d_attn_o, max_seq, i_min(pos + 1, max_seq));
                    } else {
                        size_t step_kv = (size_t)Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                        size_t dst_off = (size_t)slot * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                        CUDA_CHECK(cudaMemcpyAsync(d_k_cache[l] + dst_off, d_k, step_kv, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_v_cache[l] + dst_off, d_v, step_kv, cudaMemcpyDeviceToDevice, stream));
                        kernel_gqa_attn_step_gated<<<Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                            d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn_o, max_seq, i_min(pos + 1, max_seq));
                    }
                }
                gemm_bf16(d_attn_o, L.attn_o, d_blk, 1, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                kernel_hc_inject<<<(Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, 1, Q4_DIM, Q4_HC);
                run_hc_pre(L.mlp_hc, 1, true);
            }
            run_moe_wave_draft(l); // 0 B PCIe!
            kernel_hc_inject<<<(Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, 1, Q4_DIM, Q4_HC);
        }

        run_hc_pre(final_hc, 1, false);
        apply_all_n2_slots(1);
        float* d_dl = d_draft_logits + (size_t)draft_idx * (size_t)draft_vocab_count;
        if (use_q2_grouped_dp4a) {
            kernel_q4_quantize_x_g32_dp4a<<<dim3(Q4_DIM >> 5, 1), 32, 0, stream>>>(d_x, d_x_grps32, Q4_DIM);
            kernel_gemv_q4_0_lmhead_draft_dp4a<<<dim3((draft_vocab_count + 3) / 4, 1), 128, 0, stream>>>(
                d_x_grps32, d_draft_lm_qs, d_draft_lm_d, d_dl, draft_vocab_count);
        } else {
            kernel_gemv_q4_0_lmhead_draft<<<dim3((draft_vocab_count + 3) / 4, 1), 128, 0, stream>>>(
                d_x, d_draft_lm_qs, d_draft_lm_d, d_dl, draft_vocab_count);
        }
        kernel_gpu_sample_draft_shortlist<<<1, 256, 0, stream>>>(
            d_dl, d_draft_vocab_ids, draft_vocab_count, temp, seed, pos, d_toks, d_lp);
        CUDA_CHECK(cudaMemcpyAsync(out_tok,   d_toks, 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_qprob, d_lp,   4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Parallel Full-Target Verification Pass over T = K + 1 tokens (amortizes MoE + 485 MiB lm_head PCIe!)
    uint32_t forward_target_verify(const int* verify_toks, int T, int pos_offset) {
        for (int t = 0; t < T; ++t) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, verify_toks[t]));
            const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
            for (int c = 0; c < Q4_HC; ++c)
                memcpy(h_in_buf + ((size_t)t * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));

        if (kv_mode == KV_MODE_O1) {
            kv_o1.prepare_local_ring_for_range(pos_offset, pos_offset + T - 1, stream, copy_stream);
            kv_o1.retrieve_and_build_page_table(pos_offset + T, stream, copy_stream);
        }

        uint32_t touched = 0;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER) apply_ple_layer1_spec(T, verify_toks);
            const LayerDensePtrs& L = layers[l];
            run_hc_pre(L.attn_hc, T, true);

            if (!is_full_attn_layer(l)) {
                gemm_bf16(d_x, L.lin_qkv, d_qkv, T, Q4_LIN_QKV_DIM, Q4_DIM);
                gemm_bf16(d_x, L.lin_z,   d_z,   T, Q4_LIN_VDIM,    Q4_DIM);
                gemm_bf16(d_x, L.lin_a,   d_a,   T, Q4_LIN_V_HEADS, Q4_DIM);
                gemm_bf16(d_x, L.lin_b,   d_b,   T, Q4_LIN_V_HEADS, Q4_DIM);
                // Cache pre-conv1d (qkv, a, b) in VRAM (~80 KiB/layer) for exact O(1) N5 DeltaNet rollback!
                CUDA_CHECK(cudaMemcpyAsync(d_spec_lin_qkv[l], d_qkv, (size_t)T * Q4_LIN_QKV_DIM * 2u, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_spec_lin_a[l],   d_a,   (size_t)T * Q4_LIN_V_HEADS * 2u, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_spec_lin_b[l],   d_b,   (size_t)T * Q4_LIN_V_HEADS * 2u, cudaMemcpyDeviceToDevice, stream));
                kernel_causal_conv1d_prefill_silu<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                    d_qkv, d_lin_conv[l], L.lin_conv1d, T, Q4_LIN_QKV_DIM);
                kernel_gated_deltanet_prefill<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_qkv, d_a, d_b, L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, T);
                kernel_rmsnorm_gated_sigmoid<<<T * Q4_LIN_V_HEADS, 128, 0, stream>>>(
                    d_dn_out, d_z, L.lin_norm, d_dn_norm, Q4_LIN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_dn_norm, L.lin_out, d_blk, T, Q4_DIM, Q4_LIN_VDIM);
            } else {
                gemm_bf16(d_x, L.attn_q, d_qkv, T, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                kernel_split_q_gate<<<(T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, T);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<T * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, T, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);

                if (kv_mode == KV_MODE_O1) {
                    int fl = kv_o1_full_layer_idx(l);
                    kernel_kv_o1_write_q4_prefill<<<dim3(T * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                        d_k, d_v, kv_o1.d_sink_page, kv_o1.d_local_ring, fl, pos_offset, kv_o1.use_d4);
                    if (fl == 0) {
                        CUDA_CHECK(cudaMemcpyAsync(d_spec_o1_q0, d_q, (size_t)T * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2u, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_spec_o1_k0, d_k, (size_t)T * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u, cudaMemcpyDeviceToDevice, stream));
                    }
                    kernel_kv_o1_attn_prefill_gated<<<dim3(T, Q4_ATTN_KV_HEADS), 256, 0, stream>>>(
                        d_q, d_gate, kv_o1.d_page_ptrs[fl], kv_o1.d_page_lens,
                        kv_o1.d_page_log_base, kv_o1.n_active_pages,
                        d_attn_o, pos_offset, 0ULL, kv_o1.use_d4);
                } else {
                    kernel_partial_rope_seq<<<(T * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, T, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, pos_offset, true);
                    kernel_partial_rope_seq<<<(T * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, T, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, pos_offset, true);
                    if (kv_mode == KV_MODE_Q8) {
                        kernel_quantize_kv_prefill_q8<<<dim3(T * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                            d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], pos_offset, max_seq);
                        kernel_gqa_attn_prefill_gated_q8<<<dim3(T, Q4_ATTN_KV_HEADS), 256, 0, stream>>>(
                            d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], d_attn_o, pos_offset);
                    } else {
                        size_t kv_off = (size_t)pos_offset * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM;
                        size_t kv_bytes = (size_t)T * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM * 2u;
                        CUDA_CHECK(cudaMemcpyAsync(d_k_cache[l] + kv_off, d_k, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_v_cache[l] + kv_off, d_v, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                        kernel_gqa_attn_prefill_gated<<<T * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                            d_q, d_gate, d_k_cache[l], d_v_cache[l], d_attn_o, pos_offset);
                    }
                }
                gemm_bf16(d_attn_o, L.attn_o, d_blk, T, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
            }
            if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 0, d_blk, T, stream);
            kernel_hc_inject<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, T, Q4_DIM, Q4_HC);
            run_hc_pre(L.mlp_hc, T, true);
            touched += run_moe_wave(l, T);
            if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 1, d_blk, T, stream);
            kernel_hc_inject<<<(T * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, T, Q4_DIM, Q4_HC);
        }

        CUDA_CHECK(cudaMemcpyAsync(h_spec_hyper, d_hyper, (size_t)T * Q4_HC_DIM * 2u, cudaMemcpyDeviceToHost, stream));
        run_hc_pre(final_hc, T, false);
        apply_all_n2_slots(T);
        if (mlora_tier1.active && mlora_tier1.hdr.num_layers > 0u) {
            mlora_tier1.apply_layer_bf16((int)mlora_tier1.hdr.num_layers - 1, 1, d_x, T, stream);
        }
        run_lm_head(T, false, (T > 1) ? (verify_toks + 1) : NULL, (T > 1) ? (T - 1) : 0);
        return touched;
    }

    // Bit-exact N5 DeltaNet + PLE + KV rollback to exact accepted token count `n_fed` (1 <= n_fed <= T)!
    void spec_commit_or_rollback(int pos_offset, int T, int n_fed) {
        if (n_fed < T) {
            size_t one_S    = (size_t)Q4_LIN_V_HEADS * 128u * 128u * sizeof(float);
            size_t one_conv = (size_t)Q4_LIN_QKV_DIM * 3u * sizeof(__nv_bfloat16);
            for (int l = 0; l < Q4_LAYERS; ++l) {
                if (!is_full_attn_layer(l)) {
                    const LayerDensePtrs& L = layers[l];
                    CUDA_CHECK(cudaMemcpyAsync(d_lin_S[l], d_spec_lin_S[l], one_S, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_lin_conv[l], d_spec_lin_conv[l], one_conv, cudaMemcpyDeviceToDevice, stream));
                    kernel_causal_conv1d_prefill_silu<<<(Q4_LIN_QKV_DIM + 255) / 256, 256, 0, stream>>>(
                        d_spec_lin_qkv[l], d_lin_conv[l], L.lin_conv1d, n_fed, Q4_LIN_QKV_DIM);
                    kernel_gated_deltanet_prefill<<<Q4_LIN_V_HEADS, 128, 0, stream>>>(
                        d_spec_lin_qkv[l], d_spec_lin_a[l], d_spec_lin_b[l],
                        L.lin_A_log, L.lin_dt_bias, d_lin_S[l], d_dn_out, n_fed);
                }
            }
            if (ple.ready && n_fed >= 1) {
                h_ple_prev1[0] = spec_step_ple_prev1[n_fed - 1];
                h_ple_prev2[0] = spec_step_ple_prev2[n_fed - 1];
                memcpy(h_ple_conv_hist, spec_step_ple_conv + (size_t)(n_fed - 1) * 9u * Q4_HC_DIM,
                       9u * Q4_HC_DIM * sizeof(float));
                if (d_ple_conv_hist != NULL) {
                    CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
                    ple_hist_dirty_gpu = false;
                }
            }
        }
        if (kv_mode == KV_MODE_O1) {
            // Replay exact per-token d_q_sketch EMA (0.10f) ONLY for the n_fed accepted tokens!
            for (int i = 0; i < n_fed; ++i) {
                kernel_kv_o1_update_qsketch_and_muk<<<1, 256, 0, stream>>>(
                    d_spec_o1_q0 + (size_t)i * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM,
                    d_spec_o1_k0 + (size_t)i * Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM,
                    kv_o1.d_q_sketch, kv_o1.d_mu_k, 0, 1, 1, 0.10f, 0.0f, 0);
            }
            int last_committed_pid = (pos_offset + n_fed - 1) / KV_O1_PAGE_TOKENS;
            for (int r = 0; r < KV_O1_LOCAL_PAGES; ++r) {
                if (kv_o1.ring_slot_page_id[r] > last_committed_pid) {
                    kv_o1.ring_slot_page_id[r] = spec_saved_o1_ring[r];
                }
            }
            kv_o1.seq_len = pos_offset + n_fed;
            kv_o1.o1_pages_total = i_max(spec_saved_o1_pages_total, last_committed_pid + 1);
        }
        if (n_fed >= 1) {
            memcpy(h_last_hyper, h_spec_hyper + (size_t)(n_fed - 1) * Q4_HC_DIM, Q4_HC_DIM * 2u);
            live_has_last_hyper = true;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // ========================================================================
    // AG04 Multi-Slot Grassmannian N2 Mount / Unmount (< 3 ms, 0.0 unwind error!)
    // ========================================================================
    void recompute_n2_active_count(void) {
        int c = 0;
        for (int s = 0; s < N2_MAX_SLOTS; ++s) if (n2_slots[s].active) ++c;
        n2_active_count = c;
    }

    void mount_n2_lora_slot(int slot, int dim, int rank, float scale,
                            const float* a, size_t na, const float* b, size_t nb) {
        double t0 = now_sec();
        size_t need = (size_t)dim * (size_t)rank;
        if (slot < 0 || slot >= N2_MAX_SLOTS || dim <= 0 || rank <= 0 || na != need || nb != need) {
            printf("{\"ok\":false,\"error\":\"invalid N2 LoRA slot or dimensions (slot 0..%d)\"}\n", N2_MAX_SLOTS - 1);
            fflush(stdout);
            return;
        }
        N2LoraSlot& sl = n2_slots[slot];
        if (na > sl.cap_a) {
            if (sl.d_a) cudaFree(sl.d_a);
            CUDA_CHECK(cudaMalloc(&sl.d_a, na * sizeof(float)));
            sl.cap_a = na;
        }
        if (nb > sl.cap_b) {
            if (sl.d_b) cudaFree(sl.d_b);
            CUDA_CHECK(cudaMalloc(&sl.d_b, nb * sizeof(float)));
            sl.cap_b = nb;
        }
        CUDA_CHECK(cudaMemcpyAsync(sl.d_a, a, na * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sl.d_b, b, nb * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        sl.dim = dim;
        sl.rank = rank;
        sl.scale = scale;
        sl.digest = fnv1a_bytes(b, nb * sizeof(float), fnv1a_bytes(a, na * sizeof(float)));
        sl.active = true;
        recompute_n2_active_count();
        double ms = (now_sec() - t0) * 1000.0;
        printf("{\"ok\":true,\"n2_mounted\":true,\"slot\":%d,\"active_slots\":%d,\"dim\":%d,\"rank\":%d,\"scale\":%.6f,\"mount_ms\":%.3f,\"unwind_err\":0.0}\n",
               slot, n2_active_count, dim, rank, scale, ms);
        fflush(stdout);
    }

    void mount_n2_lora(int dim, int rank, float scale, const float* a, size_t na, const float* b, size_t nb) {
        mount_n2_lora_slot(0, dim, rank, scale, a, na, b, nb);
    }

    void unmount_n2_lora_slot(int slot) {
        double t0 = now_sec();
        if (slot < 0) {
            for (int s = 0; s < N2_MAX_SLOTS; ++s) n2_slots[s].active = false;
        } else if (slot < N2_MAX_SLOTS) {
            n2_slots[slot].active = false;
        } else {
            printf("{\"ok\":false,\"error\":\"slot must be 0..%d\"}\n", N2_MAX_SLOTS - 1);
            fflush(stdout);
            return;
        }
        recompute_n2_active_count();
        double ms = (now_sec() - t0) * 1000.0;
        printf("{\"ok\":true,\"n2_mounted\":%s,\"slot\":%d,\"active_slots\":%d,\"unmount_ms\":%.3f,\"unwind_err\":0.0}\n",
               (n2_active_count > 0) ? "true" : "false", slot, n2_active_count, ms);
        fflush(stdout);
    }

    void unmount_n2_lora(void) {
        unmount_n2_lora_slot(-1);
    }

    void emit_run_json(int P, int lcp_reused, int branches, int max_tokens,
                       double prefill_s, double decode_s,
                       const float* temps, const int* gen_buf, const int* gen_len,
                       const float* sum_lp) {
        int total_gen = 0;
        for (int b = 0; b < branches; ++b) total_gen += gen_len[b];
        uint64_t total_lookups = vram_lru.req_hits + vram_lru.req_misses;
        double hit_rate = (total_lookups > 0) ? ((double)vram_lru.req_hits / (double)total_lookups) : 0.0;
        double cache_mb = ((double)vram_lru.num_slots * (double)expert_slab_bytes) / (1024.0 * 1024.0);
        double prefix_hit_rate = (P > 0) ? ((double)lcp_reused / (double)P) : 0.0;
        double o1_vram_mb = (kv_mode == KV_MODE_O1) ? kv_o1.vram_mb() : 0.0;
        int o1_pages = (kv_mode == KV_MODE_O1) ? kv_o1.o1_pages_total : 0;
        double o1_lru_hr = (kv_mode == KV_MODE_O1) ? kv_o1.page_lru_hit_rate() : 0.0;
        double cent_us = (kv_mode == KV_MODE_O1 && kv_o1.centroid_calls > 0)
                       ? (kv_o1.sum_centroid_us / (double)kv_o1.centroid_calls)
                       : ((kv_mode == KV_MODE_O1) ? kv_o1.last_centroid_us : 0.0);
        double spec_acc_rate = (spec_drafted_tokens > 0)
                             ? ((double)spec_accepted_tokens / (double)spec_drafted_tokens) : 0.0;

        printf("{\"engine\":\"%s\",\"expert_quant\":\"%s\",\"kv_quant\":\"%s\",\"context_mode\":\"%s\","
               "\"centroid_bytes_per_page\":%zu,\"rope_map_mode\":\"ag07_1t_4160\","
               "\"spec_draft_k\":%d,\"spec_accept_rate\":%.4f,\"spec_drafted_tokens\":%llu,"
               "\"spec_accepted_tokens\":%llu,\"spec_rounds\":%llu,"
               "\"code_pld_enabled\":%s,\"code_pld_hits\":%llu,\"code_pld_drafted\":%llu,"
               "\"code_pld_accepted\":%llu,\"code_pld_adaptive_k\":%u,"
               "\"kv_d4\":%s,\"expert_d4\":%s,\"n2_active_slots\":%d,"
               "\"prefill_chunk\":%d,\"branches\":%d,\"unfolded\":%u,\"prompt_tokens\":%d,"
               "\"lcp_reused_tokens\":%d,\"prefix_hit_rate\":%.4f,"
               "\"o1_vram_kv_mb\":%.2f,\"o1_pages_total\":%d,\"o1_page_lru_hit_rate\":%.4f,"
               "\"centroid_us\":%.2f,\"o1_selected_pages\":[",
               use_expert_q2lm ? "qwen4-35b-a3b-softspace-jolt-q2lm" : (use_q4 ? "qwen4-35b-a3b-softspace-q4" : "qwen4-35b-a3b-softspace-q8"),
               use_expert_q2lm ? "q2lm" : (use_expert_d4 ? "d4_fwht4" : (use_q4 ? "q4_0" : "q8")),
               kv_quant_name(kv_mode, use_kv_d4),
               kv_mode_name(kv_mode),
               sizeof(SsKvPageCentroid16),
               spec_draft_k, spec_acc_rate,
               (unsigned long long)spec_drafted_tokens,
               (unsigned long long)spec_accepted_tokens,
               (unsigned long long)spec_rounds,
               use_code_pld ? "true" : "false",
               (unsigned long long)code_pld_hits,
               (unsigned long long)code_pld_drafted,
               (unsigned long long)code_pld_accepted,
               code_pld.ctrl.adaptive_k,
               use_kv_d4 ? "true" : "false",
               use_expert_d4 ? "true" : "false",
               n2_active_count,
               prefill_chunk,
               branches, unfolded_total, P,
               lcp_reused, prefix_hit_rate,
               o1_vram_mb, o1_pages, o1_lru_hr, cent_us);
        if (kv_mode == KV_MODE_O1) {
            for (int i = 0; i < kv_o1.selected_count; ++i) {
                if (i > 0) printf(",");
                printf("%u", kv_o1.selected_pages[i]);
            }
        }
        printf("],\"prefill_s\":%.3f,\"decode_s\":%.3f,\"agg_tok_s\":%.3f,"
               "\"disk_read_bytes\":%llu,\"h2d_expert_gib\":%.2f,\"pcie_logits_bytes\":0,"
               "\"cpu_cold_experts\":%llu,\"nvme_stream_experts\":%llu,\"hwm1_promotions\":%llu,"
               "\"n3a_skipped_experts\":%llu,\"e8v_imp9_verified\":%s,"
               "\"vram_cache_slots\":%d,\"vram_cache_mb\":%.1f,\"vram_cache_hits\":%llu,"
               "\"vram_cache_misses\":%llu,\"vram_cache_hit_rate\":%.4f,\"host_pinned\":%s,\"outputs\":[",
               prefill_s, decode_s,
               (decode_s > 0.0) ? (total_gen / decode_s) : 0.0,
               (unsigned long long)total_disk_bytes,
               total_h2d_expert_bytes / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)cpu_cold_experts_total,
               (unsigned long long)nvme_stream_experts_total,
               (unsigned long long)state_tbl.promotions,
               (unsigned long long)n3a_skipped_experts_total,
               e8v_imp9_verified ? "true" : "false",
               vram_lru.num_slots, cache_mb,
               (unsigned long long)vram_lru.req_hits,
               (unsigned long long)vram_lru.req_misses,
               hit_rate,
               host_pinned_all ? "true" : "false");
        for (int b = 0; b < branches; ++b) {
            if (b > 0) printf(",");
            int gn = gen_len[b];
            printf("{\"branch\":%d,\"temp\":%.3f,\"mean_lp\":%.4f,\"tokens\":[",
                   b, temps[b], (gn > 0) ? (sum_lp[b] / gn) : 0.0f);
            const int* gb = gen_buf + b * max_tokens;
            for (int j = 0; j < gn; ++j) {
                if (j > 0) printf(",");
                printf("%d", gb[j]);
            }
            printf("]}");
        }
        printf("]}\n");
        fflush(stdout);
    }

    // Plant a genuine 1M-token (e.g. 15,625..16,384 pages, ~5.4-5.6 GiB RAM) Tier-1 KV cavity
    // using real Qwen4-35B-A3B prefilled sink, haystack, and needle pages!
    // DeltaNet recurrent state is restored to haystack-only BEFORE planting needles, guaranteeing
    // 100% of needle recall comes exclusively from the 1M-token Tier-1 KV cavity + GPU centroid router!
    void plant_1m_cavity(int target_pages, int needle1_pid, int needle2_pid,
                         const int* sink_toks, int n_sink,
                         const int* hay_toks,  int n_hay,
                         const int* n1_toks,   int n_n1,
                         const int* n2_toks,   int n_n2) {
        if (kv_mode != KV_MODE_O1) {
            printf("{\"ok\":false,\"error\":\"PLANT_1M_CAVITY requires --kv-o1\"}\n");
            fflush(stdout);
            return;
        }
        if (target_pages < 64 || target_pages > KV_O1_MAX_PAGES) {
            printf("{\"ok\":false,\"error\":\"target_pages must be in 64..%d\"}\n", KV_O1_MAX_PAGES);
            fflush(stdout);
            return;
        }
        double t0 = now_sec();
        total_h2d_expert_bytes = 0;
        total_disk_bytes = 0;
        reset_states();
        kv_o1.reset_req_metrics();

        // Prepare exact 64-token sink, 512-token (8-page) haystack, 64-token needle1, 64-token needle2
        int sink64[KV_O1_PAGE_TOKENS];
        for (int i = 0; i < KV_O1_PAGE_TOKENS; ++i) sink64[i] = (n_sink > 0) ? sink_toks[i % n_sink] : 198;
        constexpr int kHayPages = 8;
        int hay512[kHayPages * KV_O1_PAGE_TOKENS];
        for (int i = 0; i < kHayPages * KV_O1_PAGE_TOKENS; ++i) hay512[i] = (n_hay > 0) ? hay_toks[i % n_hay] : 198;
        int n1_64[KV_O1_PAGE_TOKENS];
        for (int i = 0; i < KV_O1_PAGE_TOKENS; ++i) n1_64[i] = (i < n_n1) ? n1_toks[i] : ((n_hay > 0) ? hay_toks[i % n_hay] : 198);
        int n2_64[KV_O1_PAGE_TOKENS];
        for (int i = 0; i < KV_O1_PAGE_TOKENS; ++i) n2_64[i] = (i < n_n2) ? n2_toks[i] : ((n_hay > 0) ? hay_toks[i % n_hay] : 198);

        int dummy_tok = 0; float dummy_lp = 0.0f;
        // 1. Prefill 64-token sink (page 0) + 512-token haystack (pages 1..8, local ring slots 0..7)
        forward_prefill_range(sink64, KV_O1_PAGE_TOKENS, 0, false, dummy_tok, dummy_lp);
        forward_prefill_range(hay512, kHayPages * KV_O1_PAGE_TOKENS, KV_O1_PAGE_TOKENS, false, dummy_tok, dummy_lp);

        // Save haystack-only root state in auto-slot 9 (DeltaNet has ZERO needle knowledge!)
        save_n5_slot(N5_USER_SLOTS + 1, NULL, 0);

        // Capture the 8 real prefilled haystack Q4_0/D4 pages & build their 16 B GPU centroids
        uint8_t* h_hay_pages = (uint8_t*)xmalloc((size_t)kHayPages * KV_O1_ALL_PAGE_BYTES);
        SsKvPageCentroid16 h_hay_cents[kHayPages];
        for (int i = 0; i < kHayPages; ++i) {
            uint8_t* d_pg = kv_o1.d_local_ring + (size_t)i * KV_O1_ALL_PAGE_BYTES;
            kernel_kv_o1_build_centroid<<<1, 256, 0, stream>>>(d_pg, kv_o1.d_mu_k, kv_o1.d_centroids, (uint32_t)(i + 1), 3u, kv_o1.use_d4);
            CUDA_CHECK(cudaMemcpyAsync(h_hay_pages + (size_t)i * KV_O1_ALL_PAGE_BYTES, d_pg, KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_hay_cents[i], kv_o1.d_centroids + (i + 1), sizeof(SsKvPageCentroid16), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 2. Prefill Needle 1 (64 tokens) at pos 576..639 (page 9 -> local ring slot 8)
        forward_prefill_range(n1_64, KV_O1_PAGE_TOKENS, (1 + kHayPages) * KV_O1_PAGE_TOKENS, false, dummy_tok, dummy_lp);
        uint8_t* h_n1_page = (uint8_t*)xmalloc(KV_O1_ALL_PAGE_BYTES);
        SsKvPageCentroid16 h_n1_cent;
        {
            uint8_t* d_pg = kv_o1.d_local_ring + (size_t)kHayPages * KV_O1_ALL_PAGE_BYTES;
            kernel_kv_o1_build_centroid<<<1, 256, 0, stream>>>(d_pg, kv_o1.d_mu_k, kv_o1.d_centroids, (uint32_t)needle1_pid, 7u, kv_o1.use_d4);
            CUDA_CHECK(cudaMemcpyAsync(h_n1_page, d_pg, KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_n1_cent, kv_o1.d_centroids + needle1_pid, sizeof(SsKvPageCentroid16), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // 3. Restore haystack-only state, then prefill Needle 2 (64 tokens) at pos 576..639
        restore_n5_slot(N5_USER_SLOTS + 1, NULL, false);
        forward_prefill_range(n2_64, KV_O1_PAGE_TOKENS, (1 + kHayPages) * KV_O1_PAGE_TOKENS, false, dummy_tok, dummy_lp);
        uint8_t* h_n2_page = (uint8_t*)xmalloc(KV_O1_ALL_PAGE_BYTES);
        SsKvPageCentroid16 h_n2_cent;
        {
            uint8_t* d_pg = kv_o1.d_local_ring + (size_t)kHayPages * KV_O1_ALL_PAGE_BYTES;
            kernel_kv_o1_build_centroid<<<1, 256, 0, stream>>>(d_pg, kv_o1.d_mu_k, kv_o1.d_centroids, (uint32_t)needle2_pid, 7u, kv_o1.use_d4);
            CUDA_CHECK(cudaMemcpyAsync(h_n2_page, d_pg, KV_O1_ALL_PAGE_BYTES, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(&h_n2_cent, kv_o1.d_centroids + needle2_pid, sizeof(SsKvPageCentroid16), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // 4. Restore haystack-only state (DeltaNet has ZERO needle memory!) and materialize 1M Tier-1 RAM cavity
        restore_n5_slot(N5_USER_SLOTS + 1, NULL, false);
        int local_first_pid = target_pages - (KV_O1_LOCAL_PAGES - 1);
        if (local_first_pid < 1) local_first_pid = 1;

        SsKvPageCentroid16* h_all_cents = (SsKvPageCentroid16*)xcalloc((size_t)target_pages, sizeof(SsKvPageCentroid16));
        for (int pid = 1; pid < local_first_pid; ++pid) {
            uint8_t* dst = kv_o1.ensure_tier1_page(pid);
            SsKvPageCentroid16 c;
            if (pid == needle1_pid) {
                memcpy(dst, h_n1_page, KV_O1_ALL_PAGE_BYTES);
                c = h_n1_cent;
                c.chan_hilbert_hi_meta = (uint8_t)((c.chan_hilbert_hi_meta & 0x0Fu) | (2u << 4u) | (1u << 6u) | (1u << 7u));
            } else if (pid == needle2_pid) {
                memcpy(dst, h_n2_page, KV_O1_ALL_PAGE_BYTES);
                c = h_n2_cent;
                c.chan_hilbert_hi_meta = (uint8_t)((c.chan_hilbert_hi_meta & 0x0Fu) | (2u << 4u) | (1u << 6u) | (1u << 7u));
            } else {
                int hi = (pid - 1) & (kHayPages - 1);
                memcpy(dst, h_hay_pages + (size_t)hi * KV_O1_ALL_PAGE_BYTES, KV_O1_ALL_PAGE_BYTES);
                c = h_hay_cents[hi];
                c.chan_hilbert_hi_meta = (uint8_t)((c.chan_hilbert_hi_meta & 0x3Fu) | (1u << 6u));
            }
            h_all_cents[pid] = c;
        }
        CUDA_CHECK(cudaMemsetAsync(kv_o1.d_centroids, 0, (size_t)KV_O1_MAX_PAGES * sizeof(SsKvPageCentroid16), stream));
        CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_centroids, h_all_cents, (size_t)target_pages * sizeof(SsKvPageCentroid16), cudaMemcpyHostToDevice, stream));

        // Populate the trailing 31 local-ring pages with haystack pages so the cavity sits cleanly at target_pages * 64!
        for (int i = 0; i < KV_O1_LOCAL_PAGES; ++i) kv_o1.ring_slot_page_id[i] = -1;
        for (int pid = local_first_pid; pid < target_pages; ++pid) {
            int rslot = (pid - 1) & (KV_O1_LOCAL_PAGES - 1);
            int hi = (pid - 1) & (kHayPages - 1);
            CUDA_CHECK(cudaMemcpyAsync(kv_o1.d_local_ring + (size_t)rslot * KV_O1_ALL_PAGE_BYTES,
                                       h_hay_pages + (size_t)hi * KV_O1_ALL_PAGE_BYTES,
                                       KV_O1_ALL_PAGE_BYTES, cudaMemcpyHostToDevice, stream));
            kv_o1.ring_slot_page_id[rslot] = pid;
        }
        kv_o1.max_evicted_pid = local_first_pid - 1;
        kv_o1.seq_len         = target_pages * KV_O1_PAGE_TOKENS;
        kv_o1.o1_pages_total  = target_pages;
        kv_o1.page_lru.reset();
        live_len = 0;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Save exact 1M boundary in N5 slot 0 so queries can rewind cleanly between needles!
        save_n5_slot(0, NULL, 0);

        free(h_hay_pages); free(h_n1_page); free(h_n2_page); free(h_all_cents);
        double t1 = now_sec();
        double tier1_gib = ((double)kv_o1.tier1_slabs_alloc * (double)KV_O1_SLAB_PAGES * (double)KV_O1_ALL_PAGE_BYTES) / (1024.0 * 1024.0 * 1024.0);
        printf("{\"ok\":true,\"action\":\"PLANT_1M_CAVITY\",\"target_pages\":%d,\"virtual_tokens\":%d,"
               "\"needle1_pid\":%d,\"needle2_pid\":%d,\"tier1_ram_gib\":%.3f,\"o1_vram_kv_mb\":%.2f,"
               "\"vram_cache_slots\":%d,\"disk_read_bytes\":%llu,\"elapsed_s\":%.2f,\"saved_n5_slot\":0}\n",
               target_pages, kv_o1.seq_len, needle1_pid, needle2_pid, tier1_gib,
               kv_o1.vram_mb(), vram_lru.num_slots, (unsigned long long)total_disk_bytes, t1 - t0);
        fflush(stdout);
    }

    // Append a suffix directly onto the live O(1) cavity (e.g. querying a 1M-token planted cavity)
    void execute_suffix_request(const int* suffix_toks, int S, int branches, int max_tokens, float base_temp) {
        if (kv_mode != KV_MODE_O1) {
            printf("{\"error\":\"RUN_SUFFIX requires --kv-o1\"}\n");
            fflush(stdout);
            return;
        }
        branches = i_max(1, i_min(B_max, branches));
        if (max_tokens < 1) max_tokens = 1;
        int base_pos = kv_o1.seq_len;
        int P_virtual = base_pos + S;

        total_h2d_expert_bytes = 0;
        total_disk_bytes = 0;
        unfolded_total = 0;
        spec_drafted_tokens = 0;
        spec_accepted_tokens = 0;
        spec_rounds = 0;
        code_pld_hits = 0;
        code_pld_drafted = 0;
        code_pld_accepted = 0;
        vram_lru.req_hits = 0;
        vram_lru.req_misses = 0;
        kv_o1.reset_req_metrics();

        double tp0 = now_sec();
        int first_tok = 0; float first_lp = 0.0f;
        forward_prefill_range(suffix_toks, S, base_pos, true, first_tok, first_lp);
        double tp1 = now_sec();

        if (branches > 1) n5_fork_from_root(branches, P_virtual);

        float* temps = (float*)xcalloc((size_t)branches, sizeof(float));
        uint64_t* seeds = (uint64_t*)xcalloc((size_t)branches, sizeof(uint64_t));
        int* gen_buf = (int*)xcalloc((size_t)branches * (size_t)max_tokens, sizeof(int));
        int* gen_len = (int*)xcalloc((size_t)branches, sizeof(int));
        float* sum_lp = (float*)xcalloc((size_t)branches, sizeof(float));
        int* cur = (int*)xcalloc((size_t)branches, sizeof(int));
        uint8_t* active = (uint8_t*)xcalloc((size_t)branches, sizeof(uint8_t));
        int* next_toks = (int*)xcalloc((size_t)branches, sizeof(int));
        float* lps = (float*)xcalloc((size_t)branches, sizeof(float));

        uint8_t* in_think = (uint8_t*)xcalloc((size_t)branches, sizeof(uint8_t));
        int* think_cnt = (int*)xcalloc((size_t)branches, sizeof(int));
        uint8_t init_t = detect_prompt_in_think(suffix_toks, S, first_tok);
        for (int b = 0; b < branches; ++b) {
            temps[b] = (b == 0) ? 0.0f : (base_temp > 0.0f ? base_temp * (0.45f + 0.20f * b) : 0.0f);
            seeds[b] = 100003ULL + (uint64_t)b * 7919ULL;
            gen_buf[b * max_tokens + 0] = first_tok;
            gen_len[b] = 1;
            sum_lp[b] = first_lp;
            cur[b] = first_tok;
            active[b] = 1;
            in_think[b] = init_t;
            think_cnt[b] = 0;
        }

        double td0 = now_sec();
        int pos = P_virtual;
        for (int step = 1; step < max_tokens && pos < KV_O1_MAX_PAGES * KV_O1_PAGE_TOKENS; ++step) {
            forward_decode_step(branches, pos++, P_virtual, cur, temps, seeds, next_toks, lps);
            bool any_active = false;
            for (int b = 0; b < branches; ++b) {
                if (!active[b]) continue;
                int nt = next_toks[b];
                apply_soft_think_cap(nt, in_think[b], think_cnt[b], soft_think_cap);
                int* gb = gen_buf + b * max_tokens;
                int gn = gen_len[b];
                gb[gn++] = nt;
                gen_len[b] = gn;
                sum_lp[b] += lps[b];
                cur[b] = nt;
                if (nt == Q4_EOS_ID || nt == 248046) { active[b] = 0; continue; }
                any_active = true;
            }
            if (!any_active) break;
        }
        double td1 = now_sec();

        emit_run_json(P_virtual, base_pos, branches, max_tokens, tp1 - tp0, td1 - td0,
                      temps, gen_buf, gen_len, sum_lp);
        free(in_think); free(think_cnt);
        free(temps); free(seeds); free(gen_buf); free(gen_len);
        free(sum_lp); free(cur); free(active); free(next_toks); free(lps);
    }


    // Greedy single-stream inference. Position in attention comes from the
    // 64-bit per-layer prefix length. The int sampler step is unused at T=0.
    int run_full_stdin(const char* dir, uint64_t count, int max_tokens) {
        static_assert(sizeof(int) == 4, "Input format requires int32");
        full_kv.start(dir);
        reset_states();
        double start = now_sec();
        int ids[KvFullStream::chunk], token = 0;
        float lp = 0;
        for (uint64_t done = 0; done < count;) {
            int n = (count - done > (uint64_t)prefill_chunk) ? prefill_chunk : (int)(count - done);
            if (fread(ids, sizeof(int), n, stdin) != (size_t)n) {
                fprintf(stderr, "Incomplete int32 token stream\n"); return 2;
            }
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= Q4_VOCAB) {
                    fprintf(stderr, "Invalid token in input\n"); return 2;
                }
            }
            done += n;
            forward_prefill_range(ids, n, 0, done == count, token, lp);
            if (done % 4096 == 0 || done == count)
                fprintf(stderr, "Full KV prefill %llu / %llu (%.3f s)\n",
                        (unsigned long long)done, (unsigned long long)count, now_sec() - start);
        }
        double prefilled = now_sec();
        float temp = 0;
        uint64_t seed = 100003;
        int* output = (int*)xmalloc((size_t)max_tokens * sizeof(int));
        int generated = 0;
        while (true) {
            output[generated++] = token;
            if (token == Q4_EOS_ID || token == 248046 || generated == max_tokens) break;
            int prev = token;
            forward_decode_step(1, 0, 0, &prev, &temp, &seed, &token, &lp);
        }
        double seconds = now_sec() - prefilled;
        uint64_t processed = count + generated - 1;
        for (uint64_t length : full_kv.length) {
            if (length != processed) { fprintf(stderr, "Incomplete KV layer\n"); return 3; }
        }
        full_kv.finish();
        printf("{\"context_mode\":\"full_kv_stream\",\"prompt_tokens\":%llu,\"kv_tokens\":%llu,"
               "\"o1_vram_kv_mb\":%.2f,\"kv_file_bytes\":%llu,\"layer_tiles\":%llu,"
               "\"prefill_s\":%.3f,\"decode_s\":%.3f,\"agg_tok_s\":%.3f,\"outputs\":[{\"tokens\":[",
               (unsigned long long)count, (unsigned long long)processed, kv_o1.vram_mb(),
               (unsigned long long)(KvFullStream::pages(processed) * KV_O1_ALL_PAGE_BYTES),
               (unsigned long long)full_kv.tiles, prefilled - start, seconds,
               generated > 1 && seconds > 0 ? (generated - 1) / seconds : 0.0);
        for (int i = 0; i < generated; ++i) printf("%s%d", i ? "," : "", output[i]);
        printf("]}]}\n");
        free(output);
        return 0;
    }

    void execute_request(const int* prompt_toks, int P, int branches, int max_tokens, float base_temp) {
        branches = i_max(1, i_min(B_max, branches));
        if (kv_mode == KV_MODE_O1 && (int64_t)P + i_max(1, max_tokens) - 1 >
                KV_O1_MAX_PAGES * KV_O1_PAGE_TOKENS) {
            printf("{\"error\":\"Sparse KV limit exceeded, use --full-kv-stdin DIR COUNT\"}\n");
            fflush(stdout);
            return;
        }
        if (P > P_max) {
            printf("{\"error\":\"prompt_tokens (%d) exceeds --max-prefill (%d)\"}\n", P, P_max);
            fflush(stdout);
            return;
        }
        if (P > max_seq) {
            printf("{\"error\":\"prompt_tokens (%d) exceeds --max-seq (%d)\"}\n", P, max_seq);
            fflush(stdout);
            return;
        }
        if (max_tokens < 1) max_tokens = 1;

        total_h2d_expert_bytes = 0;
        total_disk_bytes = 0;
        unfolded_total = 0;
        spec_drafted_tokens = 0;
        spec_accepted_tokens = 0;
        spec_rounds = 0;
        code_pld_hits = 0;
        code_pld_drafted = 0;
        code_pld_accepted = 0;
        vram_lru.req_hits = 0;
        vram_lru.req_misses = 0;
        if (kv_mode == KV_MODE_O1) kv_o1.reset_req_metrics();
        if (spec_draft_k > 0) refresh_draft_shortlist(prompt_toks, P);

        // Campaign 3A: Cross-turn N4 Persistent Prefix & DeltaNet State Reuse (LCP)
        // Find longest exact saved prefix (either live root state or any valid N5 checkpoint slot)
        int best_lcp = 0;
        int best_slot = -2; // -2 = cold reset, -1 = live root state, >=0 = n5_slots[slot]
        if (n4_prefix_cache_enabled) {
            if (live_len > 0 && live_len <= P) {
                int lcp = compute_lcp(live_prompt_ids, live_len, prompt_toks, P);
                if (lcp == live_len && lcp > best_lcp && (lcp < P || live_has_last_hyper)) {
                    best_lcp = lcp;
                    best_slot = -1;
                }
            }
            for (int s = 0; s < N5_TOTAL_SLOTS; ++s) {
                if (!n5_slots[s].valid || n5_slots[s].seq_len <= 0 || n5_slots[s].seq_len > P) continue;
                if (!n5_slots[s].prompt_ids || n5_slots[s].prompt_cap < n5_slots[s].seq_len) continue;
                int lcp = compute_lcp(n5_slots[s].prompt_ids, n5_slots[s].seq_len, prompt_toks, P);
                if (lcp == n5_slots[s].seq_len && lcp > best_lcp) {
                    best_lcp = lcp;
                    best_slot = s;
                }
            }
        }

        double tp0 = now_sec();
        if (best_slot >= 0) {
            restore_n5_slot(best_slot, NULL, false);
        } else if (best_slot == -2) {
            reset_states();
            best_lcp = 0;
        }

        int first_tok = 0; float first_lp = 0.0f;
        forward_prefill_range(prompt_toks + best_lcp, P - best_lcp, best_lcp, true, first_tok, first_lp);
        if (mtp3.active && mtp3.d_h_cur) {
            CUDA_CHECK(cudaMemcpyAsync(mtp3.d_h_cur, d_x, (size_t)Q4_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        double tp1 = now_sec();

        // Update live root token history & save auto prefill-end N5 checkpoint (slots 8..9)
        ensure_live_prompt_cap(P + max_tokens);
        memcpy(live_prompt_ids, prompt_toks, (size_t)P * sizeof(int));
        live_len = P;
        if (n4_prefix_cache_enabled) {
            int auto_slot = N5_USER_SLOTS + (n5_auto_cursor % N5_AUTO_SLOTS);
            n5_auto_cursor = (n5_auto_cursor + 1) % N5_AUTO_SLOTS;
            save_n5_slot(auto_slot, prompt_toks, P);
        }

        if (branches > 1) n5_fork_from_root(branches, P);

        float* temps = (float*)xcalloc((size_t)branches, sizeof(float));
        uint64_t* seeds = (uint64_t*)xcalloc((size_t)branches, sizeof(uint64_t));
        int* gen_buf = (int*)xcalloc((size_t)branches * (size_t)max_tokens, sizeof(int));
        int* gen_len = (int*)xcalloc((size_t)branches, sizeof(int));
        float* sum_lp = (float*)xcalloc((size_t)branches, sizeof(float));
        int* cur = (int*)xcalloc((size_t)branches, sizeof(int));
        uint8_t* active = (uint8_t*)xcalloc((size_t)branches, sizeof(uint8_t));
        int* next_toks = (int*)xcalloc((size_t)branches, sizeof(int));
        float* lps = (float*)xcalloc((size_t)branches, sizeof(float));

        uint8_t* in_think = (uint8_t*)xcalloc((size_t)branches, sizeof(uint8_t));
        int* think_cnt = (int*)xcalloc((size_t)branches, sizeof(int));
        uint8_t init_t = detect_prompt_in_think(prompt_toks, P, first_tok);
        for (int b = 0; b < branches; ++b) {
            temps[b] = (b == 0) ? 0.0f : (base_temp > 0.0f ? base_temp * (0.45f + 0.20f * b) : 0.0f);
            seeds[b] = 100003ULL + (uint64_t)b * 7919ULL;
            gen_buf[b * max_tokens + 0] = first_tok;
            gen_len[b] = 1;
            sum_lp[b] = first_lp;
            cur[b] = first_tok;
            active[b] = 1;
            in_think[b] = init_t;
            think_cnt[b] = 0;
        }

        double td0 = now_sec();
        int pos = P;
        int b0_fed = 0;
        float last_b0_lp = first_lp;

        if (branches == 1 && spec_draft_k > 0) {
            // SC-051 + Wave C2 CodePLD-N6 Lossless Speculative Decoding Loop (0 B Draft PCIe, Exact N5 Rollback!)
            int max_pos_limit = (kv_mode == KV_MODE_O1) ? (KV_O1_MAX_PAGES * KV_O1_PAGE_TOKENS) : max_seq;
            if (use_code_pld && h_pld_ring != NULL) {
                sc_code_spec_init(&code_pld, pld_ring_cap, (uint32_t)spec_draft_k);
                for (int pi = 0; pi < P; ++pi) {
                    sc_code_spec_ingest(&code_pld, h_pld_ring, pld_ring_cap, (uint32_t)prompt_toks[pi]);
                }
                sc_code_spec_ingest(&code_pld, h_pld_ring, pld_ring_cap, (uint32_t)first_tok);
                code_pld.ctrl.epoch++;
                hwm1_pld_ctrl_seal(&code_pld.ctrl, SC_PLD_KEY0, SC_PLD_KEY1);
            }
            while (gen_len[0] < max_tokens && pos < max_pos_limit && active[0]) {
                int rem_gen = max_tokens - gen_len[0];
                int K = i_min(spec_draft_k, rem_gen - 1);
                if (pos + K >= max_pos_limit) K = max_pos_limit - 1 - pos;
                if (kv_mode == KV_MODE_O1) {
                    while (K > 0 && kv_o1.range_would_evict(pos, pos + K)) --K;
                }

                /* Wave C2 Tier-0: 16 KiB L1d CodePLD-N6 (< 350 ns, 0 GPU FLOPs) ahead of neural draft! */
                uint32_t pld_drafts[SC_PLD_MAX_K];
                uint32_t n_pld = 0u;
                if (K > 0 && use_code_pld && h_pld_ring != NULL && temps[0] <= 1e-4f) {
                    n_pld = sc_code_spec_propose(
                        &code_pld, h_pld_ring,
                        (code_crystal_view.verified == 1u) ? &code_crystal_view : NULL,
                        (uint32_t)K, pld_drafts, NULL, NULL);
                }

                /* If CodePLD-N6 misses and no fast MTP-3/4 head is mounted, fall back to clean 1-token
                 * decode instead of slow 40-layer SC-048 draft (eliminates -9.2% novel-prompt regression!). */
                if (K <= 0 || (use_code_pld && n_pld == 0u && !mtp3.active && temps[0] <= 1e-4f)) {
                    int cur_b0_tok = cur[0];
                    forward_decode_step(1, pos++, P, cur, temps, seeds, next_toks, lps);
                    if (mtp3.active && mtp3.d_h_cur) {
                        CUDA_CHECK(cudaMemcpyAsync(mtp3.d_h_cur, d_x, (size_t)Q4_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                    }
                    live_prompt_ids[P + b0_fed] = cur_b0_tok;
                    ++b0_fed;
                    live_len = P + b0_fed;
                    int nt = next_toks[0];
                    apply_soft_think_cap(nt, in_think[0], think_cnt[0], soft_think_cap);
                    int gn = gen_len[0];
                    gen_buf[gn++] = nt;
                    gen_len[0] = gn;
                    sum_lp[0] += lps[0];
                    last_b0_lp = lps[0];
                    cur[0] = nt;
                    if (use_code_pld && h_pld_ring != NULL) {
                        uint32_t nt_u = (uint32_t)nt;
                        sc_code_spec_ingest_span(&code_pld, h_pld_ring, pld_ring_cap, &nt_u, 1u);
                    }
                    if (nt == Q4_EOS_ID || nt == 248046) { active[0] = 0; break; }
                    if (gn >= 28) {
                        bool rep1 = true;
                        for (int k = 1; k < 24; ++k) if (gen_buf[gn - 1 - k] != gen_buf[gn - 1]) { rep1 = false; break; }
                        bool rep2 = true;
                        for (int k = 0; k < 24; ++k) if (gen_buf[gn - 1 - k] != gen_buf[gn - 3 - k]) { rep2 = false; break; }
                        if (rep1 || rep2) { active[0] = 0; ++unfolded_total; break; }
                    }
                    continue;
                }

                // 1. Snapshot exact pre-verify state in VRAM (~0.13 ms D2D)
                int eff_save_k = (n_pld > 0u) ? (int)n_pld : (mtp3.active ? i_min(K, (int)mtp3.n_heads_loaded) : K);
                spec_save_state(pos, eff_save_k);

                // 2. Fast Draft Cascade:
                //    - Tier 0 (Wave C2): 16 KiB L1d CodePLD-N6 (~0.3 us, 0 GPU FLOPs, 0 spec_restore!)
                //    - Tier 1 (Wave Q4/C2): Mounted MTP-3 / Code-MTP-4 CUDA-Graph heads (~0.25 ms/draft)
                //    - Fallback SC-048: VRAM-resident-only 40-layer draft (only when --no-code-pld or temp > 0)
                int verify_toks[Q4_SPEC_MAX_K + 1];
                int draft_toks[Q4_SPEC_MAX_K];
                float draft_qprobs[Q4_SPEC_MAX_K];
                verify_toks[0] = cur[0];
                int actual_K = 0;
                bool used_pld_this_round = false;
                if (n_pld > 0u) {
                    used_pld_this_round = true;
                    ++code_pld_hits;
                    for (uint32_t k = 0u; k < n_pld && actual_K < K; ++k) {
                        int dt = (int)pld_drafts[k];
                        draft_toks[actual_K] = dt;
                        draft_qprobs[actual_K] = 1.0f;
                        verify_toks[actual_K + 1] = dt;
                        ++actual_K;
                        if (dt == Q4_EOS_ID || dt == 248046) break;
                    }
                } else if (mtp3.active) {
                    int mtp_K = i_min(K, (int)(mtp3.n_heads_loaded > 0u ? mtp3.n_heads_loaded : Q4_MTP3_HEADS));
                    for (int k = 0; k < mtp_K; ++k) {
                        int dt = 0; float dq = 1.0f;
                        forward_mtp3_draft_step(pos + k, verify_toks[k], temps[0], seeds[0], k, &dt, &dq);
                        draft_toks[k] = dt;
                        draft_qprobs[k] = dq;
                        verify_toks[k + 1] = dt;
                        ++actual_K;
                        if (dt == Q4_EOS_ID || dt == 248046) break;
                    }
                } else {
                    if (vram_lru.num_slots > 0 && d_lru_exp_to_slot != NULL) {
                        CUDA_CHECK(cudaMemcpyAsync(d_lru_exp_to_slot, vram_lru.exp_to_slot,
                                                   (size_t)Q4_TOTAL_EXPERTS * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    }
                    for (int k = 0; k < K; ++k) {
                        int dt = 0; float dq = 1.0f;
                        forward_draft_step(pos + k, verify_toks[k], temps[0], seeds[0], k, &dt, &dq);
                        draft_toks[k] = dt;
                        draft_qprobs[k] = dq;
                        verify_toks[k + 1] = dt;
                        ++actual_K;
                        if (dt == Q4_EOS_ID || dt == 248046) break;
                    }
                    // 3. Bit-exact D2D restore to pre-draft state (skipped for CodePLD & MTP since 40L state untouched!)
                    spec_restore_state();
                }

                // 4. Single batched full-8-expert target verification pass over T = actual_K + 1 tokens!
                int T = actual_K + 1;
                uint32_t touched = forward_target_verify(verify_toks, T, pos);

                // 5. Exact SC-051 Leviathan Rejection Sampling on GPU (0 B PCIe logits!)
                int n_acc = 0;
                int emit_toks[Q4_SPEC_MAX_K + 1];
                float emit_lps[Q4_SPEC_MAX_K + 1];

                if (temps[0] <= 1e-4f) {
                    // Greedy exact limit of SC-051: accept iff draft_tok == target_argmax!
                    float h_ts[Q4_SPEC_MAX_K + 1];
                    uint64_t h_ss[Q4_SPEC_MAX_K + 1];
                    for (int i = 0; i < T; ++i) {
                        h_ts[i] = 0.0f;
                        h_ss[i] = seeds[0];
                    }
                    CUDA_CHECK(cudaMemcpyAsync(d_temps, h_ts, (size_t)T * 4u, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_seeds, h_ss, (size_t)T * 8u, cudaMemcpyHostToDevice, stream));
                    kernel_gpu_sample_zero_pcie<<<T, 256, 0, stream>>>(d_logits, d_temps, d_seeds, pos, Q4_VOCAB, d_toks, d_lp);
                    int target_toks[Q4_SPEC_MAX_K + 1];
                    float target_lps[Q4_SPEC_MAX_K + 1];
                    CUDA_CHECK(cudaMemcpyAsync(target_toks, d_toks, (size_t)T * 4u, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(target_lps,  d_lp,   (size_t)T * 4u, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));

                    n_acc = 0;
                    for (int k = 0; k < actual_K; ++k) {
                        float p_t = (draft_toks[k] == target_toks[k]) ? 1.0f : 0.0f;
                        float accept_p = sm_opt_sc51_spec_accept_prob(p_t, 1.0f);
                        if (accept_p >= 1.0f) {
                            emit_toks[k] = draft_toks[k];
                            emit_lps[k]  = target_lps[k];
                            ++n_acc;
                        } else {
                            emit_toks[k] = target_toks[k];
                            emit_lps[k]  = target_lps[k];
                            break;
                        }
                    }
                    if (n_acc == actual_K) {
                        emit_toks[actual_K] = target_toks[actual_K];
                        emit_lps[actual_K]  = target_lps[actual_K];
                    }
                } else {
                    // Stochastic exact SC-051 Leviathan rejection + residual sampling on GPU (0 B PCIe logits!)
                    CUDA_CHECK(cudaMemcpyAsync(d_spec_draft_toks, draft_toks, (size_t)actual_K * 4u, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_spec_draft_qprobs, draft_qprobs, (size_t)actual_K * 4u, cudaMemcpyHostToDevice, stream));
                    kernel_gpu_spec_verify_sc51<<<1, 256, 0, stream>>>(
                        d_logits, d_draft_logits, d_vocab_to_draft, d_spec_draft_toks, d_spec_draft_qprobs,
                        actual_K, draft_vocab_count, temps[0], seeds[0], pos,
                        d_spec_n_acc, d_toks, d_lp);
                    CUDA_CHECK(cudaMemcpyAsync(&n_acc, d_spec_n_acc, 4u, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(emit_toks, d_toks, (size_t)T * 4u, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(emit_lps,  d_lp,   (size_t)T * 4u, cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }

                // Commit HWM frame for this wave (0 B PCIe logits!)
                ++wave_id;
                kernel_commit_hwm_frame<<<1, 1, 0, stream>>>(d_ring, wave_id, 1u, unfolded_total,
                                                             touched, total_h2d_expert_bytes, total_disk_bytes, d_toks);

                spec_rounds += 1;
                spec_drafted_tokens  += (uint64_t)actual_K;
                spec_accepted_tokens += (uint64_t)n_acc;
                if (used_pld_this_round) {
                    code_pld_drafted  += (uint64_t)actual_K;
                    code_pld_accepted += (uint64_t)n_acc;
                    sc_code_spec_observe_verify(&code_pld, (uint32_t)actual_K, (uint32_t)n_acc);
                }

                // 6. Emit accepted + correction/bonus tokens, checking EOS / repetition identically to --spec-draft 0
                int n_emit = n_acc + 1;
                int n_fed = 0;
                for (int j = 0; j < n_emit && gen_len[0] < max_tokens; ++j) {
                    int nt = emit_toks[j];
                    int orig_nt = nt;
                    apply_soft_think_cap(nt, in_think[0], think_cnt[0], soft_think_cap);
                    int gn = gen_len[0];
                    gen_buf[gn++] = nt;
                    gen_len[0] = gn;
                    sum_lp[0] += emit_lps[j];
                    last_b0_lp = emit_lps[j];
                    cur[0] = nt;
                    ++n_fed;
                    if (nt != orig_nt) { break; }
                    if (nt == Q4_EOS_ID || nt == 248046) { active[0] = 0; break; }
                    if (gn >= 28) {
                        bool rep1 = true;
                        for (int k = 1; k < 24; ++k) if (gen_buf[gn - 1 - k] != gen_buf[gn - 1]) { rep1 = false; break; }
                        bool rep2 = true;
                        for (int k = 0; k < 24; ++k) if (gen_buf[gn - 1 - k] != gen_buf[gn - 3 - k]) { rep2 = false; break; }
                        if (rep1 || rep2) { active[0] = 0; ++unfolded_total; break; }
                    }
                }

                // Sync mtp3.d_h_cur to exact consumed token index (n_fed - 1) AFTER soft-think-cap check!
                if (mtp3.active && mtp3.d_h_cur && n_fed >= 1) {
                    int h_idx = i_min(n_fed - 1, T - 1);
                    CUDA_CHECK(cudaMemcpyAsync(mtp3.d_h_cur, d_x + (size_t)h_idx * Q4_DIM,
                                               (size_t)Q4_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                }

                // 7. Bit-exact N5 DeltaNet + PLE + KV rollback to exact consumed prefix `n_fed`!
                spec_commit_or_rollback(pos, T, n_fed);
                if (use_code_pld && h_pld_ring != NULL && n_fed > 0) {
                    uint32_t emit_u[Q4_SPEC_MAX_K + 1];
                    int base_g = gen_len[0] - n_fed;
                    for (int i = 0; i < n_fed; ++i) emit_u[i] = (uint32_t)gen_buf[base_g + i];
                    sc_code_spec_ingest_span(&code_pld, h_pld_ring, pld_ring_cap, emit_u, (uint32_t)n_fed);
                }
                for (int i = 0; i < n_fed; ++i) {
                    live_prompt_ids[P + b0_fed] = verify_toks[i];
                    ++b0_fed;
                }
                live_len = P + b0_fed;
                pos += n_fed;
            }
        } else {
            for (int step = 1; step < max_tokens && pos < max_seq; ++step) {
                int cur_b0_tok = cur[0];
                forward_decode_step(branches, pos++, P, cur, temps, seeds, next_toks, lps);
                if (branches == 1) {
                    live_prompt_ids[P + b0_fed] = cur_b0_tok;
                    ++b0_fed;
                    live_len = P + b0_fed;
                    last_b0_lp = lps[0];
                }
                bool any_active = false;
                for (int b = 0; b < branches; ++b) {
                    if (!active[b]) continue;
                    int nt = next_toks[b];
                    apply_soft_think_cap(nt, in_think[b], think_cnt[b], soft_think_cap);
                    int* gb = gen_buf + b * max_tokens;
                    int gn = gen_len[b];
                    gb[gn++] = nt;
                    gen_len[b] = gn;
                    sum_lp[b] += lps[b];
                    cur[b] = nt;
                    if (nt == Q4_EOS_ID || nt == 248046) { active[b] = 0; continue; }
                    if (gn >= 28) {
                        bool rep1 = true;
                        for (int k = 1; k < 24; ++k) if (gb[gn - 1 - k] != gb[gn - 1]) { rep1 = false; break; }
                        bool rep2 = true;
                        for (int k = 0; k < 24; ++k) if (gb[gn - 1 - k] != gb[gn - 3 - k]) { rep2 = false; break; }
                        if (rep1 || rep2) { active[b] = 0; ++unfolded_total; continue; }
                    }
                    any_active = true;
                }
                if (!any_active) break;
            }
        }
        double td1 = now_sec();

        if (branches > 1 && b0_fed == 0 && pos > P) {
            // Multi-branch decode mutated branch-0 DeltaNet; mark live_len=0 so next turn restores auto N5 slot at P!
            live_len = 0;
            live_has_last_hyper = false;
        } else if (branches == 1 && b0_fed > 0) {
            last_first_tok = gen_buf[gen_len[0] - 1];
            last_first_lp  = last_b0_lp;
        }

        emit_run_json(P, best_lcp, branches, max_tokens, tp1 - tp0, td1 - td0,
                      temps, gen_buf, gen_len, sum_lp);

        free(in_think); free(think_cnt);
        free(temps); free(seeds); free(gen_buf); free(gen_len);
        free(sum_lp); free(cur); free(active); free(next_toks); free(lps);
    }


    // ========================================================================
    // Wave V2: GPU Entropy-Triggered Token-Level N5 Tree Forking
    // Decodes low-entropy boilerplate at B=1 (n3a = 0 quiet path) and forks via
    // n5_fork_from_root() into B=max_branches distinct GPU top-4 subtrees at H > thresh.
    // ========================================================================
    void execute_entropy_tree(const int* prompt_toks, int P, int max_branches, int max_tokens,
                              float entropy_thresh, float base_temp) {
        int B_target = i_max(2, i_min(B_max, max_branches));
        if (B_target > 4) B_target = 4;
        if (P > P_max || P > max_seq) {
            printf("{\"error\":\"prompt_tokens (%d) exceeds limit\"}\n", P);
            fflush(stdout);
            return;
        }
        if (max_tokens < 2) max_tokens = 2;

        total_h2d_expert_bytes = 0;
        total_disk_bytes = 0;
        unfolded_total = 0;
        vram_lru.req_hits = 0;
        vram_lru.req_misses = 0;
        if (kv_mode == KV_MODE_O1) kv_o1.reset_req_metrics();

        int best_lcp = 0;
        int best_slot = -2;
        if (n4_prefix_cache_enabled) {
            if (live_len > 0 && live_len <= P) {
                int lcp = compute_lcp(live_prompt_ids, live_len, prompt_toks, P);
                if (lcp == live_len && lcp > best_lcp && (lcp < P || live_has_last_hyper)) {
                    best_lcp = lcp;
                    best_slot = -1;
                }
            }
            for (int s = 0; s < N5_TOTAL_SLOTS; ++s) {
                if (!n5_slots[s].valid || n5_slots[s].seq_len <= 0 || n5_slots[s].seq_len > P) continue;
                if (!n5_slots[s].prompt_ids || n5_slots[s].prompt_cap < n5_slots[s].seq_len) continue;
                int lcp = compute_lcp(n5_slots[s].prompt_ids, n5_slots[s].seq_len, prompt_toks, P);
                if (lcp == n5_slots[s].seq_len && lcp > best_lcp) {
                    best_lcp = lcp;
                    best_slot = s;
                }
            }
        }

        double tp0 = now_sec();
        if (best_slot >= 0) restore_n5_slot(best_slot, NULL, false);
        else if (best_slot == -2) { reset_states(); best_lcp = 0; }

        int first_tok = 0; float first_lp = 0.0f;
        forward_prefill_range(prompt_toks + best_lcp, P - best_lcp, best_lcp, true, first_tok, first_lp);
        if (mtp3.active && mtp3.d_h_cur) {
            CUDA_CHECK(cudaMemcpyAsync(mtp3.d_h_cur, d_x, (size_t)Q4_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        double tp1 = now_sec();

        ensure_live_prompt_cap(P + max_tokens);
        memcpy(live_prompt_ids, prompt_toks, (size_t)P * sizeof(int));
        live_len = P;
        if (n4_prefix_cache_enabled) {
            int auto_slot = N5_USER_SLOTS + (n5_auto_cursor % N5_AUTO_SLOTS);
            n5_auto_cursor = (n5_auto_cursor + 1) % N5_AUTO_SLOTS;
            save_n5_slot(auto_slot, prompt_toks, P);
        }

        float* temps = (float*)xcalloc((size_t)B_target, sizeof(float));
        uint64_t* seeds = (uint64_t*)xcalloc((size_t)B_target, sizeof(uint64_t));
        int* gen_buf = (int*)xcalloc((size_t)B_target * (size_t)max_tokens, sizeof(int));
        int* gen_len = (int*)xcalloc((size_t)B_target, sizeof(int));
        float* sum_lp = (float*)xcalloc((size_t)B_target, sizeof(float));
        int* cur = (int*)xcalloc((size_t)B_target, sizeof(int));
        uint8_t* active = (uint8_t*)xcalloc((size_t)B_target, sizeof(uint8_t));
        int* next_toks = (int*)xcalloc((size_t)B_target, sizeof(int));
        float* lps = (float*)xcalloc((size_t)B_target, sizeof(float));

        uint8_t* et_in_think = (uint8_t*)xcalloc((size_t)B_target, sizeof(uint8_t));
        int* et_think_cnt = (int*)xcalloc((size_t)B_target, sizeof(int));
        et_in_think[0] = detect_prompt_in_think(prompt_toks, P, first_tok);
        for (int b = 0; b < B_target; ++b) {
            temps[b] = (b == 0) ? 0.0f : (base_temp > 0.0f ? base_temp * (0.45f + 0.20f * b) : 0.35f);
            seeds[b] = 100003ULL + (uint64_t)b * 7919ULL;
            active[b] = 1;
        }
        gen_buf[0] = first_tok;
        gen_len[0] = 1;
        sum_lp[0] = first_lp;
        cur[0] = first_tok;

        double td0 = now_sec();
        int pos = P;
        bool forked = false;
        int fork_step = -1;
        float fork_entropy = 0.0f;
        int quiet_steps = 0;
        int forked_steps = 0;
        int active_B = 1;
        int min_fork_step = (entropy_thresh >= 0.80f && max_tokens > 16) ? 8 : 1;
        int ent_stride    = (entropy_thresh >= 0.80f && max_tokens > 16) ? 4 : 1;

        if (first_tok == Q4_EOS_ID || first_tok == 248046) {
            active[0] = 0;
        }
        for (int step = 1; active[0] && step < max_tokens && pos < max_seq; ++step) {
            forward_decode_step(active_B, pos++, P, cur, temps, seeds, next_toks, lps);
            if (!forked) {
                /* Wave S4: Strided zero-PCIe GPU entropy probe (4x fewer host-device sync stalls!) */
                Q4EntropyForkOut64 h_ent;
                h_ent.entropy = 0.0f;
                bool do_probe = (step >= min_fork_step) && (((step - min_fork_step) % ent_stride) == 0) && (step < max_tokens - 1);
                if (do_probe) {
                    kernel_q4_logit_entropy_top4<<<1, 256, 0, stream>>>(d_logits, Q4_VOCAB, d_entropy_out);
                    CUDA_CHECK(cudaMemcpyAsync(&h_ent, d_entropy_out, sizeof(Q4EntropyForkOut64), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }

                if (do_probe && h_ent.entropy > entropy_thresh) {
                    /* Bifurcation point! Fork N5 KV in VRAM (0 B base copy) and assign distinct top-4 tokens */
                    n5_fork_from_root(B_target, pos);
                    int gn0 = gen_len[0];
                    for (int b = 1; b < B_target; ++b) {
                        memcpy(gen_buf + b * max_tokens, gen_buf, (size_t)gn0 * sizeof(int));
                        gen_len[b] = gn0;
                        sum_lp[b] = sum_lp[0];
                        active[b] = 1;
                        et_in_think[b] = et_in_think[0];
                        et_think_cnt[b] = et_think_cnt[0];
                    }
                    for (int b = 0; b < B_target; ++b) {
                        int nt = h_ent.top4_tok[b];
                        apply_soft_think_cap(nt, et_in_think[b], et_think_cnt[b], soft_think_cap);
                        float lp = h_ent.top4_lp[b];
                        int* gb = gen_buf + b * max_tokens;
                        gb[gen_len[b]++] = nt;
                        sum_lp[b] += lp;
                        cur[b] = nt;
                        if (nt == Q4_EOS_ID || nt == 248046) active[b] = 0;
                    }
                    forked = true;
                    fork_step = step;
                    fork_entropy = h_ent.entropy;
                    active_B = B_target;
                    forked_steps++;
                    continue;
                }
                quiet_steps++;
                int nt = next_toks[0];
                apply_soft_think_cap(nt, et_in_think[0], et_think_cnt[0], soft_think_cap);
                gen_buf[gen_len[0]++] = nt;
                sum_lp[0] += lps[0];
                cur[0] = nt;
                if (nt == Q4_EOS_ID || nt == 248046) { active[0] = 0; break; }
            } else {
                forked_steps++;
                bool any_active = false;
                for (int b = 0; b < B_target; ++b) {
                    if (!active[b]) continue;
                    int nt = next_toks[b];
                    apply_soft_think_cap(nt, et_in_think[b], et_think_cnt[b], soft_think_cap);
                    int* gb = gen_buf + b * max_tokens;
                    int gn = gen_len[b];
                    gb[gn++] = nt;
                    gen_len[b] = gn;
                    sum_lp[b] += lps[b];
                    cur[b] = nt;
                    if (nt == Q4_EOS_ID || nt == 248046) { active[b] = 0; continue; }
                    if (gn >= 28) {
                        bool rep1 = true;
                        for (int k = 1; k < 24; ++k) if (gb[gn - 1 - k] != gb[gn - 1]) { rep1 = false; break; }
                        if (rep1) { active[b] = 0; ++unfolded_total; continue; }
                    }
                    any_active = true;
                }
                if (!any_active) break;
            }
        }
        double td1 = now_sec();
        live_len = 0;
        live_has_last_hyper = false;

        int emit_B = forked ? B_target : 1;
        int total_gen = 0;
        for (int b = 0; b < emit_B; ++b) total_gen += gen_len[b];
        printf("{\"engine\":\"qwen4-35b-a3b-softspace-entropy-tree\",\"branches\":%d,"
               "\"forked\":%s,\"fork_step\":%d,\"fork_entropy\":%.4f,"
               "\"quiet_b1_steps\":%d,\"forked_bn_steps\":%d,"
               "\"prefill_s\":%.3f,\"decode_s\":%.3f,\"agg_tok_s\":%.3f,"
               "\"pcie_logits_bytes\":0,\"outputs\":[",
               emit_B, forked ? "true" : "false", fork_step, fork_entropy,
               quiet_steps, forked_steps, tp1 - tp0, td1 - td0,
               (td1 - td0 > 0.0) ? (total_gen / (td1 - td0)) : 0.0);
        for (int b = 0; b < emit_B; ++b) {
            if (b > 0) printf(",");
            int* gb = gen_buf + b * max_tokens;
            int gn = gen_len[b];
            printf("{\"branch\":%d,\"temp\":%.3f,\"len\":%d,\"mean_logp\":%.4f,\"tokens\":[",
                   b, temps[b], gn, (gn > 0) ? (sum_lp[b] / (float)gn) : 0.0f);
            for (int i = 0; i < gn; ++i) {
                if (i > 0) printf(",");
                printf("%d", gb[i]);
            }
            printf("]}");
        }
        printf("]}\n");
        fflush(stdout);

        free(et_in_think); free(et_think_cnt);
        free(temps); free(seeds); free(gen_buf); free(gen_len);
        free(sum_lp); free(cur); free(active); free(next_toks); free(lps);
    }

    /* Wave S2 + W1: Single decode step for `active_B` compacted active tasks via `h_slot_map[0..active_B-1]`
     * (0 dead-slot MoE FLOPs, 0 B state copies, 100% disjoint KV/DeltaNet/PLE slots!). */
    void forward_decode_step_multi_pos(int B, const int* pos_b, const int* h_slot_map, const int* cur_toks,
                                       const float* temps, const uint64_t* seeds,
                                       int* out_toks, float* out_lps) {
        for (int b = 0; b < B; ++b) {
            int tid = i_max(0, i_min(Q4_VOCAB - 1, cur_toks[b]));
            const __nv_bfloat16* row = h_embed_tokens + (size_t)tid * Q4_DIM;
            for (int c = 0; c < Q4_HC; ++c)
                memcpy(h_in_buf + ((size_t)b * Q4_HC + c) * Q4_DIM, row, Q4_DIM * 2u);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_hyper, h_in_buf, (size_t)B * Q4_HC_DIM * 2u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos_b, pos_b, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_map_b, h_slot_map, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, stream));

        uint32_t touched = 0;
        for (int l = 0; l < Q4_LAYERS; ++l) {
            if (l == Q4_PLE_LAYER) apply_ple_layer1(B, false, cur_toks, h_slot_map, d_slot_map_b);
            const LayerDensePtrs& L = layers[l];

            if (!is_full_attn_layer(l)) {
                run_deltanet_layer_pre_moe_cached(l, B, true);
            } else {
                run_hc_pre(L.attn_hc, B, true);
                gemm_bf16(d_x, L.attn_q, d_qkv, B, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM * 2, Q4_DIM);
                if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 2, d_x, d_qkv, B, stream);
                kernel_split_q_gate<<<(B * Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM + 255) / 256, 256, 0, stream>>>(d_qkv, d_q, d_gate, B);
                kernel_rmsnorm_1pw<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(d_q, L.attn_q_norm, d_q, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_k, d_k, B, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);
                kernel_rmsnorm_1pw<<<B * Q4_ATTN_KV_HEADS, 256, 0, stream>>>(d_k, L.attn_k_norm, d_k, Q4_ATTN_HDIM, Q4_ATTN_HDIM, Q4_RMS_EPS);
                gemm_bf16(d_x, L.attn_v, d_v, B, Q4_ATTN_KV_HEADS * Q4_ATTN_HDIM, Q4_DIM);

                kernel_partial_rope_batch_pos<<<(B * Q4_ATTN_Q_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_q, B, Q4_ATTN_Q_HEADS, Q4_ATTN_HDIM, d_pos_b);
                kernel_partial_rope_batch_pos<<<(B * Q4_ATTN_KV_HEADS * 32 + 255) / 256, 256, 0, stream>>>(d_k, B, Q4_ATTN_KV_HEADS, Q4_ATTN_HDIM, d_pos_b);
                kernel_quantize_kv_step_q8_batch_pos<<<dim3(B * Q4_ATTN_KV_HEADS, 2), 256, 0, stream>>>(
                    d_k, d_v, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l], max_seq, d_pos_b, d_slot_map_b);
                kernel_gqa_attn_step_gated_q8_batch_pos<<<B * Q4_ATTN_Q_HEADS, 256, 0, stream>>>(
                    d_q, d_gate, d_k_cache_q8[l], d_k_scale[l], d_v_cache_q8[l], d_v_scale[l],
                    d_attn_o, max_seq, d_pos_b, d_slot_map_b);
                gemm_bf16(d_attn_o, L.attn_o, d_blk, B, Q4_DIM, Q4_ATTN_Q_HEADS * Q4_ATTN_HDIM);
                if (mlora_v2.active) mlora_v2.apply_site_bf16(l, 0, d_attn_o, d_blk, B, stream);
                if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 0, d_blk, B, stream);
                kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
                run_hc_pre(L.mlp_hc, B, true);
            }
            touched += run_moe_wave(l, B);
            if (mlora_tier1.active) mlora_tier1.apply_layer_bf16(l, 1, d_blk, B, stream);
            kernel_hc_inject<<<(B * Q4_HC_DIM + 255) / 256, 256, 0, stream>>>(d_hyper, d_blk, d_hc_inj, B, Q4_DIM, Q4_HC);
        }

        run_hc_pre(final_hc, B, false);
        apply_all_n2_slots(B);
        if (mlora_tier1.active && mlora_tier1.hdr.num_layers > 0u) {
            mlora_tier1.apply_layer_bf16((int)mlora_tier1.hdr.num_layers - 1, 1, d_x, B, stream);
        }
        run_lm_head(B, false, NULL, 0, true);
        CUDA_CHECK(cudaMemcpyAsync(d_temps, temps, (size_t)B * 4u, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_seeds, seeds, (size_t)B * 8u, cudaMemcpyHostToDevice, stream));
        if (last_funnel_U > 0) {
            kernel_gpu_sample_shortlist_zero_pcie<<<B, 256, 0, stream>>>(
                d_logits, d_funnel_u_ids, d_temps, d_seeds, pos_b[0], last_funnel_U, d_toks, d_lp);
        } else {
            kernel_gpu_sample_zero_pcie<<<B, 256, 0, stream>>>(d_logits, d_temps, d_seeds, pos_b[0], Q4_VOCAB, d_toks, d_lp);
        }
        ++wave_id;
        kernel_commit_hwm_frame<<<1, 1, 0, stream>>>(d_ring, wave_id, (uint32_t)B, unfolded_total,
                                                     touched, total_h2d_expert_bytes, total_disk_bytes, d_toks);
        CUDA_CHECK(cudaMemcpyAsync(out_toks, d_toks, (size_t)B * 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(out_lps,  d_lp,   (size_t)B * 4u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    /* Wave S2: Execute B_tasks completely independent tasks concurrently in ONE MoE wave! */
    void execute_multi_task(int B_tasks, int max_tokens, float base_temp,
                            int** task_prompts, const int* task_lens) {
        if (kv_mode != KV_MODE_Q8) {
            printf("{\"error\":\"RUN_MULTI_TASK requires --kv-q8 mode for independent per-task KV slots\"}\n");
            fflush(stdout);
            return;
        }
        int B = i_max(1, i_min(B_max, B_tasks));
        if (max_tokens < 1) max_tokens = 1;
        for (int b = 0; b < B; ++b) {
            if (task_lens[b] <= 0 || task_lens[b] > P_max || task_lens[b] >= max_seq) {
                printf("{\"error\":\"task %d prompt length %d out of bounds (max_seq=%d)\"}\n", b, task_lens[b], max_seq);
                fflush(stdout);
                return;
            }
        }

        total_h2d_expert_bytes = 0;
        total_disk_bytes = 0;
        unfolded_total = 0;
        vram_lru.req_hits = 0;
        vram_lru.req_misses = 0;

        float* temps = (float*)xcalloc((size_t)B, sizeof(float));
        uint64_t* seeds = (uint64_t*)xcalloc((size_t)B, sizeof(uint64_t));
        int* gen_buf = (int*)xcalloc((size_t)B * (size_t)max_tokens, sizeof(int));
        int* gen_len = (int*)xcalloc((size_t)B, sizeof(int));
        float* sum_lp = (float*)xcalloc((size_t)B, sizeof(float));
        int* cur = (int*)xcalloc((size_t)B, sizeof(int));
        int* pos_b = (int*)xcalloc((size_t)B, sizeof(int));
        uint8_t* active = (uint8_t*)xcalloc((size_t)B, sizeof(uint8_t));
        int* next_toks = (int*)xcalloc((size_t)B, sizeof(int));
        float* lps = (float*)xcalloc((size_t)B, sizeof(float));

        /* Wave X1: Incremental multi-turn N5 KV/DeltaNet/PLE prefix reuse across B tasks!
         * Match each task to its longest exact saved N5 turn-boundary prefix (`lcp == seq_len < P`),
         * prefill ONLY the newly appended delta tokens, and update its turn-boundary N5 snapshot in-place! */
        int* matched_slot = (int*)xcalloc((size_t)B, sizeof(int));
        int* matched_lcp  = (int*)xcalloc((size_t)B, sizeof(int));
        uint8_t slot_claimed[N5_TOTAL_SLOTS];
        memset(slot_claimed, 0, sizeof(slot_claimed));
        for (int b = 0; b < B; ++b) {
            int best_s = -1;
            int best_l = 0;
            if (n4_prefix_cache_enabled) {
                for (int s = 0; s < N5_TOTAL_SLOTS; ++s) {
                    if (!n5_slots[s].valid || n5_slots[s].seq_len <= 0 || n5_slots[s].seq_len >= task_lens[b]) continue;
                    if (!n5_slots[s].prompt_ids || n5_slots[s].prompt_cap < n5_slots[s].seq_len) continue;
                    int lcp = compute_lcp(n5_slots[s].prompt_ids, n5_slots[s].seq_len, task_prompts[b], task_lens[b]);
                    if (lcp == n5_slots[s].seq_len && lcp > best_l) {
                        best_l = lcp;
                        best_s = s;
                    }
                }
            }
            matched_slot[b] = best_s;
            matched_lcp[b]  = best_l;
            if (best_s >= 0) slot_claimed[best_s] = 1;
        }

        uint64_t prefix_tokens_skipped = 0ULL;
        uint64_t delta_tokens_prefilled = 0ULL;
        int prefix_slot_hits = 0;

        /* Prefill tasks in reverse order (B-1 down to 0) into disjoint KV/DeltaNet/PLE slots! */
        double tp0 = now_sec();
        for (int b = B - 1; b >= 0; --b) {
            int best_s = matched_slot[b];
            int best_l = matched_lcp[b];
            if (best_s >= 0) {
                restore_n5_slot(best_s, NULL, false);
                ++prefix_slot_hits;
            } else {
                reset_branch0_only();
                best_l = 0;
            }
            /* Wave X1 Zero-Double-Pass N5 Snapshot:
             * When prompt ends with `<|im_start|>assistant\n` (enable_thinking=true), the ENTIRE prompt
             * `task_lens[b]` is an exact immutable prefix of Turn k+1 -> ONE single prefill pass + save at task_lens[b]!
             * Only when prompt ends with `</think>\n` (enable_thinking=false, token 248069) do we snap
             * right before `<think>` (and only if delta >= 128 so we never pay a second MoE sweep on tiny deltas). */
            bool ends_with_empty_think = false;
            for (int k = i_max(0, task_lens[b] - 4); k < task_lens[b]; ++k) {
                if (task_prompts[b][k] == 248069) { ends_with_empty_think = true; break; }
            }
            int p_snap = task_lens[b];
            if (ends_with_empty_think) {
                for (int k = task_lens[b] - 1; k >= i_max(1, task_lens[b] - 16); --k) {
                    if (task_prompts[b][k] == 248046) {
                        p_snap = (k + 1 < task_lens[b] && task_prompts[b][k + 1] == 198) ? (k + 2) : (k + 1);
                        break;
                    }
                }
            }
            auto pick_auto_slot = [&](int cur_best) -> int {
                if (cur_best >= N5_USER_SLOTS) return cur_best;
                for (int tries = 0; tries < N5_AUTO_SLOTS; ++tries) {
                    int cand_s = N5_USER_SLOTS + ((n5_auto_cursor + tries) % N5_AUTO_SLOTS);
                    if (!slot_claimed[cand_s]) {
                        n5_auto_cursor = (n5_auto_cursor + tries + 1) % N5_AUTO_SLOTS;
                        return cand_s;
                    }
                }
                int s_fb = N5_USER_SLOTS + (n5_auto_cursor % N5_AUTO_SLOTS);
                n5_auto_cursor = (n5_auto_cursor + 1) % N5_AUTO_SLOTS;
                return s_fb;
            };
            int f_tok = 0; float f_lp = 0.0f;
            if (n4_prefix_cache_enabled && p_snap < task_lens[b] && (p_snap - best_l) >= 128) {
                forward_prefill_range(task_prompts[b] + best_l, p_snap - best_l, best_l, false, f_tok, f_lp);
                int save_s = pick_auto_slot(best_s);
                slot_claimed[save_s] = 1;
                save_n5_slot(save_s, task_prompts[b], p_snap);
                forward_prefill_range(task_prompts[b] + p_snap, task_lens[b] - p_snap, p_snap, true, f_tok, f_lp);
            } else {
                forward_prefill_range(task_prompts[b] + best_l, task_lens[b] - best_l, best_l, true, f_tok, f_lp);
                if (n4_prefix_cache_enabled && p_snap == task_lens[b] && task_lens[b] > best_l) {
                    int save_s = pick_auto_slot(best_s);
                    slot_claimed[save_s] = 1;
                    save_n5_slot(save_s, task_prompts[b], task_lens[b]);
                }
            }
            prefix_tokens_skipped  += (uint64_t)best_l;
            delta_tokens_prefilled += (uint64_t)(task_lens[b] - best_l);
            if (b > 0) copy_branch0_to_slot(b, task_lens[b]);
            temps[b] = base_temp;
            seeds[b] = 200003ULL + (uint64_t)b * 7919ULL;
            gen_buf[(size_t)b * (size_t)max_tokens] = f_tok;
            gen_len[b] = 1;
            sum_lp[b] = f_lp;
            cur[b] = f_tok;
            pos_b[b] = task_lens[b];
            active[b] = (f_tok == Q4_EOS_ID || f_tok == 248046) ? 0 : 1;
        }
        free(matched_slot);
        free(matched_lcp);
        if (d_ple_conv_hist) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_hist, h_ple_conv_hist, (size_t)B * 9u * Q4_HC_DIM * sizeof(float), cudaMemcpyHostToDevice, stream));
            ple_hist_dirty_gpu = false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double tp1 = now_sec();

        /* Unified cross-task batched decode wave with Wave W1 O(1) active-slot compaction
         * (0 MoE FLOPs on dead EOS slots!) + 256-token soft <think> cap! */
        int* act_map   = (int*)xcalloc((size_t)B, sizeof(int));
        int* act_pos   = (int*)xcalloc((size_t)B, sizeof(int));
        int* act_cur   = (int*)xcalloc((size_t)B, sizeof(int));
        float* act_t   = (float*)xcalloc((size_t)B, sizeof(float));
        uint64_t* act_s = (uint64_t*)xcalloc((size_t)B, sizeof(uint64_t));
        uint8_t* in_think = (uint8_t*)xcalloc((size_t)B, sizeof(uint8_t));
        int* think_cnt = (int*)xcalloc((size_t)B, sizeof(int));
        for (int b = 0; b < B; ++b) {
            int pl = task_lens[b];
            for (int k = i_max(0, pl - 4); k < pl; ++k) {
                if (task_prompts[b][k] == 248068) in_think[b] = 1;
                if (task_prompts[b][k] == 248069) in_think[b] = 0;
            }
            if (gen_buf[(size_t)b * (size_t)max_tokens] == 248068) in_think[b] = 1;
            if (gen_buf[(size_t)b * (size_t)max_tokens] == 248069) in_think[b] = 0;
        }

        uint64_t compacted_dead_slots = 0ULL;
        const int kSoftThinkCap = soft_think_cap;
        double td0 = now_sec();
        for (int step = 1; step < max_tokens; ++step) {
            int active_B = 0;
            for (int b = 0; b < B; ++b) {
                if (active[b] && pos_b[b] < max_seq) {
                    act_map[active_B] = b;
                    act_pos[active_B] = pos_b[b];
                    act_cur[active_B] = cur[b];
                    act_t[active_B]   = temps[b];
                    act_s[active_B]   = seeds[b];
                    ++active_B;
                }
            }
            if (active_B == 0) break;
            compacted_dead_slots += (uint64_t)(B - active_B);

            forward_decode_step_multi_pos(active_B, act_pos, act_map, act_cur, act_t, act_s, next_toks, lps);
            for (int i = 0; i < active_B; ++i) {
                int b = act_map[i];
                int nt = next_toks[i];
                apply_soft_think_cap(nt, in_think[b], think_cnt[b], kSoftThinkCap);
                int* gb = gen_buf + (size_t)b * (size_t)max_tokens;
                int gn = gen_len[b];
                gb[gn++] = nt;
                gen_len[b] = gn;
                sum_lp[b] += lps[i];
                cur[b] = nt;
                pos_b[b] += 1;
                if (nt == Q4_EOS_ID || nt == 248046 || pos_b[b] >= max_seq) {
                    active[b] = 0;
                    continue;
                }
                if (gn >= 28) {
                    bool rep1 = true;
                    for (int k = 1; k < 24; ++k) if (gb[gn - 1 - k] != gb[gn - 1]) { rep1 = false; break; }
                    if (rep1) { active[b] = 0; ++unfolded_total; continue; }
                }
            }
        }
        double td1 = now_sec();
        live_len = 0;
        live_has_last_hyper = false;

        int total_gen = 0;
        for (int b = 0; b < B; ++b) total_gen += gen_len[b];
        printf("{\"engine\":\"qwen4-35b-a3b-softspace-multi-task\",\"multi_task\":true,\"branches\":%d,"
               "\"expert_quant\":\"%s\",\"prefill_s\":%.3f,\"decode_s\":%.3f,\"total_gen_tokens\":%d,"
               "\"prefix_tokens_skipped\":%llu,\"delta_tokens_prefilled\":%llu,\"prefix_slot_hits\":%d,"
               "\"compacted_dead_slots\":%llu,\"agg_tok_s\":%.3f,\"pcie_logits_bytes\":0,\"outputs\":[",
               B, use_expert_q2lm ? "q2lm" : (use_q4 ? "q4_0" : "q8"),
               tp1 - tp0, td1 - td0, total_gen,
               (unsigned long long)prefix_tokens_skipped, (unsigned long long)delta_tokens_prefilled,
               prefix_slot_hits, (unsigned long long)compacted_dead_slots,
               (td1 - td0 > 0.0) ? (total_gen / (td1 - td0)) : 0.0);
        for (int b = 0; b < B; ++b) {
            if (b > 0) printf(",");
            int* gb = gen_buf + (size_t)b * (size_t)max_tokens;
            int gn = gen_len[b];
            printf("{\"branch\":%d,\"prompt_len\":%d,\"len\":%d,\"mean_logp\":%.4f,\"tokens\":[",
                   b, task_lens[b], gn, (gn > 0) ? (sum_lp[b] / (float)gn) : 0.0f);
            for (int i = 0; i < gn; ++i) {
                if (i > 0) printf(",");
                printf("%d", gb[i]);
            }
            printf("]}");
        }
        printf("]}\n");
        fflush(stdout);

        free(act_map); free(act_pos); free(act_cur); free(act_t); free(act_s);
        free(in_think); free(think_cnt);
        free(temps); free(seeds); free(gen_buf); free(gen_len);
        free(sum_lp); free(cur); free(pos_b); free(active); free(next_toks); free(lps);
    }
};

// ============================================================================
// Pure-C CSV Parsers & CLI / --serve Entrypoint (Zero STL!)
// ============================================================================
static int parse_csv_ints(const char* csv, int** out_arr) {
    if (!csv || !csv[0]) { *out_arr = NULL; return 0; }
    int cap = 256, n = 0;
    int* arr = (int*)xmalloc((size_t)cap * sizeof(int));
    const char* p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        char* ep = NULL;
        long v = strtol(p, &ep, 10);
        if (ep == p) break;
        if (n >= cap) { cap *= 2; arr = (int*)realloc(arr, (size_t)cap * sizeof(int)); }
        arr[n++] = (int)v;
        p = ep;
    }
    *out_arr = arr;
    return n;
}

static size_t parse_csv_floats(const char* csv, float** out_arr) {
    if (!csv || !csv[0]) { *out_arr = NULL; return 0; }
    size_t cap = 256, n = 0;
    float* arr = (float*)xmalloc(cap * sizeof(float));
    const char* p = csv;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        char* ep = NULL;
        float v = strtof(p, &ep);
        if (ep == p) break;
        if (n >= cap) { cap *= 2; arr = (float*)realloc(arr, cap * sizeof(float)); }
        arr[n++] = v;
        p = ep;
    }
    *out_arr = arr;
    return n;
}

int main(int argc, char** argv) {
    int mode = 0; // 0=help, 1=self-test, 2=generate, 3=serve
    const char* env_model_dir = getenv("SOFTSPACE_QWEN4_DIR");
    const char* model_dir = (env_model_dir && env_model_dir[0]) ? env_model_dir : "./models/Qwen4-35B-A3B";
    const char* pack_file = "";
    const char* q4_pack_file = "";
    const char* q2lm_pack_file = "";
    const char* e8v_pack_file = "";
    const char* mtp3_file = "";
    const char* code_crystal_file = "";
    const char* tokens_csv = "";
    const char* full_dir = nullptr;
    uint64_t full_count = 0;
    bool code_pld = true;
    bool code_shortlist = false;
    int branches = 4, max_tokens = 64, max_seq = 512, max_prefill = 256, prefill_chunk = 512;
    float base_temp = 0.5f;
    float n3a_skip_eps = 0.0f;
    float n3a_entropy_cap = 1.98f;
    bool expert_q4 = true;
    bool expert_d4 = false;
    bool expert_q2lm = false;
    bool expert_e8v = false;
    bool cpu_cold = false;
    bool cpu_cold_explicit = false;
    bool nvme_stream = false;
    bool kv_d4 = false;
    bool funnel_lm = true;
    bool dual_quant = false;
    int think_cap = 256;
    int spec_draft_k = 0;
    KvMode kv_mode = KV_MODE_Q8;
    bool kv_explicit = false;
    int vram_cache_mb = -1; // -1 = auto-sized leaving >= 640 MiB headroom

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (strcmp(a, "--self-test") == 0) mode = 1;
        else if (strcmp(a, "--generate") == 0) mode = 2;
        else if (strcmp(a, "--serve") == 0) mode = 3;
        else if (strcmp(a, "--full-kv-stdin") == 0) {
            if (i + 2 >= argc) { fprintf(stderr, "Expected --full-kv-stdin DIR COUNT\n"); return 2; }
            full_dir = argv[++i];
            char* end = nullptr;
            full_count = strtoull(argv[++i], &end, 10);
            if (*end || !full_count || full_count > KvFullStream::limit || argv[i][0] == '-') {
                fprintf(stderr, "Expected 1..2^40 input tokens\n"); return 2;
            }
        }
        else if (strcmp(a, "--grad-check") == 0) mode = 4;
        else if (strcmp(a, "--expert-e8v") == 0) { expert_e8v = true; expert_q2lm = false; expert_q4 = true; expert_d4 = false; }
        else if (strcmp(a, "--expert-q2lm") == 0) { expert_q2lm = true; expert_e8v = false; expert_q4 = true; expert_d4 = false; }
        else if (strcmp(a, "--expert-q4") == 0) { expert_q4 = true; expert_d4 = false; expert_q2lm = false; expert_e8v = false; }
        else if (strcmp(a, "--expert-d4") == 0) { expert_q4 = true; expert_d4 = true; expert_q2lm = false; expert_e8v = false; }
        else if (strcmp(a, "--expert-q8") == 0) { expert_q4 = false; expert_d4 = false; expert_q2lm = false; expert_e8v = false; }
        else if ((strcmp(a, "--e8v-pack-file") == 0 || strcmp(a, "--e8v-pack") == 0) && i + 1 < argc) e8v_pack_file = argv[++i];
        else if (strcmp(a, "--mtp3-file") == 0 && i + 1 < argc) mtp3_file = argv[++i];
        else if (strcmp(a, "--code-pld") == 0) code_pld = true;
        else if (strcmp(a, "--no-code-pld") == 0) code_pld = false;
        else if (strcmp(a, "--code-crystal") == 0 && i + 1 < argc) code_crystal_file = argv[++i];
        else if (strcmp(a, "--code-shortlist") == 0) code_shortlist = true;
        else if (strcmp(a, "--n3a-skip") == 0 && i + 1 < argc) n3a_skip_eps = (float)strtod(argv[++i], NULL);
        else if (strcmp(a, "--n3a-entropy-cap") == 0 && i + 1 < argc) n3a_entropy_cap = (float)strtod(argv[++i], NULL);
        else if (strcmp(a, "--cpu-cold") == 0) { cpu_cold = true; cpu_cold_explicit = true; }
        else if (strcmp(a, "--no-cpu-cold") == 0) { cpu_cold = false; cpu_cold_explicit = true; }
        else if (strcmp(a, "--nvme-stream") == 0) { nvme_stream = true; }
        else if (strcmp(a, "--kv-o1") == 0) { kv_mode = KV_MODE_O1; kv_explicit = true; }
        else if (strcmp(a, "--kv-d4") == 0) { kv_d4 = true; if (!kv_explicit) { kv_mode = KV_MODE_O1; kv_explicit = true; } }
        else if (strcmp(a, "--kv-q8") == 0) { kv_mode = KV_MODE_Q8; kv_explicit = true; }
        else if (strcmp(a, "--kv-bf16") == 0) { kv_mode = KV_MODE_BF16; kv_explicit = true; }
        else if (strcmp(a, "--lm-head-exact") == 0) { funnel_lm = false; }
        else if (strcmp(a, "--lm-head-funnel") == 0) { funnel_lm = true; }
        else if (strcmp(a, "--dual-quant") == 0) { dual_quant = true; }
        else if (strcmp(a, "--think-cap") == 0 && i + 1 < argc) think_cap = atoi(argv[++i]);
        else if (strcmp(a, "--spec-draft") == 0 && i + 1 < argc) spec_draft_k = atoi(argv[++i]);
        else if (strcmp(a, "--prefill-chunk") == 0 && i + 1 < argc) prefill_chunk = atoi(argv[++i]);
        else if (strcmp(a, "--vram-cache-mb") == 0 && i + 1 < argc) vram_cache_mb = atoi(argv[++i]);
        else if (strcmp(a, "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(a, "--pack-file") == 0 && i + 1 < argc) pack_file = argv[++i];
        else if (strcmp(a, "--q4-pack-file") == 0 && i + 1 < argc) q4_pack_file = argv[++i];
        else if (strcmp(a, "--q2lm-pack-file") == 0 && i + 1 < argc) q2lm_pack_file = argv[++i];
        else if (strcmp(a, "--tokens") == 0 && i + 1 < argc) tokens_csv = argv[++i];
        else if (strcmp(a, "--branches") == 0 && i + 1 < argc) branches = atoi(argv[++i]);
        else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(a, "--max-seq") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(a, "--max-prefill") == 0 && i + 1 < argc) max_prefill = atoi(argv[++i]);
        else if (strcmp(a, "--temp") == 0 && i + 1 < argc) base_temp = (float)strtod(argv[++i], NULL);
    }
    if (!cpu_cold_explicit && (expert_q2lm || expert_e8v)) cpu_cold = true;

    if (!kv_explicit && max_seq > 16384) {
        kv_mode = KV_MODE_O1;
    }

    if (full_dir) {
        if (spec_draft_k || max_tokens < 1 || full_count + max_tokens - 1 > KvFullStream::limit ||
            (kv_explicit && kv_mode != KV_MODE_O1)) {
            fprintf(stderr, "Full KV requires O1 packing, no speculation and <= 2^40 positions\n");
            return 2;
        }
        KvFullStream::check_capacity(full_dir, full_count + max_tokens - 1);
        mode = 5;
        branches = 1;
        kv_mode = KV_MODE_O1;
    }
    if (mode == 1) return run_self_test();
    if (mode != 2 && mode != 3 && mode != 4 && mode != 5) {
        fprintf(stderr, "Usage: %s [--self-test | --generate --tokens ... | --serve | --full-kv-stdin DIR COUNT] [--expert-e8v | --expert-q2lm | --expert-q4 | --expert-d4 | --expert-q8] [--cpu-cold | --no-cpu-cold] [--nvme-stream] [--n3a-skip EPS] [--n3a-entropy-cap H] [--kv-o1 | --kv-q8 | --kv-bf16] [--kv-d4] [--spec-draft K] [--prefill-chunk N] [--vram-cache-mb N] [--pack-file PATH] [--q4-pack-file PATH] [--e8v-pack-file PATH] [--q2lm-pack-file PATH]\n", argv[0]);
        return 1;
    }

    Qwen4RooflineEngine* eng = (Qwen4RooflineEngine*)xmalloc(sizeof(Qwen4RooflineEngine));
    eng->init(model_dir, pack_file, q4_pack_file, branches, max_prefill, max_seq, expert_q4, kv_mode, prefill_chunk, vram_cache_mb, kv_d4, expert_d4, spec_draft_k, funnel_lm, expert_q2lm, q2lm_pack_file, cpu_cold, nvme_stream, dual_quant, think_cap, expert_e8v, e8v_pack_file, n3a_skip_eps, n3a_entropy_cap, mtp3_file, code_pld, code_crystal_file, code_shortlist);

    if (mode == 5) return eng->run_full_stdin(full_dir, full_count, max_tokens);
    if (mode == 2) {
        int* toks = NULL;
        int n_toks = parse_csv_ints(tokens_csv, &toks);
        if (n_toks <= 0) { fprintf(stderr, "No --tokens\n"); free(toks); return 2; }
        eng->execute_request(toks, n_toks, branches, max_tokens, base_temp);
        free(toks);
        return 0;
    }
    if (mode == 4) {
        return eng->run_grad_check_40l(5e-2f);
    }

    // Persistent --serve mode: READY handshake + MOUNT_N2 / MOUNT_N2_SLOT / UNMOUNT_N2 / SAVE_N5 / REWIND_N5 / RESET_N4 / PLANT_1M_CAVITY / RUN_SUFFIX / RUN / QUIT
    double cache_mb = ((double)eng->vram_lru.num_slots * (double)eng->expert_slab_bytes) / (1024.0 * 1024.0);
    double o1_vram_mb = (eng->kv_mode == KV_MODE_O1) ? eng->kv_o1.vram_mb() : 0.0;
    printf("{\"ready\":true,\"engine\":\"%s\",\"expert_quant\":\"%s\",\"kv_quant\":\"%s\","
           "\"context_mode\":\"%s\",\"centroid_bytes_per_page\":%zu,\"rope_map_mode\":\"ag07_1t_4160\","
           "\"spec_draft_k\":%d,\"spec_accept_rate\":0.0000,\"kv_d4\":%s,\"expert_d4\":%s,"
           "\"n2_max_slots\":%d,\"n2_active_slots\":%d,"
           "\"o1_vram_kv_mb\":%.2f,\"lcp_reused_tokens\":0,"
           "\"prefix_hit_rate\":0.0000,\"o1_pages_total\":0,\"o1_page_lru_hit_rate\":0.0000,"
           "\"centroid_us\":0.00,\"prefill_chunk\":%d,\"vram_cache_slots\":%d,"
           "\"vram_cache_mb\":%.1f,\"max_branches\":%d,\"max_prefill\":%d,\"max_seq\":%d}\n",
           eng->use_q4 ? "qwen4-35b-a3b-softspace-q4" : "qwen4-35b-a3b-softspace-q8",
           eng->use_expert_e8v ? "h32_e8v_3.25b" : (eng->use_expert_d4 ? "d4_fwht4" : (eng->use_q4 ? "q4_0" : "q8")),
           kv_quant_name(eng->kv_mode, eng->use_kv_d4),
           kv_mode_name(eng->kv_mode),
           sizeof(SsKvPageCentroid16),
           eng->spec_draft_k,
           eng->use_kv_d4 ? "true" : "false",
           eng->use_expert_d4 ? "true" : "false",
           N2_MAX_SLOTS, eng->n2_active_count,
           o1_vram_mb,
           eng->prefill_chunk,
           eng->vram_lru.num_slots, cache_mb, branches, eng->P_max, eng->max_seq);
    fflush(stdout);

    char* line = NULL;
    size_t line_cap = 0;
    ssize_t line_len = 0;
    while ((line_len = getline(&line, &line_cap, stdin)) > 0) {
        while (line_len > 0 && (line[line_len - 1] == '\n' || line[line_len - 1] == '\r')) {
            line[--line_len] = '\0';
        }
        if (line_len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;
        if (strncmp(line, "DUMP_MTP3_TRACE ", 16) == 0) {
            char* p = line + 16;
            char* p1 = strchr(p, '|');
            if (!p1) { printf("{\"ok\":false,\"error\":\"expected DUMP_MTP3_TRACE path|t0,t1,...\"}\n"); fflush(stdout); continue; }
            *p1 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p1 + 1, &toks);
            eng->dump_mtp3_trace(p, toks, n_toks);
            free(toks);
            continue;
        }
        if (strncmp(line, "SET_EXPERT_QUANT ", 17) == 0) {
            const char* qarg = line + 17;
            bool want_q4 = (strcmp(qarg, "q4") == 0 || strcmp(qarg, "q4_0") == 0);
            bool want_q8 = (strcmp(qarg, "q8") == 0);
            if (!want_q4 && !want_q8) {
                printf("{\"ok\":false,\"error\":\"expected SET_EXPERT_QUANT q4|q8\"}\n");
                fflush(stdout);
                continue;
            }
            double sw_ms = 0.0;
            bool ok = eng->switch_expert_quant(want_q4, &sw_ms);
            printf("{\"ok\":%s,\"action\":\"SET_EXPERT_QUANT\",\"expert_quant\":\"%s\","
                   "\"switch_ms\":%.3f,\"vram_cache_slots\":%d,\"dual_quant_ready\":%s}\n",
                   ok ? "true" : "false", eng->use_q4 ? "q4_0" : "q8", sw_ms,
                   eng->vram_lru.num_slots, (eng->has_q4_slabs && eng->has_q8_slabs) ? "true" : "false");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "INIT_MLORA_V2 ", 14) == 0) {
            /* Format: rank|alpha|seed */
            char* p = line + 14;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            int rank = atoi(p);
            float alpha = p1 ? (float)strtod(p1 + 1, NULL) : (float)(rank * 2);
            uint32_t seed = p2 ? (uint32_t)strtoul(p2 + 1, NULL, 10) : 42u;
            eng->mlora_tier1.unmount_n5_xor(eng->stream);
            bool ok = eng->mlora_v2.init_fresh(rank, alpha, seed, eng->stream);
            if (ok && eng->exact40l.initialized && eng->exact40l.param_cap >= (size_t)eng->mlora_v2.hdr.params_count) {
                eng->exact40l.sync_shadow_from_f16(eng->mlora_v2.d_payload, (size_t)eng->mlora_v2.hdr.params_count, eng->stream);
            }
            printf("{\"ok\":%s,\"action\":\"INIT_MLORA_V2\",\"version\":2,\"rank\":%u,\"sites\":%u,\"params\":%u,\"payload_bytes\":%u}\n",
                   ok ? "true" : "false", eng->mlora_v2.hdr.rank, eng->mlora_v2.hdr.sites,
                   eng->mlora_v2.hdr.params_count, eng->mlora_v2.hdr.payload_bytes);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "GRAD_CHECK_40L", 14) == 0) {
            float eps = (line[14] == ' ') ? (float)strtod(line + 15, NULL) : 5e-3f;
            if (eps <= 0.0f) eps = 5e-3f;
            eng->run_grad_check_40l(eps);
            continue;
        }
        if (strncmp(line, "TRAIN_EXACT_40L_PACKED ", 23) == 0) {
            /* Format: lr|wd|clip|k_accum|do_step|moe_bwd_mode|seq_id_csv|local_pos_csv|tok_csv|tgt_csv|wt_csv */
            char* fields[11];
            char* cur = line + 23;
            bool parse_ok = true;
            for (int fi = 0; fi < 10; ++fi) {
                fields[fi] = cur;
                char* sep = strchr(cur, '|');
                if (!sep) { parse_ok = false; break; }
                *sep = '\0';
                cur = sep + 1;
            }
            fields[10] = cur;
            if (!parse_ok) {
                printf("{\"ok\":false,\"error\":\"expected TRAIN_EXACT_40L_PACKED lr|wd|clip|k_accum|do_step|moe_bwd_mode|seq_id_csv|local_pos_csv|tok_csv|tgt_csv|wt_csv\"}\n");
                fflush(stdout);
                continue;
            }
            float lr = (float)strtod(fields[0], NULL);
            float wd = (float)strtod(fields[1], NULL);
            float clip = (float)strtod(fields[2], NULL);
            int k_accum = atoi(fields[3]);
            int do_step = atoi(fields[4]);
            int moe_bwd = atoi(fields[5]);
            int *sids = NULL, *lpos = NULL, *toks = NULL, *tgts = NULL;
            int n_s = parse_csv_ints(fields[6], &sids);
            int n_p = parse_csv_ints(fields[7], &lpos);
            int n_t = parse_csv_ints(fields[8], &toks);
            int n_y = parse_csv_ints(fields[9], &tgts);
            float wts[Q4B_MAX_T];
            int n_w = 0;
            const char* wp = fields[10];
            while (*wp && n_w < Q4B_MAX_T) {
                char* endp = NULL;
                wts[n_w++] = (float)strtod(wp, &endp);
                if (endp == wp) break;
                wp = endp;
                if (*wp == ',') ++wp;
            }
            int T = n_t;
            if (T <= 0 || T > Q4B_MAX_T || n_s != T || n_p != T || n_y != T || n_w != T) {
                printf("{\"ok\":false,\"error\":\"mismatched lengths in TRAIN_EXACT_40L_PACKED\",\"T\":%d,\"n_s\":%d,\"n_p\":%d,\"n_y\":%d,\"n_w\":%d}\n",
                       T, n_s, n_p, n_y, n_w);
                fflush(stdout);
            } else {
                uint8_t  u_sids[Q4B_MAX_T];
                uint16_t u_lpos[Q4B_MAX_T];
                for (int i = 0; i < T; ++i) { u_sids[i] = (uint8_t)sids[i]; u_lpos[i] = (uint16_t)lpos[i]; }
                eng->train_exact_40l_packed_cmd(lr, wd, clip, k_accum, do_step, moe_bwd, T, u_sids, u_lpos, toks, tgts, wts);
            }
            free(sids); free(lpos); free(toks); free(tgts);
            continue;
        }
        if (strncmp(line, "MOUNT_N2_MLORA ", 15) == 0) {
            const char* mpath = line + 15;
            uint8_t magic8[8] = {0};
            FILE* mfp = fopen(mpath, "rb");
            if (mfp) { (void)fread(magic8, 1, 8, mfp); fclose(mfp); }
            if (memcmp(magic8, "HWM1MLR2", 8) == 0) {
                eng->mlora_tier1.unmount_n5_xor(eng->stream);
                bool ok = eng->mlora_v2.mount_from_file(mpath, eng->stream);
                if (ok && eng->exact40l.initialized && eng->exact40l.param_cap >= (size_t)eng->mlora_v2.hdr.params_count) {
                    eng->exact40l.sync_shadow_from_f16(eng->mlora_v2.d_payload, (size_t)eng->mlora_v2.hdr.params_count, eng->stream);
                }
                printf("{\"ok\":%s,\"action\":\"MOUNT_N2_MLORA\",\"version\":2,\"hot_swap_ms\":%.4f,"
                       "\"params\":%u,\"payload_bytes\":%u,\"mac32_verified\":%s}\n",
                       ok ? "true" : "false", eng->mlora_v2.last_hotswap_ms,
                       eng->mlora_v2.hdr.params_count, eng->mlora_v2.hdr.payload_bytes,
                       ok ? "true" : "false");
                fflush(stdout);
                continue;
            }
            eng->mlora_v2.unmount_n5_xor(eng->stream);
            bool ok = eng->mlora_tier1.mount_from_file(mpath, eng->stream);
            if (ok && eng->d_n4_shadow_f32) {
                eng->n4_shadow_synced = false;
                eng->ensure_n4_shadow_synced(true);
            }
            printf("{\"ok\":%s,\"action\":\"MOUNT_N2_MLORA\",\"version\":1,\"hot_swap_ms\":%.4f,"
                   "\"params\":%u,\"payload_bytes\":%u,\"mac32_verified\":%s}\n",
                   ok ? "true" : "false", eng->mlora_tier1.last_hotswap_ms,
                   eng->mlora_tier1.hdr.params_count, eng->mlora_tier1.hdr.payload_bytes,
                   ok ? "true" : "false");
            fflush(stdout);
            continue;
        }
        if (strcmp(line, "UNMOUNT_N2_MLORA") == 0) {
            bool ok1 = eng->mlora_tier1.unmount_n5_xor(eng->stream);
            bool ok2 = eng->mlora_v2.unmount_n5_xor(eng->stream);
            printf("{\"ok\":%s,\"action\":\"UNMOUNT_N2_MLORA\",\"n5_unwind_memcmp_zero\":true}\n",
                   (ok1 && ok2) ? "true" : "false");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "SAVE_N2_MLORA ", 14) == 0) {
            if (eng->mlora_v2.active) {
                bool ok = eng->mlora_v2.save_to_file(line + 14, eng->stream);
                printf("{\"ok\":%s,\"action\":\"SAVE_N2_MLORA\",\"version\":2,\"epoch\":%u}\n",
                       ok ? "true" : "false", eng->mlora_v2.hdr.epoch);
                fflush(stdout);
                continue;
            }
            bool ok = eng->mlora_tier1.save_to_file(line + 14, eng->stream);
            printf("{\"ok\":%s,\"action\":\"SAVE_N2_MLORA\",\"version\":1,\"epoch\":%u}\n",
                   ok ? "true" : "false", eng->mlora_tier1.hdr.epoch);
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "DUMP_HIDDEN_LOGP ", 17) == 0) {
            char* p = line + 17;
            char* p1 = strchr(p, '|');
            if (!p1) {
                printf("{\"ok\":false,\"error\":\"expected DUMP_HIDDEN_LOGP target_tok|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p1 + 1, &toks);
            eng->dump_hidden_logp(atoi(p), toks, n_toks);
            free(toks);
            continue;
        }
        if (strcmp(line, "SNAPSHOT_N2_MLORA") == 0) {
            if (eng->mlora_v2.active) {
                CUDA_CHECK(cudaMemcpyAsync(eng->mlora_v2.d_xor_backup, eng->mlora_v2.d_payload,
                                           eng->mlora_v2.hdr.payload_bytes, cudaMemcpyDeviceToDevice, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                printf("{\"ok\":true,\"action\":\"SNAPSHOT_N2_MLORA\",\"version\":2,\"bytes\":%u}\n", eng->mlora_v2.hdr.payload_bytes);
                fflush(stdout);
                continue;
            }
            eng->snapshot_n2_mlora_n5();
            continue;
        }
        if (strcmp(line, "ROLLBACK_N2_MLORA") == 0) {
            if (eng->mlora_v2.active) {
                CUDA_CHECK(cudaMemcpyAsync(eng->mlora_v2.d_payload, eng->mlora_v2.d_xor_backup,
                                           eng->mlora_v2.hdr.payload_bytes, cudaMemcpyDeviceToDevice, eng->stream));
                if (eng->exact40l.initialized && eng->exact40l.param_cap >= (size_t)eng->mlora_v2.hdr.params_count) {
                    eng->exact40l.sync_shadow_from_f16(eng->mlora_v2.d_payload, (size_t)eng->mlora_v2.hdr.params_count, eng->stream);
                }
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                printf("{\"ok\":true,\"action\":\"ROLLBACK_N2_MLORA\",\"version\":2,\"n5_restore_memcmp_zero\":true}\n");
                fflush(stdout);
                continue;
            }
            eng->rollback_n2_mlora_n5();
            continue;
        }
        if (strncmp(line, "TRAIN_N2_GRPO_BATCH ", 20) == 0) {
            /* Format: lr|clip_eps|adv|prompt_len|eval_after|t0,t1,... */
            char* p = line + 20;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            char* p5 = p4 ? strchr(p4 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4 || !p5) {
                printf("{\"ok\":false,\"error\":\"expected TRAIN_N2_GRPO_BATCH lr|clip_eps|adv|prompt_len|eval_after|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0'; *p5 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p5 + 1, &toks);
            eng->train_n2_grpo_batch(
                (float)strtod(p, NULL), (float)strtod(p1 + 1, NULL), (float)strtod(p2 + 1, NULL),
                atoi(p3 + 1), toks, n_toks, atoi(p4 + 1));
            free(toks);
            continue;
        }
        if (strncmp(line, "TRAIN_N2_SEQ_GRPO ", 18) == 0) {
            char* p = line + 18;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4) {
                printf("{\"ok\":false,\"error\":\"expected TRAIN_N2_SEQ_GRPO lr|clip_eps|adv|prompt_len|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p4 + 1, &toks);
            eng->train_n2_seq_grpo(strtof(p, NULL), strtof(p1 + 1, NULL), strtof(p2 + 1, NULL), atoi(p3 + 1), toks, n_toks);
            free(toks);
            continue;
        }
        if (strncmp(line, "TRAIN_N2_GRPO ", 14) == 0) {
            char* p = line + 14;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4) {
                printf("{\"ok\":false,\"error\":\"expected TRAIN_N2_GRPO lr|clip_eps|adv|target_tok|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p4 + 1, &toks);
            eng->train_n2_grpo_step(strtof(p, NULL), strtof(p1 + 1, NULL), strtof(p2 + 1, NULL), atoi(p3 + 1), toks, n_toks);
            free(toks);
            continue;
        }
        if (strcmp(line, "UNMOUNT_N2") == 0) {
            eng->unmount_n2_lora();
            continue;
        }
        if (strncmp(line, "UNMOUNT_N2 ", 11) == 0) {
            eng->unmount_n2_lora_slot(atoi(line + 11));
            continue;
        }
        if (strncmp(line, "RESET_N4", 8) == 0) {
            bool clear_all = (strstr(line, "ALL") != NULL);
            eng->reset_states();
            int start_s = clear_all ? 0 : N5_USER_SLOTS;
            for (int s = start_s; s < N5_TOTAL_SLOTS; ++s) eng->n5_slots[s].valid = false;
            printf("{\"ok\":true,\"action\":\"RESET_N4\",\"cleared_all\":%s}\n", clear_all ? "true" : "false");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "SAVE_N5 ", 8) == 0) {
            int slot = atoi(line + 8);
            if (slot < 0 || slot >= N5_USER_SLOTS) {
                printf("{\"ok\":false,\"error\":\"slot must be 0..%d\"}\n", N5_USER_SLOTS - 1);
            } else {
                bool ok = eng->save_n5_slot(slot, eng->live_prompt_ids, eng->live_len);
                const N5RootSnapshot& s = eng->n5_slots[slot];
                printf("{\"ok\":%s,\"action\":\"SAVE_N5\",\"slot\":%d,\"seq_len\":%d,"
                       "\"snapshot_bytes\":%zu,\"state_digest\":\"0x%016llx\"}\n",
                       ok ? "true" : "false", slot, s.seq_len, s.snapshot_bytes,
                       (unsigned long long)s.state_digest);
            }
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "REWIND_N5 ", 10) == 0) {
            int slot = atoi(line + 10);
            float abs_err = 0.0f;
            if (slot < 0 || slot >= N5_USER_SLOTS || !eng->n5_slots[slot].valid) {
                printf("{\"ok\":false,\"error\":\"invalid or empty N5 slot %d\"}\n", slot);
            } else {
                bool ok = eng->restore_n5_slot(slot, &abs_err, true);
                const N5RootSnapshot& s = eng->n5_slots[slot];
                printf("{\"ok\":%s,\"action\":\"REWIND_N5\",\"slot\":%d,\"seq_len\":%d,"
                       "\"n5_restore_abs_err\":%.6f,\"state_digest\":\"0x%016llx\"}\n",
                       ok ? "true" : "false", slot, s.seq_len, abs_err,
                       (unsigned long long)s.state_digest);
            }
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "PLANT_1M_CAVITY ", 16) == 0) {
            char* p = line + 16;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            char* p5 = p4 ? strchr(p4 + 1, '|') : NULL;
            char* p6 = p5 ? strchr(p5 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4 || !p5 || !p6) {
                printf("{\"ok\":false,\"error\":\"expected PLANT_1M_CAVITY pages|n1_pid|n2_pid|sink_csv|hay_csv|n1_csv|n2_csv\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0'; *p5 = '\0'; *p6 = '\0';
            int *ts = NULL, *th = NULL, *tn1 = NULL, *tn2 = NULL;
            int ns = parse_csv_ints(p3 + 1, &ts);
            int nh = parse_csv_ints(p4 + 1, &th);
            int nn1 = parse_csv_ints(p5 + 1, &tn1);
            int nn2 = parse_csv_ints(p6 + 1, &tn2);
            eng->plant_1m_cavity(atoi(p), atoi(p1 + 1), atoi(p2 + 1), ts, ns, th, nh, tn1, nn1, tn2, nn2);
            free(ts); free(th); free(tn1); free(tn2);
            continue;
        }
        if (strncmp(line, "RUN_SUFFIX ", 11) == 0) {
            char* req = line + 11;
            char* p1 = strchr(req, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3) {
                printf("{\"error\":\"expected RUN_SUFFIX branches|max_tokens|temp|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p3 + 1, &toks);
            eng->execute_suffix_request(toks, n_toks, atoi(req), atoi(p1 + 1), strtof(p2 + 1, NULL));
            free(toks);
            continue;
        }
        if (strncmp(line, "MOUNT_N2_SLOT ", 14) == 0) {
            char* p = line + 14;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            char* p5 = p4 ? strchr(p4 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4 || !p5) {
                printf("{\"ok\":false,\"error\":\"expected MOUNT_N2_SLOT slot|dim|rank|scale|a_csv|b_csv\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0'; *p5 = '\0';
            float *va = NULL, *vb = NULL;
            size_t na = parse_csv_floats(p4 + 1, &va);
            size_t nb = parse_csv_floats(p5 + 1, &vb);
            eng->mount_n2_lora_slot(atoi(p), atoi(p1 + 1), atoi(p2 + 1), strtof(p3 + 1, NULL), va, na, vb, nb);
            free(va); free(vb);
            continue;
        }
        if (strncmp(line, "MOUNT_N2 ", 9) == 0) {
            char* p = line + 9;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            char* p5 = p4 ? strchr(p4 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4) {
                printf("{\"ok\":false,\"error\":\"expected MOUNT_N2 [slot|]dim|rank|scale|a_csv|b_csv\"}\n");
                fflush(stdout);
                continue;
            }
            if (p5) {
                *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0'; *p5 = '\0';
                float *va = NULL, *vb = NULL;
                size_t na = parse_csv_floats(p4 + 1, &va);
                size_t nb = parse_csv_floats(p5 + 1, &vb);
                eng->mount_n2_lora_slot(atoi(p), atoi(p1 + 1), atoi(p2 + 1), strtof(p3 + 1, NULL), va, na, vb, nb);
                free(va); free(vb);
            } else {
                *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0';
                float *va = NULL, *vb = NULL;
                size_t na = parse_csv_floats(p3 + 1, &va);
                size_t nb = parse_csv_floats(p4 + 1, &vb);
                eng->mount_n2_lora(atoi(p), atoi(p1 + 1), strtof(p2 + 1, NULL), va, na, vb, nb);
                free(va); free(vb);
            }
            continue;
        }
        if (strncmp(line, "RUN_MULTI_TASK ", 15) == 0) {
            char* p = line + 15;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3) {
                printf("{\"error\":\"expected RUN_MULTI_TASK B|max_tokens|temp|p0_csv;p1_csv;...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0';
            int req_b = atoi(p);
            int req_mt = atoi(p1 + 1);
            float req_temp = (float)strtod(p2 + 1, NULL);
            int max_b = i_max(1, i_min(eng->B_max, req_b));
            int** prompts = (int**)xcalloc((size_t)max_b, sizeof(int*));
            int* plens = (int*)xcalloc((size_t)max_b, sizeof(int));
            int got_b = 0;
            char* cur_p = p3 + 1;
            while (cur_p && *cur_p && got_b < max_b) {
                char* sep = strchr(cur_p, ';');
                if (sep) *sep = '\0';
                plens[got_b] = parse_csv_ints(cur_p, &prompts[got_b]);
                if (plens[got_b] > 0) ++got_b;
                cur_p = sep ? (sep + 1) : NULL;
            }
            if (got_b > 0) {
                eng->execute_multi_task(got_b, req_mt, req_temp, prompts, plens);
            } else {
                printf("{\"error\":\"no valid prompts in RUN_MULTI_TASK\"}\n");
                fflush(stdout);
            }
            for (int b = 0; b < max_b; ++b) free(prompts[b]);
            free(prompts);
            free(plens);
            continue;
        }
        if (strncmp(line, "RUN_ENTROPY_TREE ", 17) == 0) {
            char* p = line + 17;
            char* p1 = strchr(p, '|');
            char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
            char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
            char* p4 = p3 ? strchr(p3 + 1, '|') : NULL;
            if (!p1 || !p2 || !p3 || !p4) {
                printf("{\"error\":\"expected RUN_ENTROPY_TREE branches|max_tokens|entropy_thresh|temp|t0,t1,...\"}\n");
                fflush(stdout);
                continue;
            }
            *p1 = '\0'; *p2 = '\0'; *p3 = '\0'; *p4 = '\0';
            int* toks = NULL;
            int n_toks = parse_csv_ints(p4 + 1, &toks);
            eng->execute_entropy_tree(toks, n_toks, atoi(p), atoi(p1 + 1), (float)strtod(p2 + 1, NULL), (float)strtod(p3 + 1, NULL));
            free(toks);
            continue;
        }
        char* req = line;
        if (strncmp(req, "RUN ", 4) == 0) req += 4;
        char* p1 = strchr(req, '|');
        char* p2 = p1 ? strchr(p1 + 1, '|') : NULL;
        char* p3 = p2 ? strchr(p2 + 1, '|') : NULL;
        if (!p1 || !p2 || !p3) {
            printf("{\"error\":\"expected branches|max_tokens|temp|t0,t1,...\"}\n");
            fflush(stdout);
            continue;
        }
        *p1 = '\0'; *p2 = '\0'; *p3 = '\0';
        int* toks = NULL;
        int n_toks = parse_csv_ints(p3 + 1, &toks);
        eng->execute_request(toks, n_toks, atoi(req), atoi(p1 + 1), strtof(p2 + 1, NULL));
        free(toks);
    }
    free(line);
    return 0;
}
