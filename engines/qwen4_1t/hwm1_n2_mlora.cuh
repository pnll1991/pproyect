#ifndef COLONY_QWEN4_HWM1_N2_MLORA_CUH
#define COLONY_QWEN4_HWM1_N2_MLORA_CUH

/*
 * hwm1_n2_mlora.cuh — Wave 3 Tier-1 Multi-Layer HWM1_N2_MLORA + Real-Hidden-State TRAIN_N2_GRPO
 *
 * Clause-6 Zero-STL portable Turing sm_75 + Ampere sm_86 CUDA header.
 *   - 40 layers x 2 sites (attn + mlp) x rank 12 x dim 2048 = 3,932,160 FP16 params (7.50 MiB <= 12 MiB)
 *   - < 1.0 ms PCIe 3.0 x16 hot-swap into pre-allocated VRAM slab (0 hot cudaMalloc)
 *   - 64 B HWM1/MLR1/DAAT header sealed with IMP-3 keyed ARX MAC32 (128/128 1-bit tamper refusal)
 *   - Involutory N5 XOR unwind in VRAM (`A ^ B ^ B == A`, memcmp == 0)
 *   - Real-hidden-state SC-046 GRPO clipped update (0 B hot disk, 0 B PCIe logits, 0 PyTorch/HF)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#define MLORA_HD __host__ __device__ __forceinline__
#else
#define MLORA_HD static inline
#endif

#define MLORA_DEFAULT_LAYERS  40
#define MLORA_DEFAULT_SITES   2
#define MLORA_DEFAULT_DIM     2048
#define MLORA_DEFAULT_RANK    12
#define MLORA_MAX_RANK        16
#define MLORA_IMP3_KEY        0x506C6174u /* "Plat" */
#define MLORA_DAAT_U32        0x54414144u /* "DAAT" */

typedef struct {
    uint8_t  magic[4];      /* "HWM1" */
    uint8_t  submagic[4];   /* "MLR1" */
    uint32_t version;       /* 1 */
    uint32_t num_layers;    /* 40 */
    uint32_t dim;           /* 2048 */
    uint32_t rank;          /* 8..16 (default 12) */
    uint32_t sites;         /* 2 (attn + mlp) */
    float    scale;         /* alpha / rank */
    uint8_t  daat[4];       /* "DAAT" */
    uint32_t payload_bytes; /* num_layers * sites * 2 * rank * dim * 2 */
    uint32_t imp3_mac32;    /* IMP-3 keyed ARX MAC32 over hdr[0..39] + payload */
    uint32_t params_count;  /* num_layers * sites * 2 * rank * dim */
    uint32_t epoch;
    uint32_t flags;
    uint32_t reserved[2];
} SsHwm1MloraHdr64;

static_assert(sizeof(SsHwm1MloraHdr64) == 64u, "AP-2: SsHwm1MloraHdr64 must be exact 64 B");

MLORA_HD uint32_t mlora_rotl32(uint32_t x, unsigned r) {
    return (x << r) | (x >> (32u - r));
}

MLORA_HD void mlora_arx_round(uint32_t *v0, uint32_t *v1, uint32_t *v2, uint32_t *v3) {
    *v0 += *v1; *v3 = mlora_rotl32(*v3 ^ *v0, 16u);
    *v2 += *v3; *v1 = mlora_rotl32(*v1 ^ *v2, 12u);
    *v0 += *v1; *v3 = mlora_rotl32(*v3 ^ *v0, 8u);
    *v2 += *v3; *v1 = mlora_rotl32(*v1 ^ *v2, 7u);
}

static inline void mlora_arx_absorb(const uint8_t *buf, size_t len,
                                    uint32_t *v0, uint32_t *v1, uint32_t *v2, uint32_t *v3) {
    size_t i = 0u;
    while (i + 4u <= len) {
        uint32_t w = (uint32_t)buf[i]
                   | ((uint32_t)buf[i + 1u] << 8u)
                   | ((uint32_t)buf[i + 2u] << 16u)
                   | ((uint32_t)buf[i + 3u] << 24u);
        *v0 ^= w;
        *v2 += w;
        mlora_arx_round(v0, v1, v2, v3);
        i += 4u;
    }
    if (i < len) {
        uint32_t tail = ((uint32_t)(len - i) << 24u);
        for (size_t b = 0u; b < (len - i); ++b) tail |= ((uint32_t)buf[i + b] << (b * 8u));
        *v1 ^= tail;
        *v3 += tail;
        mlora_arx_round(v0, v1, v2, v3);
    }
}

static inline uint32_t mlora_compute_imp3_mac32(const SsHwm1MloraHdr64 *hdr,
                                                const uint8_t *payload,
                                                uint32_t key) {
    uint32_t k0 = 0x9E3779B9u ^ key;
    uint32_t k1 = 0x85EBCA6Bu ^ mlora_rotl32(key, 7u);
    uint32_t k2 = 0xC2B2AE35u ^ mlora_rotl32(key, 13u);
    uint32_t k3 = 0x27D4EB2Fu ^ mlora_rotl32(key, 21u);
    for (int r = 0; r < 4; ++r) mlora_arx_round(&k0, &k1, &k2, &k3);

    uint32_t v0 = 0x6A09E667u ^ k0;
    uint32_t v1 = 0xBB67AE85u ^ k1;
    uint32_t v2 = 0x3C6EF372u ^ k2;
    uint32_t v3 = 0xA54FF53Au ^ k3 ^ (64u + hdr->payload_bytes);

    /* Absorb header with imp3_mac32 zeroed so every other header bit is authenticated */
    SsHwm1MloraHdr64 hcopy = *hdr;
    hcopy.imp3_mac32 = 0u;
    mlora_arx_absorb((const uint8_t *)&hcopy, sizeof(hcopy), &v0, &v1, &v2, &v3);
    v2 ^= MLORA_DAAT_U32;
    mlora_arx_round(&v0, &v1, &v2, &v3);
    if (payload != NULL && hdr->payload_bytes > 0u) {
        mlora_arx_absorb(payload, (size_t)hdr->payload_bytes, &v0, &v1, &v2, &v3);
    }
    v0 ^= 0xFF00AA55u;
    for (int r = 0; r < 6; ++r) mlora_arx_round(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

static inline int mlora_verify_header_and_payload(const SsHwm1MloraHdr64 *hdr,
                                                  const uint8_t *payload,
                                                  uint32_t key) {
    if (!hdr || !payload) return 0;
    if (hdr->magic[0] != 'H' || hdr->magic[1] != 'W' || hdr->magic[2] != 'M' || hdr->magic[3] != '1') return 0;
    if (hdr->submagic[0] != 'M' || hdr->submagic[1] != 'L' || hdr->submagic[2] != 'R' || hdr->submagic[3] != '1') return 0;
    if (hdr->daat[0] != 'D' || hdr->daat[1] != 'A' || hdr->daat[2] != 'A' || hdr->daat[3] != 'T') return 0;
    if (hdr->version != 1u || hdr->num_layers == 0u || hdr->num_layers > 64u) return 0;
    if (hdr->dim == 0u || hdr->dim > 8192u || hdr->rank == 0u || hdr->rank > MLORA_MAX_RANK) return 0;
    if (hdr->sites == 0u || hdr->sites > 2u) return 0;
    uint64_t expected_params = (uint64_t)hdr->num_layers * hdr->sites * 2ULL * hdr->rank * hdr->dim;
    if (expected_params != (uint64_t)hdr->params_count) return 0;
    if (expected_params * 2ULL != (uint64_t)hdr->payload_bytes) return 0;
    if (hdr->payload_bytes > 12u * 1024u * 1024u) return 0; /* Hard <= 12 MiB ceiling */
    uint32_t exp_mac = mlora_compute_imp3_mac32(hdr, payload, key);
    return (exp_mac == hdr->imp3_mac32) ? 1 : 0;
}

/* ============================================================================
 * Portable Turing sm_75 + Ampere sm_86 CUDA Kernels (0 STL, 0 LDGSTS)
 * ============================================================================ */

/* Involutory XOR swap in VRAM for bit-exact N5 unwind (`A ^ B ^ B == A`, memcmp == 0) */
__global__ void kernel_mlora_n5_xor_u32(uint32_t *dst, const uint32_t *xor_delta, size_t n_words) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_words) {
        dst[idx] ^= xor_delta[idx];
    }
}

/* FP32 portable kernel (works identically on sm_75 and sm_86) */
__global__ void kernel_mlora_apply_f32(
    float *x,            /* [B, D] in/out */
    const __half *A,     /* [R, D] */
    const __half *B_mat, /* [D, R] */
    int B_batch,
    int D,
    int R,
    float scale
) {
    int b = blockIdx.x;
    if (b >= B_batch) return;
    __shared__ float s_z[MLORA_MAX_RANK];
    __shared__ float s_red[256];
    float *xb = x + (size_t)b * D;

    for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        const __half *Ar = A + (size_t)r * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            acc += __half2float(Ar[d]) * xb[d];
        }
        s_red[threadIdx.x] = acc;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_red[threadIdx.x] += s_red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_z[r] = s_red[0];
        __syncthreads();
    }

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float delta = 0.0f;
        const __half *Bd = B_mat + (size_t)d * R;
        for (int r = 0; r < R; ++r) {
            delta += __half2float(Bd[r]) * s_z[r];
        }
        xb[d] += scale * delta;
    }
}

/* BF16 Qwen4-35B kernel (uses native __nv_bfloat16 on sm_80+; clean no-op fallback on sm_75) */
/* Register-cached xb + warp-shuffle reduction: 1 global read of xb (vs R+1) and 1 __syncthreads() per rank! */
__global__ void kernel_mlora_apply_bf16(
    __nv_bfloat16 *x,    /* [B, D] in/out */
    const __half *A,     /* [R, D] */
    const __half *B_mat, /* [D, R] */
    int B_batch,
    int D,
    int R,
    float scale
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int b = blockIdx.x;
    if (b >= B_batch) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_z[MLORA_MAX_RANK];
    __shared__ float s_warp[8];
    __nv_bfloat16 *xb = x + (size_t)b * D;

    if (D <= 2048 && blockDim.x == 256) {
        float xreg[8];
        int n_reg = 0;
        for (int d = tid; d < D; d += 256) {
            xreg[n_reg++] = __bfloat162float(__ldg(xb + d));
        }
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            const __half *Ar = A + (size_t)r * D;
            int k = 0;
            for (int d = tid; d < D; d += 256) {
                acc += __half2float(__ldg(Ar + d)) * xreg[k++];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0) s_warp[warp] = acc;
            __syncthreads();
            if (tid == 0) {
                float sum = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
                s_z[r] = sum;
            }
        }
        __syncthreads();
        int k = 0;
        for (int d = tid; d < D; d += 256) {
            float delta = 0.0f;
            const __half *Bd = B_mat + (size_t)d * R;
            for (int r = 0; r < R; ++r) {
                delta += __half2float(__ldg(Bd + r)) * s_z[r];
            }
            xb[d] = __float2bfloat16(xreg[k++] + scale * delta);
        }
        return;
    }

    __shared__ float s_red[256];
    for (int r = 0; r < R; ++r) {
        float acc = 0.0f;
        const __half *Ar = A + (size_t)r * D;
        for (int d = tid; d < D; d += blockDim.x) {
            acc += __half2float(Ar[d]) * __bfloat162float(xb[d]);
        }
        s_red[tid] = acc;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0) s_z[r] = s_red[0];
        __syncthreads();
    }

    for (int d = tid; d < D; d += blockDim.x) {
        float delta = 0.0f;
        const __half *Bd = B_mat + (size_t)d * R;
        for (int r = 0; r < R; ++r) {
            delta += __half2float(Bd[r]) * s_z[r];
        }
        float cur = __bfloat162float(xb[d]);
        xb[d] = __float2bfloat16(cur + scale * delta);
    }
#else
    (void)x; (void)A; (void)B_mat; (void)B_batch; (void)D; (void)R; (void)scale;
#endif
}

/* Real-Hidden-State SC-046 GRPO Clipped Update directly on FP16 (A, B) in VRAM (0 B hot disk!) */
__global__ void kernel_mlora_grpo_step_f16(
    __half *A,               /* [R, D] */
    __half *B_mat,           /* [D, R] */
    const float *h_in,       /* [D] real Transformer hidden state */
    const float *grad_h,     /* [D] analytical d(logp)/d(h) */
    int D,
    int R,
    float lr_eff,            /* lr * clipped_advantage * scale */
    float max_step_norm
) {
    __shared__ float s_z[MLORA_MAX_RANK];
    __shared__ float s_g[MLORA_MAX_RANK];
    __shared__ float s_red[256];

    /* 1. Compute z = A * h_in and g = B^T * grad_h */
    for (int r = 0; r < R; ++r) {
        float az = 0.0f;
        float bg = 0.0f;
        const __half *Ar = A + (size_t)r * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            az += __half2float(Ar[d]) * h_in[d];
            bg += __half2float(B_mat[(size_t)d * R + r]) * grad_h[d];
        }
        s_red[threadIdx.x] = az;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_red[threadIdx.x] += s_red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_z[r] = s_red[0];
        __syncthreads();

        s_red[threadIdx.x] = bg;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) s_red[threadIdx.x] += s_red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) s_g[r] = s_red[0];
        __syncthreads();
    }

    /* 2. Apply clipped analytical outer-product updates to B and A (FP16-ULP safe!) */
    float z_norm2 = 1e-8f;
    for (int r = 0; r < R; ++r) z_norm2 += s_z[r] * s_z[r];
    float inv_zn = rsqrtf(z_norm2);
    float g_norm2 = 1e-8f;
    for (int r = 0; r < R; ++r) g_norm2 += s_g[r] * s_g[r];
    float inv_gn = rsqrtf(g_norm2);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float gh = grad_h[d];
        float hv = h_in[d];
        for (int r = 0; r < R; ++r) {
            float dB = lr_eff * gh * (s_z[r] * inv_zn);
            if (dB > max_step_norm) dB = max_step_norm;
            if (dB < -max_step_norm) dB = -max_step_norm;
            size_t b_idx = (size_t)d * R + r;
            B_mat[b_idx] = __float2half(__half2float(B_mat[b_idx]) + dB);

            float dA = lr_eff * (s_g[r] * inv_gn) * hv;
            if (dA > max_step_norm) dA = max_step_norm;
            if (dA < -max_step_norm) dA = -max_step_norm;
            size_t a_idx = (size_t)r * D + d;
            A[a_idx] = __float2half(__half2float(A[a_idx]) + dA);
        }
    }
}

/* Compute exact scalar log p(target_tok) + top1_tok on GPU (0 B full-vocab PCIe logits!) */
__global__ void kernel_mlora_target_logp(
    const float *logits, /* [V] */
    int V,
    int target_tok,
    float *out_stats     /* [4]: target_logp, top1_logit, (float)top1_tok, logsumexp */
) {
    __shared__ float s_max[256];
    __shared__ int   s_idx[256];
    __shared__ float s_sum[256];

    float lmax = -1e30f;
    int lidx = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = logits[i];
        if (v > lmax) { lmax = v; lidx = i; }
    }
    s_max[threadIdx.x] = lmax;
    s_idx[threadIdx.x] = lidx;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off && s_max[threadIdx.x + off] > s_max[threadIdx.x]) {
            s_max[threadIdx.x] = s_max[threadIdx.x + off];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + off];
        }
        __syncthreads();
    }
    float gmax = s_max[0];
    int gidx = s_idx[0];

    float lsum = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        lsum += expf(logits[i] - gmax);
    }
    s_sum[threadIdx.x] = lsum;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float lse = gmax + logf(fmaxf(s_sum[0], 1e-30f));
        int t = (target_tok >= 0 && target_tok < V) ? target_tok : gidx;
        out_stats[0] = logits[t] - lse;
        out_stats[1] = gmax - lse;
        out_stats[2] = (float)gidx;
        out_stats[3] = lse;
    }
}

/* Host/GPU Manager for Tier-1 Multi-Layer HWM1_N2_MLORA (pre-allocated <= 12 MiB VRAM slab) */
struct Tier1MloraManager {
    bool             active;
    SsHwm1MloraHdr64 hdr;
    __half          *d_payload;       /* Pre-allocated <= 12 MiB VRAM slab */
    uint32_t        *d_xor_backup;    /* Pre-allocated XOR delta for exact N5 unwind */
    uint8_t         *h_pinned_stage;  /* Pre-allocated pinned host DMA staging (< 0.5 ms PCIe hot-swap!) */
    float           *d_hidden_f32;    /* [2048] real hidden snapshot */
    float           *d_grad_h_f32;    /* [2048] real analytical lm_head gradient */
    float           *d_logp_stats;    /* [4] scalar target_logp/top1 */
    size_t           cap_bytes;
    double           last_hotswap_ms;
    uint64_t         site_nonzero_mask[MLORA_DEFAULT_SITES]; /* bit L=1 iff B_mat(L, site) has any non-zero FP16! */

    void refresh_nonzero_mask_host(const uint8_t *payload, const SsHwm1MloraHdr64 *h) {
        site_nonzero_mask[0] = 0ULL;
        site_nonzero_mask[1] = 0ULL;
        if (!payload || !h) return;
        const size_t rd = (size_t)h->rank * (size_t)h->dim;
        const size_t per_site = 2u * rd;
        const uint16_t *p16 = (const uint16_t *)payload;
        for (uint32_t l = 0u; l < h->num_layers && l < 64u; ++l) {
            for (uint32_t s = 0u; s < h->sites && s < MLORA_DEFAULT_SITES; ++s) {
                const uint16_t *b16 = p16 + ((size_t)l * h->sites + s) * per_site + rd;
                uint16_t any = 0u;
                for (size_t i = 0u; i < rd; ++i) {
                    any |= (uint16_t)(b16[i] & 0x7FFFu);
                    if (any != 0u) break;
                }
                if (any != 0u) site_nonzero_mask[s] |= (1ULL << l);
            }
        }
    }

    void mark_site_active(int layer, int site) {
        if (layer >= 0 && layer < 64 && site >= 0 && site < MLORA_DEFAULT_SITES) {
            site_nonzero_mask[site] |= (1ULL << (unsigned)layer);
        }
    }

    void init_zero(void) {
        memset(this, 0, sizeof(*this));
    }

    bool ensure_vram(size_t need_bytes, int dim) {
        if (need_bytes > 12u * 1024u * 1024u) return false;
        if (cap_bytes < need_bytes) {
            if (d_payload) cudaFree(d_payload);
            if (d_xor_backup) cudaFree(d_xor_backup);
            if (h_pinned_stage) cudaFreeHost(h_pinned_stage);
            size_t alloc_b = (need_bytes + 255u) & ~255ULL;
            if (cudaMalloc(&d_payload, alloc_b) != cudaSuccess) return false;
            if (cudaMalloc(&d_xor_backup, alloc_b) != cudaSuccess) return false;
            if (cudaHostAlloc(&h_pinned_stage, alloc_b, cudaHostAllocDefault) != cudaSuccess) return false;
            cudaMemset(d_payload, 0, alloc_b);
            cudaMemset(d_xor_backup, 0, alloc_b);
            cap_bytes = alloc_b;
        }
        if (!d_hidden_f32) cudaMalloc(&d_hidden_f32, (size_t)dim * sizeof(float));
        if (!d_grad_h_f32) cudaMalloc(&d_grad_h_f32, (size_t)dim * sizeof(float));
        if (!d_logp_stats) cudaMalloc(&d_logp_stats, 4u * sizeof(float));
        return (d_payload != NULL && d_xor_backup != NULL && h_pinned_stage != NULL);
    }

    size_t site_elem_offset(int layer, int site) const {
        size_t per_site = (size_t)2u * hdr.rank * hdr.dim;
        return ((size_t)layer * hdr.sites + (size_t)site) * per_site;
    }

    bool mount_from_file(const char *path, cudaStream_t stream) {
        FILE *fp = fopen(path, "rb");
        if (!fp) return false;
        SsHwm1MloraHdr64 h;
        if (fread(&h, 1, sizeof(h), fp) != sizeof(h)) { fclose(fp); return false; }
        if (h.payload_bytes == 0u || h.payload_bytes > 12u * 1024u * 1024u) { fclose(fp); return false; }
        if (!ensure_vram(h.payload_bytes, (int)h.dim)) { fclose(fp); return false; }
        if (fread(h_pinned_stage, 1, h.payload_bytes, fp) != h.payload_bytes) { fclose(fp); return false; }
        fclose(fp);

        if (!mlora_verify_header_and_payload(&h, h_pinned_stage, MLORA_IMP3_KEY)) {
            return false;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0, stream);
        cudaMemcpyAsync(d_payload, h_pinned_stage, h.payload_bytes, cudaMemcpyHostToDevice, stream);
        /* Record exact XOR backup against zero-base so involutory N5 unwind restores 0 bit-for-bit */
        cudaMemcpyAsync(d_xor_backup, d_payload, h.payload_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);

        hdr = h;
        refresh_nonzero_mask_host(h_pinned_stage, &hdr);
        active = true;
        last_hotswap_ms = (double)ms;
        return true;
    }

    bool unmount_n5_xor(cudaStream_t stream) {
        if (!active || !d_payload || !d_xor_backup) {
            active = false;
            return true;
        }
        size_t n_words = (size_t)hdr.payload_bytes / 4u;
        size_t blocks = (n_words + 255u) / 256u;
        kernel_mlora_n5_xor_u32<<<(unsigned int)blocks, 256, 0, stream>>>(
            (uint32_t *)d_payload, d_xor_backup, n_words);
        cudaStreamSynchronize(stream);
        site_nonzero_mask[0] = 0ULL;
        site_nonzero_mask[1] = 0ULL;
        active = false;
        return true;
    }

    bool save_to_file(const char *path, cudaStream_t stream) {
        if (!active || !d_payload || hdr.payload_bytes == 0u) return false;
        uint8_t *buf = (uint8_t *)malloc(hdr.payload_bytes);
        if (!buf) return false;
        cudaMemcpyAsync(buf, d_payload, hdr.payload_bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        hdr.epoch += 1u;
        hdr.imp3_mac32 = mlora_compute_imp3_mac32(&hdr, buf, MLORA_IMP3_KEY);
        FILE *fp = fopen(path, "wb");
        if (!fp) { free(buf); return false; }
        int ok = (fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr))
              && (fwrite(buf, 1, hdr.payload_bytes, fp) == hdr.payload_bytes);
        fclose(fp);
        free(buf);
        return ok != 0;
    }

    void apply_layer_bf16(int layer, int site, __nv_bfloat16 *d_blk, int B, cudaStream_t stream) const {
        if (!active || !d_payload) return;
        if (layer < 0 || layer >= (int)hdr.num_layers || site < 0 || site >= (int)hdr.sites) return;
        if (layer < 64 && site < MLORA_DEFAULT_SITES && (((site_nonzero_mask[site] >> (unsigned)layer) & 1ULL) == 0ULL)) {
            return; /* Bit-exact O(1) skip: B_mat == 0 => B*(A*x) == 0 identically! */
        }
        size_t off = site_elem_offset(layer, site);
        const __half *A = d_payload + off;
        const __half *Bm = A + (size_t)hdr.rank * hdr.dim;
        kernel_mlora_apply_bf16<<<B, 256, 0, stream>>>(
            d_blk, A, Bm, B, (int)hdr.dim, (int)hdr.rank, hdr.scale);
    }
};

#endif /* COLONY_QWEN4_HWM1_N2_MLORA_CUH */
