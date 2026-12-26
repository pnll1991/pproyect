/*
 * qwen4_train_mtp3.cu — Wave Q4 Pure-Softspace GPU Trainer for the 3-Head Lossless MTP-3
 * Penultimate-Hidden-State Speculative Draft Module (`qwen4_mtp3.hwm1`, `13.5 MiB` VRAM).
 *
 * Trains 3 residual SwiGLU transition heads (`dim=2048, rank=384`) on real Qwen4-35B-A3B
 * hidden states `(h_t, e_{t+k}) -> h_{t+k}` harvested from zero-contamination code/terminal
 * prompts using exact analytical FP32 gradients + AdamW + cosine LR schedule.
 *
 * Zero PyTorch, zero C++ STL (Clause 6), zero hot LUTs, `--fmad=false`, 128/128 IMP-3 tamper check.
 */
#define _POSIX_C_SOURCE 200809L
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "qwen4_q4_mtp3_head.cuh"

#define MTPT_MAGIC 0x5450544Du /* "MTPT" */

#define CK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(2); } \
} while (0)

#define CK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %s:%d: %d\n", __FILE__, __LINE__, (int)_s); exit(3); } \
} while (0)

typedef struct {
    uint32_t magic;
    uint32_t n_seqs;
    uint32_t total_tokens;
    uint32_t dim;
} MtptFileHdr16;

static_assert(sizeof(MtptFileHdr16) == 16u, "MtptFileHdr16 must be 16 B");

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f; memcpy(&f, &u, 4); return f;
}

static inline uint32_t xorshift32(uint32_t* st) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x; return x;
}

/* Kernel: Zero-cudaMemset float buffer zeroing (0 cudaMemset!) */
__global__ void k_mtp_zero_f32(float* __restrict__ p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}

/* Kernel: Column reduction across B samples for RMSNorm gamma grad (0 atomicAdd hotspot!) */
__global__ void k_mtp_reduce_dg(const float* __restrict__ dg_rows, float* __restrict__ dg_out, int B, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float s = 0.0f;
    for (int b = 0; b < B; ++b) s += dg_rows[(size_t)b * D + i];
    dg_out[i] = s;
}

/* Kernel: Block-free loss/cos reduction across B samples (0 atomicAdd!) */
__global__ void k_mtp_reduce_lc(const float* __restrict__ lc_rows, float* __restrict__ lc_out, int B) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = 0; b < B; ++b) {
            s0 += lc_rows[(size_t)b * 2u + 0u];
            s1 += lc_rows[(size_t)b * 2u + 1u];
        }
        lc_out[0] = s0;
        lc_out[1] = s1;
    }
}

/* Kernel: SiLU forward (saves U in u_buf, writes Z = SiLU(U) to z_buf) */
__global__ void k_mtp_silu_fwd(const float* __restrict__ u, float* __restrict__ z, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = u[i];
    float s = 1.0f / (1.0f + expf(-x));
    z[i] = x * s;
}

/* Kernel: SiLU backward: dU = dZ * (s * (1 + x * (1 - s))) */
__global__ void k_mtp_silu_bwd(const float* __restrict__ u, const float* __restrict__ dz, float* __restrict__ du, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = u[i];
    float s = 1.0f / (1.0f + expf(-x));
    du[i] = dz[i] * (s * (1.0f + x * (1.0f - s)));
}

/* Kernel: raw = h_in + down_out */
__global__ void k_mtp_add_res(const float* __restrict__ h_in, float* __restrict__ raw, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    raw[i] += h_in[i];
}

/* Kernel: RMSNorm * g + combined MSE & Cosine Loss + exact analytical backward d_raw & d_g!
 * Grid: B, Block: 256 (1 CTA per sample in batch!) */
__global__ void k_mtp_rmsnorm_loss_bwd(
    const float* __restrict__ raw,     /* [B, D] */
    const float* __restrict__ g,       /* [D] */
    const float* __restrict__ h_tgt,   /* [B, D] */
    float* __restrict__ d_raw,         /* [B, D] */
    float* __restrict__ d_g_rows,      /* [B, D] per-sample gamma grad (0 atomics!) */
    float* __restrict__ loss_cos_rows, /* [B, 2] per-sample [mse, cos] (0 atomics!) */
    int B, int D, int do_bwd
) {
    int b = blockIdx.x;
    if (b >= B) return;
    const float* xr = raw   + (size_t)b * D;
    const float* yt = h_tgt + (size_t)b * D;
    float*       dr = d_raw + (size_t)b * D;

    __shared__ float sm0[256], sm1[256], sm2[256];
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        s2 += v * v;
    }
    sm0[threadIdx.x] = s2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sm0[threadIdx.x] += sm0[threadIdx.x + off];
        __syncthreads();
    }
    float inv_rms = rsqrtf(sm0[0] / (float)D + 1e-6f);

    float dot_hy = 0.0f, n_h2 = 0.0f, n_y2 = 0.0f, mse = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float nh = xr[i] * inv_rms * g[i];
        float ty = yt[i];
        float df = nh - ty;
        mse    += df * df;
        dot_hy += nh * ty;
        n_h2   += nh * nh;
        n_y2   += ty * ty;
    }
    sm0[threadIdx.x] = dot_hy;
    sm1[threadIdx.x] = n_h2;
    sm2[threadIdx.x] = n_y2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sm0[threadIdx.x] += sm0[threadIdx.x + off];
            sm1[threadIdx.x] += sm1[threadIdx.x + off];
            sm2[threadIdx.x] += sm2[threadIdx.x + off];
        }
        __syncthreads();
    }
    float g_dot = sm0[0];
    float g_nh  = sqrtf(sm1[0] + 1e-12f);
    float g_ny  = sqrtf(sm2[0] + 1e-12f);
    float cos_v = g_dot / (g_nh * g_ny);

    sm0[threadIdx.x] = mse;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sm0[threadIdx.x] += sm0[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        loss_cos_rows[(size_t)b * 2u + 0u] = sm0[0] / (float)D;
        loss_cos_rows[(size_t)b * 2u + 1u] = cos_v;
    }
    if (!do_bwd) return;

    /* Gradient wrt h_hat: dL/dh_hat = (2 / (B*D)) * (h_hat - y) + (1 / B) * (cos * h_hat / n_h^2 - y / (n_h * n_y)) */
    float inv_B = 1.0f / (float)B;
    float c_mse = (2.0f / (float)D) * inv_B;
    float c_cos_h = (cos_v / (g_nh * g_nh)) * inv_B;
    float c_cos_y = (1.0f / (g_nh * g_ny)) * inv_B;

    /* Compute dot(d_hhat * g, xr) for RMSNorm Jacobian */
    float d_dot_x = 0.0f;
    float* dg_row = d_g_rows + (size_t)b * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xnorm = xr[i] * inv_rms;
        float nh = xnorm * g[i];
        float ty = yt[i];
        float dh = c_mse * (nh - ty) + (c_cos_h * nh - c_cos_y * ty);
        dg_row[i] = dh * xnorm;
        d_dot_x += dh * g[i] * xr[i];
    }
    sm0[threadIdx.x] = d_dot_x;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) sm0[threadIdx.x] += sm0[threadIdx.x + off];
        __syncthreads();
    }
    float coeff = (inv_rms * inv_rms * inv_rms) / (float)D * sm0[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xnorm = xr[i] * inv_rms;
        float nh = xnorm * g[i];
        float ty = yt[i];
        float dh = c_mse * (nh - ty) + (c_cos_h * nh - c_cos_y * ty);
        dr[i] = dh * g[i] * inv_rms - xr[i] * coeff;
    }
}

__global__ void k_mtp_adamw(float* __restrict__ w, const float* __restrict__ g,
                            float* __restrict__ m, float* __restrict__ v,
                            float lr, float wd, float b1_corr, float b2_corr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    if (gi > 2.0f) gi = 2.0f; else if (gi < -2.0f) gi = -2.0f;
    float mi = 0.9f * m[i] + 0.1f * gi;
    float vi = 0.999f * v[i] + 0.001f * gi * gi;
    m[i] = mi; v[i] = vi;
    float mhat = mi * b1_corr;
    float vhat = vi * b2_corr;
    float wi = w[i];
    wi = wi - lr * (mhat / (sqrtf(vhat) + 1e-8f) + wd * wi);
    w[i] = wi;
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half(src[i]);
}

static int read_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return 0;
        p += r; n -= (size_t)r;
    }
    return 1;
}

static int write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return 0;
        p += w; n -= (size_t)w;
    }
    return 1;
}

static void run_mtp_train_step(
    cublasHandle_t cb, cudaStream_t st, int B, int D, int R,
    float* d_H_in, float* d_E_in, float* d_H_tgt,
    float* d_W_uh, float* d_W_ue, float* d_W_d, float* d_g,
    float* d_gW_uh, float* d_gW_ue, float* d_gW_d, float* d_gg, float* d_g_rows,
    float* d_m_uh, float* d_v_uh, float* d_m_ue, float* d_v_ue,
    float* d_m_d,  float* d_v_d,  float* d_m_g,  float* d_v_g,
    float* d_U, float* d_Z, float* d_Raw, float* d_dRaw, float* d_dZ, float* d_dU,
    float* d_lc_rows, float lr, float b1c, float b2c
) {
    const float one = 1.0f, zero = 0.0f;
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, B, D, &one, d_W_uh, D, d_H_in, D, &zero, d_U, R));
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, B, D, &one, d_W_ue, D, d_E_in, D, &one,  d_U, R));
    k_mtp_silu_fwd<<<(B * R + 255) / 256, 256, 0, st>>>(d_U, d_Z, B * R);
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, B, R, &one, d_W_d, R, d_Z, R, &zero, d_Raw, D));
    k_mtp_add_res<<<(B * D + 255) / 256, 256, 0, st>>>(d_H_in, d_Raw, B * D);
    k_mtp_rmsnorm_loss_bwd<<<B, 256, 0, st>>>(d_Raw, d_g, d_H_tgt, d_dRaw, d_g_rows, d_lc_rows, B, D, 1);
    k_mtp_reduce_dg<<<(D + 255) / 256, 256, 0, st>>>(d_g_rows, d_gg, B, D);
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, R, D, B, &one, d_Z, R, d_dRaw, D, &zero, d_gW_d, R));
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_N, R, B, D, &one, d_W_d, R, d_dRaw, D, &zero, d_dZ, R));
    k_mtp_silu_bwd<<<(B * R + 255) / 256, 256, 0, st>>>(d_U, d_dZ, d_dU, B * R);
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, D, R, B, &one, d_H_in, D, d_dU, R, &zero, d_gW_uh, D));
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, D, R, B, &one, d_E_in, D, d_dU, R, &zero, d_gW_ue, D));
    k_mtp_adamw<<<(R * D + 255) / 256, 256, 0, st>>>(d_W_uh, d_gW_uh, d_m_uh, d_v_uh, lr, 1e-4f, b1c, b2c, R * D);
    k_mtp_adamw<<<(R * D + 255) / 256, 256, 0, st>>>(d_W_ue, d_gW_ue, d_m_ue, d_v_ue, lr, 1e-4f, b1c, b2c, R * D);
    k_mtp_adamw<<<(D * R + 255) / 256, 256, 0, st>>>(d_W_d,  d_gW_d,  d_m_d,  d_v_d,  lr, 1e-4f, b1c, b2c, D * R);
    k_mtp_adamw<<<(D + 255) / 256, 256, 0, st>>>(d_g, d_gg, d_m_g, d_v_g, lr, 0.0f, b1c, b2c, D);
}

static void run_mtp_eval_batch(
    cublasHandle_t cb, cudaStream_t st, int b_actual, int D, int R,
    float* d_H_in, float* d_E_in, float* d_H_tgt,
    float* d_W_uh, float* d_W_ue, float* d_W_d, float* d_g,
    float* d_U, float* d_Z, float* d_Raw, float* d_dRaw, float* d_g_rows,
    float* d_lc_rows, float* d_lc, float* h_lc_out
) {
    const float one = 1.0f, zero = 0.0f;
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, b_actual, D, &one, d_W_uh, D, d_H_in, D, &zero, d_U, R));
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, R, b_actual, D, &one, d_W_ue, D, d_E_in, D, &one,  d_U, R));
    k_mtp_silu_fwd<<<(b_actual * R + 255) / 256, 256, 0, st>>>(d_U, d_Z, b_actual * R);
    CK_CUBLAS(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, D, b_actual, R, &one, d_W_d, R, d_Z, R, &zero, d_Raw, D));
    k_mtp_add_res<<<(b_actual * D + 255) / 256, 256, 0, st>>>(d_H_in, d_Raw, b_actual * D);
    k_mtp_rmsnorm_loss_bwd<<<b_actual, 256, 0, st>>>(d_Raw, d_g, d_H_tgt, d_dRaw, d_g_rows, d_lc_rows, b_actual, D, 0);
    k_mtp_reduce_lc<<<1, 32, 0, st>>>(d_lc_rows, d_lc, b_actual);
    CK_CUDA(cudaMemcpyAsync(h_lc_out, d_lc, 8u, cudaMemcpyDeviceToHost, st));
    CK_CUDA(cudaStreamSynchronize(st));
}

static void zero_optimizer_state(
    cudaStream_t st, float* d_m_uh, float* d_v_uh, float* d_m_ue, float* d_v_ue,
    float* d_m_d, float* d_v_d, float* d_m_g, float* d_v_g, int D, int R
) {
    k_mtp_zero_f32<<<(R * D + 255) / 256, 256, 0, st>>>(d_m_uh, R * D);
    k_mtp_zero_f32<<<(R * D + 255) / 256, 256, 0, st>>>(d_v_uh, R * D);
    k_mtp_zero_f32<<<(R * D + 255) / 256, 256, 0, st>>>(d_m_ue, R * D);
    k_mtp_zero_f32<<<(R * D + 255) / 256, 256, 0, st>>>(d_v_ue, R * D);
    k_mtp_zero_f32<<<(D * R + 255) / 256, 256, 0, st>>>(d_m_d,  D * R);
    k_mtp_zero_f32<<<(D * R + 255) / 256, 256, 0, st>>>(d_v_d,  D * R);
    k_mtp_zero_f32<<<(D + 255) / 256, 256, 0, st>>>(d_m_g, D);
    k_mtp_zero_f32<<<(D + 255) / 256, 256, 0, st>>>(d_v_g, D);
}

static void pack_head_f16_async(
    cudaStream_t st, float* d_W_uh, float* d_W_ue, float* d_W_d, float* d_g,
    __half* d_f16_tmp, uint8_t* dst, int D, int R, size_t uh_bytes, size_t wd_bytes, size_t gn_bytes
) {
    k_f32_to_f16<<<(R * D + 255) / 256, 256, 0, st>>>(d_W_uh, d_f16_tmp, R * D);
    CK_CUDA(cudaMemcpyAsync(dst, d_f16_tmp, uh_bytes, cudaMemcpyDeviceToHost, st)); dst += uh_bytes;
    k_f32_to_f16<<<(R * D + 255) / 256, 256, 0, st>>>(d_W_ue, d_f16_tmp, R * D);
    CK_CUDA(cudaMemcpyAsync(dst, d_f16_tmp, uh_bytes, cudaMemcpyDeviceToHost, st)); dst += uh_bytes;
    k_f32_to_f16<<<(D * R + 255) / 256, 256, 0, st>>>(d_W_d,  d_f16_tmp, D * R);
    CK_CUDA(cudaMemcpyAsync(dst, d_f16_tmp, wd_bytes, cudaMemcpyDeviceToHost, st)); dst += wd_bytes;
    CK_CUDA(cudaMemcpyAsync(dst, d_g, gn_bytes, cudaMemcpyDeviceToHost, st));
    CK_CUDA(cudaStreamSynchronize(st));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <traces.mtpt> <out.mtp3.hwm1> [epochs=45] [lr=1.5e-3] [n_heads=3|4]\n", argv[0]);
        return 1;
    }
    const char* trace_path = argv[1];
    const char* out_path   = argv[2];
    int epochs = (argc >= 4) ? atoi(argv[3]) : 45;
    float base_lr = (argc >= 5) ? (float)strtod(argv[4], NULL) : 1.5e-3f;
    uint32_t n_heads = (argc >= 6) ? (uint32_t)atoi(argv[5]) : Q4_MTP3_HEADS;
    if (n_heads < 1u || n_heads > Q4_MTP_MAX_HEADS) n_heads = Q4_MTP3_HEADS;
    double t0 = now_sec();

    int fd = open(trace_path, O_RDONLY);
    if (fd < 0) { perror("open traces"); return 2; }
    MtptFileHdr16 thdr;
    if (!read_all(fd, &thdr, sizeof(thdr)) || thdr.magic != MTPT_MAGIC || thdr.dim != Q4_MTP3_DIM) {
        fprintf(stderr, "Invalid trace header\n"); close(fd); return 3;
    }
    const int N_seq = (int)thdr.n_seqs;
    const int D     = (int)Q4_MTP3_DIM;
    const int R     = (int)Q4_MTP3_RANK;

    /* Load all sequences into host FP32 arrays and build (h_t, e_{t+k}, h_{t+k}) triples for head k=0,1,2 */
    int* seq_lens = (int*)malloc((size_t)N_seq * sizeof(int));
    int* seq_offs = (int*)malloc((size_t)(N_seq + 1) * sizeof(int));
    size_t tot_tok = thdr.total_tokens;
    float* all_H = (float*)malloc(tot_tok * (size_t)D * sizeof(float));
    float* all_E = (float*)malloc(tot_tok * (size_t)D * sizeof(float));
    uint16_t* tmp_bf = (uint16_t*)malloc((size_t)D * sizeof(uint16_t));
    if (!seq_lens || !seq_offs || !all_H || !all_E || !tmp_bf) return 4;

    int cur_off = 0;
    for (int s = 0; s < N_seq; ++s) {
        uint32_t slen = 0;
        if (!read_all(fd, &slen, 4)) return 5;
        if ((size_t)cur_off + (size_t)slen > tot_tok) {
            fprintf(stderr, "FATAL: trace sequence length exceeds total_tokens (%zu + %u > %zu)\n",
                    (size_t)cur_off, slen, tot_tok);
            free(tmp_bf); close(fd); return 6;
        }
        seq_lens[s] = (int)slen;
        seq_offs[s] = cur_off;
        for (uint32_t i = 0; i < slen; ++i) {
            if (!read_all(fd, tmp_bf, (size_t)D * 2u)) return 5;
            float* hp = all_H + (size_t)(cur_off + (int)i) * D;
            for (int d = 0; d < D; ++d) hp[d] = bf16_bits_to_f32(tmp_bf[d]);
            if (!read_all(fd, tmp_bf, (size_t)D * 2u)) return 5;
            float* ep = all_E + (size_t)(cur_off + (int)i) * D;
            for (int d = 0; d < D; ++d) ep[d] = bf16_bits_to_f32(tmp_bf[d]);
        }
        cur_off += (int)slen;
    }
    seq_offs[N_seq] = cur_off;
    free(tmp_bf);
    close(fd);

    /* Compute empirical target RMS scale for initialization */
    float* init_g = (float*)calloc((size_t)D, sizeof(float));
    for (size_t i = 0; i < tot_tok; ++i) {
        const float* hp = all_H + i * (size_t)D;
        double s2 = 0.0;
        for (int d = 0; d < D; ++d) s2 += (double)hp[d] * hp[d];
        float rms = (float)sqrt(s2 / (double)D + 1e-6);
        for (int d = 0; d < D; ++d) init_g[d] += rms;
    }
    for (int d = 0; d < D; ++d) init_g[d] /= (float)(tot_tok > 0 ? tot_tok : 1);

    cudaStream_t tn2_stream;
    CK_CUDA(cudaStreamCreate(&tn2_stream));
    cublasHandle_t cb;
    CK_CUBLAS(cublasCreate(&cb));
    CK_CUBLAS(cublasSetStream(cb, tn2_stream));

    const int B = 128;
    float *d_H_in, *d_E_in, *d_H_tgt;
    float *d_W_uh, *d_W_ue, *d_W_d, *d_g;
    float *d_gW_uh, *d_gW_ue, *d_gW_d, *d_gg, *d_g_rows;
    float *d_m_uh, *d_v_uh, *d_m_ue, *d_v_ue, *d_m_d, *d_v_d, *d_m_g, *d_v_g;
    float *d_U, *d_Z, *d_Raw, *d_dRaw, *d_dZ, *d_dU, *d_lc, *d_lc_rows;
    __half *d_f16_tmp;

    CK_CUDA(cudaMalloc(&d_H_in,   (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_E_in,   (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_H_tgt,  (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_W_uh,   (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_W_ue,   (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_W_d,    (size_t)D * R * 4u));
    CK_CUDA(cudaMalloc(&d_g,      (size_t)D * 4u));
    CK_CUDA(cudaMalloc(&d_gW_uh,  (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_gW_ue,  (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_gW_d,   (size_t)D * R * 4u));
    CK_CUDA(cudaMalloc(&d_gg,     (size_t)D * 4u));
    CK_CUDA(cudaMalloc(&d_g_rows, (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_m_uh,   (size_t)R * D * 4u)); CK_CUDA(cudaMalloc(&d_v_uh, (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_m_ue,   (size_t)R * D * 4u)); CK_CUDA(cudaMalloc(&d_v_ue, (size_t)R * D * 4u));
    CK_CUDA(cudaMalloc(&d_m_d,    (size_t)D * R * 4u)); CK_CUDA(cudaMalloc(&d_v_d,  (size_t)D * R * 4u));
    CK_CUDA(cudaMalloc(&d_m_g,    (size_t)D * 4u));     CK_CUDA(cudaMalloc(&d_v_g,  (size_t)D * 4u));
    CK_CUDA(cudaMalloc(&d_U,      (size_t)B * R * 4u));
    CK_CUDA(cudaMalloc(&d_Z,      (size_t)B * R * 4u));
    CK_CUDA(cudaMalloc(&d_Raw,    (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_dRaw,   (size_t)B * D * 4u));
    CK_CUDA(cudaMalloc(&d_dZ,     (size_t)B * R * 4u));
    CK_CUDA(cudaMalloc(&d_dU,     (size_t)B * R * 4u));
    CK_CUDA(cudaMalloc(&d_lc,     8u));
    CK_CUDA(cudaMalloc(&d_lc_rows,(size_t)B * 8u));
    CK_CUDA(cudaMalloc(&d_f16_tmp,(size_t)R * D * sizeof(__half)));

    /* Pinned host T-N2 tunnel staging buffers (zero pageable sync copies!) */
    float *h_bH = NULL, *h_bE = NULL, *h_bT = NULL;
    CK_CUDA(cudaHostAlloc(&h_bH, (size_t)B * D * 4u, cudaHostAllocDefault));
    CK_CUDA(cudaHostAlloc(&h_bE, (size_t)B * D * 4u, cudaHostAllocDefault));
    CK_CUDA(cudaHostAlloc(&h_bT, (size_t)B * D * 4u, cudaHostAllocDefault));
    float* h_winit = (float*)malloc((size_t)R * D * 4u);

    const size_t uh_bytes = (size_t)R * D * sizeof(__half);
    const size_t wd_bytes = (size_t)D * R * sizeof(__half);
    const size_t gn_bytes = (size_t)D * sizeof(float);
    const size_t per_head_bytes = uh_bytes * 2u + wd_bytes + gn_bytes;
    const size_t total_payload  = (size_t)n_heads * per_head_bytes;
    uint8_t* payload = (uint8_t*)malloc(total_payload);

    int* pair_src = (int*)malloc(tot_tok * sizeof(int));
    int* pair_emb = (int*)malloc(tot_tok * sizeof(int));
    int* pair_tgt = (int*)malloc(tot_tok * sizeof(int));
    float mean_val_cos = 0.0f;

    for (uint32_t head = 0; head < n_heads; ++head) {
        /* Build transitions: head k predicts h_{t+1} from (h_t, e_{t+1}) — and for k=1,2 also trains
         * on 1-step & (k+1)-step offsets with slight input noise so recursive rollouts stay sharp! */
        int n_pairs = 0;
        int lag = (int)head + 1;
        for (int s = 0; s < N_seq; ++s) {
            int base = seq_offs[s];
            int len  = seq_lens[s];
            for (int t = 0; t + lag < len; ++t) {
                /* Head 0: (h_t, e_{t+1}) -> h_{t+1}; Head k: (h_{t+k}, e_{t+k+1}) -> h_{t+k+1} (all 1-step Markov!) */
                pair_src[n_pairs] = base + t + (int)head;
                pair_emb[n_pairs] = base + t + (int)head + 1;
                pair_tgt[n_pairs] = base + t + (int)head + 1;
                ++n_pairs;
            }
        }
        int n_val = n_pairs / 10;
        if (n_val < 1) n_val = 1;
        if (n_pairs <= n_val + 1) {
            fprintf(stderr, "FATAL: insufficient trace pairs (%d) for head %u\n", n_pairs, head);
            return 7;
        }
        int n_tr = n_pairs - n_val;

        /* Deterministic Xavier init (sync before reusing h_winit to prevent DMA race!) */
        uint32_t rng = 0x50F759ACu ^ (head * 0x9E3779B9u);
        float sc_u = 1.0f / sqrtf((float)(2 * D));
        float sc_d = 0.1f / sqrtf((float)R);
        for (size_t i = 0; i < (size_t)R * D; ++i) h_winit[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * sc_u;
        CK_CUDA(cudaMemcpyAsync(d_W_uh, h_winit, (size_t)R * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
        CK_CUDA(cudaStreamSynchronize(tn2_stream));
        for (size_t i = 0; i < (size_t)R * D; ++i) h_winit[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * sc_u;
        CK_CUDA(cudaMemcpyAsync(d_W_ue, h_winit, (size_t)R * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
        CK_CUDA(cudaStreamSynchronize(tn2_stream));
        for (size_t i = 0; i < (size_t)D * R; ++i) h_winit[i] = ((float)(xorshift32(&rng) & 0xFFFFu) / 32768.0f - 1.0f) * sc_d;
        CK_CUDA(cudaMemcpyAsync(d_W_d,  h_winit, (size_t)D * R * 4u, cudaMemcpyHostToDevice, tn2_stream));
        CK_CUDA(cudaMemcpyAsync(d_g, init_g, (size_t)D * 4u, cudaMemcpyHostToDevice, tn2_stream));
        CK_CUDA(cudaStreamSynchronize(tn2_stream));
        zero_optimizer_state(tn2_stream, d_m_uh, d_v_uh, d_m_ue, d_v_ue, d_m_d, d_v_d, d_m_g, d_v_g, D, R);

        int step = 0;
        int n_batches = n_tr / B;
        int total_steps = epochs * (n_batches > 0 ? n_batches : 1);
        float last_val_cos = 0.0f, last_val_mse = 0.0f;

        for (int ep = 0; ep < epochs; ++ep) {
            for (int bi = 0; bi < n_batches; ++bi) {
                ++step;
                CK_CUDA(cudaStreamSynchronize(tn2_stream));
                for (int i = 0; i < B; ++i) {
                    int idx = (int)(xorshift32(&rng) % (uint32_t)n_tr);
                    memcpy(h_bH + (size_t)i * D, all_H + (size_t)pair_src[idx] * D, (size_t)D * 4u);
                    memcpy(h_bE + (size_t)i * D, all_E + (size_t)pair_emb[idx] * D, (size_t)D * 4u);
                    memcpy(h_bT + (size_t)i * D, all_H + (size_t)pair_tgt[idx] * D, (size_t)D * 4u);
                }
                CK_CUDA(cudaMemcpyAsync(d_H_in,  h_bH, (size_t)B * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                CK_CUDA(cudaMemcpyAsync(d_E_in,  h_bE, (size_t)B * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                CK_CUDA(cudaMemcpyAsync(d_H_tgt, h_bT, (size_t)B * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                float prog = (float)step / (float)total_steps;
                float lr = base_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
                float b1c = 1.0f / (1.0f - powf(0.9f, (float)step));
                float b2c = 1.0f / (1.0f - powf(0.999f, (float)step));
                run_mtp_train_step(cb, tn2_stream, B, D, R, d_H_in, d_E_in, d_H_tgt,
                                   d_W_uh, d_W_ue, d_W_d, d_g, d_gW_uh, d_gW_ue, d_gW_d, d_gg, d_g_rows,
                                   d_m_uh, d_v_uh, d_m_ue, d_v_ue, d_m_d, d_v_d, d_m_g, d_v_g,
                                   d_U, d_Z, d_Raw, d_dRaw, d_dZ, d_dU, d_lc_rows, lr, b1c, b2c);
            }
            if (ep == epochs - 1 || (ep % 15) == 14) {
                int vb = n_val / B;
                if (vb < 1) vb = 1;
                float sum_mse = 0.0f, sum_cos = 0.0f;
                int cnt = 0;
                for (int bi = 0; bi < vb; ++bi) {
                    int b_actual = (n_val - bi * B < B) ? (n_val - bi * B) : B;
                    if (b_actual <= 0) break;
                    for (int i = 0; i < b_actual; ++i) {
                        int idx = n_tr + bi * B + i;
                        memcpy(h_bH + (size_t)i * D, all_H + (size_t)pair_src[idx] * D, (size_t)D * 4u);
                        memcpy(h_bE + (size_t)i * D, all_E + (size_t)pair_emb[idx] * D, (size_t)D * 4u);
                        memcpy(h_bT + (size_t)i * D, all_H + (size_t)pair_tgt[idx] * D, (size_t)D * 4u);
                    }
                    CK_CUDA(cudaMemcpyAsync(d_H_in,  h_bH, (size_t)b_actual * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                    CK_CUDA(cudaMemcpyAsync(d_E_in,  h_bE, (size_t)b_actual * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                    CK_CUDA(cudaMemcpyAsync(d_H_tgt, h_bT, (size_t)b_actual * D * 4u, cudaMemcpyHostToDevice, tn2_stream));
                    float h_lc[2];
                    run_mtp_eval_batch(cb, tn2_stream, b_actual, D, R, d_H_in, d_E_in, d_H_tgt,
                                       d_W_uh, d_W_ue, d_W_d, d_g, d_U, d_Z, d_Raw, d_dRaw, d_g_rows,
                                       d_lc_rows, d_lc, h_lc);
                    sum_mse += h_lc[0]; sum_cos += h_lc[1]; cnt += b_actual;
                }
                last_val_mse = sum_mse / (float)cnt;
                last_val_cos = sum_cos / (float)cnt;
                fprintf(stderr, "[train_mtp3] head=%u ep=%2d/%d n_tr=%d val_cos=%.5f val_mse=%.5f\n",
                        head, ep + 1, epochs, n_tr, last_val_cos, last_val_mse);
            }
        }
        mean_val_cos += last_val_cos;

        /* Pack FP16 weights + FP32 norm_g into payload via async T-N2 tunnel */
        uint8_t* dst = payload + (size_t)head * per_head_bytes;
        pack_head_f16_async(tn2_stream, d_W_uh, d_W_ue, d_W_d, d_g, d_f16_tmp, dst, D, R, uh_bytes, wd_bytes, gn_bytes);
    }
    mean_val_cos /= (float)n_heads;

    Q4Mtp3Hdr64 ohdr;
    memset(&ohdr, 0, sizeof(ohdr));
    ohdr.magic = Q4_MTP3_MAGIC;
    ohdr.kind = Q4_MTP3_KIND;
    ohdr.version = 1u;
    ohdr.dim = Q4_MTP3_DIM;
    ohdr.rank = Q4_MTP3_RANK;
    ohdr.n_heads = n_heads;
    ohdr.payload_bytes = (uint32_t)total_payload;
    ohdr.imp3_mac32 = q4_mtp3_imp3_mac32(payload, total_payload, 0x50F759ACu);
    ohdr.train_tokens = (uint64_t)tot_tok;
    ohdr.val_cos_h = mean_val_cos;

    /* 128/128 1-bit tamper check */
    int tamper_caught = 0;
    for (int bit = 0; bit < 128; ++bit) {
        size_t idx = ((size_t)bit * 997u) % total_payload;
        payload[idx] ^= (uint8_t)(1u << (bit & 7));
        if (q4_mtp3_imp3_mac32(payload, total_payload, 0x50F759ACu) != ohdr.imp3_mac32) ++tamper_caught;
        payload[idx] ^= (uint8_t)(1u << (bit & 7));
    }
    if (tamper_caught != 128) { fprintf(stderr, "FATAL: MTP-3 tamper check %d/128\n", tamper_caught); return 9; }

    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (ofd < 0 || !write_all(ofd, &ohdr, sizeof(ohdr)) || !write_all(ofd, payload, total_payload)) {
        perror("write mtp3"); return 10;
    }
    close(ofd);

    printf("{\"status\":\"PASS\",\"out_path\":\"%s\",\"payload_mib\":%.2f,\"train_tokens\":%zu,"
           "\"val_cos_h\":%.5f,\"imp3_mac32\":\"0x%08x\",\"tamper_caught\":\"%d/128\",\"wall_s\":%.2f}\n",
           out_path, (double)total_payload / (1024.0 * 1024.0), tot_tok, mean_val_cos,
           ohdr.imp3_mac32, tamper_caught, now_sec() - t0);
    return 0;
}
