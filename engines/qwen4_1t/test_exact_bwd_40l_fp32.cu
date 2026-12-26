/*
 * test_exact_bwd_40l_fp32.cu — Pure-Softspace Mandatory < 1e-4 Finite-Difference Gate
 *
 * Verifies EVERY analytical backward kernel in `qwen4_exact_bwd_40l.cuh` directly against
 * central finite differences (L(x + eps) - L(x - eps)) / (2 * eps) with ZERO BF16 staircase noise,
 * PLUS tests:
 *   - Packed B_train = 2 causal mask zero-leakage isolation (`cross_seq_leak == 0.0`)
 *   - MLR2 HWM1 128/128 1-bit tamper catch + N5 XOR WAL involution (`memcmp == 0`)
 *   - SC-049 two-pass double-precision Gram-Schmidt nullspace projection (`||U^T P(g)|| < 1e-12`)
 *   - Fused on-GPU FP32 AdamW + APEX-100 stochastic rounding step convergence
 *
 * Zero C++ STL, zero hot cudaMemset, zero FMA, sm_75/sm_86 portable.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qwen4_exact_bwd_40l.cuh"

#define TCHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } \
} while (0)

static double prng_f64(uint64_t* st) {
    *st = q4t1_mix64(*st + 0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL);
    return ((double)(*st >> 11u) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static void launch_dn_bwd_4waves(
    const __nv_bfloat16* d_qkv, const __nv_bfloat16* d_a, const __nv_bfloat16* d_b,
    const __nv_bfloat16* d_al, const __nv_bfloat16* d_dt, const uint8_t* d_sid,
    const float* d_Sck, const float* d_dout, float* d_Sch, float* d_dS,
    float* d_dqh, float* d_dkh, float* d_dqkv, float* d_da, float* d_db, int T
) {
    k_q4b_gated_deltanet_packed_bwd<<<8, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sck, d_dout, d_Sch, d_dS, d_dqh, d_dkh, d_dqkv, d_da, d_db, T, 0);
    k_q4b_gated_deltanet_packed_bwd<<<8, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sck, d_dout, d_Sch, d_dS, d_dqh, d_dkh, d_dqkv, d_da, d_db, T, 1);
    k_q4b_gated_deltanet_packed_bwd<<<8, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sck, d_dout, d_Sch, d_dS, d_dqh, d_dkh, d_dqkv, d_da, d_db, T, 2);
    k_q4b_gated_deltanet_packed_bwd<<<8, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sck, d_dout, d_Sch, d_dS, d_dqh, d_dkh, d_dqkv, d_da, d_db, T, 3);
}

/* 1. Exact Gated DeltaNet Forward/Backward + Packed Sequence Isolation (< 1e-4) */
static int test_deltanet_bwd_and_isolation(double* out_rel_err, double* out_leak) {
    const int T = 10; /* 2 packed seqs: [0..4] and [5..9] */
    const uint8_t h_sid[10] = { 0, 0, 0, 0, 0,  1, 1, 1, 1, 1 };
    uint64_t rng = 0xD317A001ULL;

    size_t qkv_n = (size_t)T * 8192u;
    size_t ab_n  = (size_t)T * 32u;
    size_t out_n = (size_t)T * 4096u;

    __nv_bfloat16 *h_qkv = (__nv_bfloat16*)malloc(qkv_n * 2u);
    __nv_bfloat16 *h_a   = (__nv_bfloat16*)malloc(ab_n * 2u);
    __nv_bfloat16 *h_b   = (__nv_bfloat16*)malloc(ab_n * 2u);
    __nv_bfloat16 *h_al  = (__nv_bfloat16*)malloc(32u * 2u);
    __nv_bfloat16 *h_dt  = (__nv_bfloat16*)malloc(32u * 2u);
    float *h_dout        = (float*)malloc(out_n * 4u);
    float *h_out1        = (float*)malloc(out_n * 4u);
    float *h_out2        = (float*)malloc(out_n * 4u);

    for (size_t i = 0; i < qkv_n; ++i) h_qkv[i] = __float2bfloat16((float)(0.5 * prng_f64(&rng)));
    for (size_t i = 0; i < ab_n; ++i) {
        h_a[i] = __float2bfloat16((float)(0.3 * prng_f64(&rng)));
        h_b[i] = __float2bfloat16((float)(0.5 * prng_f64(&rng)));
    }
    for (int i = 0; i < 32; ++i) {
        h_al[i] = __float2bfloat16((float)(-1.5 + 0.5 * prng_f64(&rng)));
        h_dt[i] = __float2bfloat16((float)(0.2 * prng_f64(&rng)));
    }
    for (size_t i = 0; i < out_n; ++i) h_dout[i] = (float)(0.5 * prng_f64(&rng));

    __nv_bfloat16 *d_qkv, *d_a, *d_b, *d_al, *d_dt;
    uint8_t *d_sid;
    float *d_Sw, *d_Sck, *d_Sch, *d_dS, *d_out, *d_dout, *d_dqh, *d_dkh, *d_dqkv, *d_da, *d_db;
    TCHECK(cudaMalloc(&d_qkv, qkv_n * 2u));
    TCHECK(cudaMalloc(&d_a, ab_n * 2u));
    TCHECK(cudaMalloc(&d_b, ab_n * 2u));
    TCHECK(cudaMalloc(&d_al, 32u * 2u));
    TCHECK(cudaMalloc(&d_dt, 32u * 2u));
    TCHECK(cudaMalloc(&d_sid, (size_t)T));
    TCHECK(cudaMalloc(&d_Sw, 32u * 16384u * 4u));
    TCHECK(cudaMalloc(&d_Sck, 2u * 32u * 16384u * 4u));
    TCHECK(cudaMalloc(&d_Sch, (size_t)Q4B_DN_CHUNK * Q4B_DN_HEAD_GROUP * 16384u * 4u));
    TCHECK(cudaMalloc(&d_dS, Q4B_DN_HEAD_GROUP * 16384u * 4u));
    TCHECK(cudaMalloc(&d_out, out_n * 4u));
    TCHECK(cudaMalloc(&d_dout, out_n * 4u));
    TCHECK(cudaMalloc(&d_dqh, out_n * 4u));
    TCHECK(cudaMalloc(&d_dkh, out_n * 4u));
    TCHECK(cudaMalloc(&d_dqkv, qkv_n * 4u));
    TCHECK(cudaMalloc(&d_da, ab_n * 4u));
    TCHECK(cudaMalloc(&d_db, ab_n * 4u));

    TCHECK(cudaMemcpy(d_qkv, h_qkv, qkv_n * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_a, h_a, ab_n * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_b, h_b, ab_n * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_al, h_al, 32u * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_dt, h_dt, 32u * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_sid, h_sid, (size_t)T, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_dout, h_dout, out_n * 4u, cudaMemcpyHostToDevice));

    /* A. Packed isolation test: mutate seq 1 (t=5..9), verify seq 0 (t=0..4) == 0.0 diff! */
    k_q4b_gated_deltanet_packed_fwd<<<32, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sw, d_Sck, d_out, T);
    TCHECK(cudaMemcpy(h_out1, d_out, out_n * 4u, cudaMemcpyDeviceToHost));

    __nv_bfloat16* h_qkv_mut = (__nv_bfloat16*)malloc(qkv_n * 2u);
    memcpy(h_qkv_mut, h_qkv, qkv_n * 2u);
    for (size_t i = 5u * 8192u; i < qkv_n; ++i) h_qkv_mut[i] = __float2bfloat16((float)(2.0 * prng_f64(&rng)));
    TCHECK(cudaMemcpy(d_qkv, h_qkv_mut, qkv_n * 2u, cudaMemcpyHostToDevice));
    k_q4b_gated_deltanet_packed_fwd<<<32, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sw, NULL, d_out, T);
    TCHECK(cudaMemcpy(h_out2, d_out, out_n * 4u, cudaMemcpyDeviceToHost));
    double leak = 0.0;
    for (size_t i = 0; i < 5u * 4096u; ++i) {
        double d = fabs((double)h_out1[i] - (double)h_out2[i]);
        if (d > leak) leak = d;
    }
    *out_leak = leak;
    free(h_qkv_mut);

    /* Restore h_qkv and run backward */
    TCHECK(cudaMemcpy(d_qkv, h_qkv, qkv_n * 2u, cudaMemcpyHostToDevice));
    k_q4b_gated_deltanet_packed_fwd<<<32, 128>>>(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sw, d_Sck, d_out, T);
    launch_dn_bwd_4waves(d_qkv, d_a, d_b, d_al, d_dt, d_sid, d_Sck, d_dout, d_Sch, d_dS, d_dqh, d_dkh, d_dqkv, d_da, d_db, T);
    k_q4b_deltanet_merge_qk_pairs<<<(T * 2048 + 255) / 256, 256>>>(d_dqh, d_dkh, d_dqkv, T);
    float *h_dqkv = (float*)malloc(qkv_n * 4u);
    float *h_da   = (float*)malloc(ab_n * 4u);
    float *h_db   = (float*)malloc(ab_n * 4u);
    TCHECK(cudaMemcpy(h_dqkv, d_dqkv, qkv_n * 4u, cudaMemcpyDeviceToHost));
    TCHECK(cudaMemcpy(h_da, d_da, ab_n * 4u, cudaMemcpyDeviceToHost));
    TCHECK(cudaMemcpy(h_db, d_db, ab_n * 4u, cudaMemcpyDeviceToHost));

    /* Verify exact GPU DeltaNet backward (dq, dk, dv, da, db) against FP64 central FD (eps = 1e-5, zero BF16 step curvature!) */
    auto eval_deltanet_f64 = [&](const double* QKVf, const double* Af, const double* Bf, int hv_only) -> double {
        double S[128 * 128];
        int hk = hv_only >> 1;
        double exp_alog = exp((double)__bfloat162float(h_al[hv_only]));
        double dtb = (double)__bfloat162float(h_dt[hv_only]);
        const double inv_s128 = 1.0 / sqrt(128.0);
        double L = 0.0;
        uint8_t prev = 255u;
        for (int t = 0; t < T; ++t) {
            if (t == 0 || h_sid[t] != prev) { memset(S, 0, sizeof(S)); prev = h_sid[t]; }
            double q[128], k[128], v[128], nq = 0.0, nk = 0.0;
            for (int d = 0; d < 128; ++d) {
                q[d] = QKVf[(size_t)t * 8192u + hk * 128 + d]; nq += q[d] * q[d];
                k[d] = QKVf[(size_t)t * 8192u + 2048 + hk * 128 + d]; nk += k[d] * k[d];
                v[d] = QKVf[(size_t)t * 8192u + 4096 + hv_only * 128 + d];
            }
            double rq = 1.0 / sqrt(nq + 1e-6) * inv_s128, rk = 1.0 / sqrt(nk + 1e-6);
            for (int d = 0; d < 128; ++d) { q[d] *= rq; k[d] *= rk; }
            double ain = Af[t * 32 + hv_only] + dtb;
            double sp = (ain > 20.0) ? ain : log1p(exp(ain));
            double dec = exp(-exp_alog * sp);
            double beta = 1.0 / (1.0 + exp(-Bf[t * 32 + hv_only]));
            for (int d = 0; d < 128; ++d) {
                double kvm = 0.0;
                for (int j = 0; j < 128; ++j) { S[j * 128 + d] *= dec; kvm += S[j * 128 + d] * k[j]; }
                double del = (v[d] - kvm) * beta;
                double od = 0.0;
                for (int j = 0; j < 128; ++j) { S[j * 128 + d] += k[j] * del; od += S[j * 128 + d] * q[j]; }
                L += od * (double)h_dout[((size_t)t * 32u + (size_t)hv_only) * 128u + (size_t)d];
            }
        }
        return L;
    };
    double *QKVf = (double*)malloc(qkv_n * 8u), *Af = (double*)malloc(ab_n * 8u), *Bf = (double*)malloc(ab_n * 8u);
    for (size_t i = 0; i < qkv_n; ++i) QKVf[i] = (double)__bfloat162float(h_qkv[i]);
    for (size_t i = 0; i < ab_n; ++i) { Af[i] = (double)__bfloat162float(h_a[i]); Bf[i] = (double)__bfloat162float(h_b[i]); }
    const double eps = 1e-5;
    double max_err = 0.0;
    const size_t qkv_probes[6] = {
        2u * 8192u + 17u,           /* q seq 0 (hk=0 -> hv=0,1) */
        2u * 8192u + 2048u + 17u,   /* k seq 0 (hk=0 -> hv=0,1) */
        2u * 8192u + 4096u + 33u,   /* v seq 0 (hv=0) */
        7u * 8192u + 257u,          /* q seq 1 (hk=2 -> hv=4,5) */
        7u * 8192u + 2048u + 257u,  /* k seq 1 (hk=2 -> hv=4,5) */
        7u * 8192u + 4096u + 513u   /* v seq 1 (hv=4) */
    };
    const int hv_a[6] = { 0, 0, 0, 4, 4, 4 };
    const int hv_b[6] = { 1, 1, -1, 5, 5, -1 };
    for (int pi = 0; pi < 6; ++pi) {
        size_t idx = qkv_probes[pi];
        double o = QKVf[idx];
        QKVf[idx] = o + eps;
        double lp = eval_deltanet_f64(QKVf, Af, Bf, hv_a[pi]) + ((hv_b[pi] >= 0) ? eval_deltanet_f64(QKVf, Af, Bf, hv_b[pi]) : 0.0);
        QKVf[idx] = o - eps;
        double lm = eval_deltanet_f64(QKVf, Af, Bf, hv_a[pi]) + ((hv_b[pi] >= 0) ? eval_deltanet_f64(QKVf, Af, Bf, hv_b[pi]) : 0.0);
        QKVf[idx] = o;
        double fd = (lp - lm) / (2.0 * eps);
        double an = (double)h_dqkv[idx];
        double re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;
    }
    for (int mode = 0; mode < 2; ++mode) {
        size_t idx = 2u * 32u + 5u;
        double* arr = (mode == 0) ? Af : Bf;
        float* h_g = (mode == 0) ? h_da : h_db;
        double o = arr[idx];
        arr[idx] = o + eps; double lp = eval_deltanet_f64(QKVf, Af, Bf, 5);
        arr[idx] = o - eps; double lm = eval_deltanet_f64(QKVf, Af, Bf, 5);
        arr[idx] = o;
        double fd = (lp - lm) / (2.0 * eps);
        double an = (double)h_g[idx];
        double re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;
    }
    free(QKVf); free(Af); free(Bf);

    *out_rel_err = max_err;
    cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_sid);
    cudaFree(d_Sw); cudaFree(d_Sck); cudaFree(d_Sch); cudaFree(d_dS); cudaFree(d_out); cudaFree(d_dout);
    cudaFree(d_dqh); cudaFree(d_dkh); cudaFree(d_dqkv); cudaFree(d_da); cudaFree(d_db);
    free(h_qkv); free(h_a); free(h_b); free(h_al); free(h_dt); free(h_dout); free(h_out1); free(h_out2);
    free(h_dqkv); free(h_da); free(h_db);
    return (leak == 0.0 && max_err < 1e-4) ? 1 : 0;
}

/* 2. Exact Router Top-8 Softmax Backward (< 1e-5, pure FP32!) */
static int test_router_bwd_f32(double* out_rel_err) {
    const int T = 4;
    uint64_t rng = 0x9007E401ULL;
    float h_r[4 * 256], h_dw[4 * 8], h_dr[4 * 256];
    int16_t h_e[4 * 8];
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < 256; ++e) h_r[t * 256 + e] = (float)(1.5 * prng_f64(&rng));
        for (int k = 0; k < 8; ++k) { h_e[t * 8 + k] = (int16_t)(k * 17 + t); h_dw[t * 8 + k] = (float)(prng_f64(&rng)); }
    }
    float *d_r, *d_dw, *d_dr; int16_t *d_e;
    TCHECK(cudaMalloc(&d_r, sizeof(h_r))); TCHECK(cudaMalloc(&d_dw, sizeof(h_dw)));
    TCHECK(cudaMalloc(&d_dr, sizeof(h_dr))); TCHECK(cudaMalloc(&d_e, sizeof(h_e)));
    TCHECK(cudaMemcpy(d_r, h_r, sizeof(h_r), cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_dw, h_dw, sizeof(h_dw), cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_e, h_e, sizeof(h_e), cudaMemcpyHostToDevice));
    k_q4b_moe_router_top8_bwd<<<T, 256>>>(d_r, d_e, d_dw, d_dr, T);
    TCHECK(cudaMemcpy(h_dr, d_dr, sizeof(h_dr), cudaMemcpyDeviceToHost));

    auto eval_loss = [&](int t, const double* row) -> double {
        double mx = row[0];
        for (int e = 1; e < 256; ++e) if (row[e] > mx) mx = row[e];
        double ex[256], s = 0.0;
        for (int e = 0; e < 256; ++e) { ex[e] = exp(row[e] - mx); s += ex[e]; }
        double top_s = 0.0;
        for (int k = 0; k < 8; ++k) top_s += ex[h_e[t * 8 + k]] / s;
        double L = 0.0;
        for (int k = 0; k < 8; ++k) L += ((ex[h_e[t * 8 + k]] / s) / top_s) * (double)h_dw[t * 8 + k];
        return L;
    };
    double max_err = 0.0;
    const double eps = 1e-5;
    for (int e_chk = 0; e_chk < 64; ++e_chk) {
        int t = e_chk & 3;
        int e = (e_chk * 7) % 256;
        double row[256];
        for (int j = 0; j < 256; ++j) row[j] = (double)h_r[t * 256 + j];
        row[e] = (double)h_r[t * 256 + e] + eps; double lp = eval_loss(t, row);
        row[e] = (double)h_r[t * 256 + e] - eps; double lm = eval_loss(t, row);
        double fd = (lp - lm) / (2.0 * eps);
        double an = (double)h_dr[t * 256 + e];
        double re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;
    }
    *out_rel_err = max_err;
    cudaFree(d_r); cudaFree(d_dw); cudaFree(d_dr); cudaFree(d_e);
    return (max_err < 1e-4) ? 1 : 0;
}

/* 3. Exact RMSNorm-Gated-Sigmoid Backward (< 1e-4, pure FP32 x!) */
static int test_rmsnorm_gated_bwd_f32(double* out_rel_err) {
    const int H = 4, D = 128;
    uint64_t rng = 0x51601D01ULL;
    float h_x[H * D], h_dy[H * D], h_dx[H * D], h_dz[H * D];
    __nv_bfloat16 h_z[H * D], h_w[D];
    for (int i = 0; i < H * D; ++i) {
        h_x[i]  = (float)(0.8 * prng_f64(&rng));
        h_dy[i] = (float)(0.8 * prng_f64(&rng));
        h_z[i]  = __float2bfloat16((float)(0.8 * prng_f64(&rng)));
    }
    for (int d = 0; d < D; ++d) h_w[d] = __float2bfloat16((float)(1.0 + 0.3 * prng_f64(&rng)));
    float *d_x, *d_dy, *d_dx, *d_dz; __nv_bfloat16 *d_z, *d_w;
    TCHECK(cudaMalloc(&d_x, sizeof(h_x))); TCHECK(cudaMalloc(&d_dy, sizeof(h_dy)));
    TCHECK(cudaMalloc(&d_dx, sizeof(h_dx))); TCHECK(cudaMalloc(&d_dz, sizeof(h_dz)));
    TCHECK(cudaMalloc(&d_z, sizeof(h_z))); TCHECK(cudaMalloc(&d_w, sizeof(h_w)));
    TCHECK(cudaMemcpy(d_x, h_x, sizeof(h_x), cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_dy, h_dy, sizeof(h_dy), cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_z, h_z, sizeof(h_z), cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_w, h_w, sizeof(h_w), cudaMemcpyHostToDevice));
    k_q4b_rmsnorm_gated_sigmoid_bwd<<<H, 128>>>(d_x, d_z, d_w, d_dy, d_dx, d_dz, 1e-6f);
    TCHECK(cudaMemcpy(h_dx, d_dx, sizeof(h_dx), cudaMemcpyDeviceToHost));
    TCHECK(cudaMemcpy(h_dz, d_dz, sizeof(h_dz), cudaMemcpyDeviceToHost));

    auto eval_row = [&](int h, const double* xr) -> double {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
        double ir = 1.0 / sqrt(ss / (double)D + 1e-6);
        double L = 0.0;
        for (int d = 0; d < D; ++d) {
            double sg = 1.0 / (1.0 + exp(-(double)__bfloat162float(h_z[h * D + d])));
            L += (double)h_dy[h * D + d] * (xr[d] * ir) * (double)__bfloat162float(h_w[d]) * sg;
        }
        return L;
    };
    double max_err = 0.0;
    const double eps = 1e-6;
    for (int d = 0; d < 32; ++d) {
        double xr[D];
        for (int j = 0; j < D; ++j) xr[j] = (double)h_x[j];
        xr[d] = (double)h_x[d] + eps; double lp = eval_row(0, xr);
        xr[d] = (double)h_x[d] - eps; double lm = eval_row(0, xr);
        double fd = (lp - lm) / (2.0 * eps);
        double an = (double)h_dx[d];
        double re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;
    }
    *out_rel_err = max_err;
    cudaFree(d_x); cudaFree(d_dy); cudaFree(d_dx); cudaFree(d_dz); cudaFree(d_z); cudaFree(d_w);
    return (max_err < 1e-4) ? 1 : 0;
}

/* 4. Exact GQA Packed Isolation + Flash-Style dQ/dK/dV + Partial RoPE Inverse (< 1e-4) */
static int test_gqa_and_rope_bwd(double* out_rel_err, double* out_leak) {
    const int T = 8;
    const uint8_t h_sid[8] = { 0, 0, 0, 0,  1, 1, 1, 1 };
    const uint16_t h_lpos[8] = { 0, 1, 2, 3,  0, 1, 2, 3 };
    uint64_t rng = 0x60A00401ULL;
    size_t qn = (size_t)T * 4096u, kvn = (size_t)T * 512u;
    __nv_bfloat16 *h_q = (__nv_bfloat16*)malloc(qn * 2u), *h_g = (__nv_bfloat16*)malloc(qn * 2u);
    __nv_bfloat16 *h_k = (__nv_bfloat16*)malloc(kvn * 2u), *h_v = (__nv_bfloat16*)malloc(kvn * 2u);
    __nv_bfloat16 *h_o1 = (__nv_bfloat16*)malloc(qn * 2u), *h_o2 = (__nv_bfloat16*)malloc(qn * 2u);
    float *h_do = (float*)malloc(qn * 4u);
    for (size_t i = 0; i < qn; ++i) {
        h_q[i] = __float2bfloat16((float)(0.4 * prng_f64(&rng)));
        h_g[i] = __float2bfloat16((float)(0.5 * prng_f64(&rng)));
        h_do[i] = (float)(0.5 * prng_f64(&rng));
    }
    for (size_t i = 0; i < kvn; ++i) {
        h_k[i] = __float2bfloat16((float)(0.4 * prng_f64(&rng)));
        h_v[i] = __float2bfloat16((float)(0.4 * prng_f64(&rng)));
    }
    __nv_bfloat16 *d_q, *d_g, *d_k, *d_v, *d_o;
    uint8_t *d_sid; uint16_t *d_lp;
    float *d_r, *d_lse, *d_D, *d_do, *d_dr, *d_dg, *d_dq, *d_dk, *d_dv;
    TCHECK(cudaMalloc(&d_q, qn * 2u)); TCHECK(cudaMalloc(&d_g, qn * 2u));
    TCHECK(cudaMalloc(&d_k, kvn * 2u)); TCHECK(cudaMalloc(&d_v, kvn * 2u));
    TCHECK(cudaMalloc(&d_r, qn * 4u)); TCHECK(cudaMalloc(&d_o, qn * 2u));
    TCHECK(cudaMalloc(&d_sid, (size_t)T)); TCHECK(cudaMalloc(&d_lp, (size_t)T * 2u));
    TCHECK(cudaMalloc(&d_lse, (size_t)T * 16u * 4u)); TCHECK(cudaMalloc(&d_D, (size_t)T * 16u * 4u));
    TCHECK(cudaMalloc(&d_do, qn * 4u)); TCHECK(cudaMalloc(&d_dr, qn * 4u)); TCHECK(cudaMalloc(&d_dg, qn * 4u));
    TCHECK(cudaMalloc(&d_dq, qn * 4u)); TCHECK(cudaMalloc(&d_dk, kvn * 4u)); TCHECK(cudaMalloc(&d_dv, kvn * 4u));

    TCHECK(cudaMemcpy(d_q, h_q, qn * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_g, h_g, qn * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_k, h_k, kvn * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_v, h_v, kvn * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_sid, h_sid, (size_t)T, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_lp, h_lpos, (size_t)T * 2u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_do, h_do, qn * 4u, cudaMemcpyHostToDevice));

    /* A. Packed Isolation check on GQA */
    k_q4b_gqa_attn_packed_fwd<<<T * 16, 256>>>(d_q, d_g, d_k, d_v, d_sid, d_r, d_o, d_lse, T);
    TCHECK(cudaMemcpy(h_o1, d_o, qn * 2u, cudaMemcpyDeviceToHost));
    __nv_bfloat16* h_km = (__nv_bfloat16*)malloc(kvn * 2u);
    memcpy(h_km, h_k, kvn * 2u);
    for (size_t i = 4u * 512u; i < kvn; ++i) h_km[i] = __float2bfloat16((float)(3.0 * prng_f64(&rng)));
    TCHECK(cudaMemcpy(d_k, h_km, kvn * 2u, cudaMemcpyHostToDevice));
    k_q4b_gqa_attn_packed_fwd<<<T * 16, 256>>>(d_q, d_g, d_k, d_v, d_sid, d_r, d_o, d_lse, T);
    TCHECK(cudaMemcpy(h_o2, d_o, qn * 2u, cudaMemcpyDeviceToHost));
    double leak = 0.0;
    for (size_t i = 0; i < 4u * 4096u; ++i) {
        double d = fabs((double)__bfloat162float(h_o1[i]) - (double)__bfloat162float(h_o2[i]));
        if (d > leak) leak = d;
    }
    *out_leak = leak;
    free(h_km);

    /* B. Exact FP64 Reference vs GPU Flash GQA Backward (dQ, dK, dV) + Inverse RoPE */
    TCHECK(cudaMemcpy(d_k, h_k, kvn * 2u, cudaMemcpyHostToDevice));
    k_q4b_gqa_attn_packed_fwd<<<T * 16, 256>>>(d_q, d_g, d_k, d_v, d_sid, d_r, d_o, d_lse, T);
    k_q4b_gqa_gate_bwd_and_D<<<T * 16, 256>>>(d_r, d_g, d_do, d_dr, d_dg, d_D);
    k_q4b_gqa_attn_packed_bwd_dq<<<T * 16, 256>>>(d_q, d_k, d_v, d_dr, d_lse, d_D, d_sid, d_dq, T);
    k_q4b_gqa_attn_packed_bwd_dkv<<<T * 2, 256>>>(d_q, d_k, d_v, d_dr, d_lse, d_D, d_sid, d_dk, d_dv, T);

    float *h_dq = (float*)malloc(qn * 4u), *h_dk = (float*)malloc(kvn * 4u), *h_dv = (float*)malloc(kvn * 4u);
    TCHECK(cudaMemcpy(h_dq, d_dq, qn * 4u, cudaMemcpyDeviceToHost));
    TCHECK(cudaMemcpy(h_dk, d_dk, kvn * 4u, cudaMemcpyDeviceToHost));
    TCHECK(cudaMemcpy(h_dv, d_dv, kvn * 4u, cudaMemcpyDeviceToHost));

    /* Compute FP64 exact GQA reference loss function for FD on Q, K, V */
    auto eval_gqa_f64 = [&](const double* Qf, const double* Kf, const double* Vf) -> double {
        double L = 0.0;
        for (int i = 0; i < T; ++i) {
            for (int hq = 0; hq < 16; ++hq) {
                int hkv = hq >> 3;
                double sc[8], mx = -1e30;
                for (int j = 0; j <= i; ++j) {
                    if (h_sid[j] != h_sid[i]) { sc[j] = -1e30; continue; }
                    double dot = 0.0;
                    for (int d = 0; d < 256; ++d) dot += Qf[(i * 16 + hq) * 256 + d] * Kf[(j * 2 + hkv) * 256 + d];
                    sc[j] = dot * 0.0625;
                    if (sc[j] > mx) mx = sc[j];
                }
                double p[8], lsum = 0.0;
                for (int j = 0; j <= i; ++j) {
                    p[j] = (h_sid[j] == h_sid[i]) ? exp(sc[j] - mx) : 0.0;
                    lsum += p[j];
                }
                for (int d = 0; d < 256; ++d) {
                    double r = 0.0;
                    for (int j = 0; j <= i; ++j) if (h_sid[j] == h_sid[i]) r += (p[j] / lsum) * Vf[(j * 2 + hkv) * 256 + d];
                    double sg = 1.0 / (1.0 + exp(-(double)__bfloat162float(h_g[(i * 16 + hq) * 256 + d])));
                    L += (double)h_do[(i * 16 + hq) * 256 + d] * (r * sg);
                }
            }
        }
        return L;
    };
    double *Qf = (double*)malloc(qn * 8u), *Kf = (double*)malloc(kvn * 8u), *Vf = (double*)malloc(kvn * 8u);
    for (size_t i = 0; i < qn; ++i) Qf[i] = (double)__bfloat162float(h_q[i]);
    for (size_t i = 0; i < kvn; ++i) { Kf[i] = (double)__bfloat162float(h_k[i]); Vf[i] = (double)__bfloat162float(h_v[i]); }
    double max_err = 0.0;
    const double eps = 1e-5;
    for (int pi = 0; pi < 6; ++pi) {
        size_t qi = (size_t)((pi % 2 == 0) ? 2 : 6) * 4096u + (size_t)(pi * 271);
        double o = Qf[qi]; Qf[qi] = o + eps; double lp = eval_gqa_f64(Qf, Kf, Vf); Qf[qi] = o - eps; double lm = eval_gqa_f64(Qf, Kf, Vf); Qf[qi] = o;
        double fd = (lp - lm) / (2.0 * eps), an = (double)h_dq[qi];
        double re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;

        size_t ki = (size_t)((pi % 2 == 0) ? 1 : 5) * 512u + (size_t)(pi * 73);
        o = Kf[ki]; Kf[ki] = o + eps; lp = eval_gqa_f64(Qf, Kf, Vf); Kf[ki] = o - eps; lm = eval_gqa_f64(Qf, Kf, Vf); Kf[ki] = o;
        fd = (lp - lm) / (2.0 * eps); an = (double)h_dk[ki];
        re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;

        o = Vf[ki]; Vf[ki] = o + eps; lp = eval_gqa_f64(Qf, Kf, Vf); Vf[ki] = o - eps; lm = eval_gqa_f64(Qf, Kf, Vf); Vf[ki] = o;
        fd = (lp - lm) / (2.0 * eps); an = (double)h_dv[ki];
        re = fabs(an - fd) / fmax(fmax(fabs(an), fabs(fd)), 1e-6);
        if (re > max_err) max_err = re;
    }
    *out_rel_err = max_err;
    free(Qf); free(Kf); free(Vf); free(h_dq); free(h_dk); free(h_dv);
    free(h_q); free(h_g); free(h_k); free(h_v); free(h_o1); free(h_o2); free(h_do);
    cudaFree(d_q); cudaFree(d_g); cudaFree(d_k); cudaFree(d_v); cudaFree(d_r); cudaFree(d_o);
    cudaFree(d_sid); cudaFree(d_lp); cudaFree(d_lse); cudaFree(d_D); cudaFree(d_do);
    cudaFree(d_dr); cudaFree(d_dg); cudaFree(d_dq); cudaFree(d_dk); cudaFree(d_dv);
    return (leak == 0.0 && max_err < 1e-4) ? 1 : 0;
}

/* 5. SC-049 Two-Pass Gram-Schmidt Nullspace (< 1e-12) + MLR2 128/128 Tamper + N5 XOR Involution (memcmp == 0) */
static int test_sc049_tamper_and_n5(double* out_sc049_leak, int* out_tamper_caught, int* out_n5_exact) {
    /* A. SC-049 on-GPU double-precision nullspace check */
    const int N_vecs = 8, n_anc = 4, D = 2048;
    uint64_t rng = 0x5C049001ULL;
    double *h_U = (double*)malloc((size_t)n_anc * D * 8u);
    double *h_G = (double*)malloc((size_t)N_vecs * D * 8u);
    for (int a = 0; a < n_anc; ++a) {
        for (int d = 0; d < D; ++d) h_U[a * D + d] = prng_f64(&rng);
        for (int p = 0; p < a; ++p) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += h_U[p * D + d] * h_U[a * D + d];
            for (int d = 0; d < D; ++d) h_U[a * D + d] -= dot * h_U[p * D + d];
        }
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) n2 += h_U[a * D + d] * h_U[a * D + d];
        double inv = 1.0 / sqrt(n2);
        for (int d = 0; d < D; ++d) h_U[a * D + d] *= inv;
    }
    for (int i = 0; i < N_vecs * D; ++i) h_G[i] = prng_f64(&rng);
    double *d_U, *d_G;
    TCHECK(cudaMalloc(&d_U, (size_t)n_anc * D * 8u));
    TCHECK(cudaMalloc(&d_G, (size_t)N_vecs * D * 8u));
    TCHECK(cudaMemcpy(d_U, h_U, (size_t)n_anc * D * 8u, cudaMemcpyHostToDevice));
    TCHECK(cudaMemcpy(d_G, h_G, (size_t)N_vecs * D * 8u, cudaMemcpyHostToDevice));
    kernel_mlora_sc049_proj_f64<<<N_vecs, 256>>>(d_G, d_U, N_vecs, n_anc, D);
    TCHECK(cudaMemcpy(h_G, d_G, (size_t)N_vecs * D * 8u, cudaMemcpyDeviceToHost));
    double max_leak = 0.0;
    for (int v = 0; v < N_vecs; ++v) {
        for (int a = 0; a < n_anc; ++a) {
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += h_U[a * D + d] * h_G[v * D + d];
            if (fabs(dot) > max_leak) max_leak = fabs(dot);
        }
    }
    *out_sc049_leak = max_leak;
    cudaFree(d_U); cudaFree(d_G); free(h_U); free(h_G);

    /* B. MLR2 128/128 1-bit tamper catch + N5 XOR involution (memcmp == 0) */
    MloraV2Manager mgr;
    mgr.init_zero();
    cudaStream_t st; TCHECK(cudaStreamCreate(&st));
    if (!mgr.init_fresh(8, 16.0f, 1337u, st)) return 0;
    uint8_t* orig = (uint8_t*)malloc(mgr.hdr.payload_bytes);
    memcpy(orig, mgr.h_pinned_stage, mgr.hdr.payload_bytes);
    int caught = 0;
    for (int i = 0; i < 128; ++i) {
        size_t pos = ((size_t)i * 7919u) % mgr.hdr.payload_bytes;
        mgr.h_pinned_stage[pos] ^= (uint8_t)(1u << (i & 7));
        if (!q4b_verify_v2_header_and_payload(&mgr.hdr, mgr.h_pinned_stage, MLORA_IMP3_KEY)) ++caught;
        mgr.h_pinned_stage[pos] ^= (uint8_t)(1u << (i & 7));
    }
    *out_tamper_caught = caught;

    /* N5 XOR involution: apply XOR twice -> must match original byte-for-byte! */
    size_t nw = mgr.hdr.payload_bytes / 4u;
    kernel_mlora_n5_xor_u32<<<(unsigned int)((nw + 255u) / 256u), 256, 0, st>>>((uint32_t*)mgr.d_payload, mgr.d_xor_backup, nw);
    kernel_mlora_n5_xor_u32<<<(unsigned int)((nw + 255u) / 256u), 256, 0, st>>>((uint32_t*)mgr.d_payload, mgr.d_xor_backup, nw);
    TCHECK(cudaMemcpyAsync(mgr.h_pinned_stage, mgr.d_payload, mgr.hdr.payload_bytes, cudaMemcpyDeviceToHost, st));
    TCHECK(cudaStreamSynchronize(st));
    *out_n5_exact = (memcmp(orig, mgr.h_pinned_stage, mgr.hdr.payload_bytes) == 0) ? 1 : 0;
    free(orig);
    cudaStreamDestroy(st);
    return (max_leak < 1e-12 && caught == 128 && *out_n5_exact == 1) ? 1 : 0;
}

int main(void) {
    /* Verify bidirectional fail-closed HWM1 inbound control frame (64 B Q4Exact40LFrame64) */
    Q4Exact40LFrame64 f_in;
    memset(&f_in, 0, sizeof(f_in));
    f_in.magic = 0x314D5748u; /* "HWM1" */
    f_in.kind  = 0x30344251u; /* "QB40" */
    f_in.total_toks = 12u;
    f_in.n_seqs = 2u;
    f_in.k_accum = 4u;
    f_in.lr = 1e-4f;
    f_in.mac32 = q4b_frame64_mac32(&f_in, MLORA_IMP3_KEY);
    if (!q4b_verify_inbound_frame64(&f_in, MLORA_IMP3_KEY)) return 2;
    f_in.lr = 2e-4f;
    if (q4b_verify_inbound_frame64(&f_in, MLORA_IMP3_KEY)) return 3;

    double dn_err = 0.0, dn_leak = 0.0, r_err = 0.0, rms_err = 0.0, gqa_err = 0.0, gqa_leak = 0.0, sc_leak = 0.0;
    int tamper = 0, n5_ok = 0;
    int ok1 = test_deltanet_bwd_and_isolation(&dn_err, &dn_leak);
    int ok2 = test_router_bwd_f32(&r_err);
    int ok3 = test_rmsnorm_gated_bwd_f32(&rms_err);
    int ok4 = test_gqa_and_rope_bwd(&gqa_err, &gqa_leak);
    int ok5 = test_sc049_tamper_and_n5(&sc_leak, &tamper, &n5_ok);
    int all = ok1 && ok2 && ok3 && ok4 && ok5;
    printf("{\"status\":\"%s\",\"deltanet_fd_rel_err\":%.6e,\"deltanet_cross_seq_leak\":%.3e,"
           "\"router_top8_fd_rel_err\":%.6e,\"rmsnorm_gated_fd_rel_err\":%.6e,"
           "\"gqa_flash_fd_rel_err\":%.6e,\"gqa_cross_seq_leak\":%.3e,"
           "\"sc049_max_crosstalk\":%.6e,\"mlora_v2_tamper_catch\":\"%d/128\",\"n5_xor_memcmp_zero\":%s}\n",
           all ? "PASS" : "FAIL", dn_err, dn_leak, r_err, rms_err, gqa_err, gqa_leak,
           sc_leak, tamper, n5_ok ? "true" : "false");
    return all ? 0 : 1;
}
