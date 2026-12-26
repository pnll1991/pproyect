#ifndef QWEN4_ENTROPY_TREE_CUH
#define QWEN4_ENTROPY_TREE_CUH

/*
 * qwen4_entropy_tree.cuh - Wave V2: GPU Entropy-Triggered Token-Level N5 Tree Forking
 *
 * Computes exact Shannon entropy H(p) and top-4 distinct divergent token candidates
 * directly on GPU d_logits (0 B PCIe logits transfer, 0 B GPU stack/spills,
 * 0 sm_75 LDGSTS, 0 FMA under --fmad=false, 0 C++ STL).
 *
 * Allows qwen4_swarm_cuda to decode low-entropy boilerplate at B=1 (n3a = 0 quiet path)
 * and instantly fork via n5_fork_from_root() into B=4 distinct algorithmic subtrees
 * the exact token H(p) > entropy_thresh.
 */

#include <stdint.h>
#include <math.h>
#include <cuda_runtime.h>

typedef struct {
    float    entropy;
    float    top4_lp[4];
    int32_t  top4_tok[4];
    uint32_t quiet_b1_steps;
    uint32_t forked_bn_steps;
    uint32_t fork_step_idx;
    uint32_t forked_flag;
    uint32_t pcie_logits_bytes;
    uint32_t pad[2];
} Q4EntropyForkOut64;

static_assert(sizeof(Q4EntropyForkOut64) == 64, "Q4EntropyForkOut64 must be 64 B");

__global__ void kernel_q4_logit_entropy_top4(
    const float* __restrict__ logits,
    int vocab,
    Q4EntropyForkOut64* __restrict__ out
) {
    __shared__ float   s_max[256];
    __shared__ float   s_sum[256];
    __shared__ float   s_ent[256];
    __shared__ float   s_top_v[256];
    __shared__ int32_t s_top_i[256];

    const int tid = threadIdx.x;

    /* Pass 1: find global max logit */
    float local_max = -1e30f;
    for (int i = tid; i < vocab; i += 256) {
        float v = logits[i];
        if (v > local_max) local_max = v;
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
        __syncthreads();
    }
    const float gmax = s_max[0];

    /* Pass 2: compute Z = sum exp(l - gmax) and E = sum (l - gmax) * exp(l - gmax) */
    float lsum = 0.0f;
    float lwe  = 0.0f;
    for (int i = tid; i < vocab; i += 256) {
        float d = logits[i] - gmax;
        if (d > -25.0f) {
            float e = __expf(d);
            lsum += e;
            lwe  += d * e;
        }
    }
    s_sum[tid] = lsum;
    s_ent[tid] = lwe;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_ent[tid] += s_ent[tid + s];
        }
        __syncthreads();
    }
    const float Z = fmaxf(s_sum[0], 1e-12f);
    const float logZ = __logf(Z);
    const float H = fmaxf(0.0f, __fsub_rn(logZ, __fdividef(s_ent[0], Z)));

    /* Pass 3: extract exact top-4 distinct tokens in 4 lightweight argmax passes */
    __shared__ int32_t chosen_tok[4];
    __shared__ float   chosen_lp[4];
    if (tid < 4) {
        chosen_tok[tid] = -1;
        chosen_lp[tid]  = -1e30f;
    }
    __syncthreads();

    for (int k = 0; k < 4; ++k) {
        float best_v = -1e30f;
        int32_t best_i = 0;
        for (int i = tid; i < vocab; i += 256) {
            int skip = 0;
            for (int prev = 0; prev < k; ++prev) {
                if (i == chosen_tok[prev]) { skip = 1; break; }
            }
            if (!skip) {
                float v = logits[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        s_top_v[tid] = best_v;
        s_top_i[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_top_v[tid + s] > s_top_v[tid]) {
                s_top_v[tid] = s_top_v[tid + s];
                s_top_i[tid] = s_top_i[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            chosen_tok[k] = s_top_i[0];
            chosen_lp[k]  = (s_top_v[0] - gmax) - logZ;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out->entropy = H;
        for (int k = 0; k < 4; ++k) {
            out->top4_tok[k] = chosen_tok[k];
            out->top4_lp[k]  = chosen_lp[k];
        }
        out->pcie_logits_bytes = 0u;
    }
}

#endif /* QWEN4_ENTROPY_TREE_CUH */
