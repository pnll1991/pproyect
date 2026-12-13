// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_moe_prefill_test.cu -o /tmp/qwen4_moe_prefill_test
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(EXIT_FAILURE);
    }
}

template<class T> static T* allocate(size_t n) {
    T* p;
    check(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}

// Reuse the codebook decoder, then form each integer product independently,
// without shared memory, ldmatrix, tensor cores or communication between lanes.
// Preserve the production reduction order of the two 128-column halves.
template<int Type, int Blocks>
__device__ float scalar_dot(const uint8_t* weights, const block_q8_1* x) {
    float sum[2] = {};
    for (int k = 0; k < Blocks; ++k) {
        for (int s = 0; s < 8; ++s) {
            int packed[8];
            float lo, hi;
            unpack32_s8_iq<Type>(weights, k, s, packed, lo, hi);
            const auto* w = reinterpret_cast<const int8_t*>(packed);
            const block_q8_1& a = x[k * 8 + s];
            int l = 0, h = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                l += w[j] * a.qs[j];
                h += w[j + 16] * a.qs[j + 16];
            }
            const float dx = __low2float(a.ds);
            if constexpr (iq_is_dual_scale<Type>())
                sum[s / 4] += dx * (lo * float(l) + hi * float(h));
            else
                sum[s / 4] += lo * dx * float(l + h);
        }
    }
    return sum[0] + sum[1];
}

template<int Type>
__global__ void reference_gate(const uint8_t* w, int stride, const block_q8_1* x,
                               const int* tokens, block_q8_1* out) {
    const int t = blockIdx.y, lane = threadIdx.x;
    const uint8_t* row = w + (32 * blockIdx.x + lane) * stride;
    x += 64 * tokens[t];
    float g = scalar_dot<Type, 8>(row, x);
    float u = scalar_dot<Type, 8>(row + 512 * stride, x);
    float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    int q = amax > 0 ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sq = q;
    for (int step = 16; step; step >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, step);
    auto& block = out[16 * t + blockIdx.x];
    block.qs[lane] = int8_t(q);
    if (!lane) block.ds = __floats2half2_rn(d, d * sq);
}

template<int Type>
__global__ void reference_down(const uint8_t* w, int stride, const block_q8_1* x,
                               const int* tokens, const int* slots, const float* probs, float* out) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const int idx = 8 * tokens[t] + slots[t];
    out[idx * 2048 + lane] = scalar_dot<Type, 2>(w + lane * stride, x + 16 * t) * probs[idx];
}

template<int Type> static void run() {
    const int stride = ggml_type_size(Type);
    const int dn_offset = 1024 * 8 * stride;
    const int bytes = dn_offset + 32 * 2 * stride;
    auto* weights = allocate<uint8_t>(bytes);
    auto* ptr = allocate<const uint8_t*>(1);
    auto* meta = allocate<int>(4);
    auto* tok = allocate<int>(64);
    auto* slot = allocate<int>(64);
    auto* probs = allocate<float>(64 * 8);
    auto* x = allocate<block_q8_1>(64 * 64);
    auto* inter = allocate<block_q8_1>(64 * 16);
    auto* ref = allocate<block_q8_1>(64 * 16);
    auto* down = allocate<float>(64 * 8 * 2048);
    auto* expected = allocate<float>(64 * 8 * 2048);

    unsigned seed = 7137;
    auto random_byte = [&]() { seed = 1664525u * seed + 1013904223u; return seed >> 24; };
    for (int i = 0; i < bytes; ++i) weights[i] = uint8_t(random_byte());
    for (int i = 0; i < bytes; i += stride)
        *reinterpret_cast<half*>(weights + i) = __float2half((1 + random_byte() % 5) / 2048.f);
    for (int i = 0; i < 64 * 64; ++i) {
        x[i].ds = __floats2half2_rn((1 + random_byte() % 9) / 128.f, 0);
        for (auto& v : x[i].qs) v = int(random_byte() % 255) - 127;
    }
    for (int i = 0; i < 64; ++i) {
        tok[i] = (i * 13 + 29) % 64;
        slot[i] = i % 8;
        probs[tok[i] * 8 + slot[i]] = (i + 1) / 512.f;
    }
    ptr[0] = weights;
    meta[0] = meta[1] = 0;
    meta[3] = 1;
    for (int n : {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 47, 48, 49, 63, 64}) {
        meta[2] = n;
        for (auto* p : {inter, ref}) check(cudaMemset(p, 0xa5, 64 * 16 * sizeof(*p)));
        for (auto* p : {down, expected}) check(cudaMemset(p, 0xa5, 64 * 8 * 2048 * sizeof(*p)));
        reference_gate<Type><<<dim3(16, n), 32>>>(weights, 8 * stride, x, tok, ref);
        reference_down<Type><<<n, 32>>>(weights + dn_offset, 2 * stride, ref, tok, slot, probs, expected);
        k_moe_gu_silu_s8tc_pf_wl<Type><<<dim3(16, 2), 256>>>(
            ptr, meta, meta + 1, meta + 2, meta + 3, tok, x, inter, 8 * stride, dn_offset / 2);
        k_moe_down_s8tc_pf_wl<Type><<<dim3(1, 2), 256>>>(
            ptr, meta, meta + 1, meta + 2, meta + 3, tok, slot, probs, inter, down, 2 * stride, dn_offset);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (std::memcmp(inter, ref, 64 * 16 * sizeof(*ref)) ||
            std::memcmp(down, expected, 64 * 8 * 2048 * sizeof(*down))) {
            std::fprintf(stderr, "MoE scalar mismatch for type %d at %d rows\n", Type, n);
            std::exit(EXIT_FAILURE);
        }
    }
    check(cudaFree(weights)); check(cudaFree(ptr)); check(cudaFree(meta));
    check(cudaFree(tok)); check(cudaFree(slot)); check(cudaFree(probs)); check(cudaFree(x));
    check(cudaFree(inter)); check(cudaFree(ref)); check(cudaFree(down)); check(cudaFree(expected));
}

int main() {
    run<GGML_TYPE_IQ3_S>();
    run<GGML_TYPE_IQ2_S>();
    std::puts("MoE gate, up and down match scalar products for 32 partial and full tiles");
}
