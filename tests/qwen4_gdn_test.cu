// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_gdn_test.cu -o /tmp/qwen4_gdn_test
#include <cstdio>
#include <cstdlib>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;
using bf = __nv_bfloat16;
constexpr int cols = GDN_QKV_DIM + GDN_V_DIM;
constexpr int history = 3 * GDN_QKV_DIM;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(EXIT_FAILURE);
    }
}

template<class T> static T* allocate(size_t n) {
    T* ptr;
    check(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

// Generate FP16 projections whose low mantissa bits matter for BF16 rounding.
__global__ void initialize(half* projection, bf* core, float* weights, float* norm, float* state, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * cols)
        projection[i] = __float2half((int((i * 39916801u + 554193u) >> 16) - 32768) * 0.00012459f);
    if (i < n * GDN_V_DIM)
        core[i] = __float2bfloat16((int((i * 334497u + 991715u) >> 16) - 32768) * 0.00014171f);
    if (i < GDN_QKV_DIM * 4) weights[i] = float(int(i % 901) - 451) / 1021;
    if (i < GDN_HEAD_DIM) norm[i] = float(i + 4) / 64;
    if (i < history) state[i] = float(int(i % 217) - 97) / 324;
}

struct Buffers {
    bf *qkvz, *core;
    float *state, *halo;
    half* converted;
};

template<bool Fused>
static Buffers run(int n, int chunks, float* weights, float* norm) {
    Buffers b{allocate<bf>(n * cols), allocate<bf>(n * GDN_V_DIM),
              allocate<float>(history), allocate<float>((chunks + 1) * history),
              allocate<half>(n * GDN_V_DIM)};
    initialize<<<n * cols / 256, 256>>>(reinterpret_cast<half*>(b.qkvz), b.core, weights, norm, b.state, n);
    if (!Fused) k_half_to_bf16_inplace<<<n * cols / 1024, 256>>>(b.qkvz, n * cols);
    k_pf_gdn_conv1d_save_halo_iq<Fused><<<dim3(64, chunks + 1), 128>>>(b.qkvz, b.state, b.halo, n, chunks);
    k_pf_gdn_conv1d_silu_par_iq<Fused><<<dim3(64, chunks), 128>>>(b.qkvz, weights, b.halo, b.state, n, chunks);
    if (Fused) {
        k_gdn_norm_gate_q8<true, true><<<dim3(n, 32), 128>>>(b.core, b.qkvz, norm, nullptr, b.converted);
    }
    k_gdn_norm_gate_q8<Fused><<<dim3(n, 32), 128>>>(b.core, b.qkvz, norm, nullptr);
    if (!Fused) {
        k_bf16_to_half<<<n * GDN_V_DIM / 1024, 256>>>(b.core, b.converted, n * GDN_V_DIM);
    }
    check(cudaGetLastError());
    return b;
}

__global__ void compare(const unsigned short* a, const unsigned short* b, int length,
                        int pitch, int width, unsigned* mismatches) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length && i % pitch < width && a[i] != b[i]) atomicAdd(mismatches, 1u);
}

int main() {
    auto weights = allocate<float>(4 * GDN_QKV_DIM);
    auto norm = allocate<float>(GDN_HEAD_DIM);
    auto errors = allocate<unsigned>(1);
    for (int n : {65, 127, 288, 1024, 2048, 4096, 6144}) {
        const int chunks = (n + 63) / 64;
        auto a = run<false>(n, chunks, weights, norm);
        auto b = run<true>(n, chunks, weights, norm);
        check(cudaMemset(errors, 0, sizeof(unsigned)));
        auto equal = [&](auto* x, auto* y, int words, int pitch = 1, int width = 1) {
            compare<<<(words + 255) / 256, 256>>>(reinterpret_cast<const unsigned short*>(x),
                reinterpret_cast<const unsigned short*>(y), words, pitch, width, errors);
            check(cudaGetLastError());
        };
        // Z deliberately has a different storage format. Check its effect on the gated output.
        equal(a.qkvz, b.qkvz, n * cols, cols, GDN_QKV_DIM);
        equal(a.core, b.core, n * GDN_V_DIM);
        equal(a.converted, b.converted, n * GDN_V_DIM);
        equal(a.state, b.state, 2 * history);
        equal(a.halo, b.halo, 2 * (chunks + 1) * history);
        unsigned found;
        check(cudaMemcpy(&found, errors, sizeof(found), cudaMemcpyDeviceToHost));
        if (found) {
            std::fprintf(stderr, "GDN batch=%d mismatched 16-bit words=%u\n", n, found);
            return EXIT_FAILURE;
        }
        for (auto buf : {a, b}) {
            check(cudaFree(buf.qkvz));
            check(cudaFree(buf.core));
            check(cudaFree(buf.converted));
            check(cudaFree(buf.state));
            check(cudaFree(buf.halo));
        }
    }
    check(cudaFree(errors));
    check(cudaFree(weights));
    check(cudaFree(norm));
    std::puts("GDN projections, convolution state and gated output match");
}
