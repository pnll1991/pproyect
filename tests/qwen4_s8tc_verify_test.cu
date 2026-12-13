// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_s8tc_verify_test.cu -o /tmp/qwen4_s8tc_verify_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template<typename T>
static T* alloc(size_t n) {
    T* ptr;
    check(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}

template<int GT>
static void verify(int n, int k) {
    constexpr int b = 8;
    int ntiles = (n / 16) * (k / 32);
    size_t bytes = ntiles * s8tc_tile_bytes<GT>();
    auto* weights = alloc<uint8_t>(bytes);
    auto* x = alloc<block_q8_1>(b * (k / 32));
    auto* y = alloc<__nv_bfloat16>(b * n);
    auto* ref = alloc<__nv_bfloat16>(b * n);
    std::mt19937 rng(61407 + GT);
    // Set every scale explicitly. Random packed bits alone can yield NaNs.
    for (size_t i = 0; i < bytes; ++i) weights[i] = uint8_t(rng());
    auto scale = [&] { return (float(int(rng() % 1023) - 511) / 8192.f); };
    for (int i = 0; i < ntiles; ++i) {
        auto* p = weights + i * s8tc_tile_bytes<GT>();
        for (int j = 0; j < 16; ++j) {
            if constexpr (GT == GGML_TYPE_Q8_0)   reinterpret_cast<s8tc_tile_q8_0*>(p)->d[j] = __float2half(scale());
            if constexpr (GT == GGML_TYPE_Q4_0)   reinterpret_cast<s8tc_tile_q4_0*>(p)->d[j] = __float2half(scale());
            if constexpr (GT == GGML_TYPE_IQ4_XS) reinterpret_cast<s8tc_tile_iq4_xs*>(p)->d[j] = scale();
            if constexpr (GT == GGML_TYPE_Q4_K)   reinterpret_cast<s8tc_tile_q4_K*>(p)->dm[j] = make_float2(scale(), scale());
            if constexpr (GT == GGML_TYPE_Q5_K)   reinterpret_cast<s8tc_tile_q5_K*>(p)->dm[j] = make_float2(scale(), scale());
            if constexpr (GT == GGML_TYPE_Q6_K)   reinterpret_cast<s8tc_tile_q6_K*>(p)->sc[j] = make_float2(scale(), scale());
        }
    }
    for (int i = 0; i < b * (k / 32); ++i) {
        int sum = 0;
        for (auto& q : x[i].qs) sum += (q = int(rng() % 255) - 127);
        float d = std::abs(scale());
        x[i].ds = __floats2half2_rn(d, d * sum);
    }
    check(cudaMemset(y, 0xa5, b * n * sizeof(*y)));
    k_s8tc_packed_16r_sk4<GT, 1, false><<<n / 16, 128>>>(weights, x, ref, n, k, b);
    k_s8tc_verify8<GT><<<n / 16, 128>>>(weights, x, y, n, k);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (std::memcmp(ref, y, b * n * sizeof(*ref)) != 0) {
        std::fprintf(stderr, "Different BF16 output for type=%d N=%d K=%d\n", GT, n, k);
        std::exit(EXIT_FAILURE);
    }
    check(cudaFree(weights));
    check(cudaFree(x));
    check(cudaFree(y));
    check(cudaFree(ref));
}

int main() {
    for (int k : {512, 2048, 4096, 6144, 10240}) {
        #define RUN(GT) verify<GT>(1024, k)
        RUN(GGML_TYPE_Q4_0);
        RUN(GGML_TYPE_Q8_0);
        RUN(GGML_TYPE_Q4_K);
        RUN(GGML_TYPE_Q5_K);
        RUN(GGML_TYPE_Q6_K);
        RUN(GGML_TYPE_IQ4_XS);
        #undef RUN
    }
    std::puts("Eight-token packed GEMMs match the four-way split-K reference");
}
