// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_ple_test.cu -o /tmp/qwen4_ple_test
// compute-sanitizer --tool racecheck --error-exitcode 1 /tmp/qwen4_ple_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static void check_gate(int batch) {
    const int n = batch * HC_DIM;
    const int nv = batch * HIDDEN_SIZE;
    __nv_bfloat16* key = nullptr;
    float* weight = nullptr;
    check(cudaMallocManaged(&key, (4 * n + nv) * sizeof(*key)));
    check(cudaMallocManaged(&weight, HC_DIM * sizeof(*weight)));
    auto* query = key + n;
    auto* value = query + n;
    auto* gated = value + nv;
    auto* normed = gated + n;
    std::fill_n(key, 2 * n, __float2bfloat16(0.0f));
    std::fill_n(value, nv, __float2bfloat16(1.0f));
    std::fill_n(weight, HC_DIM, 1.0f);
    std::fill_n(gated, 2 * n, __float2bfloat16(-1.0f));

    k_ple_gate_streams_iq<<<dim3(batch, HC_COUNT), 256>>>(
        key, query, value, weight, gated, normed);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    // A zero dot product gives sigmoid(sqrt(1e-6)), rounded to 0.5 in BF16.
    // Each warp then contributes 64 to the RMS sum. Reusing the gate slot
    // before all warps have read it can make late readers use 64 as the gate.
    for (int i = 0; i < n; ++i) {
        const float g = __bfloat162float(gated[i]);
        const float y = __bfloat162float(normed[i]);
        if (g != 0.5f || y != 1.0f) {
            std::fprintf(stderr, "PLE batch=%d token=%d stream=%d dim=%d gated=%g normed=%g\n",
                         batch, i / HC_DIM, i % HC_DIM / HIDDEN_SIZE, i % HIDDEN_SIZE, g, y);
            std::exit(EXIT_FAILURE);
        }
    }
    check(cudaFree(weight));
    check(cudaFree(key));
}

int main() {
    // Decode, speculative verification, final partial chunk and full prefill chunk.
    for (int batch : {1, 8, 500000 % 1024, 1024}) check_gate(batch);
    std::puts("Qwen4 PLE gate and RMSNorm passed");
}
