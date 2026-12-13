// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_moe_test.cu -o /tmp/qwen4_moe_test
#include <cstdio>
#include <cstdlib>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

// Packed negation relies on strictly positive magnitudes. Check the actual
// tables with every sign nibble against four independent byte operations.
template<class T, size_t N>
__device__ void check_grid(const T (&grid)[N], unsigned* errors) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * (sizeof(T) / 4) * 16) return;
    const unsigned word = i / 16;
    const unsigned signs = i % 16;
    const uint32_t magnitude = grid[word / (sizeof(T) / 4)] >> (32 * (word % (sizeof(T) / 4)));
    uint32_t expected = 0;
    for (int j = 0; j < 4; ++j) {
        const int v = (magnitude >> (8 * j)) & 255;
        if (v == 0 || v > 127) atomicAdd(errors, 1u);
        expected |= uint32_t(uint8_t((signs >> j) & 1 ? -v : v)) << (8 * j);
    }
    if (uint32_t(iq_apply_signs4(magnitude, signs)) != expected) atomicAdd(errors, 1u);
}

__global__ void check_signs(unsigned* errors) {
    check_grid(iq2xxs_grid, errors);
    check_grid(iq2xs_grid, errors);
    check_grid(iq2s_grid, errors);
    check_grid(iq3xxs_grid, errors);
    check_grid(iq3s_grid, errors);
}

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    unsigned *device, errors;
    check(cudaMalloc(&device, sizeof(errors)));
    check(cudaMemset(device, 0, sizeof(errors)));
    constexpr size_t threads = sizeof(iq2s_grid) / 4 * 16;
    check_signs<<<(threads + 255) / 256, 256>>>(device);
    check(cudaGetLastError());
    check(cudaMemcpy(&errors, device, sizeof(errors), cudaMemcpyDeviceToHost));
    check(cudaFree(device));
    std::printf("Qwen4 IQ2/IQ3 sign errors: %u\n", errors);
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
