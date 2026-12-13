// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_attention_test.cu -o /tmp/qwen4_attention_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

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

// With zero queries every valid probability before normalization is one.
// Dyadic scales and small integers make each accumulation exact in FP32.
__host__ __device__ static int value_at(int pos, int head, int col) {
    return (pos * 37 + head * 13 + col * 3) % 23 - 11;
}
__host__ __device__ static float scale_at(int pos, int head, int col) {
    return 0.25f * (1 + ((pos + head + (col >> 5)) & 3));
}
__global__ void initialize(int8_t* values, half* scales) {
    const int pos = blockIdx.x >> 1, head = blockIdx.x & 1, col = threadIdx.x;
    values[blockIdx.x * 256 + col] = value_at(pos, head, col);
    if (col < 8) scales[blockIdx.x * 8 + col] = __float2half(scale_at(pos, head, col * 32));
}

int main() {
    constexpr int rows = 8, length = 500000;
    auto q = allocate<__nv_bfloat16>(rows * 4096);
    auto k = allocate<int8_t>(length * 512);
    auto v = allocate<int8_t>(length * 512);
    auto ks = allocate<half>(length * 16);
    auto vs = allocate<half>(length * 16);
    auto groups = allocate<int>(rows * 512);
    auto out = allocate<float>(rows * 4096);
    auto mx = allocate<float>(rows * 16);
    auto sum = allocate<float>(rows * 16);
    check(cudaMemset(q, 0, rows * 4096 * sizeof(*q)));
    initialize<<<length * 2, 256>>>(k, ks);
    initialize<<<length * 2, 256>>>(v, vs);
    check(cudaGetLastError());

    std::vector<int> ids(rows * 512);
    std::vector<float> output(rows * 4096), maxima(rows * 16), sums(rows * 16);
    for (int end : {83, 2051, 2052, 120000, length}) {
        const int base = end - rows;
        const bool sparse = end > 2051;
        for (int b = 0; b < rows; ++b) {
            const int n = (base + b + 1) / 4;
            for (int i = 0; i < 512; ++i) {
                int g = i * n / 512;
                if (b == 1 && i % 7 == 0) g = -1;
                if (b == 3 && i % 11 == 0) g = n;
                if (b == 5 && i < 4) g = -1;
                ids[b * 512 + i] = g;
            }
        }
        check(cudaMemcpy(groups, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
        k_qsa_gqa8_f16tc_iq<1><<<dim3(rows, 2), 128>>>(
            q, k, v, ks, vs, sparse ? groups : nullptr, out, mx, sum, nullptr, base, 1);
        check(cudaGetLastError());
        check(cudaMemcpy(output.data(), out, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(maxima.data(), mx, maxima.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(sums.data(), sum, sums.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (int b = 0; b < rows; ++b) {
            const int valid = base + b + 1;
            std::vector<int> positions;
            if (sparse) {
                for (int i = 0; i < std::min(512, valid / 4); ++i) {
                    const int g = ids[b * 512 + i];
                    if (g >= 0 && g < valid / 4)
                        for (int r = 0; r < 4; ++r) positions.push_back(4 * g + r);
                }
            }
            for (int p = sparse ? valid / 4 * 4 : 0; p < valid; ++p) positions.push_back(p);
            for (int h = 0; h < 2; ++h) {
                float expected[256] = {};
                for (int p : positions)
                    for (int c = 0; c < 256; ++c)
                        expected[c] += value_at(p, h, c) * scale_at(p, h, c);
                for (int i = 0; i < 8; ++i) {
                    const int row = b * 16 + h * 8 + i;
                    if (maxima[row] != 0 || sums[row] != float(positions.size())) {
                        std::fprintf(stderr, "end=%d row=%d max=%g sum=%g expected=%zu\n",
                                     end, row, maxima[row], sums[row], positions.size());
                        return EXIT_FAILURE;
                    }
                    for (int c = 0; c < 256; ++c) {
                        const float actual = output[row * 256 + c];
                        if (actual != expected[c]) {
                            std::fprintf(stderr, "end=%d row=%d col=%d got=%g expected=%g\n",
                                         end, row, c, actual, expected[c]);
                            return EXIT_FAILURE;
                        }
                    }
                }
            }
        }
    }
    for (void* p : std::vector<void*>{q, k, v, ks, vs, groups, out, mx, sum}) check(cudaFree(p));
    std::puts("Qwen4 dense and sparse INT8 attention match CPU reference");
}
