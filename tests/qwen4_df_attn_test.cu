// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_df_attn_test.cu -o /tmp/qwen4_df_attn_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;
using bf = __nv_bfloat16;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(EXIT_FAILURE);
    }
}

static bf* upload(const std::vector<bf>& v) {
    bf* p;
    check(cudaMalloc(&p, v.size() * sizeof(bf)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(bf), cudaMemcpyHostToDevice));
    return p;
}

// Zero queries give each visible key the same probability. Sparse integers
// make all partial sums exact and keep the mean away from BF16 halfway ties.
int main() {
    std::vector<bf> qkv(8 * 2560, bf(0.f)), values(DF_SLIDING_WIN * 256);
    std::vector<bf> output(8 * 2048);
    for (int t = 0; t < DF_SLIDING_WIN; ++t)
        for (int c = 0; c < 256; ++c)
            values[t * 256 + c] = bf(float((t + c * 13 + c / 128) % 61 == 0));
    for (int b = 0; b < 8; ++b)
        for (int c = 0; c < 256; ++c)
            qkv[b * 2560 + 2304 + c] = bf(float((b + c * 7) % 11 - 5));

    bf* x = upload(qkv);
    bf* qn = upload(std::vector<bf>(128, bf(1.f)));
    bf* kn = upload(std::vector<bf>(128, bf(1.f)));
    bf* keys = upload(std::vector<bf>(values.size(), bf(0.f)));
    bf* vals = upload(values);
    bf* out;
    int* pos;
    check(cudaMalloc(&out, output.size() * sizeof(bf)));
    check(cudaMalloc(&pos, sizeof(int)));
    for (int n : {0, 1, 7, 31, 32, 33, 2040, 2041, 2047, 2048, 2049, 120000, 499997, 500000}) {
        check(cudaMemcpy(pos, &n, sizeof(n), cudaMemcpyHostToDevice));
        k_df_attn_q8<<<dim3(8, 16), 128>>>(x, qn, kn, keys, vals, out,
                                            n % 2 ? pos : nullptr, n % 2 ? 0 : n);
        check(cudaGetLastError());
        check(cudaMemcpy(output.data(), out, output.size() * sizeof(bf), cudaMemcpyDeviceToHost));
        for (int b = 0; b < 8; ++b) {
            const int first = std::max(0, n + b + 1 - DF_SLIDING_WIN);
            for (int c = 0; c < 256; ++c) {
                float sum = 0;
                for (int t = first; t < n; ++t)
                    sum += __bfloat162float(values[(t % DF_SLIDING_WIN) * 256 + c]);
                for (int t = 0; t <= b; ++t)
                    sum += __bfloat162float(qkv[t * 2560 + 2304 + c]);
                float want = __bfloat162float(bf(sum / (n + b + 1 - first)));
                for (int i = 0; i < 8; ++i) {
                    int h = (c / 128) * 8 + i;
                    float got = __bfloat162float(output[b * 2048 + h * 128 + c % 128]);
                    if (got != want) {
                        std::fprintf(stderr, "n=%d row=%d head=%d col=%d got=%a expected=%a\n",
                                     n, b, h, c % 128, got, want);
                        return EXIT_FAILURE;
                    }
                }
            }
        }
    }
    for (auto p : {x, qn, kn, keys, vals, out}) check(cudaFree(p));
    check(cudaFree(pos));
    std::puts("DFlash causal windows match CPU reference");
}
