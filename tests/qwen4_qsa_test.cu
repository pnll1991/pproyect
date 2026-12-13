// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_qsa_test.cu -o /tmp/qwen4_qsa_test
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <type_traits>
#include <vector>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(rc));
        std::exit(EXIT_FAILURE);
    }
}

// Cover complete and partial query octets, including an unaligned stride.
// Compare to signed integer dot products and the original FP32 reduction tree.
static void check_scores(int pos, int rows, bool dynamic) {
    const int stride = (pos + rows) / 4 + 3;
    std::vector<int8_t> q(size_t(rows) * 4 * 128), k(size_t(stride) * 128);
    std::vector<float> qs(rows * 4), ks(stride), scores(size_t(rows) * stride, -5.f);
    unsigned seed = 55317;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 24; };
    for (auto& x : q) x = int(next()) - 128;
    for (auto& x : k) x = int(next()) - 128;
    for (auto& x : qs) x = next() * 0.0001723f;
    for (auto& x : ks) x = next() * 0.0001171f;

    auto upload = [](auto& v) {
        typename std::decay_t<decltype(v)>::value_type* data = nullptr;
        const size_t bytes = v.size() * sizeof(*data);
        check(cudaMalloc(&data, bytes));
        check(cudaMemcpy(data, v.data(), bytes, cudaMemcpyHostToDevice));
        return data;
    };
    auto *dq = upload(q), *dk = upload(k);
    auto *dqs = upload(qs), *dks = upload(ks), *out = upload(scores);
    std::vector<int> start{pos - 13};
    int* base = dynamic ? upload(start) : nullptr;
    std::vector<float> maxima(size_t(rows) * QSA_PARTIAL_COLS, -1.f);
    const bool fused = qsa_use_partial_max(rows, stride);
    auto* part = fused ? upload(maxima) : nullptr;
    if (fused) {
        k_qsa_idx_score_s8tc_batched<true><<<dim3((rows + 7) / 8, QSA_MAX_SPLITS), 64>>>(
            dq, dqs, dk, dks, out, base, dynamic ? 13 : pos, stride, rows, part);
        check(cudaMemcpy(maxima.data(), part, maxima.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaFree(part));
    } else {
        k_qsa_idx_score_s8tc_batched<<<dim3((rows + 7) / 8, 256), 64>>>(
            dq, dqs, dk, dks, out, base, dynamic ? 13 : pos, stride, rows);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(scores.data(), out, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (base) check(cudaFree(base));
    for (auto* p : {dq, dk}) check(cudaFree(p));
    for (auto* p : {dqs, dks, out}) check(cudaFree(p));

    for (int row = 0; row < rows; ++row) {
        const int valid = (pos + row + 1) / 4;
        if (fused) {
            std::vector<float> expected(QSA_PARTIAL_COLS, 0.f);
            for (int g = 0; g < valid; ++g) {
                auto& peak = expected[(g / 16) % QSA_PARTIAL_COLS];
                peak = std::max(peak, scores[size_t(row) * stride + g]);
            }
            if (!std::equal(expected.begin(), expected.end(), maxima.begin() + size_t(row) * QSA_PARTIAL_COLS)) {
                std::fprintf(stderr, "Incorrect causal maxima at pos=%d row=%d\n", pos, row);
                std::exit(EXIT_FAILURE);
            }
        }
        const int end = (pos + std::min(rows, (row / 8 + 1) * 8)) / 4;
        for (int g = 0; g < stride; ++g) {
            if (g >= 64 && g < valid - 64 && g % 997) continue;
            float expected = g < end ? -1e30f : -5.f;
            if (g < valid) {
                float h[4];
                for (int head = 0; head < 4; ++head) {
                    const int qi = row * 4 + head;
                    int dot = 0;
                    for (int j = 0; j < 128; ++j)
                        dot += int(q[qi * 128 + j]) * int(k[g * 128 + j]);
                    h[head] = std::max(0.f, float(dot) * qs[qi] * ks[g]);
                }
                expected = (h[0] + h[1]) + (h[2] + h[3]);
            }
            const float got = scores[size_t(row) * stride + g];
            if (expected != got) {
                std::fprintf(stderr, "pos=%d row=%d group=%d expected=%a got=%a\n",
                             pos, row, g, expected, got);
                std::exit(EXIT_FAILURE);
            }
        }
    }
}

// The selector keeps the highest bins, takes ties from left to right, then
// emits the chosen indices in sequence order. Nonzero rows have a maximum of
// exactly 256. The binary fraction 255/256 is exact even with fast division.
static void check_selection(int pos, int rows, bool dynamic) {
    const int stride = ((pos + rows) / 4 + 31) / 32 * 32;
    std::vector<float> scores(size_t(rows) * stride, 1e6f); // future groups must be ignored
    std::vector<int> expected(rows * 512, -1);
    for (int b = 0; b < rows; ++b) {
        const int n = (pos + b + 1) / 4;
        float* row = scores.data() + size_t(b) * stride;
        for (int i = 0; i < n; ++i) {
            const unsigned v = unsigned(i) * 2654435761u + unsigned(b);
            switch (b % 5) {
                case 0: row[i] = 0; break;
                case 1: row[i] = 256; break;
                case 2: row[i] = (i % 997 == 0) ? 256 : 0; break;
                case 3: row[i] = (i % 11 == 0) ? 1.25f : 1.5f; break;
                default: row[i] = float((v >> 12) % 1021) * 0.25f; break;
            }
        }
        if (n && b % 5 != 0) row[n - 1] = 256;
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        const int count = std::min(n, 512);
        auto bin = [&](int i) { return row[i] > 0 ? std::max(1, int(row[i] * (255.0f / 256.0f))) : 0; };
        std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](int i, int j) {
            return bin(i) != bin(j) ? bin(i) > bin(j) : i < j;
        });
        std::sort(order.begin(), order.begin() + count);
        std::copy_n(order.begin(), count, expected.begin() + b * 512);
    }
    float* input = nullptr;
    int *output = nullptr, *base = nullptr;
    check(cudaMalloc(&input, scores.size() * sizeof(float)));
    check(cudaMalloc(&output, expected.size() * sizeof(int)));
    check(cudaMemset(output, 0xa5, expected.size() * sizeof(int)));
    check(cudaMemcpy(input, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (dynamic) {
        check(cudaMalloc(&base, sizeof(int)));
        check(cudaMemcpy(base, &pos, sizeof(int), cudaMemcpyHostToDevice));
    }
    float* scratch = nullptr;
    check(cudaMalloc(&scratch, 256 * 16 * 256 * sizeof(float)));
    launch_qsa_topk(input, output, scratch, rows, base, dynamic ? 0 : pos, stride, nullptr);
    check(cudaGetLastError());
    std::vector<int> got(expected.size());
    check(cudaMemcpy(got.data(), output, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (got != expected) {
        const auto i = std::mismatch(got.begin(), got.end(), expected.begin()).first - got.begin();
        std::fprintf(stderr, "pos=%d row=%td slot=%td expected=%d got=%d\n",
                     pos, i / 512, i % 512, expected[i], got[i]);
        std::exit(EXIT_FAILURE);
    }
    if (base) check(cudaFree(base));
    check(cudaFree(scratch));
    check(cudaFree(output));
    check(cudaFree(input));
}

int main() {
    check_scores(2047, 9, false);
    check_scores(119873, 127, false);
    check_scores(499984, 16, true);
    check_scores(233801, 71, true);
    check_scores(499872, 128, false);
    check_selection(2031, 67, true);
    check_selection(8192, 41, false);
    check_selection(8189, 73, true);
    check_selection(64711, 83, false);
    check_selection(499819, 73, true);
    check_selection(119872, 128, false);
    for (int groups : {16384, 32768, 65536, 131072, 262144}) {
        check_selection(groups * 4 - 128, 128, false);
        check_selection(groups * 4 - 127, 128, false);
    }
    check_selection(500000 - 320, 320, false);
    check_selection(499872, 128, false);
    check_selection(119999, 1, true);
    check_selection(120000, 16, false);
    check_selection(499999, 1, false);
    check_selection(500000, 8, true);
    check_selection(1048576, 16, true);
    check_selection(524424, 120, false);
    check_selection(1048544, 32, true);
    std::puts("Qwen4 QSA groups match CPU reference");
}
