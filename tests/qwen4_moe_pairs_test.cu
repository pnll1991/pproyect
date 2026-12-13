// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_moe_pairs_test.cu -o /tmp/qwen4_moe_pairs_test
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "../third_party/qwen4_fast/csrc/kernels_iq_sm86.cuh"

using namespace q4iq;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

struct Routing {
    int ids[128], counts[256], offsets[257], tasks[256], n, tok[128], slot[128];
};

static void check_routes(const Routing& r, int batch) {
    int counts[256]{};
    for (int i = 0; i < batch * TOP_K; ++i) ++counts[r.ids[i]];
    int off = 0, ntasks = 0;
    for (int e = 0; e < 256; ++e) {
        assert(r.offsets[e] == off && r.counts[e] == counts[e]);
        off += counts[e];
        ntasks += (counts[e] + 1) / 2;
    }
    assert(r.offsets[256] == batch * TOP_K && r.n == ntasks);
    bool seen[128]{}, taken[128]{};
    int previous = 2;
    for (int i = 0; i < r.n; ++i) {
        int task = r.tasks[i], e = task & 255, first = (task >> 8) & 255, n = task >> 16;
        assert(n >= 1 && n <= previous && first >= r.offsets[e] && first + n <= r.offsets[e + 1]);
        previous = n;
        for (int j = first; j < first + n; ++j) {
            assert(r.tok[j] >= 0 && r.tok[j] < batch && r.slot[j] >= 0 && r.slot[j] < TOP_K);
            int k = r.tok[j] * TOP_K + r.slot[j];
            assert(r.ids[k] == e && !seen[k] && !taken[j]);
            seen[k] = taken[j] = true;
        }
    }
    for (int i = 0; i < batch * TOP_K; ++i) assert(seen[i] && taken[i]);
}

template<class T> static T* alloc(size_t n) {
    T* p;
    check(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}

int main() {
    constexpr int type = GGML_TYPE_IQ3_S;
    constexpr int blocks = 512 * 8 * 2 + 2048 * 2;
    constexpr size_t gu_row = 8 * sizeof(block_iq3_s), dn_row = 2 * sizeof(block_iq3_s);
    constexpr size_t up = 512 * gu_row, down = 2 * up;

    auto* r = alloc<Routing>(1);
    auto* weights = alloc<block_iq3_s>(8 * blocks);
    auto* experts = alloc<const uint8_t*>(256);
    auto* x = alloc<block_q8_1>(16 * 64);
    auto* probs = alloc<float>(128);
    auto* inter = alloc<block_q8_1>(128 * 16);
    auto* ref_inter = alloc<block_q8_1>(128 * 16);
    auto* parts = alloc<float>(128 * HIDDEN_SIZE);
    auto* ref_parts = alloc<float>(128 * HIDDEN_SIZE);

    std::mt19937 rng(378901);
    // Reuse eight banks of synthetic weights, including for routes into high expert IDs.
    for (size_t i = 0; i < 8 * blocks * sizeof(block_iq3_s); ++i)
        reinterpret_cast<uint8_t*>(weights)[i] = uint8_t(rng());
    for (int i = 0; i < 8 * blocks; ++i) weights[i].d = __float2half(1.f / 4096);
    for (int e = 0; e < 256; ++e) experts[e] = reinterpret_cast<uint8_t*>(weights + (e % 8) * blocks);
    for (int i = 0; i < 16 * 64; ++i) {
        int sum = 0;
        for (auto& q : x[i].qs) sum += (q = int(rng() % 255) - 127);
        x[i].ds = __floats2half2_rn(1.f / 128, float(sum) / 128);
    }
    for (int k = 0; k < 128; ++k) probs[k] = (1 + k % 8) / 36.f;

    int cases = 0;
    for (int b = 2; b <= 16; ++b) {
        // Span 8 forces maximum repetition. Span 0 makes all routes distinct.
        for (int span : {8, 9, 15, 32, 128, 256, 0}) {
            std::array<int, 256> ids;
            std::iota(ids.begin(), ids.end(), 0);
            std::shuffle(ids.begin(), ids.end(), rng);
            for (int i = 0; i < b; ++i) {
                if (span) std::shuffle(ids.begin(), ids.begin() + span, rng);
                for (int j = 0; j < 8; ++j) r->ids[i * 8 + j] = ids[span ? j : 8 * i + j];
            }
            k_moe_group_tokens_wl<true><<<1, 256>>>(r->ids, b, r->counts, r->offsets,
                r->tasks, &r->n, r->tok, r->slot, nullptr, nullptr, nullptr, nullptr);
            check(cudaDeviceSynchronize());
            check_routes(*r, b);
            ++cases;
            if (span != 9 && span != 32 && span != 0) continue;
            const int grid = b <= 8 ? 64 : 128;
            check(cudaMemset(inter, 0xa5, b * 8 * 16 * sizeof(block_q8_1)));
            check(cudaMemset(parts, 0xa5, b * 8 * HIDDEN_SIZE * sizeof(float)));
            k_moe_gu_silu_q8_grouped<type><<<dim3(16, grid), 256>>>(
                experts, r->tasks, &r->n, r->tok, x, inter, gu_row, up);
            k_moe_down_pairs<type><<<dim3(64, grid), 128>>>(experts, r->tasks,
                &r->n, r->tok, r->slot, probs, inter, parts, dn_row, down);
            for (int i = 0; i < b; ++i) {
                int k = i * 8;
                k_moe_gu_silu_q8_t1<type><<<dim3(8, 16), 256>>>(
                    experts, r->ids + k, x + i * 64, ref_inter + k * 16, gu_row, up);
                k_moe_down_t1<type><<<dim3(8, 256), 128>>>(experts, r->ids + k,
                    probs + k, ref_inter + k * 16, ref_parts + k * HIDDEN_SIZE, dn_row, down);
            }
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            for (int j = 0; j < b * 8; ++j) {
                int k = r->tok[j] * 8 + r->slot[j];
                assert(!std::memcmp(inter + j * 16, ref_inter + k * 16, 16 * sizeof(block_q8_1)));
            }
            assert(!std::memcmp(parts, ref_parts, b * 8 * HIDDEN_SIZE * sizeof(float)));
        }
    }
    check(cudaFree(r));
    check(cudaFree(weights));
    check(cudaFree(experts));
    check(cudaFree(x));
    check(cudaFree(probs));
    check(cudaFree(inter));
    check(cudaFree(ref_inter));
    check(cudaFree(parts));
    check(cudaFree(ref_parts));
    std::printf("%d MoE worklists passed, paired IQ3_S outputs match one-token kernels\n", cases);
}
