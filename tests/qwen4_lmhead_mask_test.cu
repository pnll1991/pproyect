// nvcc -O3 -std=c++17 --use_fast_math -arch=sm_86 tests/qwen4_lmhead_mask_test.cu -o /tmp/qwen4_lmhead_mask_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

template<typename T>
static T* alloc(size_t n) {
    T* ptr = nullptr;
    check(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}

template<int GT>
static void fill_lm_tiles(uint8_t* weights, int n_rows, int k, std::mt19937& rng) {
    const int ntiles = (n_rows / 16) * (k / 32);
    const size_t tbytes = s8tc_tile_bytes<GT>();
    const size_t bytes = size_t(ntiles) * tbytes;
    for (size_t i = 0; i < bytes; ++i) weights[i] = uint8_t(rng());
    auto scale = [&] { return float(int(rng() % 1023) - 511) / 8192.f; };
    for (int i = 0; i < ntiles; ++i) {
        auto* p = weights + size_t(i) * tbytes;
        for (int j = 0; j < 16; ++j) {
            if constexpr (GT == GGML_TYPE_Q8_0) reinterpret_cast<s8tc_tile_q8_0*>(p)->d[j] = __float2half(scale());
            if constexpr (GT == GGML_TYPE_Q4_0) reinterpret_cast<s8tc_tile_q4_0*>(p)->d[j] = __float2half(scale());
            if constexpr (GT == GGML_TYPE_Q6_K) reinterpret_cast<s8tc_tile_q6_K*>(p)->sc[j] = make_float2(scale(), scale());
        }
    }
}

static void fill_q8_rows(block_q8_1* x, int rows, int k, std::mt19937& rng) {
    const int nb = k / 32;
    for (int i = 0; i < rows * nb; ++i) {
        int sum = 0;
        for (auto& q : x[i].qs) sum += (q = int(rng() % 255) - 127);
        float d = float((rng() % 511) + 1) / 8192.f;
        x[i].ds = __floats2half2_rn(d, d * sum);
    }
}

template<int GT>
static void verify_lmhead_mask() {
    constexpr int N = VOCAB_SIZE;
    constexpr int K = HIDDEN_SIZE;
    constexpr int LM_PARTS = 492;
    constexpr int DF_ROWS = 7;
    constexpr int TILES = N / 16;

    const int ntiles = TILES * (K / 32);
    auto* weights = alloc<uint8_t>(size_t(ntiles) * s8tc_tile_bytes<GT>());
    auto* x_q8 = alloc<block_q8_1>(DF_ROWS * (K / 32));
    auto* logits0 = alloc<float>(N);
    auto* logits_nomask = alloc<float>(N);
    auto* logits1 = alloc<float>(N);
    auto* part_v = alloc<float>(LM_PARTS);
    auto* part_i = alloc<int>(LM_PARTS);
    auto* out_id = alloc<int64_t>(1);
    auto* df_part_v = alloc<float>(DF_ROWS * DF_TOPK_BLOCKS_IQ * 16);
    auto* df_part_i = alloc<int>(DF_ROWS * DF_TOPK_BLOCKS_IQ * 16);
    auto* df_top_v = alloc<float>(DF_ROWS * 16);
    auto* df_top_i = alloc<int64_t>(DF_ROWS * 16);
    auto* ban_mask = alloc<uint16_t>(TILES);
    auto* ban_active = alloc<int>(1);

    std::mt19937 rng(4242 + GT);
    fill_lm_tiles<GT>(weights, N, K, rng);
    fill_q8_rows(x_q8, DF_ROWS, K, rng);
    std::memset(ban_mask, 0, size_t(TILES) * sizeof(uint16_t));

    // 1. ban_active=0 (both null mask and non-null mask) vs argmax
    *ban_active = 0;
    k_lmhead_packed_logits1<GT><<<LM_PARTS, 128>>>(weights, x_q8, logits_nomask, nullptr, nullptr);
    k_lmhead_packed_logits1<GT><<<LM_PARTS, 128>>>(weights, x_q8, logits0, ban_mask, ban_active);
    k_lmhead_packed_argmax<GT, 1><<<dim3(LM_PARTS, 1), 128>>>(weights, x_q8, part_v, part_i, 1, ban_mask, ban_active);
    k_lm_head_argmax_stage2_iq<<<1, 256>>>(part_v, part_i, out_id, LM_PARTS);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    if (std::memcmp(logits0, logits_nomask, size_t(N) * sizeof(float)) != 0) {
        std::fprintf(stderr, "Logits mismatch with ban_active=0 (type=%d)\n", GT);
        std::exit(EXIT_FAILURE);
    }

    int cpu_best0 = 0;
    for (int r = 0; r < N; ++r) {
        if (!std::isfinite(logits0[r])) {
            std::fprintf(stderr, "Non-finite logit row=%d type=%d\n", r, GT);
            std::exit(EXIT_FAILURE);
        }
        if (logits0[r] > logits0[cpu_best0]) cpu_best0 = r;
    }
    if (*out_id != cpu_best0) {
        std::fprintf(stderr, "Argmax mismatch ban_active=0 type=%d got=%lld exp=%d\n",
                     GT, (long long)*out_id, cpu_best0);
        std::exit(EXIT_FAILURE);
    }

    // 2. Build mask with full-skip 0xFFFF tiles (boundary + unmasked winner tile) + partial masked tiles
    const int win_tile = cpu_best0 >> 4;
    ban_mask[0] = 0xFFFFu;
    ban_mask[TILES - 1] = 0xFFFFu;
    ban_mask[win_tile] = 0xFFFFu;

    int runner_up = -1;
    for (int r = 0; r < N; ++r) {
        const int t = r >> 4;
        if (ban_mask[t] == 0xFFFFu) continue;
        if (runner_up < 0 || logits0[r] > logits0[runner_up]) runner_up = r;
    }
    if (runner_up < 0) {
        std::fprintf(stderr, "Failed to locate runner-up row\n");
        std::exit(EXIT_FAILURE);
    }
    // Partial mask on runner_up's tile (1 row banned, 15 rows remain active)
    ban_mask[runner_up >> 4] |= static_cast<uint16_t>(1u << (runner_up & 15));

    *ban_active = 1;
    k_lmhead_packed_logits1<GT><<<LM_PARTS, 128>>>(weights, x_q8, logits1, ban_mask, ban_active);
    k_lmhead_packed_argmax<GT, 1><<<dim3(LM_PARTS, 1), 128>>>(weights, x_q8, part_v, part_i, 1, ban_mask, ban_active);
    k_lm_head_argmax_stage2_iq<<<1, 256>>>(part_v, part_i, out_id, LM_PARTS);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    auto is_masked = [&](int row) -> bool {
        return ((ban_mask[row >> 4] >> (row & 15)) & 1u) != 0;
    };
    int cpu_best1 = -1;
    for (int r = 0; r < N; ++r) {
        if (is_masked(r)) {
            if (logits1[r] != -1e30f) {
                std::fprintf(stderr, "Masked row %d not set to -1e30f (got=%g)\n", r, logits1[r]);
                std::exit(EXIT_FAILURE);
            }
        } else {
            if (logits1[r] != logits0[r]) {
                std::fprintf(stderr, "Unmasked row %d changed (got=%g exp=%g)\n", r, logits1[r], logits0[r]);
                std::exit(EXIT_FAILURE);
            }
            if (cpu_best1 < 0 || logits1[r] > logits1[cpu_best1]) cpu_best1 = r;
        }
    }
    if (*out_id != cpu_best1 || is_masked((int)*out_id)) {
        std::fprintf(stderr, "Masked argmax mismatch type=%d got=%lld exp=%d\n",
                     GT, (long long)*out_id, cpu_best1);
        std::exit(EXIT_FAILURE);
    }

    // 3. DFlash2 Top-16 stage1 + stage2 (ban_active=0 & 1 across all 7 query slots)
    k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128>>>(
        weights, x_q8, df_part_v, df_part_i, N, ban_mask, ban_active);
    k_df_lmhead_topk16_stage2_iq<<<DF_ROWS, 128>>>(df_part_v, df_part_i, df_top_v, df_top_i);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    for (int s = 0; s < DF_ROWS; ++s) {
        k_lmhead_packed_logits1<GT><<<LM_PARTS, 128>>>(weights, x_q8 + size_t(s) * (K / 32), logits1, ban_mask, ban_active);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        int best_s = -1;
        for (int r = 0; r < N; ++r) {
            if (!is_masked(r) && (best_s < 0 || logits1[r] > logits1[best_s])) best_s = r;
        }
        if (df_top_i[s * 16 + 0] != best_s) {
            std::fprintf(stderr, "DFlash top1 mismatch slot=%d type=%d got=%lld exp=%d\n",
                         s, GT, (long long)df_top_i[s * 16 + 0], best_s);
            std::exit(EXIT_FAILURE);
        }
        for (int k = 0; k < 16; ++k) {
            const int64_t tid = df_top_i[s * 16 + k];
            if (tid < 0 || tid >= N || is_masked((int)tid)) {
                std::fprintf(stderr, "DFlash masked/invalid token leaked slot=%d k=%d id=%lld\n",
                             s, k, (long long)tid);
                std::exit(EXIT_FAILURE);
            }
        }
    }

    // Also test ban_active=0 on DFlash top16 slot 0 matches unmasked argmax
    *ban_active = 0;
    k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128>>>(
        weights, x_q8, df_part_v, df_part_i, N, ban_mask, ban_active);
    k_df_lmhead_topk16_stage2_iq<<<DF_ROWS, 128>>>(df_part_v, df_part_i, df_top_v, df_top_i);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (df_top_i[0] != cpu_best0) {
        std::fprintf(stderr, "DFlash unmasked top1 mismatch type=%d got=%lld exp=%d\n",
                     GT, (long long)df_top_i[0], cpu_best0);
        std::exit(EXIT_FAILURE);
    }

    check(cudaFree(ban_active));
    check(cudaFree(ban_mask));
    check(cudaFree(df_top_i));
    check(cudaFree(df_top_v));
    check(cudaFree(df_part_i));
    check(cudaFree(df_part_v));
    check(cudaFree(out_id));
    check(cudaFree(part_i));
    check(cudaFree(part_v));
    check(cudaFree(logits1));
    check(cudaFree(logits_nomask));
    check(cudaFree(logits0));
    check(cudaFree(x_q8));
    check(cudaFree(weights));
    std::printf("LM-head + DFlash ban_mask verified for gtype=%d\n", GT);
}

static void verify_ple_staged(int B) {
    constexpr int TOTAL_ROWS = 2048;
    auto* tok_ids = alloc<int64_t>(B);
    auto* prev_toks = alloc<int64_t>(2);
    auto* mult = alloc<int64_t>(3);
    auto* offs = alloc<int64_t>(PLE_NUM_HEADS);
    auto* vsz = alloc<int64_t>(PLE_NUM_HEADS);
    auto* ple_tbl = alloc<block_iq4_nl>(size_t(TOTAL_ROWS) * 4);
    auto* staged = alloc<block_iq4_nl>(size_t(B) * PLE_NUM_HEADS * 4);
    auto* out_ref = alloc<__nv_bfloat16>(size_t(B) * PLE_IN_DIM);
    auto* out_stg = alloc<__nv_bfloat16>(size_t(B) * PLE_IN_DIM);

    std::mt19937 rng(919 + B);
    for (int i = 0; i < TOTAL_ROWS * 4; ++i) {
        ple_tbl[i].d = __float2half(float(int(rng() % 255) - 127) / 64.f);
        for (int j = 0; j < 16; ++j) ple_tbl[i].qs[j] = uint8_t(rng());
    }
    mult[0] = 6364136223846793005LL;
    mult[1] = 1442695040888963407LL;
    mult[2] = -7046029254386353131LL;
    int64_t cur = 0;
    for (int h = 0; h < PLE_NUM_HEADS; ++h) {
        offs[h] = cur;
        vsz[h] = 97 + h * 3;
        cur += vsz[h];
    }
    prev_toks[0] = 17;
    prev_toks[1] = (B == 1) ? PLE_EOS_ID : 55;
    for (int b = 0; b < B; ++b) {
        tok_ids[b] = (b == 3) ? PLE_EOS_ID : int64_t(rng() % VOCAB_SIZE);
    }

    // Mirror engine_iq.cu::stage_ple_rows on host
    for (int b = 0; b < B; ++b) {
        const int64_t t0 = tok_ids[b];
        const int64_t t1 = (b >= 1) ? tok_ids[b - 1] : prev_toks[1];
        int64_t t2 = (b >= 2) ? tok_ids[b - 2] : ((b == 1) ? prev_toks[1] : prev_toks[0]);
        if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
        const int64_t base_mix = (t0 * mult[0]) ^ (t1 * mult[1]);
        const int64_t tri_mix = base_mix ^ (t2 * mult[2]);
        block_iq4_nl* dst_tok = staged + size_t(b) * 64;
        for (int h = 0; h < PLE_NUM_HEADS; ++h) {
            const int64_t vs = vsz[h];
            int64_t rem = ((h >= 8) ? tri_mix : base_mix) % vs;
            if (rem < 0) rem += vs;
            const int64_t row = rem + offs[h];
            std::memcpy(dst_tok + h * 4, ple_tbl + size_t(row) * 4, 4 * sizeof(block_iq4_nl));
        }
    }

    k_ple_iq4_nl_lookup<<<dim3(B, PLE_NUM_HEADS), 128>>>(tok_ids, prev_toks, mult, offs, vsz, ple_tbl, out_ref);
    k_ple_iq4_nl_dequant_staged<<<dim3(B, PLE_NUM_HEADS), 128>>>(staged, out_stg);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    if (std::memcmp(out_ref, out_stg, size_t(B) * PLE_IN_DIM * sizeof(__nv_bfloat16)) != 0) {
        std::fprintf(stderr, "PLE staged vs UVA lookup mismatch for B=%d\n", B);
        std::exit(EXIT_FAILURE);
    }

    check(cudaFree(out_stg));
    check(cudaFree(out_ref));
    check(cudaFree(staged));
    check(cudaFree(ple_tbl));
    check(cudaFree(vsz));
    check(cudaFree(offs));
    check(cudaFree(mult));
    check(cudaFree(prev_toks));
    check(cudaFree(tok_ids));
}

int main() {
    verify_lmhead_mask<GGML_TYPE_Q4_0>();
    verify_lmhead_mask<GGML_TYPE_Q8_0>();
    verify_lmhead_mask<GGML_TYPE_Q6_K>();
    for (int B : {1, 8, 64}) verify_ple_staged(B);
    std::puts("All LM-head ban_mask and staged PLE parity checks passed");
}
