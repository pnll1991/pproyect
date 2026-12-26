// Synthetic one-layer attention check, independent of checkpoint/tokenizer.
#include "kv_cavity_o1.cuh"
#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)
#include "kv_full_stream.cuh"

static void check(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); exit(1); }
}

// With q[64]=16, a single non-RoPE component k[64] produces score k[64].
// Put markers in separate V dimensions to check each contribution independently.
static void marker(uint8_t* pg, int token, int dim, int score) {
    for (int h = 0; h < 2; ++h) {
        int vec = 2 * token + h;
        uint8_t* k = pg + KV_O1_LAYER_K_QS_OFF + vec * 128;
        uint8_t* v = pg + KV_O1_LAYER_V_QS_OFF + vec * 128;
        memset(k + 32, 0x88, 16);
        memset(v, 0x88, 16);
        k[32] = 0x89;
        v[dim / 2] = dim % 2 ? 0x98 : 0x89;
        ((uint16_t*)(pg + KV_O1_LAYER_K_D_OFF))[vec * 8 + 2] = kv_o1_half_to_u16(__float2half(score));
        ((uint16_t*)(pg + KV_O1_LAYER_V_D_OFF))[vec * 8] = kv_o1_half_to_u16(__float2half(1));
    }
}

int main(int argc, char** argv) {
    if (argc != 3 || (strcmp(argv[2], "21") && strcmp(argv[2], "24"))) {
        fprintf(stderr, "Usage: %s DIRECTORY 21|24\n", argv[0]); return 2;
    }
    const uint64_t prefix = 1ULL << atoi(argv[2]);
    KvCavityO1 kv;
    kv.init(1, 10000000.f);
    KvFullStream s{};
    s.check_capacity(argv[1], (prefix + 2) / KV_O1_FULL_LAYERS + KV_O1_PAGE_TOKENS);
    s.start(argv[1]);
    // A sparse round trip tests byte offsets only. Never use the hole in attention.
    uint64_t last = s.pages(s.limit) - 1;
    memset(s.host, 0x53, s.bytes);
    s.transfer(1, last, 1, true);
    memset(s.host, 0x37, s.bytes);
    s.transfer(1, 0, 1, true);
    s.transfer(1, last, 1, false);
    for (size_t i = 0; i < s.bytes; ++i) check(s.host[i] == 0x53, "last page");
    s.transfer(1, 0, 1, false);
    for (size_t i = 0; i < s.bytes; ++i) check(s.host[i] == 0x37, "first page");
    printf("File addressing only: pages 0 and %llu distinct\n", (unsigned long long)last);
    fflush(stdout);

    // Write every page in layer 0. No holes. Match all 16 heads against a
    // closed-form softmax including (prefix - 3) ordinary zero-score keys.
    for (uint64_t p = 0; p < s.pages(prefix); p += s.tile_pages) {
        memset(s.host, 0, s.tile_pages * s.bytes);
        if (!p) marker(s.host, 0, 0, 15);
        if (p == KV_O1_MAX_PAGES) marker(s.host, 17, 1, 16);
        if (p + s.tile_pages == s.pages(prefix))
            marker(s.host + (s.tile_pages - 1) * s.bytes, 63, 2, 17);
        s.transfer(0, p, s.tile_pages, true);
    }
    s.length[0] = prefix;
    using BF = __nv_bfloat16;
    BF *q, *k, *v, *gate, *out;
    CUDA_CHECK(cudaMallocManaged(&q, 2 * 4096 * sizeof(BF)));
    CUDA_CHECK(cudaMallocManaged(&gate, 2 * 4096 * sizeof(BF)));
    CUDA_CHECK(cudaMallocManaged(&out, 2 * 4096 * sizeof(BF)));
    CUDA_CHECK(cudaMallocManaged(&k, 2 * 512 * sizeof(BF)));
    CUDA_CHECK(cudaMallocManaged(&v, 2 * 512 * sizeof(BF)));
    for (int i = 0; i < 8192; ++i) {
        q[i] = (i % 256 == 64) ? 16.f : 0.f;
        gate[i] = 0.f;
    }
    for (int i = 0; i < 1024; ++i) {
        k[i] = (i >= 512 && i % 256 == 64) ? 18.f : 0.f;
        v[i] = (i >= 512 && i % 256 == 3) ? 1.f : 0.f;
    }
    s.attend(kv, 0, 2, k, v, q, gate, out, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int t = 0; t < 2; ++t) {
        double z = (prefix - 2) + exp(15.) + exp(16.) + exp(17.) + (t ? exp(18.) : 0.);
        for (int h = 0; h < 16; ++h) for (int d = 0; d < 256; ++d) {
            float got = __bfloat162float(out[(16 * t + h) * 256 + d]);
            double want = d < 3 + t ? 0.5 * exp(15. + d) / z : 0.;
            check(fabs(got - want) <= 0.004 * want, "causal softmax vs closed form");
        }
    }
    check(s.tiles == s.pages(prefix) / s.tile_pages + 1, "tile count");
    // Test 64-bit device positions using just two pages. This is a sparse
    // boundary test, not a trillion-key dense attention pass.
    memset(s.host, 0, s.bytes);
    marker(s.host, 0, 0, 15);
    s.transfer(1, 0, 1, true);
    memset(s.host, 0, s.bytes);
    marker(s.host, 62, 1, 16);
    marker(s.host, 63, 2, 17);
    s.transfer(1, last, 1, true);
    for (int i = 0; i < 2; ++i) {
        uint64_t page = i ? last : 0;
        s.transfer(1, page, 1, false);
        CUDA_CHECK(cudaMemcpy(kv.d_local_ring, s.host, s.bytes, cudaMemcpyHostToDevice));
        kernel_kv_o1_attn_prefill_gated<true><<<dim3(2, 2), 256>>>(
            q, gate, nullptr, nullptr, nullptr, 1, out, s.limit - 2, 0, 0,
            kv.d_local_ring, page * KV_O1_PAGE_TOKENS,
            reinterpret_cast<KvO1Partial*>(kv.d_lru_pages), i == 1);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int t = 0; t < 2; ++t) {
        double z = 125. + exp(15.) + exp(16.) + (t ? exp(17.) : 0.);
        for (int h = 0; h < 16; ++h) for (int d = 0; d < 3; ++d) {
            double want = d < 2 + t ? 0.5 * exp(15. + d) / z : 0.;
            float got = __bfloat162float(out[(16 * t + h) * 256 + d]);
            check(fabs(got - want) <= 0.004 * want, "64-bit causal mask");
        }
    }
    printf("PASS sparse CUDA boundary: 128 keys, last query at 2^40 - 1\n");
    CUDA_CHECK(cudaFree(q));
    CUDA_CHECK(cudaFree(k));
    CUDA_CHECK(cudaFree(v));
    CUDA_CHECK(cudaFree(gate));
    CUDA_CHECK(cudaFree(out));
    s.finish();
    printf("PASS synthetic layer: %llu keys, %llu tiles, 2 causal queries, 16 heads\n",
           (unsigned long long)(prefix + 2), (unsigned long long)s.tiles);
    return 0;
}
