// qwen4_fast_iq: Multi-Arch C++17 + CUDA Engine for Qwen4-35B-A3B GSQ-RCO / GGUF
// Targets Ampere (sm_86 RTX 3090 24GB), Ada (sm_89 RTX 4070 12GB / 4090 24GB), and Blackwell (sm_120 RTX 5090 32GB).
//
// Build (multi-arch fatbin):
//   nvcc -O3 -std=c++17 --use_fast_math \
//     -gencode arch=compute_86,code=sm_86 \
//     -gencode arch=compute_89,code=sm_89 \
//     -gencode arch=compute_120,code=sm_120 \
//     csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <fcntl.h>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <deque>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>

#include "model_format_iq.hpp"
#include "prefill_iq.hpp"
#include "kernels_iq_sm86.cuh"
#include "serve_request.hpp"
#include "draft_bridge.hpp"
#include "sampler_iq.hpp"

using namespace q4iq;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "CUBLAS ERROR %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1); \
    } \
} while(0)

static inline size_t align256(size_t x) { return (x + 255ULL) & ~255ULL; }

static inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// .q4iq Flat Binary Reader (streaming / partial load so experts split cleanly!)
// ============================================================================
constexpr size_t WEIGHT_READ_CHUNK = 64ULL << 20;

// File-backed pages duplicate the pinned PLE table and the weights just sent
// to the GPU. Advise Linux it can drop these pages as we advance through them.
static void read_weight_range(FILE* fp, const std::string& path, uint64_t offset,
                              void* dst, size_t size) {
    if (!fp || fseeko(fp, (off_t)offset, SEEK_SET) != 0) {
        fprintf(stderr, "Cannot seek in %s\n", path.c_str());
        std::exit(1);
    }
    auto* bytes = static_cast<uint8_t*>(dst);
    for (size_t done = 0; done < size; ) {
        const size_t chunk = std::min(size - done, WEIGHT_READ_CHUNK);
        const size_t got = fread(bytes + done, 1, chunk, fp);
        if (got == 0) { fprintf(stderr, "Short read in %s\n", path.c_str()); std::exit(1); }
#ifdef __linux__
        if (got >= (1U << 20)) {
            (void)posix_fadvise(fileno(fp), (off_t)(offset + done), (off_t)got, POSIX_FADV_DONTNEED);
        }
#endif
        done += got;
    }
}

struct Q4IQFile {
    std::string path;
    FILE* fp = nullptr;
    Q4IQHeader hdr{};
    std::unordered_map<std::string, Q4IQTensorEntry> map;

    void open(const std::string& p) {
        path = p;
        fp = fopen(p.c_str(), "rb");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", p.c_str()); std::exit(1); }
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != Q4IQ_MAGIC) {
            fprintf(stderr, "Invalid .q4iq header in %s\n", p.c_str()); std::exit(1);
        }
        std::vector<Q4IQTensorEntry> ents(hdr.n_tensors);
        if (fread(ents.data(), sizeof(Q4IQTensorEntry), hdr.n_tensors, fp) != hdr.n_tensors) {
            fprintf(stderr, "Truncated .q4iq table in %s\n", p.c_str()); std::exit(1);
        }
        for (const auto& e : ents) map[std::string(e.name)] = e;
    }

    const Q4IQTensorEntry& entry(const std::string& name) const {
        auto it = map.find(name);
        if (it == map.end()) {
            fprintf(stderr, "Missing tensor '%s' in %s\n", name.c_str(), path.c_str());
            std::exit(1);
        }
        return it->second;
    }

    bool has(const std::string& name) const { return map.find(name) != map.end(); }

    void read_slice(uint64_t file_off, void* dst, size_t nbytes) {
        read_weight_range(fp, path, file_off, dst, nbytes);
    }

    void read_tensor_host(const std::string& name, void* dst) {
        const auto& e = entry(name);
        read_slice(e.offset, dst, e.nbytes);
    }

    void close() { if (fp) { fclose(fp); fp = nullptr; } }
};

// Lightweight tensor descriptor (device or zero-copy UVA pointer + GGML type + shape)
struct GMat {
    const uint8_t* ptr = nullptr;
    uint32_t gtype     = 0;
    int N              = 0;
    int K              = 0;
    size_t row_bytes   = 0;
    size_t nbytes      = 0;
    bool is_s8tc       = false;

    GMat slice_rows(int row0, int new_N) const {
        GMat m = *this;
        m.N = new_N;
        if (is_s8tc) {
            size_t tb = s8tc_tile_bytes_rt(gtype);
            m.ptr += (size_t)(row0 >> 4) * (size_t)(K >> 5) * tb;
            m.nbytes = (size_t)((new_N + 15) >> 4) * (size_t)(K >> 5) * tb;
        } else {
            m.ptr += (size_t)row0 * row_bytes;
            m.nbytes = (size_t)new_N * row_bytes;
        }
        return m;
    }
};

struct LayerWeightsIQ {
    // Hyper-connections
    const float *ahc_norm = nullptr, *mhc_norm = nullptr;
    GMat ahc_down_inj, ahc_up, mhc_down_inj, mhc_up;

    // GDN (l % 4 != 3)
    GMat gdn_qkvz, gdn_ba, gdn_out;
    const float *gdn_conv = nullptr, *gdn_neg_A = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

    // QSA (l % 4 == 3)
    GMat attn_q, attn_k, attn_v, attn_o, attn_idx_qk;
    const float *attn_q_norm = nullptr, *attn_k_norm = nullptr, *attn_idx_qn = nullptr, *attn_idx_kn = nullptr;

    // MoE Router + Shared Expert
    GMat moe_router, moe_sh_g, moe_sh_u, moe_sh_d;
    const float* moe_sh_gate = nullptr;

    // MoE Routed Experts (256 unified VRAM-or-UVA pointers!)
    uint32_t gu_type = 0, dn_type = 0;
    size_t gu_row_bytes = 0, dn_row_bytes = 0, up_off = 0, dn_off = 0, blob_bytes = 0;
    const uint8_t** d_exp_ptrs = nullptr; // device array [256] of VRAM/UVA pointers!
};

struct DFlashLayerIQ {
    const __nv_bfloat16 *in_norm, *post_norm, *q_norm, *k_norm;
    const __nv_bfloat16 *aconv_base, *aconv_proj, *mconv_base, *mconv_proj;
    GMat qkv, o, gu, dn;
};

// Parse GGUF header of ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf to locate raw IQ4_NL tensor offset!
static uint64_t find_gguf_first_tensor_offset(const std::string& path, uint64_t& out_nbytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "Cannot open PLE GGUF %s\n", path.c_str()); std::exit(1); }
    auto rd_u32 = [&]() { uint32_t v=0; if (fread(&v,4,1,f)!=1) exit(1); return v; };
    auto rd_u64 = [&]() { uint64_t v=0; if (fread(&v,8,1,f)!=1) exit(1); return v; };
    auto skip_str = [&]() { uint64_t l = rd_u64(); fseeko(f, (off_t)l, SEEK_CUR); };
    std::function<void(uint32_t)> skip_val = [&](uint32_t vt) {
        if (vt==0||vt==1||vt==7) fseeko(f, 1, SEEK_CUR);
        else if (vt==2||vt==3)   fseeko(f, 2, SEEK_CUR);
        else if (vt==4||vt==5||vt==6) fseeko(f, 4, SEEK_CUR);
        else if (vt==10||vt==11||vt==12) fseeko(f, 8, SEEK_CUR);
        else if (vt==8) skip_str();
        else if (vt==9) {
            uint32_t et = rd_u32(); uint64_t n = rd_u64();
            for (uint64_t i=0; i<n; ++i) skip_val(et);
        }
    };
    char magic[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "Not a valid GGUF: %s\n", path.c_str()); std::exit(1);
    }
    rd_u32(); // ver
    uint64_t nt = rd_u64(), nkv = rd_u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = rd_u64();
        std::string k(kl, '\0');
        if (fread(&k[0], 1, kl, f) != kl) exit(1);
        uint32_t vt = rd_u32();
        if (k == "general.alignment" && vt == 4) align = rd_u32();
        else skip_val(vt);
    }
    uint64_t toff = 0, numel = 1;
    uint32_t tt = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        skip_str();
        uint32_t nd = rd_u32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd_u64();
        uint32_t t = rd_u32();
        uint64_t o = rd_u64();
        if (i == 0) { toff = o; numel = ne; tt = t; }
    }
    uint64_t cur = (uint64_t)ftello(f);
    uint64_t data_start = (cur + align - 1) & ~(align - 1);
    fclose(f);
    out_nbytes = (numel / ggml_blck_size(tt)) * ggml_type_size(tt);
    return data_start + toff;
}

// ============================================================================
// Main Multi-Arch Qwen4 IQ Engine
// ============================================================================
struct Qwen4IQEngine {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_h = nullptr;
    void* d_cublas_ws = nullptr;
    int max_seq = 65536;
    int max_groups = 16384;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4
    int pf_chunk = 256; // Numerical and prefix checkpoint boundary
    PrefillGemmPlan gemm_plan;
    int pf_batch = 256; // Physical capacity, in whole logical chunks
    int max_verify_T = 8;
    int idx_batch = 64;
    bool use_s8tc_packed = false;
    bool disable_wy = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    bool ple_use_mmap = false;
    int prefix_cache_min_tokens = 4096;
    std::string ban_mask_path;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (272.8 MiB)
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on 12GB 4070)
    uint8_t* d_exp_uva_dev  = nullptr;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM) or on-demand mmap staging
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
    void* ple_mmap_base     = nullptr;
    size_t ple_mmap_size    = 0;
    const block_iq4_nl* h_ple_mmap_tbl = nullptr;
    block_iq4_nl* h_ple_stage = nullptr;
    block_iq4_nl* d_ple_stage = nullptr;
    cudaEvent_t ple_stage_ev = nullptr;
    int ple_stage_cap       = 0;
    int64_t h_ple_mult[3]{};
    int64_t h_ple_offs[16]{};
    int64_t h_ple_vsz[16]{};
    int64_t h_ple_prev[2]{PLE_EOS_ID, PLE_EOS_ID};

    // Native CJK / token ban bitmask (31 KiB in L1/L2) + dynamic request toggle
    std::vector<uint16_t> h_ban_mask;
    uint16_t* d_ban_mask    = nullptr;
    int*      d_ban_active  = nullptr;

    // Exact B=1 full-vocab logits buffer for native sampling (allocated lazily)
    float* d_logits_1row    = nullptr;
    float* h_logits_1row    = nullptr;

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    float* d_gdn_preconv[30]{};           // [8, 8192]
    float** d_gdn_conv_ptrs = nullptr;
    float** d_gdn_preconv_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [max_verify_T, 64]
    __nv_bfloat16* d_gdn_qkvz_save[30]{}; // [max_verify_T, 12288] post-conv for exact rollback replay

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // [8, 128]

    // DFlash2 KV Cache (circular window 2048)
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};

    // Scratch and activations sized for the current prefill chunk.
    int64_t* d_tok_ids    = nullptr; // [pf_batch]
    int64_t* d_out_ids    = nullptr; // [8]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float2* d_rope = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_batch, 512]
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    bool telemetry_spec = false;    // optional lossless DFlash2 + MoE verify telemetry
    int* d_verify_n_act = nullptr;  // optional [NUM_LAYERS] unique active experts per verified block
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;

    // CUDA Graphs (0 CPU launch overhead for T=1/8/16/32/64, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_t256_dense       = nullptr;
    cudaGraphExec_t graph_t256_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    bool graphs_captured = false;

    int cur_pos = 0;
    // Prefix KV, scales and complete
    // four-token QSA groups stay in place, later positions can be overwritten.
    struct StateRange { void* live; size_t bytes; };
    std::vector<StateRange> prefix_ranges;
    uint8_t* d_prefix = nullptr;
    uint8_t* d_history = nullptr;
    PrefixHistory history;
    size_t checkpoint_bytes = 0;
    int checkpoint_slots = 1;
    int first_saved = 0;
    std::vector<int64_t> prefix_ids;
    __nv_bfloat16* d_prefix_taps = nullptr;
    int cached_tokens = 0;
    // Paired benchmarks only. Compare the last hidden row of each prefill chunk.
    std::vector<uint16_t>* prefill_trace = nullptr;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;

    // ========================================================================
    // Universal Matrix Multiply Dispatcher (Wave 4.5: s8tc_packed + BF16-TC + cuBLAS BF16-TC!)
    // ========================================================================
    void fp16_gemm(const half* w, const half* x, half* y, int n, int k, int rows, int step) {
        const half one = __float2half(1.0f), zero = __float2half(0.0f);
        for (int row = 0; row < rows; row += step) {
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, n, std::min(step, rows - row), k,
                &one, w, CUDA_R_16F, k, x + size_t(row) * k, CUDA_R_16F, k,
                &zero, y + size_t(row) * n, CUDA_R_16F, n,
                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }

    void probe_prefill_gemms() {
        if (pf_batch <= pf_chunk || pf_chunk != 1024 || !d_pf_A_f16) return;
        // The MoE buffer is unused during warm-up. It holds both results.
        constexpr int max_n = 12288, max_k = 4096;
        static_assert(2 * max_n * sizeof(half) <= TOP_K * HIDDEN_SIZE * sizeof(float));
        static_assert(projection_count * 3 <= NUM_EXPERTS);
        auto* w = reinterpret_cast<half*>(d_pf_W_bf16);
        auto* a = reinterpret_cast<half*>(d_moe_part8);
        auto* b = a + size_t(pf_batch) * max_n;
        int failed[projection_count][3] = {};
        CUDA_CHECK(cudaMemsetAsync(d_exp_cnt, 0, sizeof(failed), stream));
        k_gemm_probe_input<<<max_n * 2048 / 256, 256, 0, stream>>>(w, max_n * 2048, 39);
        k_gemm_probe_input<<<pf_batch * max_k / 256, 256, 0, stream>>>(d_pf_A_f16, pf_batch * max_k, 761);
        int tested = 0;
        for (int i = 0; i < projection_count; ++i) {
            const auto& p = fp16_projections[i];
            const int limit = std::min(pf_batch, p.max_rows);
            fp16_gemm(w, d_pf_A_f16, a, p.output, p.input, limit, pf_chunk);
            for (int rows = 2048; rows <= limit; rows += 2048) {
                fp16_gemm(w, d_pf_A_f16, b, p.output, p.input, rows, rows);
                const int count = rows * p.output;
                k_gemm_probe_compare<<<count / 256, 256, 0, stream>>>(
                    a, b, count, d_exp_cnt + 3 * i + rows / 2048 - 1);
                ++tested;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(failed, d_exp_cnt, sizeof(failed), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int accepted = 0;
        for (int i = 0; i < projection_count; ++i) {
            const int limit = std::min(pf_batch, fp16_projections[i].max_rows);
            for (int j = 0; j < limit / 2048; ++j) {
                if (failed[i][j]) continue;
                gemm_plan.enabled[i] |= 1u << j;
                ++accepted;
            }
        }
        printf("FP16 prefill GEMMs: %d/%d widths matched %d-row reference\n", accepted, tested, pf_chunk);
    }

    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        bool keep_half = false, bool half_ready = false
    ) {
        bool use_exact = exact_verify || (B <= EXACT_PREFILL_MAX);
        if (W.gtype == GGML_TYPE_BF16 && use_exact) {
            if (W.N <= 128 && (W.K & 7) == 0) {
                // High-occupancy 1-row/block BF16 MMV for small-N (gdn.ba [64, 2048] -> 64 blocks = 78% SM!)
                if (B == 1) {
                    if (out_f32) k_bf16_mmv_1row_256<1, true> <<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                    else         k_bf16_mmv_1row_256<1, false><<<dim3(W.N, 1), 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                } else {
                    dim3 g(W.N, (B + 7) / 8);
                    if (out_f32) k_bf16_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                    else         k_bf16_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                }
                return;
            } else if ((W.K & 15) == 0) {
                // Native BF16 Tensor Core GEMV (100% 0-diff across B=1..128!)
                dim3 g((W.N + 15) / 16, (B + 7) / 8);
                if (out_f32) k_bf16_tc_16r_sk4<true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_tc_16r_sk4<false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            } else if (B == 1) {
                dim3 g((W.N + 3) / 4, 1);
                if (out_f32) k_bf16_mmv_batched<1, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_bf16_mmv_batched<1, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g((W.N + 3) / 4, (B + 7) / 8);
                if (out_f32) k_bf16_mmv_batched<8, true> <<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_bf16_mmv_batched<8, false><<<g, 128, 0, stream>>>((const __nv_bfloat16*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        } else if (W.gtype == GGML_TYPE_F32 && use_exact) {
            if (B == 1) {
                dim3 g(W.N, 1);
                if (out_f32) k_f32_mmv_1row_256<1, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                else         k_f32_mmv_1row_256<1, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, 1);
                return;
            } else {
                dim3 g(W.N, (B + 7) / 8);
                if (out_f32) k_f32_mmv_1row_256<8, true> <<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                else         k_f32_mmv_1row_256<8, false><<<g, 256, 0, stream>>>((const float*)W.ptr, X_bf16, Y, W.N, W.K, B);
                return;
            }
        }

        // Wave 4.7: Coalesced 16x32 Tile-Major INT8-TC (guaranteed 0-diff across B=1, 8, 16, 32, 64, 128!)
        if (W.is_s8tc && X_q8 != nullptr && use_exact) {
            int n_tiles = (W.N + 15) >> 4;
            auto launch_packed = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_S8P(GT) do { \
                    if (W.K == 256) { \
                        int g = (n_tiles + 3) / 4; \
                        if (out_f32) k_s8tc_packed_64r<GT, BT, true>     <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_64r<GT, BT, false>    <<<dim3(g, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_s8tc_packed_16r_sk8<GT, BT, true> <<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk8<GT, BT, false><<<dim3(n_tiles, gy), 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } else if (B == 8 && !out_f32 && (W.N % 16) == 0 && (W.K % 512) == 0) { \
                        k_s8tc_verify8<GT><<<n_tiles, 128, 0, stream>>>(W.ptr, X_q8, static_cast<__nv_bfloat16*>(Y), W.N, W.K); \
                    } else { \
                        if (out_f32) k_s8tc_packed_16r_sk4<GT, BT, true> <<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                        else         k_s8tc_packed_16r_sk4<GT, BT, false><<<dim3(n_tiles, gy), 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, B); \
                    } \
                } while (0)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_S8P);
                #undef CALL_S8P
            };
            if      (B <= 8)  launch_packed(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_packed(std::integral_constant<int, 2>{});
            else              launch_packed(std::integral_constant<int, 4>{});
            return;
        }

        if (!W.is_s8tc && B <= 8 && W.gtype != GGML_TYPE_BF16 && W.gtype != GGML_TYPE_F32) {
            if (allow_s8tc_drafter && B >= 2 && W.gtype == GGML_TYPE_Q4_0 && W.N >= 512 && W.K >= 512) {
                int g = (W.N + 15) / 16;
                if (out_f32) k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                else         k_ggml_mmq_s8tc_b8_16r_sk4<GGML_TYPE_Q4_0, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B);
                return;
            }
            if (B >= 2 && W.K == 2048 && W.N >= 512) {
                #define CALL_MMVQ_SX(GT) do { \
                    int g = (W.N + 15) / 16; \
                    if (out_f32) k_ggml_mmvq_32_k2048_sx<GT, 8, 4, true> <<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                    else         k_ggml_mmvq_32_k2048_sx<GT, 8, 4, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.row_bytes, B); \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ_SX);
                #undef CALL_MMVQ_SX
                return;
            }
            auto launch_mmvq = [&](auto b_tag) {
                constexpr int BT = decltype(b_tag)::value;
                #define CALL_MMVQ(GT) do { \
                    if (W.K == 256) { \
                        int g = (W.N + 15) / 16; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 8, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 8, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.K == 512) { \
                        int g = (W.N + 7) / 8; \
                        if (out_f32) k_ggml_mmvq_subwarp<GT, BT, 16, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_subwarp<GT, BT, 16, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else if (W.N <= 512 && W.K >= 4096) { \
                        if (out_f32) k_ggml_mmvq_1row_256<GT, BT, true><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_1row_256<GT, BT, false><<<W.N, 256, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } else { \
                        int g = (W.N + 3) / 4; \
                        if (out_f32) k_ggml_mmvq_32<GT, BT, true><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                        else         k_ggml_mmvq_32<GT, BT, false><<<g, 128, 0, stream>>>(W.ptr, X_q8, Y, W.N, W.K, W.row_bytes, B); \
                    } \
                } while (0)
                DISPATCH_GGML_TYPE(W.gtype, CALL_MMVQ);
                #undef CALL_MMVQ
            };
            if (B == 1) launch_mmvq(std::integral_constant<int, 1>{});
            else        launch_mmvq(std::integral_constant<int, 8>{});
            return;
        }

        // Wave 4.6 Prefill (B > 64, or unpacked > 8):
        //   - out_f32==false & s8tc & K<=4096 -> 114-TFLOPS FP16-TC (CUBLAS_COMPUTE_16F, 1.8x faster on RTX 3090!)
        //   - out_f32==true (hc_down_inj, router, gdn.ba) or K>4096 -> exact FP32-accum BF16-TC (CUBLAS_COMPUTE_32F)!
        if (!out_f32 && W.is_s8tc && W.K <= 4096 && d_pf_A_f16 != nullptr) {
            size_t n_a = (size_t)B * W.K;
            if (!half_ready) k_bf16_to_half<<<(n_a + 1023) / 1024, 256, 0, stream>>>(X_bf16, d_pf_A_f16, n_a);
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ_S8H(GT) k_dequant_s8tc_to_half<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8H);
            #undef CALL_DQ_S8H
            const int step = gemm_plan.step(pf_chunk, B, W.N, W.K);
            fp16_gemm(W_h, d_pf_A_f16, static_cast<half*>(Y), W.N, W.K, B, step);
            if (keep_half) return;
            size_t n_y = (size_t)B * W.N;
            k_half_to_bf16_inplace<<<(n_y + 1023) / 1024, 256, 0, stream>>>(Y, n_y);
            return;
        }

        const __nv_bfloat16* W_bf = nullptr;
        int N_eff = W.N;
        if (W.gtype == GGML_TYPE_BF16) {
            W_bf = reinterpret_cast<const __nv_bfloat16*>(W.ptr);
        } else if (W.gtype == GGML_TYPE_F32) {
            size_t nw = (size_t)W.N * W.K;
            k_f32_to_bf16<<<(nw + 1023) / 1024, 256, 0, stream>>>(reinterpret_cast<const float*>(W.ptr), d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        } else if (W.is_s8tc) {
            // Pad hc_down_inj N=260 -> 264 (multiple of 8) so cuBLAS hits BF16 Tensor Cores (3x faster!)
            if (W.N == 260 && out_f32) N_eff = 264;
            int n_tiles = (W.N + 15) >> 4;
            int total_w = n_tiles * (W.K >> 5);
            #define CALL_DQ_S8BF(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(W.ptr, d_pf_W_bf16, W.N, W.K, N_eff)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_DQ_S8BF);
            #undef CALL_DQ_S8BF
            W_bf = d_pf_W_bf16;
        } else {
            int total_sb = W.N * (W.K >> 8);
            int dq_g = (total_sb + 3) / 4;
            half* W_h = reinterpret_cast<half*>(d_pf_W_bf16);
            #define CALL_DQ(GT) k_dequant_mat_to_half<GT><<<dq_g, 128, 0, stream>>>(W.ptr, W_h, W.N, W.K, W.row_bytes)
            DISPATCH_GGML_TYPE(W.gtype, CALL_DQ);
            #undef CALL_DQ
            size_t nw = (size_t)W.N * W.K;
            k_half_to_bf16_inplace<<<(nw + 1023) / 1024, 256, 0, stream>>>(d_pf_W_bf16, nw);
            W_bf = d_pf_W_bf16;
        }

        float alpha = 1.0f, beta = 0.0f;
        const size_t pitch = N_eff * (out_f32 ? sizeof(float) : sizeof(__nv_bfloat16));
        for (int row = 0; row < B; row += pf_chunk) {
            CUBLAS_CHECK(cublasGemmEx(
                cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                N_eff, std::min(pf_chunk, B - row), W.K,
                &alpha, W_bf, CUDA_R_16BF, W.K,
                X_bf16 + size_t(row) * W.K, CUDA_R_16BF, W.K,
                &beta, static_cast<char*>(Y) + row * pitch, out_f32 ? CUDA_R_32F : CUDA_R_16BF, N_eff,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        }
    }

    // ========================================================================
    // Init: Load Dense + Auto-Budget KV + Hot/Cold Expert Placement!
    // ========================================================================
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    ) {
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUBLAS_CHECK(cublasCreate(&cublas_h));
        CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
        CUDA_CHECK(cudaMalloc(&d_cublas_ws, 4ULL << 20));
        CUBLAS_CHECK(cublasSetWorkspace(cublas_h, d_cublas_ws, 4ULL << 20));
        cvec_scale_mult = cvec_scale;

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        double total_gib = (double)total_b / (1024.0 * 1024.0 * 1024.0);
        printf("GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_gib);

        Q4IQFile mf;
        mf.open(model_path);

        // Decide VRAM tier: 24GB+ gets full s8tc_packed + T=64 hybrid + pf_chunk=1024 + Q4_0 DF2 LM-head;
        // 16GB gets s8tc_packed + T=16 + pf_chunk=512; 12GB keeps exact 11.63 GiB footprint!
        size_t eff_total_b = (force_vram_mb > 0) ? ((size_t)force_vram_mb << 20) : total_b;
        bool embed_in_uva = (eff_total_b < (20ULL << 30));
        use_s8tc_packed   = (eff_total_b >= (14ULL << 30));
        if (eff_total_b >= (20ULL << 30))      max_verify_T = (req_max_seq <= 262144) ? 128 : 64;
        else if (eff_total_b >= (14ULL << 30)) max_verify_T = 16;
        else                                   max_verify_T = 8;
        if (eff_total_b >= (20ULL << 30))      pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);
        else if (eff_total_b >= (14ULL << 30)) pf_chunk = 512;
        else                                   pf_chunk = 256;
        bool make_df_lm_q4 = (!dflash_path.empty() && eff_total_b >= (18ULL << 30));

        // 1. Partition dense tensors: raw vs coalesced 16x32 s8tc_packed!
        size_t dense_slab_bytes = 0, s8tc_slab_bytes = 0, max_pack_raw = 0;
        std::vector<std::string> dense_names, pack_names;
        for (const auto& kv : mf.map) {
            const std::string& name = kv.first;
            if (name.find(".moe.blobs") != std::string::npos) continue;
            if (name.find(".moe.meta")  != std::string::npos) continue;
            if (embed_in_uva && name == "embed_tokens") continue;
            const auto& e = kv.second;
            bool can_pack = use_s8tc_packed && gtype_supports_s8tc(e.ggml_type)
                         && e.ndim == 2 && (e.shape[1] % 32 == 0) && e.shape[0] >= 16;
            if (can_pack) {
                pack_names.push_back(name);
                size_t tb = s8tc_tile_bytes_rt(e.ggml_type);
                size_t pb = (size_t)((e.shape[0] + 15) >> 4) * (size_t)(e.shape[1] >> 5) * tb;
                s8tc_slab_bytes += align256(pb);
                if (e.nbytes > max_pack_raw) max_pack_raw = e.nbytes;
            } else {
                dense_names.push_back(name);
                dense_slab_bytes += align256(e.nbytes);
            }
        }
        std::sort(dense_names.begin(), dense_names.end());
        std::sort(pack_names.begin(), pack_names.end());

        double t0 = now_sec();
        CUDA_CHECK(cudaMalloc(&d_dense_slab, dense_slab_bytes));
        if (s8tc_slab_bytes > 0) CUDA_CHECK(cudaMalloc(&d_dense_s8tc, s8tc_slab_bytes));
        std::unordered_map<std::string, uint8_t*> dev_ptrs;
        std::unordered_map<std::string, bool> is_packed;
        {
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : dense_names) {
                const auto& e = mf.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                mf.read_tensor_host(name, hbuf.data());
                CUDA_CHECK(cudaMemcpy(d_dense_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                dev_ptrs[name] = d_dense_slab + cur;
                is_packed[name] = false;
                cur += align256(e.nbytes);
            }
            if (!pack_names.empty()) {
                uint8_t* d_tmp = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tmp, max_pack_raw));
                size_t pcur = 0;
                for (const auto& name : pack_names) {
                    const auto& e = mf.entry(name);
                    if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                    mf.read_tensor_host(name, hbuf.data());
                    CUDA_CHECK(cudaMemcpy(d_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = ((N + 15) >> 4) * (K >> 5);
                    #define CALL_RP(GT) k_repack_to_s8tc<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, d_dense_s8tc + pcur, N, K, rb)
                    DISPATCH_S8TC_TYPE(e.ggml_type, CALL_RP);
                    #undef CALL_RP
                    if (make_df_lm_q4 && name == "lm_head") {
                        size_t q4_bytes = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * sizeof(s8tc_tile_q4_0);
                        CUDA_CHECK(cudaMalloc(&d_df_lm_q4, q4_bytes));
                        #define CALL_Q4LM(GT) k_repack_lmhead_to_df_q4_0<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(d_tmp, reinterpret_cast<s8tc_tile_q4_0*>(d_df_lm_q4), N, K, rb)
                        DISPATCH_S8TC_TYPE(e.ggml_type, CALL_Q4LM);
                        #undef CALL_Q4LM
                    }
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    dev_ptrs[name] = d_dense_s8tc + pcur;
                    is_packed[name] = true;
                    size_t pb = (size_t)((N + 15) >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type);
                    pcur += align256(pb);
                }
                CUDA_CHECK(cudaFree(d_tmp));
            }
        }
        if (embed_in_uva) {
            const auto& e = mf.entry("embed_tokens");
            CUDA_CHECK(cudaHostAlloc(&h_embed_uva, e.nbytes, cudaHostAllocMapped));
            mf.read_tensor_host("embed_tokens", h_embed_uva);
            void* dev_p = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_embed_uva, 0));
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_p);
            printf("  embed_tokens (%.2f GiB) -> zero-copy UVA pinned RAM (saves VRAM!)\n", e.nbytes / 1073741824.0);
        } else {
            d_embed = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs["embed_tokens"]);
        }

        auto get_mat = [&](const std::string& name) -> GMat {
            const auto& e = mf.entry(name);
            GMat m;
            m.ptr = dev_ptrs.at(name);
            m.gtype = e.ggml_type;
            m.N = (int)e.shape[0];
            m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
            m.nbytes = e.nbytes;
            m.row_bytes = (m.N > 0) ? (e.nbytes / (size_t)m.N) : 0;
            m.is_s8tc = is_packed[name];
            return m;
        };
        auto get_f32 = [&](const std::string& name) -> const float* {
            return reinterpret_cast<const float*>(dev_ptrs.at(name));
        };

        w_lm_head     = get_mat("lm_head");
        w_out_hc_norm = get_f32("output_hc.norm");
        w_out_hc_down = get_mat("output_hc.down");
        w_out_hc_up   = get_mat("output_hc.up");
        d_ple_mult    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.multipliers"));
        d_ple_offs    = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.offsets"));
        d_ple_vsz     = reinterpret_cast<const int64_t*>(dev_ptrs.at("ple.vocab_sizes"));
        CUDA_CHECK(cudaMemcpy(h_ple_mult, d_ple_mult, sizeof(h_ple_mult), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ple_offs, d_ple_offs, sizeof(h_ple_offs), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ple_vsz,  d_ple_vsz,  sizeof(h_ple_vsz),  cudaMemcpyDeviceToHost));
        w_ple_key     = get_mat("ple.key_proj");
        w_ple_val     = get_mat("ple.value_proj");
        w_ple_nk      = get_f32("ple.norm_key");
        w_ple_nq      = get_f32("ple.norm_query");
        w_ple_nc      = get_f32("ple.norm_conv");
        w_ple_conv    = reinterpret_cast<const __nv_bfloat16*>(dev_ptrs.at("ple.conv1d"));

        size_t total_exp_bytes = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            auto& lw = layers[l];
            std::string lp = "L" + std::to_string(l) + ".";
            lw.ahc_norm     = get_f32(lp + "ahc.norm");
            lw.ahc_down_inj = get_mat(lp + "ahc.down_inj");
            lw.ahc_up       = get_mat(lp + "ahc.up");
            lw.mhc_norm     = get_f32(lp + "mhc.norm");
            lw.mhc_down_inj = get_mat(lp + "mhc.down_inj");
            lw.mhc_up       = get_mat(lp + "mhc.up");
            if (l % 4 != 3) {
                lw.gdn_qkvz    = get_mat(lp + "gdn.qkvz");
                lw.gdn_ba      = get_mat(lp + "gdn.ba");
                lw.gdn_conv    = get_f32(lp + "gdn.conv");
                lw.gdn_neg_A   = get_f32(lp + "gdn.neg_A");
                lw.gdn_dt_bias = get_f32(lp + "gdn.dt_bias");
                lw.gdn_norm    = get_f32(lp + "gdn.norm");
                lw.gdn_out     = get_mat(lp + "gdn.out");
            } else {
                lw.attn_q      = get_mat(lp + "attn.q");
                lw.attn_k      = get_mat(lp + "attn.k");
                lw.attn_v      = get_mat(lp + "attn.v");
                lw.attn_q_norm = get_f32(lp + "attn.q_norm");
                lw.attn_k_norm = get_f32(lp + "attn.k_norm");
                lw.attn_o      = get_mat(lp + "attn.o");
                lw.attn_idx_qk = get_mat(lp + "attn.idx_qk");
                lw.attn_idx_qn = get_f32(lp + "attn.idx_qn");
                lw.attn_idx_kn = get_f32(lp + "attn.idx_kn");
            }
            lw.moe_router  = get_mat(lp + "moe.router");
            lw.moe_sh_gate = get_f32(lp + "moe.sh_gate");
            lw.moe_sh_g    = get_mat(lp + "moe.sh_g");
            lw.moe_sh_u    = get_mat(lp + "moe.sh_u");
            lw.moe_sh_d    = get_mat(lp + "moe.sh_d");

            int64_t meta[7];
            mf.read_tensor_host(lp + "moe.meta", meta);
            lw.gu_type      = (uint32_t)meta[0];
            lw.dn_type      = (uint32_t)meta[1];
            lw.gu_row_bytes = (size_t)meta[2];
            lw.dn_row_bytes = (size_t)meta[3];
            lw.up_off       = (size_t)meta[4];
            lw.dn_off       = (size_t)meta[5];
            lw.blob_bytes   = (size_t)meta[6];
            total_exp_bytes += lw.blob_bytes * NUM_EXPERTS;
        }
        printf("Loaded dense weights (%.2f GiB raw + %.2f GiB s8tc_packed%s) in %.2fs\n",
               dense_slab_bytes / 1073741824.0, s8tc_slab_bytes / 1073741824.0,
               d_df_lm_q4 ? " + 0.27 GiB DF2-Q4 LM" : "", now_sec() - t0);

        // 2. Load DFlash2 (compact Q4_0/Q8_0 ~165 MiB VRAM, repacked IN-PLACE to s8tc_packed + 0-VRAM UVA codebooks!)
        if (!dflash_path.empty()) {
            Q4IQFile df;
            df.open(dflash_path);
            size_t df_gpu_bytes = 0, df_max_raw = 0;
            std::vector<std::string> df_gpu_names;
            for (const auto& kv : df.map) {
                if (kv.first == "sel.pred_cb" || kv.first == "sel.succ_cb") continue;
                df_gpu_names.push_back(kv.first);
                const auto& e = kv.second;
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                size_t bsz = can_p ? ((size_t)(e.shape[0] >> 4) * (size_t)(e.shape[1] >> 5) * s8tc_tile_bytes_rt(e.ggml_type)) : e.nbytes;
                df_gpu_bytes += align256(bsz);
                if (can_p && e.nbytes > df_max_raw) df_max_raw = e.nbytes;
            }
            std::sort(df_gpu_names.begin(), df_gpu_names.end());
            CUDA_CHECK(cudaMalloc(&d_df_slab, df_gpu_bytes));
            uint8_t* d_df_tmp = nullptr;
            if (df_max_raw > 0) CUDA_CHECK(cudaMalloc(&d_df_tmp, df_max_raw));
            std::unordered_map<std::string, uint8_t*> df_ptrs;
            std::unordered_map<std::string, bool> df_packed;
            std::vector<uint8_t> hbuf;
            size_t cur = 0;
            for (const auto& name : df_gpu_names) {
                const auto& e = df.entry(name);
                if (hbuf.size() < e.nbytes) hbuf.resize(e.nbytes);
                df.read_tensor_host(name, hbuf.data());
                bool can_p = (e.ggml_type == GGML_TYPE_Q4_0 || e.ggml_type == GGML_TYPE_Q8_0)
                           && e.ndim == 2 && (e.shape[0] % 16 == 0) && (e.shape[1] % 32 == 0);
                if (can_p) {
                    CUDA_CHECK(cudaMemcpy(d_df_tmp, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    int N = (int)e.shape[0], K = (int)e.shape[1];
                    size_t rb = e.nbytes / (size_t)N;
                    int total_w = (N >> 4) * (K >> 5);
                    if (e.ggml_type == GGML_TYPE_Q4_0) k_repack_to_s8tc<GGML_TYPE_Q4_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    else                               k_repack_to_s8tc<GGML_TYPE_Q8_0><<<(total_w + 3) / 4, 128, 0, stream>>>(d_df_tmp, d_df_slab + cur, N, K, rb);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = true;
                    cur += align256((size_t)(N >> 4) * (size_t)(K >> 5) * s8tc_tile_bytes_rt(e.ggml_type));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_df_slab + cur, hbuf.data(), e.nbytes, cudaMemcpyHostToDevice));
                    df_ptrs[name] = d_df_slab + cur;
                    df_packed[name] = false;
                    cur += align256(e.nbytes);
                }
            }
            if (d_df_tmp) CUDA_CHECK(cudaFree(d_df_tmp));
            // pred_cb + succ_cb in zero-copy UVA pinned RAM (0 MiB VRAM!)
            const auto& ep = df.entry("sel.pred_cb");
            const auto& es = df.entry("sel.succ_cb");
            size_t cb_tot = align256(ep.nbytes) + align256(es.nbytes);
            CUDA_CHECK(cudaHostAlloc(&h_df_cb_uva, cb_tot, cudaHostAllocMapped));
            df.read_tensor_host("sel.pred_cb", h_df_cb_uva);
            df.read_tensor_host("sel.succ_cb", h_df_cb_uva + align256(ep.nbytes));
            void* dev_cb = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_cb, h_df_cb_uva, 0));
            d_df_pred_cb = reinterpret_cast<const __nv_bfloat16*>(dev_cb);
            d_df_succ_cb = reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<uint8_t*>(dev_cb) + align256(ep.nbytes));

            auto df_mat = [&](const std::string& name) -> GMat {
                const auto& e = df.entry(name);
                GMat m; m.ptr = df_ptrs.at(name); m.gtype = e.ggml_type;
                m.N = (int)e.shape[0]; m.K = (e.ndim >= 2) ? (int)e.shape[1] : 1;
                m.nbytes = e.nbytes; m.row_bytes = e.nbytes / (size_t)m.N;
                m.is_s8tc = df_packed[name];
                return m;
            };
            df_fc        = df_mat("fc");
            df_hnorm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("hidden_norm"));
            df_norm      = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("norm"));
            df_sel_hproj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at("sel.hproj"));
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                std::string dp = "D" + std::to_string(l) + ".";
                auto& dl = df_layers[l];
                dl.in_norm    = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "in_norm"));
                dl.post_norm  = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "post_norm"));
                dl.q_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "q_norm"));
                dl.k_norm     = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "k_norm"));
                dl.qkv        = df_mat(dp + "qkv");
                dl.o          = df_mat(dp + "o");
                dl.gu         = df_mat(dp + "gu");
                dl.dn         = df_mat(dp + "dn");
                dl.aconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.base"));
                dl.aconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "aconv.proj"));
                dl.mconv_base = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.base"));
                dl.mconv_proj = reinterpret_cast<const __nv_bfloat16*>(df_ptrs.at(dp + "mconv.proj"));
            }
            df.close();
            has_dflash = true;
            printf("Loaded DFlash2 drafter (%.1f MiB VRAM + 0-VRAM UVA codebooks)\n", df_gpu_bytes / 1048576.0);
        }

        // 3. Load optional Control Vector (--cvec)
        if (!cvec_path.empty()) {
            Q4IQFile cf;
            cf.open(cvec_path);
            std::vector<float> dirs(NUM_LAYERS * HIDDEN_SIZE);
            cf.read_tensor_host("cvec.dirs", dirs.data());
            cf.read_tensor_host("cvec.scales", h_cvec_scales);
            CUDA_CHECK(cudaMalloc(&d_cvec_dirs, dirs.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_cvec_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice));
            cf.close();
            has_cvec = true;
            printf("Loaded refusal control vector (%s, scale=%.2f)\n", cvec_path.c_str(), cvec_scale_mult);
        }

        // 4. Load PLE IQ4_NL table (11.52 GB) into zero-copy UVA RAM or on-demand mmap
        {
            double tp = now_sec();
            uint64_t ple_bytes = 0;
            uint64_t ple_off = find_gguf_first_tensor_offset(ple_gguf_path, ple_bytes);
            if (ple_use_mmap) {
#ifdef __linux__
                int pfd = open(ple_gguf_path.c_str(), O_RDONLY);
                if (pfd < 0) { fprintf(stderr, "Cannot open PLE GGUF %s\n", ple_gguf_path.c_str()); std::exit(1); }
                struct stat pst{};
                if (fstat(pfd, &pst) != 0 || static_cast<uint64_t>(pst.st_size) < ple_off + ple_bytes) {
                    close(pfd);
                    fprintf(stderr, "Invalid PLE GGUF size %s\n", ple_gguf_path.c_str());
                    std::exit(1);
                }
                ple_mmap_size = static_cast<size_t>(pst.st_size);
                ple_mmap_base = mmap(nullptr, ple_mmap_size, PROT_READ, MAP_PRIVATE, pfd, 0);
                close(pfd);
                if (ple_mmap_base == MAP_FAILED) {
                    ple_mmap_base = nullptr;
                    fprintf(stderr, "mmap failed for %s\n", ple_gguf_path.c_str());
                    std::exit(1);
                }
                (void)madvise(ple_mmap_base, ple_mmap_size, MADV_RANDOM);
                h_ple_mmap_tbl = reinterpret_cast<const block_iq4_nl*>(
                    static_cast<const uint8_t*>(ple_mmap_base) + ple_off);
                printf("Mapped PLE IQ4_NL table (%.2f GiB mmap MADV_RANDOM) in %.2fs\n",
                       ple_bytes / 1073741824.0, now_sec() - tp);
#else
                fprintf(stderr, "--ple-io mmap is only supported on Linux\n");
                std::exit(1);
#endif
            } else {
                CUDA_CHECK(cudaHostAlloc(&h_ple_uva, ple_bytes, cudaHostAllocMapped));
                FILE* pf = fopen(ple_gguf_path.c_str(), "rb");
                read_weight_range(pf, ple_gguf_path, ple_off, h_ple_uva, ple_bytes);
                fclose(pf);
                void* dev_p = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev_p, h_ple_uva, 0));
                d_ple_tbl = reinterpret_cast<const block_iq4_nl*>(dev_p);
                printf("Loaded PLE IQ4_NL table (%.2f GiB) into zero-copy UVA RAM in %.2fs\n",
                       ple_bytes / 1073741824.0, now_sec() - tp);
            }
        }

        // 4b. Allocate dynamic ban toggle and optional 31 KiB token ban bitmask
        CUDA_CHECK(cudaMalloc(&d_ban_active, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_ban_active, 0, sizeof(int)));
        if (!ban_mask_path.empty()) {
            load_ban_mask(ban_mask_path);
        }

        // 5. Auto-select highest-precision KV mode & allocate states + KV + scratch!
        max_seq = req_max_seq;
        max_groups = (max_seq + 3) / 4;
        if (req_kv_mode >= 0) {
            kv_mode = req_kv_mode;
        } else {
            // Auto: pick BF16 <= 64K if >=20GB, else INT8 if fits with 100% experts (or <=128K on 12GB), else INT4!
            if (eff_total_b >= (20ULL << 30)) {
                if (max_seq <= 65536) kv_mode = 0;
                else if (max_seq <= 524544) kv_mode = 1;
                else kv_mode = 2;
            } else {
                kv_mode = (max_seq <= 131072) ? 1 : 2;
            }
        }
        const bool enable_wy = !disable_wy && eff_total_b >= (14ULL << 30);
        const bool batch_chunks = enable_wy && prop.major == 8 && prop.minor == 6 &&
                                 kv_mode == 1 && pf_chunk == 1024 && force_vram_mb <= 0;
        const size_t res_b = size_t(std::max(0, vram_reserve_mb)) << 20;
        allocate_states_and_scratch(enable_wy, batch_chunks, res_b);
        if (ple_use_mmap) {
            ple_stage_cap = std::max(pf_batch, max_verify_T);
            const size_t stage_bytes = static_cast<size_t>(ple_stage_cap) * 64 * sizeof(block_iq4_nl);
            CUDA_CHECK(cudaHostAlloc(&h_ple_stage, stage_bytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaMalloc(&d_ple_stage, stage_bytes));
            memset(h_ple_stage, 0, stage_bytes);
            CUDA_CHECK(cudaMemset(d_ple_stage, 0, stage_bytes));
            CUDA_CHECK(cudaEventCreateWithFlags(&ple_stage_ev, cudaEventDisableTiming));
        }

        // 6. Auto-Resident Expert Placement (100% VRAM on 3090/4090/16GB/5090; Hot-VRAM + UVA RAM on 12GB 4070!)
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        size_t avail_for_exp = 0;
        if (force_vram_mb > 0) {
            size_t used_now = total_b - free_b;
            size_t cap_b = (size_t)force_vram_mb << 20;
            avail_for_exp = (cap_b > used_now + res_b) ? (cap_b - used_now - res_b) : 0;
        } else {
            avail_for_exp = (free_b > res_b) ? (free_b - res_b) : 0;
        }

        // Build priority order of (layer, expert) from Q4EP measured histogram if present!
        std::vector<std::pair<int, int>> order;
        order.reserve(NUM_LAYERS * NUM_EXPERTS);
        bool loaded_prof = false;
        if (!exp_prof_path.empty()) {
            FILE* ef = fopen(exp_prof_path.c_str(), "rb");
            if (ef) {
                uint32_t magic = 0;
                if (fread(&magic, 4, 1, ef) == 1 && magic == 0x50453451u) { // "Q4EP"
                    std::vector<uint32_t> cnts(NUM_LAYERS * NUM_EXPERTS);
                    if (fread(cnts.data(), 4, cnts.size(), ef) == cnts.size()) {
                        std::vector<std::pair<uint32_t, int>> ranked;
                        ranked.reserve(cnts.size());
                        for (int idx = 0; idx < NUM_LAYERS * NUM_EXPERTS; ++idx) {
                            ranked.push_back({cnts[idx], idx});
                        }
                        std::stable_sort(ranked.begin(), ranked.end(),
                            [](const auto& a, const auto& b){ return a.first > b.first; });
                        for (const auto& r : ranked) order.push_back({r.second / NUM_EXPERTS, r.second % NUM_EXPERTS});
                        loaded_prof = true;
                    }
                }
                fclose(ef);
            }
        }
        if (!loaded_prof) {
            order.clear();
            for (int e = 0; e < NUM_EXPERTS; ++e)
                for (int l = 0; l < NUM_LAYERS; ++l)
                    order.push_back({l, e});
        }

        // Partition experts into VRAM vs UVA RAM
        std::vector<bool> in_vram(NUM_LAYERS * NUM_EXPERTS, false);
        size_t vram_exp_bytes = 0, uva_exp_bytes = 0;
        vram_experts = 0;
        for (const auto& le : order) {
            size_t bsz = align256(layers[le.first].blob_bytes);
            if (vram_exp_bytes + bsz <= avail_for_exp) {
                in_vram[le.first * 256 + le.second] = true;
                vram_exp_bytes += bsz;
                vram_experts++;
            } else {
                uva_exp_bytes += bsz;
            }
        }

        double te = now_sec();
        if (vram_exp_bytes > 0) CUDA_CHECK(cudaMalloc(&d_exp_vram, vram_exp_bytes));
        if (uva_exp_bytes > 0) {
            CUDA_CHECK(cudaHostAlloc(&h_exp_uva, uva_exp_bytes, cudaHostAllocMapped));
            void* dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_exp_uva, 0));
            d_exp_uva_dev = reinterpret_cast<uint8_t*>(dp);
        }

        size_t v_cur = 0, u_cur = 0;
        // Load whole experts in bounded groups instead of staging a full layer.
        std::vector<uint8_t> expert_buf(WEIGHT_READ_CHUNK);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& entry = mf.entry("L" + std::to_string(l) + ".moe.blobs");
            const size_t bsz = layers[l].blob_bytes;
            if (bsz == 0 || bsz > expert_buf.size() || bsz * NUM_EXPERTS > entry.nbytes) {
                fprintf(stderr, "Invalid expert size for layer %d\n", l);
                std::exit(1);
            }
            const size_t bsz_a = align256(bsz);
            const int per_read = int(expert_buf.size() / bsz);
            const uint8_t* h_ptrs[NUM_EXPERTS];
            for (int first = 0; first < NUM_EXPERTS; first += per_read) {
                const int count = std::min(per_read, int(NUM_EXPERTS) - first);
                mf.read_slice(entry.offset + first * bsz, expert_buf.data(), count * bsz);
                for (int i = 0; i < count; ++i) {
                    const int e = first + i;
                    const uint8_t* src = expert_buf.data() + i * bsz;
                    if (in_vram[l * NUM_EXPERTS + e]) {
                        CUDA_CHECK(cudaMemcpy(d_exp_vram + v_cur, src, bsz, cudaMemcpyHostToDevice));
                        h_ptrs[e] = d_exp_vram + v_cur;
                        v_cur += bsz_a;
                    } else {
                        memcpy(h_exp_uva + u_cur, src, bsz);
                        h_ptrs[e] = d_exp_uva_dev + u_cur;
                        u_cur += bsz_a;
                    }
                }
            }
            CUDA_CHECK(cudaMalloc(&layers[l].d_exp_ptrs, NUM_EXPERTS * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMemcpy(layers[l].d_exp_ptrs, h_ptrs, NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }
        mf.close();

        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const char* kv_str = (kv_mode == 0) ? "BF16" : (kv_mode == 1 ? "INT8" : "INT4");
        printf("Experts resident: %d/%d (%.1f%% VRAM = %.2f GiB, UVA RAM = %.2f GiB, profile=%s) loaded in %.2fs\n",
               vram_experts, total_experts, 100.0 * vram_experts / total_experts,
               vram_exp_bytes / 1073741824.0, uva_exp_bytes / 1073741824.0,
               loaded_prof ? "yes" : "round-robin", now_sec() - te);
        printf("Ready! max_seq=%d (%s KV, QSA-Top2048 INT8-TC) | VRAM used: %.2f / %.2f GiB (%.2f GiB free)\n",
               max_seq, kv_str, (total_b - free_b) / 1073741824.0, total_b / 1073741824.0, free_b / 1073741824.0);

        // Warm up cuBLAS BF16-TC + FP16-TC kernels during init() so the very first cold prefill pays ZERO JIT overhead!
        {
            float al = 1.0f, be = 0.0f;
            half al16 = __float2half(1.0f), be16 = __float2half(0.0f);
            int wb = pf_chunk;
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 264, wb, 8192, &al,
                d_pf_W_bf16, CUDA_R_16BF, 8192, d_normed, CUDA_R_16BF, 8192, &be,
                d_hc_down_inj_f32, CUDA_R_32F, 264, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al,
                d_pf_W_bf16, CUDA_R_16BF, 2048, d_mixed, CUDA_R_16BF, 2048, &be,
                d_gdn_qkvz, CUDA_R_16BF, 12288, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (d_pf_A_f16 != nullptr) {
                CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N, 12288, wb, 2048, &al16,
                    d_pf_W_bf16, CUDA_R_16F, 2048, d_pf_A_f16, CUDA_R_16F, 2048, &be16,
                    d_gdn_qkvz, CUDA_R_16F, 12288, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        probe_prefill_gemms();
        reset_state();
        capture_graphs();
    }

    void allocate_states_and_scratch(bool enable_wy, bool batch_chunks, size_t reserve) {
        CUDA_CHECK(cudaMalloc(&d_ple_prev, 2 * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMalloc(&d_gdn_state[i],     32 * 128 * 128 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_conv_state[i], 3 * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_preconv[i],    (size_t)max_verify_T * GDN_QKV_DIM * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_ba_save[i],    (size_t)max_verify_T * 64 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gdn_qkvz_save[i],  (size_t)max_verify_T * 12288 * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_gdn_conv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMalloc(&d_gdn_preconv_ptrs, 30 * sizeof(float*)));
        CUDA_CHECK(cudaMemcpy(d_gdn_conv_ptrs, d_gdn_conv_state, 30 * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gdn_preconv_ptrs, d_gdn_preconv, 30 * sizeof(float*), cudaMemcpyHostToDevice));

        // KV Cache (10 QSA layers)
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (kv_mode == 0) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
            } else if (kv_mode == 1) {
                size_t kb = (size_t)max_seq * 2 * 256 * sizeof(int8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            } else {
                size_t kb = (size_t)max_seq * 2 * 128 * sizeof(uint8_t);
                size_t sb = (size_t)max_seq * 2 * 8 * sizeof(half);
                CUDA_CHECK(cudaMalloc(&d_k_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_v_cache[q], kb));
                CUDA_CHECK(cudaMalloc(&d_k_scales[q], sb));
                CUDA_CHECK(cudaMalloc(&d_v_scales[q], sb));
            }
            CUDA_CHECK(cudaMalloc(&d_idx_k_grp[q], (size_t)max_groups * 128 * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_idx_k_sc[q],  (size_t)max_groups * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_idx_tail[q],  3 * 128 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_idx_raw_save[q], (size_t)max_verify_T * 128 * sizeof(__nv_bfloat16)));
        }

        if (has_dflash) {
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                CUDA_CHECK(cudaMalloc(&d_df_k_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
                CUDA_CHECK(cudaMalloc(&d_df_v_cache[l], (size_t)DF_SLIDING_WIN * 2 * 128 * sizeof(__nv_bfloat16)));
            }
        }

        pf_batch = pf_chunk;
        if (batch_chunks) {
            size_t free_bytes, total_bytes;
            CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
            for (const auto& layer : layers) reserve += align256(layer.blob_bytes) * NUM_EXPERTS;
            pf_batch = prefill_capacity(pf_chunk, free_bytes, reserve);
        }
        const int C = pf_batch;
        const int exact_rows = std::max(max_verify_T, EXACT_PREFILL_MAX);
        CUDA_CHECK(cudaMalloc(&d_tok_ids, C * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_out_ids, (size_t)max_verify_T * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_df_ctx_len, sizeof(int)));

        CUDA_CHECK(cudaMalloc(&d_hyper,  (size_t)C * HC_DIM * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc_down_inj_f32, (size_t)C * 264 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hc_down, (size_t)C * 256 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_mixed,   (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_inj_w,   (size_t)C * 4 * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_q8_8192, (size_t)exact_rows * 256 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_256,  (size_t)exact_rows * 8   * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_2048, (size_t)C * 64  * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_4096, (size_t)exact_rows * 128 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_512,  (size_t)exact_rows * 16  * sizeof(block_q8_1)));

        // One stream orders the following views of the MoE buffer. The only
        // PLE output needed at speculative commit has separate storage.
        static_assert(4 * HC_DIM * sizeof(__nv_bfloat16) <= TOP_K * HIDDEN_SIZE * sizeof(float));
        CUDA_CHECK(cudaMalloc(&d_moe_part8, size_t(C) * TOP_K * HIDDEN_SIZE * sizeof(float)));
        auto* workspace = reinterpret_cast<__nv_bfloat16*>(d_moe_part8);
        // HC up, PLE and attention run at different times. During GDN,
        // W/U/Q/K occupy the first half, then QKVZ and core fill the rest.
        constexpr int wy_cols = 4 * GDN_V_DIM;
        constexpr int qkvz_cols = GDN_QKV_DIM + GDN_V_DIM;
        static_assert((wy_cols + qkvz_cols + GDN_V_DIM) * sizeof(__nv_bfloat16)
                      <= TOP_K * HIDDEN_SIZE * sizeof(float));
        d_hc_up = workspace;
        d_gdn_qkvz = workspace + size_t(C) * wy_cols;
        d_gdn_core = d_gdn_qkvz + size_t(C) * qkvz_cols;
        static_assert(ATTN_Q_OUT_DIM == 2 * ATTN_Q_HEADS * ATTN_HEAD_DIM);
        static_assert((2 * ATTN_Q_OUT_DIM + 2 * ATTN_KV_DIM + 640) * sizeof(__nv_bfloat16)
                      <= TOP_K * HIDDEN_SIZE * sizeof(float));
        d_q_raw = workspace;
        d_k_raw = d_q_raw + size_t(C) * ATTN_Q_OUT_DIM;
        d_v_raw = d_k_raw + size_t(C) * ATTN_KV_DIM;
        d_idx_qk = d_v_raw + size_t(C) * ATTN_KV_DIM;
        d_attn_out = workspace;
        d_ple_k  = workspace;
        d_ple_kn = d_ple_k  + size_t(C) * HC_DIM;
        d_ple_qn = d_ple_kn + size_t(C) * HC_DIM;
        d_ple_gv = d_ple_qn + size_t(C) * HC_DIM;
        CUDA_CHECK(cudaMalloc(&d_ple_gvn, (size_t)max_verify_T * HC_DIM * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMalloc(&d_gdn_ba_f32,(size_t)C * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_block_out, (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));

        // Rotated queries and gates survive scoring. For large batches
        // reserve the end of the workspace for them, outside the score grid.
        if (C >= 2048) {
            d_q_rot = reinterpret_cast<__nv_bfloat16*>(d_moe_part8 + qsa_score_elements(C));
            d_q_gate = d_q_rot + size_t(C) * ATTN_Q_HEADS * ATTN_HEAD_DIM;
        } else {
            CUDA_CHECK(cudaMalloc(&d_q_rot,  size_t(C) * ATTN_Q_HEADS * ATTN_HEAD_DIM * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q_gate, size_t(C) * ATTN_Q_HEADS * ATTN_HEAD_DIM * sizeof(__nv_bfloat16)));
        }
        CUDA_CHECK(cudaMalloc(&d_idx_q_s8, (size_t)C * 4 * 128 * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_rope, (size_t)(C + 3) * 32 * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_idx_q_sc, (size_t)C * 4 * sizeof(float)));
        // Score buffer: idx_batch tokens * max_groups floats (4 MiB at 64K, 16 MiB at 1M!)
        idx_batch = (max_groups <= 32768) ? 64 : 16;
        CUDA_CHECK(cudaMalloc(&d_qsa_scores, (size_t)idx_batch * max_groups * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qsa_topk,   (size_t)C * 512 * sizeof(int)));
        // Split-KV scratch (n_splits=16 for ALL verify sizes T=1..max_verify_T -> 100% 0-DIFF parity!)
        size_t max_part_slots = std::max<size_t>((size_t)max_verify_T * 16 * 16, (size_t)C * 16 * 1);
        CUDA_CHECK(cudaMalloc(&d_part_O, max_part_slots * 256 * sizeof(float)));
        // The last read of normed is in mix_hc, before attention. Layer 1
        // replaces both HC inputs after the PLE residual has been added.
        static_assert(HC_DIM * sizeof(__nv_bfloat16) == 16 * 256 * sizeof(float));
        static_assert(PLE_IN_DIM <= HC_DIM);
        d_normed = reinterpret_cast<__nv_bfloat16*>(d_part_O);
        d_ple_emb = d_normed;
        d_ple_v = d_mixed;
        CUDA_CHECK(cudaMalloc(&d_part_m, max_part_slots * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, max_part_slots * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_router_logits, (size_t)C * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_topk_ids,      (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_topk_w,        (size_t)C * 8 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_exp_cnt,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_exp_off,       257 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_act_exp,       256 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_n_act,         sizeof(int)));
        if (telemetry_spec) {
            CUDA_CHECK(cudaMalloc(&d_verify_n_act, NUM_LAYERS * sizeof(int)));
            CUDA_CHECK(cudaMemset(d_verify_n_act, 0, NUM_LAYERS * sizeof(int)));
        }
        CUDA_CHECK(cudaMalloc(&d_sorted_tok,    (size_t)C * 8 * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_sorted_slot,   (size_t)C * 8 * sizeof(int)));
        const size_t tile_bytes = moe_tile_capacity(C) * sizeof(int);
        CUDA_CHECK(cudaMalloc(&d_tile_exp,      tile_bytes));
        CUDA_CHECK(cudaMalloc(&d_tile_start,    tile_bytes));
        CUDA_CHECK(cudaMalloc(&d_tile_cnt,      tile_bytes));
        CUDA_CHECK(cudaMalloc(&d_n_tiles,       sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_hc_part4,      hc_part4_elements(max_verify_T) * sizeof(float)));
        // mix_hc has consumed normed when the experts start. Their down
        // projection completes before the residual writes the next normed.
        static_assert(TOP_K * 16 * sizeof(block_q8_1) <= HC_DIM * sizeof(__nv_bfloat16));
        d_moe_inter_q8 = reinterpret_cast<block_q8_1*>(d_part_O);

        CUDA_CHECK(cudaMalloc(&d_sh_g,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_u,        (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_act,      (size_t)C * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_out,      (size_t)C * HIDDEN_SIZE * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sh_gate_f32, (size_t)C * sizeof(float)));

        CUDA_CHECK(cudaMalloc(&d_lm_part_v, (size_t)max_verify_T * 512 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lm_part_i, (size_t)max_verify_T * 512 * sizeof(int)));

        // Prefill cuBLAS workspace: W [12288, 2048] = 48 MiB + A_f16 [C, 4096] = 8 MiB (for 114-TFLOPS FP16-TC!)
        CUDA_CHECK(cudaMalloc(&d_pf_W_bf16, (size_t)12288 * 2048 * sizeof(__nv_bfloat16)));
        if (enable_wy) CUDA_CHECK(cudaMalloc(&d_pf_A_f16, (size_t)C * 4096 * sizeof(half)));

        // All supported workspace sizes are multiples of the 64-row WY tile.
        if (enable_wy) {
            const int n_ch_max = C / 64;
            const size_t matrix = size_t(C) * GDN_V_DIM;
            d_wy_W = workspace;
            d_wy_U = d_wy_W + matrix;
            d_wy_Q = d_wy_U + matrix;
            d_wy_K = d_wy_Q + matrix;
            CUDA_CHECK(cudaMalloc(&d_wy_Mqk,   (size_t)32 * n_ch_max * 64 * 64 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_wy_Glast, (size_t)32 * n_ch_max * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_wy_halo,  (size_t)(n_ch_max + 1) * 3 * GDN_QKV_DIM * sizeof(float)));
        }

        // Wider batches never capture taps. Draft projection and replay
        // consume at most one logical chunk, using Q8 only up to 64 rows.
        if (has_dflash) {
            CUDA_CHECK(cudaMalloc(&d_df_taps,     (size_t)pf_chunk * DF_TAP_WIDTH * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_h,    (size_t)pf_chunk * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_ctx_kv,   (size_t)pf_chunk * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_x,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_xn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_c1,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_coeffs,   8 * 512 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_qkv,      8 * 2560 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_attn,     8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_o,        8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_gu,       8 * 12288 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_dn,       8 * 2048 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_hproj,    8 * 256 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_10240, (size_t)EXACT_PREFILL_MAX * 320 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_2048,  (size_t)EXACT_PREFILL_MAX * 64 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_q8_6144,  8 * 192 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_df_part_v,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_part_i,   7 * DF_TOPK_BLOCKS_IQ * 16 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_v,  7 * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_df_top16_i,  7 * 16 * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_anchor,   sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_df_block,    8 * sizeof(int64_t)));
        }
    }

    void enable_prefix_cache(size_t reserve_bytes, int cap_mib) {
        if (max_seq <= pf_chunk) return;
        for (auto* ptr : d_gdn_state)
            prefix_ranges.push_back({ptr, GDN_NUM_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * sizeof(float)});
        for (auto* ptr : d_gdn_conv_state)
            prefix_ranges.push_back({ptr, (GDN_CONV_K - 1) * GDN_QKV_DIM * sizeof(float)});
        for (auto* ptr : d_idx_tail)
            prefix_ranges.push_back({ptr, 3 * 128 * sizeof(__nv_bfloat16)});
        prefix_ranges.push_back({d_ple_conv_state, 9 * HC_DIM * sizeof(__nv_bfloat16)});
        prefix_ranges.push_back({d_ple_prev, 2 * sizeof(int64_t)});
        size_t bytes = 0, available = 0, total = 0;
        for (const auto& range : prefix_ranges) bytes += range.bytes;
        CUDA_CHECK(cudaMemGetInfo(&available, &total));
        // Allocate last. Preserve the reserve, KV precision and expert placement.
        auto budget = prefix_vram_available(available, total, cap_mib);
        checkpoint_bytes = align256(bytes);
        auto allocate = [&](size_t n) {
            if (budget < n + reserve_bytes) return false;
            const auto rc = cudaMalloc(&d_prefix, n);
            if (rc == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                d_prefix = nullptr;
                return false;
            }
            CUDA_CHECK(rc);
            return true;
        };
        const int slots = prefix_slots(pf_chunk);
        const size_t ring_bytes = size_t(tap_capacity(pf_chunk)) * DF_TAP_WIDTH * sizeof(__nv_bfloat16);
        const size_t full = slots * checkpoint_bytes + ring_bytes;
        if (has_dflash && DF_SLIDING_WIN % pf_chunk == 0) {
            // Try fewer snapshots on smaller cards or fragmented devices.
            const int extra = max_seq >= PrefixHistory::min_length ? PrefixHistory::limit : 0;
            for (int n = extra; n >= 0; --n) {
                if (!allocate(full + n * checkpoint_bytes)) continue;
                history.slots = n;
                if (n) d_history = d_prefix + full;
                break;
            }
        }
        if (d_prefix) {
            checkpoint_slots = slots;
            d_prefix_taps = reinterpret_cast<__nv_bfloat16*>(d_prefix + slots * checkpoint_bytes);
        } else {
            allocate(checkpoint_bytes);
        }
        fprintf(stderr, "[PREFIX] %d checkpoints (%.1f MiB)\n", d_prefix ? checkpoint_slots : 0,
                (d_prefix_taps ? full : d_prefix ? checkpoint_bytes : 0) / 1048576.0);
        if (history.slots) fprintf(stderr, "[PREFIX] %d earlier checkpoints (%.1f MiB)\n",
                                   history.slots, history.slots * checkpoint_bytes / 1048576.0);
    }

    void copy_prefix_state(int position, bool restore) {
        // Copy into the original allocations, whose addresses CUDA graphs use.
        const int slot = position / pf_chunk % checkpoint_slots;
        copy_state(d_prefix + slot * checkpoint_bytes, restore);
    }

    void copy_state(uint8_t* snapshot, bool restore) {
        for (const auto& range : prefix_ranges) {
            CUDA_CHECK(cudaMemcpyAsync(restore ? range.live : snapshot,
                                       restore ? snapshot : range.live, range.bytes,
                                       cudaMemcpyDeviceToDevice, stream));
            snapshot += range.bytes;
        }
    }

    void invalidate_prefix_cache() {
        history.discard_after(0);
        first_saved = 0;
        prefix_ids.clear();
    }

    void reset_live_state() {
        cached_tokens = 0;
        cur_pos = 0;
        df_ctx_len = 0;
        h_ple_prev[0] = PLE_EOS_ID;
        h_ple_prev[1] = PLE_EOS_ID;
        int64_t eos2[2] = {PLE_EOS_ID, PLE_EOS_ID};
        CUDA_CHECK(cudaMemcpyAsync(d_ple_prev, eos2, sizeof(eos2), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_ple_conv_state, 0, 9 * HC_DIM * sizeof(__nv_bfloat16), stream));
        for (int i = 0; i < 30; ++i) {
            CUDA_CHECK(cudaMemsetAsync(d_gdn_state[i], 0, 32 * 128 * 128 * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state[i], 0, 3 * GDN_QKV_DIM * sizeof(float), stream));
        }
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            CUDA_CHECK(cudaMemsetAsync(d_idx_tail[q], 0, 3 * 128 * sizeof(__nv_bfloat16), stream));
        }
        int z = 0;
        int64_t one = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &z, sizeof(int), cudaMemcpyHostToDevice, stream));
        if (has_dflash) {
            CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &one, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void reset_state() {
        invalidate_prefix_cache();
        reset_live_state();
    }

    void load_ban_mask(const std::string& path) {
        constexpr size_t expected_bytes = VOCAB_SIZE / 8;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "Cannot open ban mask %s\n", path.c_str());
            std::exit(1);
        }
        if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); std::exit(1); }
        const long long sz = ftello(f);
        if (sz != (long long)expected_bytes || fseeko(f, 0, SEEK_SET) != 0) {
            fclose(f);
            fprintf(stderr, "Invalid ban mask size (%lld, expected %zu) in %s\n", sz, expected_bytes, path.c_str());
            std::exit(1);
        }
        h_ban_mask.resize(VOCAB_SIZE / 16);
        if (fread(h_ban_mask.data(), 1, expected_bytes, f) != expected_bytes) {
            fclose(f);
            fprintf(stderr, "Short read on ban mask %s\n", path.c_str());
            std::exit(1);
        }
        fclose(f);
        CUDA_CHECK(cudaMalloc(&d_ban_mask, expected_bytes));
        CUDA_CHECK(cudaMemcpy(d_ban_mask, h_ban_mask.data(), expected_bytes, cudaMemcpyHostToDevice));
        size_t skipped = 0;
        for (uint16_t w : h_ban_mask) if (w == 0xFFFFu) ++skipped;
        fprintf(stderr, "[MASK] Loaded %s (%zu/%zu full-skip tiles)\n",
                path.c_str(), skipped, h_ban_mask.size());
    }

    void set_ban_active(bool on) {
        if (!d_ban_active) return;
        const int v = (on && d_ban_mask) ? 1 : 0;
        CUDA_CHECK(cudaMemcpy(d_ban_active, &v, sizeof(int), cudaMemcpyHostToDevice));
    }

    void stage_ple_rows(const int64_t* ids, int B) {
        if (!ple_use_mmap || B <= 0) return;
        if (B > ple_stage_cap) {
            fprintf(stderr, "stage_ple_rows overflow B=%d cap=%d\n", B, ple_stage_cap);
            std::exit(1);
        }
        if (ple_stage_ev) {
            CUDA_CHECK(cudaEventSynchronize(ple_stage_ev));
        }
        for (int b = 0; b < B; ++b) {
            const int64_t t0 = ids[b];
            const int64_t t1 = (b >= 1) ? ids[b - 1] : h_ple_prev[1];
            int64_t t2 = (b >= 2) ? ids[b - 2] : ((b == 1) ? h_ple_prev[1] : h_ple_prev[0]);
            if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
            const int64_t base_mix = (t0 * h_ple_mult[0]) ^ (t1 * h_ple_mult[1]);
            const int64_t tri_mix  = base_mix ^ (t2 * h_ple_mult[2]);
            block_iq4_nl* dst_tok = h_ple_stage + static_cast<size_t>(b) * 64;
            for (int h = 0; h < 16; ++h) {
                const int64_t vs = h_ple_vsz[h];
                int64_t rem = ((h >= 8) ? tri_mix : base_mix) % vs;
                if (rem < 0) rem += vs;
                const int64_t row = rem + h_ple_offs[h];
                memcpy(dst_tok + h * 4, h_ple_mmap_tbl + static_cast<size_t>(row) * 4, 4 * sizeof(block_iq4_nl));
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_ple_stage, h_ple_stage,
                                   static_cast<size_t>(B) * 64 * sizeof(block_iq4_nl),
                                   cudaMemcpyHostToDevice, stream));
        if (ple_stage_ev) {
            CUDA_CHECK(cudaEventRecord(ple_stage_ev, stream));
        }
    }

    void advance_host_ple_prev(const int64_t* ids, int n) {
        if (n >= 2) {
            h_ple_prev[0] = ids[n - 2];
            h_ple_prev[1] = ids[n - 1];
        } else if (n == 1) {
            h_ple_prev[0] = h_ple_prev[1];
            h_ple_prev[1] = ids[0];
        }
    }

    bool has_prefix_cache_hit(const std::vector<int64_t>& ids) const {
        if (!d_prefix || prefix_ids.empty()) return false;
        const int N = static_cast<int>(ids.size());
        const int last = prefix_boundary(N, pf_chunk, has_dflash && !d_prefix_taps);
        const int matched = prefix_match(prefix_ids, ids, history.slots ? pf_chunk : first_saved, last, pf_chunk);
        const int latest = last - tap_capacity(pf_chunk);
        return (first_saved && matched >= first_saved) || (history.find(matched, latest) >= 0);
    }

    struct KvSlab {
        int from_tok = 0;
        int to_tok = 0;
        std::vector<uint8_t> data;
    };

    struct KvHeadShield {
        Qwen4IQEngine& eng;
        std::vector<KvSlab> slabs;
        int saved_toks = 0;
        bool active = false;

        explicit KvHeadShield(Qwen4IQEngine& e) : eng(e) {}
        ~KvHeadShield() { end(); }

        size_t kv_tok_bytes() const {
            if (eng.kv_mode == 0) return 2ULL * 256 * sizeof(__nv_bfloat16);
            if (eng.kv_mode == 1) return 2ULL * 256 * sizeof(int8_t);
            return 2ULL * 128 * sizeof(uint8_t);
        }

        size_t sc_tok_bytes() const {
            return (eng.kv_mode == 0) ? 0ULL : (2ULL * 8 * sizeof(half));
        }

        bool begin(int initial_end) {
            if (active) return true;
            active = true;
            saved_toks = 0;
            slabs.clear();
            if (!ensure_saved(initial_end)) {
                return false;
            }
            eng.reset_live_state();
            return true;
        }

        bool ensure_saved(int required_end) {
            if (!active) return true;
            const int cap = std::min(SHIELD_MAX_TOKENS, eng.max_seq - (eng.max_seq & 3));
            const int target = next_shield_tokens(saved_toks, required_end, cap);
            if (target == 0) {
                active = false;
                slabs.clear();
                saved_toks = 0;
                eng.invalidate_prefix_cache();
                return false;
            }
            if (target <= saved_toks) return true;

            const int from_tok = saved_toks;
            const int to_tok = target;
            const size_t n_tok = static_cast<size_t>(to_tok - from_tok);
            const size_t g0 = static_cast<size_t>(from_tok >> 2);
            const size_t n_grp = n_tok >> 2;
            const size_t kb = n_tok * kv_tok_bytes();
            const size_t scb = n_tok * sc_tok_bytes();
            const size_t igb = n_grp * 128 * sizeof(int8_t);
            const size_t isb = n_grp * sizeof(float);
            const size_t per_layer = 2 * kb + 2 * scb + igb + isb;

            KvSlab slab;
            slab.from_tok = from_tok;
            slab.to_tok = to_tok;
            slab.data.resize(NUM_QSA_LAYERS * per_layer);
            uint8_t* dst = slab.data.data();

            for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                const size_t k_off = static_cast<size_t>(from_tok) * kv_tok_bytes();
                CUDA_CHECK(cudaMemcpyAsync(dst, static_cast<const uint8_t*>(eng.d_k_cache[q]) + k_off, kb, cudaMemcpyDeviceToHost, eng.stream));
                dst += kb;
                CUDA_CHECK(cudaMemcpyAsync(dst, static_cast<const uint8_t*>(eng.d_v_cache[q]) + k_off, kb, cudaMemcpyDeviceToHost, eng.stream));
                dst += kb;
                if (scb) {
                    const size_t s_off = static_cast<size_t>(from_tok) * 2 * 8;
                    CUDA_CHECK(cudaMemcpyAsync(dst, eng.d_k_scales[q] + s_off, scb, cudaMemcpyDeviceToHost, eng.stream));
                    dst += scb;
                    CUDA_CHECK(cudaMemcpyAsync(dst, eng.d_v_scales[q] + s_off, scb, cudaMemcpyDeviceToHost, eng.stream));
                    dst += scb;
                }
                CUDA_CHECK(cudaMemcpyAsync(dst, eng.d_idx_k_grp[q] + g0 * 128, igb, cudaMemcpyDeviceToHost, eng.stream));
                dst += igb;
                CUDA_CHECK(cudaMemcpyAsync(dst, eng.d_idx_k_sc[q] + g0, isb, cudaMemcpyDeviceToHost, eng.stream));
                dst += isb;
            }
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            slabs.push_back(std::move(slab));
            saved_toks = to_tok;
            return true;
        }

        void end() {
            if (!active) return;
            for (const auto& slab : slabs) {
                const size_t n_tok = static_cast<size_t>(slab.to_tok - slab.from_tok);
                const size_t g0 = static_cast<size_t>(slab.from_tok >> 2);
                const size_t n_grp = n_tok >> 2;
                const size_t kb = n_tok * kv_tok_bytes();
                const size_t scb = n_tok * sc_tok_bytes();
                const size_t igb = n_grp * 128 * sizeof(int8_t);
                const size_t isb = n_grp * sizeof(float);
                const uint8_t* src = slab.data.data();

                for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
                    const size_t k_off = static_cast<size_t>(slab.from_tok) * kv_tok_bytes();
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(eng.d_k_cache[q]) + k_off, src, kb, cudaMemcpyHostToDevice, eng.stream));
                    src += kb;
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(eng.d_v_cache[q]) + k_off, src, kb, cudaMemcpyHostToDevice, eng.stream));
                    src += kb;
                    if (scb) {
                        const size_t s_off = static_cast<size_t>(slab.from_tok) * 2 * 8;
                        CUDA_CHECK(cudaMemcpyAsync(eng.d_k_scales[q] + s_off, src, scb, cudaMemcpyHostToDevice, eng.stream));
                        src += scb;
                        CUDA_CHECK(cudaMemcpyAsync(eng.d_v_scales[q] + s_off, src, scb, cudaMemcpyHostToDevice, eng.stream));
                        src += scb;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(eng.d_idx_k_grp[q] + g0 * 128, src, igb, cudaMemcpyHostToDevice, eng.stream));
                    src += igb;
                    CUDA_CHECK(cudaMemcpyAsync(eng.d_idx_k_sc[q] + g0, src, isb, cudaMemcpyHostToDevice, eng.stream));
                    src += isb;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            slabs.clear();
            saved_toks = 0;
            active = false;
        }
    };

    ~Qwen4IQEngine() {
        if (ple_stage_ev) cudaEventDestroy(ple_stage_ev);
        if (h_ple_stage) cudaFreeHost(h_ple_stage);
        if (d_ple_stage) cudaFree(d_ple_stage);
        if (d_ban_mask) cudaFree(d_ban_mask);
        if (d_ban_active) cudaFree(d_ban_active);
        if (d_logits_1row) cudaFree(d_logits_1row);
        if (h_logits_1row) cudaFreeHost(h_logits_1row);
#ifdef __linux__
        if (ple_mmap_base && ple_mmap_size) munmap(ple_mmap_base, ple_mmap_size);
#endif
    }

    // ========================================================================
    // Target forward pass for prefill, decode and speculative verification.
    // ========================================================================
    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm,
                             bool run_lm_head, bool capture_taps = true) {
        // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
        // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
        bool exact_path    = (is_verify || B <= EXACT_PREFILL_MAX);
        bool need_dense_q8 = exact_path;

        k_qsa_rope_table<<<(B + 10) / 8, 256, 0, stream>>>(d_rope, B, pos_ptr, pos_imm);

        // 1. Embed + widen to 4 streams [B, 8192]
        k_embed_widen_iq<<<dim3(B, 8), 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
        // Initial grouped RMSNorm for Layer 0 attn HC
        k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);

        int gdn_idx = 0, qsa_idx = 0, tap_idx = 0;

        auto fp16_prefill = [&](const GMat& w) {
            return !exact_path && w.is_s8tc && w.K <= 4096 && d_pf_A_f16;
        };
        // The prefill GEMM produces half. Fold the half->BF16 conversion
        // into the only consumer instead of rewriting all 8192 columns.
        auto mix_hc = [&](const GMat& up, block_q8_1* mixed_q8) {
            const bool half_input = fp16_prefill(up);
            matmul_iq(up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr,
                      d_hc_up, B, false, false, exact_path, half_input);
            if (half_input) {
                k_hc_mix_finalize_q8<true><<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, mixed_q8);
            } else {
                k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, mixed_q8);
            }
        };

        // Wave 4.6: 4-way multi-block split-K HC down_inj (BT <= 4 -> 0 register spills, 68+ blocks = 83% SM!)
        auto run_hc_down_inj = [&](const GMat& W) {
            if (exact_path && W.is_s8tc && (W.K & 127) == 0 && d_hc_part4 != nullptr) {
                int n_tiles = (W.N + 15) >> 4;
                auto launch_sk4 = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gz = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_HC_SK4(GT) k_s8tc_packed_16r_sk4x8_part<GT, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                    DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4);
                    #undef CALL_HC_SK4
                };
                if      (B <= 8)  launch_sk4(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sk4(std::integral_constant<int, 2>{});
                else              launch_sk4(std::integral_constant<int, 4>{});
                k_hc_down_silu_q8_inj_sk4<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
            } else {
                matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
                int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
                k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
            }
        };

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers[l];

            // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
            if (l == 1) {
                if (ple_use_mmap) {
                    k_ple_iq4_nl_dequant_staged<<<dim3(B, 16), 128, 0, stream>>>(d_ple_stage, d_ple_emb);
                } else {
                    k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream>>>(
                        d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
                }
                matmul_iq(w_ple_key, d_ple_emb, nullptr, d_ple_k, B, false, false, exact_path);
                matmul_iq(w_ple_val, d_ple_emb, nullptr, d_ple_v, B, false, false, exact_path);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
                // The prefill convolution consumes its input immediately.
                // Only verification needs to save rows for a later commit.
                auto* gvn = is_verify ? d_ple_gvn : d_ple_k;
                k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, gvn);
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, gvn, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B);
                }
                // Re-norm hyper after PLE residual add before Layer 1 attn HC!
                k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            }

            // Attention Hyper-Connection Input Mix
            run_hc_down_inj(lw.ahc_down_inj);
            mix_hc(lw.ahc_up, need_dense_q8 ? d_q8_2048 : nullptr);

            // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}!
            if (capture_taps && has_dflash && tap_idx < DF_NUM_TAPS && l == DF_TAP_LAYERS[tap_idx]) {
                k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, tap_idx);
                tap_idx++;
            }

            // Attention / GDN Sub-Block
            const bool half_block = fp16_prefill(l % 4 != 3 ? lw.gdn_out : lw.attn_o);
            if (l % 4 != 3) {
                int gi = gdn_idx++;
                // Verification writes the post-convolution inputs directly to
                // the buffers used to replay accepted tokens during commit.
                auto* qkvz = is_verify ? d_gdn_qkvz_save[gi] : d_gdn_qkvz;
                auto* ba = is_verify ? d_gdn_ba_save[gi] : d_gdn_ba_f32;
                const bool wy = !is_verify && B >= 64 && d_wy_W;
                const bool half_qkvz = wy && fp16_prefill(lw.gdn_qkvz);
                matmul_iq(lw.gdn_qkvz, d_mixed, d_q8_2048, qkvz, B, false, false, exact_path, half_qkvz);
                matmul_iq(lw.gdn_ba,   d_mixed, d_q8_2048, ba, B, true, false, exact_path);
                if (wy) {
                    const int n_ch = (B + 63) / 64;
                    const int C_pad = n_ch * 64;
                    // The first 8192 columns are consumed by the convolution.
                    // The Z gate stays in its original format until RMSNorm.
                    auto conv = [&](auto half_input) {
                        constexpr bool fp16 = decltype(half_input)::value;
                        k_pf_gdn_conv1d_save_halo_iq<fp16><<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                            qkvz, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
                        k_pf_gdn_conv1d_silu_par_iq<fp16><<<dim3(64, n_ch), 128, 0, stream>>>(
                            qkvz, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
                    };
                    if (half_qkvz) conv(std::true_type{});
                    else           conv(std::false_type{});
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz, ba, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
                } else {
                    k_gdn_conv1d_silu_fast_iq<<<64, 128, 0, stream>>>(
                        qkvz, lw.gdn_conv, d_gdn_conv_state[gi],
                        is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B);
                    // Verification and commit must follow the same FP32 recurrence
                    // as one-token decoding. WY rounds its intermediates to BF16.
                    k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                        qkvz, ba, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                        d_gdn_core, B);
                }
                // The gated activation is only read by gdn_out. Preserve its
                // BF16 rounding and write the converted GEMM input directly.
                const bool gated_half = half_qkvz && half_block && lw.gdn_out.K == GDN_V_DIM;
                if (gated_half) {
                    k_gdn_norm_gate_q8<true, true><<<dim3(B, 32), 128, 0, stream>>>(
                        d_gdn_core, qkvz, lw.gdn_norm, nullptr, d_pf_A_f16);
                } else if (half_qkvz) {
                    k_gdn_norm_gate_q8<true><<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz, lw.gdn_norm, nullptr);
                } else {
                    k_gdn_norm_gate_q8<false><<<dim3(B, 32), 128, 0, stream>>>(
                        d_gdn_core, qkvz, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
                }
                matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr,
                          d_block_out, B, false, false, exact_path, half_block, gated_half);
            } else {
                int qi = qsa_idx++;
                matmul_iq(lw.attn_q,      d_mixed, d_q8_2048, d_q_raw, B, false, false, exact_path);
                matmul_iq(lw.attn_k,      d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                matmul_iq(lw.attn_v,      d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                matmul_iq(lw.attn_idx_qk, d_mixed, d_q8_2048, d_idx_qk, B, false, false, exact_path);

                k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 25), 256, 0, stream>>>(
                    d_rope, d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
                    lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
                    d_idx_tail[qi], d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
                    d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_idx_k_grp[qi], d_idx_k_sc[qi],
                    is_verify ? d_idx_raw_save[qi] : nullptr,
                    pos_ptr, pos_imm, kv_mode);
                if (!is_verify) {
                    k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(
                        d_idx_tail[qi], d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
                }

                // Native QSA Top-512 Groups Sparse Selection when use_sparse (else exact dense!)
                const int* topk_arg = nullptr;
                if (use_sparse) {
                    if (B == 1) {
                        k_qsa_idx_score_s8tc<1><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, 1);
                        launch_qsa_topk(d_qsa_scores, d_qsa_topk, d_part_O, B, pos_ptr, pos_imm, max_groups, stream);
                    } else if (B <= 8) {
                        k_qsa_idx_score_s8tc<8><<<256, 128, 0, stream>>>(
                            d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm, max_groups, B);
                        launch_qsa_topk(d_qsa_scores, d_qsa_topk, d_part_O, B, pos_ptr, pos_imm, max_groups, stream);
                    } else {
                        // QSA consumes these scores before MoE writes its partial
                        // outputs in the same stream. Graphs use dynamic positions
                        // and keep the original fixed-stride workspace.
                        auto plan = qsa_prefill_batch(pos_imm + B, pf_batch);
                        const bool shared = !is_verify && !pos_ptr && plan.rows > idx_batch;
                        float* scores = shared ? d_moe_part8 : d_qsa_scores;
                        const int stride = shared ? plan.stride : max_groups;
                        const int rows = shared ? plan.rows : idx_batch;
                        for (int q0 = 0; q0 < B; q0 += rows) {
                            int qb = std::min(rows, B - q0);
                            const int n_q = (qb + 7) / 8;
                            const bool use_max = qsa_use_partial_max(qb, stride);
                            auto score = [&](auto compute_max) {
                                constexpr bool use = decltype(compute_max)::value;
                                constexpr int splits = use ? QSA_MAX_SPLITS : 256;
                                k_qsa_idx_score_s8tc_batched<use><<<dim3(n_q, splits), 64, 0, stream>>>(
                                    d_idx_q_s8 + (size_t)q0 * 4 * 128, d_idx_q_sc + (size_t)q0 * 4,
                                    d_idx_k_grp[qi], d_idx_k_sc[qi], scores,
                                    pos_ptr, pos_imm + q0, stride, qb, use ? d_part_O : nullptr);
                            };
                            if (use_max) score(std::true_type{});
                            else         score(std::false_type{});
                            launch_qsa_topk(scores, d_qsa_topk + (size_t)q0 * 512, d_part_O,
                                            qb, pos_ptr, pos_imm + q0, stride, stream, use_max ? d_part_O : nullptr);
                        }
                    }
                    topk_arg = d_qsa_topk;
                }

                // Wave 4.5: Keep n_splits=16 across ALL verify sizes (T=1/8/16/32/64) for 100% 0-DIFF parity!
                int n_splits = (is_verify || B == 1) ? 16 : 1;
                if (!is_verify && B >= 64) {
                    // Wave 4: GQA-8 FP16-TC Attention (3.23x faster prefill QSA across BF16/INT8/INT4 KV!)
                    if (kv_mode == 0) {
                        k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else if (kv_mode == 1) {
                        k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else {
                        k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    }
                } else {
                    if (kv_mode == 0) {
                        k_qsa_splitkv_gqa8_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else if (kv_mode == 1) {
                        k_qsa_splitkv_gqa8_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    } else {
                        k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits);
                    }
                }
                k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
                    d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits);
                matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr,
                          d_block_out, B, false, false, exact_path, half_block);
            }

            // Attn HC Combine + Next FFN HC Norm + Inline Q8_1
            if (half_block) {
                k_hc_combine_cvec_norm_q8<true><<<dim3(4, B), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, nullptr);
            } else {
                k_hc_combine_cvec_norm_q8<<<dim3(4, B), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            }

            // FFN Hyper-Connection Input Mix (always emit d_q8_2048 for MoE_GU!)
            run_hc_down_inj(lw.mhc_down_inj);
            mix_hc(lw.mhc_up, d_q8_2048);

            // Shared Expert (Q8_0) + Shared Gate (F32, 8-warp vectorized dot!)
            k_sh_gate_dot_f32<<<B, 256, 0, stream>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
            if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
                && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
                int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4); // 64 blocks = 78% SM in 1 launch!
                auto launch_sh_dual = [&](auto bt_tag) {
                    constexpr int BT = decltype(bt_tag)::value;
                    int gy = (B + BT * 8 - 1) / (BT * 8);
                    #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                    DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                    #undef CALL_SH_DUAL
                };
                if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
                else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
                else              launch_sh_dual(std::integral_constant<int, 4>{});
            } else {
                matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path);
                // Both projections read the same activation. The first GEMM
                // leaves its converted input in d_pf_A_f16 on this stream.
                const bool reuse_gate = fp16_prefill(lw.moe_sh_g) && lw.moe_sh_g.K == lw.moe_sh_u.K;
                matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, false, reuse_gate);
            }
            k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
            matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path);

            // MoE Router (F32) -> 1-Barrier Register Top-8 Softmax!
            matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
            k_router_topk8_1bar_iq<<<B, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w);
            if (d_exp_hist != nullptr && !is_verify) {
                launch_acc_exp_hist(l, B);
            }

            // MoE Routed Experts (Unified Hot-VRAM / Cold-UVA Pointer Array!)
            if (B == 1) {
                #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
                #undef CALL_MOE_GU_T1
                #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(lw.d_exp_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
                #undef CALL_MOE_DN_T1
            } else {
                const bool use_wl = !exact_path;
                const bool pairs = exact_path && B <= 16;
                if (pairs) {
                    k_moe_group_tokens_wl<true><<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        nullptr, nullptr, nullptr, nullptr);
                } else {
                    k_moe_group_tokens_wl<false><<<1, 256, 0, stream>>>(
                        d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
                        use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
                        use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
                }
                if (telemetry_spec && is_verify && d_verify_n_act != nullptr) {
                    launch_record_verify_n_act(l);
                }
                int max_exp_grid = (B <= 8) ? 64 : ((B <= 16) ? 128 : 256);
                if (exact_path) {
                    // Exact __dp4a grouped MoE (100% 0-diff across T=1, 8, 16, 32, 64, 128!)
                    if (pairs) {
                        #define CALL_MOE_GU_GRP(GT) k_moe_gu_silu_q8_grouped<GT><<<dim3(16, max_exp_grid), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_GRP);
                        #undef CALL_MOE_GU_GRP
                        #define CALL_MOE_DN_PAIR(GT) k_moe_down_pairs<GT><<<dim3(64, max_exp_grid), 128, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PAIR);
                        #undef CALL_MOE_DN_PAIR
                    } else {
                        #define CALL_MOE_GU_PF8(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF8);
                        #undef CALL_MOE_GU_PF8
                        #define CALL_MOE_DN_GRP(GT) k_moe_down_grouped<GT><<<dim3(64, max_exp_grid), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                        #undef CALL_MOE_DN_GRP
                    }
                } else {
                    // Wave 4.6 Prefill (B > 64): 64-Token Ping-Pong Work-Tile Direct-INT8-TC (ALL 6 I-quants incl. IQ1_M!)
                    const int wl_grid = moe_tile_capacity(B);
                    if (gtype_supports_moe_s8tc(lw.gu_type)) {
                        #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(16, wl_grid), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                        #undef CALL_MOE_GU_WL
                    } else {
                        #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                        DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                        #undef CALL_MOE_GU_PF
                    }
                    if (gtype_supports_moe_s8tc(lw.dn_type)) {
                        #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT><<<dim3(64, wl_grid), 256, 0, stream>>>(lw.d_exp_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                        #undef CALL_MOE_DN_WL
                    } else {
                        #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(64, 256), 256, 0, stream>>>(lw.d_exp_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                        #undef CALL_MOE_DN_PF
                    }
                }
            }

            // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
            // Keep FP32 direct combine across ALL verify sizes (B<=64) for 100% 0-DIFF; use 1-read pre-reducer on prefill!
            const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
            const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
            float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
            if (!exact_path) {
                k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                k_hc_combine_cvec_norm_q8<<<dim3(4, B), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, nullptr);
            } else {
                k_hc_combine_cvec_norm_q8<<<dim3(4, B), 256, 0, stream>>>(
                    d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr);
            }
        }

        // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
        if (run_lm_head) {
            int lm_B = is_verify ? B : 1;
            const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
            launch_output_hc_and_lmhead(norm_src, lm_B);
        }
    }

    // Defined right below in global scope (tiny 20-line kernel)
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void launch_acc_exp_hist(int layer, int B);
    void launch_record_verify_n_act(int layer);
    void enable_expert_profiler() {
        if (!d_exp_hist) {
            CUDA_CHECK(cudaMalloc(&d_exp_hist, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_exp_hist, 0, NUM_LAYERS * NUM_EXPERTS * sizeof(uint32_t)));
            // Re-capture T=1 graphs with profiler enabled!
            capture_graphs();
        }
    }
    void dump_expert_profile(const std::string& path) {
        if (!d_exp_hist) return;
        std::vector<uint32_t> h(NUM_LAYERS * NUM_EXPERTS);
        CUDA_CHECK(cudaMemcpy(h.data(), d_exp_hist, h.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); return; }
        uint32_t magic = 0x50453451u; // "Q4EP"
        fwrite(&magic, 4, 1, f);
        fwrite(h.data(), 4, h.size(), f);
        fclose(f);
        uint64_t tot = 0; for (auto c : h) tot += c;
        printf("Dumped measured expert profile (%s, total routing hits=%llu)\n", path.c_str(), (unsigned long long)tot);
    }
    void profile_step_latency() {
        auto bench = [&](const char* name, auto fn, int iters) {
            for (int i = 0; i < 3; ++i) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int i = 0; i < iters; ++i) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
            printf("  [PROFILE] %-22s: %.3f ms\n", name, ms / iters);
        };
        int p0 = 64;
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &p0, sizeof(int), cudaMemcpyHostToDevice, stream));
        bench("T=1 dense (graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t1_dense, stream)); }, 30);
        bench("T=8 verify (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_t8_dense, stream)); }, 20);
        if (graph_t16_dense) bench("T=16 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t16_dense, stream)); }, 15);
        if (graph_t32_dense) bench("T=32 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t32_dense, stream)); }, 10);
        if (graph_t64_dense) bench("T=64 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t64_dense, stream)); }, 10);
        if (graph_t128_dense) bench("T=128 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t128_dense, stream)); }, 8);
        if (graph_t256_dense) bench("T=256 verify (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_t256_dense, stream)); }, 8);
        if (has_dflash) {
            bench("DFlash2 draft (graph)", [&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream)); }, 50);
            bench("DF+Verify mega (graph)",[&]() { CUDA_CHECK(cudaGraphLaunch(graph_df_verify_dense, stream)); }, 20);
            bench("commit(acc=5, graph)",  [&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit[4], stream)); }, 30);
        }
        reset_state();
    }

    // ========================================================================
    // DFlash2 Context Commit + Draft Block (165 MiB VRAM + 0-VRAM UVA codebooks!)
    // ========================================================================
    void dflash2_commit_ctx(const __nv_bfloat16* taps, int n_tok, const int* pos_ptr, int base_pos_imm) {
        if (!has_dflash || n_tok <= 0) return;
        bool need_q8 = (n_tok <= EXACT_PREFILL_MAX);
        if (need_q8) k_quantize_bf16_to_q8_1<<<dim3(n_tok, DF_TAP_WIDTH / 128), 128, 0, stream>>>(taps, d_df_q8_10240, DF_TAP_WIDTH);
        matmul_iq(df_fc, taps, need_q8 ? d_df_q8_10240 : nullptr, d_df_ctx_h, n_tok, false);
        k_df_plain_rmsnorm_q8<<<n_tok, 256, 0, stream>>>(d_df_ctx_h, df_hnorm, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr);
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            // Rows 2048..2560 of df_layers[l].qkv are K[256] + V[256] = 512 rows!
            GMat kv_m = df_layers[l].qkv.slice_rows(2048, 512);
            matmul_iq(kv_m, d_df_ctx_h, need_q8 ? d_df_q8_2048 : nullptr, d_df_ctx_kv, n_tok, false);
            k_df_store_ctx_kv<<<dim3(n_tok, 2), 128, 0, stream>>>(
                d_df_ctx_kv, df_layers[l].k_norm, d_df_k_cache[l], d_df_v_cache[l], pos_ptr, base_pos_imm);
        }
        if (pos_ptr == nullptr) df_ctx_len = base_pos_imm + n_tok;
    }

    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm) {
        k_df_embed_block_iq<<<dim3(8, 8), 256, 0, stream>>>(d_df_anchor, d_embed, d_df_x);
        k_df_plain_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_x, df_layers[0].in_norm, d_df_xn, nullptr);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& dl = df_layers[l];
            GMat ac_m{reinterpret_cast<const uint8_t*>(dl.aconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(ac_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.aconv_base, d_df_c1, d_df_q8_2048, 0);

            matmul_iq(dl.qkv, d_df_c1, d_df_q8_2048, d_df_qkv, 8, false, true);
            k_df_attn_q8<<<dim3(8, 16), 128, 0, stream>>>(
                d_df_qkv, dl.q_norm, dl.k_norm, d_df_k_cache[l], d_df_v_cache[l], d_df_attn, ctx_len_ptr, ctx_len_imm);
            k_quantize_bf16_to_q8_1<<<dim3(8, 2048 / 128), 128, 0, stream>>>(d_df_attn, d_df_q8_2048, 2048);
            matmul_iq(dl.o, d_df_attn, d_df_q8_2048, d_df_o, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_o, d_df_coeffs, dl.aconv_base, d_df_c1, nullptr, 1);
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, dl.post_norm, d_df_xn, nullptr);

            GMat mc_m{reinterpret_cast<const uint8_t*>(dl.mconv_proj), GGML_TYPE_BF16, 512, 2048, 4096, 512*4096, false};
            matmul_iq(mc_m, d_df_xn, nullptr, d_df_coeffs, 8, false);
            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_xn, d_df_coeffs, dl.mconv_base, d_df_c1, d_df_q8_2048, 0);
            matmul_iq(dl.gu, d_df_c1, d_df_q8_2048, d_df_gu, 8, false, true);
            k_df_swiglu_6144_q8<<<dim3(8, 192), 32, 0, stream>>>(d_df_gu, d_df_q8_6144);
            matmul_iq(dl.dn, nullptr, d_df_q8_6144, d_df_dn, 8, false, true);

            k_df_grouped_conv_q8<<<8, 256, 0, stream>>>(d_df_dn, d_df_coeffs, dl.mconv_base, d_df_c1, nullptr, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? df_layers[l + 1].in_norm : df_norm;
            k_df_add_rmsnorm_q8<<<8, 256, 0, stream>>>(d_df_c1, d_df_x, next_n, d_df_xn, (l + 1 == DF_NUM_LAYERS) ? d_df_q8_2048 : nullptr);
        }

        // Wave 4: Coalesced INT8-TC DFlash2 Top-16 LM-Head (0.38 ms on Q4_0 copy, 0.58 ms on packed Q6_K!)
        if (d_df_lm_q4 != nullptr) {
            k_df_lmhead_topk16_stage1_packed<GGML_TYPE_Q4_0><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(
                d_df_lm_q4, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, d_ban_mask, d_ban_active);
        } else if (w_lm_head.is_s8tc) {
            #define CALL_DFLM_P(GT) k_df_lmhead_topk16_stage1_packed<GT><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, df_vocab_limit, d_ban_mask, d_ban_active)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_DFLM_P);
            #undef CALL_DFLM_P
        } else {
            switch (w_lm_head.gtype) {
                case GGML_TYPE_Q6_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q6_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q8_0:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q8_0>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q4_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q4_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_Q5_K:   k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_Q5_K>  <<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                case GGML_TYPE_IQ4_XS: k_df_lmhead_topk16_stage1_ggml<GGML_TYPE_IQ4_XS><<<DF_TOPK_BLOCKS_IQ, 128, 0, stream>>>(w_lm_head.ptr, d_df_q8_2048 + 64, d_df_part_v, d_df_part_i, w_lm_head.row_bytes, df_vocab_limit); break;
                default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
            }
        }
        k_df_lmhead_topk16_stage2_iq<<<7, 128, 0, stream>>>(d_df_part_v, d_df_part_i, d_df_top16_v, d_df_top16_i);

        GMat hp_m{reinterpret_cast<const uint8_t*>(df_sel_hproj), GGML_TYPE_BF16, 256, 2048, 4096, 256*4096, false};
        matmul_iq(hp_m, d_df_xn + HIDDEN_SIZE, nullptr, d_df_hproj, 7, false);
        k_df_selector_greedy_iq<<<1, 512, 0, stream>>>(
            d_df_anchor, d_df_top16_i, d_df_top16_v, d_df_hproj, d_df_pred_cb, d_df_succ_cb, d_df_block);
    }

    // ========================================================================
    // Capture CUDA Graphs for Zero-Overhead T=1/8/16/32/64 and DFlash2!
    // ========================================================================
    void capture_graphs() {
        auto clr = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        clr(graph_t1_dense);         clr(graph_t1_sparse);
        clr(graph_t8_dense);         clr(graph_t8_sparse);
        clr(graph_t16_dense);        clr(graph_t16_sparse);
        clr(graph_t32_dense);        clr(graph_t32_sparse);
        clr(graph_t64_dense);        clr(graph_t64_sparse);
        clr(graph_t128_dense);       clr(graph_t128_sparse);
        clr(graph_t256_dense);       clr(graph_t256_sparse);
        clr(graph_df_draft);
        clr(graph_df_verify_dense);  clr(graph_df_verify_sparse);
        for (int i = 0; i < 8; ++i) clr(graph_commit[i]);

        auto cap = [&](auto fn) -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ex = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            fn();
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return ex;
        };
        int64_t dummy[256];
        for (int i = 0; i < 256; ++i) dummy[i] = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, dummy, (size_t)max_verify_T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        forward_target_body(1, false, false, d_pos, 0, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        reset_state();

        graph_t1_dense  = cap([&]() { forward_target_body(1, false, false, d_pos, 0, true); });
        graph_t1_sparse = cap([&]() { forward_target_body(1, false, true,  d_pos, 0, true); });
        graph_t8_dense  = cap([&]() { forward_target_body(8, true,  false, d_pos, 0, true); });
        graph_t8_sparse = cap([&]() { forward_target_body(8, true,  true,  d_pos, 0, true); });
        if (max_verify_T >= 16) {
            graph_t16_dense  = cap([&]() { forward_target_body(16, true, false, d_pos, 0, true); });
            graph_t16_sparse = cap([&]() { forward_target_body(16, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 32) {
            graph_t32_dense  = cap([&]() { forward_target_body(32, true, false, d_pos, 0, true); });
            graph_t32_sparse = cap([&]() { forward_target_body(32, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 64) {
            graph_t64_dense  = cap([&]() { forward_target_body(64, true, false, d_pos, 0, true); });
            graph_t64_sparse = cap([&]() { forward_target_body(64, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 128) {
            graph_t128_dense  = cap([&]() { forward_target_body(128, true, false, d_pos, 0, true); });
            graph_t128_sparse = cap([&]() { forward_target_body(128, true, true,  d_pos, 0, true); });
        }
        if (max_verify_T >= 256) {
            graph_t256_dense  = cap([&]() { forward_target_body(256, true, false, d_pos, 0, true); });
            graph_t256_sparse = cap([&]() { forward_target_body(256, true, true,  d_pos, 0, true); });
        }
        if (has_dflash) {
            graph_df_draft = cap([&]() { dflash2_draft_body(d_df_ctx_len, 0); });
            graph_df_verify_dense = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                forward_target_body(8, true, false, d_pos, 0, true);
            });
            graph_df_verify_sparse = cap([&]() {
                dflash2_draft_body(d_df_ctx_len, 0);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
                forward_target_body(8, true, true, d_pos, 0, true);
            });
        }
        for (int n_acc = 1; n_acc <= 8; ++n_acc) {
            graph_commit[n_acc - 1] = cap([&, n_acc]() { commit_verify_state_body(n_acc, d_pos, 0); });
        }
        graphs_captured = true;
        printf("CUDA Graphs captured (T=1..%d dense+sparse, pf_chunk=%d, pf_batch=%d, commit[1..8]%s, df_vocab=%d)!\n",
               max_verify_T, pf_chunk, pf_batch, has_dflash ? ", DFlash2+Verify mega" : "", df_vocab_limit);
    }

    // ========================================================================
    // High-Level Prefill & Generation Loops (nospec, dflash2, hybrid, sampled!)
    // ========================================================================
    int64_t prefill(
        const std::vector<int64_t>& ids,
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::function<void(int, int)>& on_progress = nullptr,
        bool* was_cancelled = nullptr,
        KvHeadShield* shield = nullptr,
        bool skip_cache = false
    ) {
        const int N = (int)ids.size();
        const bool shield_active = (shield != nullptr && shield->active);
        const bool allow_cache = !shield_active && !skip_cache;
        const int last = (allow_cache && d_prefix) ? prefix_boundary(N, pf_chunk, has_dflash && !d_prefix_taps) : 0;
        const int first = first_checkpoint(last, pf_chunk, checkpoint_slots);
        const int capacity = tap_capacity(pf_chunk);
        const int matched = allow_cache
            ? prefix_match(prefix_ids, ids, history.slots ? pf_chunk : first_saved, last, pf_chunk)
            : 0;
        const int latest = last - capacity;
        if (shield_active) {
            cached_tokens = 0;
            cur_pos = 0;
            df_ctx_len = 0;
        } else if (!allow_cache) {
            reset_state();
            first_saved = 0;
        } else if (first_saved && matched >= first_saved) {
            const int hit = matched;
            copy_prefix_state(hit, true);
            cur_pos = cached_tokens = hit;
            df_ctx_len = 0;
            if (hit >= 2) {
                h_ple_prev[0] = ids[hit - 2];
                h_ple_prev[1] = ids[hit - 1];
            } else {
                h_ple_prev[0] = PLE_EOS_ID;
                h_ple_prev[1] = PLE_EOS_ID;
            }
            if (d_prefix_taps) {
                // Re-project exactly the same rows as a cold prefill. The draft
                // matmul path depends on the NEW first slice's length.
                for (int p = std::max(0, hit - DF_SLIDING_WIN); p < hit; p += pf_chunk) {
                    const auto slice = dflash_prefill_slice(N, p, pf_chunk);
                    if (slice.count) {
                        auto* taps = d_prefix_taps + size_t(p % capacity) * DF_TAP_WIDTH;
                        dflash2_commit_ctx(taps + slice.offset, slice.count, nullptr, slice.position);
                    }
                }
            }
            // A shorter request cannot recreate evicted checkpoints.
            first_saved = std::max(first_saved, first);
        } else if (const int idx = history.find(matched, latest); idx >= 0) {
            const int hit = history.positions[idx];
            copy_state(d_history + idx * checkpoint_bytes, true);
            cur_pos = cached_tokens = hit;
            df_ctx_len = 0;
            if (hit >= 2) {
                h_ple_prev[0] = ids[hit - 2];
                h_ple_prev[1] = ids[hit - 1];
            } else {
                h_ple_prev[0] = PLE_EOS_ID;
                h_ple_prev[1] = PLE_EOS_ID;
            }
            first_saved = first;
        } else {
            reset_state();
            first_saved = first;
        }
        if (allow_cache) history.discard_after(cached_tokens);
        if (prefill_trace) prefill_trace->resize((size_t)((N + pf_chunk - 1) / pf_chunk) * HC_DIM);
        for (int p = cached_tokens; p < N;) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                if (was_cancelled) *was_cancelled = true;
                if (!shield_active) invalidate_prefix_cache();
                reset_live_state();
                return -1;
            }
            const int B = prefill_rows(p, N, pf_chunk, pf_batch);
            bool is_last = (p + B == N);
            bool sparse  = (p + B > QSA_DENSE_END);
            if (shield && shield->active) shield->ensure_saved(p + B);
            if (ple_use_mmap) stage_ple_rows(ids.data() + p, B);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, ids.data() + p, B * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            const auto slice = dflash_prefill_slice(N, p, B);
            // All supported chunks divide the window. A full chunk therefore
            // fits contiguously, including when a hit advances the ring.
            const bool keep = allow_cache && d_prefix_taps && p >= last - capacity && p < last;
            forward_target_body(B, false, sparse, nullptr, p, is_last, keep || slice.count > 0);
            advance_host_ple_prev(ids.data() + p, B);
            if (keep) {
                CUDA_CHECK(cudaMemcpyAsync(d_prefix_taps + size_t(p % capacity) * DF_TAP_WIDTH,
                    d_df_taps, size_t(B) * DF_TAP_WIDTH * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (allow_cache && p + B >= first_saved && p + B <= last) copy_prefix_state(p + B, false);
            if (allow_cache) {
                if (const int idx = history.capture(p, p + B, N, latest); idx >= 0) {
                    copy_state(d_history + idx * checkpoint_bytes, false);
                    history.positions[idx] = p + B;
                }
            }
            if (prefill_trace) {
                for (int row = 0; row < B; row += pf_chunk) {
                    const int end = std::min(row + pf_chunk, B);
                    CUDA_CHECK(cudaMemcpyAsync(prefill_trace->data() + size_t((p + row) / pf_chunk) * HC_DIM,
                        d_normed + size_t(end - 1) * HC_DIM, HC_DIM * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToHost, stream));
                }
            }
            if (has_dflash && slice.count > 0) {
                // A window starting inside the chunk can overlap its destination
                // if compacted in-place. Read the aligned tap rows directly.
                dflash2_commit_ctx(d_df_taps + slice.offset, slice.count, nullptr, slice.position);
            }
            p += B;
            cur_pos = p;
            if (on_progress) on_progress(p, N);
        }
        if (allow_cache && last) prefix_ids.assign(ids.begin(), ids.begin() + last);
        int64_t next_tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            if (was_cancelled) *was_cancelled = true;
            return -1;
        }
        return next_tok;
    }

    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        std::string* finish_reason = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::function<void(int, int)>& on_progress = nullptr,
        const std::function<void(const int64_t*, int)>& on_tokens = nullptr,
        KvHeadShield* shield = nullptr,
        bool skip_cache = false
    ) {
        std::vector<int64_t> out;
        out.reserve(max_new);
        bool cancelled = false;
        double t0 = now_sec();
        int64_t tok = prefill(prompt_ids, cancel_flag, on_progress, &cancelled, shield, skip_cache);
        pf_sec = now_sec() - t0;
        if (cancelled || tok < 0) {
            if (finish_reason) *finish_reason = "cancelled";
            dec_sec = 1e-9;
            return out;
        }

        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (on_tokens) on_tokens(&tok, 1);
        if (is_stop(tok)) {
            if (finish_reason) *finish_reason = "stop";
            dec_sec = 1e-9;
            return out;
        }
        if (max_new <= 1 || cur_pos + 1 >= max_seq) {
            if (finish_reason) *finish_reason = "length";
            dec_sec = 1e-9;
            return out;
        }

        std::string reason = "length";
        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                reason = "cancelled";
                break;
            }
            if (shield && shield->active) shield->ensure_saved(cur_pos + 1);
            if (ple_use_mmap) stage_ple_rows(&tok, 1);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            cudaGraphExec_t g = (cur_pos + 1 > QSA_DENSE_END) ? graph_t1_sparse : graph_t1_dense;
            CUDA_CHECK(cudaGraphLaunch(g, stream));
            advance_host_ple_prev(&tok, 1);
            CUDA_CHECK(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cur_pos += 1;
            out.push_back(tok);
            if (on_tokens) on_tokens(&tok, 1);
            if (is_stop(tok)) {
                reason = "stop";
                break;
            }
        }
        dec_sec = now_sec() - td0;
        if (finish_reason) *finish_reason = reason;
        return out;
    }

    int64_t sample_from_q8(const q4iq::SamplingParams& params,
                           const std::vector<uint8_t>& seen_flags,
                           q4iq::Rng64& rng);

    std::vector<int64_t> generate_sampled(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, const q4iq::SamplingParams& params,
        double& pf_sec, double& dec_sec,
        std::string& finish_reason,
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::function<void(int, int)>& on_progress = nullptr,
        const std::function<void(const int64_t*, int)>& on_tokens = nullptr,
        KvHeadShield* shield = nullptr
    ) {
        std::vector<int64_t> out;
        out.reserve(max_new);
        bool cancelled = false;
        double t0 = now_sec();
        int64_t prefill_tok = prefill(prompt_ids, cancel_flag, on_progress, &cancelled, shield, params.no_cache);
        pf_sec = now_sec() - t0;
        if (cancelled || prefill_tok < 0) {
            finish_reason = "cancelled";
            dec_sec = 1e-9;
            return out;
        }

        std::vector<uint8_t> seen(VOCAB_SIZE, 0);
        if (params.repetition_penalty != 1.0f) {
            const size_t start = prompt_ids.size() > 256 ? prompt_ids.size() - 256 : 0;
            for (size_t i = start; i < prompt_ids.size(); ++i) {
                const int64_t id = prompt_ids[i];
                if (id >= 0 && id < VOCAB_SIZE) seen[static_cast<size_t>(id)] = 1;
            }
        }
        q4iq::Rng64 rng(params.seed);

        int64_t tok = sample_from_q8(params, seen, rng);
        if (tok >= 0 && tok < VOCAB_SIZE) seen[static_cast<size_t>(tok)] = 1;
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(tok);
        if (on_tokens) on_tokens(&tok, 1);
        if (is_stop(tok)) {
            finish_reason = "stop";
            dec_sec = 1e-9;
            return out;
        }
        if (max_new <= 1 || cur_pos + 1 >= max_seq) {
            finish_reason = "length";
            dec_sec = 1e-9;
            return out;
        }

        finish_reason = "length";
        double td0 = now_sec();
        while ((int)out.size() < max_new && cur_pos + 1 < max_seq) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                finish_reason = "cancelled";
                break;
            }
            if (shield && shield->active) shield->ensure_saved(cur_pos + 1);
            if (ple_use_mmap) stage_ple_rows(&tok, 1);
            CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, &tok, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            cudaGraphExec_t g = (cur_pos + 1 > QSA_DENSE_END) ? graph_t1_sparse : graph_t1_dense;
            CUDA_CHECK(cudaGraphLaunch(g, stream));
            advance_host_ple_prev(&tok, 1);
            tok = sample_from_q8(params, seen, rng);
            cur_pos += 1;
            if (tok >= 0 && tok < VOCAB_SIZE) seen[static_cast<size_t>(tok)] = 1;
            out.push_back(tok);
            if (on_tokens) on_tokens(&tok, 1);
            if (is_stop(tok)) {
                finish_reason = "stop";
                break;
            }
        }
        dec_sec = now_sec() - td0;
        return out;
    }

    // Commit exactly n_acc (1..128) verified tokens (read-only verify -> exact in-place GDN/PLE/QSA/DFlash2 commit!)
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm) {
        // Replay only the accepted prefix, with the same recurrence as verify.
        for (int gi = 0; gi < 30; ++gi) {
            int l = gi + gi / 3; // map 0..29 to the non-QSA layer index
            k_gdn_recurrence_iq<false><<<dim3(32, 16), 128, 0, stream>>>(
                d_gdn_qkvz_save[gi], d_gdn_ba_save[gi], layers[l].gdn_neg_A, layers[l].gdn_dt_bias,
                d_gdn_state[gi], d_gdn_state[gi], nullptr, nullptr, n_acc);
        }
        k_gdn_conv_commit_all30_any_iq<<<dim3(32, 30), 256, 0, stream>>>(d_gdn_conv_ptrs, d_gdn_preconv_ptrs, n_acc);
        k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(nullptr, nullptr, d_ple_gvn, w_ple_conv, d_ple_conv_state, n_acc, n_acc);
        k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, n_acc);
        for (int qi = 0; qi < NUM_QSA_LAYERS; ++qi) {
            k_qsa_idx_tail_commit<<<1, 128, 0, stream>>>(d_idx_tail[qi], d_idx_raw_save[qi], 128, 0, pos_ptr, base_pos_imm, n_acc);
        }
        if (has_dflash) dflash2_commit_ctx(d_df_taps, n_acc, pos_ptr, base_pos_imm);
    }

    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        std::string* finish_reason = nullptr,
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::function<void(int, int)>& on_progress = nullptr,
        const std::function<void(const int64_t*, int)>& on_tokens = nullptr,
        KvHeadShield* shield = nullptr,
        bool skip_cache = false,
        bool use_bridge = false,
        DraftMetrics* metrics = nullptr
    ) {
        std::vector<int64_t> out;
        out.reserve(max_new);
        bool cancelled = false;
        double t0 = now_sec();
        int64_t anchor = prefill(prompt_ids, cancel_flag, on_progress, &cancelled, shield, skip_cache);
        pf_sec = now_sec() - t0;
        if (cancelled || anchor < 0) {
            if (finish_reason) *finish_reason = "cancelled";
            dec_sec = 1e-9;
            avg_accept = 1.0;
            return out;
        }

        std::vector<int64_t> hist;
        hist.reserve(prompt_ids.size() + max_new);
        hist.insert(hist.end(), prompt_ids.begin(), prompt_ids.end());
        auto is_stop = [&](int64_t t) { return std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
        out.push_back(anchor);
        hist.push_back(anchor);
        if (on_tokens) on_tokens(&anchor, 1);
        if (is_stop(anchor)) {
            if (finish_reason) *finish_reason = "stop";
            dec_sec = 1e-9;
            avg_accept = 1.0;
            return out;
        }
        if (max_new <= 1 || cur_pos + 8 >= max_seq) {
            if (finish_reason) *finish_reason = "length";
            dec_sec = 1e-9;
            avg_accept = 1.0;
            return out;
        }

        // Wave 4.5: 4-gram Multi-Slot Context Match + AIMD Adaptive Window (8 -> 16 -> 32 -> 64)!
        // Zero regression on Prose/Code/JSON (starts at T=8, no 3-gram false triggers); 1,100-1,600+ tok/s on Code Edits!
        DraftIndex index;
        if (use_prompt_lookup) {
            for (int i = 3; i < (int)hist.size() - 1; ++i) index.insert(hist, i);
        }

        std::string reason = "length";
        double td0 = now_sec();
        int steps = 0, total_acc = 0;
        int pl_win = 8; // AIMD adaptive lookup window (8 -> 16 -> 32 -> 64 -> 128 on full accept!)
        int64_t draft_blk[256], verify_ids[256];

        // Lossless speculative telemetry accumulators (active only when telemetry_spec is enabled)
        int tel_df_steps = 0, tel_df_acc_sum = 0, tel_lk_steps = 0;
        int tel_accept_hist[9] = {0}; // [1..8] for n_acc=1..8, [0] for n_acc>8
        uint64_t tel_exp_sum = 0, tel_exp_samples = 0;
        uint64_t tel_exp_t8_sum = 0, tel_exp_t8_samples = 0;
        int tel_exp_min = NUM_EXPERTS + 1, tel_exp_max = 0;
        int h_verify_n_act[NUM_LAYERS];

        while ((int)out.size() < max_new && cur_pos + 8 < max_seq) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                reason = "cancelled";
                break;
            }
            int T = 8;
            bool got_lookup = false;
            if (use_prompt_lookup && hist.size() >= 4) {
                size_t hs = hist.size();
                int mpos = -1, best_ctx = -1, best_avail = 0;
                if (const auto* found = index.find(hist.data() + hs - 4)) {
                    const auto& ring = *found;
                    int cnt = std::min(4, ring.n);
                    for (int r = 0; r < cnt; ++r) {
                        int cand = ring.p[(ring.n - 1 - r) & 3]; // most recent first
                        if (cand < 3 || cand >= (int)hs - 1) continue;
                        if (hist[cand-3] != hist[hs-4] || hist[cand-2] != hist[hs-3] ||
                            hist[cand-1] != hist[hs-2] || hist[cand]   != hist[hs-1]) continue;
                        int avail = (int)hs - 1 - cand;
                        if (avail < 4) continue;
                        int ctx = 4;
                        while (ctx < 16 && cand - ctx >= 0 && (int)hs - 1 - ctx >= 0 &&
                               hist[cand - ctx] == hist[hs - 1 - ctx]) ctx++;
                        if (ctx > best_ctx || (ctx == best_ctx && avail > best_avail && best_avail < pl_win)) {
                            best_ctx = ctx; best_avail = avail; mpos = cand;
                        }
                    }
                }
                int avail = (mpos >= 0) ? ((int)hs - 1 - mpos) : 0;
                if (avail >= 4) {
                    int rem_new = max_new - (int)out.size();
                    // High-confidence verbatim block match (>=8 consecutive tokens matching source file) -> fast ramp!
                    if (best_ctx >= 8 && avail >= 32) pl_win = std::max(pl_win, std::min(32, max_verify_T));
                    if (best_ctx >= 12 && avail >= 128) pl_win = std::max(pl_win, std::min(128, max_verify_T));
                    int cap_win = std::min(pl_win, max_verify_T);
                    if      (cap_win >= 256 && avail >= 128 && rem_new >= 128 && cur_pos + 256 < max_seq) T = 256;
                    else if (cap_win >= 128 && avail >= 64  && rem_new >= 64  && cur_pos + 128 < max_seq) T = 128;
                    else if (cap_win >= 64  && avail >= 32 && rem_new >= 32 && cur_pos + 64  < max_seq) T = 64;
                    else if (cap_win >= 32  && avail >= 16 && rem_new >= 16 && cur_pos + 32  < max_seq) T = 32;
                    else if (cap_win >= 16  && avail >= 8  && rem_new >= 8  && cur_pos + 16  < max_seq) T = 16;
                    else T = 8;
                    draft_blk[0] = anchor;
                    for (int k = 1; k < T; ++k) {
                        draft_blk[k] = (k <= avail) ? hist[mpos + k] : hist[mpos + avail];
                    }
                    got_lookup = true;
                }
            }

            const int remaining = max_new - (int)out.size();
            const bool try_bridge = use_bridge && use_prompt_lookup && !got_lookup && remaining >= 8;
            DraftBridge bridge;
            CUDA_CHECK(cudaMemcpyAsync(d_pos, &cur_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
            if (!got_lookup) {
                if (!has_dflash) break;
                CUDA_CHECK(cudaMemcpyAsync(d_df_anchor, &anchor, sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_df_ctx_len, &df_ctx_len, sizeof(int), cudaMemcpyHostToDevice, stream));
                // UVA keeps the fused graph unless draft-conditioned lookup is requested.
                if (ple_use_mmap || try_bridge) {
                    CUDA_CHECK(cudaGraphLaunch(graph_df_draft, stream));
                    CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (try_bridge) {
                        if (metrics) ++metrics->bridge_attempts;
                        const int limit = std::min({max_verify_T, remaining, max_seq - cur_pos - 1});
                        bridge = extend_draft(index, hist, draft_blk, limit);
                        T = bridge.rows;
                    }
                }
            }
            // Protect the full chosen graph before it can overwrite a cached KV slab.
            if (shield && shield->active) shield->ensure_saved(cur_pos + T);
            const bool sparse = (cur_pos + T > QSA_DENSE_END);
            if (got_lookup || ple_use_mmap || try_bridge) {
                if (ple_use_mmap) stage_ple_rows(draft_blk, T);
                CUDA_CHECK(cudaMemcpyAsync(d_tok_ids, draft_blk, (size_t)T * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                cudaGraphExec_t g = nullptr;
                if      (T == 256) g = sparse ? graph_t256_sparse : graph_t256_dense;
                else if (T == 128) g = sparse ? graph_t128_sparse : graph_t128_dense;
                else if (T == 64)  g = sparse ? graph_t64_sparse  : graph_t64_dense;
                else if (T == 32)  g = sparse ? graph_t32_sparse  : graph_t32_dense;
                else if (T == 16)  g = sparse ? graph_t16_sparse  : graph_t16_dense;
                else               g = sparse ? graph_t8_sparse   : graph_t8_dense;
                CUDA_CHECK(cudaGraphLaunch(g, stream));
            } else {
                CUDA_CHECK(cudaGraphLaunch(sparse ? graph_df_verify_sparse : graph_df_verify_dense, stream));
                CUDA_CHECK(cudaMemcpyAsync(draft_blk, d_df_block, 8 * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(verify_ids, d_out_ids, (size_t)T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int matched = matched_proposals(draft_blk, verify_ids, T);
            int n_acc = 1 + matched;  // pending root + exact prefix; exclude the target correction
            if (bridge.width) {
                for (int k = 0; k < n_acc; ++k) {
                    if (is_stop(verify_ids[k])) { n_acc = k + 1; break; }
                }
            }
            if (got_lookup) {
                if (n_acc == T)          pl_win = std::min(max_verify_T, pl_win * 2);
                else if (n_acc * 2 < T)  pl_win = std::max(8, pl_win / 2);
            } else {
                pl_win = 8;
            }
            if (n_acc <= 8) {
                CUDA_CHECK(cudaGraphLaunch(graph_commit[n_acc - 1], stream));
            } else {
                commit_verify_state_body(n_acc, d_pos, 0);
            }
            advance_host_ple_prev(draft_blk, n_acc);
            cur_pos += n_acc;
            if (has_dflash) df_ctx_len = cur_pos;
            steps++;
            total_acc += n_acc;
            if (telemetry_spec) {
                if (got_lookup) {
                    tel_lk_steps++;
                } else {
                    tel_df_steps++;
                    tel_df_acc_sum += n_acc;
                }
                tel_accept_hist[(n_acc >= 1 && n_acc <= 8) ? n_acc : 0]++;
                if (d_verify_n_act != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(h_verify_n_act, d_verify_n_act,
                                               NUM_LAYERS * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int l = 0; l < NUM_LAYERS; ++l) {
                        int u = h_verify_n_act[l];
                        tel_exp_sum += (uint64_t)u;
                        tel_exp_samples++;
                        if (T == 8) {
                            tel_exp_t8_sum += (uint64_t)u;
                            tel_exp_t8_samples++;
                        }
                        if (u < tel_exp_min) tel_exp_min = u;
                        if (u > tel_exp_max) tel_exp_max = u;
                    }
                }
            }

            const size_t prev_sz = out.size();
            bool stopped = false;
            for (int k = 0; k < n_acc && (int)out.size() < max_new; ++k) {
                int64_t tok = verify_ids[k];
                out.push_back(tok);
                hist.push_back(tok);
                if (use_prompt_lookup && hist.size() >= 5) index.insert(hist, (int)hist.size() - 2);
                if (is_stop(tok)) { stopped = true; reason = "stop"; break; }
            }
            if (metrics) metrics->record(T, got_lookup, bridge, matched, (int)(out.size() - prev_sz));
            if (on_tokens && out.size() > prev_sz) {
                on_tokens(out.data() + prev_sz, (int)(out.size() - prev_sz));
            }
            if (stopped) break;
            anchor = verify_ids[n_acc - 1];
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dec_sec = now_sec() - td0;
        avg_accept = (steps > 0) ? ((double)total_acc / steps) : 1.0;
        if (telemetry_spec) {
            const double df_avg = (tel_df_steps > 0) ? ((double)tel_df_acc_sum / tel_df_steps) : 0.0;
            const double exp_mean = (tel_exp_samples > 0) ? ((double)tel_exp_sum / tel_exp_samples) : 0.0;
            const double exp_t8_mean = (tel_exp_t8_samples > 0) ? ((double)tel_exp_t8_sum / tel_exp_t8_samples) : 0.0;
            const int exp_min = (tel_exp_samples > 0) ? tel_exp_min : 0;
            fprintf(stderr,
                    "[TELEMETRY_SPEC] prompt_len=%zu out_tokens=%zu steps=%d avg_accept=%.3f "
                    "dflash_steps=%d dflash_avg_accept=%.3f lookup_steps=%d "
                    "accept_hist_1to8=%d,%d,%d,%d,%d,%d,%d,%d accept_gt8=%d "
                    "unique_experts_mean=%.2f/%d unique_experts_t8_mean=%.2f/%d "
                    "unique_experts_min=%d unique_experts_max=%d\n",
                    prompt_ids.size(), out.size(), steps, avg_accept,
                    tel_df_steps, df_avg, tel_lk_steps,
                    tel_accept_hist[1], tel_accept_hist[2], tel_accept_hist[3], tel_accept_hist[4],
                    tel_accept_hist[5], tel_accept_hist[6], tel_accept_hist[7], tel_accept_hist[8],
                    tel_accept_hist[0],
                    exp_mean, NUM_EXPERTS, exp_t8_mean, NUM_EXPERTS,
                    exp_min, tel_exp_max);
            fflush(stderr);
        }
        if (finish_reason) *finish_reason = reason;
        return out;
    }
};

__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

__global__ void __launch_bounds__(32) k_record_verify_n_act(
    const int* __restrict__ n_act, int* __restrict__ dst
) {
    if (threadIdx.x == 0) *dst = *n_act;
}

void Qwen4IQEngine::launch_record_verify_n_act(int layer) {
    k_record_verify_n_act<<<1, 1, 0, stream>>>(d_n_act, d_verify_n_act + layer);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    matmul_iq(w_out_hc_down, norm_src, nullptr, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    matmul_iq(w_out_hc_up, d_hc_down, nullptr, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, d_q8_2048);

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    constexpr int lm_parts = 492;
    if (w_lm_head.is_s8tc) {
        auto launch_lm_p = [&](auto bt_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            int gy = (lm_B + BT * 8 - 1) / (BT * 8);
            #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B, d_ban_mask, d_ban_active)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
            #undef CALL_LMP
        };
        if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
        else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
        else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
        else                 launch_lm_p(std::integral_constant<int, 8>{});
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1, d_ban_mask, d_ban_active); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B, d_ban_mask, d_ban_active); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B, d_ban_mask, d_ban_active); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

int64_t Qwen4IQEngine::sample_from_q8(const q4iq::SamplingParams& params,
                                      const std::vector<uint8_t>& seen_flags,
                                      q4iq::Rng64& rng) {
    if (!d_logits_1row) {
        CUDA_CHECK(cudaMalloc(&d_logits_1row, static_cast<size_t>(VOCAB_SIZE) * sizeof(float)));
        CUDA_CHECK(cudaHostAlloc(&h_logits_1row, static_cast<size_t>(VOCAB_SIZE) * sizeof(float), cudaHostAllocDefault));
    }
    if (w_lm_head.is_s8tc) {
        constexpr int lm_parts = 492;
        #define CALL_LML1(GT) k_lmhead_packed_logits1<GT><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_logits_1row, d_ban_mask, d_ban_active)
        DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LML1);
        #undef CALL_LML1
        CUDA_CHECK(cudaMemcpyAsync(h_logits_1row, d_logits_1row,
                                   static_cast<size_t>(VOCAB_SIZE) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return q4iq::sample_logits_cpu(
            h_logits_1row, VOCAB_SIZE, params,
            h_ban_mask.empty() ? nullptr : h_ban_mask.data(),
            seen_flags, rng);
    }
    int64_t greedy_tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&greedy_tok, d_out_ids, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return greedy_tok;
}

// ============================================================================
// CLI Driver
// ============================================================================
static std::vector<int64_t> parse_i64_csv(const std::string& s) {
    std::vector<int64_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) v.push_back(std::stoll(item));
    }
    return v;
}

static void print_usage(const char* prog) {
    printf(
        "Usage: %s [options]\n"
        "Options:\n"
        "  -h, --help                     Show this help message and exit (no GPU init)\n"
        "  --model <path>                 Path to .q4iq model weights\n"
        "  --ple-gguf <path>              Path to PLE n-gram GGUF table\n"
        "  --ple-io <uva|mmap>            PLE table I/O mode (default: uva)\n"
        "  --dflash <path>                Path to DFlash2 drafter weights\n"
        "  --df-vocab <N>                 DFlash2 vocab limit\n"
        "  --kv <auto|bf16|int8|int4>     KV cache precision (default: auto; supports int4)\n"
        "  --max-seq <N>                  Maximum sequence length (default: 65536)\n"
        "  --max-new <N>                  Maximum new tokens to generate (default: 128)\n"
        "  --mode <both|nospec|dflash2|hybrid|hybrid-both|serve>\n"
        "  --ids <csv>                    Prompt token IDs (comma-separated)\n"
        "  --ids-list <semi-csv>          Multiple prompts (semicolon-separated)\n"
        "  --ids-file, --prompts-file <p> File with one CSV prompt per line\n"
        "  --stop-ids <csv>               Stop token IDs\n"
        "  --cvec <path>                  Optional control vector path\n"
        "  --cvec-scale <f>               Control vector scale (default: 1.0)\n"
        "  --expert-profile <path>        Hot expert profile (.q4ep)\n"
        "  --dump-expert-profile <path>   Record and dump expert profile\n"
        "  --ban-mask <path>              Token ban mask file\n"
        "  --ban-cjk                      Enable CJK ban mask\n"
        "  --prefix-cache-min-tokens <N>  Minimum tokens for prefix cache (default: 4096)\n"
        "  --no-prefix-cache              Disable prefix cache\n"
        "  --no-wy                        Disable WY prefill optimization\n"
        "  --profile-step                 Profile single-step latency\n"
        "  --vram-reserve-mb <N>          VRAM reserve in MiB (default: 384)\n"
        "  --force-vram-mb <N>            Force VRAM cap in MiB (default: 0)\n"
        "  --telemetry-spec               Enable lossless DFlash2 + MoE verify telemetry on stderr\n"
        "                                 (also enabled via env QWEN4_TELEMETRY_SPEC=1; off by default)\n",
        prog
    );
}

int main(int argc, char** argv) {
    std::string model_path   = "models/qwen4_iq.q4iq";
    std::string ple_path     = "models/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf";
    std::string dflash_path  = "";
    std::string cvec_path    = "";
    std::string exp_prof     = "";
    std::string dump_prof    = "";
    std::string mode         = "both";
    bool prefix_cache = true;
    std::string ids_str      = "151644,872,198,9707,151645,198,151644,77091,198";
    std::string ids_list_str = "";
    std::string ids_file     = "";
    std::string stop_str     = "248046,248044";
    int max_seq = 65536, max_new = 128, kv_mode = -1, vram_res = 384, force_vram = 0, df_vocab = VOCAB_SIZE;
    int prefix_cache_min_tokens = 4096;
    std::string ple_io = "uva";
    std::string ban_mask_path = "";
    float cvec_scale = 1.0f;
    bool profile_step = false;
    bool no_wy = false;
    bool ban_cjk_cli = false;
    const char* tel_env = std::getenv("QWEN4_TELEMETRY_SPEC");
    bool telemetry_spec = (tel_env != nullptr && std::strcmp(tel_env, "1") == 0);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--model")           model_path   = next();
        else if (a == "--telemetry-spec")  telemetry_spec = true;
        else if (a == "--ple-gguf")        ple_path     = next();
        else if (a == "--ple-io")          ple_io       = next();
        else if (a == "--dflash")          dflash_path  = next();
        else if (a == "--df-vocab")        df_vocab     = std::stoi(next());
        else if (a == "--ban-mask")        ban_mask_path = next();
        else if (a == "--ban-cjk")         ban_cjk_cli  = true;
        else if (a == "--prefix-cache-min-tokens") prefix_cache_min_tokens = std::stoi(next());
        else if (a == "--cvec")            cvec_path    = next();
        else if (a == "--cvec-scale")      cvec_scale   = std::stof(next());
        else if (a == "--expert-profile")  exp_prof     = next();
        else if (a == "--dump-expert-profile") dump_prof = next();
        else if (a == "--profile-step")    profile_step = true;
        else if (a == "--no-wy")           no_wy        = true;
        else if (a == "--no-prefix-cache") prefix_cache = false;
        else if (a == "--mode")            mode         = next();
        else if (a == "--ids")             ids_str      = next();
        else if (a == "--ids-list")        ids_list_str = next();
        else if (a == "--ids-file" || a == "--prompts-file") ids_file = next();
        else if (a == "--quiet")           { /* accepted for eval_accuracy.py compatibility */ }
        else if (a == "--stop-ids")        stop_str     = next();
        else if (a == "--max-seq")         max_seq      = std::stoi(next());
        else if (a == "--max-new")         max_new      = std::stoi(next());
        else if (a == "--vram-reserve-mb") vram_res     = std::stoi(next());
        else if (a == "--force-vram-mb")   force_vram   = std::stoi(next());
        else if (a == "--kv") {
            std::string km = next();
            if      (km == "bf16") kv_mode = 0;
            else if (km == "int8") kv_mode = 1;
            else if (km == "int4") kv_mode = 2;
            else                   kv_mode = -1;
        }
    }
    if (ple_io != "uva" && ple_io != "mmap") {
        fprintf(stderr, "Invalid --ple-io '%s' (expected uva or mmap)\n", ple_io.c_str());
        return 1;
    }

    Qwen4IQEngine eng;
    eng.df_vocab_limit = df_vocab;
    eng.disable_wy = no_wy;
    eng.ple_use_mmap = (ple_io == "mmap");
    eng.prefix_cache_min_tokens = std::max(0, prefix_cache_min_tokens);
    eng.ban_mask_path = ban_mask_path;
    eng.telemetry_spec = telemetry_spec;
    eng.init(model_path, ple_path, dflash_path, cvec_path, exp_prof, max_seq, kv_mode, vram_res, force_vram, cvec_scale);
    if (ban_cjk_cli) eng.set_ban_active(true);
    if (!dump_prof.empty()) eng.enable_expert_profiler();
    if (profile_step) eng.profile_step_latency();

    std::vector<std::vector<int64_t>> prompts;
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) { fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return 1; }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty()) prompts.push_back(parse_i64_csv(line));
        }
    } else if (!ids_list_str.empty()) {
        std::stringstream ss(ids_list_str);
        std::string item;
        while (std::getline(ss, item, ';')) {
            if (!item.empty()) prompts.push_back(parse_i64_csv(item));
        }
    } else {
        prompts.push_back(parse_i64_csv(ids_str));
    }
    auto stop_ids = parse_i64_csv(stop_str);

    if (mode == "serve") {
        // Per-process SREQ default. An explicit bridge=0/1 always wins.
        const char* bridge_env = std::getenv("PPROYECT_DRAFT_BRIDGE");
        const bool bridge_default = bridge_env && std::strcmp(bridge_env, "1") == 0;
        if (prefix_cache && dump_prof.empty()) {
            eng.enable_prefix_cache((size_t)std::max(0, vram_res) << 20, force_vram);
        }
        printf("READY\n");
        fflush(stdout);

        struct PendingCmd {
            bool is_stream = false;
            std::string line;
        };
        std::mutex mu;
        std::condition_variable cv;
        std::deque<PendingCmd> queue;
        std::unordered_set<uint64_t> cancelled_ids;
        std::atomic<bool> cancel_flag{false};
        bool stdin_eof = false;
        bool quit_requested = false;
        bool request_active = false;
        uint64_t active_req_id = 0;
        bool cancel_all_pending = false;

        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                if (line == "QUIT") {
                    std::lock_guard<std::mutex> lk(mu);
                    quit_requested = true;
                    cancel_flag.store(true, std::memory_order_relaxed);
                    cv.notify_all();
                    break;
                }
                uint64_t cid = 0;
                bool has_id = false;
                if (q4iq::parse_cancel_request(line, cid, has_id)) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!has_id) {
                        if (request_active) cancel_flag.store(true, std::memory_order_relaxed);
                        cancel_all_pending = true;
                    } else {
                        if (request_active && active_req_id == cid) {
                            cancel_flag.store(true, std::memory_order_relaxed);
                        } else {
                            cancelled_ids.insert(cid);
                        }
                    }
                    continue;
                }
                if (line.rfind("REQ ", 0) == 0 || line.rfind("SREQ ", 0) == 0) {
                    std::lock_guard<std::mutex> lk(mu);
                    queue.push_back({line[0] == 'S', std::move(line)});
                    cv.notify_one();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            stdin_eof = true;
            cv.notify_all();
        });

        for (;;) {
            PendingCmd cmd;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !queue.empty() || quit_requested || stdin_eof; });
                if (quit_requested || (stdin_eof && queue.empty())) break;
                cmd = std::move(queue.front());
                queue.pop_front();
            }

            if (!cmd.is_stream) {
                int req_max = 0;
                std::vector<int64_t> pr;
                if (const char* error = q4iq::parse_request(cmd.line, max_seq, VOCAB_SIZE, eng.has_dflash, req_max, pr)) {
                    printf("ERR %s\n", error);
                    fflush(stdout);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    request_active = true;
                    active_req_id = 0;
                    cancel_flag.store(false, std::memory_order_relaxed);
                }
                eng.set_ban_active(ban_cjk_cli);
                double pf_s = 0, dec_s = 0, avg_acc = 1.0;
                std::vector<int64_t> out = eng.has_dflash
                    ? eng.generate_spec(pr, req_max, stop_ids, true, pf_s, dec_s, avg_acc)
                    : eng.generate_nospec(pr, req_max, stop_ids, pf_s, dec_s);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    request_active = false;
                    active_req_id = 0;
                    cancel_all_pending = false;
                }
                double dec_tps = (out.size() > 1 && dec_s > 0) ? ((out.size() - 1) / dec_s) : 0.0;
                const size_t evaluated = pr.size() - eng.cached_tokens;
                fprintf(stderr, "[SERVE] prompt=%zu out=%zu | %.1f tok/s | avg_accept=%.2f | pf=%.1f tok/s"
                        " | cached=%d evaluated=%zu prefill_ms=%.3f\n",
                        pr.size(), out.size(), dec_tps, avg_acc, pf_s > 0 ? evaluated / pf_s : 0.0,
                        eng.cached_tokens, evaluated, 1000.0 * pf_s);
                printf("OUT ");
                for (size_t k = 0; k < out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)out[k]);
                printf("\n");
                fflush(stdout);
                continue;
            }

            q4iq::StreamRequest sreq;
            if (const char* error = q4iq::parse_stream_request(cmd.line, max_seq, VOCAB_SIZE, eng.has_dflash, sreq)) {
                printf("ERR %llu %s\n", (unsigned long long)sreq.req_id, error);
                fflush(stdout);
                continue;
            }
            bool pre_cancelled = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (cancel_all_pending || cancelled_ids.erase(sreq.req_id) > 0) {
                    pre_cancelled = true;
                    cancel_all_pending = false;
                } else {
                    request_active = true;
                    active_req_id = sreq.req_id;
                    cancel_flag.store(false, std::memory_order_relaxed);
                }
            }
            DraftMetrics metrics;
            const bool speculative = eng.has_dflash && !sreq.params.needs_logits_sampler();
            const bool bridge_enabled = sreq.params.bridge_enabled(speculative, bridge_default);
            if (pre_cancelled) {
                if (sreq.params.metrics) metrics.print(sreq.req_id, bridge_enabled, 0, 0, 0, 0, 0);
                printf("END %llu cancelled 0 0 0.000 0.0 1.00\n", (unsigned long long)sreq.req_id);
                fflush(stdout);
                continue;
            }

            // Allow independent cold trajectories while saving this request's new checkpoints.
            if (sreq.params.reset) eng.invalidate_prefix_cache();
            const int effective_matched = eng.has_prefix_cache_hit(sreq.ids) ? (int)sreq.ids.size() : 0;
            const bool do_shield = prefix_cache && q4iq::should_shield_probe(
                (int)eng.prefix_ids.size(), eng.prefix_cache_min_tokens,
                effective_matched, (int)sreq.ids.size(), sreq.params.no_cache);

            Qwen4IQEngine::KvHeadShield shield(eng);
            if (do_shield) {
                shield.begin((int)sreq.ids.size());
            }

            eng.set_ban_active(sreq.params.ban_cjk || ban_cjk_cli);
            // Preserve actual progress even if cancellation resets the engine's live state.
            int cached = 0, evaluated_rows = 0;
            auto on_progress = [&](int done, int total) {
                cached = eng.cached_tokens;
                evaluated_rows = done - cached;
                printf("PRG %llu %d %d\n", (unsigned long long)sreq.req_id, done, total);
                fflush(stdout);
            };
            auto on_tokens = [&](const int64_t* toks, int n) {
                if (n <= 0) return;
                printf("TOK %llu ", (unsigned long long)sreq.req_id);
                for (int k = 0; k < n; ++k) printf("%s%lld", k ? "," : "", (long long)toks[k]);
                printf("\n");
                fflush(stdout);
            };

            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            std::string finish_reason = "length";
            std::vector<int64_t> out;
            if (sreq.params.needs_logits_sampler()) {
                out = eng.generate_sampled(
                    sreq.ids, sreq.max_new, stop_ids, sreq.params, pf_s, dec_s, finish_reason,
                    &cancel_flag, on_progress, on_tokens, shield.active ? &shield : nullptr);
            } else if (eng.has_dflash) {
                out = eng.generate_spec(
                    sreq.ids, sreq.max_new, stop_ids, true, pf_s, dec_s, avg_acc, &finish_reason,
                    &cancel_flag, on_progress, on_tokens, shield.active ? &shield : nullptr,
                    sreq.params.no_cache, bridge_enabled, sreq.params.metrics ? &metrics : nullptr);
            } else {
                out = eng.generate_nospec(
                    sreq.ids, sreq.max_new, stop_ids, pf_s, dec_s, &finish_reason,
                    &cancel_flag, on_progress, on_tokens, shield.active ? &shield : nullptr, sreq.params.no_cache);
            }

            const bool was_shielded = shield.active;
            const int saved_shield_toks = shield.saved_toks;
            const int req_cached = eng.cached_tokens;
            const size_t evaluated = sreq.ids.size() - (size_t)std::max(0, req_cached);
            const double dec_tps = (out.size() > 1 && dec_s > 0) ? ((out.size() - 1) / dec_s) : 0.0;
            shield.end();

            {
                std::lock_guard<std::mutex> lk(mu);
                request_active = false;
                active_req_id = 0;
                cancel_all_pending = false;
            }
            fprintf(stderr, "[SERVE] id=%llu mode=%s prompt=%zu out=%zu | %.1f tok/s | avg_accept=%.2f | pf=%.1f tok/s"
                    " | cached=%d evaluated=%zu prefill_ms=%.3f | end=%s%s\n",
                    (unsigned long long)sreq.req_id,
                    sreq.params.needs_logits_sampler() ? "sampled" : (eng.has_dflash ? "spec" : "nospec"),
                    sreq.ids.size(), out.size(), dec_tps, avg_acc, pf_s > 0 ? evaluated / pf_s : 0.0,
                    req_cached, evaluated, 1000.0 * pf_s, finish_reason.c_str(),
                    was_shielded ? (" | shield=" + std::to_string(saved_shield_toks)).c_str() : "");
            if (sreq.params.metrics) {
                if (!speculative && !out.empty()) metrics.verify_tokens = (int)out.size() - 1;
                metrics.print(sreq.req_id, bridge_enabled, cached, evaluated_rows, (int)out.size(),
                              pf_s, dec_s, was_shielded, saved_shield_toks);
            }
            printf("END %llu %s %d %zu %.3f %.1f %.2f\n",
                   (unsigned long long)sreq.req_id, finish_reason.c_str(),
                   req_cached, evaluated, 1000.0 * pf_s, dec_tps, avg_acc);
            fflush(stdout);
        }
        if (reader.joinable()) reader.join();
        return 0;
    }

    // The default "both" historically runs just the target without --dflash.
    const bool paired = (mode == "both" && eng.has_dflash) || mode == "hybrid-both";
    if (paired && (!eng.has_dflash || prompts.empty())) {
        fprintf(stderr, "Parity requires a drafter and at least one prompt.\n");
        return 1;
    }
    bool failed = false;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto& pr = prompts[pi];
        printf("=== PROMPT_IDX %zu (%zu tokens) ===\n", pi, pr.size());
        std::vector<int64_t> ns_out, df_out;
        std::vector<uint16_t> ns_trace, df_trace;
        if (paired) eng.prefill_trace = &ns_trace;
        if (mode == "nospec" || mode == "both" || mode == "hybrid-both") {
            double pf_s = 0, dec_s = 0;
            ns_out = eng.generate_nospec(pr, max_new, stop_ids, pf_s, dec_s);
            double dec_tps = (ns_out.size() > 1) ? ((ns_out.size() - 1) / dec_s) : 0.0;
            printf("[NOSPEC]  %zu tokens | %.1f tok/s | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   ns_out.size(), dec_tps, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, ns_out.size()); ++k) printf(" %lld", (long long)ns_out[k]);
            printf("\nALL_NOSPEC_IDS:");
            for (size_t k = 0; k < ns_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)ns_out[k]);
            printf("\n");
        }
        if ((mode == "dflash2" || mode == "hybrid" || mode == "both" || mode == "hybrid-both") && eng.has_dflash) {
            double pf_s = 0, dec_s = 0, avg_acc = 1.0;
            bool use_pl = (mode == "hybrid" || mode == "hybrid-both");
            if (paired) eng.prefill_trace = &df_trace;
            df_out = eng.generate_spec(pr, max_new, stop_ids, use_pl, pf_s, dec_s, avg_acc);
            double dec_tps = (df_out.size() > 1) ? ((df_out.size() - 1) / dec_s) : 0.0;
            printf("[%s] %zu tokens | %.1f tok/s | avg_accept=%.3f | prefill=%.1f tok/s (ttft=%.3fs) | first 16 ids:",
                   use_pl ? "HYBRID" : "DFLASH2", df_out.size(), dec_tps, avg_acc, pr.size() / pf_s, pf_s);
            for (size_t k = 0; k < std::min<size_t>(16, df_out.size()); ++k) printf(" %lld", (long long)df_out[k]);
            printf("\nALL_DFLASH2_IDS:");
            for (size_t k = 0; k < df_out.size(); ++k) printf("%s%lld", k ? "," : "", (long long)df_out[k]);
            printf("\n");
        }
        if (paired) {
            eng.prefill_trace = nullptr;
            size_t common = 0;
            while (common < std::min(ns_trace.size(), df_trace.size()) && ns_trace[common] == df_trace[common]) ++common;
            printf("[PREFILL] %zu/%zu chunk ends identical\n", common / HC_DIM, ns_trace.size() / HC_DIM);
            failed |= common != ns_trace.size() || common != df_trace.size();
            const size_t n = std::min(ns_out.size(), df_out.size());
            size_t match = 0;
            while (match < n && ns_out[match] == df_out[match]) match++;
            const bool same = n > 0 && match == n && ns_out.size() == df_out.size();
            failed |= !same;
            printf("[PARITY]  %zu/%zu exact match (%s)\n", match, std::max(ns_out.size(), df_out.size()),
                   same ? "0-DIFF PASS" : "DIFF");
        }
        fflush(stdout);
    }
    if (!dump_prof.empty()) eng.dump_expert_profile(dump_prof);
    return failed ? 2 : 0;
}
