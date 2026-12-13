#pragma once
// Included in namespace q4iq after warp_reduce_max. Keep the same positive
// bins and division as k_qsa_topk_512grp_iq, including ties in bin zero.
__device__ __forceinline__ int qsa_bin(float x, float scale) {
    return x > 0.f ? min(255, max(1, int(x * scale))) : 0;
}

__device__ __forceinline__ int qsa_scan(int x) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, i);
        if ((threadIdx.x & 31) >= i) x += y;
    }
    return x;
}

// Inclusive suffix sum of 256 bins, by the first eight warps.
__device__ __forceinline__ int qsa_suffix(int x, int *scratch) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid < 256) {
        #pragma unroll
        for (int i = 1; i < 32; i <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, x, i);
            if (lane + i < 32) x += y;
        }
        if (!lane) scratch[w] = x;
    }
    __syncthreads();
    int rest = 0;
    #pragma unroll
    for (int j = 1; j < 8; ++j) rest += j > w ? scratch[j] : 0;
    return x + rest;
}

template<int NW>
__device__ __forceinline__ float qsa_row_max(const float *p, int lo, int hi) {
    __shared__ float mx[NW];
    const int tid = threadIdx.x;
    float x = 0.f;
    #pragma unroll 4
    for (int i = lo + tid; i < hi; i += NW * 32) x = fmaxf(x, p[i]);
    x = warp_reduce_max(x);
    if (!(tid & 31)) mx[tid >> 5] = x;
    __syncthreads();
    return warp_reduce_max((tid & 31) < NW ? mx[tid & 31] : 0.f);
}

// For each contiguous range, include all scores above the threshold and
// just the earliest equal scores. Each lane represents a range of indices.
__device__ __forceinline__ int2 qsa_offsets(int above, int tied, int quota, int start) {
    const int a = qsa_scan(above);
    const int t = qsa_scan(tied);
    const int prev = t - tied;
    return make_int2(start + a - above + min(prev, quota), max(0, min(quota - prev, tied)));
}

template<int S>
__device__ __forceinline__ int qsa_segment_size(int n) {
    return ((n + S * 32 - 1) / (S * 32)) * 32;
}

// Temporary storage per row of scores. CDF means #items with bin >= k.
template<int S>
struct QsaParts {
    float part_max[S], scale;
    int cdf[S][256];
    int2 place[S];
    int cutoff;
};

template<int S, int NW>
__global__ void k_qsa_partial_max(const float* __restrict__ scores, QsaParts<S> *parts,
        const int *base, int imm, int stride) {
    const int row = blockIdx.y, s = blockIdx.x;
    const int n = ((base ? *base : 0) + imm + row + 1) >> 2;
    const int len = qsa_segment_size<S>(n);
    const float mx = qsa_row_max<NW>(scores + (size_t)row * stride, len * s, min(n, len * (s + 1)));
    if (threadIdx.x == 0) parts[row].part_max[s] = mx;
}

template<int S, int NW>
__global__ void k_qsa_partial_cdf(const float* __restrict__ scores, QsaParts<S> *parts,
        const int *base, int imm, int stride) {
    const int row = blockIdx.y, s = blockIdx.x, tid = threadIdx.x;
    const int n = ((base ? *base : 0) + imm + row + 1) >> 2;
    const int len = qsa_segment_size<S>(n), hi = min(n, len * (s + 1));
    const float *p = scores + (size_t)row * stride;
    __shared__ int hist[256], scratch[8];
    const float mx = warp_reduce_max((tid & 31) < S ? parts[row].part_max[tid & 31] : 0.f);
    const float scale = mx > 1e-12f ? 255.0f / mx : 0.f;
    if (!tid && !s) parts[row].scale = scale;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    #pragma unroll 4
    for (int i = len * s + tid; i < hi; i += NW * 32) {
        float v = p[i];
        if (v > 0.f) atomicAdd(&hist[qsa_bin(v, scale)], 1);
    }
    __syncthreads();
    const int c = qsa_suffix(tid < 256 ? hist[tid] : 0, scratch);
    if (tid < 256) parts[row].cdf[s][tid] = tid ? c : max(0, hi - len * s);
}

template<int S>
__global__ void k_qsa_partial_rank(QsaParts<S> *parts) {
    const int row = blockIdx.x, tid = threadIdx.x;
    auto &p = parts[row];
    int acc = 0;
    #pragma unroll
    for (int j = 0; j < S; ++j) acc += p.cdf[j][tid];
    __shared__ int warp_top[8];
    const unsigned mask = __ballot_sync(0xffffffffu, acc >= 512);
    if (!(tid & 31)) warp_top[tid >> 5] = mask ? (tid + 31 - __clz(mask)) : 0;
    __syncthreads();
    if (tid < 32) {
        const int tb = __reduce_max_sync(0xffffffffu, tid < 8 ? warp_top[tid] : 0);
        if (!tid) p.cutoff = tb;
        const int gt = tid < S && tb < 255 ? p.cdf[tid][tb + 1] : 0;
        const int eq = tid < S ? p.cdf[tid][tb] - gt : 0;
        const int quota = 512 - __reduce_add_sync(0xffffffffu, gt);
        const int2 place = qsa_offsets(gt, eq, quota, 0);
        if (tid < S) p.place[tid] = place;
    }
}

// At most 32 ballots per warp. Each lane keeps both masks for its own
// contiguous 32-score range, so no second read of the scores is needed.
template<int S, int NW>
__global__ void k_qsa_partial_emit(const float* __restrict__ scores, int* __restrict__ out,
        const QsaParts<S> *parts, const int *base, int imm, int stride) {
    const int row = blockIdx.y, s = blockIdx.x, tid = threadIdx.x;
    const int lane = tid & 31, w = tid >> 5;
    const int n = ((base ? *base : 0) + imm + row + 1) >> 2;
    int *dst = out + (size_t)row * 512;
    if (n <= 512) {
        if (!s) for (int i = tid; i < 512; i += NW * 32) dst[i] = i < n ? i : -1;
        return;
    }
    const int len = qsa_segment_size<S>(n);
    const int span = ((len + 32 * NW - 1) / (NW * 32)) * 32;
    const int start = s * len + w * span;
    const int end = min(min(n, (s + 1) * len), start + span);
    const float *p = scores + (size_t)row * stride;
    const float scale = parts[row].scale;
    const int tb = parts[row].cutoff;
    const int2 segment = parts[row].place[s];
    unsigned gt = 0, eq = 0;
    #pragma unroll 4
    for (int j = 0; start + j * 32 < end; ++j) {
        const int i = start + j * 32 + lane;
        int bin = i < end ? qsa_bin(p[i], scale) : -1;
        unsigned high = __ballot_sync(0xffffffffu, bin > tb);
        unsigned same = __ballot_sync(0xffffffffu, bin == tb);
        if (lane == j) { gt = high; eq = same; }
    }
    __shared__ int2 counts[NW];
    const int a = __popc(gt), b = __popc(eq);
    const int ah = __reduce_add_sync(0xffffffffu, a);
    const int bh = __reduce_add_sync(0xffffffffu, b);
    if (!lane) counts[w] = make_int2(ah,bh);
    __syncthreads();
    if (!w) {
        const int2 c = lane < NW ? counts[lane] : make_int2(0,0);
        const int2 off = qsa_offsets(c.x,c.y,segment.y,segment.x);
        if (lane < NW) counts[lane] = off;
    }
    __syncthreads();
    int2 pos = qsa_offsets(a,b,counts[w].y,counts[w].x);
    while (gt || (eq && pos.y)) {
        const int idx = __ffs(gt | (pos.y ? eq : 0u)) - 1;
        const unsigned mask = 1u << idx;
        dst[pos.x++] = start + lane * 32 + idx;
        pos.y -= !!(mask & eq);
        gt &= ~mask;
        eq &= ~mask;
    }
}

template<int S, int NW = 8>
inline void qsa_topk_split(const float *scores, int *out, void *temp, int rows,
        const int *base, int imm, int stride, cudaStream_t stream) {
    static_assert(S <= 32 && NW <= 32 && NW >= 8);
    // The caller must ensure stride <= S * NW * 1024.
    auto *parts = static_cast<QsaParts<S> *>(temp);
    const dim3 grid(S,rows);
    k_qsa_partial_max<S,NW><<<grid,NW*32,0,stream>>>(scores,parts,base,imm,stride);
    k_qsa_partial_cdf<S,NW><<<grid,NW*32,0,stream>>>(scores,parts,base,imm,stride);
    k_qsa_partial_rank<S><<<rows,256,0,stream>>>(parts);
    k_qsa_partial_emit<S,NW><<<grid,NW*32,0,stream>>>(scores,out,parts,base,imm,stride);
}

// Each of the two warps per score block writes a partial row maximum.
// The score matrix then only has to be read once, to form the bins.
constexpr int QSA_MAX_SPLITS = 160;
constexpr int QSA_PARTIAL_COLS = 2 * QSA_MAX_SPLITS;
constexpr bool qsa_use_partial_max(int rows, int stride) {
    return rows >= 64 && stride > 32768 && stride <= 131072;
}

// One CTA per row for large prefill batches. Store 32 scores per
// thread directly, or retain four quantized bins per register when
// the row is too long. Neither path changes the cut or tie order.
template<int ITEMS, bool CACHE, int NW = 32>
__global__ void __launch_bounds__(NW * 32) k_qsa_topk_packed(const float * __restrict__ scores, int* __restrict__ out,
        const int *base, int imm, int stride, const float* __restrict__ partial_max = nullptr) {
    static_assert(NW >= 8 && NW <= 32);
    static_assert(ITEMS % 4 == 0);
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int n = ((base ? *base : 0) + imm + row + 1) >> 2;
    const float *p = scores + (size_t)row * stride;
    int *dst = out + (size_t)row * 512;
    if (n <= 512) {
        for (int i = tid; i < 512; i += NW * 32) dst[i] = i < n ? i : -1;
        return;
    }
    const int span = ((n + 32 * NW - 1) / (NW * 32)) * 32;
    const int start = w * span, end = min(n, start + span);
    __shared__ int hist[NW][256], scratch[8], tb;
    __shared__ int2 counts[NW];
    #pragma unroll
    for (int i = lane; i < 256; i += 32) hist[w][i] = 0;

    // Every warp handles a consecutive interval. The 32-score version can
    // retain full-precision samples in registers through max reduction.
    float sample[CACHE ? ITEMS : 1];
    float mx = 0.f;
    if constexpr (CACHE) {
        __shared__ float partial[NW];
        #pragma unroll
        for (int t = 0; t < ITEMS; ++t) {
            int i = start + 32*t + lane;
            float v = i < end ? p[i] : 0.f;
            sample[t] = v;
            mx = fmaxf(mx,v);
        }
        mx = warp_reduce_max(mx);
        if (!lane) partial[w] = mx;
        __syncthreads();
        mx = warp_reduce_max(lane < NW ? partial[lane] : 0.f);
    } else {
        mx = partial_max
            ? qsa_row_max<NW>(partial_max + size_t(row) * QSA_PARTIAL_COLS, 0, QSA_PARTIAL_COLS)
            : qsa_row_max<NW>(p, 0, n);
    }
    const float scale = mx > 1e-12f ? 255.0f / mx : 0.f;
    unsigned bins[ITEMS/4];
    #pragma unroll
    for (int t = 0; t < ITEMS/4; ++t) {
        unsigned reg = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int step = 4*t + q;
            const int i = start + 32*step + lane;
            float v;
            if constexpr (CACHE) v = sample[step];
            else v = i < end ? p[i] : 0.f;
            int bin = qsa_bin(v,scale);
            // Count zero lanes without a branch. If the cutoff is zero,
            // the tie count uses end-start, so padding never qualifies.
            if (NW == 32 || bin) atomicAdd(&hist[w][bin],1);
            reg |= unsigned(bin) << (q*8);
        }
        // Keep four 8-bit bins in one register. The empty compiler barrier
        // prevents expansion into separate values and local-memory spills.
        asm volatile("" : "+r"(reg) :: "memory");
        bins[t] = reg;
    }
    __syncthreads();
    int x = 0;
    if (tid < 256) {
        #pragma unroll
        for (int j = 0; j < NW; ++j) x += hist[j][tid];
    }
    const int cum = qsa_suffix(x, scratch);
    __syncthreads();
    if (tid < 256) {
        const unsigned mask = __ballot_sync(0xffffffffu, cum >= 512);
        if (!lane) scratch[w] = mask ? (tid + 31 - __clz(mask)) : 0;
    }
    __syncthreads();
    if (!w) {
        int threshold = __reduce_max_sync(0xffffffffu,lane < 8 ? scratch[lane] : 0);
        if (!lane) tb = threshold;
    }
    __syncthreads();
    const int cutoff = tb;
    int high = 0;
    #pragma unroll
    for (int i = lane; i < 256; i += 32) high += i > cutoff ? hist[w][i] : 0;
    high = __reduce_add_sync(0xffffffffu,high);
    if (!lane) counts[w] = make_int2(high, cutoff ? hist[w][cutoff] : max(0,end-start) - high);
    __syncthreads();
    if (!w) {
        int2 c = lane < NW ? counts[lane] : make_int2(0,0);
        const int quota = 512 - __reduce_add_sync(0xffffffffu,c.x);
        const int2 off = qsa_offsets(c.x,c.y,quota,0);
        if (lane < NW) counts[lane] = off;
    }
    __syncthreads();
    int offset = counts[w].x, quota = counts[w].y;
    const unsigned lower = (1u << lane) - 1u;

    #pragma unroll
    for (int t = 0; t < ITEMS/4; ++t) {
        unsigned reg = bins[t];
        asm volatile("" : "+r"(reg) :: "memory");
        // Skip 128-score tiles with no selected columns. A byte
        // comparison includes the entire tie bin, even at cutoff zero.
        if (__any_sync(0xffffffffu, __vsetgeu4(reg, 0x01010101u * cutoff))) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = start + (4*t + q)*32 + lane;
                const int v = i < end ? int((reg >> (q*8)) & 255u) : -1;
                const unsigned a = __ballot_sync(0xffffffffu,v > cutoff);
                const unsigned b = __ballot_sync(0xffffffffu,v == cutoff);
                const int prev = __popc(b & lower);
                if (v > cutoff || (v == cutoff && prev < quota))
                    dst[offset + __popc(a & lower) + min(prev,quota)] = i;
                const int take = min(quota, __popc(b));
                offset += __popc(a) + take;
                quota -= take;
            }
        }
        asm volatile("" : "+r"(offset), "+r"(quota) :: "memory");
    }
}

// The split-KV output is dead until the selected groups reach attention.
// Each warp covers at most 32 ballots of 32 scores in the final pass.
// Larger strides or many short rows use the single-block implementation.
inline void launch_qsa_topk(const float* scores, int* out, float* scratch,
        int rows, const int* base, int imm, int stride, cudaStream_t stream,
        const float* partial_max = nullptr) {
    constexpr size_t min_bytes = 256ull * 16 * 256 * sizeof(float);
    static_assert(320 * QSA_PARTIAL_COLS * sizeof(float) <= min_bytes);
    static_assert(16 * sizeof(QsaParts<32>) <= min_bytes);
    static_assert(128 * sizeof(QsaParts<16>) <= min_bytes);
    if (stride <= 262144 && rows <= 16 && stride > 8192) {
        if (rows == 1) qsa_topk_split<32,16>(scores, out, scratch, rows, base, imm, stride, stream);
        else qsa_topk_split<32,8>(scores, out, scratch, rows, base, imm, stride, stream);
    } else if (rows >= 64 && stride <= 16384) {
        // For short rows the whole score vector fits in registers.
        if (stride <= 4096) {
            k_qsa_topk_packed<8, true, 16><<<rows,512,0,stream>>>(scores, out, base, imm, stride);
        } else if (stride <= 8192) {
            k_qsa_topk_packed<16, true, 16><<<rows,512,0,stream>>>(scores, out, base, imm, stride);
        } else {
            k_qsa_topk_packed<32, true, 16><<<rows,512,0,stream>>>(scores, out, base, imm, stride);
        }
    } else if (rows >= 64 && stride <= 131072) {
        if (stride <= 32768) {
            k_qsa_topk_packed<32, true><<<rows,1024,0,stream>>>(scores, out, base, imm, stride);
        } else if (stride <= 65536) {
            k_qsa_topk_packed<64, false><<<rows,1024,0,stream>>>(scores, out, base, imm, stride, partial_max);
        } else {
            k_qsa_topk_packed<128, false><<<rows,1024,0,stream>>>(scores, out, base, imm, stride, partial_max);
        }
    } else if (stride > 65536 && stride <= 262144 && rows <= 128) {
        qsa_topk_split<16,16>(scores, out, scratch, rows, base, imm, stride, stream);
    } else {
        k_qsa_topk_512grp_iq<<<rows,512,0,stream>>>(scores, out, base, imm, stride);
    }
}
