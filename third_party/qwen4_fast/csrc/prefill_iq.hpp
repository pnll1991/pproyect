#pragma once
#include <algorithm>
#include <vector>
#include "model_format_iq.hpp"

namespace q4iq {

// Even on cards with a small verification window, short prefill chunks use
// the same [4, B, 260] split-K scratch as speculative verification.
constexpr int EXACT_PREFILL_MAX = 64;
constexpr std::size_t hc_part4_elements(int max_verify_T) {
    return 4ULL * std::max(max_verify_T, EXACT_PREFILL_MAX) * (HC_LOW_RANK + HC_COUNT);
}

constexpr int DF_TAP_WIDTH = DF_NUM_TAPS * HIDDEN_SIZE;

// Only complete prefill chunks are interchangeable. Replay the last
// chunk for the LM head and, without raw taps, the entire draft window.
constexpr int prefix_boundary(int length, int chunk, bool dflash) {
    const int tail = dflash ? DF_SLIDING_WIN : 1;
    return length > tail ? ((length - tail) / chunk) * chunk : 0;
}

// The most recent complete chunk and up to two predecessors. Retain
// enough unprojected draft rows to restart at ANY saved position.
constexpr int prefix_slots(int chunk) {
    return std::min(3, 1 + DF_SLIDING_WIN / chunk);
}

constexpr int tap_capacity(int chunk) {
    return DF_SLIDING_WIN + (prefix_slots(chunk) - 1) * chunk;
}

// Keep earlier restart points at natural batch boundaries. They need no
// draft rows of their own: a hit must rebuild the entire tail ring.
struct PrefixHistory {
    static constexpr int limit = 4;
    static constexpr int min_length = 65536;
    int slots = 0;
    int positions[limit] = {};

    constexpr int capture(int begin, int end, int length, int latest) const {
        if (length < min_length || end > latest) return -1;
        for (int i = 0; i < slots; ++i) {
            const int target = length - (length >> (i + 1));
            if (begin < target && target <= end) return i;
        }
        return -1;
    }

    constexpr int find(int matched, int latest) const {
        int best = -1;
        for (int i = 0; i < slots; ++i) {
            const int pos = positions[i];
            if (pos && pos <= matched && pos <= latest && (best < 0 || pos > positions[best])) best = i;
        }
        return best;
    }

    constexpr void discard_after(int pos) {
        for (int& saved : positions) if (saved > pos) saved = 0;
    }
};

// The KV and recurrent states are already allocated. Include workspace,
// graph capture and all three checkpoints above the expert reservation.
constexpr int prefill_capacity(int chunk, std::size_t free_bytes, std::size_t reserved) {
    if (chunk != 1024 || free_bytes < reserved) return chunk;
    const auto mib = (free_bytes - reserved) >> 20;
    if (mib >= 1408) return 6144;
    if (mib >= 1152) return 4096;
    if (mib >= 896) return 2048;
    return chunk;
}

// The row count can change the reduction order selected by cuBLAS. Only
// consider these FP16 projections, and only use a width that passed the
// device probe for this (output, input) pair. BF16 always uses pf_chunk.
struct PrefillGemm {
    int output;
    int input;
    int max_rows;
};
inline constexpr PrefillGemm fp16_projections[] = {
    {12288, 2048, 6144}, {8192, 2048, 6144}, {512, 2048, 6144},
    {2048, 512, 6144}, {8192, 256, 2048}, {2048, 4096, 2048},
};
constexpr int projection_count = sizeof(fp16_projections) / sizeof(fp16_projections[0]);

struct PrefillGemmPlan {
    // Bits 0, 1 and 2 represent 2048, 4096 and 6144 rows respectively.
    unsigned enabled[projection_count] = {};

    constexpr int step(int chunk, int rows, int output, int input) const {
        if (chunk != 1024 || rows < 2048 || rows > 6144 || rows % 2048) return chunk;
        for (int i = 0; i < projection_count; ++i) {
            const auto& p = fp16_projections[i];
            if (output != p.output || input != p.input) continue;
            const int width = std::min(p.max_rows, rows);
            if (enabled[i] & (1u << (width / 2048 - 1))) return width;
            break;
        }
        return chunk;
    }
};

// Each expert's final 64-row tile can have up to 63 padding rows.
constexpr int moe_tile_capacity(int rows) {
    return (rows * TOP_K + 63 * NUM_EXPERTS) / 64;
}

constexpr int QSA_DENSE_END = 2051;

// Keep the tail in single chunks for the tap ring, draft projections and
// checkpoints. A resumed request must not straddle the dense/sparse switch.
constexpr int prefill_rows(int pos, int length, int chunk, int capacity) {
    if (capacity > chunk) {
        int limit = std::min(capacity, length - pos - tap_capacity(chunk) - 1);
        if (pos + chunk <= QSA_DENSE_END) limit = std::min(limit, QSA_DENSE_END - pos);
        if (limit >= 6 * chunk) return 6 * chunk;
        if (limit >= 4 * chunk) return 4 * chunk;
        if (limit >= 2 * chunk) return 2 * chunk;
    }
    return std::min(chunk, length - pos);
}

constexpr int first_checkpoint(int last, int chunk, int slots) {
    return last ? std::max(chunk, last - (slots - 1) * chunk) : 0;
}

// Mirror the expert-placement budget when simulating a lower VRAM tier.
constexpr std::size_t prefix_vram_available(std::size_t free, std::size_t total, int cap_mib) {
    if (cap_mib <= 0) return free;
    const auto cap = std::min(total, std::size_t(cap_mib) << 20);
    const auto used = total - free;
    return cap > used ? cap - used : 0;
}

inline int prefix_match(const std::vector<int64_t>& saved,
                        const std::vector<int64_t>& input, int first, int last, int chunk) {
    const auto n = std::min({saved.size(), input.size(), size_t(last)});
    if (!first || n < size_t(first)) return 0;
    const auto it = std::mismatch(saved.begin(), saved.begin() + n, input.begin());
    const int matched = int(it.first - saved.begin()) / chunk * chunk;
    return matched >= first ? matched : 0;
}

struct QsaScoreBatch {
    int rows;
    int stride;
};

// Larger batches keep two BF16 attention vectors at the end of this buffer.
// Sizes returned here count FP32 elements.
constexpr int qsa_score_elements(int batch) {
    const int held = batch >= 2048 ? ATTN_Q_HEADS * ATTN_HEAD_DIM : 0;
    return batch * (TOP_K * HIDDEN_SIZE - held);
}

// Each score tile covers eight queries and only the completed KV groups.
constexpr QsaScoreBatch qsa_prefill_batch(int end_position, int batch) {
    const int stride = ((end_position / 4 + 31) / 32) * 32;
    const int capacity = qsa_score_elements(batch);
    // Match full prefill rows to the SM86 selector occupancy. Keep
    // short workspaces and larger-context split selection unchanged.
    const int limit = batch >= 4096 && stride <= 131072 ? 320 : 128;
    return {stride ? std::min(limit, (capacity / stride / 8) * 8) : 0, stride};
}

struct DFlashTapSlice {
    int position;         // absolute position in the prompt
    int count;
    std::size_t offset;   // BF16 elements from the start of this chunk
};

// Intersect the chunk with the trailing DFlash context window.
constexpr DFlashTapSlice dflash_prefill_slice(int prompt_len, int pos, int batch) {
    const int skip = std::clamp(prompt_len - DF_SLIDING_WIN - pos, 0, batch);
    return {pos + skip, batch - skip, std::size_t(skip) * DF_TAP_WIDTH};
}

// KV-Head Shield: protect a resident long-context cache (>= min_cache_tokens)
// from eviction by unrelated short probes (< min_cache_tokens) without extra VRAM.
constexpr int SHIELD_SLAB_TOKENS = 2048;
constexpr int SHIELD_MAX_TOKENS = 16384;

constexpr bool should_shield_probe(int cached_prefix_len, int min_cache_tokens,
                                   int matched, int prompt_len, bool no_cache) {
    return min_cache_tokens > 0 && !no_cache && cached_prefix_len >= min_cache_tokens
           && matched == 0 && prompt_len < min_cache_tokens;
}

constexpr int next_shield_tokens(int current_saved, int required_end,
                                 int cap = SHIELD_MAX_TOKENS) {
    if (required_end <= current_saved) return current_saved;
    if (required_end > cap) return 0;
    const int aligned = ((required_end + 3) / 4) * 4;
    if (aligned > cap) return 0;
    if (current_saved == 0) return aligned;
    const int slabbed = ((aligned + SHIELD_SLAB_TOKENS - 1) / SHIELD_SLAB_TOKENS) * SHIELD_SLAB_TOKENS;
    return std::min(cap, std::max(aligned, slabbed));
}

} // namespace q4iq
