// Shared by the resident verifier, its allocation pass and CPU-only contract tests.
#pragma once

#include <algorithm>
#include <cstddef>

namespace ik2::verify {

constexpr int kHeadTile = 16;       // forward() tiles the output projection
constexpr int kFastBlockMax = 32;   // fast_block() projects all rows at once
constexpr int kAttentionCols = 24;  // three eight-column MMA tiles per KV head

struct AttentionSlice {
    int rows;
    std::size_t first_head;  // row-major [T][H], shared by Q, sink and output
};

constexpr AttentionSlice attention_slice(int tokens, int offset, int heads, int kv_heads) {
    const int step = std::max(1, kAttentionCols / (heads / kv_heads));
    return {std::min(tokens - offset, step), (std::size_t) offset * heads};
}

struct Layout {
    int tokens;              // per-token scratch, tap stride and sliding KV margin
    int logits;              // vocabulary rows
    std::size_t experts;     // one activation row per routed expert in the fast path
    int attention;           // only one attention slice is live at once
};

constexpr Layout layout(int chunk, int parallel, int verify_cap, int picks, int heads, int kv_heads) {
    // A wider hybrid window goes through forward(), which reuses its tiled logits.
    const int fast = std::max(parallel, std::min(verify_cap, kFastBlockMax));
    return {std::max({chunk, parallel, verify_cap}), std::max(kHeadTile, fast),
            std::max<std::size_t>(64, (std::size_t) fast * picks),
            attention_slice(fast, 0, heads, kv_heads).rows};
}

}  // namespace ik2::verify
