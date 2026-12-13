// CPU-only prefill layout checks. Build with c++ -std=c++17 tests/qwen4_prefill_test.cpp
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include "../third_party/qwen4_fast/csrc/prefill_iq.hpp"

using namespace q4iq;

// A 2049-token prompt used to copy rows [1,1024) onto [0,1023) in-place.
constexpr auto partial = dflash_prefill_slice(2049, 0, 1024);
static_assert(partial.position == 1 && partial.offset == 10240 && partial.count == 1023);
static_assert((DF_TAP_WIDTH * sizeof(std::uint16_t)) % 256 == 0);
static_assert(prefix_boundary(120000, 1024, true) == 117760);
static_assert(prefix_boundary(500000, 1024, true) == 497664);
static_assert(prefix_boundary(2048, 1024, true) == 0);
static_assert(prefix_boundary(3072, 1024, true) == 1024);
static_assert(prefix_boundary(8192, 1024, false) == 7168);
static_assert(prefix_boundary(120000, 1024, false) == 119808);
static_assert(prefix_boundary(500000, 1024, false) == 499712);
static_assert(first_checkpoint(499712, 1024, 3) == 497664);
static_assert(first_checkpoint(0, 1024, 3) == 0);
static_assert(first_checkpoint(1024, 1024, 3) == 1024);
static_assert(tap_capacity(1024) == 4096);
constexpr bool check_history(int length, int slots) {
    PrefixHistory h{slots};
    const int latest = prefix_boundary(length, 1024, false) - tap_capacity(1024);
    for (int p = 0; p < length;) {
        const int end = p + prefill_rows(p, length, 1024, 6144);
        const int slot = h.capture(p, end, length, latest);
        if (slot >= 0) {
            if (slot >= slots || h.positions[slot] || end > latest || end % 1024) return false;
            h.positions[slot] = end;
        }
        p = end;
    }
    if (!slots || length < PrefixHistory::min_length) return h.find(length, latest) < 0;
    for (int i = slots - 1; i >= 0; --i) {
        const int p = h.positions[i];
        if (!p || h.find(p, latest) != i || h.find(p - 1, latest) != i - 1) return false;
        // Truncation can leave too little room to recreate the draft ring.
        if (h.find(length, p - 1) != i - 1) return false;
        h.discard_after(p - 1);
        if (h.find(length, latest) != i - 1) return false;
    }
    return true;
}
static_assert(check_history(12287, 4));
static_assert(check_history(120000, 4));
static_assert(check_history(500000, 4));
static_assert(check_history(500000, 2));
static_assert(check_history(500000, 0));

// A shorter request can change the order of the saved positions. Select
// by absolute position and invalidate every snapshot from the old suffix.
static void check_history_edits() {
    constexpr int n = 500000, chunk = 1024;
    const int last = prefix_boundary(n, chunk, false);
    const int latest = last - tap_capacity(chunk);
    PrefixHistory h{4};
    std::vector<int64_t> saved(last, 47), input(n, 47);
    for (int p = 0; p < n;) {
        const int end = p + prefill_rows(p, n, chunk, 6144);
        const int slot = h.capture(p, end, n, latest);
        if (slot >= 0) h.positions[slot] = end;
        p = end;
    }
    auto match = [&] { return h.find(prefix_match(saved, input, chunk, last, chunk), latest); };
    input[469978] = 18;
    assert(match() == 3 && h.positions[3] == 468992);
    input[311991] = 19;
    assert(match() == 0 && h.positions[0] == 253952);
    h.discard_after(h.positions[0]);
    input[469978] = input[311991] = 47;
    assert(match() == 0);
    input[h.positions[0] - 1] = 48;
    assert(match() == -1);
    h = PrefixHistory{4, {245760, 180224, 221184, 0}};
    assert(h.find(n, latest) == 0);
    assert(h.find(n, 230400) == 2);
    h.discard_after(190464);
    assert(h.find(n, latest) == 1);
    h.discard_after(0);
    assert(h.find(n, latest) == -1);
}
static_assert(qsa_prefill_batch(500000, 1024).rows == 128);
static_assert(qsa_prefill_batch(500000, 6144).rows == 320);
static_assert(qsa_prefill_batch(65536, 6144).rows == 320);
static_assert(qsa_prefill_batch(524416, 6144).rows == 128);
static_assert(qsa_prefill_batch(524544, 1024).rows == 120);
// A successful probe authorizes only its own projection and width.
constexpr bool check_gemm_plan() {
    PrefillGemmPlan plan;
    for (int i = 0; i < projection_count; ++i) {
        const auto& p = fp16_projections[i];
        if (p.input > 4096 || p.output > 12288 || p.output * p.input > 12288 * 2048) return false;
        if (p.max_rows != 2048 && p.max_rows != 6144) return false;
        for (int width = 2048; width <= p.max_rows; width += 2048) {
            if (plan.step(1024, width, p.output, p.input) != 1024) return false;
            plan.enabled[i] |= 1u << (width / 2048 - 1);
            if (plan.step(1024, width, p.output, p.input) != width) return false;
        }
        if (plan.step(1024, 6144, p.output, p.input) != p.max_rows) return false;
        if (plan.step(1024, 3072, p.output, p.input) != 1024) return false;
        if (plan.step(512, 2048, p.output, p.input) != 512) return false;
    }
    return plan.step(1024, 6144, 640, 2048) == 1024 && plan.step(1024, 2048, 264, 8192) == 1024;
}
static_assert(check_gemm_plan());

constexpr std::size_t MiB = 1ULL << 20;
static_assert(prefix_vram_available(1024 * MiB, 2048 * MiB, 0) == 1024 * MiB);
static_assert(prefix_vram_available(1024 * MiB, 2048 * MiB, 3072) == 1024 * MiB);
static_assert(prefix_vram_available(1024 * MiB, 2048 * MiB, 1280) == 256 * MiB);
static_assert(prefix_vram_available(1024 * MiB, 2048 * MiB, 768) == 0);
static_assert(prefill_capacity(1024, 1792 * MiB, 384 * MiB) == 6144);
static_assert(prefill_capacity(1024, 1792 * MiB - 1, 384 * MiB) == 4096);
static_assert(prefill_capacity(1024, 1536 * MiB, 384 * MiB) == 4096);
static_assert(prefill_capacity(1024, 1536 * MiB - 1, 384 * MiB) == 2048);
static_assert(moe_tile_capacity(4096) == 764);
static_assert(moe_tile_capacity(6144) == 1020);
static_assert(prefill_rows(0, 500000, 1024, 6144) == 2048);
static_assert(prefill_rows(1024, 500000, 1024, 6144) == 1024);
static_assert(prefill_rows(2048, 500000, 1024, 6144) == 6144);
static_assert(prefill_rows(2048, 500000, 1024, 4096) == 4096);
static_assert(prefill_capacity(1024, 1280 * MiB, 384 * MiB) == 2048);
static_assert(prefill_capacity(1024, 1280 * MiB - 1, 384 * MiB) == 1024);
static_assert(prefill_capacity(1024, 0, 384 * MiB) == 1024);
static_assert(prefill_capacity(512, 4096 * MiB, 0) == 512);
static_assert(prefill_rows(0, 500000, 1024, 2048) == 2048);
static_assert(prefill_rows(1024, 500000, 1024, 2048) == 1024);
static_assert(prefill_rows(2048, 500000, 1024, 2048) == 2048);
static_assert(prefill_rows(499712, 500000, 1024, 2048) == 288);

// A batch cannot skip a saved position or write multiple chunks across the
// wraparound of the draft ring. Check every alignment, including resumed hits.
static void check_batches(int length, int start, int capacity) {
    constexpr int chunk = 1024;
    const int last = prefix_boundary(length, chunk, false);
    const int first = first_checkpoint(last, chunk, prefix_slots(chunk));
    int next = std::max(first, start + chunk);
    int trace_row = start / chunk;
    for (int pos = start; pos < length;) {
        const int rows = prefill_rows(pos, length, chunk, capacity);
        assert(rows > 0 && pos + rows <= length);
        if (rows > chunk) {
            assert(rows <= capacity && rows % chunk == 0);
            assert(pos + rows <= last - tap_capacity(chunk));
            assert(dflash_prefill_slice(length, pos, rows).count == 0);
            assert((pos + chunk > QSA_DENSE_END) == (pos + rows > QSA_DENSE_END));
        }
        for (int i = 0; i < rows; i += chunk) {
            assert((pos + i) / chunk == trace_row);
            ++trace_row;
        }
        pos += rows;
        if (pos == next) next += chunk;
    }
    assert(next > last);
    assert(trace_row == (length + chunk - 1) / chunk);
}

static void check_prefix() {
    std::vector<int64_t> input(8192, 47);
    const int boundary = prefix_boundary(input.size(), 1024, true);
    std::vector<int64_t> saved(input.begin(), input.begin() + boundary);
    auto hit = [&] { return prefix_match(saved, input, boundary, prefix_boundary(input.size(), 1024, true), 1024); };
    assert(!prefix_match({}, input, 0, boundary, 1024));
    assert(hit() == boundary);
    input[boundary] = 48;
    assert(hit() == boundary);
    for (int i : {0, boundary / 2, boundary - 1}) {
        input[i] = 49;
        assert(!hit());
        input[i] = 47;
    }
    input.resize(9500);
    assert(hit() == boundary);
    input.resize(8191);
    assert(!hit());
    assert(!prefix_match(saved, {47}, boundary, boundary, 1024));

    saved.assign(499712, 41);
    input.assign(500000, 41);
    auto recent = [&] { return prefix_match(saved, input, 497664, prefix_boundary(input.size(), 1024, false), 1024); };
    assert(recent() == 499712);
    input.resize(499712);
    assert(recent() == 498688);
    input[498687] = 42;
    assert(recent() == 497664);
    input[497663] = 42;
    assert(!recent());
}

static void check_score_scratch(int chunk) {
    for (int end = 2052; end <= 1048576; end += 31) {
        const auto plan = qsa_prefill_batch(end, chunk);
        assert(plan.rows % 8 == 0 && plan.rows <= 320);
        assert(plan.stride % 32 == 0 && plan.stride >= end / 4);
        assert(plan.rows * plan.stride <= qsa_score_elements(chunk));
        const int vectors = chunk >= 2048 ? chunk * ATTN_Q_OUT_DIM : 0;
        assert(qsa_score_elements(chunk) * 2 + vectors == chunk * TOP_K * HIDDEN_SIZE * 2);
    }
}

static void check_window(int length, int chunk) {
    int next = std::max(0, length - DF_SLIDING_WIN);
    for (int pos = 0; pos < length; pos += chunk) {
        int batch = std::min(chunk, length - pos);
        auto slice = dflash_prefill_slice(length, pos, batch);
        assert(slice.count >= 0 && slice.count <= batch);
        assert(slice.offset == std::size_t(batch - slice.count) * 10240);
        if (slice.count == 0) {
            assert(pos + batch <= next);
            continue;
        }
        assert(slice.position == next && slice.position + slice.count == pos + batch);
        next += slice.count;
    }
    assert(next == length);
}

// On an extension the old ring supplies the beginning of the new window.
// Check its absolute positions, including the 63/64/65-row GEMM boundary.
static void check_taps(int chunk) {
    assert(DF_SLIDING_WIN % chunk == 0);
    for (int saved : {chunk, 4 * DF_SLIDING_WIN}) {
        const int capacity = tap_capacity(chunk);
        assert(capacity % chunk == 0);
        std::vector<int> ring(capacity, -1);
        // The oldest checkpoint must survive writes for every later one.
        const int last = saved + (prefix_slots(chunk) - 1) * chunk;
        assert(first_checkpoint(last, chunk, prefix_slots(chunk)) == saved);
        for (int i = 0; i < last; ++i) ring[i % capacity] = i;
        for (int n = saved + 1; n <= saved + DF_SLIDING_WIN + chunk; ++n) {
            int next = std::min(saved, std::max(0, n - DF_SLIDING_WIN));
            for (int p = std::max(0, saved - DF_SLIDING_WIN); p < saved; p += chunk) {
                const auto s = dflash_prefill_slice(n, p, chunk);
                if (!s.count) continue;
                assert(s.position == next);
                int first = p % capacity + int(s.offset / DF_TAP_WIDTH);
                assert(first + s.count <= capacity);
                for (int i = 0; i < s.count; ++i) assert(ring[first + i] == next++);
            }
            assert(next == saved);
        }
    }
}

int main() {
    check_prefix();
    check_history_edits();
    for (int capacity : {1024, 2048, 4096, 6144}) {
        check_score_scratch(capacity);
        for (int start : {0, 1024, 2048, 3072, 5120}) {
            for (int n = start + 1; n <= 24576; ++n) check_batches(n, start, capacity);
            for (int n : {120000, 500000, 524543, 524544}) check_batches(n, start, capacity);
        }
    }
    for (int chunk : {256, 512, 1024, 2048}) {
        check_taps(chunk);
        check_score_scratch(chunk);
        // Every possible alignment of the sliding window in a prefill chunk.
        for (int length = 1; length <= DF_SLIDING_WIN + 2 * chunk; ++length) {
            check_window(length, chunk);
        }
        check_window(524543, chunk);
        check_window(1048576, chunk);
    }
    for (int width : {8, 16, 64, 128}) {
        const auto capacity = hc_part4_elements(width);
        assert(capacity == 4ULL * std::max(64, width) * 260);
        for (int batch : {1, 16, 17, 63, 64, EXACT_PREFILL_MAX, width}) {
            // Last write in the fourth split of [4, batch, 260].
            assert((3ULL * batch + batch - 1) * 260 + 259 < capacity);
        }
    }
}

// Prefix shield policy compile-time checks
static_assert(should_shield_probe(120000, 4096, 0, 500, false));
static_assert(!should_shield_probe(120000, 4096, 1024, 500, false));
static_assert(!should_shield_probe(120000, 4096, 0, 4096, false));
static_assert(!should_shield_probe(2048, 4096, 0, 500, false));
static_assert(!should_shield_probe(120000, 0, 0, 500, false));
static_assert(!should_shield_probe(120000, 4096, 0, 500, true));
static_assert(next_shield_tokens(0, 500) == 500);
static_assert(next_shield_tokens(0, 501) == 504);
static_assert(next_shield_tokens(504, 504) == 504);
static_assert(next_shield_tokens(504, 505) == SHIELD_SLAB_TOKENS);
static_assert(next_shield_tokens(SHIELD_SLAB_TOKENS, SHIELD_SLAB_TOKENS + 1) == 2 * SHIELD_SLAB_TOKENS);
static_assert(next_shield_tokens(0, SHIELD_MAX_TOKENS + 1) == 0);
