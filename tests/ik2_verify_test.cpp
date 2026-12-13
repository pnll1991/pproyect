// CPU-only checks for the IK2 verification workspace and split attention.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ik2/ik2_verify.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using namespace ik2::verify;
    // Regressions: a 32-token graph used to write 32 rows into 16, and a small
    // prefill chunk could leave room for fewer rows than the verify window.
    static_assert(layout(4096, 1, 32, 8, 24, 8).logits >= 32);
    static_assert(layout(1, 1, 32, 8, 24, 8).experts >= 256);
    static_assert(layout(1, 1, 64, 8, 24, 8).tokens >= 64);
    static_assert(layout(4096, 8, 8, 8, 24, 8).logits == 16);
    static_assert(layout(4096, 1, 64, 8, 24, 8).logits == 32);

    for (int chunk : {1, 8, 17, 32, 4096})
        for (int parallel : {1, 2, 8})
            for (int cap : {8, 16, 17, 31, 32, 64})
                for (int ratio : {1, 2, 3, 4, 6, 8}) {
                    const int kv = 4, heads = kv * ratio, picks = 8;
                    const auto plan = layout(chunk, parallel, cap, picks, heads, kv);
                    assert(plan.tokens >= chunk && plan.tokens >= parallel && plan.logits >= parallel);
                    for (int t = 1; t <= cap; ++t) {
                        assert(plan.tokens >= t);
                        if (t > kFastBlockMax) {
                            assert(plan.logits >= kHeadTile);
                            continue;
                        }
                        assert(plan.logits >= t && plan.experts >= (std::size_t) t * picks);
                        // A sink value labelled by its global head index must be read
                        // exactly once, in order, even across a short final slice.
                        std::size_t next = 0;
                        for (int off = 0; off < t;) {
                            const auto slice = attention_slice(t, off, heads, kv);
                            assert(slice.rows > 0 && slice.rows <= plan.attention);
                            assert(slice.rows * ratio <= 24);
                            for (int i = 0; i < slice.rows * heads; ++i)
                                assert(slice.first_head + i == next++);
                            off += slice.rows;
                        }
                        assert(next == (std::size_t) t * heads);
                    }
                }
    std::puts("IK2 verification layout and attention slices passed");
}
