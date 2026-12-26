// g++ -O2 -std=c++17 tests/qwen4_draft_bridge_test.cpp -o build/qwen4_draft_bridge_test
#include "../third_party/qwen4_fast/csrc/draft_bridge.hpp"
#include "../third_party/qwen4_fast/csrc/serve_request.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

using namespace q4iq;
using Block = std::array<int64_t, 32>;
using Tokens = std::vector<int64_t>;

static DraftIndex indexed(const Tokens& hist) {
    DraftIndex index;
    for (int i = 3; i + 1 < (int)hist.size(); ++i) index.insert(hist, i);
    return index;
}

int main(int argc, char** argv) {
    StreamRequest req;
    assert(!parse_stream_request("SREQ 1 8 bridge=1;metrics=1;reset=1 1,2", 64, 64, true, req));
    assert(req.params.bridge && req.params.metrics && req.params.reset);
    assert(!req.params.no_cache && !req.params.needs_logits_sampler());
    assert(req.params.bridge_enabled(true, false));
    assert(!req.params.bridge_enabled(false, true));
    assert(!parse_stream_request("SREQ 2 8 - 1,2", 64, 64, true, req));
    assert(!req.params.bridge && !req.params.metrics && !req.params.reset);
    assert(req.params.bridge_enabled(true, true));
    assert(!req.params.bridge_enabled(true, false));
    assert(!parse_stream_request("SREQ 3 8 bridge=0;metrics=1;reset=0 2", 64, 64, true, req));
    assert(!req.params.bridge && req.params.metrics && !req.params.reset);
    assert(!req.params.bridge_enabled(true, true));
    assert(!parse_stream_request("SREQ 4 8 bridge=1;temp=0.7 2", 64, 64, true, req));
    assert(req.params.needs_logits_sampler());
    for (auto line : {"SREQ 1 8 bridge=2 1", "SREQ 1 8 metrics=-1 1", "SREQ 1 8 reset=true 1"})
        assert(parse_stream_request(line, 64, 64, true, req));

    // A single edit breaks lookup. At b=1, the predecessor of 13 now
    // contains four exact tokens. The copied suffix replaces a wrong draft.
    Tokens hist(44);
    std::iota(hist.begin(), hist.end(), 10);
    hist.insert(hist.end(), {500, 10, 11, 12});
    const auto index = indexed(hist);
    assert(!index.find(hist.data() + hist.size() - 4));
    const Block original = {12, 13, 90, 91, 92, 93, 94, 95};
    Block draft = original;
    DraftBridge hit = extend_draft(index, hist, draft.data(), 32);
    assert(hit.prefix == 1 && hit.width == 4 && hit.rows == 16);
    for (int i = 0; i < hit.rows; ++i) assert(draft[i] == 12 + i);

    // The first mismatch becomes the pending root. Exercise every possible
    // rejection, including before the first neural token and after position 8.
    DraftMetrics stats;
    for (int mismatch = 0; mismatch < hit.rows; ++mismatch) {
        Block verify{};
        std::copy_n(draft.data() + 1, hit.rows - 1, verify.data());
        verify[mismatch] = 999;
        const int matched = matched_proposals(draft.data(), verify.data(), hit.rows);
        assert(matched == mismatch);
        const int commit = 1 + matched;
        assert(verify[commit - 1] == 999);
        assert(std::equal(draft.begin() + 1, draft.begin() + commit, verify.begin()));
        ++stats.bridge_attempts;
        stats.record(hit.rows, false, hit, matched, commit);
    }
    assert(stats.bridge_hits == 16 && stats.bridge_useful == 14);
    assert(stats.bridge_proposed == 16 * 14 && stats.bridge_accepted == 105);
    assert(stats.bridge_beyond_dflash == 36);
    assert(stats.bridge_rejected == 2 && stats.bridge_partial == 13);
    assert(stats.dflash_rounds == 16 && stats.dflash_proposed == 16 && stats.dflash_accepted == 15);
    assert(stats.lookup_rounds == 0 && stats.verify_tokens == 256);

    // Stop and length boundaries: neither unseen matches nor the target
    // correction are counted as acceptances or rejections after truncation.
    DraftMetrics capped;
    capped.record(hit.rows, false, hit, 9, 1);
    capped.record(hit.rows, false, hit, 15, 4);
    capped.record(8, false, {}, 7, 3);
    capped.record(16, true, {}, 9, 3);
    assert(!capped.bridge_rejected && !capped.bridge_partial);
    assert(capped.bridge_accepted == 3 && capped.bridge_useful == 1);
    assert(capped.dflash_rounds == 3 && capped.dflash_accepted == 5 && capped.dflash_proposed == 9);
    assert(capped.lookup_rounds == 1 && capped.lookup_proposed == 15 && capped.lookup_accepted == 3);

    // A wider match can extend the entire DFlash path, including after an
    // edit invisible to normal lookup. Equal edges remain neural proposals.
    draft = {12, 13, 14, 15, 16, 17, 18, 19};
    const Block neural = draft;
    hit = extend_draft(index, hist, draft.data(), 32);
    assert(hit.width == 8 && hit.prefix == 7 && hit.rows == 32);
    for (int i = 0; i < 32; ++i) assert(draft[i] == 12 + i);
    draft = neural;
    assert(!extend_draft(index, hist, draft.data(), 15).width && draft == neural);
    assert(extend_draft(index, hist, draft.data(), 16).rows == 16);
    draft = {12, 13, 14, 15, 92, 93, 94, 95};
    hit = extend_draft(index, hist, draft.data(), 32);
    assert(hit.width == 6 && hit.prefix == 3 && hit.rows == 32);

    // A few new tokens intervene before the source can be found again.
    draft = {12, 60, 61, 62, 10, 11, 12, 13};
    hit = extend_draft(index, hist, draft.data(), 32);
    assert(hit.width == 4 && hit.prefix == 7 && hit.rows == 16);
    assert(draft[1] == 60 && draft[3] == 62 && draft[8] == 14);

    draft = original;
    assert(!extend_draft(index, hist, draft.data(), 7).width && draft == original);
    assert(!extend_draft({}, hist, draft.data(), 32).width && draft == original);
    assert(!extend_draft({}, {}, draft.data(), 32).width && draft == original);
    Tokens tail = {10, 11, 12, 13, 14, 15, 500, 10, 11, 12};
    // Reusing the uncommitted root would incorrectly make an 8-row bridge.
    assert(!extend_draft(indexed(tail), tail, draft.data(), 8).width && draft == original);
    DraftIndex collision;
    const int64_t key[4] = {10, 11, 12, 13};
    auto& wrong = collision.positions[DraftIndex::hash4(key)];
    wrong.n = 1;
    wrong.p[0] = 9;
    assert(!extend_draft(collision, hist, draft.data(), 32).width && draft == original);

    // Repeated short spans exercise wrapped rings, source/anchor overlap,
    // bounds on all graph sizes and rejection accounting with random inputs.
    std::mt19937 rng(100);
    int hits = 0;
    for (int t = 0; t < 10000; ++t) {
        Tokens context(1 + rng() % 128);
        for (auto& token : context) token = rng() % 3;
        Block predicted{};
        predicted[0] = context.back();
        for (int i = 1; i < 8; ++i) predicted[i] = rng() % 3;
        const Block before = predicted;
        const int limit = rng() % 33;
        const auto b = extend_draft(indexed(context), context, predicted.data(), limit);
        if (!b.width) { assert(predicted == before); continue; }
        ++hits;
        assert(b.prefix >= 1 && b.prefix <= 7);
        assert((b.rows == 8 || b.rows == 16 || b.rows == 32) && b.rows <= limit);
        assert(b.source + b.rows - b.prefix - 1 <= (int)context.size() - 1);
        assert(std::equal(before.begin(), before.begin() + b.prefix + 1, predicted.begin()));
        assert(std::equal(predicted.begin() + b.prefix + 1, predicted.begin() + b.rows,
                          context.begin() + b.source));
        assert(std::equal(before.begin() + b.rows, before.end(), predicted.begin() + b.rows));
    }
    assert(hits > 1000);
    if (argc > 1 && std::string_view(argv[1]) == "--metrics")
        stats.print(42, true, 1024, 128, 137, 0.01234, 0.05678);
    else
        std::cout << "Qwen4 DraftBridge CPU passed (16 rejection/bonus positions, 10000 random cases, "
                  << hits << " bridges)\n";
}
