#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace q4iq {

// Reuse the ordinary lookup index. Its four most recent occurrences are
// candidates only: verify every queried token before copying an occurrence.
struct DraftIndex {
    struct PosRing { int p[4] = {-1, -1, -1, -1}; int n = 0; };
    std::unordered_map<uint64_t, PosRing> positions;

    static uint64_t hash4(const int64_t* t) {
        uint64_t h = (uint64_t)t[0] * 0x9E3779B97F4A7C15ULL;
        h ^= (uint64_t)t[1] * 0xBF58476D1CE4E5B9ULL;
        h ^= (uint64_t)t[2] * 0x94D049BB133111EBULL;
        h ^= (uint64_t)t[3] * 0x517CC1B727220A95ULL;
        return h;
    }

    void insert(const std::vector<int64_t>& hist, int end) {
        if (end < 3) return;
        auto& ring = positions[hash4(hist.data() + end - 3)];
        ring.p[ring.n & 3] = end;
        ++ring.n;
    }

    const PosRing* find(const int64_t* suffix4) const {
        auto it = positions.find(hash4(suffix4));
        return it == positions.end() ? nullptr : &it->second;
    }
};

struct DraftBridge {
    int prefix = 0;  // DFlash tokens retained after the root
    int rows = 8;    // physical target graph width, root included
    int width = 0;   // exact query length, zero on a miss
    int source = 0;  // first copied token
};

// Linear DraftBridge (arXiv:2612.23924, section 3.3). hist.back() is the
// target-selected root, not yet a committed source token. Only the proposed
// path changes, never the index. The caller supplies space for max_rows IDs.
inline DraftBridge extend_draft(const DraftIndex& index, const std::vector<int64_t>& hist,
                                int64_t* draft, int max_rows) {
    DraftBridge best;
    if (hist.empty() || max_rows < 8) return best;
    const int committed = (int)hist.size() - 1;
    const int tail = std::min(7, (int)hist.size());
    int64_t query[14];
    std::copy(hist.end() - tail, hist.end(), query);
    std::copy_n(draft + 1, 7, query + tail);
    for (int b = 1; b <= 7; ++b) {
        const int len = tail + b;
        if (len < 4) continue;
        const auto* ring = index.find(query + len - 4);
        if (!ring) continue;
        for (int r = 0; r < std::min(4, ring->n); ++r) {
            const int end = ring->p[(ring->n - 1 - r) & 3];
            const int avail = committed - end - 1;
            if (end < 3 || avail <= 0) continue;
            int width = 0;
            for (int w : {8, 6, 4}) {
                if (len >= w && end + 1 >= w &&
                    std::equal(query + len - w, query + len, hist.data() + end + 1 - w)) {
                    width = w;
                    break;
                }
            }
            if (!width) continue;
            // Do not attribute a shared edge to retrieval. In particular,
            // an unchanged eight-row draft is a miss, not a useful bridge.
            int keep = b;
            while (keep < 7 && keep - b < avail && draft[keep + 1] == hist[end + 1 + keep - b])
                ++keep;
            const int capacity = std::min(max_rows, 1 + b + avail);
            // One branch, with the longest exact suffix first. Avoid paying
            // for the 32-row verifier on a four-token match alone.
            const int rows = capacity >= 32 && width >= 6 ? 32 : capacity >= 16 ? 16 : 8;
            if (capacity < rows || keep + 1 >= rows) continue;
            if (width > best.width || (width == best.width && keep > best.prefix) ||
                (width == best.width && keep == best.prefix && rows > best.rows)) {
                best = {keep, rows, width, end + 1 + keep - b};
            }
        }
    }
    if (best.width)
        std::copy_n(hist.data() + best.source, best.rows - best.prefix - 1, draft + best.prefix + 1);
    return best;
}

// A mismatch ends the accepted path immediately. The next target output is
// the correction (or bonus token on a full match), never a draft acceptance.
inline int matched_proposals(const int64_t* draft, const int64_t* target, int rows) {
    int n = 0;
    while (n + 1 < rows && target[n] == draft[n + 1]) ++n;
    return n;
}

struct DraftMetrics {
    int bridge_attempts = 0, bridge_hits = 0, bridge_useful = 0;
    int bridge_proposed = 0, bridge_accepted = 0, bridge_beyond_dflash = 0;
    int bridge_rejected = 0, bridge_partial = 0;
    int dflash_rounds = 0, dflash_proposed = 0, dflash_accepted = 0;
    int lookup_rounds = 0, lookup_proposed = 0, lookup_accepted = 0;
    int verify_tokens = 0;

    // Proposals count verified input slots excluding the root. Accepted
    // counts exclude any matched but unreturned suffix past EOS/max_new.
    void record(int rows, bool lookup, const DraftBridge& bridge, int matched, int emitted) {
        verify_tokens += rows;
        const int accepted = std::min(matched, emitted);
        if (lookup) {
            ++lookup_rounds;
            lookup_proposed += rows - 1;
            lookup_accepted += accepted;
            return;
        }
        ++dflash_rounds;
        const int neural = bridge.width ? bridge.prefix : rows - 1;
        dflash_proposed += neural;
        dflash_accepted += std::min(accepted, neural);
        if (bridge.width) {
            ++bridge_hits;
            const int copied = std::max(0, accepted - neural);
            bridge_useful += copied > 0;
            bridge_proposed += rows - 1 - neural;
            bridge_accepted += copied;
            bridge_beyond_dflash += std::max(0, accepted - 7);
            if (matched < rows - 1 && matched < emitted) {
                if (copied) ++bridge_partial;
                else ++bridge_rejected;
            }
        }
    }

    void print(uint64_t id, bool enabled, int cached, int evaluated, int out,
               double prefill_s, double decode_s, bool shielded = false, int saved_shield_toks = 0) const {
        std::printf("METRICS %llu {\"bridge_enabled\":%s,\"bridge_attempts\":%d,"
                    "\"bridge_hits\":%d,\"bridge_useful\":%d,\"bridge_proposed\":%d,"
                    "\"bridge_accepted\":%d,\"bridge_beyond_dflash\":%d,"
                    "\"bridge_rejected\":%d,\"bridge_partial\":%d,"
                    "\"dflash_rounds\":%d,\"dflash_proposed\":%d,\"dflash_accepted\":%d,"
                    "\"lookup_rounds\":%d,\"lookup_proposed\":%d,\"lookup_accepted\":%d,"
                    "\"verify_tokens\":%d,\"cached\":%d,\"evaluated\":%d,\"out\":%d,"
                    "\"shielded\":%s,\"saved_shield_toks\":%d,"
                    "\"prefill_ms\":%.3f,\"decode_ms\":%.3f}\n",
                    (unsigned long long)id, enabled ? "true" : "false", bridge_attempts,
                    bridge_hits, bridge_useful, bridge_proposed, bridge_accepted, bridge_beyond_dflash,
                    bridge_rejected, bridge_partial, dflash_rounds, dflash_proposed, dflash_accepted,
                    lookup_rounds, lookup_proposed, lookup_accepted,
                    verify_tokens, cached, evaluated, out, shielded ? "true" : "false", saved_shield_toks,
                    1000.0 * prefill_s, 1000.0 * decode_s);
    }
};

}  // namespace q4iq
