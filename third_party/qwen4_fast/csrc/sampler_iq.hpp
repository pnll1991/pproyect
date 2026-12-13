#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include "serve_request.hpp"

namespace q4iq {

struct Rng64 {
    uint64_t s[4]{};

    static inline uint64_t splitmix64(uint64_t& state) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng64(uint64_t seed = 0) {
        uint64_t st = seed ^ 0xa0761d6478bd642fULL;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(st);
        if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
    }
};

struct SampleCandidate {
    float logit;
    int id;
};

inline int64_t sample_logits_cpu(float* logits, int vocab, const SamplingParams& p,
                                 const uint16_t* ban_mask_host,
                                 const std::vector<uint8_t>& seen_flags,
                                 Rng64& rng) {
    if (vocab <= 0) return 0;

    const bool apply_ban = p.ban_cjk && ban_mask_host != nullptr;
    const bool apply_rep = (p.repetition_penalty != 1.0f || p.presence_penalty != 0.0f) && !seen_flags.empty();
    const int seen_n = static_cast<int>(seen_flags.size());

    float max_v = -1e30f;
    int best_i = 0;
    bool have_valid = false;

    for (int i = 0; i < vocab; ++i) {
        if (apply_ban && ((ban_mask_host[i >> 4] >> (i & 15)) & 1u)) {
            logits[i] = -1e30f;
            continue;
        }
        float v = logits[i];
        if (!std::isfinite(v)) {
            logits[i] = -1e30f;
            continue;
        }
        if (apply_rep && i < seen_n && seen_flags[i]) {
            if (p.repetition_penalty != 1.0f) {
                v = (v > 0.0f) ? (v / p.repetition_penalty) : (v * p.repetition_penalty);
            }
            if (p.presence_penalty != 0.0f) {
                v -= p.presence_penalty;
            }
            logits[i] = v;
        }
        if (!have_valid || v > max_v) {
            max_v = v;
            best_i = i;
            have_valid = true;
        }
    }

    if (!have_valid || p.temperature <= 0.0f) {
        return static_cast<int64_t>(best_i);
    }

    const float cut = (p.min_p > 0.0f)
        ? (max_v + p.temperature * std::log(p.min_p))
        : -1e29f;

    std::vector<SampleCandidate> cands;
    cands.reserve(256);
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (v >= cut && v > -1e29f) {
            cands.push_back({v, i});
        }
    }
    if (cands.empty()) {
        return static_cast<int64_t>(best_i);
    }

    auto cmp_desc = [](const SampleCandidate& a, const SampleCandidate& b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };

    if (p.top_k > 0 && static_cast<int>(cands.size()) > p.top_k) {
        std::nth_element(cands.begin(), cands.begin() + p.top_k, cands.end(), cmp_desc);
        cands.resize(static_cast<size_t>(p.top_k));
    }

    if (cands.size() == 1) {
        return static_cast<int64_t>(cands[0].id);
    }

    std::sort(cands.begin(), cands.end(), cmp_desc);

    const double inv_t = 1.0 / static_cast<double>(p.temperature);
    const double ref_max = static_cast<double>(cands[0].logit);
    std::vector<double> weights(cands.size());
    double sum_w = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const double w = std::exp((static_cast<double>(cands[i].logit) - ref_max) * inv_t);
        weights[i] = w;
        sum_w += w;
    }
    if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
        return static_cast<int64_t>(cands[0].id);
    }

    size_t keep = cands.size();
    double kept_sum = sum_w;
    if (p.top_p < 1.0f) {
        const double target_p = static_cast<double>(p.top_p) * sum_w;
        double cum = 0.0;
        keep = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            cum += weights[i];
            keep = i + 1;
            if (cum >= target_p) break;
        }
        kept_sum = cum;
    }

    const double u = rng.uniform01() * kept_sum;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += weights[i];
        if (u < acc) {
            return static_cast<int64_t>(cands[i].id);
        }
    }
    return static_cast<int64_t>(cands[keep - 1].id);
}

}  // namespace q4iq
