#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <vector>

namespace q4iq {

struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 0;
    bool ban_cjk = false;
    bool no_cache = false;
    bool bridge = false;
    bool bridge_explicit = false;
    bool metrics = false;
    bool reset = false;

    bool bridge_enabled(bool speculative, bool process_default) const {
        return speculative && (bridge_explicit ? bridge : process_default);
    }

    bool needs_logits_sampler() const {
        return temperature > 0.0f || repetition_penalty != 1.0f || presence_penalty != 0.0f;
    }
};

struct StreamRequest {
    uint64_t req_id = 0;
    int max_new = 0;
    SamplingParams params;
    std::vector<int64_t> ids;
};

// The first token is the prefill result. The smallest DFlash verification
// graph consumes eight positions even when only one more token is wanted.
inline int prompt_capacity(int max_seq, int max_new, bool speculative) {
    const int extra = speculative && max_new > 1 ? 7 : 0;
    if (max_new <= 0 || max_seq <= max_new) return 0;
    return max_seq - max_new > extra ? max_seq - max_new - extra : 0;
}

inline const char* parse_token_csv(std::string_view csv, int max_seq, int max_new, int vocab,
                                   bool speculative, std::vector<int64_t>& ids) {
    ids.clear();
    if (csv.empty()) return "invalid_token";
    const auto limit = static_cast<size_t>(prompt_capacity(max_seq, max_new, speculative));
    const char* p = csv.data();
    const char* end = csv.data() + csv.size();
    for (;;) {
        if (ids.size() >= limit) return "context_length_exceeded";
        int id = 0;
        const auto token = std::from_chars(p, end, id);
        if (token.ec != std::errc{} || id < 0 || id >= vocab) return "invalid_token";
        ids.push_back(id);
        if (token.ptr == end) return nullptr;
        if (*token.ptr != ',') return "invalid_token";
        p = token.ptr + 1;
    }
}

// One terminal answer per REQ, including malformed requests. Parse directly
// into the bounded prompt vector before any prefill or output reservation.
inline const char* parse_request(std::string_view line, int max_seq, int vocab, bool speculative,
                                 int& max_new, std::vector<int64_t>& ids) {
    ids.clear();
    if (line.substr(0, 4) != "REQ ") return "invalid_request";
    const char* end = line.data() + line.size();
    const auto count = std::from_chars(line.data() + 4, end, max_new);
    if (count.ec != std::errc{} || count.ptr == end || *count.ptr != ' ' || max_new <= 0)
        return "invalid_max_tokens";
    return parse_token_csv(std::string_view(count.ptr + 1, size_t(end - (count.ptr + 1))),
                           max_seq, max_new, vocab, speculative, ids);
}

inline bool parse_strict_float(std::string_view s, float& val) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), val);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && std::isfinite(val);
}

template<typename T>
inline bool parse_strict_int(std::string_view s, T& val) {
    if (s.empty()) return false;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), val);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

inline bool parse_sampling_options(std::string_view opts, int vocab, SamplingParams& p) {
    p = SamplingParams{};
    if (opts == "-") return true;
    if (opts.empty()) return false;
    size_t pos = 0;
    while (pos <= opts.size()) {
        const size_t sep = opts.find(';', pos);
        const std::string_view kv = (sep == std::string_view::npos)
            ? opts.substr(pos)
            : opts.substr(pos, sep - pos);
        if (kv.empty()) return false;
        const size_t eq = kv.find('=');
        if (eq == std::string_view::npos || eq == 0 || eq + 1 >= kv.size()) return false;
        const std::string_view k = kv.substr(0, eq);
        const std::string_view v = kv.substr(eq + 1);
        if (k == "ban_cjk" || k == "no_cache" || k == "bridge" || k == "metrics" || k == "reset") {
            int b = 0;
            if (!parse_strict_int(v, b) || (b != 0 && b != 1)) return false;
            if (k == "ban_cjk") p.ban_cjk = (b == 1);
            else if (k == "no_cache") p.no_cache = (b == 1);
            else if (k == "bridge") {
                p.bridge = (b == 1);
                p.bridge_explicit = true;
            }
            else if (k == "metrics") p.metrics = (b == 1);
            else p.reset = (b == 1);
        } else if (k == "temp") {
            if (!parse_strict_float(v, p.temperature) || p.temperature < 0.0f || p.temperature > 10.0f) return false;
        } else if (k == "top_k") {
            if (!parse_strict_int(v, p.top_k) || p.top_k < 0 || p.top_k > vocab) return false;
        } else if (k == "top_p") {
            if (!parse_strict_float(v, p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f) return false;
        } else if (k == "min_p") {
            if (!parse_strict_float(v, p.min_p) || p.min_p < 0.0f || p.min_p > 1.0f) return false;
        } else if (k == "rep_pen") {
            if (!parse_strict_float(v, p.repetition_penalty) || p.repetition_penalty < 0.5f || p.repetition_penalty > 2.0f)
                return false;
        } else if (k == "pres_pen") {
            if (!parse_strict_float(v, p.presence_penalty) || p.presence_penalty < -2.0f || p.presence_penalty > 2.0f)
                return false;
        } else if (k == "seed") {
            if (!parse_strict_int(v, p.seed)) return false;
        } else {
            return false;
        }
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    return true;
}

// Format: SREQ <req_id> <max_new> <opts> <id0,id1,...>
inline const char* parse_stream_request(std::string_view line, int max_seq, int vocab, bool speculative,
                                        StreamRequest& out) {
    out.ids.clear();
    if (line.substr(0, 5) != "SREQ ") return "invalid_request";
    const char* p = line.data() + 5;
    const char* end = line.data() + line.size();

    const auto rid = std::from_chars(p, end, out.req_id);
    if (rid.ec != std::errc{} || rid.ptr == end || *rid.ptr != ' ') return "invalid_request_id";

    const auto count = std::from_chars(rid.ptr + 1, end, out.max_new);
    if (count.ec != std::errc{} || count.ptr == end || *count.ptr != ' ' || out.max_new <= 0)
        return "invalid_max_tokens";

    const char* opts_start = count.ptr + 1;
    const char* space = nullptr;
    for (const char* q = opts_start; q < end; ++q) {
        if (*q == ' ') {
            space = q;
            break;
        }
    }
    if (!space || space == opts_start || space + 1 >= end) return "invalid_options";
    if (!parse_sampling_options(std::string_view(opts_start, size_t(space - opts_start)), vocab, out.params))
        return "invalid_options";

    const bool use_spec = speculative && !out.params.needs_logits_sampler();
    return parse_token_csv(std::string_view(space + 1, size_t(end - (space + 1))),
                           max_seq, out.max_new, vocab, use_spec, out.ids);
}

inline bool parse_cancel_request(std::string_view line, uint64_t& req_id, bool& has_id) {
    if (line == "CANCEL") {
        req_id = 0;
        has_id = false;
        return true;
    }
    if (line.substr(0, 7) != "CANCEL ") return false;
    if (!parse_strict_int(line.substr(7), req_id)) return false;
    has_id = true;
    return true;
}

}  // namespace q4iq
