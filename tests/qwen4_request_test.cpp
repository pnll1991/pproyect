#include "../third_party/qwen4_fast/csrc/serve_request.hpp"
#include "../third_party/qwen4_fast/csrc/sampler_iq.hpp"

#include <cmath>
#include <climits>
#include <cstdlib>
#include <iostream>

int main() {
    auto require = [](bool ok, int code) {
        if (!ok) {
            std::cerr << "qwen4_request_test failed at check " << code << "\n";
            std::exit(code);
        }
    };
    using q4iq::prompt_capacity;
    std::vector<int64_t> ids;
    int count;
    auto parse = [&](std::string_view line, bool spec = true) {
        const char* error = q4iq::parse_request(line, 13, 248320, spec, count, ids);
        return std::string_view(error ? error : "ok");
    };
    if (parse("REQ 3 0,248319,4") != "ok" || count != 3 || ids != std::vector<int64_t>{0, 248319, 4}) return 1;
    if (parse("REQ 3 0,1,2,3") != "context_length_exceeded" || ids.size() != 3) return 2;
    if (parse("REQ 3 0,1,2,3", false) != "ok" || prompt_capacity(13, 3, false) != 10) return 3;
    if (prompt_capacity(13, 1, true) != 12 || prompt_capacity(13, INT_MAX, true) != 0) return 4;
    for (const auto* line : {"REQ 3 ", "REQ 0 4", "REQ -1 3", "REQ 1 -1", "REQ 3 248320",
                             "REQ 2 1,", "REQ 2 1,,2", "REQ 3x 4", "REQ 3 4x", "REQ 3", "REQ 2147483648 1"}) {
        if (parse(line) == "ok") return 5;
    }
    if (parse("REQ 1 42") != "ok" || ids.size() != 1 || ids.front() != 42) return 6;

    // Stream request parsing tests
    q4iq::StreamRequest sreq;
    auto parse_s = [&](std::string_view line, int max_seq = 13, bool spec = true) {
        const char* err = q4iq::parse_stream_request(line, max_seq, 248320, spec, sreq);
        return std::string_view(err ? err : "ok");
    };
    require(parse_s("SREQ 7 3 - 10,20,30") == "ok", 7);
    require(sreq.req_id == 7 && sreq.max_new == 3 && !sreq.params.needs_logits_sampler(), 8);
    require((sreq.ids == std::vector<int64_t>{10, 20, 30}), 9);

    // Greedy speculative reserves 7 extra tokens (max_seq 13 - 3 - 7 = 3)
    require(parse_s("SREQ 8 3 ban_cjk=1;no_cache=1 0,1,2,3") == "context_length_exceeded", 10);
    // Sampled B=1 path does not need 7 speculative positions (max_seq 13 - 3 = 10)
    require(parse_s("SREQ 9 3 temp=0.6;top_k=40;top_p=0.95;min_p=0.05;rep_pen=1.1;pres_pen=0.2;seed=42;ban_cjk=1 0,1,2,3") == "ok", 11);
    require(sreq.params.needs_logits_sampler(), 12);
    require(sreq.params.ban_cjk && !sreq.params.no_cache, 13);
    require(sreq.params.top_k == 40 && sreq.params.seed == 42, 14);
    require(std::abs(sreq.params.temperature - 0.6f) < 1e-6f, 15);
    require(std::abs(sreq.params.top_p - 0.95f) < 1e-6f, 16);
    require(std::abs(sreq.params.min_p - 0.05f) < 1e-6f, 17);
    require(std::abs(sreq.params.repetition_penalty - 1.1f) < 1e-6f, 18);
    require(std::abs(sreq.params.presence_penalty - 0.2f) < 1e-6f, 19);

    for (const auto* bad : {
            "SREQ x 3 - 1", "SREQ 1 0 - 1", "SREQ 1 3  1", "SREQ 1 3 foo=1 1",
            "SREQ 1 3 temp=-0.1 1", "SREQ 1 3 temp=10.5 1", "SREQ 1 3 top_p=0 1",
            "SREQ 1 3 top_p=1.2 1", "SREQ 1 3 min_p=1.5 1", "SREQ 1 3 rep_pen=0.2 1",
            "SREQ 1 3 pres_pen=2.5 1", "SREQ 1 3 ban_cjk=2 1", "SREQ 1 3 temp=0.5; 1",
            "SREQ 1 3 temp=0.5 1,"
         }) {
        require(parse_s(bad) != "ok", 20);
    }

    uint64_t cid = 999;
    bool has_id = true;
    require(q4iq::parse_cancel_request("CANCEL", cid, has_id) && !has_id, 21);
    require(q4iq::parse_cancel_request("CANCEL 42", cid, has_id) && has_id && cid == 42, 22);
    require(!q4iq::parse_cancel_request("CANCEL ", cid, has_id), 23);
    require(!q4iq::parse_cancel_request("CANCEL abc", cid, has_id), 24);

    // Sampler CPU tests
    constexpr int V = 32;
    uint16_t mask[2] = {0, 0};
    mask[0] = (1u << 5);  // ban token 5
    std::vector<uint8_t> seen(V, 0);
    seen[4] = 1;

    // 1. Greedy argmax + ban mask + tie break
    {
        std::vector<float> logits(V, 0.0f);
        logits[5] = 10.0f;  // banned
        logits[3] = 4.0f;
        logits[7] = 4.0f;   // lower index 3 wins tie
        q4iq::SamplingParams p;
        p.ban_cjk = true;
        q4iq::Rng64 rng(1);
        require(q4iq::sample_logits_cpu(logits.data(), V, p, mask, seen, rng) == 3, 25);
    }

    // 2. Repetition & presence penalties
    {
        std::vector<float> logits(V, 0.0f);
        logits[4] = 3.0f;   // seen -> 3.0 / 1.5 - 0.5 = 1.5
        logits[6] = 2.0f;   // unseen -> wins
        q4iq::SamplingParams p;
        p.repetition_penalty = 1.5f;
        p.presence_penalty = 0.5f;
        q4iq::Rng64 rng(1);
        require(q4iq::sample_logits_cpu(logits.data(), V, p, mask, seen, rng) == 6, 26);
    }

    // 3. min_p + top_k + top_p + deterministic seed
    {
        std::vector<float> base(V, -50.0f);
        base[2] = 5.0f;
        base[5] = 9.0f;  // banned
        base[10] = 4.8f;
        base[11] = 4.7f;
        base[12] = 0.0f; // pruned by min_p=0.1
        q4iq::SamplingParams p;
        p.ban_cjk = true;
        p.temperature = 0.8f;
        p.min_p = 0.1f;
        p.top_k = 3;
        p.top_p = 0.95f;
        std::vector<int64_t> seq_a, seq_b;
        q4iq::Rng64 r1(12345), r2(12345);
        for (int s = 0; s < 16; ++s) {
            auto l1 = base, l2 = base;
            int64_t t1 = q4iq::sample_logits_cpu(l1.data(), V, p, mask, {}, r1);
            int64_t t2 = q4iq::sample_logits_cpu(l2.data(), V, p, mask, {}, r2);
            require(t1 == t2, 27);
            require(t1 == 2 || t1 == 10 || t1 == 11, 28);
            seq_a.push_back(t1);
            seq_b.push_back(t2);
        }
        require(seq_a == seq_b, 29);
    }

    std::cout << "Qwen4 REQ/SREQ/Sampler admission passed\n";
}
