/*
 * qwen4_jolt_sc100m_cpu_ref.c — Bit-Exact C11 CPU Reference for Qwen4-Jolt 100M+ SwarmChamber.
 * Compiled with: gcc -O3 -std=c11 -Wall -Wextra -Werror -ffp-contract=off
 */
#define _POSIX_C_SOURCE 200809L
#include "qwen4_jolt_sc100m_core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    uint32_t seed = 0x5157344Au; /* "QW4J" */
    uint32_t n_cands = Q4SC_TOTAL_CANDS;
    if (argc > 1) {
        unsigned long v = strtoul(argv[1], NULL, 10);
        if (v > 0ul && v <= Q4SC_TOTAL_CANDS) n_cands = (uint32_t)v;
    }

    uint64_t clean = 0ULL, repaired = 0ULL, quarantined = 0ULL, total_evals = 0ULL;
    uint64_t parity_xor = 0ULL;

    double t0 = now_sec();
    for (uint32_t u = 0u; u < n_cands; ++u) {
        uint32_t ev = 0u;
        uint64_t mx = 0ULL;
        uint32_t v = q4sc_run_candidate_5phase(u, seed, &ev, &mx);
        if (v == 1u) clean++;
        else if (v == 2u) repaired++;
        else quarantined++;
        total_evals += (uint64_t)ev;
        parity_xor  ^= mx;
    }
    double dt = now_sec() - t0;

    int ok = ((clean + repaired + quarantined == (uint64_t)n_cands) && quarantined > 0ULL && clean > 0ULL && repaired > 0ULL);
    printf("{\"status\":\"%s\",\"backend\":\"cpu_c11\",\"candidates\":%u,"
           "\"clean\":%llu,\"repaired\":%llu,\"quarantined\":%llu,"
           "\"total_evals\":%llu,\"t_wall_ms\":%.3f,\"mevals_per_s\":%.2f,"
           "\"parity_digest\":\"0x%016llx\"}\n",
           ok ? "PASS" : "FAIL", n_cands,
           (unsigned long long)clean, (unsigned long long)repaired, (unsigned long long)quarantined,
           (unsigned long long)total_evals, dt * 1000.0,
           (dt > 1e-9) ? ((double)total_evals / dt / 1e6) : 0.0,
           (unsigned long long)parity_xor);
    return ok ? 0 : 1;
}
