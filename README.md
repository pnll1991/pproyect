<div align="center">

<img src="assets/pproyect.svg" alt="pproyect double-P monogram" width="88" height="88" />

# pproyect

**Run Qwen4 or Inkling 2 Mini locally on a single 24 GB RTX 3090.**

[Qwen4 benchmark](#qwen4-on-one-24-gb-rtx-3090) · [Qwen4 setup](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) · [Inkling setup](#quick-start) · [Pi integration](#systemd-service-and-pi-connection) · [Licenses](#origin-credits-and-license)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![tests](https://github.com/pnll1991/pproyect/actions/workflows/tests.yml/badge.svg)](https://github.com/pnll1991/pproyect/actions/workflows/tests.yml)

</div>

## Qwen4 on one 24 GB RTX 3090

We placed 12 reference numbers throughout a [synthetic order log](tests/qwen4_500k.py) and asked Qwen4 to return them in a specific order. **It got all 12 right.** Reading all 500,000 input tokens took **74.97 seconds** with no cached prefix.

| Stage | Tokens | Throughput |
| :--- | ---: | ---: |
| Prefill | 500,000 | **6,669.5 tok/s** |
| Decode | 1,024 | **264.5 tok/s** |

**78.93 seconds for the full request** · Qwen4-35B-A3B-obliterated · INT8 KV cache · DFlash2 Q4

This was one run of the native engine on December 12, 2026, with the model already loaded. Prefill includes the first output token. The total includes sending input IDs and receiving the response. All 1,024 output tokens matched the reference.

[Raw measurements](docs/qwen4-3090-history.json) (`history[3]`) · [Build and serve Qwen4](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) · [What happens after an edit?](#editing-a-long-prompt)

## Choose an engine

Run **one engine at a time** on the reference GPU (`sm_86`). Each has its own build, weights and server.

### Qwen4-35B-A3B

`qwen4_fast_iq` builds on [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) and uses DFlash2 for speculative decoding. The [Chat Completions server](serve/qwen4_fast_server.py) provides live incremental SSE streaming and cancellation, zero-extra-VRAM KV-head prefix shielding (`--prefix-cache-min-tokens`), native GPU CJK masking, seeded sampling, XML tool-call validation and loop detection. You can connect it to Pi in T3 Code.

[Setup and context profiles](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) · [Implementation notes](docs/QWEN4-STRATA-NOTES.md)

### Inkling 2 Mini

`maya-ik2` runs a 26B looped MoE with the official DSpark drafter. It builds on [Project Maya](https://github.com/mw00/project-maya), [Strata](https://github.com/Niko1221/Strata) and [maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini), with CUDA optimizations for Ampere.

[Quick start](#quick-start) · [Performance](#measured-performance-before-vs-after-rtx-3090) · [Parity tests](#parity-determinism-and-test-verification) · [Architecture](#architecture)

> **Verification status** — The speed, power, register and parity figures in this README describe earlier builds and specific workloads. Changes to the verifier and prefill buffers require a fresh GPU run before applying those figures to the current source. See the [audit, design decisions and release checks (Spanish)](docs/AUDITORIA.md).

## At a glance

|  | Inkling 2 Mini — `maya-ik2` | Qwen4-35B-A3B — `qwen4_fast_iq` |
|---|---|---|
| **Model** | 26B looped MoE + official DSpark drafter | 35B-A3B MoE + DFlash2 drafter |
| **Selected workloads** | **441.8 tok/s** on a code edit with hybrid speculation | [Upstream results](third_party/qwen4_fast/README.md) of **654 tok/s** on a short edit and **168 tok/s** at 256K |
| **Context** | 131,072 tokens with FP8 KV or 196,608 without the drafter | 512K INT8 · 1M INT4 (fit test only) |
| **Parity** | KL `0.0 / 0.0 / 0.0`, `512/512` greedy | `0`-diff speculative vs plain |
| **Serving** | OpenAI + Anthropic `/v1`, Pi-ready | OpenAI-compatible SSE streaming/cancel, KV-head shield, native GPU CJK mask & seeded sampling |
| **Deep dive** | [Performance](#measured-performance-before-vs-after-rtx-3090) · [What changes](#what-changes-in-pproyect) | [Second engine](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) |

### Inkling 2 Mini benchmark summary

<div align="center">

| Code editing | FP8 Flash @ 131K | Idle power (P8) | Cold start | Free VRAM | Register spills |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **441.8 tok/s** | **69.7 TFLOPS** | **28.65 W** | **2.50 s** | **2,252 MiB** | **0 / 82 kernels** |

<sub>Measured on one RTX 3090 (24 GB, `sm_86`) against base commit `2ae5a75` — full tables below.</sub>

</div>

<details>
<summary><strong>Contents</strong></summary>

- [Qwen4 benchmark](#qwen4-on-one-24-gb-rtx-3090)
- [Choose an engine](#choose-an-engine)
- [Inkling 2 Mini results](#executive-summary)
- [Measured performance: Before vs After](#measured-performance-before-vs-after-rtx-3090)
- [Architecture](#architecture)
- [Repository map](#repository-map)
- [What changes in `pproyect`](#what-changes-in-pproyect)
- [Parity, determinism and test verification](#parity-determinism-and-test-verification)
- [Inkling 2 Mini quick start](#quick-start)
- [`systemd` service and Pi connection](#systemd-service-and-pi-connection)
- [Qwen4 setup and profiles](#second-engine-qwen4-35b-a3b-qwen4_fast_iq)
- [Key environment variables](#key-environment-variables-ik2_)
- [Known limitations](#known-limitations)
- [Origin, credits and license](#origin-credits-and-license)

</details>

---

## Executive summary

**Inkling 2 Mini** and its **DSpark** drafter (`mtp.safetensors`) fit together in 24 GB of VRAM. The server exposes OpenAI- and Anthropic-compatible endpoints under `/v1`.

Inkling is a 26B mixture-of-experts model. It runs layers 6–17 of its 24 layers three times, for 48 layer visits per token. It uses 128 NVFP4/Q8_0 experts, sliding-window and global attention with relative bias, and short convolutions.

The following results compare five rounds of Inkling optimization against commit `2ae5a75`.

- **+57.1% on code editing with Hybrid N-gram4 + DSpark (AIMD `T=8→16→32` in a CUDA Graph):** from `281.2` to **`441.8 tok/s`** (`13` hybrid steps, `87.0%` acceptance, exact `320/320` `0-diff` parity; `IK2_HYBRID_NGRAM=1`, `IK2_HYBRID_MAX_T=32`).
- **+57.0% on FP8 Flash Attention at 131K:** from `44.4` to **`69.7 TFLOPS`** (`18.53 → 11.81 ms`), with **0 spills** across `82/82` hot kernels.
- **+78.8% on decoding at 55K context:** **`251.7 tok/s`** sustained (`264.1 tok/s` peak, `687` valid JSON+needle tokens, `1.226 J/tok`).
- **+18.9% at 130K context (`92.0 tok/s`)** with exact automatic bypass (`spec == plain == --parallel 2`, identical SHA256).
- **−82.7% idle power with the model loaded:** from `165.64 W` to **`28.65 W`** in real **P8** state (`210/405 MHz`).
- **+1,183 MiB of free VRAM** with model and drafter resident (`1,069 → 2,252 MiB` free in 24 GB).
- **−45.0% cold start** (`4.54 → 2.50 s`).
- **Numerical parity intact:** `KL = 0.0 / 0.0 / 0.0` (128 / 16K / 65K), `512/512` greedy `plain == spec`, `6/6` HTTP workloads 100% deterministic across `5/5` repetitions and **0 regressions** across the whole test suite.

---

## Measured performance: Before vs After (RTX 3090)

Test hardware: **1× NVIDIA RTX 3090 (24 GB GDDR6X, `sm_86`, 310 W power limit, PCIe Gen3 x16)**, weights `Inkling-2-Mini-Maya-L-NVFP4.gguf` + `mtp.safetensors` drafter, **FP8** KV cache, cold prompt on every run (`IK2_SLOT_KEEP=0`, median of 5 repetitions in R4/R5, NVML trapezoidal integration).

### Kernels, startup, idle power and VRAM

| Metric | Base (`2ae5a75` / R0) | `pproyect` (R4 idle / R5) | Improvement |
|---|---:|---:|---:|
| **FP8 Flash Attention (131K)** | `44.4 TFLOPS` (`18.53 ms`) | **`69.7 TFLOPS`** (`11.81 ms`, R5) | **+57.0%** |
| **NVFP4 MoE Prefill (`k23`)** | `9.115 ms` | **`7.350 ms`** (R4 idle; `7.306 ms` min) | **−19.4%** |
| **Cold HTTP start** | `4.543 s` | **`2.497 s`** (R4 idle, CV 1.7%) | **−45.0%** |
| **Loaded idle power (P8)** | `165.64 W` | **`28.65 W`** (`210/405 MHz`, R4) / **`+0.04 W`** delta in R5 | **−82.7%** |
| **Free VRAM (model + drafter)** | `1,069 MiB` | **`2,252 MiB`** (R5, −51.2 MiB extra with `fold_w_q8`) | **+1,183 MiB** |
| **Spills in hot kernels (`cuobjdump`)** | Yes (multiple) | **`0` spills in `82 / 82` kernels** | **100% clean** |

### End-to-End HTTP Workloads (`/v1/chat/completions`, `temperature=0`)

| Workload | Base R0 (tok/s) | R4 (idle GPU, 5x med.) | R5 (official 5x under VNC\*) | R5 preview without VNC (`n=1`) | Best gain vs R0 |
|---|---:|---:|---:|---:|---:|
| **`structured_json`** (12 GPUs, valid schema) | `242.1` | **`272.0`** (`1.136 J/tok`) | `266.3` (`1.158 J/tok`) | **`284.2`** (`1.084 J/tok`) | **+12.4% (+17.4% preview)** |
| **`long_ctx_55k`** (needle + 16-node JSON, `c=687`) | `140.8` | `244.1` (`c=34`) | **`251.7`** (`264.1` peak, `1.226 J/tok`) | — | **+78.8%** |
| **`code_python`** (module + 4 pytest tests, `c=1190`) | `219.8` (`c=900`) | **`229.8`** (`1.345 J/tok`) | `229.3` (`233.5` peak, `1.340 J/tok`) | **`235.4`** (`1.249 J/tok`) | **+4.5% (+7.1% preview)** |
| **`code_python_900`** (`c=900`, R0 parity) | `219.8` | — | **`224.4`** (`231.9` peak, `1.374 J/tok`) | — | **+2.1% (under VNC)** |
| **`prose_spanish`** (free prose, `c=333`) | `112.0` | **`123.4`** (`2.493 J/tok`) | `118.9` (`2.585 J/tok`) | **`124.8`** (`2.460 J/tok`) | **+10.2% (+11.4% preview)** |
| **`ctx_130k`** (needle + report, `p=130K, c=262`) | `77.4` | **`92.0`** (`3.340 J/tok`) | `89.2` (`plain: 87.8`, `par2: 87.7`) | **`92.0`** (`3.336 J/tok`) | **+18.9%** |

### Prefill Speed (TTFT)

| Workload | Base R0 | `pproyect` (R4 / R5) | Improvement |
|---|---:|---:|---:|
| **Short prefill (`code_python`, 107 tok)** | `532.8 tok/s` | **`865.2 tok/s`** (`0.12 s` TTFT) | **+62.4%** |
| **Short prefill (`structured_json`, 127 tok)** | `765.3 tok/s` | **`996.2 tok/s`** (`0.12 s` TTFT) | **+30.2%** |
| **Medium prefill (`long_ctx_55k`, 54.7K tok)** | `3,418.2 tok/s` | **`3,865.5 tok/s`** (`3,760` under VNC) | **+13.1%** |
| **Deep prefill (`ctx_130k`, 130.3K tok)** | `2,645.9 tok/s` (`49.26 s`) | **`3,197.0 tok/s`** (`40.76 s`, −8.5 s) | **+20.8%** |

> **Transparent telemetry note (\*):** R4 was measured with the GPU completely idle (`27.53 W` empty → `28.65 W` loaded in P8). The official 5-run R5 pass ran with an active remote-desktop session (`wayvnc` + `Hyprland` + `Electron`, `42.26 W` empty → `42.30 W` loaded, **+0.04 W** of real `pproyect` overhead), which uniformly shifted memory-bound workloads by ~4–5% down (confirmed because the unchanged `ctx_130k_plain` dropped from `92.0` to `87.8 tok/s` and `decode+cuBLAS` in `ik2_pf_bench` went from `11.92` to `13.93 ms`). Even so, R5 set new records in **FP8 Flash 131K (`69.7 TFLOPS`)**, **`long_ctx_55k` (`251.7 tok/s`, `c=687`, 58 NVML samples)** and **free VRAM (`2,252 MiB`)**.

---

## Architecture

```mermaid
flowchart TD
    Client["Clients (Pi, OpenAI SDK, Anthropic SDK, curl)"] --> HTTP["serve/server.py (/v1/chat/completions, /v1/messages)"]
    HTTP --> Tel["serve/telemetry.py (P8-safe, IDLE_S=10s, shutdown API)"]
    HTTP --> Engine["build/maya-ik2 (--serve / --parallel N)"]

    Engine --> PF["Chunked prefill (chunk=4096)"]
    PF --> FA["attn_flash FP8 (swizzled reg unpack + e4m3x4_h4_s8, 69.7T)"]
    PF --> K23["experts_pf_nvfp4 k23 (tiles 128, NVFP4 -> Tensor Cores)"]

    Engine --> CTL{"SpecCtl (P < draft_max_p & deterministic if temp<=0)"}
    CTL -->|"B = 1 (plain or P >= 65K)"| FT["fast_token (CUDA Graph, 0 host sync)"]
    CTL -->|"B = 2..8 (speculative)"| DR["DSpark Drafter (propose & write_context CUDA Graphs)"]

    FT --> FTK["attn_decode_mma FP8 (REG:96) + experts_down_mma_combine_conv + mv_q8p"]
    DR --> DRK["fold_w_q8 INT8 (-51.2 MiB) + q8_tile + draft_mv_bf16_bf16 + RoPE FP64"]
    DRK --> FB["fast_block (CUDA Graph verify B tokens)"]
    FB --> FBK["mv_q8p_block<4,2,T> (REG:64, 0.0 ULP) + rms_multi(T) + attn_block_mma"]
```

## Repository map

```
pproyect/
├── src/ik2/                 Inkling CUDA kernels, DSpark drafter, speculative controller
├── serve/                   OpenAI/Anthropic server, telemetry, loop guards, Qwen4 wrapper
├── third_party/qwen4_fast/  Qwen4 engine snapshot (csrc/, tools/, profiles/, benchmarks/)
├── include/                 shared engine headers (incl. the HIP compat layer)
├── tools/                   tokenizers, packers, calibration and benchmark harnesses
├── docs/                    MODELS, SETTINGS, agent bench — and the Qwen4/Strata notes
├── tests/                   engine contract tests
└── build/                   generated by CMake — the maya-ik2 binary lands here
```

---

## What changes in `pproyect`

The original performance changes below preserve the weight format. The current fork also includes Qwen4 serving, the Inkling deep loop and CPU regression tests.

### 1. CUDA attention and projection kernels (`src/ik2/ik2_kernels.cu`, `src/ik2/ik2_kernels.cuh`)
- **FP8 Flash Attention (`sm_86`, 69.7 TFLOPS at 131K):** direct FP8→FP16 unpack from swizzled shared memory into registers with `e4m3x4_h4_s8`, HMMA latency hiding by interleaving the 8 accumulators and occupancy tuning to 2 CTAs/SM with **0 spills**.
- **FP8 decode attention (`attn_decode_mma_kernel<uint8_t>`):** streaming in 4 `ka[4]` registers + `__launch_bounds__(kWaNW * 32, sizeof(KVT) == 1 ? 5 : 4)`, cutting pressure from **`REG:128 → REG:96, STACK:0`** (+25% SM occupancy: 5 blocks/SM in FP8; FP16 at `REG:128, STACK:0`).
- **Bit-exact Q8 blocks (`mv_q8p_block_kernel<4, 2/4, T>` + `i8x4_to_f32_exact`):** bit-exact `int8→fp32` conversion via `PRMT + FADD` (zero `I2F`), loading in 4-token halves with no shared memory or barriers: **`REG:118 → REG:64, STACK:0`** for `T=8`, saving **`−0.94 ms`** per `B=8` verification window at **0.0 ULP** vs. the `T=1 mv_q8p_kernel`. `i8x4_to_f32_exact` also accelerates `mv_q8p_kernel` (`REG:39`) and `argmax_gemv_q8_part_kernel` (`REG:40`).
- **`experts_down_mma_combine_conv` fusion (`REG:56, STACK:0`):** self-resetting 144-slot atomic tail over `W.sync_d + 64` fusing the NVFP4 *down* projection + MoE combine + short convolution + residual add in a single launch (`−0.12 ms` per token in `fast_token`).
- **Multi-token `rms_multi(..., int T)`:** fuses 3 `k::rms` calls into 1 launch for each of the 24 visits in `fast_block` (`−48` launches per verification step).
- **`mv_f16` for narrow rows (`N <= 256`):** uses `WARPS=2` (`64` CTAs over 82 SMs) + `__ldg`.

### 2. DSpark drafter and VRAM savings (`src/ik2/ik2_draft.cu`, `src/ik2/ik2_draft.hpp`)
- **Row-wise symmetric INT8 quantization of the Markov matrix (`fold_w_q8` + `fold_scale`):** generated at load with `quantize_f16_rows_q8_kernel` (`REG:30, STACK:0`), frees the temporary FP16 matrix saving **51.2 MiB of VRAM** and halves the DRAM read of the Markov head via `k::argmax_gemv_q8`.
- **Full CUDA graphs for `propose()` and `write_context()`:** captures the whole drafter in a graph with one-time cuBLAS warmup and pinned-memory metadata (`cudaHostAlloc`).
- **`propose(7)` step sped up to `~2.52 ms`:** drafter-only `k::q8_tile` (1-limb FP16 Tensor Core) + `k::draft_mv_bf16_bf16` (`REG:39, STACK:0`) replacing 7 `cublasGemmEx(T=1)` calls in the Markov RNN + `k::draft_mv_bf16_block` (`T=1..4`) in `write_context`.
- **RoPE drift fix at 130K (`draft_ctx_kv_store_kernel`, `REG:22, STACK:0`):** our unit tests at `pos0=130014` caught a `0.004` drift from using `__expf`; replaced with FP64 binary exponentiation (6 bits) + FP64 range reduction (`~1e-11 rad` in the argument, `~1e-6 rad` via `__sincosf`).

### 3. Speculative controller, multi-slot and fixed bugs (`src/ik2/ik2_main.cu`)
- **Exact determinism in greedy mode (`SpecCtl`):** feeding the controller wall-clock times (`now() - ts`) during `temperature=0` made the `B` width sequence vary between runs and produced 1-ULP ties in prose at 55K. Now `begin_request(P, temp <= 0)` keeps decisions 100% deterministic in greedy mode (while still reporting real measured times in `IK2_STATS`), and keeps live dynamic adaptation for sampling (`temp > 0`).
- **Full `draft_max_p` bypass (≥65K) on every path:** applied in single-slot, CLI and **`serve_multi` (`--parallel > 1`)** in both prefill (`want_draft`) and plain decoding, removing the redundant sync after `spec_step`. At 130K, `spec`, `plain` and `--parallel 2` produce **bit-identical** output (`SHA 726c4fda441d2224`).
- **Inherited R0 contract fixes:** exact rollback of the KV ring and the drafter `f_rnn` in single-slot; correct application of `loop_guard` penalties (`penalty_repeat`/`freq`/`present`) in `--serve` mode; and real telemetry in the `DONE` line.

### 4. P8 idle efficiency and clean shutdown (`serve/telemetry.py`, `serve/server.py`)
- **Real P8 state when idle (`28.65 W` vs `165.64 W`):** `IDLE_S = 10.0` and `start_watched=False` in the server let the RTX 3090 drop from P2 to P8 (`210/405 MHz`) without frequent polls blocking the downclock, preserving `start_watched=True` by default for full test compatibility.
- **Explicit shutdown API (`Telemetry.shutdown()` / `reset_shutdown()` / `Monitor.shutdown()`):** replaces the `_SHUTTING_DOWN` monkey-patch with per-instance and module-level `threading.Event`s, giving clean `SIGTERM` stops (`~0.6–1.5 s`, `rc=0`, zero tracebacks).

---

## Parity, determinism and test verification

### Kernel and register audit
- **`cuobjdump -res-usage`:** **`82 / 82`** hot kernels with **`STACK:0` and `LOCAL:0` (`all_zero_spill=True`)**.
  - `mv_q8p_block_kernel<4,2,8>`: `REG:64, STACK:0`
  - `attn_decode_mma_kernel<uint8_t>`: `REG:96, STACK:0` (`<uint16_t>`: `REG:128, STACK:0`)
  - `experts_down_mma_combine_conv`: `REG:56, STACK:0`
  - `argmax_gemv_q8_part_kernel`: `REG:40, STACK:0`
  - `draft_mv_bf16_bf16_kernel`: `REG:39, STACK:0`
  - `quantize_f16_rows_q8_kernel`: `REG:30, STACK:0`
  - `draft_ctx_kv_store_kernel`: `REG:22, STACK:0`

### Historical GPU and integration test results

| Test | Result | Coverage |
|---|---|---|
| `kl_128` / `kl_16k` / `kl_65k` | **`max_kl = 0.0` / `0.0` / `0.0`** (`top1 16/16, 8/8, 8/8`) | Exact logit parity at short, medium and deep context |
| `greedy_512` | **`512 / 512` `plain == spec`** (`64/64` vs R0) | Exact equivalence between the plain and speculative-block paths |
| `serve_contract` | **`PASS`** (`quit_s=0.666s`) | `DONE` telemetry, active penalties, exact rollback and clean `QUIT` |
| `ctx_130k` vs `plain` vs `--parallel 2` | **Identical `SHA 726c4fda441d2224`** | Exact equivalence at 130K across single-slot, no-drafter and multi-slot |
| HTTP determinism (6 workloads × 5 runs) | **`6 / 6` 100% deterministic and valid** | `code_python`, `code_python_900`, `structured_json`, `prose_spanish`, `long_ctx_55k`, `ctx_130k` |
| `./build/ik2_kernels_test` | **`all passed`** (`37.55 s`) | Includes `q8_tile_f32` `T=1..8`, `argmax_gemv_q8`, `experts_down_mma_combine_conv` (2 steps), `draft_mv_bf16_*`, `draft_ctx_kv_store` (wrap `pos0=13` and `130014`), `rms_multi(T=8)` |
| `unittest serve/test_telemetry.py serve/test_loop_guard.py` | **`95 / 95 OK`** (`29 + 66`) | P8 telemetry/shutdown contract and loop guards |
| Tests generated in `code_python.txt` | **`4 / 4 PASS`** | Real execution of the TTL LRU Cache module generated by the model |

### Historical reviewer scores (subjective, R0 → R5)

| Round | Judge A — Opus 5.5 (Systems and CUDA) | Judge B (Quality, Parity and Efficiency) | Main milestone |
|---|---:|---:|---|
| **R0** (`2ae5a75`) | `6.40` (`6.8 / 6.4 / 6.0`) | `6.17` (`6.5 / 6.2 / 5.8`) | Starting baseline and initial audit |
| **R1** | `7.27` (`7.6 / 6.9 / 7.3`) | `6.73` (`7.3 / 6.2 / 6.7`) | FP8 flash +36%, `k23`, −711 MiB VRAM, 4 contract bugs fixed |
| **R2** | `8.17` (`8.1 / 8.5 / 7.9`) | `8.23` (`8.1 / 8.6 / 8.0`) | KL `0.0` parity restored, clean shutdown, 16K prefill +55% |
| **R3** | `8.43` (`7.9 / 9.1 / 8.3`) | `8.20` (`8.2 / 8.7 / 7.7`) | Flash 131K 69.4T (2 CTAs/SM, 0 spills), startup `2.44 s` |
| **R4** | `8.90` (`8.6 / 9.2 / 8.9`) | **`9.63` (`9.5 / 9.8 / 9.6`) ✓** | P8 idle `28.7 W`, drafter graphs, 130K bypass (`92.0 tok/s`), `mv_q8p_block` |
| **R5** | `8.93` (`8.6 / 9.3 / 8.9`) | *(subagent API 404)* | `fold_w_q8` (−51 MiB), `mv_q8p_block` `REG:64`, `attn_decode` `REG:96`, RoPE 130K FP64, `serve_multi` 130K, deterministic `SpecCtl`, expanded test suite |

> **Why free prose plateaus at ~124–128 tok/s on the RTX 3090:** the empirical `B=1..8` sweep in Spanish shows the pretrained `mtp.safetensors` drafter only accepts **28.4%** at step 1 (`plain: 127.9`, `SpecCtl: 123–125`, `B=2: 103.7`, `B=4: 86.1`, `B=8: 61.8 tok/s`). `SpecCtl` doubles the speed vs. fixed speculation and operates near the plain-decode bandwidth ceiling of the RTX 3090 without retraining weights or sacrificing `0.0` KL.

---

## Quick start

These steps build **Inkling 2 Mini**. For **Qwen4**, follow the [Qwen4 setup](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) instead.

### Requirements
- **Linux** or **Windows (MSVC)**, CMake `>= 3.24`, Ninja and Python `>= 3.10`.
- **NVIDIA CUDA** `12.8+ / 13.x`, GPU `sm_80+` (24 GB for the full resident model, or 8 GB+ with `docs/inkling2-mini/ik2-mini-8gb.json`) **or AMD ROCm/HIP**.

### 1. Clone and install the Python dependencies

```bash
git clone https://github.com/pnll1991/pproyect.git pproyect && cd pproyect
python3 -m venv .venv && source .venv/bin/activate
pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" huggingface_hub
```

### 2. Build the engine (CUDA)

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU (`86` for RTX 3090, `89` for RTX 4090, `120` for RTX 5090):

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=ON

cmake --build build -j 1 --target pproyect ik2_kernels_test
```

*(For AMD HIP: `-DSTRATA_ENABLE_HIP=ON -DSTRATA_HIP_IK2_SPIKE=ON -DSTRATA_PREFILL_MMQ=ON` with your `AMDGPU_TARGETS`.)*

### 3. Weights and tokenizer

```bash
# GGUF weights + official DSpark drafter
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models

# Generate the local tokenizer
python tools/strata_tokenizer.py \
  --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --out ik2 \
  --chat-template tools/ik2/chat_template.jinja \
  --check
```

The launcher uses [the 131072-token text profile](docs/inkling2-mini/pproyect-text.json) with the two files above. It preserves the [Maya-L vision profile](docs/inkling2-mini/pproyect.json) when `models/Maya-L/Inkling-2-Mini-Uncensored-Maya-L-NVFP4.gguf`, `models/mmproj-BF16.gguf` and executable `build-vision/bin/maya-vision` are all present. Set `PPROYECT_CONFIG` or pass `--config` to pin a profile.

For text sessions starting around 120,000 tokens, the [Maya-L NVFP4 long-context profile](docs/inkling2-mini/pproyect-long.json) reserves **196,608 tokens** for the rendered prompt and reply together. It requires the Maya-L NVFP4 file above and the Inkling tokenizer. The 131,072-token profiles stop drafting at 65,536 tokens. The long profile leaves the drafter unloaded and uses that GPU memory for a larger FP8 KV cache. A rendered prompt of 120,000 tokens leaves 76,608 for the reply. Start it on a free GPU with `./pproyect.sh --config docs/inkling2-mini/pproyect-long.json` and set your client's context window to `196608`.

### 4. Test and start the server

Run the CPU checks with or without a resident engine. The CUDA test needs a free GPU. Run it before launching either model on a 24 GB card.

```bash
python -m unittest serve.test_inkling2_frontend serve.test_deep_loop serve.test_qwen4_fast_server serve.test_qwen4_protocol
python -m unittest discover -s tests -p 'test_pproyect*.py'
# On a free GPU only
./build/ik2_kernels_test
./pproyect.sh
```

In a second terminal, check readiness with `curl -fsS http://127.0.0.1:18000/health`. The launcher runs in the foreground. Use the service below as an alternative way to launch it.

The `inkling-2-mini-deep` alias enables up to three candidate generations by default and an optional text verifier. This multiplies compute and can increase latency. Only completed candidates vote, and an incomplete verifier cannot replace a finished answer. The verifier receives text summaries, so image-dependent answers are best checked against the original image.

---

## `systemd` service and Pi connection

Both servers listen on `http://127.0.0.1:18000` by default. Start only the one you intend to use. In Pi, set the provider URL in `~/.pi/agent/models.json` to `http://127.0.0.1:18000/v1` and match the context window to the running server.

| Server profile | Model ID | Pi `contextWindow` |
|---|---|---:|
| Qwen4 with `--max-seq 524544` | `qwen4-35b-a3b-obliterated` | `524544` |
| Qwen4 with default settings | `qwen4-35b-a3b-obliterated` | `131072` |
| Inkling 2 Mini with the text profile | `inkling-2-mini` | `131072` |

Check the running server with `curl -fsS http://127.0.0.1:18000/v1/models`. Leave room in the context window for the reply and, for multi-token DFlash requests, seven extra verification positions.

### Optional Inkling service

To start Inkling automatically on Linux, save this user unit as `~/.config/systemd/user/maya-inkling.service`.

```ini
[Unit]
Description=pproyect (maya-ik2 fork) - Inkling 2 Mini local OpenAI/Anthropic server
After=network.target

[Service]
Type=simple
WorkingDirectory=%h/Projects/pproyect
Environment=PATH=/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
Environment=LD_LIBRARY_PATH=/opt/cuda/lib64
ExecStart=%h/Projects/pproyect/pproyect.sh
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now maya-inkling.service
```

Before switching to Qwen4, stop the Inkling service with `systemctl --user stop maya-inkling.service`.

---

## Second engine: Qwen4-35B-A3B (`qwen4_fast_iq`)

The [Qwen4 engine](third_party/qwen4_fast/README.md) is a local adaptation of [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast). The [server](serve/qwen4_fast_server.py) formats prompts, parses XML tool calls and checks for loops. On the 24 GB profile, the engine caps verification at 128 positions for context windows up to 262,144 and 64 for larger windows. It leaves the `T=256` graph inactive.

```mermaid
flowchart LR
    Agent["Agent (Pi / T3 Code)"] --> Wrap["serve/qwen4_fast_server.py<br/>template · live SSE/cancel · tool-calls<br/>loop & CJK mask · seeded sampler"]
    Wrap -->|"SREQ / CANCEL"| Engine["qwen4_fast_iq<br/>IQ3_XXS + PLE (uva/mmap) + DFlash2 + CJK mask"]
    Engine -->|"PRG / TOK / END (0-diff)"| Wrap
    Wrap --> Agent
```

| Profile | Server flags | Context / KV | RTX 3090 result |
|---|---|---|---|
| Local benchmark | `--max-seq 524544 --kv int8` | 512K / INT8 | 6,669.5 input tok/s at 500,000 tokens, all 10,240 experts resident |
| Wrapper default | `--max-seq 131072 --kv int8` | 128K / INT8 | Prefill ~5,337 tok/s (`pp8192`) |
| Memory fit test | `--max-seq 1048576 --kv int4` | 1M / INT4 | [Upstream](third_party/qwen4_fast/README.md) measured 119 tok/s at 1M with speculative decoding |

### Editing a long prompt

Send the full document with each request. When the beginning matches the previous request, the engine can restore a checkpoint and process only the remaining tokens. The closer an edit is to the end, the more work the engine can reuse.

| 500,000-token order log | Tokens reused | Tokens processed | Previous build | Local build |
|---|---:|---:|---:|---:|
| First read | 0 | 500,000 | 80.56 s | 78.93 s |
| One digit changed at token 469,978 | 468,992 | 31,008 | 80.49 s | 8.64 s |
| Next edit at token 311,991 | 253,952 | 246,048 | 80.64 s | 42.48 s |

Each row represents one native request per build. The previous build processed the full input every time. For each version of the log, the two builds returned the same 1,024 tokens. In a separate run, changing only the final question took **3.64 s**. See the [measurements](docs/qwen4-3090-history.json) and [test procedure in Spanish](docs/AUDITORIA.md#qwen4-en-la-rtx-3090).

With enough free VRAM, the SM86 engine processes up to six 1,024-token blocks together. At startup it checks each wider FP16 matrix multiplication against a 1,024-row reference and logs `pf_chunk` and `pf_batch`.

The [upstream benchmarks](third_party/qwen4_fast/README.md) cover other workloads. They report 290 tok/s on prose, 337 tok/s on code and 654 tok/s on a short hybrid edit. The [archived RTX 3090 trials](third_party/qwen4_fast/benchmarks/rtx3090/) also include INT8 results at 256K and 512K.

### Build and serve Qwen4

1. Clone the repository, activate a Python environment and install the CUDA toolkit. The build below targets CUDA 12.8 or later.
2. Install NumPy and PyTorch in that environment. The [weight packer](third_party/qwen4_fast/tools/pack_gguf_iq.py) needs both to prepare the DFlash2 drafter.
3. From `third_party/qwen4_fast/`, follow step 1 of [the upstream quick start, section 4.5](third_party/qwen4_fast/README.md) to download and pack the GSQ-RCO IQ3_XXS weights, IQ4_NL PLE table, tokenizer and Q4 DFlash2 drafter.
4. Return to the repository root and run the commands below.

The default `--ple-io uva` configuration pins about 11.5 GiB of **system RAM** in addition to GPU memory. Add `--ple-io mmap` as an opt-in low-RAM mode (`~1.3 GB VmRSS`, saving ~10.6 GiB of host RAM and cutting startup from `26.0 s` to `12.0 s` with `0-diff` parity, at `34–42%` lower decode throughput). On a 24 GB card, stop any other inference engine before starting Qwen4. See the [memory notes](AGENTS.md).

```bash
# In the activated Python environment
python -m pip install transformers tokenizers jinja2

# Build the engine (multi-arch sm_86 + sm_89 + sm_120). The binary is a local build product.
nvcc -O3 -std=c++17 --use_fast_math \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 \
  third_party/qwen4_fast/csrc/engine_iq.cu -lcublas -lpthread \
  -o third_party/qwen4_fast/qwen4_fast_iq

# Use the directory created by the upstream packing instructions.
export QWEN4_MODELS_DIR="$PWD/third_party/qwen4_fast/models"
python serve/qwen4_fast_server.py --max-seq 524544 --kv int8 --prefix-cache-min-tokens 4096 --reasoning-budget-tokens 8192
```

If your packs are already in `./models/qwen4_iq`, skip the export. To override individual paths, use `--model`, `--ple`, `--dflash` and `--tokenizer`. In a second terminal, check `curl -fsS http://127.0.0.1:18000/health`, then [connect Pi](#systemd-service-and-pi-connection).

### Request limits and tool calls

The [implementation notes in Spanish](docs/QWEN4-STRATA-NOTES.md) explain which server features came from Strata.

- **Output budget** — Explicit positive `max_tokens` and `max_completion_tokens` are hard caps. When both are set the smaller one wins. Defaults are 8192 with reasoning and 4096 without it. The `reasoning_budget_tokens` default is 8192. A smaller positive reasoning budget allows the wrapper to close thinking and continue inside the total cap. The inserted closing token counts. Zero disables the reasoning budget. For example, use `max_tokens=12288` and `reasoning_budget_tokens=8192` to leave space for an answer.
- **Context** — Each DFlash request with more than one output token needs seven additional positions for its last verification graph. The wrapper rejects overflow with HTTP 400 and `context_length_exceeded` before prefill. The JSON body limit is 32 MiB. Oversized bodies return 413. If the subprocess exits, health and generation report 503.
- **Agent calls** — Only declared functions can become tool calls. `tool_choice` supports `auto`, `none`, `required` and a named function. The wrapper rejects the entire batch on malformed XML, missing top-level required arguments or extra keys in a closed properties list. It requests a fresh batch without forwarding the rejected XML. A second malformed batch returns a short message in automatic mode or HTTP 422 for a required or named tool. Hitting the output cap returns `length` without tool calls or retries. Clients still need to validate the full argument schema before executing a call.
- **Retries and native CJK mask** — Malformed calls, missing required calls and loop detection share one retry with the same effort, output cap and tools. By default `qwen4_fast_server.py` also builds and passes a 31 KiB `--ban-mask` (`3,247/15,520` full-skip 100%-CJK tiles, `+3.63%` decode throughput, `0` CJK leaks) to block stray CJK natively in GPU kernels unless `allow_cjk: true` is sent. Usage describes the returned attempt.
- **Streaming, cancellation and KV-head shield** — This is a text-only Chat Completions adapter for the names listed by `/v1/models`. `stream: true` emits real incremental SSE deltas (`0.045 s` to first chunk in live verification, with UTF-8 and tag holdback plus `: prefill` keepalives) and cancels mid-prefill or mid-decode runs on client disconnect (`CANCEL`, `230.6 ms`) over `SREQ`/`PRG`/`TOK`/`END` (legacy `REQ`/`OUT` preserved). `--prefix-cache-min-tokens 4096` shields cached `>= 4K` sessions from eviction by short `< 4K` unrelated probes with zero extra VRAM (preserving `cached=119808` in `46.96 ms`, `0-diff`, across a 500-token probe).
- **Sampling scope** — `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty` and `seed` run on the exact B=1 logits path (`139.9 tok/s`, deterministic per seed), while `temperature=0` keeps the DFlash2 CUDA Graph path; `logit_bias` remains unsupported.

```bash
python -m unittest serve.test_qwen4_fast_server serve.test_qwen4_protocol -v
```

---

## Key environment variables (`IK2_*`)

| Variable | Recommended value (`pproyect.json`) | Description |
|---|---|---|
| `IK2_KV` | `fp8` | FP8 E4M3 KV cache (half the bandwidth and VRAM at long context) |
| `IK2_FA_FAST` | `1` | Fast FP8 Flash Attention path (`e4m3x4_h4_s8`, 69.7 TFLOPS at 131K) |
| `IK2_FA_BIAS` | `1` | Fused relative bias in prefill attention |
| `IK2_PF_NVFP4` | `1` | `experts_pf_nvfp4` (`k23`) kernels for NVFP4 experts in prefill |
| `IK2_BATCH_PREFILL` | `1` | Full batched prefill |
| `IK2_DRAFT_CTX` | `65536` | DSpark drafter global-context capacity |
| `IK2_DRAFT_MAX_P` | `65536` *(default)* | Context threshold where speculation turns off (exact bypass at 130K) |
| `IK2_SLOT_KEEP` | `8` *(default)* | Host-RAM conversation cache for fast chat switching (`--parallel 1`) |
| `IK2_GATE_TILE` / `IK2_GATE_BF16` | `64` / `1` | Tiling and compact BF16 weights for loop gates |
| `IK2_Q8_UNROLL` / `IK2_PROJ_SPLIT` | `1` / `1` | Q8 unrolling and projection splitting |

---

## Known limitations

- `--parallel N` (continuous batching of 2 to 8 concurrent requests) supports 1 GPU with paged KV; the speculative drafter activates automatically when decoding 1 slot and `P < draft_max_p`.
- `IK2_SLOT_KEEP` applies to `--parallel 1` mode.
- Supports `Maya-L-NVFP4` and `UD-Q4_K_XL` weights (not `UD-Q8_K_XL` with BF16 final layers).
- Decode throughput drops with context depth because 8 of the 48 visits attend mostly over the global prefix.
- Qwen4 checks the previous request’s exact token prefix. Send the full history each time. With a 1,024-token chunk, three recent checkpoints and the raw DFlash inputs take 269 MiB. For prompts of at least 65,536 tokens the worker can also save up to four earlier checkpoints near 50%, 75%, 87.5% and 93.75% of the input. Each takes another 63 MiB above the VRAM reserve. An edit reuses the latest matching checkpoint and recomputes the suffix. Edits before the earliest checkpoint require a full prefill. With less VRAM the worker reduces the number of checkpoints, down to zero if needed. Enabling `--prefix-cache-min-tokens 4096` shields cached long sessions from eviction by unrelated `< 4K` probes with zero extra VRAM. The HTTP wrapper also reuses tokenization at safe line boundaries for the supported Qwen BPE. Both the HTTP wrapper and native worker accept `--no-prefix-cache`. See [GPU measurements and limits](docs/AUDITORIA.md#qwen4-en-la-rtx-3090).

---

## Origin, credits and license

The Inkling engine builds on the following projects and model releases:
- **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.70`) by Peasant Smith ([@mw00](https://github.com/mw00)) and contributors.
- **[Strata](https://github.com/Niko1221/Strata)** by [@Niko1221](https://github.com/Niko1221).
- **[pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini)** (`ik2-prefill-nvfp4` branch, base commit `2ae5a75`) and the `maya-inkling-mini` community contributors (`@cobra91`, `@PrasoonPratham`, `@ImagineNotChetng`, `@joeldeteves`, `@DeseretSaint`, `@mkultraware`).
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** model and drafter by Thinking Machines; GGUF quantizations by **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)**.

The independent Qwen4 engine uses **[chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast)** (vendored snapshot in `third_party/qwen4_fast/`, with the local `T=256` patch), by chenwainuo and contributors; GSQ-RCO pack by alesha-pro.

The code is released under the **MIT** license ([LICENSE](LICENSE)), except for the `third_party/qwen4_fast/` snapshot under **Apache 2.0** (see its `LICENSE`). Per-model-family license texts (DeepSeek MIT, MiniMax Community, Tencent Hy, Qwen Community) live in [`licenses/`](licenses/). Model weights are under the **Apache 2.0** license.

---

<div align="center">

<sub>Tested on one 24 GB RTX 3090 · <a href="#pproyect">Back to top ↑</a></sub>

</div>
