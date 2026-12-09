<div align="center">

<img src="assets/maya-logo.png" alt="Project Maya logo" width="120" />

# `pproyect`

### High-performance CUDA inference engine for **Inkling 2 Mini (26B Looped MoE)** and **Qwen4-35B-A3B** on a single 24 GB RTX 3090

Two engines, one 24 GB GPU (`sm_86`): `maya-ik2` tuned to the metal for Inkling 2 Mini with exact `0.0 KL` parity, and vendored `qwen4_fast_iq` for Qwen4-35B-A3B at 512K–1M context. Speculative, *lossless* where it matters, and measured on real hardware.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![tests](https://github.com/pnll1991/pproyect/actions/workflows/tests.yml/badge.svg)](https://github.com/pnll1991/pproyect/actions/workflows/tests.yml)
[![CUDA](https://img.shields.io/badge/CUDA-sm__80%2B%20%7C%20RTX%203090%20tuned-76B900.svg)](#quick-start)
[![GPU](https://img.shields.io/badge/GPU-RTX%203090%2024GB%20sm__86-76B900.svg)](#measured-performance-before-vs-after-rtx-3090)<br>
[![Context](https://img.shields.io/badge/Context-131K%20--%201M-informational.svg)](#measured-performance-before-vs-after-rtx-3090)
[![Parity](https://img.shields.io/badge/KL%20Parity-0.0%20%2F%200.0%20%2F%200.0-brightgreen.svg)](#parity-determinism-and-test-verification)
[![Register Spills](https://img.shields.io/badge/Hot%20Kernels-82%2F82%20%7C%200%20spills-brightgreen.svg)](#kernel-and-register-audit)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%C2%B7%20Windows-informational.svg)](#quick-start)

**Optimized fork of [Project Maya](https://github.com/mw00/project-maya) / [pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini) (`maya-ik2`)**, focused on **speed**, **exact numerical parity (0.0 KL / 512/512 greedy)** and **power/VRAM efficiency** on Ampere GPUs (`sm_86`, RTX 3090 24 GB) without leaving the native C++/CUDA engine.

[Before vs After Performance](#measured-performance-before-vs-after-rtx-3090) ·
[Architecture](#architecture) ·
[What Changes](#what-changes-in-pproyect) ·
[Parity and Tests](#parity-determinism-and-test-verification) ·
[Quick Start](#quick-start) ·
[systemd Service and Pi](#systemd-service-and-pi-connection) ·
[Second Engine: Qwen4](#second-engine-qwen4-35b-a3b-qwen4_fast_iq)

</div>

## At a glance

|  | 🧠&nbsp;&nbsp;Inkling 2 Mini — `maya-ik2` | ⚡&nbsp;&nbsp;Qwen4-35B-A3B — `qwen4_fast_iq` |
|---|---|---|
| **Model** | 26B looped MoE + official DSpark drafter | 35B-A3B MoE + DFlash2 drafter |
| **Headline speed** | **441.8 tok/s** code editing (hybrid speculative) | **654 tok/s** short edit · **168 tok/s** @ 256K |
| **Context** | 131K FP8 KV with long-context tiers | 512K INT8 · 1M INT4 |
| **Parity** | KL `0.0 / 0.0 / 0.0`, `512/512` greedy | `0`-diff speculative vs plain |
| **Serving** | OpenAI + Anthropic `/v1`, Pi-ready | OpenAI-compatible agent wrapper (thinking budget + CJK guard) |
| **Deep dive** | [Performance](#measured-performance-before-vs-after-rtx-3090) · [What changes](#what-changes-in-pproyect) | [Second engine](#second-engine-qwen4-35b-a3b-qwen4_fast_iq) |

<div align="center">

| Code editing | FP8 Flash @ 131K | Idle power (P8) | Cold start | Free VRAM | Register spills |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **441.8 tok/s** | **69.7 TFLOPS** | **28.65 W** | **2.50 s** | **2,252 MiB** | **0 / 82 kernels** |

<sub>Measured on one RTX 3090 (24 GB, `sm_86`) against base commit `2ae5a75` — full tables below.</sub>

</div>

<details>
<summary>📑&nbsp;&nbsp;<strong>Contents</strong></summary>

- [Executive summary](#executive-summary)
- [Measured performance: Before vs After](#measured-performance-before-vs-after-rtx-3090)
- [Architecture](#architecture)
- [Repository map](#repository-map)
- [What changes in `pproyect`](#what-changes-in-pproyect)
- [Parity, determinism and test verification](#parity-determinism-and-test-verification)
- [Quick start](#quick-start)
- [`systemd` service and Pi connection](#systemd-service-and-pi-connection)
- [Second engine: Qwen4-35B-A3B](#second-engine-qwen4-35b-a3b-qwen4_fast_iq)
- [Key environment variables](#key-environment-variables-ik2_)
- [Known limitations](#known-limitations)
- [Origin, credits and license](#origin-credits-and-license)

</details>

---

## Executive summary

`pproyect` runs the full **Inkling 2 Mini** model (26B looped MoE: 24 layers with layers 6–17 iterated 3 times = 48 visits per token, 128 NVFP4/Q8_0 experts, hybrid sliding-window + global attention with relative bias and short convolutions) together with the official **DSpark** speculative drafter (`mtp.safetensors`) entirely in **24 GB of VRAM**, exposing **OpenAI**- and **Anthropic**-compatible APIs on `/v1`.

Against the starting base commit (`2ae5a75`), after **5 iterative rounds of CUDA engineering and independent audit by a Review Board**:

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

All modifications live in 8 source files inside the engine (`src/ik2/`, `serve/`, `tests/`), with no external dependencies and no weight-format changes:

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

### Verified test matrix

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

### Review Board evolution (R0 → R5)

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

cmake --build build -j "$(nproc)" --target pproyect ik2_kernels_test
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

> If you use the `Maya-L` NVFP4 weights (`models/Maya-L/Inkling-2-Mini-Maya-L-NVFP4.gguf`), use [`docs/inkling2-mini/pproyect.json`](docs/inkling2-mini/pproyect.json) directly. If you downloaded `UD-Q4_K_XL.gguf`, update the `--model` path in the JSON or use [`docs/inkling2-mini/ik2-mini.json`](docs/inkling2-mini/ik2-mini.json).

### 4. Run the server and the tests

```bash
# Start the OpenAI/Anthropic server at http://127.0.0.1:18000/v1
./pproyect.sh

# Check health
curl -s http://127.0.0.1:18000/health

# Run the CUDA tests + the telemetry and loop_guard Python tests
./build/ik2_kernels_test
python -m unittest serve/test_telemetry.py serve/test_loop_guard.py
```

---

## `systemd` service and Pi connection

Example user unit at `~/.config/systemd/user/maya-inkling.service`:

```ini
[Unit]
Description=pproyect (maya-ik2 fork) - Inkling 2 Mini local OpenAI/Anthropic server
After=network.target

[Service]
Type=simple
WorkingDirectory=%h/Projects/pproyect
Environment=PATH=/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
Environment=LD_LIBRARY_PATH=/opt/cuda/lib64
ExecStart=%h/Projects/pproyect/.venv/bin/python serve/server.py --engine maya --config docs/inkling2-mini/pproyect.json --host 127.0.0.1 --port 18000
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now maya-inkling.service
```

In **`Pi`** (`~/.pi/agent/models.json`), point your local provider at `http://127.0.0.1:18000/v1` with model `inkling-2-mini` and `contextWindow: 131072`.

---

## Second engine: Qwen4-35B-A3B (`qwen4_fast_iq`)

Besides Inkling, the repo ships a second engine for **Qwen4-35B-A3B** on the same 24 GB 3090: a vendored snapshot of [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast) (Apache 2.0) in [`third_party/qwen4_fast/`](third_party/qwen4_fast/README.md), with a local patch adding `T=256` verification graphs in `csrc/engine_iq.cu`. It is served by [`serve/qwen4_fast_server.py`](serve/qwen4_fast_server.py), an OpenAI-compatible wrapper built for agents (Pi/T3) that handles the Qwen4 template, XML tool calls and loop guards.

```mermaid
flowchart LR
    Agent["Agent (Pi / T3 Code)"] --> Wrap["serve/qwen4_fast_server.py<br/>template · tool-calls · loop guard<br/>think budget · CJK guard"]
    Wrap -->|"REQ ids"| Engine["qwen4_fast_iq<br/>IQ3_XXS + PLE + DFlash2"]
    Engine -->|"verify (0-diff)"| Wrap
    Wrap --> Agent
```

| Profile | Command (summary) | Context / KV | Measured on 1× RTX 3090 |
|---|---|---|---|
| Daily driver (service) | `--max-seq 524544 --kv int8` | 512K / INT8 | ~22 GiB VRAM, 100% of experts resident |
| Wrapper default | `--max-seq 131072 --kv int8` | 128K / INT8 | Prefill ~5,337 tok/s (`pp8192`) |
| Context bank | `--max-seq 1048576 --kv int4` | 1M / INT4 | 119 tok/s speculative at 1M, 135 at 512K, 168 at 256K |

Short-context decode with DFlash2 (thinking ON): prose **290 tok/s**, code **337 tok/s**, short edit **654 tok/s** (4-gram + DFlash2 hybrid), all `0`-diff vs. no speculation. Raw logs in [`third_party/qwen4_fast/benchmarks/rtx3090/`](third_party/qwen4_fast/benchmarks/).

```bash
# Build the engine (multi-arch sm_86 + sm_89 + sm_120); the binary is not versioned
nvcc -O3 -std=c++17 --use_fast_math \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 \
  third_party/qwen4_fast/csrc/engine_iq.cu -lcublas \
  -o third_party/qwen4_fast/qwen4_fast_iq

# Serve at http://127.0.0.1:18000 (pack defaults live under ./models/qwen4_iq; override with the
# --model/--ple/--dflash/--tokenizer flags or the QWEN4_MODELS_DIR/QWEN4_MODEL/... env vars)
python serve/qwen4_fast_server.py --max-seq 524544 --kv int8 --reasoning-budget-tokens 8192
```

The weights are the **GSQ-RCO IQ3_XXS** pack packed to `.q4iq` + IQ4_NL PLE table + Q4 DFlash2 (download and packing steps in the `qwen4_fast` README, §4.5). As with everything in this repo, it needs **one resident engine at a time** in 24 GB: do not run `maya-ik2` and `qwen4_fast_iq` together (memory rules in [`AGENTS.md`](AGENTS.md)).

Wrapper improvements ported from Strata's production setup (see [`docs/QWEN4-STRATA-NOTES.md`](docs/QWEN4-STRATA-NOTES.md)):

- **`<think>` budget**: `reasoning_budget_tokens` (plus the `thinking_token_budget`/`thinking_budget` aliases), server default 8192. When it fills up, the thinking closes cleanly and answering continues — no 30K+ token monologues. Invalid values → `400`.
- **Anti-CJK-leak guard**: if a Spanish reply leaks Chinese/Japanese/Korean characters the conversation never had, it retries once with steering. Per-request opt-out with your own `logit_bias`, or `"allow_cjk": true`.
- **Honest `presence_penalty`**: the engine is greedy (`argmax`), so the effective penalty is always `0.0` — the wrapper logs this instead of pretending to apply it (the model card's 1.5 default is the root cause of the CJK leak on Strata).

```bash
python -m unittest serve.test_qwen4_fast_server -v   # budget + CJK guard, no GPU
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
- The Qwen4 path (`qwen4_fast_iq --mode serve`) is *stateless*: every request re-prefills the full history (no conversation cache/parking like Strata). In 150K–300K-token agent sessions each turn pays that re-prefill; see the analysis and the alternative path in [`docs/QWEN4-STRATA-NOTES.md`](docs/QWEN4-STRATA-NOTES.md).

---

## Origin, credits and license

`pproyect` is a fork derived from:
- **[Project Maya](https://github.com/mw00/project-maya)** (`v1.1.70`) by Peasant Smith ([@mw00](https://github.com/mw00)) and contributors.
- **[Strata](https://github.com/Niko1221/Strata)** by [@Niko1221](https://github.com/Niko1221).
- **[pnll1991/maya-inkling-mini](https://github.com/pnll1991/maya-inkling-mini)** (`ik2-prefill-nvfp4` branch, base commit `2ae5a75`) and the `maya-inkling-mini` community contributors (`@cobra91`, `@PrasoonPratham`, `@ImagineNotChetng`, `@joeldeteves`, `@DeseretSaint`, `@mkultraware`).
- **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** model and drafter by Thinking Machines; GGUF quantizations by **[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)**.
- Second Qwen4 engine: **[chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast)** (vendored snapshot in `third_party/qwen4_fast/`, with the local `T=256` patch), by chenwainuo and contributors; GSQ-RCO pack by alesha-pro.

The code is released under the **MIT** license ([LICENSE](LICENSE)), except for the `third_party/qwen4_fast/` snapshot under **Apache 2.0** (see its `LICENSE`). Per-model-family license texts (DeepSeek MIT, MiniMax Community, Tencent Hy, Qwen Community) live in [`licenses/`](licenses/). Model weights are under the **Apache 2.0** license.

---

<div align="center">

<sub>Built and tuned on a single RTX 3090 · if `pproyect` helps your own hardware sing, a ⭐ on GitHub is appreciated · <a href="#pproyect">back to top ↑</a></sub>

</div>
