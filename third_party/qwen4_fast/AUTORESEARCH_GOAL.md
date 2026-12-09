# Autoresearch Goal: `qwen4_fast` — Beat RTX 5090 SOTA Speed with Zero Quality Loss

> **Mission**: Autonomously engineer `/home/ubuntu/qwen4_fast` (zero-Python C++17 + Blackwell `sm_120a` CUDA engine for `Qwen4-35B-A3B-NVFP4` + `DFlash2`) to beat **both** closed-source **Perence V24** and open-source **satellitedown/qwengine** on `1× NVIDIA GeForce RTX 5090`, **while strictly preserving model accuracy ("perf")**.
>
> **Core Principle**: **Speed is only a win if quality holds.** Never trade accuracy for speed silently. Every optimization must pass deterministic bit-exact parity (`0`-token diff) AND downstream accuracy guardrails (HumanEval-164 + GSM8K-200 within `<= 1.0%` of the unquantized dense BF16 reference).

---

## 1. Scoreboard & North-Star Targets (`1× RTX 5090`, `1,792 GB/s`, 170 SMs, 96 MiB L2)

| Metric | Perence V24 (Closed) | `qwengine` (Open SOTA) | `qwen4_fast` Wave 14b (Verified Baseline) | **Autoresearch Target (Flagship Exact-LM `--jmeans-lmhead`)** | **Autoresearch Target (Max-Speed `--nvfp4-lmhead`)** |
|---|---:|---:|---:|---:|---:|
| **`T=1` Full Graph (`nospec`)** | — | `3.080 ms` (`395–402 tok/s`*) | `3.674 ms` (`272.2`) / `3.428 ms` (`291.7`) | **`<= 2.55 ms` (`>= 392 tok/s`)** | **`<= 2.40 ms` (`>= 415 tok/s`)** |
| **`T=8` Target Verify Graph** | `4.960 ms` | `~4.15 ms` | `5.305 ms` / `4.955 ms` | **`<= 3.80 ms` (`>= 263 steps/s`)** | **`<= 3.60 ms` (`>= 278 steps/s`)** |
| **DFlash2 `draft_block` (K=8)** | `397.2 µs` | `~350–390 µs` | `435 µs` | **`<= 300 µs`** | **`<= 260 µs`** |
| **Context Ingest (`acc=5`)** | `57.0 µs` | — | **`33–34 µs`** (already 1.7× faster) | **`<= 34 µs`** | **`<= 34 µs`** |
| **Combined `T=8 Verify + DFlash2` (`MEGA FULL STEP`)** | `~5.41 ms` | **`4.543 ms`** | `5.618 ms` / `5.243 ms` | **`<= 4.05 ms`** (beat `qwengine` by `>= 500 µs` with **Exact BF16 `lm_head`**!) | **`<= 3.85 ms`** (beat `qwengine` by `>= 700 µs`!) |
| **Target `LM Head` (B=8)** | — | — | `456 µs` (`jmeans` FP8) / `183 µs` (NVFP4) | **`<= 290 µs` (`MXFP6 jmeans`, 100% Exact BF16!)** | **`<= 185 µs`** |
| **5-Prompt Peak (`[edit]` 256 tok)** | — | `1,144–1,448 tok/s` | `1,057` / `1,105 tok/s` | **`>= 1,350 tok/s`** | **`>= 1,450 tok/s`** |
| **5-Prompt GeoMean / Coding (`[code]`)** | `1,082.9` (claim) | — | `874` / `926 tok/s` | **`>= 1,100 tok/s`** | **`>= 1,180 tok/s`** |
| **Greedy Spec Parity (`nospec == dflash2 == hybrid`)** | — | `0`-char diff | drifted on some prompts (W14b atomic+B1/B8 mismatch) | **`0`-token diff (100.000% on all 5 prompts!)** | **`0`-token diff (100.000% on all 5 prompts!)** |
| **Exact BF16 `lm_head` Argmax Parity** | — | — | `1/1` & `8/8` (`jmeans`) | **`100.000%` (`1/1` & `8/8` exact vs brute-force BF16)** | logged honestly vs BF16 |
| **HumanEval-164 (`pass@1`) & GSM8K-200** | — | — | not yet measured | **`<= 1.0%` delta vs `--dense-bf16` BF16 ref** | **`<= 1.0%` delta vs `--dense-bf16` BF16 ref** (flag if worse!) |

*\*Note: Always compare apples-to-apples (same greedy prompts, same `max_new`, full timed generation loop vs CUDA graph step time). Report both step latency (`ms`) and end-to-end wall-clock `tok/s`.*

---

## 2. Non-Negotiable Quality ("Perf") Guardrails

Every single candidate optimization is gated by **two tiers of quality checks**. **If ANY gate fails, REVERT the change immediately (`git checkout -- .`) and log `REVERT (quality)` in `benchmarks/autoresearch_log.tsv`.**

### Gate A — Fast Per-Iteration Gate (Run after EVERY kernel/engine change on RTX 5090, ~25s)
1. **Bit-Exact Speculative Parity (`0`-token diff)**:
   - Run `tools/eval_engine.py 256 --all --jmeans-lmhead` (and `--nvfp4-lmhead`).
   - Require **100.000% token-for-token identity (`0` mismatches)** between `nospec`, `dflash2`, and `hybrid` on **all 5 canonical prompts** (`code`, `math`, `reason`, `edit`, `json`).
   - Zero tolerance for `atomicAdd` nondeterminism or `B=1` vs `B=8` numeric divergence.
2. **Mathematical Exactness of `--jmeans-lmhead`**:
   - `--mode profile --jmeans-lmhead` must report **`1/1` (`B=1`) and `8/8` (`B=8`) bit-exact vs brute-force BF16** (zero survivor-buffer overflow, zero missed argmax).
3. **Reference Agreement Spot-Check (FP8 Dense vs BF16 Dense)**:
   - Compare output of `--jmeans-lmhead` (FP8 dense) vs `--dense-bf16 --jmeans-lmhead` (unquantized BF16 HC/Shared/DFlash2) on the 5 canonical prompts. Verify outputs remain coherent, high-quality, and numerically faithful (zero NaNs, zero repetition loops, zero truncated EOS bugs).
4. **No Acceptance-Length Collapse**:
   - Any DFlash2 quantization or vocab-pruning optimization (e.g., `df_vocab`, FP8/NVFP4 draft MLP) MUST be evaluated by **net end-to-end `tok/s`** (not draft latency alone!). If `avg_accept_len` drops enough to hurt `tok/s` on any prompt, revert or tune!

### Gate B — Full Benchmark Accuracy Gate (Run at Wave 15 baseline, after any quantization/numeric change, and on final winner)
Run `tools/eval_accuracy.py` (deterministic greedy decoding, `temp=0`) across **3 configurations**:
1. **Exact Reference (`REF`)**: `--dense-bf16 --jmeans-lmhead` (BF16 dense HC/Shared/Router + **100% Exact BF16 `lm_head`** — the mathematical ground truth of `Qwen4-35B-A3B-NVFP4`).
2. **Flagship Fast-Exact (`FLAGSHIP`)**: `--jmeans-lmhead` (FP8 dense HC/Shared + **100% Exact BF16 `MXFP6 jmeans lm_head`**).
3. **Max-Speed Approx (`FAST4`)**: `--nvfp4-lmhead` (FP8 dense HC/Shared + NVFP4 `lm_head`).

Measure on all 3 configs:
- **HumanEval-164** (`pass@1`, full 164 problems, sandboxed Python execution):
  - **PASS criterion**: `FLAGSHIP` `pass@1 >= REF - 1.0%` (i.e., `<= 2` problems delta).
  - If FP8 dense HC or FP8 Shared causes `> 1.0%` drop on HumanEval or GSM8K, perform a **surgical ablation** (`--hc-bf16` vs `--shared-bf16`) to find which dense layer is sensitive and keep ONLY the quality-safe FP8 layers!
- **GSM8K-200** (first 200 test problems, exact final numeric answer match, `max_new=512` or sufficient for full CoT):
  - **PASS criterion**: `FLAGSHIP` accuracy `>= REF - 1.0%`.
- **Log everything honestly**: If `FAST4` (`--nvfp4-lmhead`) drops `> 1.0%` on HumanEval or GSM8K while `FLAGSHIP` (`--jmeans-lmhead`) holds `~0%` drop, that is a **huge scientific selling point for `jmeans` Exact BF16 `lm_head`** — keep `--jmeans-lmhead` as the recommended default and publish both numbers side-by-side!

---

## 3. Current Codebase State (Exact Starting Point)

Workspace: `/home/ubuntu/qwen4_fast` (not yet a git repo — **initialize `git init` + `.gitignore` first!**).

### Already Completed (Wave 15 Kernels Written on Disk, NOT Yet Wired into `engine.cu` or Compiled!)
- [`csrc/kernels_gemm.cuh`](csrc/kernels_gemm.cuh):
  - Added `subwarp4_store_mxfp8` (4-lane × 8-elem inline MXFP8 quantizer), `float_to_ordered_int` / `ordered_int_to_float`, and `tok_kidx` in `struct MoeWorklist`.
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh):
  - Added inline MXFP8 output to `k_grouped_rmsnorm_2048`.
  - Added zero-atomic deterministic `k_hc_combine_part_and_norm` and `k_hc_combine_moe_part_sh_and_norm` (unified `B=1` & `B=8`).
  - Added optional deterministic split-K partial-reduce params to `k_gdn_conv1d_silu`, `k_fused_gdn_recurrent_v2`, `k_gdn_rmsnorm_gated`, `k_qsa_qknorm_rope_kvappend`.
- [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh):
  - Added optional deterministic partial-reduce params to `k_dflash_grouped_conv`, `k_dflash_ctx_kv_store`, `k_dflash_block_qknorm_rope`, `k_dflash_swiglu`.
  - Added fused `k_dflash_conv_finish_add_rmsnorm<N_SPLITS>` (collapses 30 DFlash2 kernels → 10).
  - Upgraded `k_dflash2_selector_greedy` to 16-warp parallel (`512` threads).
- [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh):
  - Fixed PDL data race in legacy `k_hc_down_inj_fused_b8`.
  - Upgraded `k_moe_topk_and_pack_fast` with optional deterministic `router_part16` reduce + `wl->tok_kidx`.
- [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh) (NEW — zero-atomic Wave 15 kernel suite):
  - `mma_m16n8k32_mxfp6_e2m3_e4m3`, exact OCP `f32_to_e2m3` / `e2m3_to_f32`.
  - `k_quantize_bf16_to_fp8_intl` (startup BF16→row-scaled MMA-interleaved FP8).
  - `k_tc_bf16_splitk_noatomic` (deterministic Router & `gdn.ba`).
  - `k_nvfp4_moe_down_noatomic_scatter_v2` (SMEM-cached 32-row/block plain `STG.32` into `[B,8,2048]`, `0` atomics).
  - `k_tc_mxfp8_splitk_noatomic_b8<K_SLICE>` & `k_tc_fp8_splitk_noatomic_b8<K_SLICE>` (4-warp, 4× back-to-back `LDG.128`, `170`-aligned grids, unified `B=1` & `B=8`).
  - `k_hc_down_inj_fp8_noatomic_b8` + `k_hc_up_mix_fp8_noatomic_b8` (512-CTA FP8 HC, `684 → 342 MB`, `0` atomics) + BF16 ablation variants (`k_hc_down_inj_bf16_noatomic_b8`, `k_hc_up_mix_bf16_noatomic_b8`).
  - `k_sh_gu_gate_fp8_noatomic_b8` + `k_sh_down_fp8_noatomic_b8` (`252 → 120 MB`, `0` atomics) + BF16 ablation variants.
  - Single-pass fused Exact BF16 `LM Head`: `k_quantize_lmhead_bf16_to_mxfp6_bounds` (`397.3 MB`), `k_jm_quant_and_preseed_bf16`, `k_tc_lmhead_jmeans_mxfp6_fused` (`~275 µs`), `k_tc_lmhead_jmeans_fp8_fused` (`~335 µs`) with online `atomicMax` Cauchy-Schwarz pruning.

### Immediate Step 0 (Local, `$0/hr` BEFORE Renting Any GPU!)
1. **Initialize Git & Ledger**:
   - `git init` in `/home/ubuntu/qwen4_fast`, add `.gitignore` (`*.q4b`, `qwen4_fast`, `*.o`, `__pycache__/`, `.env`, `*key*`, `*secret*`), commit Wave 14b/15 starting state.
   - Create `/home/ubuntu/qwen4_fast/benchmarks/autoresearch_log.tsv` with header:
     `exp_id	commit	mode	b1_ms	b1_tps	b8_ms	df2_us	mega_ms	lm_us	edit_tps	code_tps	parity_5p	jmeans_exact	he_pass1	gsm8k_acc	decision	notes`
2. **Wire Wave 15 into [`csrc/engine.cu`](csrc/engine.cu)**:
   - `#include "kernels_w15.cuh"`.
   - Add granular ablation CLI flags: `--dense-bf16` (all dense HC/Shared/DFlash2 in BF16), `--hc-bf16` (only HC in BF16), `--shared-bf16` (only Shared in BF16), `--jmeans-fp8` (FP8 fused jmeans vs default MXFP6 fused `--jmeans-lmhead`), `--quiet`, and `--prompts-file <path>` (reads newline-separated comma-delimited token IDs from a file so 164 HumanEval / 200 GSM8K prompts run in ONE engine process with zero cold-reload overhead!).
   - Allocate startup FP8 dense buffers (`~455 MB` VRAM, quantized via `k_quantize_bf16_to_fp8_intl`), MXFP6 `lm_head` buffers (`~400 MB`, quantized via `k_quantize_lmhead_bf16_to_mxfp6_bounds`), and non-atomic L2-resident partial buffers (`d_hyper_mxfp8_w/s`, `d_hc_down_part32`, `d_hc_inj_part32`, `d_qkvz_part`, `d_ba_part16`, `d_out_part8`, `d_router_part16`, `d_moe_part8`, `d_sh_gu_part4`, `d_sh_gate_part4`, `d_df_part`).
   - Unify `B=1` and `B=8` on the exact same zero-atomic kernels (`k_tc_mxfp8_splitk_noatomic_b8`, `k_hc_down_inj_*_noatomic_b8`, `k_hc_up_mix_*_noatomic_b8`, `k_tc_bf16_splitk_noatomic`, `k_nvfp4_moe_down_noatomic_scatter_v2`, `k_sh_gu_gate_*_noatomic_b8`, `k_sh_down_*_noatomic_b8`, `k_hc_combine_part_and_norm`, `k_hc_combine_moe_part_sh_and_norm`).
   - Wire DFlash2 fused `k_dflash_conv_finish_add_rmsnorm` + 16-warp `k_dflash2_selector_greedy` + default `df_vocab = 32768`.
   - **Fix mid-block EOS bug** in `generate_dflash2` (ensure if an EOS token is accepted in the middle of a `B=8` block, generation truncates cleanly at that exact token just like `nospec`, preserving `0`-diff parity on short/EOS-terminated outputs like HumanEval & GSM8K!).
   - Audit every kernel signature, template arg, shared-memory size, and buffer size locally before booting a GPU.
3. **Create [`tools/eval_accuracy.py`](tools/eval_accuracy.py)**:
   - Supports `--suite parity` (fast 5-prompt `0`-diff gate), `--suite humaneval` (downloads `openai/openai_humaneval` via `datasets`/HF, formats with Qwen4 chat template or standard completion, runs single-process batch inference via `--prompts-file`, executes unit tests safely with per-problem timeout, computes `pass@1`), and `--suite gsm8k` (downloads `openai/gsm8k` `main` `test[:200]`, runs single-process batch inference, extracts `\boxed{}` / `####` / last numeric answer, computes exact accuracy).
   - Saves per-problem outputs & diff reports to `/home/ubuntu/qwen4_fast/benchmarks/` so any regression can be diagnosed down to the exact prompt!

---

## 4. Autonomous Research Loop (Phases 1 → 4)

Once Step 0 is ready locally, execute this loop strictly:

```
REPEAT until target scoreboard is beaten OR budget/iteration cap is reached:
  1. PROFILE: Inspect per-stage COLD GDDR7 breakdown (HC, GDN proj, GDN core,
     QSA proj, QSA attn, MoE route, MoE GU, MoE Down, Shared, LM Head, DFlash2).
     Pick the SINGLE largest remaining bottleneck (µs) or highest-ROI hypothesis.
  2. HYPOTHESIZE: Predict exact µs savings and verify zero accuracy risk.
  3. IMPLEMENT: Make a focused, clean change in csrc/ (1 hypothesis per experiment!).
  4. COMPILE: nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a ...
  5. GATE A (Quality):
       a) --mode profile --jmeans-lmhead -> check 1/1 & 8/8 exact BF16 parity + latency
       b) eval_engine.py 256 --all --jmeans-lmhead -> require 0-token diff across ALL 5 prompts!
       c) --mode profile --nvfp4-lmhead -> check max-speed latency
  6. DECIDE:
       - If Gate A FAILS -> revert immediately, diagnose root cause, log REVERT.
       - If Gate A PASSES and latency/tok/s IMPROVES -> git commit, log KEEP.
       - If neutral or slower -> git checkout -- ., log REVERT (no win).
  7. MILESTONE GATE B:
       - Run HumanEval-164 + GSM8K-200 at Wave 15 baseline, after any precision/numeric
         change, and on the final champion build (comparing REF vs FLAGSHIP vs FAST4).
```

---

## 5. Prioritized Optimization Backlog (High-ROI Hypotheses)

Work through these in order of measured bottleneck (µs) from the live RTX 5090 profiler:

1. **Wave 15 Baseline Verification & Tuning** (projected `T=1 ~2.4 ms`, `MEGA ~3.5–3.8 ms`, `jmeans LM ~275 µs`):
   - First verify Wave 15 compiles cleanly, passes `0`-diff parity across all 5 prompts, passes `1/1` & `8/8` `MXFP6 jmeans` exact BF16 parity, and passes Gate B (HumanEval-164 + GSM8K-200) against `--dense-bf16` reference!
   - If FP8 HC or FP8 Shared hurts HumanEval/GSM8K by `> 1.0%`, test per-channel/group-32 MXFP8 scaling for HC/Shared (same `0.5×` bandwidth as FP8, far higher precision than per-row FP8!) OR selectively keep sensitive projections in BF16.
2. **Grid / Tile / Split-K Sweeps on Live Silicon (Zero-Accuracy-Risk Pure Speed!)**:
   - Tune `K_SLICE` (`512` vs `1024`) on `gdn.qkvz`, `gdn.out`, `qsa.qkv`, `qsa.o` for both `B=1` and `B=8` (separate `B=1` vs `B=8` grids ONLY if they produce mathematically identical reduction order — check `0`-diff!).
   - Tune `HC W_up` CTA grid (`256` vs `512` CTAs) and `Shared` split-K (`4` vs `8` splits).
   - Tune `LM Head MXFP6 jmeans`: test `B=8` warp-batching (8 tokens amortize 1 weight read of `397 MB` across `248,320` rows — check memory bandwidth saturation; target `>= 1,500 GB/s` → `~265 µs`!). Also test if tighter per-block-32 UE8M0 or FP8 E4M3 scales on MXFP6 reduce `avg_survivors` even further without overflowing SMEM.
   - Tune `GDN core` (`0.244–0.352 ms` across 30 layers) and `QSA attn` (`0.084 ms`): check occupancy, vectorization (`float4`/`uint4` state loads), and whether fusing `gdn_rmsnorm_gated` into `gdn_core` saves `~80–120 µs`.
3. **MoE `GU` (`0.743 ms` at `B=8`) & `Down` (`0.577 ms` at `B=8`) Optimization (Zero-Accuracy-Risk)**:
   - Profile `MoE GU` & `MoE Down` after Wave 15 `k_nvfp4_moe_down_noatomic_scatter_v2`.
   - Test `LDG.128` 2-row/4-row fusion, double-buffered SMEM prefetch, and Tensor Core `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale` for `MoE GU` & `MoE Down` when an expert receives `>= 2` tokens at `B=8` (hybrid GEMV for `cnt==1` + TC MMA for `cnt>=2`? CAREFUL: must maintain `0`-diff parity with `B=1`! If TC MMA changes rounding vs GEMV, either use the exact same TC MMA instruction for `B=1` too — padding unused rows with zero — or keep identical FMA order!).
4. **DFlash2 Sub-`250 µs` Optimization (Quality-Gated by Acceptance Length!)**:
   - Profile DFlash2 layer-by-layer (`draft_block`, `lmhead_topk16`, `sel.hproj`, `commit+rb`).
   - Test `df_vocab` sweep (`16384` vs `24576` vs `32768` vs `49152`) — keep ONLY the setting that maximizes **actual end-to-end `tok/s`** across all 5 prompts (`code`, `math`, `edit`, `json`, `reason`)!
   - Test startup FP8/MXFP8 or NVFP4 quantization of DFlash2 MLP (`gu`/`dn`, currently largest weight footprint in the 5-layer drafter) — **measure `avg_accept_len` and end-to-end `tok/s`**, NOT just draft µs! Keep only if net `tok/s` improves (note: DFlash2 only proposes drafts; target verify guarantees `0`-diff lossless output regardless, so draft quantization NEVER hurts model accuracy — it can only affect acceptance rate!).
   - Overlap/fuse `sel.hproj` with `lmhead_topk16`, and eliminate redundant `commit+rb` copies (`256 µs` → target `< 120 µs` — look closely at `commit+rb(5) = 256 µs` in Wave 14b, that's a huge hidden win!).
   - Test **Dynamic Draft Length / Hybrid Confidence Cutoff** (e.g., `K=8` vs `K=10`/`K=12` or early-stop drafting on low-entropy vs high-entropy prompts) — measure across all 5 prompts!
5. **Cold Load & Usability Bonus (Match `qwengine` DX)**:
   - Measure cold startup time. If time/budget permits after beating all runtime speed targets, add a direct `.safetensors` mmap loader (or multi-threaded loader) so users don't wait 34s + offline `.q4b` packing.

---

## 6. Graveyard — Empirically Rejected on Live RTX 5090 (DO NOT RE-TRY!)

Save GPU time and budget. These were already benchmarked on RTX 5090 and **regressed**:
- ❌ `60 MiB` L2 pinning of GDN state (`--l2pin`): `+0.15 ms` regression (starved GEMM/MoE L2 cache). Keep `l2pin=0`!
- ❌ `8`-warp `16 KB` SMEM `k_tc_mxfp8_noshfl_kw_b8`: `88`-CTA tail wave + `12.6 MB` L2 `s_x` reload.
- ❌ Output-stationary `1,024`-CTA `k_nvfp4_moe_down_noatomic_b8`: `+0.17 ms` regression from re-reading `inter_act` 1,024×. Use SMEM-cached `k_nvfp4_moe_down_noatomic_scatter_v2`.
- ❌ `KT=128` (`64` splits) on atomic `k_hc_down_inj_fused_b8`.
- ❌ `4`-warp `k_tc_bf16_gemm_b8<1><<<4,32>>>` on `gdn_ba`: `+0.36 ms` regression. Use `k_tc_bf16_splitk_noatomic` (`dim3(4,16)=64` CTAs).
- ❌ NVFP4 (`e2m1`) for exact `jmeans` Cauchy-Schwarz `lm_head` pruning: error bound slack is `13.8` logits (too loose → 7–32% survivor overflow). Use Blackwell native **`MXFP6 (e2m3)`** (`4.1` logit slack, `~20–500` survivors, `100%` exact BF16).
- ❌ Compiling with `-arch=sm_120a`: fails on Blackwell MMA qualifiers. ALWAYS use `-gencode=arch=compute_120a,code=sm_120a`.
- ❌ Full-warp `__shfl_down_sync(0xFFFFFFFFu, ...)` across independent half-warps with divergent loop bounds (deadlocks!). Use half-warp mask `(half_id & 1) ? 0xFFFF0000u : 0x0000FFFFu`.

---

## 7. RunPod RTX 5090 Operations, Security & Budget Guardrails

### Hard Safety Rules
1. **NEVER** write the RunPod API key (`RUNPOD_API_KEY`) to ANY file on disk, shell history script, log, or git commit! Pass it strictly via environment variable or inline transient subshell variable from context.
2. **NEVER** touch, start, stop, or terminate the user's pre-existing stopped pods:
   - `kn4ttjcxfpptl4` (RTX 4090 EXITED) — **DO NOT TOUCH**
   - `okxkq7ilc34l4x` (H100 SXM EXITED) — **DO NOT TOUCH**
   ONLY ever operate on the new RTX 5090 pod ID created during this run.
3. **Mandatory Pod Teardown**:
   - Before ending the run, pausing, or if blocked for >5 minutes, **ALWAYS** call RunPod GraphQL `podTerminate(input: {podId: "<OUR_POD_ID>"})`, then query `myself { pods { id name desiredStatus costPerHr } }` and confirm **ZERO running pods (`$0.00/hr`)**!
   - **Budget discipline**: Target `<= 2.5 hours` total GPU wall-clock (`<= ~$3.50` at `$1.39/hr`). Do all C++ editing, code audits, and Python script writing locally before renting or while maximizing GPU utilization.

### Proven RTX 5090 Deployment Recipe (`$1.39/hr`, 24s boot)
- GraphQL endpoint: `https://api.runpod.io/graphql`
- Working pod config (NOTE: `minMemoryInGb: 48` or `containerDiskInGb: 140` fails supply check — use exact values below!):
  - `gpuTypeId`: `"NVIDIA GeForce RTX 5090"`
  - `gpuCount`: `1`
  - `cloudType`: `"SECURE"`
  - `containerDiskInGb`: `100`
  - `volumeInGb`: `0`
  - `minVcpuCount`: `4`
  - `minMemoryInGb`: `24`
  - `imageName`: `"runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404"`
  - `ports`: `"22/tcp"`
  - `env`: `[{"key": "PUBLIC_KEY", "value": "<contents of /home/ubuntu/.ssh/id_rsa.pub>"}]`
- Disk budget on 100G container disk:
  - Download `local-inference-lab/Qwen4-35B-A3B-NVFP4` → `/root/models/qwen4_nvfp4` and `RadixArk/Qwen4-35B-A3B-Dflash2` → `/root/models/dflash2` using `huggingface_hub.snapshot_download(..., local_dir=...)` (avoids duplicate HF cache!).
  - Run `tools/pack_weights.py` → `/root/models/qwen4_gpu.q4b`, `/root/models/dflash2.q4b`, `/root/models/ple_shards/` (peak disk ~66G / 100G, 34G free).
- Non-interactive SSH compile command (ALWAYS prepend CUDA PATH!):
  ```bash
  export PATH=/usr/local/cuda/bin:$PATH
  nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a \
    -Xptxas -v -lineinfo --use_fast_math \
    /root/qwen4_engine/csrc/engine.cu -o /root/qwen4_engine/qwen4_fast -lcudart
  ```
  *(Note: verify whether `--use_fast_math` affects `0`-diff parity or exactness; if it causes any mismatch in `jmeans` or `nospec == dflash2`, drop `--use_fast_math` immediately!)*

---

## 8. Definition of Done (Final Deliverables)

The autoresearch run is **COMPLETE** when ALL of the following are saved locally in `/home/ubuntu/qwen4_fast` AND the RunPod RTX 5090 pod is terminated & verified `$0.00/hr`:

1. **Champion Engine Committed**: Clean, compiling, zero-warning `csrc/` in `/home/ubuntu/qwen4_fast` with full git commit history of kept optimizations.
2. **Experiment Ledger**: `/home/ubuntu/qwen4_fast/benchmarks/autoresearch_log.tsv` logging every experiment (`KEEP` and `REVERT`) with exact timings and parity checks.
3. **Raw RTX 5090 Proof Logs** saved in `/home/ubuntu/qwen4_fast/benchmarks/`:
   - `rtx5090_final_profile_jmeans.txt` (Flagship Exact-BF16 `lm_head`)
   - `rtx5090_final_profile_nvfp4.txt` (Max-Speed NVFP4 `lm_head`)
   - `rtx5090_final_profile_bf16ref.txt` (`--dense-bf16 --jmeans-lmhead` Reference)
   - `rtx5090_final_eval_jmeans_256.txt` (all 5 prompts, `0`-diff parity verified!)
   - `rtx5090_final_eval_nvfp4_256.txt` (all 5 prompts, `0`-diff parity verified!)
   - `rtx5090_final_humaneval164.json` & `.txt` (`REF` vs `FLAGSHIP` vs `FAST4`)
   - `rtx5090_final_gsm8k200.json` & `.txt` (`REF` vs `FLAGSHIP` vs `FAST4`)
4. **Honest Benchmark & Accuracy Report**: `/home/ubuntu/qwen4_fast/BENCHMARK_REPORT.md` comparing `qwen4_fast` (Flagship Exact-BF16 & Max-Speed) vs `qwengine` vs `Perence V24`, with full speed + HumanEval-164 + GSM8K-200 + `0`-diff parity tables and any remaining bottlenecks clearly documented.
5. **Verified `$0.00/hr` Cleanup**: Confirmed via RunPod API that our RTX 5090 pod is terminated and user's existing pods (`kn4ttjcxfpptl4`, `okxkq7ilc34l4x`) are untouched.
