# `qwen4_fast`

**Zero-Python C++17 + CUDA inference engine for `Qwen4-35B-A3B` + `DFlash2` across RTX 5090 (`sm_120a`), RTX 3090 (`sm_86`, 24 GB), and 12–16 GB Ada (`sm_89`, RTX 4070 / 4070 Ti / 2000 Ada) — up to `1,679 tok/s` on 5090, `1,042 tok/s` + `5,337 tok/s` prefill + `1,000,000`-token context on a single 24 GB RTX 3090, and `11.63 GiB` VRAM fit on 12 GB GPUs.**  
**零 Python、纯 C++17 + CUDA 推理引擎，一套仓库覆盖 RTX 5090（`sm_120a`）、RTX 3090（`sm_86` 24 GB）及 12–16 GB Ada（`sm_89`，RTX 4070 / 4070 Ti / 2000 Ada）运行 `Qwen4-35B-A3B` + `DFlash2`——RTX 5090 代码峰值 `1,679 tok/s`，单卡 24 GB RTX 3090 实测长代码编辑 **`1,042 tok/s`**（`1536/1536` 0-diff）、预填充 **`5,337 tok/s`**、HumanEval-164 均速 **`564 tok/s`** 并支持 `1,000,000`（1M）上下文（100% 专家常驻显存），12 GB 显卡仅占 `11.63 GiB` 显存零 SSD 流式加载。**

| RTX 5090 (`32 GiB`, NVFP4) / 5090 旗舰 | RTX 3090 (`24 GiB`, IQ3_XXS) / 3090 实测 | 12–16 GB Ada (`sm_89`) / 12–16 GB 显卡 | 1M Context (`3090` & `5090`) / 单卡百万上下文 |
|:---:|:---:|:---:|:---:|
| **`1,679 tok/s`** peak · **`1,481`** HE-164 avg<br>**`94.51%`** HE-164 · **`98.50%`** GSM8K (`--fp6`)<br>`512K` FP8 KV: `11.9k` PF · **`561 tok/s`** | **`1,042 tok/s`** Hybrid Edit · **`564`** HE-164 avg<br>**`5,337 tok/s`** PF · **`464`** GSM8K (`98.0%`)<br>**`100%` (`10,240/10,240`)** experts in VRAM | **`11.63 GiB`** VRAM (`77%` hot experts + UVA)<br>Native `sm_89` **RTX 2000 Ada (70 W)**: **`221 tok/s`**<br>`64K` INT8 Needle **PASS** · **`0`-diff parity** | **RTX 5090**: `9.0k` PF · **`431 tok/s`** (`31.0 GiB`)<br>**RTX 3090**: **`3.8k–4.9k`** PF · **`100%`** VRAM exp<br>**100% 50%-Depth Needle PASS** on both! |

### Live Animated Beach-Pelican Demo (`1× RTX 3090`, Thinking ON, `243.9 tok/s`) / 单卡 RTX 3090 实时思考 + 动画鹈鹕骑车演示

100% unedited Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) output on a single 24 GB RTX 3090 (`qwen4_fast_iq`, `15.95 / 23.56 GiB` VRAM, **100% experts in VRAM**): reasons through `<think>` and streams an 11 KB self-contained animated SVG (`14` `<animateTransform>` / `<animate>` animations — spinning spoked wheels, pedaling pelican feet, riding bounce, fluttering scarf, rolling waves, scrolling boardwalk) — **`7,214` tokens at `243.9 tok/s`** (`avg_accept = 4.41×`):  
单卡 24 GB RTX 3090（`qwen4_fast_iq`，`15.95 / 23.56 GiB` 显存，**100% 专家常驻显存**）100% 原始无修改输出：开启 `<think>` 推理并流式生成 11 KB 独立动画 SVG（含 14 组 `<animateTransform>`/`<animate>` 动画——旋转辐条车轮、蹬踏鹈鹕脚掌、车身起伏、飘动红围巾、海浪与滚动木栈道），共 **`7,214` tokens，速度 `243.9 tok/s`**（平均接收 `4.41×`）：

![qwen4_fast_iq RTX 3090 Thinking-ON Animated Beach Pelican SVG Demo](assets/pelican_beach_animated_rtx3090.gif)

<details>
<summary><b>Pure Seamless Animated Beach-Pelican Loop GIF & RTX 5090 1.0× Real-Time Demo / 纯动画鹈鹕骑车循环动图与 RTX 5090 1.0× 实时演示（点击展开）</b></summary>

![Animated Beach Pelican Cycling Loop — Qwen4-35B-A3B IQ3_XXS on 1x RTX 3090](assets/pelican_beach_loop_rtx3090.gif)

**`1× RTX 5090` (`--fp6 --kv bf16`, exact BF16 `lm_head` + lossless BF16 KV, `9,379` tokens in `12.22s` real-time @ `767.5 tok/s`):**

![qwen4_fast --fp6 --kv bf16 Thinking-ON Beach Pelican 1.0x Real-Time SVG Demo](assets/pelican_bike_fp6_think_demo.gif)

</details>

<details>
<summary><b>7-Bird SVG Gallery (Thinking ON vs OFF · `--fp6` vs `--fp4` on `1× RTX 5090`) & Non-Thinking 4.9s GIF / 七只小鸟骑车 SVG 实测画廊（点击展开）</b></summary>

**Thinking ON (`--fp6 --kv bf16`, exact BF16 `lm_head` + lossless BF16 KV):**

| Beach Pelican (`768 tok/s` · `12.2s`) | Helmet Pelican (`738 tok/s` · `11.2s`) | Scarf Blue Bird (`806 tok/s` · `5.0s`) |
|:---:|:---:|:---:|
| ![fp6 think beach pelican](assets/bird_fp6_think_beach.png) | ![fp6 think pelican](assets/bird_fp6_think_pelican.png) | ![fp6 think blue bird](assets/bird_fp6_think_blue.png) |

**Thinking OFF (`--fp6` vs `--fp4`, `4096/4096` 0-diff parity):**

| `--fp6` Pelican (`833 tok/s` · `4.9s`) | `--fp4` Pelican (`975 tok/s`) | `--fp6` Green Bird (`873 tok/s`) | `--fp4` Singing Blue Bird (`976 tok/s`) |
|:---:|:---:|:---:|:---:|
| ![fp6 pelican](assets/bird_fp6_pelican.png) | ![fp4 pelican](assets/bird_fp4_pelican.png) | ![fp6 green bird](assets/bird_fp6_green.png) | ![fp4 blue bird](assets/bird_fp4_blue.png) |

![qwen4_fast --fp6 Non-Thinking Pelican 4.9s Demo](assets/pelican_bike_fp6_demo.gif)

![qwen4_fast RTX 5090 Real-Time Benchmark](assets/qwen4_fast_rtx5090_benchmark.gif)

</details>

---

## Presets at a Glance / 三种开箱即用模式

One standalone binary runs directly from official Hugging Face weights — pick your precision/context trade-off with a single flag:  
单个二进制直接加载 Hugging Face 官方权重，通过启动参数一键切换精度与上下文档位：

| Preset / 模式 | Flag / 启动参数 | KV Precision / 缓存精度 | Measured Speed (`1× RTX 5090`) / 实测速度 | Quality & VRAM / 精度与显存 |
|---|---|---|---|---|
| **Zero-Loss Flagship** *(零损旗舰)* | `--fp6` | **BF16** `≤64K` · **FP8** `≤256K` | **`1,355` avg / `1,568` peak tok/s** (HE-164)<br>`342` raw `T=1` · `12.8k` PF / `399 tok/s` @ `260K` | **`94.51%`** HE-164 · **`98.50%`** GSM8K<br>`28.52 / 31.36 GiB` (`256K` FP8 KV) |
| **Max Speed** *(极速档)* | `--fp4` *(add `--max-seq 524544 --kv fp8` for `512K`)* | **BF16** `≤64K` · **FP8** `≤512K` | **`1,481` avg / `1,679` peak tok/s** (HE-164)<br>`382` raw `T=1` · **`815`** @ `128K` · **`561`** @ `512K` | `91.46%` HE-164 · **`98.00%`** GSM8K<br>`27.88 GiB` (`256K`) · `30.45 GiB` (`512K`) |
| **1M Context** *(百万上下文)* | `--fp4 --max-seq 1048576 --kv int4` | **INT4** (block-32 stretch) | **`9.0k tok/s`** PF (`111s`) @ `1,000,000`<br>**`431 tok/s`** DF2 (`200` raw) @ `1,000,000` | **100% Needle PASS** + `128/128` 0-diff<br>`31.06 / 31.36 GiB` (`0.30 GiB` free) |

> **Plain-English Glossary / 指标速览：**  
> - **Prefill (`tok/s`)** = how fast the GPU reads your prompt (`14.3k tok/s` reads `128K` tokens in `8.9s`).  
>   **预填充（Prefill）** = GPU 并行读取提示词的速度（`14.3k tok/s`，读完 `128K` 仅需 `8.9 秒`）。  
> - **Raw Decode (`NoSpec`)** = generating 1 token per step (`382 tok/s` short, `302 tok/s` at `260K`, `283 tok/s` at `512K`).  
>   **原始解码（NoSpec）** = 逐词生成速度（短上下文 `382 tok/s`，`260K` 达 `302 tok/s`，`512K` 达 `283 tok/s`）。  
> - **DFlash2** = a `0.33 ms` drafter proposes 8 tokens and the 35B target verifies all 8 in one pass — **100% token-for-token identical** (`0`-token diff) to Raw Decode at `2×–4×` the speed.  
>   **DFlash2 投机解码** = `0.33 ms` 轻量草稿模型一次预测 8 个 token，35B 主模型单步并行校验，输出与原始解码 **100% 逐词一致（0-diff）**，提速 `2×–4×`。  
> - **50%-Depth Needle PASS** = hiding a random 7-digit passkey at the exact midpoint of the prompt (up to token `500,000` of `1,000,000`) and verifying exact recall.  
>   **50% 深度大海捞针 PASS** = 将随机 7 位密钥藏在提示词正中间（最高达 `1,000,000` token 中的第 `500,000` 位置）并验证精确召回。

---

## 1. Short-Context Speed & Accuracy (`1× RTX 5090`) / 短上下文速度与精度

All short-context benchmarks run **inside the default `256K`-allocated binary** (`1× RTX 5090`, 575 W, deterministic greedy `temp=0`). Full logs in [`benchmarks/`](benchmarks/).  
所有短上下文评测均**直接运行于默认 `256K` 显存分配的同一二进制内**（单卡 RTX 5090，575 W，确定性贪心 `temp=0`），原始日志见 [`benchmarks/`](benchmarks/)。

![Short-Context Speed and Latency Comparison](assets/chart_engine_comparison.png)

| Metric (`1× RTX 5090`, Single-Stream) / 指标 | **`--fp4`** *(Max Speed)* | **`--fp6`** *(Zero-Loss)* | **Unquantized `REF`** | **`qwengine`** *(Open)* | **Perence V24** *(Closed)* |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 `pass@1`** | `150/164 (91.46%)` | **`155/164 (94.51%)`** | `152/164 (92.68%)` | — | — |
| **HumanEval-164 Speed (avg / p95 / peak)** | **`1,481`** / `1,615` / **`1,679 tok/s`** | **`1,355`** / `1,502` / **`1,568 tok/s`** | `1,197` / `1,322` / `1,399 tok/s` | `700–1,400+` *(peak)* | `1,083` *(internal)* |
| **GSM8K-200 Accuracy & Speed (avg / peak)** | **`98.0%`** · **`1,123` / `1,541 tok/s`** | **`98.5%`** · **`1,069` / `1,435 tok/s`** | `99.0%` · `971` / `1,279 tok/s` | — | — |
| **`T=1` Raw Latency (`nospec`)** | **`2.62 ms`** (`382 tok/s`) | **`2.93 ms`** (`342 tok/s`) | `3.31 ms` | `3.08 ms` | — |
| **`T=8` Verify / Full Spec Step (`MEGA`)** | **`4.18 ms`** / **`4.16 ms`** | **`4.33 ms`** / `4.62 ms` | `4.61 ms` / `4.80 ms` | `~4.15 ms` / `4.54 ms` | `4.96 ms` / `~5.41 ms` |
| **`DFlash2` Draft (`0` / `2K` ctx)** | **`326 µs`** / **`365 µs`** | **`326 µs`** / **`364 µs`** | `340 µs` | `~350–390 µs` | `397 µs` |
| **Speculative Parity (`0`-token diff)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | **`10/10` (`256/256`)** | `0`-diff reported | Closed |

> **Scope Note:** `qwen4_fast` is designed for **single-stream lowest latency** (`0 → 1M` tokens on one GPU). For high-concurrency multi-user serving, use **vLLM** or **SGLang**.  
> **适用范围**：`qwen4_fast` 专注单卡**单流极致低延迟**（`0 → 1M` 上下文）；若需高并发多用户服务，推荐使用 **vLLM** 或 **SGLang**。

---

## 2. Long-Context Scaling (`2K → 1,000,000` Tokens) / 长上下文实测（最高精度 KV）

`qwen4_fast` runs Qwen4-35B-A3B's **native trained QSA Top-2048 Sparse Indexer** directly on Blackwell FP8 Tensor Cores, keeping **0.0% short-context overhead (`≤ 2K`)** while flattening `32K → 1M` scaling. The table below reports the **highest-precision KV cache that fits on a single 32 GiB RTX 5090** at every context window (**lossless BF16 up to `64K`**, **8-bit FP8 all the way to `512K`**, and opt-in block-32 INT4 only for `1M`):  
`qwen4_fast` 在 Blackwell 原生 FP8 张量核上实现了 Qwen4-35B-A3B 官方训练的 **QSA Top-2048 稀疏注意力索引器**，在 `≤ 2K` 零开销的前提下将 `32K → 1M` 扩展近乎拉平。下表按每个上下文窗口在单卡 32 GiB RTX 5090 上**可容纳的最高 KV 精度**实测（`≤ 64K` 无损 **BF16**，直到 **`512K` 全程 8-bit FP8**，仅 `1M` 使用可选分组-32 INT4）：

![Long-Context Decode and Prefill Scaling 2K to 1M](assets/chart_longctx_scaling.png)

| Filled Context / 上下文 | Highest KV Precision on `32 GiB` / 最高 KV 精度 | Prefill / 预填充 (`--fp4`) | Raw Decode / 原始解码 | DFlash2 Decode / 投机解码 | Parity / 一致性 | 50% Needle / 大海捞针 |
|---:|---|---:|---:|---:|:---:|:---:|
| **`2,048` (`2K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`18,702 tok/s`** (`0.11 s`) | **`375.1 tok/s`** | **`761.0 tok/s`** (`3.73×`) | **`128/128`** | **PASS** |
| **`8,192` (`8K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | **`16,097 tok/s`** (`0.51 s`) | **`362.2 tok/s`** | **`693.4 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`36,000` (`36K`)** | **BF16 KV** (16-bit lossless · `26.5 GiB`) | `11,232 tok/s` (`3.21 s`) | `313.5 tok/s` | **`778.8 tok/s`** (`4.45×`, `512` tok) | **`512/512`** | **PASS** |
| **`36,000` (`36K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,242 tok/s`** (`2.36 s`) | `313.1 tok/s` | **`844.2 tok/s`** (`4.69×`, `512` tok) | **`512/512`** | **PASS** |
| **`41,397` (`41K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`15,113 tok/s`** (`2.74 s`) | `311.8 tok/s` | **`833.2 tok/s`** (`4.61×`, `512` tok) | **`512/512`** | **PASS** |
| **`107,951` (`108K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,369 tok/s`** (`7.51 s`) | `306.4 tok/s` | **`718.3 tok/s`** (`3.99×`, `512` tok) | **`512/512`** | **PASS** |
| **`127,251` (`128K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`14,259 tok/s`** (`8.92 s`) | **`307.7 tok/s`** | **`814.5 tok/s`** (`4.53×`, `512` tok) | **`512/512`** | **PASS** |
| **`260,000` (`256K`)** | **FP8 KV** + QSA-Top2048 (`27.9 GiB`) | **`13,577 tok/s`** (`19.2 s`) | **`302.0 tok/s`** | **`594.9 tok/s`** (`3.53×`) | **`128/128`** | **PASS** |
| **`524,288` (`512K`)** | **FP8 KV (8-bit!)** + QSA-Top2048 (`30.5 GiB`) | **`11,939 tok/s`** (`43.9 s`) | **`283.3 tok/s`** | **`561.4 tok/s`** (`3.62×`) | **`128/128`** | **PASS** |
| **`1,000,000` (`1M`)** | **INT4 KV** (32 GiB stretch · `31.0 GiB`) | **`9,027 tok/s`** (`110.8 s`) | **`199.9 tok/s`** | **`430.8 tok/s`** (`3.05×`) | **`128/128`** | **PASS** |

*Notes: (1) At `≤ 16K`, dense attention (`--kv bf16` or `--no-qsa-sparse`, up to `17.6k` PF / `367` raw / `839` DF2 at `8K`) beats sparse due to fixed indexer cost; QSA-Top2048 wins decisively from `32K → 1M`. (2) Also verified: `64K` BF16 lossless (`8.4k` PF / `279` raw / `499` DF2), hard prose `2K → 128K` FP8 (`4/4` PASS), and `--fp6` zero-loss `2K → 260K` FP8 (`12.8k` PF / `265` raw / `399` DF2 @ `260K`, `5/5` PASS). Full logs in [`benchmarks/r5_w22b_*`](benchmarks/).*  
*说明：（1）`≤ 16K` 时稠密注意力（`--kv bf16` 或 `--no-qsa-sparse`，`8K` 可达 `17.6k / 367 raw / 839 DF2`）更快，`32K → 1M` 起原生 QSA-Top2048 全面领先；（2）同步验证 `64K` 无损 BF16、`2K → 128K` 硬核技术散文与 `--fp6` 零损档 `2K → 260K` 全部 `100%` 比特一致且大海捞针全过，日志见 [`benchmarks/r5_w22b_*`](benchmarks/)。*

---

## 3. VRAM Budget (`32 GiB`) & Accuracy Frontier / 单卡显存分配与精度前沿

30 of Qwen4-35B-A3B's 40 layers are fixed-state **Gated DeltaNet** (kept in full **FP32** at every context length) and only 10 layers use KV-cached attention (`2` KV heads each). On a 32 GiB RTX 5090 (`31.36 GiB` usable), that leaves enough VRAM for **lossless BF16 KV up to `64K` (`26.48 GiB`)** and **8-bit FP8 KV up to `512K` (`30.45 GiB`, `0.91 GiB` free — zero INT4)**. Only `1,000,000` (1M) FP8 KV (`~10.2 GiB` → `35.8 GiB` total) exceeds 32 GiB VRAM, where our opt-in block-32 INT4 KV fits `1M` into `31.06 GiB`:  
Qwen4-35B-A3B 的 40 层中有 30 层为固定状态 **Gated DeltaNet**（任意上下文长度下均保持全精度 **FP32**），仅 10 层需要 KV 缓存（每层 2 个 KV 头）。因此在单卡 32 GiB RTX 5090（可用 `31.36 GiB`）上，可直接容纳 **`≤ 64K` 无损 BF16 KV（`26.48 GiB`）** 与 **直到 `512K` 的 8-bit FP8 KV（`30.45 GiB`，剩余 `0.91 GiB`，无需 INT4）**；仅 `1M` FP8 KV（`35.8 GiB`）超出 32 GiB 物理显存，此时可选分组-32 INT4 KV 将 `1M` 压进 `31.06 GiB`：

![VRAM Budget and HumanEval Accuracy vs Speed Pareto](assets/chart_vram_accuracy.png)

---

## 4. Multi-Arch `qwen4_fast_iq` (`RTX 3090 24 GB`, `sm_89` 12–16 GB & `sm_120`) / 多架构引擎（RTX 3090 与 12–16 GB 显卡）

Built as a companion zero-Python C++17 + CUDA engine (`csrc/engine_iq.cu` + `csrc/kernels_iq_w4.cuh`, single 3-arch fatbin `sm_86 + sm_89 + sm_120`, **0 register spills** on `sm_86` across all kernels), `qwen4_fast_iq` runs ISTA-DASLab's **`GSQ-RCO-IQ3_XXS`** (`14.03 GB` GPU trunk) + zero-copy UVA `IQ4_NL` PLE n-gram table (`10.73 GiB` host RAM) + compact `Q4_0` `DFlash2` (`159 MiB` VRAM) + optional zero-cost `--cvec` refusal control vector — leaving [`csrc/engine.cu`](csrc/engine.cu) (`sm_120a` RTX 5090) 100% untouched:  
新增配套纯 C++17 + CUDA 多架构引擎 [`csrc/engine_iq.cu`](csrc/engine_iq.cu) + [`csrc/kernels_iq_w4.cuh`](csrc/kernels_iq_w4.cuh)（单份 `sm_86 + sm_89 + sm_120` 三架构 fatbin，`sm_86` 全内核 **0 寄存器溢出**），原生运行 **`GSQ-RCO-IQ3_XXS`**（`14.03 GB` GPU 权重）+ 零拷贝 UVA `IQ4_NL` PLE 词表（`10.73 GiB` 内存）+ 轻量 `Q4_0` `DFlash2`（`159 MiB` 显存）+ 可选零开销 `--cvec` 拒答控制向量，同时保持 [`csrc/engine.cu`](csrc/engine.cu) 100% 零改动：

![qwen4_fast_iq Multi-Arch RTX 3090 and sm_89 Ada Speed and Long-Context VRAM](assets/chart_3090_sm89_multiarch.png)

### 4.1 Verified `1× RTX 3090` (`sm_86`, 24 GB) — Wave 4.7 Short Context, Gate B Accuracy & `--cvec` / 单卡 RTX 3090 实测速度、精度与控制向量

Wave 4.7 adds `sm_86` **FP16/BF16 Tensor-Core prefill (`114 TFLOPS` cuBLAS FP16-TC)**, **64-token ping-pong Direct-INT8-TC Prefill MoE** (covering all 6 I-quant formats including exact int8 `IQ1_M`), **Chunk-64 Schur-Complement WY Gated DeltaNet** (prefill + `T≥64` verify + `n_acc≥32` commit), **packed INT8-TC verify (`T=8..128`, `T=8 = 9.90 ms`, `T=64 = 38.91 ms`, `T=128 = 73.71 ms`)**, and **multi-slot 4-gram AIMD Hybrid speculation (`T=8→128`)**. All RTX 3090 runs keep **`10,240/10,240 (100.0%)` MoE experts resident in VRAM** (`17.46 / 23.56 GiB` at 64K lossless BF16 KV, `6.10 GiB` free), with **100% `0`-token diff bit-exact parity** (`nospec == dflash2 == hybrid`) and **`0.00 ms` `--cvec` overhead** (raw logs in [`benchmarks/rtx3090/w47_*`](benchmarks/rtx3090/)):  
Wave 4.7 新增 `sm_86` **FP16/BF16 张量核预填充（`114 TFLOPS` FP16-TC）**、**64-token 乒乓 Direct-INT8-TC 预填充 MoE**（覆盖含精确 int8 `IQ1_M` 在内的全部 6 种 I-quant）、**Chunk-64 Schur 补块 WY GDN**（覆盖预填充、`T≥64` 校验与 `n_acc≥32` 提交）、**Packed INT8-TC 校验（`T=8..128`）**与 **4-gram 多槽 AIMD 混合投机（`T=8→128`）**。RTX 3090 全程 **`10,240/10,240（100.0%）` 专家常驻显存**，所有测试 **100% `0`-diff 比特一致**，`--cvec` 融合于 HC combine 核实现 **`0.00 ms` 零额外延迟**（完整原始日志见 [`benchmarks/rtx3090/w47_*`](benchmarks/rtx3090/)）：

| Workload (`1× RTX 3090`, 24 GB) / 评测项 | Raw `NoSpec` (`T=1=6.25ms`) | `DFlash2` (Think OFF) | `DFlash2` (Think ON) | `Hybrid` (4-gram + DF2) | Parity / Accuracy / 精度与一致性 |
|---|---:|---:|---:|---:|:---:|
| **Cold Prefill (`pp2048` / `pp8192`)** | **`5,336.8`** / **`5,197.2 tok/s`** | `0.384 s` / `1.576 s` | — | — | `4.0×–4.2×` over Wave 3 |
| **Prose** (800-word essay) | `162.1 tok/s` | `205.0 tok/s` (`2.52×`) | **`290.7 tok/s`** (`3.56×`) | `288.9 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Code** (Python quicksort) | `163.2 tok/s` | **`304.9 tok/s`** (`3.85×`) | **`337.5 tok/s`** (`4.13×`) | `333.6 tok/s` *(ON)* | **`256/256` (`0`-diff)** |
| **Structured JSON** (20 records) | `161.8 tok/s` | **`410.5 tok/s`** (`5.12×`) | `325.3 tok/s` (`4.03×`) | `337.2 tok/s` | **`256/256` (`0`-diff)** |
| **Short Agentic Edit** (`212` tok) | `160.8 tok/s` | **`606.1 tok/s`** (`7.89×`) | `459.8 tok/s` (`5.80×`) | **`654.2 tok/s`** (`14.07×`) | **`212/212` (`0`-diff)** |
| **Sustained 220-Line Edit** (`1,536` tok, `T≤128`) | `151.4 tok/s` (`5,281` PF) | — | — | **`1,042.1 tok/s`** (`52.77×`) | **`1536/1536` (`0`-diff)** |
| **HumanEval-164** (all 164 probs, greedy) | — | **`563.7 tok/s`** avg (`640.0` peak) | — | — | **`149/164 (90.85%)`** (`7.17×`) |
| **GSM8K-200** (all 200 probs, greedy) | — | **`463.7 tok/s`** avg (`591.5` peak) | — | — | **`196/200 (98.00%)`** (`5.82×`) |
| **`--cvec` Control Vector** (`scale=1.0`) | `161.2 tok/s` (**`0.00 ms` Δ**) | `203.8 tok/s` (`2.49×`) | Refusal → exact compliance | — | **`128/128` (`0`-diff)** |

### 4.2 Verified `1× RTX 3090` Long-Context (`64K → 1,000,000` Tokens, 100% VRAM Experts!) / 单卡 3090 百万上下文实测

Using our FP16-TC + 64-token ping-pong INT8-TC prefill pipeline, 8-head GQA-shared vectorized QSA kernel (`k_qsa_splitkv_gqa8_iq`), batched 64-query `sm_86` INT8-TC QSA indexer, and deterministic bitonic-sorted Top-512 selection, a single 24 GB RTX 3090 holds **100% of all 10,240 experts in VRAM all the way to `1,000,000` tokens** with `3.8k–4.9k tok/s` prefill (`240K` prompt prefilled in **`55.7 s`**!):  
依托 FP16-TC + 64-token 乒乓 INT8-TC 预填充管线、8-头 GQA 共享向量化 QSA 注意力核与批量 64 查询 INT8-TC 索引器，单卡 24 GB RTX 3090 直到 **`1,000,000`（1M）上下文依然 100% 专家常驻显存**，预填充达 `3.8k–4.9k tok/s`（`240K` 仅需 **`55.7 秒`**）：

| Context Cap (`1× RTX 3090`) / 上下文 | KV Precision / 精度 | VRAM Used (`23.56 GiB`) / 显存 | Experts in VRAM | Wave 4.7 Prefill / 预填充 | Verified Needle Prompt & Decode / 大海捞针与解码 | 50% Needle |
|---:|---|---:|:---:|---:|---|:---:|
| **`64K`** (`65,536`) | **BF16 KV** (lossless) | **`17.46 GiB`** (`6.10 GiB` free) | **`100.0%`** (`10,240/10,240`) | **`4,923 tok/s`** (`12.2 s`) | `60,026` tok filled · Wave 3 `64K`: `147.7` raw / `169.1` DF2 (`0`-diff) | **PASS** (`7492813`) |
| **`256K`** (`262,144`) | **INT8 KV** (block-32) | **`18.93 GiB`** (`4.63 GiB` free) | **`100.0%`** (`10,240/10,240`) | **`4,305 tok/s`** (`55.7 s`) | `239,976` tok filled · **`167.9 tok/s`** DF2 (`2.64×`) | **PASS** (`7492813`) |
| **`512K`** (`524,288`) | **INT8 KV** (block-32) | **`21.13 GiB`** (`2.43 GiB` free) | **`100.0%`** (`10,240/10,240`) | **`4,430 tok/s`** (`32K` PF) | Wave 3 full `511,993` tok filled: **`134.8 tok/s`** DF2 (`192`-tok steady) | **PASS** (`7492813`) |
| **`1M`** (`1,048,576`) | **INT4 KV** (block-32) | **`21.41 GiB`** (`2.15 GiB` free) | **`100.0%`** (`10,240/10,240`) | **`3,849 tok/s`** (`32K` PF) | Wave 3 full `1,000,041` tok filled: **`119.2 tok/s`** DF2 (`192`-tok steady) | **PASS** (`7492813`) |

### 4.3 Native `sm_89` Ada (`16 GB` & `12 GB` VRAM Fit — Zero SSD Streaming!) / 原生 `sm_89` 12–16 GB 显卡实测

For 12 GB GPUs (e.g., **RTX 4070 / 4070 Ti `sm_89`**), `qwen4_fast_iq` automatically places `token_embd` (`0.95 GiB`) in zero-copy UVA host RAM and packs the hottest **`~70–77%`** of experts into VRAM ranked by our included **19.1M-hit multi-domain routing profile** ([`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin), where top-75% experts cover **`98.76%`** of all routing hits!), keeping the cold tail in zero-copy UVA RAM (**zero SSD streaming, zero CUDA Graph breaks**). Below are real native `sm_89` measurements on a 70 W **`NVIDIA RTX 2000 Ada` (`16 GB`, `224 GB/s`)** plus 12 GB VRAM cap (`--force-vram-mb 12288`, exact `11.63 GiB` RTX 4070 footprint) on both `sm_89` and `sm_86`:  
面向 12 GB 显卡（如 **RTX 4070 / 4070 Ti `sm_89`**），引擎自动将 `token_embd`（`0.95 GiB`）放入零拷贝 UVA 内存，并按仓库附带的 **1,910 万次实测路由频率表**（[`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin)，前 75% 热门专家覆盖 **`98.76%`** 路由命中！）将热门专家常驻显存、冷尾专家放零拷贝 UVA 内存（**零 SSD 流式加载、不断 CUDA Graph**）。下表为真机原生 `sm_89` **70 W RTX 2000 Ada（16 GB，`224 GB/s`）** 及 12 GB 显存上限（`--force-vram-mb 12288`，精确 `11.63 GiB` RTX 4070 显存占用）实测：

| Measured Hardware & VRAM Budget / 实测硬件与显存配置 | Context & KV / 上下文 | VRAM Used / 显存 | Experts in VRAM | `NoSpec` | `DFlash2` (Code / Edit) | Parity & Needle / 校验 |
|---|---|---:|:---:|---:|---:|:---:|
| **`1× RTX 2000 Ada`** (`sm_89`, 16 GB, 70 W, `224 GB/s`) | `64K` INT8 KV | `14.25 / 15.58 GiB` | **`100.0%`** (`10,240`) | `69.6 tok/s` | **`136.6`** / **`220.9 tok/s`** *(Hybrid)* | **`4/4` `0`-diff PASS** |
| **`1× RTX 2000 Ada`** (`sm_89`, **`12 GB` cap** `--force-vram-mb 12288`) | `64K` INT8 KV | **`11.63 GiB`** | `77.0%` (`7,885`) | `64.1 tok/s` | **`106.4`** / **`188.9 tok/s`** | **`4/4` `0`-diff** · **`64K` Needle PASS** |
| **`1× RTX 2000 Ada`** (`sm_89`, **`12 GB` cap** `--force-vram-mb 12288`) | `128K` INT8 / `256K` INT4 | **`11.63 GiB`** | `71.0%` / `69.9%` | `61.0` / `60.8` | `98.5` / **`167.6 tok/s`** | **`4/4` `0`-diff PASS** |
| **`1× RTX 3090`** (`sm_86`, **`12 GB` cap** `--force-vram-mb 12288`, `936 GB/s`*) | `64K` INT8 / `256K` INT4 | **`11.63 GiB`** | `75.6%` / `68.4%` | `155.6` / `145.4` | **`231.3`** / **`387.5 tok/s`** | **`4/4` `0`-diff PASS** |

*\*Note: RTX 4070 / 4070 Ti (`12 GB`, `sm_89`, `504 GB/s`) runs the exact same `sm_89` binary and exact `11.63 GiB` VRAM footprint verified above; real 12 GB `sm_89` throughput scales between RTX 2000 Ada (`224 GB/s`) and the `936 GB/s` 12 GB-capped RTX 3090 row. Full raw logs in [`benchmarks/rtx3090/`](benchmarks/rtx3090/) and [`benchmarks/sm89/`](benchmarks/sm89/).*  
*\*说明：RTX 4070 / 4070 Ti（`12 GB`，`sm_89`，`504 GB/s`）直接运行上述完全相同的 `sm_89` 二进制与 `11.63 GiB` 显存布局，实测速度介于 `224 GB/s` RTX 2000 Ada 与 `936 GB/s` 12 GB 限额 RTX 3090 之间；全部原始日志见 [`benchmarks/rtx3090/`](benchmarks/rtx3090/) 与 [`benchmarks/sm89/`](benchmarks/sm89/)。*

### 4.4 RTX 4070 / 4070 Ti (`12 GB`) & 4070 Ti Super (`16 GB`) Guide / RTX 4070 专属运行指南

`qwen4_fast_iq` runs Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS`) + `DFlash2` directly on a **12 GB RTX 4070 / 4070 Super / 4070 Ti (`sm_89`, `504 GB/s`)** inside **`11.63 GiB` VRAM** with **zero SSD streaming** and **zero CUDA Graph breaks**:  
`qwen4_fast_iq` 可在 **12 GB RTX 4070 / 4070 Super / 4070 Ti（`sm_89`，`504 GB/s`）** 上直接以 **`11.63 GiB` 显存**运行 Qwen4-35B-A3B（`GSQ-RCO-IQ3_XXS`）+ `DFlash2`，全程**零 SSD 流式加载、不断 CUDA Graph**：

- **System requirements / 硬件要求**：12 GB `sm_89` GPU + **32 GB system RAM recommended** (`~15 GiB` pinned UVA host RAM for the `10.73 GiB` PLE table, `0.95 GiB` `token_embd`, and `~2.8 GiB` cold expert tail) + Linux / WSL2 with CUDA 12.x (`nvcc` + `cublas`).  
  12 GB `sm_89` 显卡 + **推荐 32 GB 系统内存**（约 `15 GiB` 零拷贝锁页 UVA 内存用于存放 `10.73 GiB` PLE 词表、`0.95 GiB` 词嵌入与 `~2.8 GiB` 冷尾专家）+ Linux / WSL2 与 CUDA 12.x。
- **Always pass `--expert-profile profiles/expert_profile_q4ep.bin` on 12 GB / 12 GB 显卡务必启用路由频率表**：Packs the hottest `70–77%` of experts into VRAM (covering **`98.76%`** of routing hits from our 19.1M-hit multi-domain profile) so PCIe misses stay below ~1.2% per step. Without it, round-robin placement hits PCIe constantly.  
  将最热门 `70–77%` 专家常驻显存（覆盖 **98.76%** 路由命中），大幅减少 PCIe 访问；若不传该参数则会退化为轮询分配、速度显著下降。
- **Recommended presets / 推荐配置档位**：
  - **Daily driver (`64K` INT8 KV, `11.63 GiB`, `77%` VRAM experts)**: best speed (`~110–125 tok/s` raw, `~170–200` DF2 Code, `~290–340` DF2 Edit — bracketed between measured `224 GB/s` `sm_89` RTX 2000 Ada and `936 GB/s` 12 GB-capped RTX 3090 above).  
    **日常主力（`64K` INT8 KV，`11.63 GiB`，`77%` 显存专家）**：速度最优（基于同二进制 `224 GB/s` RTX 2000 Ada 与 `936 GB/s` 12 GB 限额 3090 实测区间推算：原始解码约 `110–125 tok/s`，代码约 `170–200 tok/s`，代码编辑约 `290–340 tok/s`）。
  - **Long context (`128K` INT8 / `256K` INT4 KV, `11.63 GiB`, `70–71%` VRAM experts)**: fits full 128K–256K contexts inside 12 GB VRAM.  
    **长上下文（`128K` INT8 / `256K` INT4 KV，`11.63 GiB`，`70–71%` 显存专家）**：12 GB 单卡完整容纳 128K–256K 上下文。
  - **RTX 4070 Ti Super (`16 GB`, `672 GB/s`)**: fits **`100%` (`10,240/10,240`) experts in VRAM** at `64K` INT8 (`14.25 GiB`) with zero PCIe expert misses.  
    **RTX 4070 Ti Super（`16 GB`，`672 GB/s`）**：`64K` INT8 下仅占 `14.25 GiB`，**100% 全部 10,240 个专家常驻显存**、零 PCIe 专家回退。

```bash
# Compile specifically for RTX 4070 / 4070 Super / 4070 Ti (sm_89)
nvcc -O3 -std=c++17 --use_fast_math \
  -gencode arch=compute_89,code=sm_89 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

# After downloading & packing weights (Section 4.5 step 1):
# 64K INT8 daily driver (11.63 GiB VRAM, 77% hot experts in VRAM)
python3 tools/bench_iq_3090_4070.py \
  --bin ./qwen4_fast_iq \
  --tokenizer /root/models/q4tok/tokenizer-compat \
  --expert-profile profiles/expert_profile_q4ep.bin \
  --mode both --max-seq 65536 --kv int8

# 256K INT4 long context on 12 GB (11.63 GiB VRAM, 70% hot experts in VRAM)
python3 tools/bench_iq_3090_4070.py \
  --bin ./qwen4_fast_iq \
  --tokenizer /root/models/q4tok/tokenizer-compat \
  --expert-profile profiles/expert_profile_q4ep.bin \
  --mode both --max-seq 262144 --kv int4
```

### 4.5 Quickstart (`qwen4_fast_iq` — RTX 3090 / 4070 / 4090 / 2000 Ada / 5090) / 多架构引擎三步上手

```bash
# 1. Download GSQ-RCO-IQ3_XXS + PLE IQ4_NL + DFlash2 + optional cvec (~27 GB)
pip install huggingface_hub transformers safetensors jinja2
python3 -c '
from huggingface_hub import hf_hub_download, snapshot_download
hf_hub_download("alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", filename="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", local_dir="/root/models")
hf_hub_download("alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", filename="ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf", local_dir="/root/models")
hf_hub_download("alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", filename="qwen4-35b-a3b-cvec-nht.gguf", local_dir="/root/models")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", allow_patterns=["model.safetensors","config.json"], local_dir="/root/models/dflash2")
snapshot_download("Qwen/Qwen4-35B-A3B", allow_patterns=["tokenizer-compat/*"], local_dir="/root/models/q4tok")
'
python3 tools/pack_gguf_iq.py \
  --gguf /root/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --out /root/models/qwen4_iq.q4iq \
  --dflash-dir /root/models/dflash2 --dflash-out /root/models/dflash2_q4.q4iq \
  --cvec-gguf /root/models/qwen4-35b-a3b-cvec-nht.gguf --cvec-out /root/models/cvec.q4iq

# 2. Compile multi-arch fatbin (sm_86 + sm_89 + sm_120 — 0 spills on sm_86!)
nvcc -O3 -std=c++17 --use_fast_math \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

# 3. Run on RTX 3090 (24 GB: 64K BF16 / 512K INT8 / 1M INT4) or 12 GB RTX 4070 (pass --expert-profile!)
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq --tokenizer /root/models/q4tok/tokenizer-compat --mode both --max-seq 65536 --kv bf16 --profile-step
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq --tokenizer /root/models/q4tok/tokenizer-compat --mode dflash2 --max-seq 1048576 --kv int4 --needle-len 1000000
python3 tools/bench_iq_3090_4070.py --bin ./qwen4_fast_iq --tokenizer /root/models/q4tok/tokenizer-compat --expert-profile profiles/expert_profile_q4ep.bin --mode both --max-seq 65536 --kv int8
```

---

## 5. Quickstart (`qwen4_fast` — `1× RTX 5090` NVFP4, CUDA 12.8+) / RTX 5090 三步上手

### 1. Download & Pack Official Weights (~1 min) / 下载并打包官方权重
```bash
pip install huggingface_hub safetensors transformers datasets tiktoken xgrammar
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("local-inference-lab/Qwen4-35B-A3B-NVFP4", local_dir="/root/models/qwen4_nvfp4")
snapshot_download("RadixArk/Qwen4-35B-A3B-Dflash2", local_dir="/root/models/dflash2")
'
python3 tools/pack_weights.py
```

### 2. Compile for Blackwell `sm_120a` / 编译
```bash
nvcc -O3 -std=c++17 -arch=sm_120a --use_fast_math \
  -Xcompiler -fopenmp -lineinfo \
  csrc/engine.cu -o qwen4_fast -lcudart
```

### 3. Run / 运行评测
```bash
# Zero-Loss Flagship (--fp6: 94.51% HE-164, 100% exact BF16 lm_head, 256K FP8 KV)
./qwen4_fast --fp6 --profile
python3 tools/eval_engine.py 256 --all --fp6

# Max Speed (--fp4: 1,481 avg / 1,679 peak tok/s HE-164, 2.62 ms T=1, 256K FP8 KV)
./qwen4_fast --fp4 --profile
python3 tools/eval_engine.py 256 --all --fp4

# Long-Context Sweeps (Highest-Precision KV per Window)
python3 tools/eval_longctx.py --lengths 2048,8192,32768,64000 --max-new 128 --max-seq 65536 --kv bf16 --mode both --fp4
python3 tools/eval_longctx.py --lengths 36000,41397,107951,127251 --max-new 512 --max-seq 262144 --kv fp8 --mode both --fp4
python3 tools/eval_longctx.py --lengths 524288 --max-new 128 --max-seq 524544 --kv fp8 --mode both --fp4
python3 tools/eval_longctx.py --lengths 524288,1000000 --max-new 128 --max-seq 1048576 --kv int4 --mode both --fp4

# Full Accuracy Suite (HumanEval-164 + GSM8K-200)
python3 tools/eval_accuracy.py --suite all --configs FP4_TURBO,FP6_EXACT
```

---

## 6. Under the Hood / 核心工程设计

- **Native QSA Top-2048 Sparse Attention (`csrc/kernels_w22_qsa.cuh`)**: Exact Blackwell FP8 Tensor-Core implementation of Qwen4's group-4 compressed QSA indexer — 32-query-reuse prefill scorer (`4×` less K-cache traffic), zero-bin-skip 256-bin deterministic Radix Top-512, 16-way warp-ballot union sparse prefill, and 64-split zero-spill FlashDecoding (`10×` QSA decode in `0.55 ms` @ `128K`, `0.65 ms` @ `256K`, `1.09 ms` @ `1M`) paired with zero-overhead short-context graphs for `≤ 2K`.  
  **原生 QSA Top-2048 稀疏注意力**：在 Blackwell FP8 张量核上精确实现 Qwen4 官方 4-token 压缩索引器、32 查询复用预填充评分核、零桶跳过 256 桶精确基数 Top-512、16 路并集稀疏预填充与 64 分块零溢出解码（10 层 QSA 解码 `128K 0.55 ms`、`256K 0.65 ms`、`1M 1.09 ms`），并保留 `≤ 2K` 零开销短上下文图。
- **100% Bit-Exact BF16 `lm_head` in `319 µs` (`jmeans-MXFP6`)**: Scans all `248,320` vocabulary rows in native MXFP6 with mathematically exact Cauchy-Schwarz bounds (`99.991%` pruned → ~22 survivors verified in exact BF16), achieving `0.00%` `lm_head` accuracy loss (`94.51%` HumanEval-164 on `--fp6`).  
  **`319 µs` 实现 100% 比特精确 BF16 `lm_head`**：原生 MXFP6 扫描全部 `248,320` 词表并结合严格柯西-施瓦茨上界剪枝 `99.991%`，仅对约 22 个候选做精确 BF16 复核，助力 `--fp6` 在 HumanEval-164 取得 `94.51%`。
- **Static CUDA Mega-Graph + Pre-`PDL_WAIT()` Prefetch (`2.62 ms` `T=1`, `326 µs` Draft)**: Captures context commit, overlapped 30-layer GDN & zero-copy UVA Engram/PLE rollback, DFlash2 draft, and `B=8` verification into one static graph, with pre-`PDL_WAIT()` weight prefetching, inline NVFP4 quantization, and exact 2-wave `340`-CTA projections.  
  **静态 CUDA Mega-Graph + `PDL_WAIT()` 前预取**：单图融合上下文提交、30 层 GDN 与零拷贝 UVA PLE 状态隐藏回滚、DFlash2 草稿及 `B=8` 校验，并结合 `PDL_WAIT()` 前权重预取与内联 NVFP4 量化。
- **Head-Major KV + Zero-Spill Prefill (`19.2k tok/s` Short, `11.9k` @ `512K` FP8)**: Contiguous `[2][max_seq][dim]` BF16/FP8/INT4 KV layout, 2D-parallel Conv1D (`0.56 ms` / 30 layers), Schur-complement WY GDN (`14.3 ms`), 64/128-row high-occupancy Prefill MoE, and 6-instruction `__byte_perm` lossless INT4→FP8 unpack for the `1M` stretch mode.  
  **头优先 KV + 零溢出高速预填充**：连续 `[2][max_seq][dim]` BF16/FP8/INT4 布局、2D 并行 Conv1D（30 层 `0.56 ms`）、Schur 补块 WY GDN（`14.3 ms`）、高占用预填充 MoE 及 6 指令 `__byte_perm` 无损 INT4→FP8 解包。

<details>
<summary><b>Repository Structure & Full Engineering Report / 代码结构与完整评测报告（点击展开）</b></summary>

- [`csrc/engine.cu`](csrc/engine.cu) — Zero-Python Blackwell `sm_120a` RTX 5090 engine, short & sparse CUDA Mega-Graphs, UVA zero-copy PLE loader, profiler & CLI  
- [`csrc/engine_iq.cu`](csrc/engine_iq.cu), [`csrc/kernels_iq_w4.cuh`](csrc/kernels_iq_w4.cuh), [`csrc/kernels_iq_sm86.cuh`](csrc/kernels_iq_sm86.cuh), [`csrc/ggml_iq_common.cuh`](csrc/ggml_iq_common.cuh), [`csrc/ggml_iq_tables.cuh`](csrc/ggml_iq_tables.cuh), [`csrc/model_format_iq.hpp`](csrc/model_format_iq.hpp) — Multi-arch `sm_86 + sm_89 + sm_120` GGUF/IQ engine (Wave 4.7 FP16/BF16-TC prefill, 64-tok ping-pong INT8-TC MoE, Chunk-64 WY GDN, packed INT8-TC `T=8..128` verify, 4-gram AIMD hybrid speculation, all 13 GGML quant formats, 8-head GQA-shared QSA, auto hot-VRAM/cold-UVA expert placement, zero-cost `--cvec`)  
- [`tools/pack_gguf_iq.py`](tools/pack_gguf_iq.py), [`tools/bench_iq_3090_4070.py`](tools/bench_iq_3090_4070.py), [`profiles/expert_profile_q4ep.bin`](profiles/expert_profile_q4ep.bin) — Fast `.q4iq` packer, 3090/4070/Ada benchmark & needle harness, and 19.1M-hit multi-domain expert routing profile  
- [`csrc/kernels_w22_qsa.cuh`](csrc/kernels_w22_qsa.cuh) — Native Qwen4 QSA Top-2048 sparse indexer, 32-Q prefill scorer, Radix Top-512, union prefill & 64-split FlashDecoding  
- [`csrc/kernels_w21.cuh`](csrc/kernels_w21.cuh) & [`csrc/kernels_w21c.cuh`](csrc/kernels_w21c.cuh) — Pre-`PDL_WAIT()` HC `W_up`, inline NVFP4, `340`-CTA GDN, Head-Major FP8/INT4 Split-KV, 2D Conv1D, Schur WY GDN & high-occupancy Prefill MoE  
- [`csrc/kernels_w20.cuh`](csrc/kernels_w20.cuh) & [`csrc/kernels_longctx.cuh`](csrc/kernels_longctx.cuh) — `256K–1M` KV cache, zero-spill parallel-softmax FlashAttention, `64×128` prefill GEMMs & TC Split-KV DFlash2 attention  
- [`csrc/kernels_w18.cuh`](csrc/kernels_w18.cuh), [`csrc/kernels_tc.cuh`](csrc/kernels_tc.cuh), [`csrc/kernels_w15.cuh`](csrc/kernels_w15.cuh), [`csrc/kernels_w16.cuh`](csrc/kernels_w16.cuh) — Blackwell `sm_120a` MXFP6/MXFP8/NVFP4/FP16-TC GEMMs, MoE, HyperConnections & `jmeans-MXFP6` exact `lm_head`  
- [`csrc/kernels_ops.cuh`](csrc/kernels_ops.cuh) & [`csrc/kernels_dflash2.cuh`](csrc/kernels_dflash2.cuh) — PDL-chained GDN recurrence, QSA attention, Engram/PLE dilated conv & DFlash2 drafter  
- [`tools/pack_weights.py`](tools/pack_weights.py), [`tools/eval_engine.py`](tools/eval_engine.py), [`tools/eval_longctx.py`](tools/eval_longctx.py), [`tools/eval_accuracy.py`](tools/eval_accuracy.py), [`tools/make_readme_charts.py`](tools/make_readme_charts.py) — Weight packer, parity/NIAH/accuracy harnesses & chart generator  
- [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) & [`benchmarks/`](benchmarks/) — Complete 5-round engineering report, `autoresearch_log.tsv`, and every raw RTX 5090 log & per-problem JSON

</details>

---

## License / 开源协议

Apache 2.0 — see [LICENSE](LICENSE).  
采用 Apache 2.0 协议，详见 [LICENSE](LICENSE)。
