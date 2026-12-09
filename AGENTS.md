# Project rules for agents (especially the local model)

Reference machine (the one this was developed on — rescale every number below to yours):
~32 GB RAM total, swap is zram-only (16 GiB compressed), one RTX 3090 24 GiB.
On it, a resident `qwen4_fast_iq` server (`serve/qwen4_fast_server.py`) already pins
~11.5 GiB of host RAM (PLE n-gram UVA table) and ~22 GiB of VRAM. Free RAM is
scarce; `systemd-oomd` kills the whole agent cgroup when memory+swap exceed
90% (this killed the local-model session twice on 2026-12-09, 14:54 and 15:06).

## Memory rules — do not OOM the session

- **Never load a whole model file into RAM to inspect it.** No
  `open(...).read()`, `np.fromfile`, `torch.load`, safetensors tensor loads,
  gguf-py tensor materialization, or `cat`/`cp` of `.gguf` / `.q4iq` /
  `.safetensors` files (they are 0.6–17 GiB each). To read metadata, use the
  header-only path, which never touches tensor bytes:

      python3 tools/gguf_inspect.py <file.gguf>    # ~60 MiB RSS on a 15 GiB file
      python3 tools/gguf_inspect.py <file.gguf> --filter attention

  (`tools/gguf_reader.GGUFFile` is the underlying header parser.)
- **Never spawn a second inference engine** (`qwen4_fast_iq`, `llama-server`,
  `maya-ik2`, …) while one is already resident. Check first:
  `pgrep -af 'qwen4_fast|llama-server|maya-ik2'` and `nvidia-smi`.
  A second instance re-mmaps the 11.5 GiB PLE table and re-allocates VRAM.
- Before any command expected to use >1 GiB, run `free -h` and proceed only
  if there is real headroom. If tensor bytes are genuinely needed, stream
  them in chunks of at most 64 MiB (`seek`/`read(n)`), never whole-file.
- The reference machine's example user service (`qwen4-fast.service`) runs `--max-seq 524544 --kv int8`
  (≈500K tier): same ~5 GiB KV footprint as the former 1M/int4 config but
  at 8-bit precision. The wrapper default if launched manually is
  `--max-seq 131072 --kv int8`. `--max-seq 1048576 --kv int4` is only for
  VRAM-fit benchmarks: it pins ~22/24 GiB VRAM and leaves no room for a
  second CUDA context. KV math for Qwen4-35B-A3B: 10 full-attention layers
  (41 blocks, interval 4) x 2 KV heads x (256+256) dims = 20 KiB/token in
  BF16, 10 KiB/token FP8, 5 KiB/token INT4-packed.
- If a command dies with `Killed: out of memory`, that is `systemd-oomd`
  killing the agent scope, not a CUDA error and not the model server
  (which survives). Shrink the command's footprint and retry; do not retry
  the same load, and do not try to "fix" it by disabling oomd.
