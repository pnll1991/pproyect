# Benchmarks hyperfactor-ipr v1.0.1 — RTX 3090 (sm_86), Ryzen 5 3600, 32 GB RAM

`hf_v3_publication_rtx3090.json`: suite de publicación P1-P4 completa (`benchmark_hf_v3_publication.py`), clang 23.1.5 (Arch) + gcc 16.2.1, PyTorch 2.16 CPU.

Resumen:
- **P1** branching zero-cost: 18.6M branches/s, seal incremental 337167x.
- **P2** audit10k: ~22M loops/s, 0 tokens cloud.
- **P3** CodeFactory sharded: 128 shards 7.97x speedup (10524 LOC), 256 shards 8.44x (21020 LOC), paridad gcc/clang/ASan, 0 defectos.
- **P4** GPU steady-state: 86.08 Gevals/s best, 1.319 ms hot, 0 dups.

Reproducir:
```bash
uv venv .venv && uv pip install --python .venv/bin/python numpy torch --index-url https://download.pytorch.org/whl/cpu
python benchmark_hf_v3_publication.py
```
Requiere `clang` (ASan/UBSan runtime libs) y el `libsoftdeck.so` compilado (`make cpu`).
