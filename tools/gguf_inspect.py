#!/usr/bin/env python3
"""Header-only GGUF inspection: metadata + tensor directory, never tensor data.

Safe to run while a local inference server is resident. Reading a multi-GB
GGUF whole (``open(...).read()``, ``torch.load``, loading every tensor) to
look at its metadata is what got the agent scope OOM-killed (systemd-oomd,
2026-12-09): the file is 15.5 GiB, the header is ~11 MiB.

    python3 tools/gguf_inspect.py <file.gguf> [--filter SUBSTR] [--tensors N]

Prints the KV-cache-relevant keys (block count, full-attention interval,
KV heads, head dimensions, context length) plus the full-attention layer
count and the per-token KV size for BF16/FP8/INT4, then a tensor summary.
Tensor bytes are never read; only the header (metadata + tensor infos) is
parsed, via tools/gguf_reader.GGUFFile.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402

KV_HINTS = ("architecture", "block_count", "context_length", "embedding_length",
            "head_count", "key_length", "value_length", "full_attention",
            "sliding_window", "recurrent", "compress_ratios", "rope")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("--filter", default="", help="only show metadata keys containing SUBSTR")
    ap.add_argument("--tensors", type=int, default=0, help="also list the first N tensors")
    args = ap.parse_args()

    g = GGUFFile(args.gguf)
    print(f"{args.gguf.name}: GGUF v{g.version}, {len(g.tensors)} tensors, "
          f"{len(g.metadata)} metadata keys, header {g.header_end} B "
          f"(data starts at {g.data_start} B)")

    arch = str(g.metadata.get("general.architecture", ""))
    for key in sorted(g.metadata):
        if args.filter:
            if args.filter not in key:
                continue
        elif not any(h in key for h in KV_HINTS):
            continue
        print(f"  {key} = {g.metadata[key]!r}")

    # KV-cache shape: full-attention layers only (the rest are recurrent/GDN).
    interval = g.metadata.get(f"{arch}.full_attention_interval")
    block_count = g.metadata.get(f"{arch}.block_count")
    n_kv = g.metadata.get(f"{arch}.attention.head_count_kv")
    klen = g.metadata.get(f"{arch}.attention.key_length")
    vlen = g.metadata.get(f"{arch}.attention.value_length")
    ctx = g.metadata.get(f"{arch}.context_length")
    if block_count and interval and n_kv and klen and vlen:
        full = len(range(interval - 1, block_count, interval))
        per_tok = {name: full * n_kv * (klen + vlen) * b
                   for name, b in (("bf16", 2), ("fp8/int8", 1), ("int4 packed", 0.5))}
        print(f"KV cache: {full} full-attention layers x {n_kv} KV heads x "
              f"(K {klen} + V {vlen}) dims")
        for name, bpt in per_tok.items():
            extra = f" = {bpt * ctx / 2**30:.2f} GiB at {ctx} tokens" if ctx else ""
            print(f"  {name}: {bpt:.0f} B/token{extra}")

    types = g.by_type()
    print("tensors by type: " + ", ".join(f"{n} x{c}" for n, c in types.items()))
    for t in g.tensors[: args.tensors]:
        print(f"  {t.name} {t.shape} {t.type_name} @{t.offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
