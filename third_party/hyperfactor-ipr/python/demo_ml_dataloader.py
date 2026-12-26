#!/usr/bin/env python3
"""demo_ml_dataloader.py — Demo A: 100-Trillion-Token Zero-RAM Weighted ML DataLoader (v2).

Uses batched C ABI (draw_batch, index_of_batch, shard_batch), built-in IPR refinement
with N5 XOR rollback, HWM1 mid-epoch pause/resume, and 128/128 1-bit tamper refusal.
Zero `assert` statements.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from softdeck import SoftDeck128, SoftWarp, SoftWarpBatchSampler


def main() -> int:
    caps = [
        5_000_000_000_000,   # Tier 0: Formal math / Lean 4 proofs
        10_000_000_000_000,  # Tier 1: Sovereign C11 / CUDA systems code
        15_000_000_000_000,  # Tier 2: Scientific papers & physics
        15_000_000_000_000,  # Tier 3: Textbooks & structured docs
        15_000_000_000_000,  # Tier 4: Multilingual high-quality prose
        15_000_000_000_000,  # Tier 5: General web filtered
        15_000_000_000_000,  # Tier 6: Synthetic RLVR rollouts
        10_000_000_000_000,  # Tier 7: Long-tail exploration reserve
    ]
    weights = [0.30, 0.25, 0.15, 0.10, 0.08, 0.06, 0.04, 0.02]

    t0 = time.perf_counter()
    warp = SoftWarp(caps, weights=weights, tail_floor_eps=0.05, max_epoch_stride=256)
    sampler = SoftWarpBatchSampler(warp, batch_size=256, start_u=0, max_batches=100)

    seen = set()
    bkt_counts = [0] * 8
    inv_errs = 0
    for batch_idx, batch in enumerate(sampler):
        u_backs, bkts = warp.index_of_batch(batch)
        base_u = batch_idx * 256
        for i, item in enumerate(batch):
            seen.add(item)
            bkt_counts[bkts[i]] += 1
            if u_backs[i] != base_u + i:
                inv_errs += 1

    # Pause mid-epoch into authenticated HWM1 v2 frame (Pass-H keyed ARX MAC32 + SipARX-64)
    ckpt = sampler.checkpoint_hwm1()
    tamper_rejected = 0
    for bit in range(128):
        corrupted = bytearray(ckpt)
        corrupted[bit >> 3] ^= (1 << (bit & 7))
        try:
            SoftWarp.from_hwm1(bytes(corrupted))
        except ValueError:
            tamper_rejected += 1

    # Exact bit-identical resume from HWM1 checkpoint
    warp_resumed, cur_resumed = SoftWarp.from_hwm1(ckpt)
    sampler_post = SoftWarpBatchSampler(warp_resumed, batch_size=256, start_u=cur_resumed, max_batches=100)
    for batch in sampler_post:
        seen.update(batch)

    # Built-in IPR step with N5 XOR commit/unwind
    ipr_commit = warp_resumed.ipr_step([0.95, 0.80, 0.50, 0.30, 0.20, 0.15, 0.10, 0.05])
    ipr_unwind = warp_resumed.ipr_step([0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10])

    # 10^34 zero-IPC 6-node sharding verification via batched C ABI
    d128 = SoftDeck128(10**17, 10**17)
    node_coords = set()
    for nid in range(6):
        node_coords.update(d128.shard_batch(nid, 6, 0, 256))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_drawn = 200 * 256
    dups = total_drawn - len(seen)
    shard_dups = (6 * 256) - len(node_coords)

    ok = (
        warp.total_w == 100_000_000_000_000
        and dups == 0
        and inv_errs == 0
        and shard_dups == 0
        and tamper_rejected == 128
        and cur_resumed == 100 * 256
        and bkt_counts[0] > bkt_counts[7] > 0
        and ipr_commit == 1
        and ipr_unwind == 0
    )
    print(json.dumps({
        "demo": "demo_a_100t_zero_ram_ml_dataloader_v2",
        "ok": ok,
        "dataset_tokens": warp.total_w,
        "drawn_items": total_drawn,
        "duplicates": dups,
        "inv_errs": inv_errs,
        "hwm1_checkpoint_bytes": len(ckpt),
        "hwm1_1bit_tamper_rejected": tamper_rejected,
        "resumed_cursor_u": cur_resumed,
        "ipr_commit_unwind": [ipr_commit, ipr_unwind],
        "tier0_vs_tier7_hits": [bkt_counts[0], bkt_counts[7]],
        "shard_10_34_6nodes_dups": shard_dups,
        "elapsed_ms": round(elapsed_ms, 2),
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
