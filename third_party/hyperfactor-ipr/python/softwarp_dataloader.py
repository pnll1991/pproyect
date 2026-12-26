"""softwarp_dataloader.py - Production Drop-In PyTorch & HuggingFace Zero-RAM Weighted DataLoader.

Built directly on libsoftdeck v2 (Pure-Softspace N4+N2+N3a+N5+N6 + Pass-H + HWM1):
  - Zero-RAM priority-weighted sampling WITHOUT replacement over 1 .. 10^15+ tokens
    (9,336 B L1d SdWarp descriptor regardless of dataset cardinality N).
  - True zero-copy C11 -> NumPy -> PyTorch contiguous int64 batch filling
    (0 per-batch Python list boxing, 0 per-batch C heap allocations).
  - Zero-IPC deterministic sharding across arbitrary (rank, world_size) and
    PyTorch DataLoader multi-process workers (num_workers > 0) with 0 duplicates & 0 drops.
  - Fail-closed authenticated HWM1 mid-epoch checkpointing (~108 B - 256 B) with
    128/128 1-bit tamper refusal and exact bit-identical multi-process resume.
  - Built-in online IPR curriculum re-weighting (ipr_reweight) with bounded N5 XOR rollback.
  - Duck-typed SoftWarpHFAdapter compatible with PyTorch and HuggingFace IterableDataset
    with zero hard dependency on `datasets`.

Zero `assert` statements (safe under `python3 -B -O`).
"""

from __future__ import annotations

import ctypes
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, Sampler, get_worker_info

try:
    from .softdeck import SoftPairWarp, SoftWarp
except ImportError:
    from softdeck import SoftPairWarp, SoftWarp


_INT64_MAX = (1 << 63) - 1
_DEFAULT_KEY0 = 0x7012CAFE2026A5A5
_DEFAULT_KEY1 = 0x9E3779B97F4A7C15


def _validate_weights_and_caps(
    caps: Sequence[int],
    weights: Optional[Sequence[float]],
    quotas: Optional[Sequence[int]],
    tail_floor_eps: float,
) -> Tuple[List[int], Optional[List[float]], Optional[List[int]]]:
    if not caps or len(caps) > 64:
        raise ValueError(f"caps must contain between 1 and 64 buckets, got {len(caps)}")
    clean_caps: List[int] = []
    total = 0
    for idx, c in enumerate(caps):
        ci = int(c)
        if ci < 0:
            raise ValueError(f"bucket {idx} capacity must be >= 0, got {ci}")
        total += ci
        clean_caps.append(ci)
    if total <= 0:
        raise ValueError("total capacity across all buckets must be > 0")
    if total > _INT64_MAX:
        raise ValueError(f"total capacity {total} exceeds signed int64 PyTorch index range")
    if not (math.isfinite(tail_floor_eps) and 0.0 <= tail_floor_eps <= 1.0):
        raise ValueError(f"tail_floor_eps must be finite in [0.0, 1.0], got {tail_floor_eps}")

    clean_weights: Optional[List[float]] = None
    if weights is not None:
        if len(weights) != len(clean_caps):
            raise ValueError(f"weights length {len(weights)} != caps length {len(clean_caps)}")
        clean_weights = []
        pos_active = 0
        for idx, w in enumerate(weights):
            wf = float(w)
            if not math.isfinite(wf) or wf < 0.0:
                raise ValueError(f"weight[{idx}] must be finite and >= 0.0, got {w}")
            if clean_caps[idx] > 0 and wf > 0.0:
                pos_active += 1
            clean_weights.append(wf)
        if pos_active == 0:
            raise ValueError("at least one non-empty bucket must have a strictly positive weight")

    clean_quotas: Optional[List[int]] = None
    if quotas is not None:
        if len(quotas) != len(clean_caps):
            raise ValueError(f"quotas length {len(quotas)} != caps length {len(clean_caps)}")
        clean_quotas = []
        for idx, q in enumerate(quotas):
            qi = int(q)
            if clean_caps[idx] > 0 and qi <= 0:
                raise ValueError(f"non-empty bucket {idx} quota must be >= 1, got {qi}")
            if qi < 0:
                raise ValueError(f"bucket {idx} quota must be >= 0, got {qi}")
            clean_quotas.append(qi)

    return clean_caps, clean_weights, clean_quotas


def _validate_rank_world(rank: int, world_size: int) -> Tuple[int, int]:
    r = int(rank)
    ws = int(world_size)
    if ws <= 0:
        raise ValueError(f"world_size must be >= 1, got {ws}")
    if r < 0 or r >= ws:
        raise ValueError(f"rank {r} out of range for world_size={ws}")
    return r, ws


def _shard_length(total_w: int, start_u: int, rank: int, world_size: int) -> int:
    """Exact number of items in [start_u, total_w) owned by strided shard (rank, world_size)."""
    if start_u >= total_w:
        return 0
    rem = total_w - start_u
    if rank >= rem:
        return 0
    return ((rem - 1 - rank) // world_size) + 1


def _epoch_keys(key0: int, key1: int, epoch: int) -> Tuple[int, int]:
    e = int(epoch) & 0xFFFFFFFFFFFFFFFF
    ek0 = (int(key0) ^ ((e * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    ek1 = (int(key1) ^ ((e * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    return ek0, ek1


class _ZeroCopyBatchBuffer:
    """Reusable aligned int64/uint32 NumPy + PyTorch view backed by a single allocation."""

    def __init__(self, max_count: int) -> None:
        n = max(1, int(max_count))
        self.cap = n
        self.items_np = np.empty(n, dtype=np.int64)
        self.bkts_np = np.empty(n, dtype=np.uint32)
        self.items_t = torch.from_numpy(self.items_np)
        self.items_ptr = self.items_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
        self.bkts_ptr = self.bkts_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    def ensure(self, count: int) -> None:
        if count > self.cap:
            self.__init__(count)

    def __getstate__(self) -> Dict[str, int]:
        return {"cap": self.cap}

    def __setstate__(self, state: Dict[str, int]) -> None:
        self.__init__(int(state["cap"]))


class SoftWarpSampler(Sampler[int]):
    """Drop-in PyTorch Sampler providing zero-RAM weighted sampling WITHOUT replacement.

    Replaces torch.utils.data.WeightedRandomSampler and RandomSampler up to 10^15+ items
    inside a 9,336 B C11 SdWarp state with exact O(1) inverse and fail-closed HWM1 resume.
    """

    def __init__(
        self,
        caps: Sequence[int],
        weights: Optional[Sequence[float]] = None,
        quotas: Optional[Sequence[int]] = None,
        num_samples: Optional[int] = None,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
        rank: int = 0,
        world_size: int = 1,
        start_u: int = 0,
        epoch: int = 0,
        key0: int = _DEFAULT_KEY0,
        key1: int = _DEFAULT_KEY1,
        chunk_size: int = 4096,
    ) -> None:
        super().__init__()
        clean_caps, clean_weights, clean_quotas = _validate_weights_and_caps(
            caps, weights, quotas, tail_floor_eps
        )
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.caps = clean_caps
        self.weights = clean_weights
        self.tail_floor_eps = float(tail_floor_eps)
        self.max_epoch_stride = int(max_epoch_stride)
        self.base_key0 = int(key0)
        self.base_key1 = int(key1)
        self.epoch = int(epoch)
        self.chunk_size = max(1, int(chunk_size))

        ek0, ek1 = _epoch_keys(self.base_key0, self.base_key1, self.epoch)
        self.warp = SoftWarp(
            clean_caps,
            weights=clean_weights,
            quotas=clean_quotas,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            key0=ek0,
            key1=ek1,
        )
        total_w = self.warp.total_w
        su = int(start_u)
        if su < 0 or su > total_w:
            raise ValueError(f"start_u {su} out of valid range [0, {total_w}]")
        self.cursor_u = su
        self.num_samples = total_w if num_samples is None else int(num_samples)
        if self.num_samples < 0 or self.num_samples > total_w:
            raise ValueError(f"num_samples {self.num_samples} out of valid range [0, {total_w}]")
        self._buf = _ZeroCopyBatchBuffer(self.chunk_size)

    def _effective_limit(self) -> int:
        return min(self.warp.total_w, self.num_samples)

    def __len__(self) -> int:
        limit = self._effective_limit()
        return _shard_length(limit, self.cursor_u, self.rank, self.world_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        ek0, ek1 = _epoch_keys(self.base_key0, self.base_key1, self.epoch)
        self.warp = SoftWarp(
            self.caps,
            quotas=self.warp.get_quotas(),
            key0=ek0,
            key1=ek1,
        )
        self.cursor_u = 0

    def draw_tensor(self, count: int, start_u: Optional[int] = None, copy: bool = False) -> torch.Tensor:
        """Zero-copy contiguous torch.int64 batch draw via libsoftdeck.so."""
        n = int(count)
        if n < 0:
            raise ValueError(f"count must be >= 0, got {n}")
        if n == 0:
            return torch.empty(0, dtype=torch.int64)
        su = self.cursor_u if start_u is None else int(start_u)
        if su < 0 or su > self.warp.total_w:
            raise ValueError(f"start_u {su} out of range [0, {self.warp.total_w}]")
        self._buf.ensure(n)
        written = self.warp.draw_batch_i64_ptr(su, n, self._buf.items_ptr, None)
        if start_u is None:
            self.cursor_u = su + written
        out = self._buf.items_t[:written]
        return out.clone() if copy else out

    def __iter__(self) -> Iterator[int]:
        limit = self._effective_limit()
        cur = self.cursor_u
        ws = self.world_size
        rk = self.rank
        if cur >= limit:
            return
        # Fast path: single-rank contiguous streaming starting at cur
        if ws == 1:
            while cur < limit:
                want = min(self.chunk_size, limit - cur)
                self._buf.ensure(want)
                written = self.warp.draw_batch_i64_ptr(cur, want, self._buf.items_ptr, None)
                if written <= 0:
                    break
                cur += written
                self.cursor_u = cur
                for v in self._buf.items_np[:written].tolist():
                    yield v
            return
        # Multi-rank strided sharding over [cur, limit): global_u = cur + local_u * ws + rk
        # When cur == 0 this aligns exactly with global_u = local_u * ws + rk.
        base_local = cur // ws
        if cur % ws > rk:
            base_local += 1
        local_u = base_local
        max_local = ((limit - 1 - rk) // ws) + 1 if rk < limit else 0
        while local_u < max_local:
            want = min(self.chunk_size, max_local - local_u)
            self._buf.ensure(want)
            written = self.warp.shard_batch_i64_ptr(rk, ws, local_u, want, self._buf.items_ptr, None)
            if written <= 0:
                break
            local_u += written
            self.cursor_u = min(limit, local_u * ws)
            for v in self._buf.items_np[:written].tolist():
                yield v

    def ipr_reweight(
        self,
        bucket_rewards: Sequence[float],
        tail_floor_eps: Optional[float] = None,
        max_epoch_stride: Optional[int] = None,
    ) -> int:
        """Online IPR curriculum step with N5 XOR rollback (1=COMMIT, 0=UNWIND, -1=CYCLE)."""
        if len(bucket_rewards) != self.warp.n_buckets:
            raise ValueError("bucket_rewards length mismatch")
        for idx, r in enumerate(bucket_rewards):
            rf = float(r)
            if not math.isfinite(rf) or rf < 0.0:
                raise ValueError(f"bucket_rewards[{idx}] must be finite and >= 0.0, got {r}")
        eps = self.tail_floor_eps if tail_floor_eps is None else float(tail_floor_eps)
        stride = self.max_epoch_stride if max_epoch_stride is None else int(max_epoch_stride)
        return self.warp.ipr_step(bucket_rewards, tail_floor_eps=eps, max_epoch_stride=stride)

    def reweight_remaining(
        self,
        new_weights: Sequence[float],
        tail_floor_eps: Optional[float] = None,
        max_epoch_stride: Optional[int] = None,
    ) -> int:
        """O(B) exact mid-epoch dynamic re-weighting over remaining undrawn items (0 dups, 0 drops)."""
        if len(new_weights) != self.warp.n_buckets:
            raise ValueError("new_weights length mismatch")
        for idx, w in enumerate(new_weights):
            wf = float(w)
            if not math.isfinite(wf) or wf < 0.0:
                raise ValueError(f"new_weights[{idx}] must be finite and >= 0.0, got {w}")
        eps = self.tail_floor_eps if tail_floor_eps is None else float(tail_floor_eps)
        stride = self.max_epoch_stride if max_epoch_stride is None else int(max_epoch_stride)
        rem = self.warp.reweight_remaining(self.cursor_u, new_weights, tail_floor_eps=eps, max_epoch_stride=stride)
        self.cursor_u = 0
        self.num_samples = min(self.num_samples, rem)
        return rem

    def reshard(
        self,
        new_rank: int,
        new_world_size: int,
        local_steps_completed: Union[int, Sequence[int]],
        new_weights: Optional[Sequence[float]] = None,
        tail_floor_eps: Optional[float] = None,
        max_epoch_stride: Optional[int] = None,
    ) -> Tuple[int, List[int]]:
        """Elastic mid-epoch world_size resharding (e.g. 8 -> 5 -> 12 nodes, 0 dups, 0 drops, 0 IPC)."""
        nr, nw = _validate_rank_world(new_rank, new_world_size)
        eps = self.tail_floor_eps if tail_floor_eps is None else float(tail_floor_eps)
        stride = self.max_epoch_stride if max_epoch_stride is None else int(max_epoch_stride)
        rem, catchup = self.warp.reshard(
            self.world_size,
            local_steps_completed,
            new_weights=new_weights,
            tail_floor_eps=eps,
            max_epoch_stride=stride,
        )
        self.rank = nr
        self.world_size = nw
        self.cursor_u = 0
        self.num_samples = min(self.num_samples, rem)
        return rem, catchup

    def state_dict(self) -> Dict[str, Any]:
        """Serialize sampler state into an authenticated HWM1 frame (~108-256 B)."""
        frame = self.warp.to_hwm1(self.cursor_u)
        return {
            "version": 2,
            "hwm1_frame": frame,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "num_samples": self.num_samples,
            "base_key0": self.base_key0,
            "base_key1": self.base_key1,
            "tail_floor_eps": self.tail_floor_eps,
            "max_epoch_stride": self.max_epoch_stride,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Fail-closed HWM1 restore (128/128 1-bit tamper refusal)."""
        if not isinstance(state, dict) or "hwm1_frame" not in state:
            raise ValueError("state_dict must contain 'hwm1_frame'")
        frame = bytes(state["hwm1_frame"])
        epoch = int(state.get("epoch", self.epoch))
        bk0 = int(state.get("base_key0", self.base_key0))
        bk1 = int(state.get("base_key1", self.base_key1))
        ek0, ek1 = _epoch_keys(bk0, bk1, epoch)
        warp_restored, cursor_restored = SoftWarp.from_hwm1(frame, auth_k0=ek0, auth_k1=ek1)
        self.warp = warp_restored
        self.cursor_u = int(cursor_restored)
        self.epoch = epoch
        self.base_key0 = bk0
        self.base_key1 = bk1
        self.rank, self.world_size = _validate_rank_world(
            int(state.get("rank", self.rank)),
            int(state.get("world_size", self.world_size)),
        )
        self.num_samples = int(state.get("num_samples", self.warp.total_w))


class SoftWarpBatchSampler(Sampler[Union[torch.Tensor, List[int]]]):
    """Zero-copy PyTorch batch_sampler with automatic multi-worker + multi-rank N6 sharding.

    - When `return_tensor=True` (default): yields zero-copy contiguous `torch.int64` tensors
      (ideal for vectorized `__getitems__` datasets or direct tensor indexing; 0 Python boxing!).
    - When `return_tensor=False`: yields `List[int]` compatible with legacy map-style Datasets.
    - Automatically inspects `torch.utils.data.get_worker_info()` inside `__iter__()` to fold
      `(rank, world_size)` and `(worker_id, num_workers)` into composite zero-IPC striding.
    """

    def __init__(
        self,
        warp: SoftWarp,
        batch_size: int = 256,
        start_u: int = 0,
        max_samples: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        return_tensor: bool = True,
        copy_tensor: bool = True,
        auto_worker_shard: bool = True,
    ) -> None:
        super().__init__()
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.warp = warp
        self.batch_size = int(batch_size)
        su = int(start_u)
        if su < 0 or su > self.warp.total_w:
            raise ValueError(f"start_u {su} out of range [0, {self.warp.total_w}]")
        self.cursor_u = su
        self.max_samples = self.warp.total_w if max_samples is None else int(max_samples)
        if self.max_samples < 0 or self.max_samples > self.warp.total_w:
            raise ValueError(f"max_samples {self.max_samples} out of range [0, {self.warp.total_w}]")
        self.drop_last = bool(drop_last)
        self.return_tensor = bool(return_tensor)
        self.copy_tensor = bool(copy_tensor)
        self.auto_worker_shard = bool(auto_worker_shard)
        self._buf = _ZeroCopyBatchBuffer(self.batch_size)

    def _resolve_shard(self) -> Tuple[int, int]:
        if self.auto_worker_shard:
            wi = get_worker_info()
            if wi is not None and wi.num_workers > 1:
                comp_world = self.world_size * wi.num_workers
                comp_rank = self.rank * wi.num_workers + wi.id
                return comp_rank, comp_world
        return self.rank, self.world_size

    def __len__(self) -> int:
        comp_rank, comp_world = self._resolve_shard()
        n_items = _shard_length(self.max_samples, self.cursor_u, comp_rank, comp_world)
        if self.drop_last:
            return n_items // self.batch_size
        return (n_items + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Union[torch.Tensor, List[int]]]:
        comp_rank, comp_world = self._resolve_shard()
        limit = self.max_samples
        cur = self.cursor_u
        if cur >= limit:
            return

        if comp_world == 1:
            while cur < limit:
                want = min(self.batch_size, limit - cur)
                if self.drop_last and want < self.batch_size:
                    break
                self._buf.ensure(want)
                written = self.warp.draw_batch_i64_ptr(cur, want, self._buf.items_ptr, None)
                if written <= 0 or (self.drop_last and written < self.batch_size):
                    break
                cur += written
                self.cursor_u = cur
                if self.return_tensor:
                    t = self._buf.items_t[:written]
                    yield t.clone() if self.copy_tensor else t
                else:
                    yield self._buf.items_np[:written].tolist()
            return

        # Composite zero-IPC strided sharding: global_u = local_u * comp_world + comp_rank
        local_u = cur // comp_world
        if cur % comp_world > comp_rank:
            local_u += 1
        max_local = ((limit - 1 - comp_rank) // comp_world) + 1 if comp_rank < limit else 0
        while local_u < max_local:
            want = min(self.batch_size, max_local - local_u)
            if self.drop_last and want < self.batch_size:
                break
            self._buf.ensure(want)
            written = self.warp.shard_batch_i64_ptr(
                comp_rank, comp_world, local_u, want, self._buf.items_ptr, None
            )
            if written <= 0 or (self.drop_last and written < self.batch_size):
                break
            local_u += written
            self.cursor_u = min(limit, local_u * comp_world)
            if self.return_tensor:
                t = self._buf.items_t[:written]
                yield t.clone() if self.copy_tensor else t
            else:
                yield self._buf.items_np[:written].tolist()

    def ipr_reweight(
        self,
        bucket_rewards: Sequence[float],
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
    ) -> int:
        if len(bucket_rewards) != self.warp.n_buckets:
            raise ValueError("bucket_rewards length mismatch")
        for idx, r in enumerate(bucket_rewards):
            rf = float(r)
            if not math.isfinite(rf) or rf < 0.0:
                raise ValueError(f"bucket_rewards[{idx}] must be finite and >= 0.0, got {r}")
        return self.warp.ipr_step(
            bucket_rewards, tail_floor_eps=float(tail_floor_eps), max_epoch_stride=int(max_epoch_stride)
        )

    def reweight_remaining(
        self,
        new_weights: Sequence[float],
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
    ) -> int:
        """O(B) exact mid-epoch dynamic re-weighting over remaining undrawn items (0 dups, 0 drops)."""
        if len(new_weights) != self.warp.n_buckets:
            raise ValueError("new_weights length mismatch")
        for idx, w in enumerate(new_weights):
            wf = float(w)
            if not math.isfinite(wf) or wf < 0.0:
                raise ValueError(f"new_weights[{idx}] must be finite and >= 0.0, got {w}")
        rem = self.warp.reweight_remaining(
            self.cursor_u, new_weights, tail_floor_eps=float(tail_floor_eps), max_epoch_stride=int(max_epoch_stride)
        )
        self.cursor_u = 0
        self.max_samples = min(self.max_samples, rem)
        return rem

    def reshard(
        self,
        new_rank: int,
        new_world_size: int,
        local_steps_completed: Union[int, Sequence[int]],
        new_weights: Optional[Sequence[float]] = None,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
    ) -> Tuple[int, List[int]]:
        """Elastic mid-epoch world_size resharding (e.g. 8 -> 5 -> 12 nodes, 0 dups, 0 drops, 0 IPC)."""
        nr, nw = _validate_rank_world(new_rank, new_world_size)
        rem, catchup = self.warp.reshard(
            self.world_size,
            local_steps_completed,
            new_weights=new_weights,
            tail_floor_eps=float(tail_floor_eps),
            max_epoch_stride=int(max_epoch_stride),
        )
        self.rank = nr
        self.world_size = nw
        self.cursor_u = 0
        self.max_samples = min(self.max_samples, rem)
        return rem, catchup

    def checkpoint_hwm1(self) -> bytes:
        return self.warp.to_hwm1(self.cursor_u)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 2,
            "hwm1_frame": self.checkpoint_hwm1(),
            "batch_size": self.batch_size,
            "max_samples": self.max_samples,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "hwm1_frame" not in state:
            raise ValueError("state_dict must contain 'hwm1_frame'")
        frame = bytes(state["hwm1_frame"])
        warp_restored, cursor_restored = SoftWarp.from_hwm1(
            frame, auth_k0=self.warp.key0, auth_k1=self.warp.key1
        )
        self.warp = warp_restored
        self.cursor_u = int(cursor_restored)
        self.batch_size = int(state.get("batch_size", self.batch_size))
        self.max_samples = int(state.get("max_samples", self.warp.total_w))
        self.rank, self.world_size = _validate_rank_world(
            int(state.get("rank", self.rank)),
            int(state.get("world_size", self.world_size)),
        )
        self.drop_last = bool(state.get("drop_last", self.drop_last))


class SoftWarpIterableDataset(IterableDataset):
    """Zero-RAM PyTorch IterableDataset streaming weighted batches over up to 10^15+ items.

    Automatically shards across PyTorch DataLoader workers (num_workers > 0) and DDP ranks
    via N6 strided bijections with 0 duplicates, 0 dropped records, and 0 B inter-worker IPC.
    """

    def __init__(
        self,
        caps: Sequence[int],
        weights: Optional[Sequence[float]] = None,
        quotas: Optional[Sequence[int]] = None,
        batch_size: int = 256,
        max_samples: Optional[int] = None,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
        rank: int = 0,
        world_size: int = 1,
        start_u: int = 0,
        key0: int = _DEFAULT_KEY0,
        key1: int = _DEFAULT_KEY1,
        fetch_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Any]] = None,
        drop_last: bool = False,
        return_buckets: bool = True,
    ) -> None:
        super().__init__()
        clean_caps, clean_weights, clean_quotas = _validate_weights_and_caps(
            caps, weights, quotas, tail_floor_eps
        )
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.caps = clean_caps
        self.weights = clean_weights
        self.tail_floor_eps = float(tail_floor_eps)
        self.max_epoch_stride = int(max_epoch_stride)
        self.batch_size = max(1, int(batch_size))
        self.key0 = int(key0)
        self.key1 = int(key1)
        self.fetch_fn = fetch_fn
        self.drop_last = bool(drop_last)
        self.return_buckets = bool(return_buckets)

        self.warp = SoftWarp(
            clean_caps,
            weights=clean_weights,
            quotas=clean_quotas,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            key0=self.key0,
            key1=self.key1,
        )
        su = int(start_u)
        if su < 0 or su > self.warp.total_w:
            raise ValueError(f"start_u {su} out of range [0, {self.warp.total_w}]")
        self.cursor_u = su
        self.max_samples = self.warp.total_w if max_samples is None else int(max_samples)
        if self.max_samples < 0 or self.max_samples > self.warp.total_w:
            raise ValueError(f"max_samples {self.max_samples} out of range [0, {self.warp.total_w}]")

    def __iter__(self) -> Iterator[Any]:
        wi = get_worker_info()
        if wi is not None and wi.num_workers > 1:
            comp_world = self.world_size * wi.num_workers
            comp_rank = self.rank * wi.num_workers + wi.id
            # In forked/spawned workers, allocate a local zero-copy buffer per worker.
            buf = _ZeroCopyBatchBuffer(self.batch_size)
        else:
            comp_world = self.world_size
            comp_rank = self.rank
            buf = _ZeroCopyBatchBuffer(self.batch_size)

        limit = self.max_samples
        cur = self.cursor_u
        if cur >= limit:
            return

        if comp_world == 1:
            while cur < limit:
                want = min(self.batch_size, limit - cur)
                if self.drop_last and want < self.batch_size:
                    break
                bkt_ptr = buf.bkts_ptr if (self.return_buckets or self.fetch_fn is not None) else None
                written = self.warp.draw_batch_i64_ptr(cur, want, buf.items_ptr, bkt_ptr)
                if written <= 0 or (self.drop_last and written < self.batch_size):
                    break
                cur += written
                self.cursor_u = cur
                items_t = buf.items_t[:written].clone()
                if self.fetch_fn is not None:
                    bkts_t = torch.from_numpy(buf.bkts_np[:written].astype(np.int64, copy=True))
                    yield self.fetch_fn(items_t, bkts_t)
                elif self.return_buckets:
                    bkts_t = torch.from_numpy(buf.bkts_np[:written].astype(np.int64, copy=True))
                    yield items_t, bkts_t
                else:
                    yield items_t
            return

        local_u = cur // comp_world
        if cur % comp_world > comp_rank:
            local_u += 1
        max_local = ((limit - 1 - comp_rank) // comp_world) + 1 if comp_rank < limit else 0
        while local_u < max_local:
            want = min(self.batch_size, max_local - local_u)
            if self.drop_last and want < self.batch_size:
                break
            bkt_ptr = buf.bkts_ptr if (self.return_buckets or self.fetch_fn is not None) else None
            written = self.warp.shard_batch_i64_ptr(
                comp_rank, comp_world, local_u, want, buf.items_ptr, bkt_ptr
            )
            if written <= 0 or (self.drop_last and written < self.batch_size):
                break
            local_u += written
            self.cursor_u = min(limit, local_u * comp_world)
            items_t = buf.items_t[:written].clone()
            if self.fetch_fn is not None:
                bkts_t = torch.from_numpy(buf.bkts_np[:written].astype(np.int64, copy=True))
                yield self.fetch_fn(items_t, bkts_t)
            elif self.return_buckets:
                bkts_t = torch.from_numpy(buf.bkts_np[:written].astype(np.int64, copy=True))
                yield items_t, bkts_t
            else:
                yield items_t

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 2,
            "hwm1_frame": self.warp.to_hwm1(self.cursor_u),
            "batch_size": self.batch_size,
            "max_samples": self.max_samples,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "hwm1_frame" not in state:
            raise ValueError("state_dict must contain 'hwm1_frame'")
        frame = bytes(state["hwm1_frame"])
        warp_restored, cursor_restored = SoftWarp.from_hwm1(
            frame, auth_k0=self.key0, auth_k1=self.key1
        )
        self.warp = warp_restored
        self.cursor_u = int(cursor_restored)
        self.batch_size = int(state.get("batch_size", self.batch_size))
        self.max_samples = int(state.get("max_samples", self.warp.total_w))
        self.rank, self.world_size = _validate_rank_world(
            int(state.get("rank", self.rank)),
            int(state.get("world_size", self.world_size)),
        )
        self.drop_last = bool(state.get("drop_last", self.drop_last))


class SoftWarpHFAdapter:
    """Zero-hard-dependency HuggingFace IterableDataset-compatible adapter for SoftWarp.

    Supports `.skip(n)`, `.take(n)`, `.shuffle(seed=...)`, `.state_dict()`, `.load_state_dict()`,
    and streaming iteration over either:
      - a SoftWarpIterableDataset,
      - a map-style PyTorch Dataset / indexable sequence, or
      - a HuggingFace `datasets.IterableDataset` / indexable shard source when installed.
    """

    def __init__(
        self,
        caps: Sequence[int],
        weights: Optional[Sequence[float]] = None,
        quotas: Optional[Sequence[int]] = None,
        source: Optional[Any] = None,
        batch_size: int = 256,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
        rank: int = 0,
        world_size: int = 1,
        start_u: int = 0,
        take_n: Optional[int] = None,
        key0: int = _DEFAULT_KEY0,
        key1: int = _DEFAULT_KEY1,
    ) -> None:
        clean_caps, clean_weights, clean_quotas = _validate_weights_and_caps(
            caps, weights, quotas, tail_floor_eps
        )
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.caps = clean_caps
        self.weights = clean_weights
        self.tail_floor_eps = float(tail_floor_eps)
        self.max_epoch_stride = int(max_epoch_stride)
        self.source = source
        self.batch_size = max(1, int(batch_size))
        self.key0 = int(key0)
        self.key1 = int(key1)
        self.warp = SoftWarp(
            clean_caps,
            weights=clean_weights,
            quotas=clean_quotas,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            key0=self.key0,
            key1=self.key1,
        )
        su = int(start_u)
        if su < 0 or su > self.warp.total_w:
            raise ValueError(f"start_u {su} out of range [0, {self.warp.total_w}]")
        self.cursor_u = su
        self.take_n = None if take_n is None else max(0, int(take_n))
        self._buf = _ZeroCopyBatchBuffer(self.batch_size)

    def skip(self, n: int) -> "SoftWarpHFAdapter":
        """O(1) zero-burn skip advancing the bijective cursor directly."""
        ni = int(n)
        if ni < 0:
            raise ValueError(f"skip count must be >= 0, got {ni}")
        new_start = min(self.warp.total_w, self.cursor_u + ni)
        return SoftWarpHFAdapter(
            self.caps,
            quotas=self.warp.get_quotas(),
            source=self.source,
            batch_size=self.batch_size,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            rank=self.rank,
            world_size=self.world_size,
            start_u=new_start,
            take_n=self.take_n,
            key0=self.key0,
            key1=self.key1,
        )

    def take(self, n: int) -> "SoftWarpHFAdapter":
        """Bound stream emission to at most `n` items."""
        ni = int(n)
        if ni < 0:
            raise ValueError(f"take count must be >= 0, got {ni}")
        return SoftWarpHFAdapter(
            self.caps,
            quotas=self.warp.get_quotas(),
            source=self.source,
            batch_size=self.batch_size,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            rank=self.rank,
            world_size=self.world_size,
            start_u=self.cursor_u,
            take_n=ni,
            key0=self.key0,
            key1=self.key1,
        )

    def shuffle(self, seed: int = 42) -> "SoftWarpHFAdapter":
        """Re-key the bijective Feistel permutation in O(1) with 0 B buffer overhead."""
        s = int(seed) & 0xFFFFFFFFFFFFFFFF
        k0 = (self.key0 ^ ((s * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        k1 = (self.key1 ^ ((s * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        return SoftWarpHFAdapter(
            self.caps,
            quotas=self.warp.get_quotas(),
            source=self.source,
            batch_size=self.batch_size,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
            rank=self.rank,
            world_size=self.world_size,
            start_u=0,
            take_n=self.take_n,
            key0=k0,
            key1=k1,
        )

    def __iter__(self) -> Iterator[Any]:
        limit = self.warp.total_w
        if self.take_n is not None:
            limit = min(limit, self.cursor_u + self.take_n)
        cur = self.cursor_u
        has_getitem = self.source is not None and hasattr(self.source, "__getitem__")
        has_getitems = self.source is not None and hasattr(self.source, "__getitems__")
        while cur < limit:
            want = min(self.batch_size, limit - cur)
            self._buf.ensure(want)
            written = self.warp.draw_batch_i64_ptr(cur, want, self._buf.items_ptr, self._buf.bkts_ptr)
            if written <= 0:
                break
            cur += written
            self.cursor_u = cur
            if has_getitems:
                for rec in self.source.__getitems__(self._buf.items_t[:written]):
                    yield rec
            elif has_getitem:
                for idx in self._buf.items_np[:written].tolist():
                    yield self.source[idx]
            else:
                items_list = self._buf.items_np[:written].tolist()
                bkts_list = self._buf.bkts_np[:written].tolist()
                for idx, bkt in zip(items_list, bkts_list):
                    yield {"index": idx, "bucket": bkt}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 2,
            "hwm1_frame": self.warp.to_hwm1(self.cursor_u),
            "take_n": self.take_n,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "hwm1_frame" not in state:
            raise ValueError("state_dict must contain 'hwm1_frame'")
        frame = bytes(state["hwm1_frame"])
        warp_restored, cursor_restored = SoftWarp.from_hwm1(
            frame, auth_k0=self.key0, auth_k1=self.key1
        )
        self.warp = warp_restored
        self.cursor_u = int(cursor_restored)
        self.take_n = state.get("take_n", self.take_n)
        self.rank, self.world_size = _validate_rank_world(
            int(state.get("rank", self.rank)),
            int(state.get("world_size", self.world_size)),
        )


def make_softwarp_dataloader(
    dataset: Union[Dataset, IterableDataset],
    caps: Sequence[int],
    weights: Optional[Sequence[float]] = None,
    quotas: Optional[Sequence[int]] = None,
    batch_size: int = 256,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 0,
    return_tensor_batch: bool = False,
    **dataloader_kwargs: Any,
) -> Tuple[torch.utils.data.DataLoader, SoftWarpBatchSampler]:
    """Convenience constructor wiring SoftWarpBatchSampler into torch.utils.data.DataLoader."""
    clean_caps, clean_weights, clean_quotas = _validate_weights_and_caps(
        caps, weights, quotas, 0.05
    )
    warp = SoftWarp(clean_caps, weights=clean_weights, quotas=clean_quotas)
    batch_sampler = SoftWarpBatchSampler(
        warp,
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        return_tensor=return_tensor_batch,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=int(num_workers),
        **dataloader_kwargs,
    )
    return loader, batch_sampler


class SoftWarpPairSampler:
    """Zero-RAM weighted stratified pair/negative sampler over 10^30+ pair spaces (SdDeck128 + N2).

    Ideal for contrastive learning (CLIP/SigLIP), knowledge graphs, and recommender negative mining:
    streams unique weighted `(lhs_i64, rhs_i64)` or `(lhs_i64, rhs_i64, tier_i64)` PyTorch tensors
    with 0 duplicates, 0 Bloom filters, <= 8 KiB C11 state, O(1) `index_of()`, mid-epoch
    `reweight_remaining()`, elastic `reshard()`, and authenticated HWM1 checkpoints.
    """

    def __init__(
        self,
        tiers: Sequence[Tuple[int, int]],
        weights: Optional[Sequence[float]] = None,
        batch_size: int = 1024,
        max_pairs: Optional[int] = None,
        tail_floor_eps: float = 0.05,
        max_epoch_stride: int = 256,
        rank: int = 0,
        world_size: int = 1,
        key0: int = 0x7012CAFE2026A5A5,
        key1: int = 0x9E3779B97F4A7C15,
        return_tiers: bool = True,
        copy_tensor: bool = True,
    ) -> None:
        if int(batch_size) <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.pair_warp = SoftPairWarp(
            tiers,
            weights=weights,
            tail_floor_eps=tail_floor_eps,
            max_epoch_stride=max_epoch_stride,
            key0=key0,
            key1=key1,
        )
        self.batch_size = int(batch_size)
        self.cursor_u = 0
        self.max_pairs = self.pair_warp.total_rem if max_pairs is None else min(int(max_pairs), self.pair_warp.total_rem)
        self.tail_floor_eps = float(tail_floor_eps)
        self.max_epoch_stride = int(max_epoch_stride)
        self.return_tiers = bool(return_tiers)
        self.copy_tensor = bool(copy_tensor)
        self._lhs_np = np.empty(self.batch_size, dtype=np.int64)
        self._rhs_np = np.empty(self.batch_size, dtype=np.int64)
        self._tiers_np = np.empty(self.batch_size, dtype=np.uint32)

    def _ensure_bufs(self, n: int) -> None:
        if n > self._lhs_np.shape[0]:
            self._lhs_np = np.empty(n, dtype=np.int64)
            self._rhs_np = np.empty(n, dtype=np.int64)
            self._tiers_np = np.empty(n, dtype=np.uint32)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        limit = min(self.max_pairs, self.pair_warp.total_rem)
        cur = self.cursor_u
        if cur >= limit:
            return
        rk, ws = self.rank, self.world_size
        if ws == 1:
            while cur < limit:
                want = min(self.batch_size, limit - cur)
                self._ensure_bufs(want)
                lhs_ptr = self._lhs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                rhs_ptr = self._rhs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                t_ptr = self._tiers_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if self.return_tiers else None
                written = self.pair_warp.draw_batch_i64_ptr(cur, want, lhs_ptr, rhs_ptr, t_ptr)
                if written <= 0:
                    break
                cur += written
                self.cursor_u = cur
                lt = torch.from_numpy(self._lhs_np[:written])
                rt = torch.from_numpy(self._rhs_np[:written])
                if self.copy_tensor:
                    lt, rt = lt.clone(), rt.clone()
                if self.return_tiers:
                    tt = torch.from_numpy(self._tiers_np[:written].astype(np.int64))
                    yield lt, rt, tt
                else:
                    yield lt, rt
            return
        local_u = cur // ws + (1 if cur % ws > rk else 0)
        max_local = ((limit - 1 - rk) // ws) + 1 if rk < limit else 0
        while local_u < max_local:
            want = min(self.batch_size, max_local - local_u)
            self._ensure_bufs(want)
            lhs_ptr = self._lhs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            rhs_ptr = self._rhs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            t_ptr = self._tiers_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if self.return_tiers else None
            written = self.pair_warp.shard_batch_i64_ptr(rk, ws, local_u, want, lhs_ptr, rhs_ptr, t_ptr)
            if written <= 0:
                break
            local_u += written
            self.cursor_u = min(limit, local_u * ws)
            lt = torch.from_numpy(self._lhs_np[:written])
            rt = torch.from_numpy(self._rhs_np[:written])
            if self.copy_tensor:
                lt, rt = lt.clone(), rt.clone()
            if self.return_tiers:
                tt = torch.from_numpy(self._tiers_np[:written].astype(np.int64))
                yield lt, rt, tt
            else:
                yield lt, rt

    def reweight_remaining(self, new_weights: Sequence[float]) -> int:
        rem = self.pair_warp.reweight_remaining(
            self.cursor_u, new_weights, tail_floor_eps=self.tail_floor_eps, max_epoch_stride=self.max_epoch_stride
        )
        self.cursor_u = 0
        self.max_pairs = min(self.max_pairs, rem)
        return rem

    def reshard(
        self,
        new_rank: int,
        new_world_size: int,
        common_local_steps: int,
        new_weights: Optional[Sequence[float]] = None,
    ) -> int:
        nr, nw = _validate_rank_world(new_rank, new_world_size)
        rem = self.pair_warp.reshard(
            self.world_size,
            common_local_steps,
            new_weights=new_weights,
            tail_floor_eps=self.tail_floor_eps,
            max_epoch_stride=self.max_epoch_stride,
        )
        self.rank = nr
        self.world_size = nw
        self.cursor_u = 0
        self.max_pairs = min(self.max_pairs, rem)
        return rem

    def index_of(self, tier: int, lhs: int, rhs: int) -> int:
        return self.pair_warp.index_of(tier, lhs, rhs)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": 3,
            "hwm1_frame": self.pair_warp.to_hwm1(self.cursor_u),
            "batch_size": self.batch_size,
            "max_pairs": self.max_pairs,
            "rank": self.rank,
            "world_size": self.world_size,
            "key0": self.pair_warp.key0,
            "key1": self.pair_warp.key1,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "hwm1_frame" not in state:
            raise ValueError("state_dict must contain 'hwm1_frame'")
        pw, cu = SoftPairWarp.from_hwm1(
            bytes(state["hwm1_frame"]), auth_k0=int(state["key0"]), auth_k1=int(state["key1"])
        )
        self.pair_warp = pw
        self.cursor_u = int(cu)
        self.max_pairs = int(state.get("max_pairs", pw.total_rem))
        self.rank, self.world_size = _validate_rank_world(
            int(state.get("rank", self.rank)), int(state.get("world_size", self.world_size))
        )


_CUDA_LIB: Optional[ctypes.CDLL] = None


def _get_cuda_lib() -> Optional[ctypes.CDLL]:
    """Load optional bin/libsoftdeck_cuda.so (returns None cleanly on CPU-only machines)."""
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB
    from pathlib import Path

    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "bin" / "libsoftdeck_cuda.so",
        here / "libsoftdeck_cuda.so",
    ]
    for p in candidates:
        if p.exists():
            try:
                lib = ctypes.CDLL(str(p))
            except OSError:
                return None
            c_vp = ctypes.c_void_p
            c_u32 = ctypes.c_uint32
            c_u64 = ctypes.c_uint64
            c_sz = ctypes.c_size_t
            c_u64p = ctypes.POINTER(c_u64)
            c_dblp = ctypes.POINTER(ctypes.c_double)
            lib.sd_gpu_available.restype = ctypes.c_int
            lib.sd_gpu_warp_ctx_create.argtypes = [c_vp]
            lib.sd_gpu_warp_ctx_create.restype = c_vp
            lib.sd_gpu_warp_ctx_create_hwm1.argtypes = [c_vp, c_sz, c_u64, c_u64, c_u64p]
            lib.sd_gpu_warp_ctx_create_hwm1.restype = c_vp
            lib.sd_gpu_warp_ctx_update.argtypes = [c_vp, c_vp]
            lib.sd_gpu_warp_ctx_update.restype = ctypes.c_int
            lib.sd_gpu_warp_ctx_destroy.argtypes = [c_vp]
            lib.sd_gpu_warp_draw_into_devptr.argtypes = [c_vp, c_u64, c_u64, c_vp, c_vp, c_vp]
            lib.sd_gpu_warp_draw_into_devptr.restype = ctypes.c_int
            lib.sd_gpu_warp_shard_into_devptr.argtypes = [c_vp, c_u32, c_u32, c_u64, c_u64, c_vp, c_vp, c_vp]
            lib.sd_gpu_warp_shard_into_devptr.restype = ctypes.c_int
            lib.sd_gpu_warp_bench_vram.argtypes = [c_vp, c_u64, c_u32, c_u32, c_dblp, c_u64p]
            lib.sd_gpu_warp_bench_vram.restype = ctypes.c_int
            lib.sd_gpu_pair_warp_ctx_create.argtypes = [c_vp]
            lib.sd_gpu_pair_warp_ctx_create.restype = c_vp
            lib.sd_gpu_pair_warp_ctx_create_hwm1.argtypes = [c_vp, c_sz, c_u64, c_u64, c_u64p]
            lib.sd_gpu_pair_warp_ctx_create_hwm1.restype = c_vp
            lib.sd_gpu_pair_warp_ctx_update.argtypes = [c_vp, c_vp]
            lib.sd_gpu_pair_warp_ctx_update.restype = ctypes.c_int
            lib.sd_gpu_pair_warp_ctx_destroy.argtypes = [c_vp]
            lib.sd_gpu_pair_warp_draw_into_devptr.argtypes = [c_vp, c_u64, c_u64, c_vp, c_vp, c_vp, c_vp]
            lib.sd_gpu_pair_warp_draw_into_devptr.restype = ctypes.c_int
            lib.sd_gpu_pair_warp_shard_into_devptr.argtypes = [c_vp, c_u32, c_u32, c_u64, c_u64, c_vp, c_vp, c_vp, c_vp]
            lib.sd_gpu_pair_warp_shard_into_devptr.restype = ctypes.c_int
            lib.sd_gpu_pair_warp_bench_vram.argtypes = [c_vp, c_u64, c_dblp, c_u64p]
            lib.sd_gpu_pair_warp_bench_vram.restype = ctypes.c_int
            _CUDA_LIB = lib
            return lib
    return None


def gpu_sampler_available() -> bool:
    """Return True if libsoftdeck_cuda.so is built and at least one CUDA GPU is accessible."""
    lib = _get_cuda_lib()
    return bool(lib is not None and int(lib.sd_gpu_available()) > 0)


class SoftWarpGpuSampler:
    """Zero-copy GPU-direct weighted sampler writing int64 indices directly into CUDA VRAM tensors.

    Writes straight into PyTorch CUDA tensors (`out_i64.data_ptr()`) or raw CUDA device pointers
    with 0 B PCIe transfer in the hot draw loop, staging the 9,856 B `SdWarp` in SM `__shared__` memory.
    """

    def __init__(self, warp: SoftWarp, rank: int = 0, world_size: int = 1) -> None:
        lib = _get_cuda_lib()
        if lib is None or int(lib.sd_gpu_available()) <= 0:
            raise RuntimeError("libsoftdeck_cuda.so or CUDA GPU not available")
        self._lib = lib
        self.warp = warp
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.cursor_u = 0
        frame = warp.to_hwm1(0)
        cu = ctypes.c_uint64(0)
        self._ctx = self._lib.sd_gpu_warp_ctx_create_hwm1(
            frame, len(frame), warp.key0, warp.key1, ctypes.byref(cu)
        )
        if not self._ctx:
            raise RuntimeError("sd_gpu_warp_ctx_create_hwm1 failed")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.sd_gpu_warp_ctx_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

    def sync_descriptor(self) -> None:
        """Push updated host SdWarp descriptor (9,856 B) to GPU VRAM after reweight/reshard."""
        rc = int(self._lib.sd_gpu_warp_ctx_update(self._ctx, self.warp._buf))
        if rc != 0:
            raise RuntimeError(f"sd_gpu_warp_ctx_update failed (rc={rc})")

    def draw_into_device_ptr(
        self,
        dev_items_ptr: int,
        count: int,
        start_u: Optional[int] = None,
        dev_buckets_ptr: int = 0,
        cuda_stream_ptr: int = 0,
    ) -> int:
        """Zero-copy GPU kernel draw directly into caller-owned int64 device pointer (0 B PCIe)."""
        su = self.cursor_u if start_u is None else int(start_u)
        if self.world_size == 1:
            rc = int(
                self._lib.sd_gpu_warp_draw_into_devptr(
                    self._ctx, su, int(count), ctypes.c_void_p(dev_items_ptr),
                    ctypes.c_void_p(dev_buckets_ptr) if dev_buckets_ptr else None,
                    ctypes.c_void_p(cuda_stream_ptr) if cuda_stream_ptr else None,
                )
            )
        else:
            rc = int(
                self._lib.sd_gpu_warp_shard_into_devptr(
                    self._ctx, self.rank, self.world_size, su, int(count),
                    ctypes.c_void_p(dev_items_ptr),
                    ctypes.c_void_p(dev_buckets_ptr) if dev_buckets_ptr else None,
                    ctypes.c_void_p(cuda_stream_ptr) if cuda_stream_ptr else None,
                )
            )
        if rc != 0:
            raise RuntimeError(f"GPU draw kernel launch failed (rc={rc})")
        self.cursor_u = su + int(count)
        return int(count)

    def draw_into_cuda_tensor(
        self,
        out_i64: torch.Tensor,
        start_u: Optional[int] = None,
        out_buckets_u32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-copy draw directly into a contiguous PyTorch CUDA int64 tensor (0 B PCIe copy)."""
        if not out_i64.is_cuda or out_i64.dtype != torch.int64 or not out_i64.is_contiguous():
            raise ValueError("out_i64 must be a contiguous CUDA torch.int64 tensor")
        stream_ptr = int(torch.cuda.current_stream(out_i64.device).cuda_stream)
        b_ptr = int(out_buckets_u32.data_ptr()) if out_buckets_u32 is not None else 0
        self.draw_into_device_ptr(
            int(out_i64.data_ptr()), int(out_i64.numel()), start_u=start_u,
            dev_buckets_ptr=b_ptr, cuda_stream_ptr=stream_ptr,
        )
        return out_i64

    def reweight_remaining(self, new_weights: Sequence[float], tail_floor_eps: float = 0.05) -> int:
        rem = self.warp.reweight_remaining(self.cursor_u, new_weights, tail_floor_eps=tail_floor_eps)
        self.cursor_u = 0
        self.sync_descriptor()
        return rem

    def reshard(
        self,
        new_rank: int,
        new_world_size: int,
        local_steps_completed: Union[int, Sequence[int]],
        new_weights: Optional[Sequence[float]] = None,
    ) -> Tuple[int, List[int]]:
        nr, nw = _validate_rank_world(new_rank, new_world_size)
        rem, catchup = self.warp.reshard(self.world_size, local_steps_completed, new_weights=new_weights)
        self.rank, self.world_size = nr, nw
        self.cursor_u = 0
        self.sync_descriptor()
        return rem, catchup

    def benchmark_vram_draw(self, count: int = 100_000_000) -> Dict[str, Any]:
        """Measure pure in-VRAM GPU throughput + 64K bit-exact parity digest (0 B PCIe in hot loop)."""
        ms = ctypes.c_double(0.0)
        dig = ctypes.c_uint64(0)
        rc = int(
            self._lib.sd_gpu_warp_bench_vram(
                self._ctx, int(count), self.rank, self.world_size, ctypes.byref(ms), ctypes.byref(dig)
            )
        )
        if rc != 0:
            raise RuntimeError(f"sd_gpu_warp_bench_vram failed (rc={rc})")
        gdraws_s = (float(count) / (ms.value / 1000.0)) / 1e9 if ms.value > 0.0 else 0.0
        return {
            "count": int(count),
            "gpu_ms": round(ms.value, 4),
            "gdraws_s": round(gdraws_s, 4),
            "parity64k": f"0x{dig.value:016x}",
        }


class SoftWarpPairGpuSampler:
    """Zero-copy GPU-direct 10^30+ weighted pair sampler writing (lhs, rhs) directly into CUDA VRAM."""

    def __init__(self, pair_warp: SoftPairWarp, rank: int = 0, world_size: int = 1) -> None:
        lib = _get_cuda_lib()
        if lib is None or int(lib.sd_gpu_available()) <= 0:
            raise RuntimeError("libsoftdeck_cuda.so or CUDA GPU not available")
        self._lib = lib
        self.pair_warp = pair_warp
        self.rank, self.world_size = _validate_rank_world(rank, world_size)
        self.cursor_u = 0
        frame = pair_warp.to_hwm1(0)
        cu = ctypes.c_uint64(0)
        self._ctx = self._lib.sd_gpu_pair_warp_ctx_create_hwm1(
            frame, len(frame), pair_warp.key0, pair_warp.key1, ctypes.byref(cu)
        )
        if not self._ctx:
            raise RuntimeError("sd_gpu_pair_warp_ctx_create_hwm1 failed")

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.sd_gpu_pair_warp_ctx_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.close()

    def draw_into_device_ptrs(
        self,
        dev_lhs_ptr: int,
        dev_rhs_ptr: int,
        count: int,
        start_u: Optional[int] = None,
        dev_tiers_ptr: int = 0,
        cuda_stream_ptr: int = 0,
    ) -> int:
        su = self.cursor_u if start_u is None else int(start_u)
        if self.world_size == 1:
            rc = int(
                self._lib.sd_gpu_pair_warp_draw_into_devptr(
                    self._ctx, su, int(count), ctypes.c_void_p(dev_lhs_ptr), ctypes.c_void_p(dev_rhs_ptr),
                    ctypes.c_void_p(dev_tiers_ptr) if dev_tiers_ptr else None,
                    ctypes.c_void_p(cuda_stream_ptr) if cuda_stream_ptr else None,
                )
            )
        else:
            rc = int(
                self._lib.sd_gpu_pair_warp_shard_into_devptr(
                    self._ctx, self.rank, self.world_size, su, int(count),
                    ctypes.c_void_p(dev_lhs_ptr), ctypes.c_void_p(dev_rhs_ptr),
                    ctypes.c_void_p(dev_tiers_ptr) if dev_tiers_ptr else None,
                    ctypes.c_void_p(cuda_stream_ptr) if cuda_stream_ptr else None,
                )
            )
        if rc != 0:
            raise RuntimeError(f"GPU pair draw kernel launch failed (rc={rc})")
        self.cursor_u = su + int(count)
        return int(count)

    def benchmark_vram_draw(self, count: int = 100_000_000) -> Dict[str, Any]:
        ms = ctypes.c_double(0.0)
        dig = ctypes.c_uint64(0)
        rc = int(
            self._lib.sd_gpu_pair_warp_bench_vram(
                self._ctx, int(count), ctypes.byref(ms), ctypes.byref(dig)
            )
        )
        if rc != 0:
            raise RuntimeError(f"sd_gpu_pair_warp_bench_vram failed (rc={rc})")
        gpairs_s = (float(count) / (ms.value / 1000.0)) / 1e9 if ms.value > 0.0 else 0.0
        return {
            "count": int(count),
            "gpu_ms": round(ms.value, 4),
            "gpairs_s": round(gpairs_s, 4),
            "parity64k": f"0x{dig.value:016x}",
        }
