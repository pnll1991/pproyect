"""Qwen4 tokenizer and native REQ/SREQ transport. No HTTP or agent retry policy."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable


VOCAB_SIZE = 248320  # model_format_iq.hpp
# generate_spec returns one prefill token, then needs a full eight-position
# graph even to produce the last remaining token. See csrc/serve_request.hpp.
SPEC_EXTRA = 7

_CJK_MASK_RE = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    seed: int | None = None
    no_cache: bool = False

    def needs_logits_sampler(self) -> bool:
        return (self.temperature > 0.0
                or self.repetition_penalty != 1.0
                or self.presence_penalty != 0.0)


def _fmt_float(val: float) -> str:
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def format_stream_options(sampling: SamplingConfig | None = None, ban_cjk: bool = False) -> str:
    parts: list[str] = []
    if ban_cjk:
        parts.append("ban_cjk=1")
    if sampling is not None:
        if sampling.no_cache:
            parts.append("no_cache=1")
        if sampling.temperature != 0.0:
            parts.append(f"temp={_fmt_float(sampling.temperature)}")
        if sampling.top_k > 0:
            parts.append(f"top_k={sampling.top_k}")
        if sampling.top_p < 1.0:
            parts.append(f"top_p={_fmt_float(sampling.top_p)}")
        if sampling.min_p > 0.0:
            parts.append(f"min_p={_fmt_float(sampling.min_p)}")
        if sampling.repetition_penalty != 1.0:
            parts.append(f"rep_pen={_fmt_float(sampling.repetition_penalty)}")
        if sampling.presence_penalty != 0.0:
            parts.append(f"pres_pen={_fmt_float(sampling.presence_penalty)}")
        if sampling.seed is not None:
            parts.append(f"seed={int(sampling.seed)}")
    return ";".join(parts) if parts else "-"


def _bytes_to_unicode_inv() -> dict[str, int]:
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_cjk_ban_mask(tok: Any, out_path: str | None = None) -> str | None:
    """Build (or reuse cached) 31,040-byte CJK ban bitmap for VOCAB_SIZE tokens."""
    get_vocab = getattr(tok, "get_vocab", None)
    if not callable(get_vocab):
        return None
    vocab = get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        return None

    protected = {248044, 248046, 248069}
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        protected.add(eos)
    for sid in getattr(tok, "all_special_ids", ()) or ():
        if isinstance(sid, int):
            protected.add(sid)

    if out_path is None:
        h = hashlib.sha256()
        h.update(f"v1:{VOCAB_SIZE}:{len(vocab)}:{sorted(protected)}".encode("utf-8"))
        for sample_id in sorted(vocab.values())[:16]:
            h.update(str(sample_id).encode("ascii"))
        out_path = os.path.join(tempfile.gettempdir(), f"qwen4_cjk_mask_{h.hexdigest()[:16]}.bin")

    expected_bytes = VOCAB_SIZE // 8
    if os.path.isfile(out_path) and os.path.getsize(out_path) == expected_bytes:
        return out_path

    u2b = _bytes_to_unicode_inv()
    buf = bytearray(expected_bytes)
    for piece, tid in vocab.items():
        if not isinstance(tid, int) or tid < 0 or tid >= VOCAB_SIZE or tid in protected:
            continue
        if isinstance(piece, str):
            try:
                text = bytes(u2b[ch] for ch in piece if ch in u2b).decode("utf-8", errors="ignore")
            except Exception:
                text = ""
        else:
            text = ""
        if text and _CJK_MASK_RE.search(text):
            buf[tid >> 3] |= (1 << (tid & 7))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = f"{out_path}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as fh:
        fh.write(buf)
    os.replace(tmp_path, out_path)
    return out_path


# In this Qwen BPE a line feed followed by a printable ASCII non-space
# terminates a pre-token. Other tokenizers may merge across that boundary.
_QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|"
               r"\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _can_split_lines(tok) -> bool:
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is None or backend.normalizer is not None:
        return False
    try:
        from tokenizers.models import BPE

        if (not isinstance(backend.model, BPE) or backend.model.dropout
                or backend.truncation or backend.padding):
            return False
        state = json.loads(backend.pre_tokenizer.__getstate__())
        return state == {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": _QWEN_SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        ]} and all(not (t.lstrip or t.rstrip or "\n" in t.content)
                   for t in backend.get_added_tokens_decoder().values())
    except (AttributeError, ImportError, TypeError, ValueError):
        return False


class InvalidRequest(ValueError):
    """An error in the client's request, before any HTTP response was sent."""


class ContextLimit(InvalidRequest):
    pass


def _stop_ids(tok) -> set[int]:
    return {x for x in (getattr(tok, "eos_token_id", None), 248044, 248046) if isinstance(x, int)}


def _generate_with_budget(run_ids, prompt_ids: list[int], max_tokens: int,
                          budget: int | None, stop_ids: set[int],
                          think_end_id: int | None) -> tuple[list[int], bool]:
    """Generate up to `max_tokens`, closing an over-budget <think> cleanly.

    Each REQ carries the complete input. If the first phase fills the budget,
    continuation sends prompt + partial answer and closes any open think block.
    The worker can reuse a matching prefix of the previous request.
    Returns (combined raw output ids, budget-closed-the-think).
    """
    if not budget or budget >= max_tokens:
        return list(run_ids(prompt_ids, max_tokens)), False
    out = list(run_ids(prompt_ids, budget))
    stopped = len(out) < budget or (bool(out) and out[-1] in stop_ids)
    if stopped:
        return out, False
    injected = think_end_id is not None and think_end_id not in out
    if injected:
        out.append(think_end_id)
    remaining = max_tokens - len(out)
    if remaining > 0:
        out.extend(run_ids(prompt_ids + out, remaining))
    return out, injected


class Qwen4Engine:
    supports_streaming = True
    supports_sampling = True

    def __init__(self, bin_path: str, model: str, ple: str, dflash: str, tokenizer_dir: str,
                 max_seq: int = 131072, kv: str = "int8", cvec: str | None = None,
                 prefix_cache: bool = True, prefix_cache_min_tokens: int = 4096,
                 ple_io: str = "uva", df_vocab: int = 0, ban_mask_path: str | None = None):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        mask_path = ban_mask_path or build_cjk_ban_mask(tok)
        self.native_cjk_mask = bool(mask_path)
        env = os.environ.copy()
        # Prefer the toolkit the binary was built against when present; harmless elsewhere.
        for cuda_lib in (os.environ.get("CUDA_HOME") and os.path.join(os.environ["CUDA_HOME"], "lib64"), "/opt/cuda/lib64"):
            if cuda_lib and os.path.isdir(cuda_lib):
                env["LD_LIBRARY_PATH"] = cuda_lib + ":" + env.get("LD_LIBRARY_PATH", "")
                break
        cmd = [
            bin_path,
            "--model", model,
            "--ple-gguf", ple,
            "--ple-io", ple_io,
            "--dflash", dflash,
            "--max-seq", str(max_seq),
            "--kv", kv,
            "--stop-ids", ",".join(map(str, sorted(_stop_ids(tok)))),
            "--prefix-cache-min-tokens", str(prefix_cache_min_tokens),
            "--mode", "serve",
        ]
        if df_vocab > 0:
            cmd += ["--df-vocab", str(df_vocab)]
        if mask_path:
            cmd += ["--ban-mask", mask_path]
        if cvec and os.path.exists(cvec):
            cmd += ["--cvec", cvec]
        if not prefix_cache:
            cmd.append("--no-prefix-cache")
        print(f"[qwen4_fast_server] Launching: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            text=True, bufsize=1, env=env,
        )
        self._connect(tok, proc, max_seq, bool(dflash), prefix_cache,
                      preserve_short_prefix=(prefix_cache and prefix_cache_min_tokens > 0),
                      use_sreq=True)

    def _connect(self, tok, proc, max_seq: int, speculative: bool, prefix_cache: bool = True,
                 preserve_short_prefix: bool = False, use_sreq: bool = False) -> None:
        """Attach the tokenizer and the stdio worker. READY ends the startup log."""
        self.tok, self.proc = tok, proc
        self.max_seq, self.speculative = max_seq, speculative
        self._split_lines = prefix_cache and _can_split_lines(tok)
        self._preserve_short_prefix = preserve_short_prefix
        self._use_sreq = use_sreq
        self._token_prefix: tuple[str, list[int]] | None = None
        self.lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._next_req_id = 0
        self.native_cjk_mask = getattr(self, "native_cjk_mask", False)
        assert proc.stdout is not None and proc.stdin is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self.close()
                raise RuntimeError(f"qwen4_fast_iq exited prematurely with rc={self.proc.poll()}")
            line_s = line.strip()
            print(f"[qwen4_fast_iq] {line_s}", flush=True)
            if line_s == "READY":
                break
        print("[qwen4_fast_server] Engine READY!", flush=True)

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        if self.is_alive():
            try:
                self.proc.communicate("QUIT\n", timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.communicate()
        else:
            self.proc.communicate()

    def _alloc_req_id(self) -> int:
        with self._id_lock:
            self._next_req_id += 1
            return self._next_req_id

    def cancel(self, req_id: int | None = None) -> None:
        msg = f"CANCEL {req_id}\n" if req_id is not None else "CANCEL\n"
        with self._write_lock:
            if self.proc.stdin is None:
                return
            try:
                self.proc.stdin.write(msg)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

    def _think_end_id(self) -> int | None:
        try:
            tid = self.tok.convert_tokens_to_ids("</think>")
        except Exception:
            return 248069
        if isinstance(tid, int):
            return tid
        if isinstance(tid, (list, tuple)) and len(tid) == 1 and isinstance(tid[0], int):
            return tid[0]
        return 248069

    def _run_ids(self, prompt_ids: list[int], max_new: int) -> list[int]:
        """One raw engine REQ: prompt ids in, generated ids out (stop ids kept)."""
        req_line = f"REQ {max_new} " + ",".join(str(x) for x in prompt_ids) + "\n"
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            with self._write_lock:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if line.startswith("ERR context_length_exceeded"):
                raise ContextLimit("Request exceeds the engine context window")
            if not line.startswith("OUT ") or not line.endswith("\n"):
                raise RuntimeError("qwen4_fast_iq returned no valid OUT frame")
            try:
                ids = [int(x) for x in line[4:].strip().split(",")]
            except ValueError as exc:
                raise RuntimeError("Malformed token in engine output") from exc
            if len(ids) > max_new or any(i < 0 or i >= VOCAB_SIZE for i in ids):
                raise RuntimeError("Invalid engine output length or token id")
            return ids

    def _run_ids_stream(
        self,
        prompt_ids: list[int],
        max_new: int,
        opts: str = "-",
        cancel_event: threading.Event | None = None,
        on_token_ids: Callable[[list[int]], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        req_id: int | None = None,
    ) -> tuple[list[int], str]:
        """Streaming SREQ/PRG/TOK/END/CANCEL transport."""
        rid = req_id if req_id is not None else self._alloc_req_id()
        req_line = f"SREQ {rid} {max_new} {opts} " + ",".join(str(x) for x in prompt_ids) + "\n"
        out: list[int] = []
        cancel_sent = False

        def maybe_cancel() -> None:
            nonlocal cancel_sent
            if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                cancel_sent = True
                self.cancel(rid)

        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            with self._write_lock:
                self.proc.stdin.write(req_line)
                self.proc.stdin.flush()
            maybe_cancel()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("qwen4_fast_iq exited prematurely during SREQ")
                maybe_cancel()
                if line.startswith("PRG "):
                    parts = line.split()
                    if len(parts) >= 4 and int(parts[1]) == rid and on_progress is not None:
                        on_progress(int(parts[2]), int(parts[3]))
                    continue
                if line.startswith("TOK "):
                    parts = line.strip().split(" ", 2)
                    if len(parts) != 3 or int(parts[1]) != rid:
                        raise RuntimeError("Malformed TOK frame from engine")
                    try:
                        chunk = [int(x) for x in parts[2].split(",") if x]
                    except ValueError as exc:
                        raise RuntimeError("Malformed token id in TOK frame") from exc
                    if not chunk or len(out) + len(chunk) > max_new or any(i < 0 or i >= VOCAB_SIZE for i in chunk):
                        raise RuntimeError("Invalid TOK length or token id")
                    out.extend(chunk)
                    if on_token_ids is not None:
                        on_token_ids(chunk)
                    continue
                if line.startswith("END "):
                    parts = line.strip().split()
                    if len(parts) < 3 or int(parts[1]) != rid:
                        raise RuntimeError("Malformed END frame from engine")
                    return out, parts[2]
                if line.startswith("ERR "):
                    parts = line.strip().split(" ", 2)
                    err_msg = parts[2] if len(parts) >= 3 else parts[1]
                    if "context_length_exceeded" in err_msg:
                        raise ContextLimit("Request exceeds the engine context window")
                    raise RuntimeError(f"qwen4_fast_iq error: {err_msg}")
                raise RuntimeError(f"Unexpected frame from qwen4_fast_iq: {line.strip()[:80]}")

    def _encode(self, prompt: str) -> list[int]:
        """Reuse one exact rendered prefix. Always encode the new suffix."""
        encode = self.tok.encode
        if not self._split_lines or len(prompt) < 65536:
            if not self._preserve_short_prefix:
                self._token_prefix = None
            return encode(prompt, add_special_tokens=False)
        saved = self._token_prefix
        if saved is not None:
            prefix, ids = saved
            n = len(prefix)
            if len(prompt) > n and "!" <= prompt[n] <= "~" and prompt.startswith(prefix):
                return ids + encode(prompt[n:], add_special_tokens=False)
        self._token_prefix = None
        # Leave room for an edited question. Never cut inside a newline run,
        # an added token, a UTF-8 sequence or an arbitrary BPE token.
        end = len(prompt) - 4096
        while end > len(prompt) // 2:
            n = prompt.rfind("\n", len(prompt) // 2, end) + 1
            if not n:
                break
            if "!" <= prompt[n] <= "~":
                prefix = prompt[:n]
                ids = encode(prefix, add_special_tokens=False)
                result = ids + encode(prompt[n:], add_special_tokens=False)
                if len(result) < self.max_seq:
                    self._token_prefix = prefix, ids
                return result
            end = n - 1
        return encode(prompt, add_special_tokens=False)

    def prepare_prompt(self, messages: list[dict[str, Any]], max_tokens: int = 8192,
                       tools: list[dict[str, Any]] | None = None, effort: str = "high",
                       sampling: SamplingConfig | None = None) -> list[int]:
        enable_thinking = (effort != "off")
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": enable_thinking,
            "reasoning_effort": effort,
            "preserve_thinking": False,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            prompt = self.tok.apply_chat_template(messages, **kwargs)
        except Exception as exc:
            # Retrying without tools or thinking settings changes the request.
            raise InvalidRequest("Cannot render messages with the Qwen4 chat template") from exc
        ids = self._encode(prompt)
        uses_spec = self.speculative and max_tokens > 1 and not (sampling and sampling.needs_logits_sampler())
        extra = SPEC_EXTRA if uses_spec else 0
        if not ids or max_tokens < 1:
            raise InvalidRequest("Empty prompt or invalid token limit")
        if len(ids) + max_tokens + extra > self.max_seq:
            raise ContextLimit(f"Prompt ({len(ids)}) + max_tokens ({max_tokens}) + verification "
                               f"space ({extra}) exceeds --max-seq {self.max_seq}")
        return ids

    def generate(self, messages: list[dict[str, Any]], max_tokens: int = 8192,
                 tools: list[dict[str, Any]] | None = None, effort: str = "high",
                 budget: int | None = None, sampling: SamplingConfig | None = None,
                 ban_cjk: bool = False) -> tuple[str, int, int]:
        """Render a normalized chat and return decoded text and logical token counts."""
        ids = self.prepare_prompt(messages, max_tokens=max_tokens, tools=tools, effort=effort, sampling=sampling)
        stop_set = _stop_ids(self.tok)
        effective_budget = budget if effort != "off" else None
        if self._use_sreq or ban_cjk or sampling is not None:
            opts = format_stream_options(sampling, ban_cjk)
            run_ids = lambda p_ids, m_new: self._run_ids_stream(p_ids, m_new, opts=opts)[0]
        else:
            run_ids = self._run_ids
        out_ids, closed_think = _generate_with_budget(
            run_ids, ids, max_tokens, effective_budget, stop_set, self._think_end_id())
        if closed_think:
            print(f"[qwen4_fast_server] reasoning budget {budget} reached; closed <think>", flush=True)
        while out_ids and out_ids[-1] in stop_set:
            out_ids.pop()
        text = self.tok.decode(out_ids, skip_special_tokens=False)
        return text, len(ids), len(out_ids)

    def generate_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 8192,
        tools: list[dict[str, Any]] | None = None,
        effort: str = "high",
        budget: int | None = None,
        sampling: SamplingConfig | None = None,
        ban_cjk: bool = False,
        cancel_event: threading.Event | None = None,
        on_chunk_ids: Callable[[list[int]], None] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        on_req_id: Callable[[int], None] | None = None,
    ) -> tuple[str, int, int, str]:
        """Stream token IDs via SREQ with reasoning budget continuation and cancel support."""
        ids = self.prepare_prompt(messages, max_tokens=max_tokens, tools=tools, effort=effort, sampling=sampling)
        stop_set = _stop_ids(self.tok)
        effective_budget = budget if effort != "off" else None
        opts = format_stream_options(sampling, ban_cjk)
        think_end_id = self._think_end_id()

        out_ids: list[int] = []
        finish_reason = "length"

        def emit_filtered(chunk: list[int]) -> None:
            nonlocal finish_reason
            clean: list[int] = []
            for tid in chunk:
                if tid in stop_set:
                    finish_reason = "stop"
                    continue
                out_ids.append(tid)
                clean.append(tid)
            if clean and on_chunk_ids is not None:
                on_chunk_ids(clean)

        phase1_max = effective_budget if (effective_budget and effective_budget < max_tokens) else max_tokens
        rid1 = self._alloc_req_id()
        if on_req_id is not None:
            on_req_id(rid1)
        raw1, reason1 = self._run_ids_stream(
            ids, phase1_max, opts=opts, cancel_event=cancel_event,
            on_token_ids=emit_filtered, on_progress=on_progress, req_id=rid1)
        finish_reason = reason1

        stopped = (reason1 in ("stop", "cancelled") or len(raw1) < phase1_max
                   or (bool(raw1) and raw1[-1] in stop_set))
        if effective_budget and effective_budget < max_tokens and not stopped:
            if think_end_id is not None and think_end_id not in out_ids:
                out_ids.append(think_end_id)
                if on_chunk_ids is not None:
                    on_chunk_ids([think_end_id])
                print(f"[qwen4_fast_server] reasoning budget {budget} reached; closed <think>", flush=True)
            remaining = max_tokens - len(out_ids)
            if remaining > 0 and not (cancel_event and cancel_event.is_set()):
                rid2 = self._alloc_req_id()
                if on_req_id is not None:
                    on_req_id(rid2)
                _, reason2 = self._run_ids_stream(
                    ids + out_ids, remaining, opts=opts, cancel_event=cancel_event,
                    on_token_ids=emit_filtered, on_progress=on_progress, req_id=rid2)
                finish_reason = reason2

        text = self.tok.decode(out_ids, skip_special_tokens=False)
        return text, len(ids), len(out_ids), finish_reason
