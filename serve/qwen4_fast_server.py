#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping qwen4_fast_iq (--mode serve) for T3 Code / Pi Agent."""
from __future__ import annotations

import argparse
import copy
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

from transformers import AutoTokenizer


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s?(.*?)\s?</parameter>", re.DOTALL)
_SPECIAL_TOK_RE = re.compile(r"<\|[^|]+\|>")
_CTRL_INJECT_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
# CJK stray-character ranges (Han, Hiragana/Katakana, Hangul syllables). Latin-script Spanish
# (á é í ó ú ñ ¿ ¡ €) is deliberately outside these ranges.
_CJK_RE = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_token_budget", "thinking_budget",
                "thinking_budget_tokens")
DEFAULT_REASONING_BUDGET = 8192


def _resolve_reasoning_budget(req: dict[str, Any], effort: str,
                              configured: int = DEFAULT_REASONING_BUDGET) -> int | None:
    """Thinking-token budget for this request, or None (no budget).

    Mirrors Strata's names (pi's thinkingTokenBudgetField can send any of them):
    `reasoning_budget_tokens`, else `thinking_token_budget` / `thinking_budget` /
    `thinking_budget_tokens`, else the server-configured default. 0 means "no budget".
    """
    if effort == "off":
        return None
    value: Any = None
    for key in _BUDGET_KEYS:
        if isinstance(req, dict) and req.get(key) is not None:
            value = req.get(key)
            break
    if value is None:
        value = configured
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
    return value if value > 0 else None


def _generate_with_budget(run_ids, prompt_ids: list[int], max_tokens: int,
                          budget: int | None, stop_ids: set[int],
                          think_end_id: int | None) -> tuple[list[int], bool]:
    """Generate up to `max_tokens`, closing an over-budget <think> cleanly.

    `run_ids(ids, max_new) -> raw output ids` is one stateless engine REQ. When the first
    phase fills the budget without the engine stopping, continuation replays
    prompt+partial (plus the </think> id if the think block is still open) - the same
    "close the thinking, go on answering" Strata does in-stream, at the cost of one
    re-prefill, only on requests that actually blow the budget.
    Returns (combined raw output ids, budget-closed-the-think).
    """
    if not budget or budget >= max_tokens:
        return list(run_ids(prompt_ids, max_tokens)), False
    out = list(run_ids(prompt_ids, budget))
    stopped = len(out) < budget or (bool(out) and out[-1] in stop_ids)
    if stopped:
        return out, False
    closed = think_end_id is not None and think_end_id in out
    inject = [] if closed else ([think_end_id] if think_end_id is not None else [])
    rest = list(run_ids(prompt_ids + out + inject, max_tokens - budget))
    return out + inject + rest, not closed


def _has_cjk(text: str | None) -> bool:
    return bool(text and _CJK_RE.search(text))


def _messages_text(messages: list[dict[str, Any]] | None) -> str:
    parts: list[str] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        c = msg.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
    return "\n".join(parts)


def _cjk_leak(content: str, reasoning: str, messages: list[dict[str, Any]] | None) -> bool:
    """Stray CJK output the user did not ask for. If the conversation itself contains CJK
    (the user is working with Chinese/Japanese/Korean text), this is not a leak."""
    return (_has_cjk(content) or _has_cjk(reasoning)) and not _has_cjk(_messages_text(messages))


def _sanitize_ctrl(s: str) -> str:
    """Prevent literal <|im_start|>/<|im_end|> inside file/tool outputs from corrupting chat turns."""
    return _CTRL_INJECT_RE.sub("<\u200b|\\1|>", s)


def _tc_signature(tcs: list[dict[str, Any]] | None) -> list[tuple[str, str]]:
    if not tcs:
        return []
    sig: list[tuple[str, str]] = []
    for tc in tcs:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            args = fn.get("arguments", "")
            if isinstance(args, str):
                try:
                    args_str = json.dumps(json.loads(args), sort_keys=True)
                except Exception:
                    args_str = args.strip()
            else:
                args_str = json.dumps(args, sort_keys=True)
            sig.append((str(fn.get("name", "")), args_str))
    return sig


def _resolve_reasoning_effort(req: dict[str, Any]) -> str:
    """Map OpenAI/Pi reasoning parameters to Qwen4's native ('off', 'low', 'high', 'xhigh')."""
    raw: Any = req.get("reasoning_effort")
    if raw is None and isinstance(req.get("reasoning"), dict):
        raw = req["reasoning"].get("effort")
        if raw is None and "enabled" in req["reasoning"]:
            raw = "high" if req["reasoning"]["enabled"] else "off"
    if raw is None and isinstance(req.get("chat_template_kwargs"), dict):
        ctk = req["chat_template_kwargs"]
        if "reasoning_effort" in ctk:
            raw = ctk["reasoning_effort"]
        elif "enable_thinking" in ctk:
            raw = "high" if ctk["enable_thinking"] else "off"
    if raw is None and "enable_thinking" in req:
        raw = "high" if req["enable_thinking"] else "off"
    if raw is None and "thinking" in req:
        th = req["thinking"]
        if isinstance(th, dict):
            raw = "off" if th.get("type") == "disabled" else "high"
        elif isinstance(th, bool):
            raw = "high" if th else "off"
        elif isinstance(th, str):
            raw = th

    if raw is None:
        # Default to 'high' when reasoning is not explicitly disabled so Qwen4 uses <think> in agentic loops
        return "high"
    s = str(raw).strip().lower()
    if s in ("off", "none", "false", "0", "disabled"):
        return "off"
    if s in ("minimal", "low"):
        return "low"
    if s in ("xhigh", "max"):
        return "xhigh"
    return "high"


def _collapse_duplicate_tool_cycles(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive identical (assistant tool_calls + tool results) loop cycles in polluted history."""
    groups: list[tuple[list[tuple[str, str]] | None, list[dict[str, Any]]]] = []
    i = 0
    n = len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            sig = _tc_signature(m.get("tool_calls"))
            cycle = [m]
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                cycle.append(messages[j])
                j += 1
            if sig and groups and groups[-1][0] == sig:
                # Replace immediate duplicate cycle with the latest one so induction heads don't loop
                groups[-1] = (sig, cycle)
            else:
                groups.append((sig, cycle))
            i = j
        else:
            groups.append((None, [m]))
            i += 1
    flat: list[dict[str, Any]] = []
    for _, chunk in groups:
        flat.extend(chunk)
    return flat


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sanitize control tokens, coerce tool_calls arguments to dicts, and collapse consecutive loop cycles."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        m = copy.deepcopy(msg)
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = _sanitize_ctrl(c)
        elif isinstance(c, list):
            new_parts = []
            for part in c:
                if isinstance(part, dict) and part.get("type") == "text":
                    p = dict(part)
                    p["text"] = _sanitize_ctrl(str(p.get("text", "")))
                    new_parts.append(p)
                elif isinstance(part, str):
                    new_parts.append(_sanitize_ctrl(part))
                else:
                    new_parts.append(part)
            m["content"] = new_parts

        for rfield in ("reasoning_content", "reasoning"):
            if isinstance(m.get(rfield), str):
                m[rfield] = _sanitize_ctrl(m[rfield])

        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            fn["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                fn["arguments"] = {}
                    elif args is None:
                        fn["arguments"] = {}
        cleaned.append(m)
    return _collapse_duplicate_tool_cycles(cleaned)


def _tool_param_types(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, str]]:
    """Map tool_name -> {param_name: json_schema_type} for type-aware XML parameter coercion."""
    schema_map: dict[str, dict[str, str]] = {}
    if not tools:
        return schema_map
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if not name or not isinstance(params, dict):
            continue
        props = params.get("properties")
        if isinstance(props, dict):
            schema_map[name] = {
                k: v.get("type", "") for k, v in props.items() if isinstance(v, dict)
            }
    return schema_map


def _coerce_param(val: str, expected_type: str | None) -> Any:
    s = val.strip("\r\n")
    if expected_type == "string":
        return s
    st = s.strip()
    if expected_type in ("integer", "number", "boolean", "array", "object") or (
        not expected_type and (st in ("true", "false", "null") or st.startswith(("{", "[")))
    ):
        try:
            return json.loads(st)
        except Exception:
            pass
    return s


def _parse_model_output(
    raw_text: str,
    tools: list[dict[str, Any]] | None = None,
    thinking_prefilled: bool = False,
) -> tuple[str, str, list[dict[str, Any]], bool]:
    """Parse Qwen4 output into (content, reasoning_content, openai_tool_calls, unclosed_think)."""
    reasoning_parts: list[str] = []

    def _collect_think(m: re.Match[str]) -> str:
        r = m.group(1).strip()
        if r:
            reasoning_parts.append(r)
        return ""

    text = _THINK_RE.sub(_collect_think, raw_text)
    unclosed_think = False
    if "</think>" in text:
        pre, post = text.split("</think>", 1)
        pre = pre.replace("<think>", "").strip()
        if pre:
            reasoning_parts.append(pre)
        text = post
    elif thinking_prefilled and not reasoning_parts:
        # Generation hit max_tokens inside <think> before emitting </think>
        unclosed_think = True
        pre = _SPECIAL_TOK_RE.sub("", text.replace("<think>", "")).strip()
        if pre:
            reasoning_parts.append(pre)
        text = ""

    param_types = _tool_param_types(tools)
    tool_calls: list[dict[str, Any]] = []

    def _extract_funcs(block: str) -> None:
        for fm in _FUNC_RE.finditer(block):
            fn_name = fm.group(1).strip()
            body = fm.group(2)
            expected = param_types.get(fn_name, {})
            args: dict[str, Any] = {}
            for pm in _PARAM_RE.finditer(body):
                p_name = pm.group(1).strip()
                p_val = pm.group(2)
                args[p_name] = _coerce_param(p_val, expected.get(p_name))
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            })

    def _consume_tool_block(m: re.Match[str]) -> str:
        _extract_funcs(m.group(1))
        return ""

    text = _TOOL_CALL_BLOCK_RE.sub(_consume_tool_block, text)
    if not tool_calls and "<function=" in text:
        def _consume_bare_func(m: re.Match[str]) -> str:
            _extract_funcs(m.group(0))
            return ""
        text = _FUNC_RE.sub(_consume_bare_func, text)

    content = _SPECIAL_TOK_RE.sub("", text).strip()
    reasoning = "\n".join(reasoning_parts).strip()
    return content, reasoning, tool_calls, unclosed_think


def _is_duplicate_tool_call(cur_tcs: list[dict[str, Any]], messages: list[dict[str, Any]]) -> bool:
    """True only when the exact same tool_calls signature was already executed since the last user turn."""
    cur_sig = _tc_signature(cur_tcs)
    if not cur_sig:
        return False
    # Collect tool call signatures since the last user message
    recent_sigs: list[list[tuple[str, str]]] = []
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user":
            break
        if m.get("role") == "assistant" and m.get("tool_calls"):
            s = _tc_signature(m.get("tool_calls"))
            if s:
                recent_sigs.append(s)
    return cur_sig in recent_sigs


class Qwen4Engine:
    def __init__(self, bin_path: str, model: str, ple: str, dflash: str, tokenizer_dir: str,
                 max_seq: int = 131072, kv: str = "int8", cvec: str | None = None):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.lock = threading.Lock()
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
            "--dflash", dflash,
            "--max-seq", str(max_seq),
            "--kv", kv,
            "--mode", "serve",
        ]
        if cvec and os.path.exists(cvec):
            cmd += ["--cvec", cvec]
        print(f"[qwen4_fast_server] Launching: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            text=True, bufsize=1, env=env,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"qwen4_fast_iq exited prematurely with rc={self.proc.poll()}")
            line_s = line.strip()
            print(f"[qwen4_fast_iq] {line_s}", flush=True)
            if line_s == "READY":
                break
        print("[qwen4_fast_server] Engine READY!", flush=True)

    def _stop_ids(self) -> set[int]:
        return {x for x in (getattr(self.tok, "eos_token_id", None), 248044, 248046) if isinstance(x, int)}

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
        req_line = f"REQ {max(1, int(max_new))} " + ",".join(str(x) for x in prompt_ids) + "\n"
        with self.lock:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(req_line)
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("qwen4_fast_iq process terminated")
                if line.startswith("OUT "):
                    raw = line[4:].strip()
                    return [int(x) for x in raw.split(",") if x] if raw else []

    def generate(self, messages: list[dict[str, Any]], max_tokens: int = 8192,
                 tools: list[dict[str, Any]] | None = None, effort: str = "high",
                 budget: int | None = None) -> tuple[str, int, int]:
        norm_messages = _normalize_messages(messages)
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
            prompt = self.tok.apply_chat_template(norm_messages, **kwargs)
        except Exception as exc:
            print(f"[qwen4_fast_server] apply_chat_template failed ({exc}), retrying minimal", flush=True)
            for k in ("reasoning_effort", "preserve_thinking", "enable_thinking", "tools"):
                kwargs.pop(k, None)
            prompt = self.tok.apply_chat_template(norm_messages, **kwargs)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        stop_set = self._stop_ids()
        effective_budget = budget if (budget and 0 < budget < int(max_tokens)) else None
        out_ids, closed_think = _generate_with_budget(
            self._run_ids, ids, int(max_tokens), effective_budget, stop_set, self._think_end_id())
        if closed_think:
            print(f"[qwen4_fast_server] reasoning budget {effective_budget} reached; "
                  "closed <think> and continued answering", flush=True)
        while out_ids and out_ids[-1] in stop_set:
            out_ids.pop()
        text = self.tok.decode(out_ids, skip_special_tokens=False)
        return text, len(ids), len(out_ids)


def make_handler(engine: Qwen4Engine, model_ids: list[str],
                 configured_reasoning_budget: int = DEFAULT_REASONING_BUDGET):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "engine": "qwen4_fast_iq"})
                return
            if self.path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {"id": mid, "object": "model", "created": now, "owned_by": "qwen4_fast"}
                        for mid in model_ids
                    ],
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            messages = req.get("messages", [])
            effort = _resolve_reasoning_effort(req)
            default_max = 8192 if effort != "off" else 4096
            max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or default_max)
            if effort != "off" and max_tokens < 2048:
                max_tokens = 4096
            try:
                budget = _resolve_reasoning_budget(req, effort, configured_reasoning_budget)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            stream = bool(req.get("stream", False))
            model_name = req.get("model") or model_ids[0]
            tools = req.get("tools")

            sys.stderr.write(
                f"[qwen4_fast_server] REQ model={model_name} effort={effort} max_tokens={max_tokens} "
                f"budget={budget} msgs={len(messages)} tools={len(tools) if tools else 0}\n"
            )
            if req.get("presence_penalty") is not None:
                # qwen4_fast_iq is greedy argmax: no penalty is ever applied here, so the
                # effective presence_penalty is 0.0 (not the model card's 1.5 non-thinking
                # default that makes Qwen4 leak CJK characters in Spanish on Strata).
                sys.stderr.write("[qwen4_fast_server] presence_penalty ignored (greedy engine; effective 0.0)\n")

            thinking_prefilled = (effort != "off")
            raw_text, p_toks, c_toks = engine.generate(
                messages, max_tokens=max_tokens, tools=tools, effort=effort, budget=budget
            )
            content, reasoning, tool_calls, unclosed = _parse_model_output(
                raw_text, tools=tools, thinking_prefilled=thinking_prefilled
            )

            # Smart Loop Guard: only fires on exact duplicate tool_calls within the active user turn,
            # and retries ONCE with explicit steering + thinking ON instead of leaving a broken sentence ending in ':'.
            if tool_calls and _is_duplicate_tool_call(tool_calls, messages):
                dup_names = ", ".join(name for name, _ in _tc_signature(tool_calls))
                sys.stderr.write(
                    f"[qwen4_fast_server] Duplicate tool_call ({dup_names}) detected; steering retry with effort=high\n"
                )
                retry_msgs = copy.deepcopy(messages)
                steer_note = (
                    f"\n\n[System note: You already called `{dup_names}` with those exact same arguments in this turn "
                    "and its output is already above. Do NOT repeat the identical tool call. Either call a DIFFERENT "
                    "command/tool to advance the task, or give your complete final answer directly to the user.]"
                )
                if retry_msgs and isinstance(retry_msgs[-1].get("content"), str):
                    retry_msgs[-1]["content"] = retry_msgs[-1]["content"] + steer_note
                else:
                    retry_msgs.append({"role": "user", "content": steer_note.strip()})

                retry_effort = "high" if effort == "off" else effort
                retry_budget = _resolve_reasoning_budget(req, retry_effort, configured_reasoning_budget)
                r_raw, r_ptoks, r_ctoks = engine.generate(
                    retry_msgs, max_tokens=max_tokens, tools=tools, effort=retry_effort, budget=retry_budget
                )
                p_toks, c_toks = r_ptoks, r_ctoks
                r_content, r_reasoning, r_tcs, r_unclosed = _parse_model_output(
                    r_raw, tools=tools, thinking_prefilled=True
                )
                if r_tcs and _is_duplicate_tool_call(r_tcs, messages):
                    sys.stderr.write("[qwen4_fast_server] Retry still repeated tool_call; forcing clean stop without tools\n")
                    r2_raw, p_toks, c_toks = engine.generate(
                        retry_msgs, max_tokens=max_tokens, tools=None, effort=retry_effort, budget=retry_budget
                    )
                    content, reasoning, _, unclosed = _parse_model_output(
                        r2_raw, tools=None, thinking_prefilled=True
                    )
                    tool_calls = []
                else:
                    content, reasoning, tool_calls, unclosed = r_content, r_reasoning, r_tcs, r_unclosed

            # CJK leak guard: stray Chinese/Japanese/Korean characters in a reply whose
            # conversation contains none (the known Qwen4 Spanish leak). This engine is
            # greedy with no logit_bias plumbing, so the ban Strata wrappers apply at the
            # sampler cannot be done here; instead retry ONCE with an explicit steering
            # note (the changed prompt changes the greedy path). A request that carries
            # its own logit_bias, or sets allow_cjk, opts out. Conversations already
            # containing CJK never trigger this (see _cjk_leak).
            if (_cjk_leak(content, reasoning, messages) and req.get("logit_bias") is None
                    and not req.get("allow_cjk")):
                sys.stderr.write("[qwen4_fast_server] CJK characters in reply; steering retry once\n")
                cjk_msgs = copy.deepcopy(messages)
                cjk_note = (
                    "\n\n[System note: the previous reply contained stray Chinese, Japanese or Korean "
                    "characters. Reply again entirely in the user's language, using only Latin-script "
                    "characters (accents, ñ, ¿¡ and € are fine), with no CJK characters at all.]"
                )
                if cjk_msgs and isinstance(cjk_msgs[-1].get("content"), str):
                    cjk_msgs[-1]["content"] = cjk_msgs[-1]["content"] + cjk_note
                else:
                    cjk_msgs.append({"role": "user", "content": cjk_note.strip()})
                c_raw, c_ptoks, c_ctoks = engine.generate(
                    cjk_msgs, max_tokens=max_tokens, tools=tools, effort=effort, budget=budget
                )
                p_toks, c_toks = c_ptoks, c_ctoks
                content, reasoning, tool_calls, unclosed = _parse_model_output(
                    c_raw, tools=tools, thinking_prefilled=thinking_prefilled
                )
                if _has_cjk(content) or _has_cjk(reasoning):
                    sys.stderr.write("[qwen4_fast_server] CJK still present after retry; returning it as-is\n")

            if tool_calls:
                finish_reason = "tool_calls"
            elif unclosed or c_toks >= max_tokens:
                finish_reason = "length"
            else:
                finish_reason = "stop"

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                msg_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": content if content else (None if tool_calls else ""),
                }
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                    },
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            chunks: list[dict[str, Any]] = []
            first_delta: dict[str, Any] = {"role": "assistant"}
            if reasoning:
                first_delta["reasoning_content"] = reasoning
            if content:
                first_delta["content"] = content
            elif not tool_calls:
                first_delta["content"] = ""
            chunks.append({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": first_delta, "finish_reason": None}],
            })
            if tool_calls:
                stream_tcs = [
                    {
                        "index": idx,
                        "id": tc["id"],
                        "type": "function",
                        "function": tc["function"],
                    }
                    for idx, tc in enumerate(tool_calls)
                ]
                chunks.append({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {"tool_calls": stream_tcs}, "finish_reason": None}],
                })
            chunks.append({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
            })
            for ch in chunks:
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--bin", default=os.environ.get("QWEN4_BIN", "third_party/qwen4_fast/qwen4_fast_iq"))
    # Packed weights default to ./models/qwen4_iq (see third_party/qwen4_fast/README.md §4.5 for
    # download+packing); override with flags or QWEN4_MODELS_DIR / QWEN4_MODEL / QWEN4_PLE /
    # QWEN4_DFLASH / QWEN4_TOKENIZER to keep packs anywhere else.
    _models = os.environ.get("QWEN4_MODELS_DIR", "models/qwen4_iq")
    ap.add_argument("--model", default=os.environ.get("QWEN4_MODEL", f"{_models}/qwen4_iq.q4iq"))
    ap.add_argument("--ple", default=os.environ.get("QWEN4_PLE", f"{_models}/ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
    ap.add_argument("--dflash", default=os.environ.get("QWEN4_DFLASH", f"{_models}/dflash2_q4.q4iq"))
    ap.add_argument("--tokenizer", default=os.environ.get("QWEN4_TOKENIZER", f"{_models}/q4tok/tokenizer-compat"))
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--reasoning-budget-tokens", type=int, default=DEFAULT_REASONING_BUDGET,
                    help="default <think> budget per request (0: no budget); a request's own "
                         "reasoning_budget_tokens/thinking_token_budget/thinking_budget wins")
    args = ap.parse_args()

    eng = Qwen4Engine(args.bin, args.model, args.ple, args.dflash, args.tokenizer, max_seq=args.max_seq, kv=args.kv)
    model_ids = ["qwen4-35b-a3b-obliterated", "qwen4-35b-a3b"]
    srv = http.server.ThreadingHTTPServer(
        (args.host, args.port), make_handler(eng, model_ids, args.reasoning_budget_tokens))
    print(f"[qwen4_fast_server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
