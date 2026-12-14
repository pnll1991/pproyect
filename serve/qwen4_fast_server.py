#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping qwen4_fast_iq (--mode serve) for T3 Code / Pi Agent."""
from __future__ import annotations

import argparse
import copy
import difflib
import http.server
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

if __package__:
    from .qwen4_runtime import (
        VOCAB_SIZE,
        ContextLimit,
        InvalidRequest,
        Qwen4Engine,
        SamplingConfig,
        _generate_with_budget,
    )
else:  # python serve/qwen4_fast_server.py
    from qwen4_runtime import (
        VOCAB_SIZE,
        ContextLimit,
        InvalidRequest,
        Qwen4Engine,
        SamplingConfig,
        _generate_with_budget,
    )


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(?:\r?\n)?(.*?)(?:\r?\n)?</parameter>", re.DOTALL)
_SPECIAL_TOK_RE = re.compile(r"<\|[^|]+\|>")
_CTRL_INJECT_RE = re.compile(r"<\|(im_start|im_end|endoftext)\|>")
# CJK stray-character ranges (Han, Hiragana/Katakana, Hangul syllables). Latin-script Spanish
# (á é í ó ú ñ ¿ ¡ €) is deliberately outside these ranges.
_CJK_RE = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")
_BUDGET_KEYS = ("reasoning_budget_tokens", "thinking_token_budget", "thinking_budget",
                "thinking_budget_tokens")
DEFAULT_REASONING_BUDGET = 8192
MAX_BODY_BYTES = 32 * 1024 * 1024


class ToolChoiceError(Exception):
    """The model failed to produce a complete, permitted call."""


def _resolve_reasoning_budget(req: dict[str, Any], effort: str,
                              configured: int = DEFAULT_REASONING_BUDGET) -> int | None:
    """Thinking-token budget for this request, or None (no budget).

    Mirrors Strata's names (pi's thinkingTokenBudgetField can send any of them):
    `reasoning_budget_tokens`, else `thinking_token_budget` / `thinking_budget` /
    `thinking_budget_tokens`, else the server-configured default. 0 means "no budget".
    """
    value: Any = None
    for key in _BUDGET_KEYS:
        if isinstance(req, dict) and req.get(key) is not None:
            value = req.get(key)
            break
    if value is None:
        value = configured
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidRequest("reasoning_budget_tokens must be a non-negative integer (0 disables the budget)")
    return value if value > 0 and effort != "off" else None


def _has_cjk(text: str | None) -> bool:
    return bool(text and _CJK_RE.search(text))


def _messages_text(messages: list[dict[str, Any]] | None) -> str:
    return "\n".join(_msg_text_content(msg) for msg in messages or [] if isinstance(msg, dict))


def _cjk_leak(content: str, reasoning: str, messages: list[dict[str, Any]] | None) -> bool:
    """Stray CJK output the user did not ask for. If the conversation itself contains CJK
    (the user is working with Chinese/Japanese/Korean text), this is not a leak."""
    return (_has_cjk(content) or _has_cjk(reasoning)) and not _has_cjk(_messages_text(messages))


def _sanitize_ctrl(s: str) -> str:
    """Prevent literal <|im_start|>/<|im_end|> inside file/tool outputs from corrupting chat turns."""
    return _CTRL_INJECT_RE.sub("<\u200b|\\1|>", s)


_LEADING_COMMENTS = re.compile(r"\A(?:[ \t]*#[^\n]*\n)+")
_ACTION_ONLY = re.compile(
    r"^(?:ahora\s+)?(?:voy a|procedo a|i(?: will|'ll|’ll))\s+"
    r"(?:copiar|ejecutar|revisar|verificar|probar|instalar|mover|copy|run|check|test|install|move)\b"
    r"[^!?\n]{0,220}$", re.I
)
_WS_RE = re.compile(r"\s+")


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


def _parse_tc_args(raw_args: Any) -> Any:
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            return json.loads(s)
        except Exception:
            return s
    return raw_args


def _shell_key(command: str) -> str:
    # Preserve filenames, flags and numbers except for curl scratch downloads.
    command = _LEADING_COMMENTS.sub("", command)
    if command.startswith("curl "):
        for path in re.findall(r" -o (/tmp/[\w.-]+?\d+\.\w+)(?=\s|$)", command):
            command = command.replace(path, re.sub(r"\d+(?=\.\w+$)", "<N>", path))
            command = re.sub(r" --max-time \d+\b", " --max-time <N>", command)
            command = command.replace("curl -sSL ", "curl -sL ", 1)
    return command


def _action_only(content: str, tools: Any, structured: bool) -> bool:
    text = content.strip()
    return bool(tools and not structured
                and _ACTION_ONLY.fullmatch(text) and not re.search(r"\.\s", text))


_NON_QUERY_KEYS = frozenset({"content", "newText", "replacement", "oldText", "text", "body", "patch", "diff"})
_TOOL_ERROR_RE = re.compile(
    r"\b(?:invalid parameters?|error|failed|exception|traceback|not found|denied|unknown tool|validation|expected a value)\b|\brc=[1-9]\d*\b",
    re.I,
)


def _msg_text_content(msg: dict[str, Any]) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for part in c:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def _tc_names(tcs: list[dict[str, Any]] | None) -> tuple[str, ...]:
    if not tcs:
        return ()
    return tuple(str(tc.get("function", {}).get("name", "")) for tc in tcs if isinstance(tc, dict))


def _tool_error_signature(tool_msgs: list[dict[str, Any]]) -> str | None:
    if not tool_msgs:
        return None
    joined = "\n".join(t for m in tool_msgs if (t := _msg_text_content(m).strip()))
    if not joined:
        return None
    if any(m.get("isError") is True for m in tool_msgs) or _TOOL_ERROR_RE.search(joined):
        return _WS_RE.sub(" ", joined).strip()[:300]
    return None


def _tool_calls_similar(
    tcs_a: list[dict[str, Any]] | None,
    tcs_b: list[dict[str, Any]] | None,
) -> bool:
    if not tcs_a or not tcs_b or len(tcs_a) != len(tcs_b):
        return False
    for tc_a, tc_b in zip(tcs_a, tcs_b):
        fn_a = tc_a.get("function") if isinstance(tc_a, dict) else None
        fn_b = tc_b.get("function") if isinstance(tc_b, dict) else None
        if not isinstance(fn_a, dict) or not isinstance(fn_b, dict):
            return False
        name_a = str(fn_a.get("name", ""))
        name_b = str(fn_b.get("name", ""))
        if not name_a or name_a != name_b:
            return False
        raw_a = _parse_tc_args(fn_a.get("arguments", ""))
        raw_b = _parse_tc_args(fn_b.get("arguments", ""))
        if raw_a == raw_b:
            continue
        if not isinstance(raw_a, dict) or not isinstance(raw_b, dict):
            return False
        if name_a == "bash":
            if not all(isinstance(args.get("command"), str) for args in (raw_a, raw_b)):
                return False
            if any(raw_a.get(k) != raw_b.get(k) for k in (raw_a.keys() | raw_b.keys()) - {"command", "description"}):
                return False
            if _shell_key(raw_a["command"]) != _shell_key(raw_b["command"]):
                return False
            continue
        if raw_a.keys() != raw_b.keys():
            return False
        for k in raw_a:
            va, vb = raw_a[k], raw_b[k]
            if va == vb:
                continue
            if (
                k not in _NON_QUERY_KEYS
                and isinstance(va, str)
                and isinstance(vb, str)
                and min(len(va), len(vb)) >= 40
                and min(len(va), len(vb)) / max(len(va), len(vb)) >= 0.80
                and (va.startswith(vb) or vb.startswith(va))
            ):
                continue
            return False
    return True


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
    """Collapse consecutive identical, near-duplicate, or same-error tool loop cycles."""
    groups: list[tuple[list[dict[str, Any]] | None, str | None, list[dict[str, Any]]]] = []
    i = 0
    n = len(messages)
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = m.get("tool_calls")
            cycle = [m]
            tool_msgs: list[dict[str, Any]] = []
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                cycle.append(messages[j])
                tool_msgs.append(messages[j])
                j += 1
            err_sig = _tool_error_signature(tool_msgs)
            if tcs and groups and groups[-1][0] is not None:
                prev_tcs, prev_err, _ = groups[-1]
                same_err = (
                    err_sig is not None
                    and err_sig == prev_err
                    and _tc_names(prev_tcs) == _tc_names(tcs)
                )
                if (
                    same_err
                    or _tc_signature(prev_tcs) == _tc_signature(tcs)
                    or _tool_calls_similar(prev_tcs, tcs)
                ):
                    # Replace immediate duplicate/near-duplicate/same-error cycle with the latest one
                    groups[-1] = (tcs, err_sig, cycle)
                    i = j
                    continue
            groups.append((tcs, err_sig, cycle))
            i = j
        else:
            groups.append((None, None, [m]))
            i += 1
    flat: list[dict[str, Any]] = []
    for _, _, chunk in groups:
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


def _coerce_param(val: str, expected_type: str | None) -> Any:
    # _PARAM_RE already removed the template's single pair of delimiter newlines.
    # Whitespace in a string (for example, an edit tool's replacement) is data.
    if expected_type == "string":
        return val
    st = val.strip()
    if expected_type in ("integer", "number", "boolean", "array", "object") or (
        not expected_type and (st in ("true", "false", "null") or st.startswith(("{", "[")))
    ):
        try:
            return json.loads(st)
        except Exception:
            pass
    return val


_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


def _in_markdown_fence(intro: str) -> bool:
    """Return True only when a line-start CommonMark fenced code block is open in intro."""
    fence_ch = ""
    fence_len = 0
    for line in intro.splitlines(keepends=True):
        if not line.endswith(("\n", "\r")):
            continue
        stripped = line.rstrip("\r\n")
        if not fence_ch:
            m = _FENCE_OPEN_RE.match(stripped)
            if m:
                marks, info = m.groups()
                if marks[0] == "`" and "`" in info:
                    continue
                fence_ch = marks[0]
                fence_len = len(marks)
        else:
            close = re.match(r"^[ ]{0,3}(" + re.escape(fence_ch) + r"{3,})[ \t]*$", stripped)
            if close and len(close.group(1)) >= fence_len:
                fence_ch = ""
                fence_len = 0
    return bool(fence_ch)


def _open_backtick_run(text: str) -> int:
    """Return length of an unclosed CommonMark backtick span in the current paragraph."""
    para = re.split(r"\r?\n[ \t]*\r?\n", text)[-1]
    open_len = 0
    for m in re.finditer(r"`+", para):
        run_len = len(m.group(0))
        if open_len == 0:
            open_len = run_len
        elif run_len == open_len:
            open_len = 0
    return open_len


def _has_exact_backtick_run(text: str, length: int) -> bool:
    return any(len(m.group(0)) == length for m in re.finditer(r"`+", text))


def _is_inline_quoted_call(intro: str, batch: str) -> bool:
    """Return True when an unclosed backtick run in intro closes after the call batch."""
    open_len = _open_backtick_run(intro)
    if open_len <= 0:
        return False
    close_idx = batch.rfind("</tool_call>")
    tail = batch[close_idx + len("</tool_call>"):] if close_idx >= 0 else batch
    return _has_exact_backtick_run(tail, open_len)


def _parse_tool_batch(
    text: str, tools: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]] | None:
    """Return prose and complete calls, or None for a rejected tool batch."""
    if text.startswith("<function="):
        # Some generations omit the wrapper around a standalone function.
        start = 0
        batch = "<tool_call>" + text + "</tool_call>"
    else:
        if text.startswith(("{", "[", '"')):
            try:
                json.loads(text)
            except (ValueError, RecursionError):
                pass
            else:
                return text, []
        search_from = 0
        start = -1
        batch = ""
        while True:
            cand = text.find("<tool_call>", search_from)
            if cand < 0:
                return text, []
            intro = text[:cand]
            cand_batch = text[cand:]
            if _in_markdown_fence(intro) or _is_inline_quoted_call(intro, cand_batch):
                search_from = cand + len("<tool_call>")
                continue
            # The template can append calls directly to prose. Literal mentions
            # of the tag itself are ordinary answer text.
            if intro and "<function=" not in cand_batch and "</tool_call>" not in cand_batch:
                return text, []
            start = cand
            batch = cand_batch
            break

    functions = [tool.get("function", tool) for tool in tools]
    schemas = {fn["name"]: fn.get("parameters") or {} for fn in functions}
    calls = []
    pos = 0
    for block in _TOOL_CALL_BLOCK_RE.finditer(batch):
        if batch[pos:block.start()].strip():
            return None
        pos = block.end()
        # The template emits one function per tool_call. Parameter values may
        # contain arbitrary code, so only parse the known outer delimiters.
        fn = _FUNC_RE.fullmatch(block.group(1))
        if not fn or fn[1] not in schemas:
            return None
        name, body = fn.groups()
        schema = schemas[name]
        props = schema.get("properties", {})
        args = {}
        offset = 0
        for param in _PARAM_RE.finditer(body):
            key, value = param.groups()
            if body[offset:param.start()].strip() or key in args or "<parameter=" in value:
                return None
            offset = param.end()
            prop = props.get(key)
            val = _coerce_param(value, prop.get("type") if isinstance(prop, dict) else None)
            if isinstance(prop, dict):
                if isinstance(val, str):
                    if isinstance(prop.get("maxLength"), int) and len(val) > prop["maxLength"]:
                        return None
                    if isinstance(prop.get("minLength"), int) and len(val) < prop["minLength"]:
                        return None
                if isinstance(prop.get("enum"), list) and val not in prop["enum"]:
                    return None
            args[key] = val
        if body[offset:].strip() or not all(k in args for k in schema.get("required", [])):
            return None
        if (schema.get("additionalProperties") is False and not schema.get("patternProperties")
                and args.keys() - props.keys()):
            return None
        try:
            arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
        except (ValueError, RecursionError):
            return None
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    if not calls or batch[pos:].strip():
        return None
    return text[:start].strip(), calls


def _parse_model_output(
    raw_text: str,
    tools: list[dict[str, Any]] | None = None,
    thinking_prefilled: bool = False,
) -> tuple[str, str, list[dict[str, Any]] | None, bool]:
    """Separate the initial reasoning segment before looking for any tool calls."""
    text = raw_text.strip()
    reasoning = ""
    if thinking_prefilled or text.startswith("<think>"):
        reasoning, end, text = text.removeprefix("<think>").partition("</think>")
        reasoning = _SPECIAL_TOK_RE.sub("", reasoning).strip()
        if not end:
            if tools and ("<tool_call>" in reasoning or "<function=" in reasoning):
                reasoning = ""
            return "", reasoning, [], True
    text = text.strip()
    parsed = _parse_tool_batch(text, tools) if tools else (text, [])
    if parsed is None:
        # Never expose a rejected batch, even when generation hit the cap.
        return "", "", None, False
    content, calls = parsed
    return _SPECIAL_TOK_RE.sub("", content).strip(), reasoning, calls, False


def _is_duplicate_tool_call(
    cur_tcs: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> bool:
    """Compare with recent completed batches, breaking exact, near-duplicate, or 3x error streaks."""
    cur_sig = _tc_signature(cur_tcs)
    if not cur_sig:
        return False
    cur_names = _tc_names(cur_tcs)

    cycles: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    tool_buf: list[dict[str, Any]] = []
    for m in reversed(messages):
        if not isinstance(m, dict):
            break
        if m.get("role") == "tool":
            tool_buf.append(m)
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            prev_tcs = m["tool_calls"]
            tmsgs = list(reversed(tool_buf))
            results = {tm.get("tool_call_id") for tm in tmsgs}
            if not results or not all(tc.get("id") in results for tc in prev_tcs):
                break
            cycles.append((prev_tcs, tmsgs))
            tool_buf = []
            if len(cycles) >= 3:
                break
            continue
        break

    if not cycles:
        return False
    last_tcs, _ = cycles[0]
    if _tc_signature(last_tcs) == cur_sig or _tool_calls_similar(cur_tcs, last_tcs):
        return True

    if len(cycles) >= 3:
        sigs = [_tool_error_signature(tmsgs) for _, tmsgs in cycles[:3]]
        if sigs[0] is not None and all(s == sigs[0] for s in sigs) and all(
            _tc_names(ptcs) == cur_names for ptcs, _ in cycles[:3]
        ):
            return True
    return False


def _is_repeated_text(
    content: str,
    messages: list[dict[str, Any]],
    threshold: float = 0.85,
    min_len: int = 40,
) -> bool:
    """True when the assistant repeats substantively the same prose/intro text from earlier in the active user turn."""
    norm_cur = _WS_RE.sub(" ", content or "").strip()
    if len(norm_cur) < min_len:
        return False
    for m in reversed(messages):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "user":
            break
        if m.get("role") == "assistant":
            norm_prev = _WS_RE.sub(" ", _msg_text_content(m)).strip()
            if len(norm_prev) < min_len:
                continue
            # Bound quadratic fuzzy matching to short intros, never long code or logs.
            if norm_cur == norm_prev or (max(len(norm_cur), len(norm_prev)) <= 512 and
                    difflib.SequenceMatcher(None, norm_cur, norm_prev).ratio() >= threshold):
                return True
    return False


@dataclass(frozen=True)
class ChatRequest:
    messages: list[dict[str, Any]]
    model: str
    stream: bool
    max_tokens: int
    effort: str
    budget: int | None
    tools: list[dict[str, Any]] | None
    require_tool: bool
    guard_cjk: bool
    structured: bool
    sampling: SamplingConfig = SamplingConfig()


def _parse_num(req: dict[str, Any], key: str, default: float, lo: float, hi: float,
               *, gt_lo: bool = False) -> float:
    raw = req.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise InvalidRequest(f"{key} must be a number")
    val = float(raw)
    if val != val or val in (float("inf"), float("-inf")):
        raise InvalidRequest(f"{key} must be finite")
    if (val <= lo if gt_lo else val < lo) or val > hi:
        op = ">" if gt_lo else ">="
        raise InvalidRequest(f"{key} must satisfy {op} {lo} and <= {hi}")
    return val


def _parse_sampling(req: dict[str, Any]) -> SamplingConfig:
    temp = _parse_num(req, "temperature", 0.0, 0.0, 10.0)
    top_p = _parse_num(req, "top_p", 1.0, 0.0, 1.0, gt_lo=True)
    min_p = _parse_num(req, "min_p", 0.0, 0.0, 1.0)
    rep_pen = _parse_num(req, "repetition_penalty", 1.0, 0.5, 2.0)
    pres_pen = _parse_num(req, "presence_penalty", 0.0, -2.0, 2.0)
    raw_k = req.get("top_k")
    if raw_k is None:
        top_k = 0
    else:
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 0 or raw_k > VOCAB_SIZE:
            raise InvalidRequest(f"top_k must be an integer in [0, {VOCAB_SIZE}]")
        top_k = raw_k
    raw_seed = req.get("seed")
    if raw_seed is None:
        seed = None
    else:
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise InvalidRequest("seed must be a non-negative integer")
        seed = raw_seed
    no_cache = req.get("no_cache", False)
    if not isinstance(no_cache, bool):
        raise InvalidRequest("no_cache must be a boolean")
    return SamplingConfig(
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=rep_pen,
        presence_penalty=pres_pen,
        seed=seed,
        no_cache=no_cache,
    )


def _parse_request(req: Any, model_ids: list[str], configured_budget: int) -> ChatRequest:
    if not isinstance(req, dict):
        raise InvalidRequest("Expected a JSON object")
    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("messages must be a non-empty array")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            raise InvalidRequest("Invalid message or unsupported role")
        content = msg.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text"
                       and isinstance(part.get("text"), str)) for part in content):
                raise InvalidRequest("This engine supports text content only")
        elif content is not None and not isinstance(content, str):
            raise InvalidRequest("Invalid message content")
        if msg.get("tool_call_id") is not None and not isinstance(msg["tool_call_id"], str):
            raise InvalidRequest("tool_call_id must be a string")
        calls = msg.get("tool_calls")
        if calls is not None and (not isinstance(calls, list) or not all(
                isinstance(tc, dict) and isinstance(tc.get("function"), dict)
                and isinstance(tc.get("id", ""), str) for tc in calls)):
            raise InvalidRequest("Invalid tool_calls history")

    model = req.get("model") or model_ids[0]
    if model not in model_ids:
        raise InvalidRequest("Unknown model. See /v1/models for the available names")
    stream = req.get("stream", False)
    if not isinstance(stream, bool):
        raise InvalidRequest("stream must be a boolean")
    effort = _resolve_reasoning_effort(req)
    budget = _resolve_reasoning_budget(req, effort, configured_budget)
    limits = [req[k] for k in ("max_tokens", "max_completion_tokens") if req.get(k) is not None]
    if any(type(n) is not int or n <= 0 for n in limits):
        raise InvalidRequest("Token limits must be positive integers")
    max_tokens = min(limits, default=8192 if effort != "off" else 4096)

    tools = req.get("tools")
    if tools is not None and not isinstance(tools, list):
        raise InvalidRequest("tools must be an array")
    by_name = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or not name or name in by_name:
            raise InvalidRequest("Each tool needs a unique function name")
        schema = fn.get("parameters")
        if schema is not None:
            if not isinstance(schema, dict) or not isinstance(schema.get("properties", {}), dict):
                raise InvalidRequest("Tool parameters and properties must be objects")
            required = schema.get("required", [])
            if not isinstance(required, list) or not all(isinstance(k, str) for k in required):
                raise InvalidRequest("Tool required must be an array of property names")
        by_name[name] = tool
    choice = req.get("tool_choice")
    if choice == "none":
        tools = None
    elif isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(name, str) or name not in by_name:
            raise InvalidRequest("tool_choice must name a declared function")
        tools = [by_name[name]]
    elif choice not in (None, "auto", "required") or (choice == "required" and not tools):
        raise InvalidRequest("Invalid tool_choice")
    sampling = _parse_sampling(req)
    return ChatRequest(messages, model, stream, max_tokens, effort, budget, tools,
                       choice == "required" or isinstance(choice, dict),
                       req.get("logit_bias") is None and not req.get("allow_cjk"),
                       bool(req.get("response_format")),
                       sampling)


def _trailing_partial_prefix(text: str, targets: tuple[str, ...]) -> int:
    """Return length of longest trailing suffix in `text` that is a proper prefix of any target."""
    keep = 0
    max_probe = max((len(t) - 1 for t in targets), default=0)
    tail = text[-max_probe:] if max_probe > 0 else ""
    for k in range(1, len(tail) + 1):
        sub = tail[-k:]
        if any(t.startswith(sub) and sub != t for t in targets):
            keep = k
    return keep


def _trailing_incomplete_special(text: str) -> int:
    """Hold back an unfinished <|...|> tag or incomplete UTF-8 replacement char."""
    if text.endswith("\ufffd"):
        return len(text) - len(text.rstrip("\ufffd"))
    idx = text.rfind("<|")
    if idx >= 0 and "|>" not in text[idx:]:
        if len(text) - idx <= 32:
            return len(text) - idx
    return 0


class IncrementalStreamEmitter:
    """Split token-ID stream into live reasoning/content deltas and validated tool_calls."""

    def __init__(self, tok: Any, thinking_prefilled: bool,
                 tools: list[dict[str, Any]] | None, structured: bool,
                 buffer_all_content: bool = False) -> None:
        self.tok = tok
        self.tools = tools
        self.structured = structured
        self.buffer_all_content = buffer_all_content
        self.acc_ids: list[int] = []
        self._phase = "thinking" if thinking_prefilled else "init"
        self._dec_cursor = 0
        self._think_buf = ""
        self._content_buf = ""
        self._content_sent = 0
        self._buffering_tools = False
        self.emitted_any_prose = False
        self.emitted_role = False

    def _safe_new_text(self, final: bool) -> str:
        full = self.tok.decode(self.acc_ids, skip_special_tokens=False)
        if not final:
            while full.endswith("\ufffd"):
                full = full[:-1]
            hold = _trailing_incomplete_special(full)
            if hold:
                full = full[:-hold]
        if len(full) <= self._dec_cursor:
            return ""
        chunk = full[self._dec_cursor:]
        self._dec_cursor = len(full)
        return chunk

    def _emit_content_safe(self, final: bool) -> str:
        buf = self._content_buf
        if self.buffer_all_content:
            return ""
        if self._buffering_tools:
            return ""
        if not self.tools or self.structured:
            hold = 0 if final else max(
                _trailing_partial_prefix(buf, ("<|",)),
                _trailing_incomplete_special(buf),
            )
            limit = len(buf) - hold
            if limit <= self._content_sent:
                return ""
            raw = buf[self._content_sent:limit]
            self._content_sent = limit
            out = _SPECIAL_TOK_RE.sub("", raw)
            if out:
                self.emitted_any_prose = True
            return out

        # Check if an un-fenced tool batch starts in the unexamined buffer.
        json_wrapped = buf.lstrip().startswith(("{", "["))
        if not json_wrapped:
            best_idx = -1
            for tag in ("<tool_call>", "<function="):
                pos = self._content_sent
                while True:
                    idx = buf.find(tag, pos)
                    if idx < 0:
                        break
                    if not _in_markdown_fence(buf[:idx]):
                        if best_idx < 0 or idx < best_idx:
                            best_idx = idx
                        break
                    pos = idx + len(tag)
            if best_idx >= 0:
                if best_idx > self._content_sent:
                    raw = buf[self._content_sent:best_idx]
                    self._content_sent = best_idx
                    out = _SPECIAL_TOK_RE.sub("", raw)
                else:
                    out = ""
                self._buffering_tools = True
                if out:
                    self.emitted_any_prose = True
                return out

        if final:
            if len(buf) <= self._content_sent:
                return ""
            raw = buf[self._content_sent:]
            self._content_sent = len(buf)
            out = _SPECIAL_TOK_RE.sub("", raw)
            if out:
                self.emitted_any_prose = True
            return out

        hold = max(
            _trailing_partial_prefix(buf, ("<tool_call>", "<function=", "<|")),
            _trailing_incomplete_special(buf),
        )
        limit = len(buf) - hold
        if limit <= self._content_sent:
            return ""
        raw = buf[self._content_sent:limit]
        self._content_sent = limit
        out = _SPECIAL_TOK_RE.sub("", raw)
        if out:
            self.emitted_any_prose = True
        return out

    def flush_buffered_prose(self) -> str:
        """Release held-back text when parsing confirms it contained no tool call."""
        if not self._buffering_tools:
            return ""
        self._buffering_tools = False
        if len(self._content_buf) <= self._content_sent:
            return ""
        raw = self._content_buf[self._content_sent:]
        self._content_sent = len(self._content_buf)
        out = _SPECIAL_TOK_RE.sub("", raw)
        if out:
            self.emitted_any_prose = True
        return out

    def push(self, token_ids: list[int], final: bool = False) -> list[dict[str, Any]]:
        if token_ids:
            self.acc_ids.extend(token_ids)
        delta_raw = self._safe_new_text(final)
        deltas: list[dict[str, Any]] = []
        r_out = ""
        c_out = ""

        if self._phase == "init":
            self._think_buf += delta_raw
            stripped = self._think_buf.lstrip()
            if stripped.startswith("<think>"):
                self._think_buf = stripped[len("<think>"):]
                self._phase = "thinking"
            elif final or (stripped and not "<think>".startswith(stripped)):
                self._content_buf = self._think_buf
                self._think_buf = ""
                self._phase = "content"
        elif self._phase == "thinking":
            self._think_buf += delta_raw
        else:
            self._content_buf += delta_raw

        if self._phase == "thinking":
            end_idx = self._think_buf.find("</think>")
            if end_idx >= 0:
                r_part = _SPECIAL_TOK_RE.sub("", self._think_buf[:end_idx])
                r_out += r_part
                rest = self._think_buf[end_idx + len("</think>"):].lstrip()
                self._think_buf = ""
                self._phase = "content"
                self._content_buf += rest
            elif final:
                r_out += _SPECIAL_TOK_RE.sub("", self._think_buf)
                self._think_buf = ""
            else:
                hold = max(
                    _trailing_partial_prefix(self._think_buf, ("</think>", "<|")),
                    _trailing_incomplete_special(self._think_buf),
                )
                safe_len = len(self._think_buf) - hold
                if safe_len > 0:
                    r_out += _SPECIAL_TOK_RE.sub("", self._think_buf[:safe_len])
                    self._think_buf = self._think_buf[safe_len:]

        if self._phase == "content":
            c_out += self._emit_content_safe(final)

        if r_out or c_out:
            d: dict[str, Any] = {}
            if not self.emitted_role:
                d["role"] = "assistant"
                self.emitted_role = True
            if r_out:
                d["reasoning_content"] = r_out
            if c_out:
                d["content"] = c_out
            deltas.append(d)
        return deltas


def _engine_supports_sampling(engine: Any) -> bool:
    return isinstance(engine, Qwen4Engine) or getattr(engine, "supports_sampling", False) is True


def _engine_supports_streaming(engine: Any) -> bool:
    return isinstance(engine, Qwen4Engine) or getattr(engine, "supports_streaming", False) is True


def _generate_reply(engine: Any, chat: ChatRequest):
    """Every candidate passes the same checks. All guards share one retry."""
    normalized = _normalize_messages(chat.messages)
    messages = normalized
    use_sampling = _engine_supports_sampling(engine)
    native_cjk = bool(getattr(engine, "native_cjk_mask", False))
    ban_cjk = bool(chat.guard_cjk and not _has_cjk(_messages_text(chat.messages)))

    for attempt in range(2):
        if use_sampling:
            raw, p_toks, c_toks = engine.generate(
                messages, max_tokens=chat.max_tokens, tools=chat.tools,
                effort=chat.effort, budget=chat.budget,
                sampling=chat.sampling, ban_cjk=ban_cjk and native_cjk)
        else:
            raw, p_toks, c_toks = engine.generate(
                messages, max_tokens=chat.max_tokens, tools=chat.tools,
                effort=chat.effort, budget=chat.budget)
        content, reasoning, calls, unclosed = _parse_model_output(raw, chat.tools, chat.effort != "off")
        if unclosed or c_toks >= chat.max_tokens:
            # There may be an incomplete second function after an otherwise valid first one.
            return content, reasoning, [], "length", p_toks, c_toks

        notes = []
        if calls is None:
            notes.append("The previous tool batch was malformed and no calls were sent. "
                         "Regenerate the entire batch using only the listed functions and arguments. "
                         "Put one function per <tool_call> block, close each tag exactly once "
                         "and end immediately after the last </tool_call>.")
        elif calls and _is_duplicate_tool_call(calls, chat.messages):
            notes.append("The previous tool batch already has results. Avoid repeating it with changes "
                         "only to comments or temporary filenames. Use the results or try a different step.")
        elif not calls and chat.require_tool:
            notes.append("Call a function from the supplied list using the tool_call format.")
        elif not calls and _action_only(content, chat.tools, chat.structured):
            notes.append("You announced an action without a tool call. If authorized and needed, call "
                         "the appropriate tool. Otherwise give the answer or explain the blocker.")
        elif not calls and not chat.structured and _is_repeated_text(content, chat.messages):
            notes.append("You repeated an earlier message. Advance the task or give your final answer.")

        stalled = bool(notes)
        if chat.guard_cjk and _cjk_leak(content, reasoning, chat.messages):
            notes.append("Reply in the user's language without stray Chinese, Japanese or Korean characters.")
        if not notes or attempt:
            if stalled:
                if chat.require_tool:
                    raise ToolChoiceError("No usable required tool call after retry")
                if calls is None:
                    content = ("El modelo no pudo generar una llamada válida tras el reintento. "
                               "No se ejecutó ninguna herramienta.")
                else:
                    content = "El modelo repitió una acción o un mensaje. No se ejecutó ningún comando nuevo."
                reasoning, calls = "", []
            return content, reasoning, calls, "tool_calls" if calls else "stop", p_toks, c_toks

        # Never turn a generated instruction into part of a user's message or a tool result.
        messages = [*normalized, {"role": "system", "content": " ".join(notes)}]
        sys.stderr.write("[qwen4_fast_server] Retrying guarded completion once\n")


def make_handler(engine: Qwen4Engine, model_ids: list[str],
                 configured_reasoning_budget: int = DEFAULT_REASONING_BUDGET):
    # Only one model worker exists. Keep large histories out of the tokenizer
    # and REQ encoder while another request is being processed.
    worker = threading.Lock()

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
                alive = engine.is_alive()
                self._send_json(200 if alive else 503, {"status": "ok" if alive else "unavailable",
                                                       "engine": "qwen4_fast_iq"})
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
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    raise InvalidRequest("Expected a non-empty JSON body")
                if length > MAX_BODY_BYTES:
                    self._send_json(413, {"error": {"message": "Request body exceeds 32 MiB",
                                                    "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise InvalidRequest("Incomplete request body")
                req = json.loads(raw.decode("utf-8"))
                chat = _parse_request(req, model_ids, configured_reasoning_budget)
            except (ValueError, RecursionError) as exc:
                msg = str(exc) if isinstance(exc, InvalidRequest) else "Invalid JSON or Content-Length"
                self._send_json(400, {"error": {"message": msg, "type": "invalid_request_error"}})
                return

            if req.get("presence_penalty") is not None and not _engine_supports_sampling(engine):
                sys.stderr.write("[qwen4_fast_server] presence_penalty ignored (greedy engine; effective 0.0)\n")

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            model_name, stream = chat.model, chat.stream

            if stream and _engine_supports_streaming(engine) and not chat.require_tool:
                native_cjk = bool(getattr(engine, "native_cjk_mask", False))
                ban_cjk = bool(chat.guard_cjk and not _has_cjk(_messages_text(chat.messages)))
                normalized = _normalize_messages(chat.messages)
                headers_sent = False
                write_failed = False
                try:
                    with worker:
                        if hasattr(engine, "prepare_prompt"):
                            engine.prepare_prompt(
                                normalized, max_tokens=chat.max_tokens,
                                tools=chat.tools, effort=chat.effort, sampling=chat.sampling)

                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-Accel-Buffering", "no")
                        self.end_headers()
                        headers_sent = True

                        cancel_event = threading.Event()
                        active_req_id: list[int | None] = [None]

                        def write_sse(raw_bytes: bytes) -> bool:
                            nonlocal write_failed
                            if write_failed:
                                return False
                            try:
                                self.wfile.write(raw_bytes)
                                self.wfile.flush()
                                return True
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                write_failed = True
                                cancel_event.set()
                                if active_req_id[0] is not None:
                                    engine.cancel(active_req_id[0])
                                return False

                        def emit_chunk(delta: dict[str, Any], finish: str | None = None,
                                       usage: dict[str, int] | None = None) -> bool:
                            frame: dict[str, Any] = {
                                "id": cid, "object": "chat.completion.chunk",
                                "created": created, "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                            }
                            if usage is not None:
                                frame["usage"] = usage
                            return write_sse(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))

                        def run_attempt(msgs: list[dict[str, Any]], buffer_all: bool):
                            emitter = IncrementalStreamEmitter(
                                engine.tok, chat.effort != "off", chat.tools,
                                chat.structured, buffer_all_content=buffer_all)

                            def on_prog(done: int, total: int) -> None:
                                if not cancel_event.is_set():
                                    write_sse(f": prefill {done}/{total}\n\n".encode("utf-8"))

                            def on_ids(chunk: list[int]) -> None:
                                for d in emitter.push(chunk, final=False):
                                    if not emit_chunk(d):
                                        break

                            def on_rid(rid: int) -> None:
                                active_req_id[0] = rid

                            raw_out, p_toks, c_toks, eng_finish = engine.generate_stream(
                                msgs, max_tokens=chat.max_tokens, tools=chat.tools,
                                effort=chat.effort, budget=chat.budget,
                                sampling=chat.sampling, ban_cjk=ban_cjk and native_cjk,
                                cancel_event=cancel_event,
                                on_chunk_ids=None if buffer_all else on_ids,
                                on_progress=on_prog, on_req_id=on_rid)
                            if not buffer_all:
                                for d in emitter.push([], final=True):
                                    emit_chunk(d)
                            return raw_out, p_toks, c_toks, eng_finish, emitter

                        raw_out, p_toks, c_toks, eng_finish, emitter = run_attempt(normalized, buffer_all=False)
                        if cancel_event.is_set() or eng_finish == "cancelled" or write_failed:
                            return

                        content, reasoning, calls, unclosed = _parse_model_output(
                            raw_out, chat.tools, chat.effort != "off")
                        final_calls = calls
                        final_reason = "length" if (unclosed or c_toks >= chat.max_tokens) else None

                        if final_reason is None:
                            notes = []
                            if calls is None:
                                notes.append("The previous tool batch was malformed and no calls were sent. "
                                             "Regenerate the entire batch using only the listed functions and arguments. "
                                             "Put one function per <tool_call> block, close each tag exactly once "
                                             "and end immediately after the last </tool_call>.")
                            elif calls and _is_duplicate_tool_call(calls, chat.messages):
                                notes.append("The previous tool batch already has results. Avoid repeating it with changes "
                                             "only to comments or temporary filenames. Use the results or try a different step.")
                            elif not calls and _action_only(content, chat.tools, chat.structured):
                                notes.append("You announced an action without a tool call. If authorized and needed, call "
                                             "the appropriate tool. Otherwise give the answer or explain the blocker.")
                            elif not calls and not chat.structured and _is_repeated_text(content, chat.messages):
                                notes.append("You repeated an earlier message. Advance the task or give your final answer.")
                            if chat.guard_cjk and _cjk_leak(content, reasoning, chat.messages):
                                notes.append("Reply in the user's language without stray Chinese, Japanese or Korean characters.")

                            if notes:
                                sys.stderr.write("[qwen4_fast_server] Retrying guarded streaming completion once\n")
                                retry_msgs = [*normalized, {"role": "system", "content": " ".join(notes)}]
                                raw2, p2, c2, eng_fin2, _ = run_attempt(retry_msgs, buffer_all=True)
                                if cancel_event.is_set() or eng_fin2 == "cancelled" or write_failed:
                                    return
                                p_toks, c_toks = p2, c2
                                c_txt2, _, calls2, unc2 = _parse_model_output(raw2, chat.tools, chat.effort != "off")
                                if unc2 or c2 >= chat.max_tokens:
                                    final_calls = []
                                    final_reason = "length"
                                else:
                                    stalled2 = (
                                        calls2 is None
                                        or (bool(calls2) and _is_duplicate_tool_call(calls2, chat.messages))
                                        or (not calls2 and _action_only(c_txt2, chat.tools, chat.structured))
                                        or (not calls2 and not chat.structured and _is_repeated_text(c_txt2, chat.messages))
                                    )
                                    if stalled2:
                                        msg_fb = (
                                            "El modelo no pudo generar una llamada válida tras el reintento. "
                                            "No se ejecutó ninguna herramienta."
                                            if calls2 is None else
                                            "El modelo repitió una acción o un mensaje. No se ejecutó ningún comando nuevo."
                                        )
                                        delta_fb: dict[str, Any] = {"content": ("\n\n" + msg_fb) if emitter.emitted_any_prose else msg_fb}
                                        if not emitter.emitted_role:
                                            delta_fb["role"] = "assistant"
                                            emitter.emitted_role = True
                                        emit_chunk(delta_fb)
                                        final_calls = []
                                        final_reason = "stop"
                                    elif calls2:
                                        final_calls = calls2
                                        final_reason = "tool_calls"
                                    else:
                                        if c_txt2 or not emitter.emitted_role:
                                            delta_c2: dict[str, Any] = {"content": c_txt2}
                                            if not emitter.emitted_role:
                                                delta_c2["role"] = "assistant"
                                                emitter.emitted_role = True
                                            emit_chunk(delta_c2)
                                        final_calls = []
                                        final_reason = "stop"
                            else:
                                if not calls and emitter._buffering_tools:
                                    rem = emitter.flush_buffered_prose()
                                    if rem:
                                        rem_delta: dict[str, Any] = {"content": rem}
                                        if not emitter.emitted_role:
                                            rem_delta["role"] = "assistant"
                                            emitter.emitted_role = True
                                        emit_chunk(rem_delta)
                                final_reason = "tool_calls" if calls else "stop"

                        if final_calls:
                            stream_tcs = [
                                {
                                    "index": idx,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": tc["function"],
                                }
                                for idx, tc in enumerate(final_calls)
                            ]
                            tc_delta: dict[str, Any] = {"tool_calls": stream_tcs}
                            if not emitter.emitted_role:
                                tc_delta["role"] = "assistant"
                                emitter.emitted_role = True
                            emit_chunk(tc_delta)
                        elif not emitter.emitted_role:
                            emit_chunk({"role": "assistant", "content": ""})
                            emitter.emitted_role = True

                        emit_chunk(
                            {},
                            finish=final_reason or "stop",
                            usage={
                                "prompt_tokens": p_toks,
                                "completion_tokens": c_toks,
                                "total_tokens": p_toks + c_toks,
                            },
                        )
                        write_sse(b"data: [DONE]\n\n")
                        return
                except InvalidRequest as exc:
                    if not headers_sent and not write_failed:
                        code = "context_length_exceeded" if isinstance(exc, ContextLimit) else "invalid_request"
                        self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error", "code": code}})
                    return
                except (OSError, RuntimeError, ValueError, RecursionError) as exc:
                    sys.stderr.write(f"[qwen4_fast_server] Streaming generation failed: {exc}\n")
                    if not headers_sent and not write_failed:
                        try:
                            self._send_json(503, {"error": {"message": "Generation failed", "type": "server_error"}})
                        except OSError:
                            pass
                    return

            try:
                with worker:
                    content, reasoning, tool_calls, finish_reason, p_toks, c_toks = _generate_reply(engine, chat)
            except InvalidRequest as exc:
                code = "context_length_exceeded" if isinstance(exc, ContextLimit) else "invalid_request"
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error", "code": code}})
                return
            except ToolChoiceError as exc:
                self._send_json(422, {"error": {"message": str(exc), "type": "tool_choice_error"}})
                return
            except (OSError, RuntimeError, ValueError, RecursionError) as exc:
                sys.stderr.write(f"[qwen4_fast_server] Generation failed: {exc}\n")
                self._send_json(503, {"error": {"message": "Generation failed", "type": "server_error"}})
                return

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
    ap.add_argument("--ple-io", choices=("uva", "mmap"), default="uva",
                    help="PLE table host placement: uva (pinned 11.5 GiB) or mmap (OS page cache)")
    ap.add_argument("--dflash", default=os.environ.get("QWEN4_DFLASH", f"{_models}/dflash2_q4.q4iq"))
    ap.add_argument("--df-vocab", type=int, default=0,
                    help="limit DFlash2 LM-head scan rows (0 = full vocab)")
    ap.add_argument("--tokenizer", default=os.environ.get("QWEN4_TOKENIZER", f"{_models}/q4tok/tokenizer-compat"))
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--kv", choices=("bf16", "int8", "int4"), default="int8")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="disable reuse of the previous request's exact token prefix")
    ap.add_argument("--prefix-cache-min-tokens", type=int, default=4096,
                    help="shield cached sessions >= N tokens from eviction by shorter probes (0 disables)")
    ap.add_argument("--reasoning-budget-tokens", type=int, default=DEFAULT_REASONING_BUDGET,
                    help="default <think> budget per request (0: no budget); a request's own "
                         "reasoning_budget_tokens/thinking_token_budget/thinking_budget wins")
    args = ap.parse_args()

    if args.max_seq <= 0 or args.reasoning_budget_tokens < 0 or args.prefix_cache_min_tokens < 0 or args.df_vocab < 0:
        ap.error("--max-seq must be positive and budgets/limits non-negative")
    model_ids = ["qwen4-35b-a3b-obliterated", "qwen4-35b-a3b"]
    # Listen before loading the model. With SO_REUSEADDR, bind alone can
    # succeed for two concurrent launches. Dispatch starts at serve_forever.
    with http.server.ThreadingHTTPServer((args.host, args.port), None) as srv:
        eng = Qwen4Engine(args.bin, args.model, args.ple, args.dflash, args.tokenizer,
                          max_seq=args.max_seq, kv=args.kv, prefix_cache=not args.no_prefix_cache,
                          prefix_cache_min_tokens=args.prefix_cache_min_tokens,
                          ple_io=args.ple_io, df_vocab=args.df_vocab)
        try:
            srv.RequestHandlerClass = make_handler(eng, model_ids, args.reasoning_budget_tokens)
            print(f"[qwen4_fast_server] Listening on http://{args.host}:{srv.server_port}", flush=True)
            srv.serve_forever()
        finally:
            eng.close()


if __name__ == "__main__":
    main()
