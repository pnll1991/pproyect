"""serve/test_qwen4_fast_server.py - reasoning budget + CJK leak guard of the Qwen4 wrapper.

Ported from Sharker's Strata production setup (x.com/Sharker/status/2130712317155242135):
a `reasoning_budget_tokens: 8192` clean <think> close (no 30K-60K token monologues) and
zero CJK leakage in Spanish. qwen4_fast_iq uses greedy decoding, so the budget close is a
prompt+partial continuation and the CJK ban is a one-steering-retry; the sampler-level
logit_bias ban Strata wrappers apply is NOT possible here (see docs/QWEN4-STRATA-NOTES.md).

No GPU, no model: the engine REQ is faked with a scripted run_ids.

    python -m unittest serve.test_qwen4_fast_server -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.qwen4_fast_server import (  # noqa: E402
    _cjk_leak,
    _collapse_duplicate_tool_cycles,
    _generate_with_budget,
    _has_cjk,
    _is_duplicate_tool_call,
    _is_repeated_text,
    _messages_text,
    _resolve_reasoning_budget,
)

THINK_END = 248069
EOS = 248046
STOP = {EOS, 248044}


class FakeRun:
    """run_ids(ids, max_new) with scripted replies; records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, ids, max_new):
        self.calls.append((list(ids), max_new))
        return list(self.replies.pop(0))


class Budget(unittest.TestCase):
    def test_names_and_precedence(self):
        self.assertEqual(_resolve_reasoning_budget({}, "high"), 8192)
        self.assertEqual(_resolve_reasoning_budget({"reasoning_budget_tokens": 100}, "high"), 100)
        self.assertEqual(_resolve_reasoning_budget({"thinking_token_budget": 200}, "high"), 200)
        self.assertEqual(_resolve_reasoning_budget({"thinking_budget": 300}, "high"), 300)
        self.assertEqual(_resolve_reasoning_budget({"thinking_budget_tokens": 400}, "high"), 400)
        both = {"thinking_budget": 300, "reasoning_budget_tokens": 100}
        self.assertEqual(_resolve_reasoning_budget(both, "high"), 100)

    def test_zero_means_no_budget_and_null_hides_nothing(self):
        self.assertIsNone(_resolve_reasoning_budget({"reasoning_budget_tokens": 0}, "high"))
        req = {"reasoning_budget_tokens": None, "thinking_budget": 512}
        self.assertEqual(_resolve_reasoning_budget(req, "high"), 512)

    def test_off_has_no_budget_and_garbage_is_an_error(self):
        self.assertIsNone(_resolve_reasoning_budget({"reasoning_budget_tokens": 100}, "off"))
        self.assertEqual(_resolve_reasoning_budget({"reasoning_budget_tokens": 100.0}, "high"), 100)
        for bad in ("mucho", True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _resolve_reasoning_budget({"reasoning_budget_tokens": bad}, "high")


class GenerateWithBudget(unittest.TestCase):
    PROMPT = [10, 11, 12]

    def test_no_budget_is_one_call(self):
        run = FakeRun([[1, 2, EOS]])
        out, closed = _generate_with_budget(run, self.PROMPT, 100, None, STOP, THINK_END)
        self.assertEqual((out, closed), ([1, 2, EOS], False))
        self.assertEqual(run.calls, [(self.PROMPT, 100)])

    def test_budget_not_below_max_is_one_call(self):
        run = FakeRun([[1] * 50])
        out, _ = _generate_with_budget(run, self.PROMPT, 50, 50, STOP, THINK_END)
        self.assertEqual(run.calls, [(self.PROMPT, 50)])
        self.assertEqual(len(out), 50)

    def test_engine_stopping_before_budget_is_one_call(self):
        run = FakeRun([[7, 8, EOS]])
        out, closed = _generate_with_budget(run, self.PROMPT, 1000, 10, STOP, THINK_END)
        self.assertEqual((out, closed), ([7, 8, EOS], False))
        self.assertEqual(len(run.calls), 1)

    def test_open_think_at_budget_gets_clean_close_then_continues(self):
        run = FakeRun([[1, 2, 3, 4], [9, 9, EOS]])
        out, closed = _generate_with_budget(run, self.PROMPT, 100, 4, STOP, THINK_END)
        self.assertTrue(closed)
        self.assertEqual(run.calls[1][0], self.PROMPT + [1, 2, 3, 4, THINK_END])
        self.assertEqual(run.calls[1][1], 95)  # the injected </think> uses one output slot
        self.assertEqual(out, [1, 2, 3, 4, THINK_END, 9, 9, EOS])

    def test_closed_think_at_budget_continues_without_injection(self):
        run = FakeRun([[1, THINK_END, 5, 6], [9, EOS]])
        out, closed = _generate_with_budget(run, self.PROMPT, 100, 4, STOP, THINK_END)
        self.assertFalse(closed)
        self.assertEqual(run.calls[1][0], self.PROMPT + [1, THINK_END, 5, 6])
        self.assertEqual(out, [1, THINK_END, 5, 6, 9, EOS])


class CjkGuard(unittest.TestCase):
    def test_spanish_latin_is_not_cjk(self):
        for text in ("El niño pagó 10 €, ¿a qué hora?", "¡Claro! Árbol, pingüino, cigüeña.",
                     "codigo y 中文 en una pregunta", ""):
            with self.subTest(text=text[:12]):
                self.assertEqual(_has_cjk(text), text == "codigo y 中文 en una pregunta")

    def test_leak_only_when_conversation_has_no_cjk(self):
        es = [{"role": "user", "content": "Explicá el bug en español"}]
        self.assertTrue(_cjk_leak("La respuesta es 这是错的 pero sigue", "", es))
        self.assertTrue(_cjk_leak("", "pensando en 한국어", es))
        asking = [{"role": "user", "content": "Traducí 这个 al español"}]
        self.assertFalse(_cjk_leak("esto es 这个", "", asking))
        parts = [{"role": "user", "content": [{"type": "text", "text": "hola"}, {"type": "image_url"}]}]
        self.assertIn("hola", _messages_text(parts))


class HandlerGuard(unittest.TestCase):
    """End-to-end handler checks with a duck-typed fake engine over real HTTP."""

    def _serve(self, engine):
        import http.server
        import threading

        from serve.qwen4_fast_server import make_handler

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, ["qwen4-35b-a3b"]))
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def _cleanup():
            srv.shutdown()
            srv.server_close()

        self.addCleanup(_cleanup)
        return srv.server_address[1]

    def _post(self, port, payload):
        import http.client
        import json as _json

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", _json.dumps(payload),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.status, _json.loads(resp.read().decode() or "{}")
        conn.close()
        return body

    def test_cjk_reply_is_retried_once_and_clean_reply_returned(self):
        class FakeEngine:
            def __init__(self):
                self.calls = 0

            def generate(self, messages, max_tokens=8192, tools=None, effort="high", budget=None):
                self.calls += 1
                text = "<think>ok</think>你好 mundo" if self.calls == 1 else "<think>ok</think>Hola mundo"
                return text, 10, 5

        eng = FakeEngine()
        port = self._serve(eng)
        status, body = self._post(port, {
            "messages": [{"role": "user", "content": "Saludá en español"}],
            "max_tokens": 100,
        })
        self.assertEqual(status, 200)
        self.assertEqual(eng.calls, 2)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hola mundo")

    def test_invalid_budget_is_a_400_before_any_generation(self):
        class FakeEngine:
            def __init__(self):
                self.calls = 0

            def generate(self, *args, **kwargs):
                self.calls += 1
                return "", 0, 0

        eng = FakeEngine()
        port = self._serve(eng)
        status, _ = self._post(port, {
            "messages": [{"role": "user", "content": "Hola"}],
            "reasoning_budget_tokens": "mucho",
        })
        self.assertEqual(status, 400)
        self.assertEqual(eng.calls, 0)

    def test_action_without_call_retries_with_tools(self):
        class Engine:
            calls = 0

            def generate(self, messages, tools=None, **kwargs):
                self.calls += 1
                assert tools
                text = "<think>ok</think>Voy a copiar el archivo."
                if self.calls == 2:
                    text += "<tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call>"
                return text, 20, 15

        engine = Engine()
        status, body = self._post(self._serve(engine), {
            "messages": [{"role": "user", "content": "Verificá la carpeta primero"}],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(engine.calls, 2)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")

    def test_new_command_with_repeated_intro(self):
        intro = "Voy a copiar las DLL necesarias para completar la instalación."
        class Engine:
            calls = 0

            def generate(self, messages, **kwargs):
                self.calls += 1
                return (f"<think>ok</think>{intro}<tool_call><function=bash>"
                        "<parameter=command>cp lib2.dll target/</parameter></function></tool_call>", 20, 15)

        engine = Engine()
        status, body = self._post(self._serve(engine), {
            "messages": [{"role": "user", "content": "Copialas"},
                         {"role": "assistant", "content": intro, "tool_calls": [{
                             "id": "a", "type": "function", "function": {"name": "bash",
                             "arguments": {"command": "cp lib1.dll target/"}}}]},
                         {"role": "tool", "tool_call_id": "a", "content": "OK"}],
            "tools": [{"type": "function", "function": {"name": "bash"}}],
        })
        self.assertEqual(status, 200)
        self.assertEqual(engine.calls, 1)
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")

    def test_near_duplicate_bash_loop_triggers_steering_and_clean_stop(self):
        intro = "DataNodes tiene el formulario pero el POST da 404. Voy a **reparar el archivo español** y revisar el HTML."
        cmd_prev = (
            "# Verificar si hay un enlace de descarga directa en la página\n"
            "curl -sL https://datanodes.to/abc -o /tmp/dn-page3.html && grep -i form /tmp/dn-page3.html"
        )
        cmd_loop = (
            "# Verificar si hay un enlace de descarga directa en la página\n"
            "# DataNodes puede requerir un token de sesión específico\n"
            "curl -sL https://datanodes.to/abc -o /tmp/dn-page4.html && grep -i form /tmp/dn-page4.html"
        )

        class FakeEngine:
            def __init__(self):
                self.calls = 0

            def generate(self, messages, max_tokens=8192, tools=None, effort="high", budget=None):
                self.calls += 1
                if self.calls <= 2:
                    return (
                        f"<think>retrying</think>{intro}"
                        f"<tool_call><function=bash><parameter=command>{cmd_loop}</parameter></function></tool_call>",
                        20,
                        15,
                    )
                return "<think>done</think>No pude descargar el archivo porque DataNodes devolvió 404.", 20, 12

        eng = FakeEngine()
        port = self._serve(eng)
        status, body = self._post(port, {
            "messages": [
                {"role": "user", "content": "Bajá el archivo"},
                {
                    "role": "assistant",
                    "content": intro,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": f'{{"command": {cmd_prev!r}}}'.replace("'", '"')},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "404 Not Found"},
            ],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}],
            "max_tokens": 512,
        })
        self.assertEqual(status, 200)
        self.assertEqual(eng.calls, 2)
        msg = body["choices"][0]["message"]
        self.assertNotIn("tool_calls", msg)
        self.assertIn("No se ejecutó", msg["content"])


class SmartLoopGuard(unittest.TestCase):
    def _bash_tc(self, cmd: str):
        import json as _json
        return [{"id": "call_x", "type": "function", "function": {"name": "bash", "arguments": _json.dumps({"command": cmd})}}]

    def test_dn_page3_vs_dn_page4_with_extra_comments_is_near_duplicate(self):
        cmd3 = (
            "# Verificar si hay un enlace de descarga directa en la página\n"
            "curl -sL 'https://datanodes.to/file' -o /tmp/dn-page3.html && grep -i action /tmp/dn-page3.html"
        )
        cmd4 = (
            "# Verificar si hay un enlace de descarga directa en la página\n"
            "# DataNodes puede requerir un token de sesión específico\n"
            "curl -sL 'https://datanodes.to/file' -o /tmp/dn-page4.html && grep -i action /tmp/dn-page4.html"
        )
        msgs = [
            {"role": "user", "content": "Descargá el archivo"},
            {"role": "assistant", "content": "Probando", "tool_calls": self._bash_tc(cmd3)},
            {"role": "tool", "tool_call_id": "call_x", "content": "404"},
        ]
        self.assertTrue(_is_duplicate_tool_call(self._bash_tc(cmd4), msgs))

    def test_fuzzy_similarity_and_non_duplicates(self):
        cmd_a = "curl -sL https://example.com/api/v1/items --max-time 10 -o /tmp/out1.json"
        cmd_b = "curl -sSL https://example.com/api/v1/items --max-time 15 -o /tmp/out2.json"
        cmd_diff = "ls -la /var/log/nginx && systemctl status nginx"
        msgs = [
            {"role": "user", "content": "Check"},
            {"role": "assistant", "content": "", "tool_calls": self._bash_tc(cmd_a)},
            {"role": "tool", "tool_call_id": "call_x", "content": "err"},
        ]
        self.assertTrue(_is_duplicate_tool_call(self._bash_tc(cmd_b), msgs))
        self.assertFalse(_is_duplicate_tool_call(self._bash_tc(cmd_diff), msgs))

    def test_pagination_read_is_not_flagged_as_duplicate(self):
        tc1 = [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "/tmp/a.py", "offset": 1, "limit": 100}'}}]
        tc2 = [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"path": "/tmp/a.py", "offset": 101, "limit": 100}'}}]
        msgs = [
            {"role": "user", "content": "Read file"},
            {"role": "assistant", "content": "", "tool_calls": tc1},
            {"role": "tool", "tool_call_id": "c1", "content": "..."},
        ]
        self.assertFalse(_is_duplicate_tool_call(tc2, msgs))

    def test_repeated_text_detection_and_turn_boundary(self):
        intro = "DataNodes tiene el formulario pero el POST da 404. Voy a **reparar el archivo español** ahora."
        msgs = [
            {"role": "user", "content": "Primer turno"},
            {"role": "assistant", "content": intro},
            {"role": "user", "content": "Segundo turno"},
            {"role": "assistant", "content": "Voy a revisar otra cosa distinta primero."},
        ]
        self.assertFalse(_is_repeated_text(intro, msgs))
        msgs.append({"role": "assistant", "content": intro})
        self.assertTrue(_is_repeated_text(intro, msgs))
        self.assertFalse(_is_repeated_text("Corto", msgs))

    def test_collapse_near_duplicate_cycles_keeps_latest(self):
        msgs = [
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "try 3", "tool_calls": self._bash_tc("curl https://x/a -o /tmp/dn-page3.html")},
            {"role": "tool", "tool_call_id": "call_x", "content": "404-3"},
            {"role": "assistant", "content": "try 4", "tool_calls": self._bash_tc("# note\ncurl https://x/a -o /tmp/dn-page4.html")},
            {"role": "tool", "tool_call_id": "call_x", "content": "404-4"},
        ]
        collapsed = _collapse_duplicate_tool_cycles(msgs)
        self.assertEqual(len(collapsed), 3)
        self.assertEqual(collapsed[1]["content"], "try 4")
        self.assertEqual(collapsed[2]["content"], "404-4")


class StreamingAndSamplingServerTests(unittest.TestCase):
    class ByteTok:
        SPECIAL = {
            248044: "<|im_end|>",
            248046: "<|endoftext|>",
            248068: "<think>",
            248069: "</think>",
        }

        def encode_bytes(self, text: str) -> list[int]:
            return list(text.encode("utf-8"))

        def decode(self, ids, skip_special_tokens=False):
            buf = bytearray()
            parts = []
            for tid in ids:
                if tid in self.SPECIAL:
                    if buf:
                        parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    if not skip_special_tokens:
                        parts.append(self.SPECIAL[tid])
                elif 0 <= tid <= 255:
                    buf.append(tid)
                else:
                    if buf:
                        parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    parts.append(f"<tok:{tid}>")
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(parts)

    def test_incremental_stream_emitter_utf8_and_tag_holdback(self):
        import serve.qwen4_fast_server as server

        tok = self.ByteTok()
        tools = [{"type": "function", "function": {"name": "bash"}}]

        # Case A: thinking_prefilled=True, split multi-byte UTF-8, split </think>, then prose + <tool_call>
        em = server.IncrementalStreamEmitter(tok, thinking_prefilled=True, tools=tools, structured=False)
        self.assertEqual(em.push([ord("R")]), [{"role": "assistant", "reasoning_content": "R"}])
        # Incomplete UTF-8 lead byte 0xc3 for 'ñ' must be held back (no U+FFFD emitted)
        self.assertEqual(em.push([0xC3]), [])
        self.assertEqual(em.push([0xB1, ord("o")]), [{"reasoning_content": "ño"}])
        # Partial '</thi' held until 'nk>' completes
        self.assertEqual(em.push(tok.encode_bytes("</thi")), [])
        self.assertEqual(
            em.push(tok.encode_bytes("nk>Hola <tool_")),
            [{"reasoning_content": ""}] if False else [{"content": "Hola "}],
        )
        # Tool call tag begins: nothing inside <tool_call>...</tool_call> leaks into prose
        self.assertEqual(em.push(tok.encode_bytes("call><function=bash></function></tool_call>")), [])
        self.assertEqual(em.push([], final=True), [])

        # Case B: thinking_prefilled=False, split <think>, split <|im_end|> and special token strip
        em2 = server.IncrementalStreamEmitter(tok, thinking_prefilled=False, tools=None, structured=False)
        self.assertEqual(em2.push(tok.encode_bytes("<thi")), [])
        self.assertEqual(em2.push(tok.encode_bytes("nk>Plan</thi")), [{"role": "assistant", "reasoning_content": "Plan"}])
        self.assertEqual(em2.push(tok.encode_bytes("nk>Final <|im_")), [{"content": "Final "}])
        self.assertEqual(em2.push(tok.encode_bytes("end|>") + [248044]), [])  # split & special token stripped cleanly
        self.assertEqual(em2.push([], final=True), [])

    def test_sampling_validation_and_passthrough(self):
        import serve.qwen4_fast_server as server

        base = {"model": "qwen4", "messages": [{"role": "user", "content": "Hola"}]}
        for bad in (
            {"temperature": -0.1},
            {"temperature": 11.0},
            {"top_p": 0.0},
            {"top_p": 1.2},
            {"top_k": -1},
            {"min_p": 1.5},
            {"repetition_penalty": 0.0},
            {"presence_penalty": 2.5},
            {"seed": "bad"},
        ):
            with self.assertRaises(server.InvalidRequest):
                server._parse_request({**base, **bad}, ["qwen4"], 8192)

        chat = server._parse_request(
            {
                **base,
                "temperature": 0.6,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "presence_penalty": 0.2,
                "seed": 42,
            },
            ["qwen4"],
            8192,
        )
        self.assertEqual(chat.sampling.temperature, 0.6)
        self.assertEqual(chat.sampling.top_k, 40)
        self.assertEqual(chat.sampling.top_p, 0.95)
        self.assertEqual(chat.sampling.min_p, 0.05)
        self.assertEqual(chat.sampling.repetition_penalty, 1.1)
        self.assertEqual(chat.sampling.presence_penalty, 0.2)
        self.assertEqual(chat.sampling.seed, 42)

    def test_http_streaming_incremental_tool_call_and_retry_and_error_safety(self):
        import http.client
        import http.server
        import json
        import threading
        import serve.qwen4_fast_server as server

        tok = self.ByteTok()

        class FakeStreamEngine:
            supports_streaming = True
            supports_sampling = True
            native_cjk_mask = True

            def __init__(self):
                self.tok = tok
                self.calls = []
                self.mode = "tool_ok"

            def is_alive(self):
                return True

            def prepare_prompt(self, messages, **kwargs):
                return [1, 2, 3]

            def cancel(self, req_id=None):
                pass

            def generate_stream(self, messages, max_tokens=8192, tools=None, effort="high",
                                budget=None, sampling=None, ban_cjk=False, cancel_event=None,
                                on_chunk_ids=None, on_progress=None, on_req_id=None):
                self.calls.append({"messages": messages, "sampling": sampling, "ban_cjk": ban_cjk})
                if on_req_id:
                    on_req_id(len(self.calls))
                if on_progress:
                    on_progress(512, 1024)
                if self.mode == "post_header_err":
                    if on_chunk_ids:
                        on_chunk_ids(tok.encode_bytes("Parcial"))
                    raise RuntimeError("boom after header")
                if self.mode == "retry_then_ok" and len(self.calls) == 1:
                    raw = "<think>hmm</think><tool_call><function=bash><parameter=command>pwd</parameter></tool_call"
                    if on_chunk_ids:
                        on_chunk_ids(tok.encode_bytes("Plan</think>Voy a hacer "))
                    return "Plan</think>Voy a hacer ", 10, 8, "stop"
                if self.mode == "retry_then_ok":
                    raw = "Listo.</think>Respuesta final"
                    if on_chunk_ids:
                        on_chunk_ids(tok.encode_bytes(raw))
                    return raw, 12, 9, "stop"

                chunks = [
                    tok.encode_bytes("Pienso "),
                    [0xC3],
                    [0xA1, ord(" "), 248069],
                    tok.encode_bytes("Listo "),
                    tok.encode_bytes('<tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call>'),
                ]
                for c in chunks:
                    if on_chunk_ids:
                        on_chunk_ids(c)
                full = tok.decode([x for c in chunks for x in c], skip_special_tokens=False)
                return full, 10, 25, "stop"

        eng = FakeStreamEngine()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(eng, ["qwen4"]))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        port = srv.server_address[1]

        def post(payload):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            conn.close()
            return resp.status, raw

        status, raw = post({
            "model": "qwen4",
            "stream": True,
            "temperature": 0.6,
            "seed": 42,
            "messages": [{"role": "user", "content": "Ejecutá pwd"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status, 200)
        self.assertIn(": prefill 512/1024", raw)
        self.assertIn("data: [DONE]", raw)
        frames = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        reasoning = "".join(f["choices"][0]["delta"].get("reasoning_content", "") for f in frames)
        content = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        tcs = [tc for f in frames for tc in f["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual(reasoning, "Pienso á ")
        self.assertEqual(content, "Listo ")
        self.assertNotIn("\ufffd", reasoning + content)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "bash")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertTrue(eng.calls[0]["ban_cjk"])
        self.assertEqual(eng.calls[0]["sampling"].seed, 42)

        # Retry case: buffered retry must NOT emit duplicate role or reasoning_content frames
        eng.calls.clear()
        eng.mode = "retry_then_ok"
        status2, raw2 = post({
            "model": "qwen4",
            "stream": True,
            "messages": [{"role": "user", "content": "Hacé algo"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        })
        self.assertEqual(status2, 200)
        frames2 = [json.loads(line[6:]) for line in raw2.splitlines() if line.startswith("data: {")]
        roles2 = [f["choices"][0]["delta"]["role"] for f in frames2 if "role" in f["choices"][0]["delta"]]
        self.assertEqual(roles2, ["assistant"])
        self.assertEqual(frames2[-1]["choices"][0]["finish_reason"], "stop")

        # Post-header error must NOT emit a second HTTP status line into the SSE body
        eng.mode = "post_header_err"
        status3, raw3 = post({
            "model": "qwen4",
            "stream": True,
            "messages": [{"role": "user", "content": "Falla"}],
        })
        self.assertEqual(status3, 200)
        self.assertNotIn("HTTP/1.0 503", raw3)
        self.assertNotIn("Generation failed", raw3)

    def test_midline_backticks_before_tool_call_and_streaming_literal_flush(self):
        import http.client
        import http.server
        import json
        import threading
        import serve.qwen4_fast_server as server

        tok = self.ByteTok()
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]

        class ScriptedStreamEngine:
            supports_streaming = True
            supports_sampling = True
            native_cjk_mask = False

            def __init__(self):
                self.tok = tok
                self.chunks_script = []

            def is_alive(self):
                return True

            def prepare_prompt(self, messages, **kwargs):
                return [1, 2, 3]

            def cancel(self, req_id=None):
                pass

            def generate(self, messages, **kwargs):
                full = tok.decode([x for c in self.chunks_script for x in c], skip_special_tokens=False)
                return full, 10, 20

            def generate_stream(self, messages, max_tokens=8192, tools=None, effort="high",
                                budget=None, sampling=None, ban_cjk=False, cancel_event=None,
                                on_chunk_ids=None, on_progress=None, on_req_id=None):
                if on_req_id:
                    on_req_id(1)
                for c in self.chunks_script:
                    if on_chunk_ids:
                        on_chunk_ids(c)
                full = tok.decode([x for c in self.chunks_script for x in c], skip_special_tokens=False)
                return full, 10, 20, "stop"

        eng = ScriptedStreamEngine()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(eng, ["qwen4"]))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        port = srv.server_address[1]

        def post(payload):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            conn.close()
            return resp.status, raw

        # 1. Exact incident repro: mid-line "```opciones" + inline code before real <tool_call>
        incident_text = (
            'El bloque queda oculto y los botones se ven (el `false` anterior era porque mi propio prompt '
            'menciona "```opciones"). Ahora toca un botón:'
            '<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>'
        )
        eng.chunks_script = [tok.encode_bytes("</think>"), tok.encode_bytes(incident_text[:70]), tok.encode_bytes(incident_text[70:])]
        for stream in (False, True):
            st, raw = post({"model": "qwen4", "stream": stream, "messages": [{"role": "user", "content": "ok"}], "tools": tools})
            self.assertEqual(st, 200)
            if not stream:
                body = json.loads(raw)
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertNotIn("<tool_call>", choice["message"]["content"] or "")
                self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "bash")
                self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"command": "pwd"})
            else:
                frames = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                content = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
                tcs = [tc for f in frames for tc in f["choices"][0]["delta"].get("tool_calls", [])]
                self.assertNotIn("<tool_call>", content)
                self.assertIn('"```opciones"', content)
                self.assertEqual(len(tcs), 1)
                self.assertEqual(tcs[0]["function"]["name"], "bash")
                self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"command": "pwd"})
                self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")

        # 2. Fenced XML example followed by a real <tool_call> in streaming mode
        fenced_then_call = (
            "Example:\n```xml\n<tool_call><function=bash><parameter=command>echo ex</parameter></function></tool_call>\n```\n"
            "Now run:<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>"
        )
        eng.chunks_script = [tok.encode_bytes("</think>" + fenced_then_call[:60]), tok.encode_bytes(fenced_then_call[60:])]
        st_f, raw_f = post({"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "ok"}], "tools": tools})
        self.assertEqual(st_f, 200)
        frames_f = [json.loads(line[6:]) for line in raw_f.splitlines() if line.startswith("data: {")]
        content_f = "".join(f["choices"][0]["delta"].get("content", "") for f in frames_f)
        tcs_f = [tc for f in frames_f for tc in f["choices"][0]["delta"].get("tool_calls", [])]
        self.assertIn("```xml", content_f)
        self.assertIn("echo ex", content_f)
        self.assertEqual(len(tcs_f), 1)
        self.assertEqual(json.loads(tcs_f[0]["function"]["arguments"]), {"command": "ls"})
        self.assertEqual(frames_f[-1]["choices"][0]["finish_reason"], "tool_calls")

        # 3. Inline-quoted <tool_call> example & literal <tool_call> mention flush cleanly in streaming mode
        for lit in (
            "Example: `<tool_call><function=bash><parameter=command>pwd</parameter></function></tool_call>`.",
            "The <tool_call> tag wraps a call.",
        ):
            with self.subTest(lit=lit):
                eng.chunks_script = [tok.encode_bytes("</think>" + lit[:20]), tok.encode_bytes(lit[20:])]
                st_l, raw_l = post({"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "ok"}], "tools": tools})
                self.assertEqual(st_l, 200)
                frames_l = [json.loads(line[6:]) for line in raw_l.splitlines() if line.startswith("data: {")]
                content_l = "".join(f["choices"][0]["delta"].get("content", "") for f in frames_l)
                tcs_l = [tc for f in frames_l for tc in f["choices"][0]["delta"].get("tool_calls", [])]
                self.assertEqual(content_l, lit)
                self.assertEqual(tcs_l, [])
                self.assertEqual(frames_l[-1]["choices"][0]["finish_reason"], "stop")

    def test_schema_constraints_growing_prefix_and_repeated_error_streak(self):
        import json
        import serve.qwen4_fast_server as server

        # 1. maxLength / minLength / enum validation in _parse_tool_batch
        tools = [{"type": "function", "function": {"name": "orchestrator_capabilities", "parameters": {
            "type": "object",
            "properties": {
                "search": {"type": "string", "minLength": 2, "maxLength": 200},
                "scope": {"type": "string", "enum": ["all", "models"]},
            },
            "required": ["search"],
        }}}]
        too_long = "<tool_call><function=orchestrator_capabilities><parameter=search>" + ("x" * 220) + "</parameter></function></tool_call>"
        too_short = "<tool_call><function=orchestrator_capabilities><parameter=search>a</parameter></function></tool_call>"
        bad_enum = "<tool_call><function=orchestrator_capabilities><parameter=search>deepseek</parameter><parameter=scope>invalid</parameter></function></tool_call>"
        valid_call = "<tool_call><function=orchestrator_capabilities><parameter=search>opencode deepseek</parameter><parameter=scope>models</parameter></function></tool_call>"
        self.assertIsNone(server._parse_tool_batch(too_long, tools))
        self.assertIsNone(server._parse_tool_batch(too_short, tools))
        self.assertIsNone(server._parse_tool_batch(bad_enum, tools))
        parsed_ok = server._parse_tool_batch(valid_call, tools)
        self.assertIsNotNone(parsed_ok)
        self.assertEqual(json.loads(parsed_ok[1][0]["function"]["arguments"]), {"search": "opencode deepseek", "scope": "models"})

        # 2. Growing-prefix non-bash query arguments flagged, short queries & edit bodies allowed
        mk = lambda name, args, tid="c1": [{
            "id": tid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]
        base_q = "opencode-go deepseek-v3.2-flash-free complete list models available now"
        self.assertTrue(server._tool_calls_similar(
            mk("orchestrator_capabilities", {"search": base_q}),
            mk("orchestrator_capabilities", {"search": base_q + " full catalog"}),
        ))
        self.assertFalse(server._tool_calls_similar(
            mk("orchestrator_capabilities", {"search": "opencode"}),
            mk("orchestrator_capabilities", {"search": "deepseek"}),
        ))
        self.assertFalse(server._tool_calls_similar(
            mk("edit", {"path": "a.py", "newText": "x" * 60}),
            mk("edit", {"path": "a.py", "newText": ("x" * 60) + " extra line"}),
        ))

        # 3. 3x consecutive identical error streak triggers loop guard & collapses, 3x OK distinct args do not
        err_msg = "Invalid parameters for tool 'orchestrator_capabilities': Expected a value with a length of at most 200"
        msgs = [{"role": "user", "content": "check models"}]
        for k in range(3):
            cid = f"c{k}"
            msgs.append({"role": "assistant", "tool_calls": mk("orchestrator_capabilities", {"search": f"q{k}"}, tid=cid)})
            msgs.append({"role": "tool", "tool_call_id": cid, "isError": True, "content": err_msg})

        self.assertTrue(server._is_duplicate_tool_call(
            mk("orchestrator_capabilities", {"search": "completely new query"}, tid="c3"),
            msgs,
        ))
        collapsed = server._collapse_duplicate_tool_cycles(msgs)
        self.assertEqual(len(collapsed), 3)  # user + latest failed cycle only

        ok_msgs = [{"role": "user", "content": "copy dlls"}]
        for k in range(3):
            cid = f"ok{k}"
            ok_msgs.append({"role": "assistant", "tool_calls": mk("bash", {"command": f"cp lib{k}.dll out/"}, tid=cid)})
            ok_msgs.append({"role": "tool", "tool_call_id": cid, "content": "OK"})
        self.assertFalse(server._is_duplicate_tool_call(
            mk("bash", {"command": "cp lib3.dll out/"}, tid="ok3"),
            ok_msgs,
        ))


if __name__ == "__main__":
    unittest.main()
