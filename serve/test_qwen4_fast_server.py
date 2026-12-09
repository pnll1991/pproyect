"""serve/test_qwen4_fast_server.py - reasoning budget + CJK leak guard of the Qwen4 wrapper.

Ported from Sharker's Strata production setup (x.com/Sharker/status/2130712317155242135):
a `reasoning_budget_tokens: 8192` clean <think> close (no 30K-60K token monologues) and
zero CJK leakage in Spanish. qwen4_fast_iq is stateless + greedy, so the budget close is a
prompt+partial continuation and the CJK ban is a one-steering-retry; the sampler-level
logit_bias ban Strata wrappers apply is NOT possible here (see docs/QWEN4-STRATA-NOTES.md).

No GPU, no model: the engine REQ is faked with a scripted run_ids.

    python -m unittest serve.test_qwen4_fast_server -v
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Importing the wrapper must not pull real transformers (heavy, and only the tokenizer is
# used, in Qwen4Engine.__init__ which these tests never construct).
_stub = types.ModuleType("transformers")
_stub.AutoTokenizer = object  # type: ignore[attr-defined]
sys.modules["transformers"] = _stub

from serve.qwen4_fast_server import (  # noqa: E402
    _cjk_leak,
    _generate_with_budget,
    _has_cjk,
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
        self.assertEqual(run.calls[1][1], 96)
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


if __name__ == "__main__":
    unittest.main()
