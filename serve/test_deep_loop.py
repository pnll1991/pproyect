"""Unit tests for serve/deep_loop.py (DeepConf + Best-of-N + Verifier test-time compute loop)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from serve import deep_loop, server
from serve.frontend import Event, ToolCall
from serve.test_inkling2_frontend import ASK, END, MODEL, TEXT, service


@dataclass
class FakeToolCall:
    id: str
    name: str
    arguments: dict


def _mk_lp_entries(n: int, avg_top_lp: float, k: int = 5) -> list[dict]:
    """Create `n` synthetic OpenAI logprob entries whose DeepConf c_t == -avg_top_lp."""
    tops = [{"token": f"t{j}", "logprob": avg_top_lp} for j in range(k)]
    return [{"token": "x", "logprob": avg_top_lp, "top_logprobs": list(tops)} for _ in range(n)]


class FakeService:
    def __init__(self, scripted_runs, engine_logprobs: int | None = None):
        self.scripted = list(scripted_runs)
        self.calls = []
        self.prepare_calls = []
        self.aborted_passes = []
        if engine_logprobs is not None:
            self.engine = SimpleNamespace(info={"logprobs": engine_logprobs})

    def _loop_guard_on(self, req):
        return True

    def prepare(self, messages, tools, kw, max_new, guard=True):
        self.prepare_calls.append({"messages": messages, "tools": tools, "max_new": max_new})
        return [1, 2, 3], True, max_new or 32000

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        idx = len(self.calls)
        self.calls.append({"ids": ids, "tools": tools, "max_new": max_new, "sampling": dict(sampling or {})})
        step = self.scripted[idx]
        emitted_tokens = 0
        # Optional multi-chunk stream for testing online early abort mid-generation
        if "chunks" in step:
            for ch_kind, ch_text, ch_lp in step["chunks"]:
                if cancel.is_set():
                    self.aborted_passes.append((idx, emitted_tokens))
                    yield "done", {
                        "finish": "cancel",
                        "completion_tokens": emitted_tokens,
                        "prompt_tokens": len(ids),
                        "reused": 0,
                    }
                    return
                emitted_tokens += len(ch_lp or []) or 1
                yield "event", Event(ch_kind, ch_text, logprobs=ch_lp)
            yield "done", {
                "finish": step.get("finish", "stop"),
                "completion_tokens": step.get("tokens", emitted_tokens),
                "prompt_tokens": len(ids),
                "reused": 0,
            }
            return

        if step.get("reasoning"):
            yield "event", Event("reasoning", step["reasoning"], logprobs=step.get("reasoning_lp"))
        if step.get("content"):
            yield "event", Event("content", step["content"], logprobs=step.get("content_lp"))
        for tc in step.get("tool_calls", []):
            yield "event", Event("tool_call", call=tc, complete=step.get("complete", True))
        yield "done", {
            "finish": step.get("finish", "stop"),
            "completion_tokens": step.get("tokens", 10),
            "prompt_tokens": len(ids),
            "reused": 0,
        }


class DeepLoopTests(unittest.TestCase):
    def test_activation_and_options(self):
        self.assertTrue(deep_loop.is_deep_request({"model": "inkling-2-mini-deep"}, "inkling-2-mini"))
        self.assertTrue(deep_loop.is_deep_request({"model": "inkling-2-mini", "deep_loop": True}, "inkling-2-mini"))
        self.assertFalse(deep_loop.is_deep_request({"model": "inkling-2-mini"}, "inkling-2-mini"))
        self.assertFalse(deep_loop.is_deep_request({"model": "inkling-2-mini-deep", "deep_loop": False}, "inkling-2-mini"))

        opts = deep_loop.deep_options({"model": "inkling-2-mini-deep", "temperature": 0.0})
        self.assertEqual(opts["n"], 3)
        self.assertEqual(opts["temperature"], 1.0)
        self.assertTrue(opts["verifier"])
        self.assertTrue(opts["confidence"])
        self.assertEqual(opts["top_logprobs"], 5)

        opts2 = deep_loop.deep_options({
            "deep_loop": {"n": 5, "temperature": 0.8, "verifier": False, "confidence": False, "abort_ratio": 0.5}
        })
        self.assertEqual(opts2["n"], 5)
        self.assertEqual(opts2["temperature"], 0.8)
        self.assertFalse(opts2["verifier"])
        self.assertFalse(opts2["confidence"])
        self.assertAlmostEqual(opts2["abort_ratio"], 0.5)

    def test_unanimous_skips_verifier(self):
        svc = FakeService([
            {"content": "Steps... the answer is (G)", "tokens": 20},
            {"content": "Other steps... the answer is (G)", "tokens": 25},
            {"content": "Short... the answer is (G)", "tokens": 15},
        ])
        msgs = [{"role": "user", "content": "Solve Q"}]
        cancel = threading.Event()
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, cancel))
        self.assertEqual(len(svc.calls), 3)
        self.assertEqual(len(svc.prepare_calls), 0)
        self.assertNotIn("logprobs", svc.calls[0]["sampling"])
        contents = [x.text for k, x in out if k == "event" and x.kind == "content"]
        self.assertIn("(G)", "".join(contents))
        done = [x for k, x in out if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 60)

    def test_choice_must_be_a_standalone_answer(self):
        def key(answer):
            return deep_loop.extract_consensus_key(deep_loop.Candidate(0, content="The answer is " + answer))
        self.assertEqual(key("**(B)**."), ("mc", "B"))
        for answer in ("Boston", "Berlin", "blue", "a city"):
            self.assertEqual(key(answer), ("short", "the answer is " + answer.lower()))

    def test_verifier_uses_its_own_remaining_context(self):
        # Use the real Service.prepare with the in-memory Inkling engine and tokenizer.
        for ctx, expected, passes in [(32768, "verified", 4), (128, "majority", 3)]:
            with self.subTest(ctx=ctx):
                svc, engine, _ = service(*(MODEL + TEXT + s + END for s in
                                           ("majority", "other", "majority", "verified!ignored")))
                engine.max_context = ctx
                kw = {}
                ids, thinking, room = svc.prepare(ASK, None, kw, 0)
                out = list(deep_loop.run_deep(svc, ASK, None, kw, ids, thinking, room,
                                              {"stop": "!"}, threading.Event()))
                self.assertEqual(len(engine.prompts), passes)
                self.assertEqual([ev.text for k, ev in out if k == "event"], [expected])
                self.assertEqual(out[-1][1]["finish"], "stop")

    def test_image_embeddings_live_through_all_passes(self):
        svc, engine, _ = service(*(MODEL + TEXT + s + END for s in ("A", "B", "C", "D")))
        kw = {}
        ids, thinking, room = svc.prepare(ASK, None, kw, 50)
        generate = engine.generate
        seen = []

        def checked_generate(*args, embeddings=None):
            if embeddings:
                self.assertTrue(embeddings.is_file())
            seen.append(embeddings)
            return generate(*args, embeddings=embeddings)

        engine.generate = checked_generate
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.sve"
            path.touch()
            svc.embeddings.path = path
            list(deep_loop.run_deep(svc, ASK, None, kw, ids, thinking, room, {}, threading.Event()))
            self.assertEqual(seen, [path, path, path, None])  # the verifier builds a text prompt
            self.assertFalse(path.exists())
            path.touch()
            svc.embeddings.path = path
            list(svc.run(ids, thinking, None, room, {}, threading.Event()))
            self.assertFalse(path.exists())  # single-pass ownership unchanged

    def test_image_cleanup_on_cancel_close_and_failed_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("cancel", "close", "failure"):
                with self.subTest(mode=mode):
                    svc = FakeService([{"content": s} for s in ("A", "B", "C", "D")])
                    original, replacement = Path(tmp) / "image.sve", Path(tmp) / "verifier.sve"
                    original.touch()
                    svc.embeddings = SimpleNamespace(path=original)
                    cancel = threading.Event()
                    run = deep_loop.run_deep(svc, [], None, {}, [1], False, 50, {}, cancel)
                    if mode == "cancel":
                        cancel.set()
                        list(run)
                    elif mode == "close":
                        next(run)
                        run.close()
                    else:
                        def fail(*args, **kwargs):
                            replacement.touch()
                            svc.embeddings.path = replacement
                            raise ValueError("invalid template")
                        svc.prepare = fail
                        with self.assertRaisesRegex(ValueError, "invalid template"):
                            list(run)
                    self.assertFalse(original.exists())
                    self.assertFalse(replacement.exists())
                    self.assertIsNone(svc.embeddings.path)

    def test_truncated_verifier_cannot_replace_a_finished_answer(self):
        svc = FakeService([{"content": "done"}, {"content": "other"}, {"content": "done"},
                           {"content": "part", "finish": "length"}])
        out = list(deep_loop.run_deep(svc, [], None, {}, [1], True, 50, {}, threading.Event()))
        self.assertEqual(svc.calls[-1]["max_new"], 50)
        self.assertEqual([ev.text for k, ev in out if k == "event"], ["done"])
        self.assertEqual(out[-1][1]["finish"], "stop")
        self.assertEqual(out[-1][1]["completion_tokens"], 40)

    def test_disagreement_runs_verifier_and_overturns_wrong_majority(self):
        svc = FakeService([
            {"content": "Wrong path... the answer is (E)", "tokens": 20},
            {"content": "Right path... the answer is (G)", "tokens": 20},
            {"content": "Wrong path... the answer is (E)", "tokens": 20},
            {"reasoning": "Checked all 3", "content": "Candidate 2 is right. the answer is (G)", "tokens": 30},
        ])
        msgs = [{"role": "user", "content": "Solve hard law Q"}]
        cancel = threading.Event()
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, cancel))
        self.assertEqual(len(svc.calls), 4)
        self.assertEqual(len(svc.prepare_calls), 1)
        self.assertIsNone(svc.prepare_calls[0]["tools"])
        self.assertAlmostEqual(svc.calls[3]["sampling"]["temperature"], 0.3)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)
        done = [x for k, x in out if k == "done"][0]
        self.assertEqual(done["completion_tokens"], 90)

    def test_verifier_empty_falls_back_to_majority(self):
        svc = FakeService([
            {"content": "the answer is (B)", "tokens": 20},
            {"content": "the answer is (B)", "tokens": 20},
            {"content": "the answer is (C)", "tokens": 20},
            {"content": "", "finish": "length", "tokens": 100},  # verifier truncated!
        ])
        msgs = [{"role": "user", "content": "Solve Q"}]
        out = list(deep_loop.run_deep(svc, msgs, None, {}, [1, 2], True, 1024, {"model": "inkling-2-mini-deep"}, threading.Event()))
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(B)", contents)

    def test_tool_call_two_of_two_fast_path(self):
        tc1 = FakeToolCall("call_1", "read_file", {"path": "a.py"})
        tc2 = FakeToolCall("call_2", "read_file", {"path": "a.py"})
        svc = FakeService([
            {"tool_calls": [tc1], "tokens": 12},
            {"tool_calls": [tc2], "tokens": 14},
            {"tool_calls": [FakeToolCall("call_3", "other", {})], "tokens": 10},  # should NOT run
        ])
        tools = [{"name": "read_file", "parameters": {}}]
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Read a.py"}], tools, {}, [1], True, 1024,
                                      {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(len(svc.calls), 2)
        emitted_calls = [x.call for k, x in out if k == "event" and x.kind == "tool_call"]
        self.assertEqual(len(emitted_calls), 1)
        self.assertEqual(emitted_calls[0].name, "read_file")

    def test_truncated_tool_calls_neither_vote_nor_reach_clients(self):
        tools = [{"name": "read_file", "parameters": {}}]
        call = {"tool_calls": [ToolCall("read_file", {"path": "a.py"})]}
        for bad in (dict(call, finish="length"), dict(call, complete=False)):
            for last, oa_finish, anth_finish in [(call, "tool_calls", "tool_use"),
                                                 (bad, "length", "max_tokens")]:
                with self.subTest(bad=bad, finish=oa_finish):
                    svc = FakeService([bad, bad, last])
                    cancel = threading.Event()
                    out = list(deep_loop.run_deep(svc, [], tools, {}, [1], False, 50, {}, cancel))
                    self.assertEqual(len(svc.calls), 3)
                    args = svc, {}, [1], False, tools, 50, cancel
                    chunks = server.openai_chunks(*args, run=out, model_override="test-deep")
                    choice = server.openai_collect(chunks)["choices"][0]
                    self.assertEqual(choice["finish_reason"], oa_finish)
                    self.assertEqual("tool_calls" in choice["message"], last is call)
                    events = server.anthropic_events(*args, run=out, model_override="test-deep")
                    msg = server.anthropic_collect(events)
                    self.assertEqual(msg["stop_reason"], anth_finish)
                    self.assertEqual(bool(msg["content"]), last is call)

    def test_token_confidence_and_sliding_window(self):
        # Floor clipping at -20.0 prevents -9999 / -inf from distorting confidence
        c_clipped = deep_loop.token_confidence({
            "logprob": 0.0,
            "top_logprobs": [{"logprob": 0.0}, {"logprob": -9999.0}],
        })
        self.assertAlmostEqual(c_clipped, 10.0)

        tracker = deep_loop.ConfidenceTracker(window=4)
        tracker.update(_mk_lp_entries(4, -6.0))   # window avg = 6.0
        self.assertAlmostEqual(tracker.current_group_conf, 6.0)
        self.assertAlmostEqual(tracker.min_group_conf, 6.0)
        tracker.update(_mk_lp_entries(4, -2.0))   # window drops to 2.0
        self.assertAlmostEqual(tracker.current_group_conf, 2.0)
        self.assertAlmostEqual(tracker.min_group_conf, 2.0)
        tracker.update(_mk_lp_entries(4, -8.0))   # recovers to 8.0, min stays 2.0
        self.assertAlmostEqual(tracker.current_group_conf, 8.0)
        self.assertAlmostEqual(tracker.min_group_conf, 2.0)

    def test_confidence_weighted_vote_overturns_shaky_majority(self):
        # Two low-confidence (1.5 each = 3.0) traces say (E), one rock-solid (6.5) trace says (G).
        svc = FakeService([
            {"reasoning": "hmm", "reasoning_lp": _mk_lp_entries(16, -1.5), "content": "the answer is (E)", "tokens": 20},
            {"reasoning": "clear", "reasoning_lp": _mk_lp_entries(16, -6.5), "content": "the answer is (G)", "tokens": 20},
            {"reasoning": "unsure", "reasoning_lp": _mk_lp_entries(16, -1.5), "content": "the answer is (E)", "tokens": 20},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"verifier": False, "window": 8, "abort_ratio": 0.0}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1, 2], True, 1024, req, threading.Event()))
        self.assertTrue(svc.calls[0]["sampling"].get("logprobs"))
        self.assertEqual(svc.calls[0]["sampling"].get("top_logprobs"), 5)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)
        # Client did NOT ask for logprobs -> emitted events must NOT leak internal logprobs.
        for k, ev in out:
            if k == "event":
                self.assertIsNone(ev.logprobs)

    def test_client_logprobs_do_not_enable_disabled_confidence(self):
        steps = [{"content": text, "content_lp": _mk_lp_entries(8, lp)}
                 for text, lp in [("Yes", -2), ("Yes", -2), ("No", -9)]]
        svc = FakeService(steps, engine_logprobs=20)
        req = {"logprobs": True, "top_logprobs": 2, "deep_loop": {"confidence": False, "verifier": False}}
        out = list(deep_loop.run_deep(svc, [], None, {}, [1], False, 50, req, threading.Event()))
        answer, = [ev for k, ev in out if k == "event"]
        self.assertEqual(answer.text, "Yes")
        self.assertEqual(len(answer.logprobs[0]["top_logprobs"]), 2)

    def test_online_early_abort_stops_spiraling_pass_and_skips_verifier(self):
        # Pass 0 & 1 finish cleanly at conf=6.0 with (G). Pass 2 spirals at conf=2.0 -> aborted mid-stream!
        # Surviving passes are 2/2 unanimous (G) -> Verifier is skipped!
        spiral_chunks = [("reasoning", f"step {i} ", _mk_lp_entries(4, -2.0)) for i in range(10)]
        spiral_chunks.append(("content", "the answer is (H)", _mk_lp_entries(4, -2.0)))
        svc = FakeService([
            {"reasoning": "solid", "reasoning_lp": _mk_lp_entries(16, -6.0), "content": "the answer is (G)", "tokens": 20},
            {"reasoning": "solid2", "reasoning_lp": _mk_lp_entries(16, -5.5), "content": "the answer is (G)", "tokens": 20},
            {"chunks": spiral_chunks},
        ], engine_logprobs=20)
        cancel = threading.Event()
        req = {"model": "inkling-2-mini-deep", "deep_loop": {"window": 8, "abort_warmup": 8, "abort_ratio": 0.65}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Hard Q"}], None, {}, [1, 2], True, 1024, req, cancel))
        self.assertFalse(cancel.is_set())
        self.assertEqual(len(svc.calls), 3)           # verifier NOT called!
        self.assertEqual(len(svc.aborted_passes), 1)  # pass 2 aborted mid-stream!
        aborted_idx, aborted_toks = svc.aborted_passes[0]
        self.assertEqual(aborted_idx, 2)
        self.assertLess(aborted_toks, 20)             # stopped well before all 44 tokens!
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("the answer is (G)", contents)

    def test_client_logprobs_preserved_and_trimmed_when_asked(self):
        svc = FakeService([
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -5.0, k=5), "tokens": 4},
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -7.0, k=5), "tokens": 4},
            {"content": "the answer is (A)", "content_lp": _mk_lp_entries(4, -4.0, k=5), "tokens": 4},
        ], engine_logprobs=20)
        req = {"model": "inkling-2-mini-deep", "logprobs": True, "top_logprobs": 2, "deep_loop": {"window": 8}}
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Q"}], None, {}, [1], True, 256, req, threading.Event()))
        content_evs = [ev for k, ev in out if k == "event" and ev.kind == "content"]
        self.assertEqual(len(content_evs), 1)
        self.assertIsNotNone(content_evs[0].logprobs)
        self.assertEqual(len(content_evs[0].logprobs), 4)
        # Winner is pass 1 (highest conf=7.0) and top_logprobs trimmed to client's requested 2!
        self.assertEqual(len(content_evs[0].logprobs[0]["top_logprobs"]), 2)
        self.assertAlmostEqual(content_evs[0].logprobs[0]["logprob"], -7.0)

    def test_empty_truncated_pass_ignored_for_unanimity(self):
        # Two usable passes agree on (E), third hit length with empty content -> unanimous (E), skip Verifier!
        svc = FakeService([
            {"content": "the answer is (E)", "tokens": 100},
            {"content": "the answer is (E)", "tokens": 90},
            {"content": "", "finish": "length", "tokens": 8192},
        ])
        out = list(deep_loop.run_deep(svc, [{"role": "user", "content": "Econ Q"}], None, {}, [1, 2], True, 8192,
                                      {"model": "inkling-2-mini-deep"}, threading.Event()))
        self.assertEqual(len(svc.calls), 3)
        self.assertEqual(len(svc.prepare_calls), 0)
        contents = "".join(x.text for k, x in out if k == "event" and x.kind == "content")
        self.assertIn("(E)", contents)


if __name__ == "__main__":
    unittest.main()
