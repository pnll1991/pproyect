"""CPU contracts for the Qwen4 HTTP, retry and stdio boundaries. No model or tokenizer files."""
import http.client
import http.server
import io
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve import qwen4_fast_server as server


ASK = [{"role": "user", "content": "Check the folder"}]
TOOLS = [{"type": "function", "function": {"name": "check"}}]
CALL = "<tool_call><function=check></function></tool_call>"
HISTORY = ASK + [
    {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "check", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "a", "content": "OK"},
]


def fake_engine(prompt_len=3, max_seq=16, output="OUT 1,248046\n"):
    engine = server.Qwen4Engine.__new__(server.Qwen4Engine)
    tok = Mock(eos_token_id=248046)
    tok.encode.return_value = list(range(prompt_len))
    tok.convert_tokens_to_ids.return_value = 248069
    tok.decode.return_value = "ok"
    proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("READY\n" + output), poll=lambda: None)
    engine._connect(tok, proc, max_seq, True)
    return engine


class EngineBoundary(unittest.TestCase):
    def test_rendered_prefix_reuse_and_invalidation(self):
        engine = fake_engine(max_seq=100000)
        engine._split_lines = True
        engine.tok.encode.side_effect = lambda text, **kw: list(map(ord, text))
        prefix = "x" * 70000 + "\r\n"
        tail = "A" * 4100
        for text in (prefix + tail, prefix + tail + "B"):
            self.assertEqual(engine._encode(text), list(map(ord, text)))
        self.assertEqual(engine.tok.encode.call_count, 3)
        engine.tok.encode.assert_called_with(tail + "B", add_special_tokens=False)
        for text in (prefix + "\n" + tail, prefix + " " + tail, "y" + prefix[1:] + tail, "short"):
            engine._encode(prefix + tail)
            engine.tok.encode.reset_mock()
            self.assertEqual(engine._encode(text), list(map(ord, text)))
            # A mismatch may find a new boundary. In either case the
            # tokenizer must receive the complete text across its calls.
            self.assertEqual("".join(call.args[0] for call in engine.tok.encode.call_args_list), text)
        self.assertIsNone(engine._token_prefix)

    def test_unknown_tokenizer_encodes_whole_prompt(self):
        engine = fake_engine(max_seq=100000)
        text = "order=1\n" * 10000
        engine._encode(text)
        engine.tok.encode.assert_called_once_with(text, add_special_tokens=False)
        self.assertIsNone(engine._token_prefix)

    def test_prefix_cache_opt_out_reaches_worker(self):
        for flags in ([], ["--no-prefix-cache"]):
            with self.subTest(flags=flags), patch.dict("sys.modules", transformers=Mock()), \
                    patch("subprocess.Popen") as launch, \
                    patch.object(http.server.ThreadingHTTPServer, "serve_forever"), \
                    patch("sys.argv", ["qwen4_fast_server", "--port", "0", *flags]):
                proc = launch.return_value
                proc.poll.return_value = None
                proc.stdout = io.StringIO("READY\n")
                server.main()
                cmd = launch.call_args.args[0]
                self.assertEqual("--no-prefix-cache" in cmd, bool(flags))

    def test_exact_fit_includes_dflash_margin_and_injected_close(self):
        engine = fake_engine(output="OUT 1,2,3\nOUT 4,5\n")
        self.assertEqual(engine.generate(ASK, max_tokens=6, budget=3), ("ok", 3, 6))
        self.assertEqual(engine.proc.stdin.getvalue(), "REQ 3 0,1,2\nREQ 2 0,1,2,1,2,3,248069\n")
        engine.tok.decode.assert_called_once_with([1, 2, 3, 248069, 4, 5], skip_special_tokens=False)

    def test_prefill_token_needs_no_verification_graph(self):
        engine = fake_engine(prompt_len=15, output="OUT 1\n")
        self.assertEqual(engine.generate(ASK, max_tokens=1), ("ok", 15, 1))

    def test_one_slot_for_close_never_sends_a_zero_token_request(self):
        engine = fake_engine(output="OUT 1,2\n")
        self.assertEqual(engine.generate(ASK, max_tokens=3, budget=2), ("ok", 3, 3))
        self.assertEqual(engine.proc.stdin.getvalue(), "REQ 2 0,1,2\n")

    def test_excess_context_rejected_before_any_partial_generation(self):
        for prompt, limit in [(3, 7), (16, 1), (17, 1), (3, 2**40)]:
            with self.subTest(prompt=prompt, limit=limit):
                engine = fake_engine(prompt_len=prompt)
                with self.assertRaises(server.ContextLimit):
                    engine.generate(ASK, max_tokens=limit, budget=2)
                self.assertFalse(engine.proc.stdin.getvalue())

    def test_do_not_silently_remove_template_options(self):
        engine = fake_engine()
        engine.tok.apply_chat_template.side_effect = ValueError("bad template")
        with self.assertRaises(server.InvalidRequest):
            engine.generate(ASK, max_tokens=2, tools=TOOLS)
        self.assertEqual(engine.tok.apply_chat_template.call_count, 1)
        self.assertFalse(engine.proc.stdin.getvalue())

    def test_engine_error_is_terminal_and_next_request_owns_its_reply(self):
        engine = fake_engine(output="ERR context_length_exceeded\nOUT 13\n")
        with self.assertRaises(server.ContextLimit):
            engine._run_ids([0], 1)
        self.assertEqual(engine._run_ids([1], 1), [13])
        for bad in ("", "OUT \n", "OUT 42", "OUT -1\n", "OUT 248320\n", "OUT 1,2\n", "OUT junk\n"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                fake_engine(output=bad)._run_ids([0], 1)

    def test_busy_port_fails_before_loading_any_engine(self):
        with http.server.HTTPServer(("127.0.0.1", 0), None) as busy, \
                patch.object(server, "Qwen4Engine") as engine, \
                patch("sys.argv", ["qwen4_fast_server", "--port", str(busy.server_port)]):
            with self.assertRaises(OSError):
                server.main()
            engine.assert_not_called()

    def test_port_already_listening_while_loading(self):
        with http.server.HTTPServer(("127.0.0.1", 0), None) as probe:
            address = probe.server_address

        def during_load(*args, **kwargs):
            with self.assertRaises(OSError):
                with http.server.ThreadingHTTPServer(address, None):
                    pass
            raise RuntimeError("end of simulated startup")

        with patch.object(server, "Qwen4Engine", side_effect=during_load), \
                patch("sys.argv", ["qwen4_fast_server", "--port", str(address[1])]):
            with self.assertRaisesRegex(RuntimeError, "simulated startup"):
                server.main()


class HttpContract(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.is_alive.return_value = True
        self.engine.generate.return_value = ("</think>ok", 10, 1)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.engine, ["test"]))
        self.addCleanup(self.srv.server_close)
        threading.Thread(target=self.srv.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.srv.shutdown)

    def request(self, body=None, *, health=False, length=None):
        conn = http.client.HTTPConnection(*self.srv.server_address, timeout=3)
        try:
            headers = {"Content-Length": str(length)} if length is not None else {}
            if health:
                conn.request("GET", "/health")
            else:
                data = body if isinstance(body, bytes) else json.dumps(body)
                conn.request("POST", "/v1/chat/completions", data, headers)
            response = conn.getresponse()
            data = response.read().decode()
            if response.getheader("Content-Type") == "text/event-stream":
                frames = data.strip().split("\n\n")
                self.assertEqual(frames.pop(), "data: [DONE]")
                return response.status, [json.loads(f.removeprefix("data: ")) for f in frames]
            return response.status, json.loads(data)
        finally:
            conn.close()

    def test_no_generation_for_bad_requests(self):
        for body in (b"{", b"\xff", [], {}, {"messages": [None]}, {"messages": ASK, "stream": "false"},
                     {"messages": ASK, "tools": [None]}, {"messages": ASK, "thinking_budget": -1},
                     {"messages": ASK, "tools": [{"name": "edit", "parameters": {"required": "text"}}]},
                     {"messages": ASK, "tools": [{"name": "edit", "parameters": {"properties": []}}]},
                     {"messages": ASK, "max_tokens": 0}, {"messages": ASK, "max_tokens": True},
                     {"messages": ASK, "max_completion_tokens": 1.7}, {"messages": ASK, "tool_choice": "required"},
                     {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}):
            with self.subTest(body=body):
                status, reply = self.request(body)
                self.assertEqual(status, 400)
                self.assertEqual(reply["error"]["type"], "invalid_request_error")
        self.assertEqual(self.request(b"", length=-1)[0], 400)
        self.assertEqual(self.request(b"", length=server.MAX_BODY_BYTES + 1)[0], 413)
        self.engine.generate.assert_not_called()

    def test_small_caps_and_sse_length_agree(self):
        for key in ("max_tokens", "max_completion_tokens"):
            for stream in (False, True):
                status, body = self.request({"messages": ASK, key: 1, "stream": stream})
                self.assertEqual(status, 200)
                self.assertEqual(self.engine.generate.call_args.kwargs["max_tokens"], 1)
                final = body[-1] if stream else body
                self.assertEqual(final["choices"][0]["finish_reason"], "length")
                self.assertEqual(final["usage"]["total_tokens"], 11)

    def test_tool_choice_and_xml_examples(self):
        for request, text in [({}, CALL), ({"tools": TOOLS, "tool_choice": "none"}, CALL),
                              ({"tools": TOOLS}, "Example\n```xml\n" + CALL + "\n```"),
                              ({"tools": TOOLS}, "Example\n~~~xml\n" + CALL + "\n~~~"),
                              ({"tools": TOOLS}, "Example: `" + CALL + "`."),
                              ({"tools": TOOLS}, "The <tool_call> tag wraps a call."),
                              ({"tools": TOOLS, "response_format": {"type": "json_object"}},
                               json.dumps({"example": "Sample XML: " + CALL}))]:
            with self.subTest(text=text):
                self.engine.generate.reset_mock()
                self.engine.generate.return_value = ("</think>" + text, 10, 4)
                _, body = self.request({"messages": ASK, **request})
                msg = body["choices"][0]["message"]
                self.assertNotIn("tool_calls", msg)
                self.assertEqual(msg["content"], text)
                self.engine.generate.assert_called_once()
                if request.get("tool_choice") == "none":
                    self.assertIsNone(self.engine.generate.call_args.kwargs["tools"])

    def test_duplicate_closers_regenerate_whole_batch_before_json_or_sse(self):
        tools = [{"function": {"name": "bash", "parameters": {
            "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]

        def call(value):
            return ("<tool_call>\n<function=bash>\n<parameter=command>\n" + value
                    + "\n</parameter>\n</function>\n</tool_call>")

        # Two complete calls followed by the extra closers from the incident.
        broken = call("discard-one") + call("discard-two") + ">\n</parameter>\n</function>\n</tool_call>"
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.engine.generate.reset_mock()
                self.engine.generate.side_effect = [
                    ("</think>Checking." + broken, 10, 61),
                    ("</think>" + call("first") + call("second"), 45, 52)]
                status, body = self.request({"messages": ASK, "tools": tools, "stream": stream,
                                             "max_tokens": 256, "reasoning_budget_tokens": 128})
                self.assertEqual(status, 200)
                first, retry = self.engine.generate.call_args_list
                self.assertEqual(first.kwargs, retry.kwargs)
                self.assertEqual(retry.args[0][:-1], first.args[0])
                self.assertEqual(retry.args[0][-1]["role"], "system")
                self.assertIn("malformed", retry.args[0][-1]["content"])
                self.assertNotIn("discard-", str(retry))
                self.assertNotIn("discard-", str(body))
                self.assertNotIn("<tool_call>", str(body))
                final = body[-1] if stream else body
                self.assertEqual(final["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(final["usage"]["total_tokens"], 97)
                if stream:
                    calls = [tc for frame in body for tc in frame["choices"][0]["delta"].get("tool_calls", [])]
                else:
                    calls = body["choices"][0]["message"]["tool_calls"]
                self.assertEqual([json.loads(tc["function"]["arguments"])["command"] for tc in calls],
                                 ["first", "second"])

    def test_repeated_malformed_batch_stops_cleanly(self):
        for text in (CALL.replace("check", "other"), CALL[:-12], CALL + CALL[:-12],
                     CALL + "<tool_call>bad</tool_call>", CALL + "></parameter></function></tool_call>",
                     "<function=check></function></function>",
                     CALL.replace("</function>", "<parameter=x>partial</function>")):
            with self.subTest(text=text):
                self.engine.generate.reset_mock()
                self.engine.generate.return_value = (text, 10, 4)
                status, body = self.request({"messages": ASK, "tools": TOOLS, "reasoning_effort": "off"})
                self.assertEqual(status, 200)
                self.assertEqual(self.engine.generate.call_count, 2)
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "stop")
                self.assertNotIn("tool_calls", choice["message"])
                self.assertNotIn("<", choice["message"]["content"])
                self.assertIn("reintento", choice["message"]["content"])

    def test_malformed_required_or_named_tool_returns_422_before_streaming(self):
        for choice in ("required", {"type": "function", "function": {"name": "check"}}):
            self.engine.generate.reset_mock()
            self.engine.generate.return_value = ("</think>" + CALL + "</tool_call>", 10, 12)
            status, body = self.request({"messages": ASK, "tools": TOOLS, "stream": True, "tool_choice": choice})
            self.assertEqual(status, 422)
            self.assertEqual(self.engine.generate.call_count, 2)
            self.assertEqual(body["error"]["type"], "tool_choice_error")

    def test_malformed_retry_still_checks_for_duplicates(self):
        self.engine.generate.side_effect = [("</think>" + CALL + ">", 10, 5), ("</think>" + CALL, 12, 4)]
        _, body = self.request({"messages": HISTORY, "tools": TOOLS})
        self.assertEqual(self.engine.generate.call_count, 2)
        self.assertNotIn("tool_calls", body["choices"][0]["message"])

    def test_malformed_second_attempt_cannot_escape_another_guard(self):
        self.engine.generate.side_effect = [("错误", 10, 2), (CALL + "</tool_call>", 12, 7)]
        _, frames = self.request({"messages": ASK, "tools": TOOLS, "stream": True, "reasoning_effort": "off"})
        self.assertEqual(self.engine.generate.call_count, 2)
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_call", json.dumps(frames))
        self.assertIn("reintento", frames[0]["choices"][0]["delta"]["content"])

    def test_named_tool_and_significant_whitespace(self):
        choice = {"type": "function", "function": {"name": "edit"}}
        edit = {"function": {"name": "edit", "parameters": {"properties": {"text": {"type": "string"}}}}}
        self.engine.generate.return_value = (
            "</think><tool_call>\n<function=edit>\n<parameter=text>\n  <think>literal</think> \n\n"
            "</parameter>\n</function>\n</tool_call>", 10, 20)
        status, body = self.request({"messages": ASK, "tools": [*TOOLS, edit], "tool_choice": choice})
        self.assertEqual(status, 200)
        self.assertEqual(self.engine.generate.call_args.kwargs["tools"], [edit])
        fn = body["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual(json.loads(fn["arguments"]), {"text": "  <think>literal</think> \n"})

    def test_bad_arguments_withhold_the_whole_batch(self):
        edit = {"function": {"name": "edit", "parameters": {
            "properties": {"text": {"type": "string"}, "count": {"type": "number"}}, "required": ["text"],
            "additionalProperties": False}}}
        valid = "<parameter=text>ok</parameter>"
        for args in ("", valid + "<parameter=extra>bad</parameter>", valid + "<parameter=count>NaN</parameter>"):
            with self.subTest(args=args):
                text = CALL + f"<tool_call><function=edit>{args}</function></tool_call>"
                self.engine.generate.reset_mock()
                self.engine.generate.return_value = ("</think>" + text, 10, 20)
                status, body = self.request({"messages": ASK, "tools": [*TOOLS, edit]})
                self.assertEqual(status, 200)
                msg = body["choices"][0]["message"]
                self.assertNotIn("tool_calls", msg)
                self.assertEqual(self.engine.generate.call_count, 2)
                self.assertNotIn("<", msg["content"])
        self.engine.generate.return_value = (
            f"</think>{CALL}<tool_call><function=edit>{valid}</function></tool_call>", 10, 20)
        _, body = self.request({"messages": ASK, "tools": [*TOOLS, edit]})
        calls = body["choices"][0]["message"]["tool_calls"]
        self.assertEqual([call["function"]["name"] for call in calls], ["check", "edit"])

    def test_partial_thinking_or_truncated_batch_cannot_execute_tools(self):
        for raw, tokens in [(CALL, 5), ("</think>" + CALL, 10), ("</think>" + CALL + CALL[:-12], 10)]:
            self.engine.generate.reset_mock()
            self.engine.generate.return_value = (raw, 10, tokens)
            _, body = self.request({"messages": ASK, "max_tokens": 10, "tools": TOOLS})
            choice = body["choices"][0]
            self.assertNotIn("tool_calls", choice["message"])
            self.assertNotIn("<tool_call>", json.dumps(choice["message"]))
            self.assertEqual(choice["finish_reason"], "length")
            self.engine.generate.assert_called_once()

    def test_cjk_retry_cannot_reintroduce_duplicate_tool(self):
        self.engine.generate.side_effect = [("错误", 10, 2), (CALL, 12, 4)]
        _, body = self.request({"messages": HISTORY, "tools": TOOLS, "reasoning_effort": "off"})
        self.assertEqual(self.engine.generate.call_count, 2)
        self.assertNotIn("tool_calls", body["choices"][0]["message"])
        args, kwargs = self.engine.generate.call_args
        self.assertEqual(kwargs["effort"], "off")
        self.assertIsNone(kwargs["budget"])
        self.assertEqual(args[0][:-1], server._normalize_messages(HISTORY))
        self.assertEqual(args[0][-1]["role"], "system")

    def test_all_guards_share_one_retry(self):
        self.engine.generate.side_effect = [("</think>" + CALL, 10, 4), ("</think>中文", 12, 5)]
        _, body = self.request({"messages": HISTORY, "tools": TOOLS})
        self.assertEqual(body["choices"][0]["message"]["content"], "中文")
        self.assertEqual(self.engine.generate.call_count, 2)

    def test_failed_required_call_is_not_a_worker_outage(self):
        status, body = self.request({"messages": ASK, "tools": TOOLS, "tool_choice": "required"})
        self.assertEqual(self.engine.generate.call_count, 2)
        self.assertEqual(status, 422)
        self.assertEqual(body["error"]["type"], "tool_choice_error")

    def test_read_after_edit_is_not_a_loop(self):
        history = HISTORY + [
            {"role": "assistant", "tool_calls": [{"id": "b", "function": {"name": "edit", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "Changed"},
        ]
        self.engine.generate.return_value = ("</think>" + CALL, 10, 4)
        _, frames = self.request({"messages": history, "tools": TOOLS, "stream": True})
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(frames[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "check")
        self.assertEqual(self.engine.generate.call_count, 1)

    def test_bad_context_and_engine_failure_before_sse_headers(self):
        self.engine.generate.side_effect = [server.ContextLimit("context full"), BrokenPipeError()]
        status, body = self.request({"messages": ASK, "stream": True})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "context_length_exceeded")
        self.assertEqual(self.request({"messages": ASK, "stream": True})[0], 503)
        self.assertEqual(self.request(health=True)[0], 200)
        self.engine.is_alive.return_value = False
        self.assertEqual(self.request(health=True)[0], 503)


class StreamingAndMaskContract(unittest.TestCase):
    def _make_fake_proc(self, stdout_lines):
        import io
        from types import SimpleNamespace

        stdin = io.StringIO()
        real_write = stdin.write

        def recording_write(s):
            return real_write(s)

        stdin.write = recording_write
        stdin.flush = lambda: None
        out_iter = iter(stdout_lines)

        class FakeStdout:
            def readline(self):
                return next(out_iter, "")

        return SimpleNamespace(
            stdin=stdin,
            stdout=FakeStdout(),
            poll=lambda: None,
            communicate=lambda *a, **k: ("", ""),
            kill=lambda: None,
        )

    def _make_tok(self):
        from types import SimpleNamespace

        encode_calls = []

        def encode(text, add_special_tokens=False):
            encode_calls.append(text)
            return [ord(c) % 200 + 10 for c in text]

        return SimpleNamespace(
            encode=encode,
            decode=lambda ids, skip_special_tokens=False: "".join(chr((i % 26) + 97) for i in ids),
            apply_chat_template=lambda msgs, **kw: "\n".join(m.get("content", "") for m in msgs),
            convert_tokens_to_ids=lambda s: {"</think>": 248069, "<|im_end|>": 248044, "<|endoftext|>": 248046}.get(s, -1),
            get_vocab=lambda: {f"t{i}": i for i in range(64)},
            all_special_ids=[248044, 248046, 248069],
            eos_token_id=248044,
            _encode_calls=encode_calls,
        )

    def test_sreq_option_formatting_and_streaming_frames(self):
        import serve.qwen4_runtime as rt

        self.assertEqual(rt.format_stream_options(None, False), "-")
        cfg = rt.SamplingConfig(
            temperature=0.6, top_k=40, top_p=0.95, min_p=0.05,
            repetition_penalty=1.1, presence_penalty=0.2, seed=42, no_cache=True,
        )
        opts = rt.format_stream_options(cfg, ban_cjk=True)
        for token in ("temp=0.6", "top_k=40", "top_p=0.95", "min_p=0.05",
                      "rep_pen=1.1", "pres_pen=0.2", "seed=42", "no_cache=1", "ban_cjk=1"):
            self.assertIn(token, opts)

        proc = self._make_fake_proc([
            "READY\n",
            "PRG 1 512 1024\n",
            "TOK 1 10,20\n",
            "TOK 1 30\n",
            "END 1 stop 0 1024 12.5 290.0 4.50\n",
            "ERR 2 context_length_exceeded\n",
        ])
        eng = rt.Qwen4Engine.__new__(rt.Qwen4Engine)
        eng._connect(self._make_tok(), proc, 131072, True, prefix_cache=True, preserve_short_prefix=True, use_sreq=True)

        progs, chunks = [], []
        out, reason = eng._run_ids_stream(
            [1, 2, 3], 16, opts=opts,
            on_progress=lambda d, t: progs.append((d, t)),
            on_token_ids=lambda c: chunks.append(list(c)),
        )
        self.assertEqual(out, [10, 20, 30])
        self.assertEqual(reason, "stop")
        self.assertEqual(progs, [(512, 1024)])
        self.assertEqual(chunks, [[10, 20], [30]])
        sent = proc.stdin.getvalue().splitlines()[0]
        self.assertTrue(sent.startswith(f"SREQ 1 16 {opts} 1,2,3"))

        with self.assertRaises(rt.ContextLimit):
            eng._run_ids_stream([1, 2, 3], 16, opts="-")

    def test_sreq_cancel_emits_cancel_frame(self):
        import threading
        import serve.qwen4_runtime as rt

        cancel_ev = threading.Event()
        lines = iter(["READY\n", "PRG 1 128 1024\n", "END 1 cancelled 0 128 5.0 0.0 1.00\n"])

        class CancelStdout:
            def readline(self):
                line = next(lines, "")
                if line.startswith("PRG "):
                    cancel_ev.set()
                return line

        proc = self._make_fake_proc([])
        proc.stdout = CancelStdout()
        eng = rt.Qwen4Engine.__new__(rt.Qwen4Engine)
        eng._connect(self._make_tok(), proc, 131072, True, use_sreq=True)

        out, reason = eng._run_ids_stream([1, 2, 3], 32, opts="-", cancel_event=cancel_ev)
        self.assertEqual(out, [])
        self.assertEqual(reason, "cancelled")
        self.assertIn("CANCEL 1\n", proc.stdin.getvalue())

    def test_build_cjk_ban_mask_protects_specials(self):
        import os
        import struct
        import tempfile
        from types import SimpleNamespace
        import serve.qwen4_runtime as rt

        b2u = {v: k for k, v in rt._bytes_to_unicode_inv().items()}
        enc_piece = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))

        vocab = {
            enc_piece("hola"): 10,
            "<|eos|>": 15,
            enc_piece("中"): 16,
            enc_piece("文"): 17,
            "<|im_end|>": 248044,
            "<|endoftext|>": 248046,
            "</think>": 248069,
        }
        for i in range(32, 48):  # Full CJK tile at tile index 2
            vocab[enc_piece(chr(0x4E00 + i))] = i
        tok = SimpleNamespace(
            get_vocab=lambda: vocab,
            all_special_ids=[15, 16, 248044, 248046, 248069],
            eos_token_id=15,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = rt.build_cjk_ban_mask(tok, out_path=os.path.join(tmp, "mask.bin"))
            self.assertIsNotNone(path)
            with open(path, "rb") as fh:
                raw = fh.read()
            self.assertEqual(len(raw), rt.VOCAB_SIZE // 8)
            words = struct.unpack(f"<{rt.VOCAB_SIZE // 16}H", raw)
            is_banned = lambda tid: bool((words[tid >> 4] >> (tid & 15)) & 1)
            self.assertFalse(is_banned(10))
            self.assertFalse(is_banned(15))
            self.assertFalse(is_banned(16))  # special id exempt even with CJK text
            self.assertTrue(is_banned(17))
            self.assertEqual(words[2], 0xFFFF)
            self.assertFalse(is_banned(248044))
            self.assertFalse(is_banned(248046))
            self.assertFalse(is_banned(248069))

    def test_preserve_short_prefix_retains_token_prefix(self):
        import serve.qwen4_runtime as rt

        tok = self._make_tok()
        proc = self._make_fake_proc(["READY\n"])
        eng = rt.Qwen4Engine.__new__(rt.Qwen4Engine)
        eng._connect(tok, proc, 262144, True, prefix_cache=True, preserve_short_prefix=True, use_sreq=True)
        eng._split_lines = True

        prefix = "".join(f"line_{i:04d} abcdefghijklmnopqrstuvwxyz\n" for i in range(2200))
        self.assertGreater(len(prefix), 70000)
        suffix1 = "Z1_question"
        ids1 = eng._encode(prefix + suffix1)
        self.assertEqual(len(ids1), len(prefix + suffix1))
        self.assertIsNotNone(eng._token_prefix)

        # Short probe must NOT wipe _token_prefix when preserve_short_prefix=True
        probe_ids = eng._encode("short probe prompt")
        self.assertEqual(len(probe_ids), len("short probe prompt"))
        self.assertIsNotNone(eng._token_prefix)

        before_calls = len(tok._encode_calls)
        suffix2 = "Z2_follow_up"
        ids2 = eng._encode(prefix + suffix2)
        self.assertEqual(len(ids2), len(prefix + suffix2))
        self.assertEqual(len(tok._encode_calls), before_calls + 1)
        self.assertLess(len(tok._encode_calls[-1]), 10000)


if __name__ == "__main__":
    unittest.main()
