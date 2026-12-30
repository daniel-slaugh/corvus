import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from corvus.__main__ import run
from corvus.providers.base import ProviderError
from tests.fake_provider import FakeProvider


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch("corvus.config.load_config", return_value={}))
        self.provider = FakeProvider()

    def run_chat(self, *prompts):
        with patch("sys.argv", ["corvus", "chat", "--temporary", "--no-config"]):
            with patch("builtins.input", side_effect=prompts):
                run(self.provider)

    def test_model_discovery(self):
        with patch("sys.argv", ["corvus", "models"]):
            run(self.provider)
        self.assertEqual(self.output.getvalue(), "Provider\tModel\tInference\nfake\tone\tlocal\nfake\ttwo\tlocal\n")

    def test_ask_prints_before_reading_next_event(self):
        def fragments():
            yield "Hello"
            self.assertEqual(self.output.getvalue(), "Hello")
            yield " world"

        self.provider.stream = fragments
        with patch("sys.argv", ["corvus", "ask", "hi", "--no-config"]):
            run(self.provider)
        self.assertEqual(self.output.getvalue(), "Hello world\n")
        self.assertEqual(self.provider.closed, 1)

    def test_one_shot_interrupt_exits_without_marker(self):
        def fragments():
            yield "partial"
            raise KeyboardInterrupt

        self.provider.stream = fragments
        with patch("sys.argv", ["corvus", "ask", "hi", "--no-config"]):
            with self.assertRaises(SystemExit) as exit:
                run(self.provider)
        self.assertEqual(exit.exception.code, 130)
        self.assertEqual(self.output.getvalue(), "partial\n")
        self.assertEqual(self.provider.closed, 1)

    def test_chat_sends_complete_reply_on_next_turn(self):
        self.provider.stream = lambda: ["one", " two"]
        self.run_chat("first", "second", "/exit")
        self.assertEqual(self.provider.requests[-1][0], [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "one two"},
            {"role": "user", "content": "second"},
        ])

    def test_interrupt_before_first_fragment(self):
        def interrupt():
            raise KeyboardInterrupt

        self.provider.stream = interrupt
        self.run_chat("hello", "/context", "/exit")
        marker, history = self.output.getvalue().split("\n", 1)
        self.assertEqual(marker, "[Response interrupted by user]")
        self.assertEqual(json.loads(history), [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": marker},
        ])
        self.assertEqual(self.provider.closed, 1)

    def test_interrupt_while_printing_closes_suspended_stream(self):
        self.provider.stream = lambda: ["partial", "unused"]
        with patch.object(self.output, "flush", side_effect=KeyboardInterrupt):
            self.run_chat("hello", "/context", "/exit")
        self.assertEqual(self.provider.closed, 1)
        partial = "partial\n[Response interrupted by user]"
        history = self.output.getvalue().removeprefix(partial + "\n")
        self.assertEqual(json.loads(history), [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": partial},
        ])

    def test_interrupt_at_input_exits(self):
        self.run_chat(KeyboardInterrupt)
        self.assertFalse(self.provider.requests)

    def test_provider_errors_are_not_interruptions(self):
        def fail():
            yield "partial"
            raise ProviderError("model unavailable")

        self.provider.stream = fail
        with self.assertRaises(SystemExit) as exit:
            self.run_chat("hello")
        self.assertEqual(exit.exception.code, 1)
        self.assertIn("model unavailable", self.errors.getvalue())
        self.assertNotIn("interrupted", self.output.getvalue())
        self.assertEqual(self.provider.closed, 1)
