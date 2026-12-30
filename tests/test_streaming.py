import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from corvus.__main__ import main


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.stream = self.enterContext(patch("corvus.ollama.httpx.stream"))
        self.response = self.stream.return_value.__enter__.return_value

    def run_chat(self, *prompts):
        with patch("sys.argv", ["corvus", "chat", "--temporary", "--no-config"]):
            with patch("builtins.input", side_effect=prompts):
                main()

    def test_ask_prints_before_reading_next_event(self):
        def lines():
            yield '{"message":{"content":"Hello"},"done":false}'
            self.assertEqual(self.output.getvalue(), "Hello")
            yield ""
            yield '{"message":{"content":" world"},"done":true}'

        self.response.iter_lines.side_effect = lines
        with patch("sys.argv", ["corvus", "ask", "hi", "--no-config"]):
            main()
        self.assertEqual(self.output.getvalue(), "Hello world\n")
        payload = self.stream.call_args.kwargs["json"]
        self.assertIs(payload["stream"], True)
        self.assertIs(payload["think"], False)
        self.stream.return_value.__exit__.assert_called_once()

    def test_chat_sends_complete_reply_on_next_turn(self):
        self.response.iter_lines.return_value = [
            '{"message":{"content":"one"},"done":false}',
            '{"message":{"content":" two"},"done":false}',
            '{"done":true}',
        ]
        self.run_chat("first", "second", "/exit")
        self.assertEqual(self.stream.call_args.kwargs["json"]["messages"], [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "one two"},
            {"role": "user", "content": "second"},
        ])

    def test_interrupt_before_first_fragment(self):
        self.response.iter_lines.side_effect = KeyboardInterrupt
        self.run_chat("hello", "/context", "/exit")
        marker, history = self.output.getvalue().split("\n", 1)
        self.assertEqual(marker, "[Response interrupted by user]")
        self.assertEqual(json.loads(history), [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": marker},
        ])
        self.stream.return_value.__exit__.assert_called_once()

    def test_interrupt_while_printing_closes_suspended_stream(self):
        self.response.iter_lines.return_value = [
            '{"message":{"content":"partial"},"done":false}',
            '{"message":{"content":"unused"},"done":true}',
        ]
        with patch.object(self.output, "flush", side_effect=KeyboardInterrupt):
            self.run_chat("hello", "/context", "/exit")
        self.stream.return_value.__exit__.assert_called_once()
        partial = "partial\n[Response interrupted by user]"
        history = self.output.getvalue().removeprefix(partial + "\n")
        self.assertEqual(json.loads(history), [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": partial},
        ])

    def test_interrupt_at_input_exits(self):
        self.run_chat(KeyboardInterrupt)
        self.stream.assert_not_called()

    def test_provider_errors_are_not_interruptions(self):
        for lines, error in [
            (['{"error":"model unavailable"}'], "model unavailable"),
            (["invalid json"], "Invalid Ollama"),
            (['{"message":{"content":"partial"},"done":false}'], "before completion"),
        ]:
            with self.subTest(error=error):
                self.response.iter_lines.return_value = lines
                with self.assertRaises(SystemExit) as exit:
                    self.run_chat("hello")
                self.assertEqual(exit.exception.code, 1)
                self.assertIn(error, self.errors.getvalue())
                self.assertNotIn("interrupted", self.output.getvalue())
