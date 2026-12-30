import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from corvus.__main__ import main
from corvus.sessions import open_store


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", HOME=str(self.home)))
        self.ask = self.enterContext(patch("corvus.ollama.ask"))
        self.ask.side_effect = lambda *args: iter_stream()

    def cli(self, *args, prompts=()):
        output = io.StringIO()
        with patch("sys.argv", ["corvus", *args]), redirect_stdout(output):
            with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                main()
        return output.getvalue()

    def test_resume_across_models(self):
        self.cli("chat", "--model", "old", prompts=["hello 🐦"])
        self.assertIn("hello 🐦", self.cli("sessions"))
        self.cli("resume", "1", "--model", "new", prompts=["again"])
        self.ask.assert_called_with("again", "new", [
            {"role": "user", "content": "hello 🐦"},
            {"role": "assistant", "content": "answer"},
        ])
        self.cli("resume", "1", prompts=["third"])
        self.assertEqual(self.ask.call_args.args[1], "new")
        with open_store() as store:
            rows = list(store.messages(1))
            self.assertEqual([r["model"] for r in rows], ["old"] * 2 + ["new"] * 4)
            self.assertTrue(all(r["provider"] == "ollama" for r in rows))

    def test_clear_and_empty_chat(self):
        self.cli("chat", prompts=["/clear", "/context"])
        self.cli("chat", prompts=["first", "/clear", "second", "/clear"])
        self.assertEqual(self.ask.call_args.args[2], [])
        with open_store() as store:
            self.assertEqual([r["title"] for r in store.recent()], ["second", "first"])
        self.assertNotIn("second", self.cli("export", "1"))

    def test_temporary_and_ask_skip_storage(self):
        self.cli("chat", "--temporary", prompts=["secret", "/clear", "secret"])
        self.cli("ask", "secret")
        self.assertFalse((self.home / ".local/share/corvus").exists())

    def test_interruption_survives_restart(self):
        def interrupted(*args):
            yield "partial"
            raise KeyboardInterrupt

        self.ask.side_effect = interrupted
        self.cli("chat", prompts=["start"])
        self.assertIn("partial\n[Response interrupted by user]", self.cli("resume", "1",
                      prompts=["/context"]).replace("\\n", "\n"))
        self.assertIn(", interrupted)", self.cli("export", "1"))

    def test_source_paths_reloaded_without_new_defaults(self):
        note = self.home / "work.md"
        note.write_text("earlier version")
        self.cli("chat", "--no-config", "--context", str(note), prompts=["start"])
        note.write_text("current version")
        with patch("corvus.config.load_config", side_effect=AssertionError):
            self.cli("resume", "1", prompts=["continue"])
        self.assertIn("current version", self.ask.call_args.args[2][0]["content"])
        self.assertNotIn("version", self.cli("export", "1"))
        note.unlink()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("resume", "1")

    def test_provider_failure_preserves_prompt(self):
        self.ask.side_effect = httpx.HTTPError("unavailable")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.cli("chat", prompts=["retain this"])
        transcript = self.cli("export", "1")
        self.assertIn("retain this", transcript)
        self.assertNotIn("## Assistant", transcript)

    def test_missing_session(self):
        for command in ("resume", "export"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.cli(command, "999")
            self.assertEqual(error.exception.code, 2)


def iter_stream():
    yield "answer"
