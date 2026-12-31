import io
import json
import sqlite3
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from corvus import storage
from corvus.__main__ import run
from corvus.providers.base import ProviderError
from tests.fake_provider import FakeProvider


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict("os.environ", HOME=str(self.home), CORVUS_CONFIG=""))
        self.enterContext(chdir(self.home))
        self.path = self.home / ".local/share/corvus/corvus.db"
        self.provider = FakeProvider()
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def cli(self, *args, prompts=()):
        output = io.StringIO()
        with patch("sys.argv", ["corvus", *args]), redirect_stdout(output):
            with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                run(self.provider)
        return output.getvalue()

    def messages(self, session_id=1):
        with storage.connect() as db:
            return storage.load_session(db, session_id).messages

    def test_initialization_and_empty_chat(self):
        self.cli("chat", prompts=[" ", "/context", "/clear"])
        self.assertTrue(self.path.is_file())
        with storage.connect() as db:
            self.assertEqual(storage.list_sessions(db), [])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
            self.assertEqual(db.execute("PRAGMA foreign_keys").fetchone()[0], 1)

    def test_invalid_input_budgets(self):
        for args in [("ask", "hi"), ("chat",), ("resume", "1")]:
            for value in ("0", "-1", "1.5", "x"):
                with self.subTest(args=args, value=value), self.assertRaises(SystemExit) as error:
                    self.cli(*args, "--input-budget", value)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.provider.requests)

    def test_budget_errors_before_inference_and_storage(self):
        with self.assertRaises(SystemExit) as error:
            self.cli("ask", "large", "--input-budget", "5")
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.cli("ask", "fits", "--input-budget", "5"), "reply\n")
        output = self.cli("chat", "--input-budget", "5",
                          prompts=["large", "/context large", "fits"])
        self.assertEqual(output, "reply\n")
        self.assertEqual(self.errors.getvalue().count("Mandatory context"), 3)
        self.assertEqual(len(self.provider.requests), 2)
        self.assertEqual([r["content"] for r in self.messages()], ["fits", "reply"])

    def test_resume_budget_and_preview_preserve_full_transcript(self):
        self.cli("chat", prompts=["one", "two"])
        args = ("resume", "1", "--input-budget", "16")
        before = [tuple(row) for row in self.messages()]
        with patch.object(self.provider, "location", side_effect=AssertionError):
            preview = json.loads(self.cli(*args, prompts=["/context next"]))
        self.assertEqual([m["content"] for m in preview], ["two", "reply", "next"])
        self.assertEqual(len(self.provider.requests), 2)
        self.assertEqual([tuple(row) for row in self.messages()], before)
        self.assertIn("Estimated input tokens: 16", self.errors.getvalue())
        self.errors.truncate(0)
        self.errors.seek(0)
        self.assertEqual(self.cli(*args, prompts=["next"]), "reply\n")
        self.assertEqual(self.provider.requests[-1][0], preview)
        for text in ("Estimated input tokens: 16", "Budget: 16", "Omitted history messages: 2"):
            self.assertIn(text, self.errors.getvalue())
        self.assertEqual([r["content"] for r in self.messages()],
                         ["one", "reply", "two", "reply", "next", "reply"])
        self.assertEqual(len(json.loads(self.cli("resume", "1", prompts=["/context"]))), 6)

    def test_first_message_rollback(self):
        with storage.connect() as db:
            db.execute("""CREATE TRIGGER reject BEFORE INSERT ON messages
                          BEGIN SELECT RAISE(ABORT, 'failed'); END""")
            with self.assertRaises(sqlite3.IntegrityError):
                storage.append_message(db, None, "user", "hello", "local", "test")
            self.assertEqual(storage.list_sessions(db), [])

    def test_temporary_and_ask_do_not_open_database(self):
        self.cli("chat", "--temporary", prompts=["first", "second", "/clear", "third"])
        self.cli("ask", "once")
        self.assertEqual(len(self.provider.requests), 4)
        self.assertFalse(self.path.parent.exists())

    def test_restart_override_and_activity_order(self):
        self.cli("chat", "--model", "one", prompts=["Daniel's chat"])
        self.cli("chat", "--model", "two", prompts=["newer"])
        self.assertEqual(self.cli("sessions").splitlines()[1].split()[0], "2")
        self.cli("resume", "1", "--model", "three", prompts=["continue"])
        self.assertEqual(self.provider.requests[-1], ([
            {"role": "user", "content": "Daniel's chat"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "continue"},
        ], "three"))
        rows = self.messages()
        self.assertEqual([r["model"] for r in rows], ["one", "one", "three", "three"])
        self.assertTrue(all(r["provider"] == "fake" and r["status"] == "complete"
                            for r in rows))
        lines = self.cli("sessions").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[1].startswith("1\t"))
        self.assertTrue(lines[1].endswith("\tthree\tDaniel's chat"))
        self.cli("resume", "1", prompts=["again"])
        self.assertEqual(self.provider.requests[-1][1], "three")

    def test_resume_preserves_previous_provider_metadata(self):
        with storage.connect() as db:
            session_id = storage.append_message(db, None, "user", "hi", "ollama", "one")
            storage.append_message(db, session_id, "assistant", "hello", "ollama", "one")

        self.cli("resume", str(session_id), "--model", "fake/one", prompts=["continue"])
        self.assertEqual(self.provider.requests, [([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "continue"},
        ], "one")])
        self.assertEqual([row["provider"] for row in self.messages(session_id)],
                         ["ollama", "ollama", "fake", "fake"])

    def test_interrupted_stream(self):
        def stream():
            yield "partial"
            raise KeyboardInterrupt

        self.provider.stream = stream
        self.cli("chat", prompts=["question"])
        user, reply = self.messages()
        self.assertEqual(user["status"], "complete")
        self.assertEqual(reply["status"], "interrupted")
        self.assertEqual(reply["content"], "partial\n[Response interrupted by user]")
        history = json.loads(self.cli("resume", "1", prompts=["/context"]))
        self.assertEqual(history[-1]["content"], reply["content"])

    def test_prompt_committed_before_provider_failure(self):
        def stream():
            self.assertEqual(self.messages()[0]["content"], "persist me")
            yield "incomplete"
            raise ProviderError("offline")

        self.provider.stream = stream
        with self.assertRaises(SystemExit) as error:
            self.cli("chat", prompts=["persist me"])
        self.assertEqual(error.exception.code, 1)
        self.assertEqual([r["role"] for r in self.messages()], ["user"])

    def test_context_reload_isolation_and_clear(self):
        config = self.home / ".config/corvus/config.toml"
        config.parent.mkdir(parents=True)
        config.write_text("""
[defaults]
workspace = "original"
[workspaces.original]
root = "~/original"
context = ["base.md"]
[workspaces.other]
root = "~/other"
context = ["base.md"]
""")
        for name in ("original", "other"):
            Path(name).mkdir()
            Path(name, "base.md").write_text(name)
        Path("system.md").write_text("old")
        Path("extra.md").write_text("extra")
        self.cli("chat", "--system", "system.md", "--context", "extra.md", prompts=["hi"])
        config.write_text(config.read_text().replace('"original"', '"other"'))
        Path("system.md").write_text("new")
        Path("original/base.md").write_text("updated")
        with chdir("other"):
            output = self.cli("resume", "1", prompts=["/context", "/clear", "fresh"])
        context = [
            {"role": "system", "content": "new"},
            {"role": "user", "content": "Reference material from base.md:\n\nupdated"},
            {"role": "user", "content": "Reference material from extra.md:\n\nextra"},
        ]
        self.assertEqual(json.loads(output.removesuffix("reply\n")), context + [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "reply"},
        ])
        self.assertEqual(self.provider.requests[-1][0], context + [
            {"role": "user", "content": "fresh"},
        ])
        self.assertEqual([r["content"] for r in self.messages()], ["hi", "reply"])
        self.assertEqual(self.messages(2)[0]["content"], "fresh")
        restored = json.loads(self.cli("resume", "2", prompts=["/context"]))
        self.assertEqual(restored[:-2], context)

    def test_missing_file_blocks_resume_but_export_works(self):
        Path("notes.md").write_text("private reference")
        self.cli("chat", "--context", "notes.md", "--model", "one", prompts=["héllo"])
        Path("notes.md").unlink()
        with self.assertRaises(SystemExit) as error:
            self.cli("resume", "1", prompts=["more"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("notes.md", self.errors.getvalue())
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(self.cli("export", "1"), (
            "# héllo\n\n## User (fake / one)\n\nhéllo\n\n"
            "## Assistant (fake / one)\n\nreply\n"
        ))

    def test_invalid_ids(self):
        for command in ("resume", "export"):
            for value in ("missing", "0", "-1", "42", str(2**64)):
                with self.subTest(command=command, value=value):
                    with self.assertRaises(SystemExit) as error:
                        self.cli(command, value)
                    self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.provider.requests)
