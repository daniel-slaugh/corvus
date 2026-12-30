import io
import json
import sqlite3
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from corvus import storage
from corvus.__main__ import main


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict("os.environ", HOME=str(self.home)))
        self.enterContext(chdir(self.home))
        self.path = self.home / ".local/share/corvus/corvus.db"
        self.ask = self.enterContext(
            patch("corvus.ollama.ask", side_effect=lambda *_: io.StringIO("reply"))
        )
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def cli(self, *args, prompts=()):
        output = io.StringIO()
        with patch("sys.argv", ["corvus", *args]), redirect_stdout(output):
            with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                main()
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
        self.assertEqual(self.ask.call_count, 4)
        self.assertFalse(self.path.parent.exists())

    def test_restart_override_and_activity_order(self):
        self.cli("chat", "--model", "one", prompts=["Daniel's chat"])
        self.cli("chat", "--model", "two", prompts=["newer"])
        self.assertEqual(self.cli("sessions").splitlines()[1].split()[0], "2")
        self.cli("resume", "1", "--model", "three", prompts=["continue"])
        self.ask.assert_called_with("continue", "three", [
            {"role": "user", "content": "Daniel's chat"},
            {"role": "assistant", "content": "reply"},
        ])
        rows = self.messages()
        self.assertEqual([r["model"] for r in rows], ["one", "one", "three", "three"])
        self.assertTrue(all(r["provider"] == "ollama" and r["status"] == "complete"
                            for r in rows))
        lines = self.cli("sessions").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[1].startswith("1\t"))
        self.assertTrue(lines[1].endswith("\tthree\tDaniel's chat"))
        self.cli("resume", "1", prompts=["again"])
        self.assertEqual(self.ask.call_args.args[1], "three")

    def test_interrupted_stream(self):
        def stream(*args):
            yield "partial"
            raise KeyboardInterrupt

        self.ask.side_effect = stream
        self.cli("chat", prompts=["question"])
        user, reply = self.messages()
        self.assertEqual(user["status"], "complete")
        self.assertEqual(reply["status"], "interrupted")
        self.assertEqual(reply["content"], "partial\n[Response interrupted by user]")
        history = json.loads(self.cli("resume", "1", prompts=["/context"]))
        self.assertEqual(history[-1]["content"], reply["content"])

    def test_prompt_committed_before_provider_failure(self):
        def stream(*args):
            self.assertEqual(self.messages()[0]["content"], "persist me")
            yield "incomplete"
            raise httpx.HTTPError("offline")

        self.ask.side_effect = stream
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
        self.assertEqual(self.ask.call_args.args[2], context)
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
        self.assertEqual(self.ask.call_count, 1)
        self.assertEqual(self.cli("export", "1"), (
            "# héllo\n\n## User (ollama / one)\n\nhéllo\n\n"
            "## Assistant (ollama / one)\n\nreply\n"
        ))

    def test_invalid_ids(self):
        for command in ("resume", "export"):
            for value in ("missing", "0", "-1", "42", str(2**64)):
                with self.subTest(command=command, value=value):
                    with self.assertRaises(SystemExit) as error:
                        self.cli(command, value)
                    self.assertEqual(error.exception.code, 2)
        self.ask.assert_not_called()
