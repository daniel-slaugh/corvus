import io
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


class RoutingTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(chdir(home))
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch.dict("os.environ", HOME=str(home), CORVUS_CONFIG=""))
        self.config = home / ".config/corvus/config.toml"
        self.config.parent.mkdir(parents=True)
        self.local = FakeProvider("ollama")
        self.remote = FakeProvider("other", "remote")
        self.send = self.enterContext(patch.object(self.remote, "chat", wraps=self.remote.chat))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        Path("notes.md").write_text("private")
        Path("system.md").write_text("instructions")

    def cli(self, *args, prompts=(), tty=True):
        output = io.StringIO()
        with patch("sys.argv", ["corvus", *args]), redirect_stdout(output):
            with patch("sys.stdin.isatty", return_value=tty):
                with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                    run(self.local, self.remote)
        return output.getvalue()

    def workspace(self, privacy, extra=""):
        self.config.write_text(f"""
[defaults]
workspace = "work"
[workspaces.work]
root = "~"
context = ["notes.md"]
privacy = "{privacy}"
{extra}
""")

    def test_namespaces_and_precedence(self):
        self.cli("ask", "hi", "--model", "myorg/llama:1")
        self.cli("ask", "hi", "--model", "ollama/other/llama:1")
        self.assertEqual([r[1] for r in self.local.requests], ["myorg/llama:1", "other/llama:1"])
        self.config.write_text('[defaults]\nprovider="other"\nmodel="demo"')
        self.cli("chat", prompts=["hello", "yes"])
        self.config.unlink()
        self.cli("resume", "1", prompts=["second", "y"])
        self.cli("resume", "1", "--model", "replacement", prompts=["third", "yes"])
        self.cli("resume", "1", "--model", "ollama/other/apple", prompts=["fourth"])
        self.cli("resume", "1", prompts=["fifth"])
        self.assertEqual([r[1] for r in self.remote.requests], ["demo", "demo", "replacement"])
        self.assertEqual(self.local.requests[-1][1], "other/apple")
        with storage.connect() as db:
            rows = storage.load_session(db, 1).messages
        self.assertEqual([(r["provider"], r["model"]) for r in rows[::2]], [
            ("other", "demo"), ("other", "demo"), ("other", "replacement"),
            ("ollama", "other/apple"), ("ollama", "other/apple"),
        ])

    def test_disabled_unknown_and_invalid(self):
        for settings, args in [
            ('[providers.other]\nenabled=false', ("ask", "hi", "--model", "other/name")),
            ('[providers.other]\nenabled=false', ("models", "--provider", "other")),
            ('[providers.other]\nenabled="true"', ("models",)),
            ('[defaults]\nprovider="missing"', ("ask", "hi")),
            ('[providers.missing]', ("models",)),
            ('[workspaces.work]\nroot="."\nprivacy="public"', ("models",)),
            ("", ("ask", "hello", "--model", "unknown//model")),
            ("", ("ask", "hello", "--model", "ollama/")),
            ("", ("models", "--provider", "unknown")),
        ]:
            with self.subTest(settings=settings, args=args):
                self.config.write_text(settings)
                with self.assertRaises(SystemExit) as error:
                    self.cli(*args)
                self.assertEqual(error.exception.code, 2)
        self.send.assert_not_called()
        self.assertFalse(self.local.requests)

    def test_discovery(self):
        self.assertIn("other\tone\tremote", self.cli("models"))
        with patch.object(self.remote, "list_models", side_effect=ProviderError("offline")) as discover:
            self.assertIn("ollama\ttwo\tlocal", self.cli("models"))
            self.assertIn("other: offline", self.errors.getvalue())
            self.cli("models", "--provider", "ollama")
            self.config.write_text("[providers.other]\nenabled=false")
            self.assertNotIn("other", self.cli("models"))
            discover.assert_called_once()

    def test_local_only_project_and_explicit_files(self):
        for workspace, project in [("local", "unrestricted"), ("confirm", "local")]:
            self.workspace(workspace, f'[workspaces.work.projects.x]\nprivacy="{project}"')
            self.cli("chat", "--temporary", "--model", "other/a", "--project", "x",
                     prompts=["hello"])
        self.workspace("unrestricted")
        for flag in ("--context", "--system"):
            with self.assertRaises(SystemExit):
                self.cli("ask", "secret", "--model", "other/a", flag, "notes.md")
        self.assertNotIn("[y/N]", self.errors.getvalue())
        self.send.assert_not_called()

    def test_confirm_scope_and_status(self):
        self.workspace("confirm", '[profiles.p]\nsystem="system.md"\nprivacy="unrestricted"')
        output = self.cli("chat", "--model", "other/a", "--profile", "p",
                          prompts=["first", "YES", "next", "/status", "/clear", "again", "no"])
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(self.errors.getvalue().count("[y/N]"), 2)
        for text in ("Provider: other", "Model: a", "Inference: remote", "Privacy: confirm",
                     "Workspace: work", "Profile: p", "Session: 1", "Context files: 1",
                     "History messages: 4"):
            self.assertIn(text, output)
        for name in ("system.md", "notes.md", "History messages: 0"):
            self.assertIn(name, self.errors.getvalue())
        self.assertNotIn("private", self.errors.getvalue())
        self.cli("resume", "1", prompts=["rejected", "n"])
        self.assertIn("History messages: 4", self.errors.getvalue())
        self.assertEqual(self.send.call_count, 2)
        with storage.connect() as db:
            self.assertEqual(len(storage.list_sessions(db)), 1)
            self.assertEqual(len(storage.load_session(db, 1).messages), 4)

    def test_budgeted_authorization_counts_only_transmitted_history(self):
        self.cli("chat", prompts=["one", "two"])
        args = ("resume", "1", "--model", "other/a", "--input-budget", "16")
        self.cli(*args, prompts=["/context next"])
        self.assertNotIn("[y/N]", self.errors.getvalue())
        self.cli(*args, prompts=["next", "yes"])
        self.assertIn("History messages: 2", self.errors.getvalue())
        self.assertNotIn("History messages: 4", self.errors.getvalue())
        self.assertEqual([m["content"] for m in self.remote.requests[0][0]],
                         ["two", "reply", "next"])

    def test_rejection_and_noninteractive(self):
        for answer in ("", "no", "maybe", EOFError, KeyboardInterrupt):
            with self.assertRaises(SystemExit):
                self.cli("ask", "secret", "--model", "other/m", prompts=[answer])
        self.cli("chat", "--model", "other/m", prompts=["secret", "yes"], tty=False)
        self.cli("chat", "--temporary", "--model", "other/m", prompts=["secret", ""])
        self.send.assert_not_called()
        with storage.connect() as db:
            self.assertEqual(storage.list_sessions(db), [])

    def test_unknown_inference_and_reapproval(self):
        self.remote.inference = "unknown"
        self.workspace("local")
        self.cli("chat", "--model", "other/m", prompts=["secret"])
        self.workspace("confirm")
        self.cli("chat", "--model", "other/m", prompts=["secret", "no"])
        self.send.assert_not_called()

        def stream():
            self.remote.inference = "remote"
            yield "reply"

        self.remote.stream = stream
        self.cli("chat", "--model", "other/m", prompts=["first", "yes", "next", "no"])
        self.send.assert_called_once()

    def test_history_can_only_tighten(self):
        self.workspace("unrestricted")
        self.cli("chat", "--model", "other/m", prompts=["first"], tty=False)
        self.send.assert_called_once()
        self.send.reset_mock()
        self.workspace("local")
        self.cli("resume", "1", "--model", "ollama/m", prompts=["sensitive"])
        self.workspace("unrestricted")
        self.cli("resume", "1", "--model", "other/m", prompts=["blocked", "/clear", "blocked"])
        Path("notes.md").unlink()
        with self.assertRaises(SystemExit):
            self.cli("resume", "1", "--model", "other/m", prompts=["blocked"])
        self.send.assert_not_called()
        with storage.connect() as db:
            self.assertEqual(storage.load_session(db, 1).context.privacy, "local")

    def test_legacy_database(self):
        path = Path.home() / ".local/share/corvus/corvus.db"
        path.parent.mkdir(parents=True)
        db = sqlite3.connect(path)
        db.executescript("""
            CREATE TABLE sessions (id INTEGER PRIMARY KEY, title TEXT, created_at TEXT,
                last_activity TEXT, system_path TEXT, context_paths TEXT);
            CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id INTEGER, created_at TEXT,
                role TEXT, content TEXT, provider TEXT, model TEXT, status TEXT);
            INSERT INTO sessions VALUES (1, 'old', 'a', 'a', NULL, '[]');
            INSERT INTO messages VALUES (1, 1, 'a', 'user', 'secret', 'ollama', 'm', 'complete');
        """)
        db.close()
        output = self.cli("resume", "1", "--model", "other/m", prompts=["/status", "blocked"])
        self.assertIn("Privacy: local", output)
        self.assertNotIn("Workspace:", output)
        self.assertNotIn("Profile:", output)
        self.send.assert_not_called()
        self.assertIn("secret", self.cli("export", "1"))

    def test_shared_file_uses_strictest_declaration(self):
        self.workspace("unrestricted", """
[workspaces.private]
root = "~"
privacy = "local"
context = ["./notes.md"]
""")
        self.cli("chat", "--model", "other/m", prompts=["blocked"])
        self.send.assert_not_called()

    def test_profile_default_local_and_project_can_tighten(self):
        self.workspace("unrestricted", """
[profiles.p]
system = "system.md"
[workspaces.work.projects.x]
privacy = "confirm"
""")
        self.cli("chat", "--model", "other/m", "--profile", "p", prompts=["blocked"])
        self.assertNotIn("[y/N]", self.errors.getvalue())
        self.cli("chat", "--model", "other/m", "--project", "x", prompts=["blocked", "no"])
        self.assertIn("[y/N]", self.errors.getvalue())
        self.send.assert_not_called()
