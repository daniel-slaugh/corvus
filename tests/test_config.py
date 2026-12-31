import io
import json
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from corvus.__main__ import run
from tests.fake_provider import FakeProvider


CONFIG = """
[defaults]
model = "configured"
profile = "normal"
workspace = "personal"

[profiles.normal]
system = "~/normal.md"

[profiles.other]
system = "~/other.md"

[workspaces.personal]
root = "~/personal"
context = ["base.md"]

[workspaces.personal.projects.demo]
context = ["project.md", "base.md"]

[workspaces.work]
root = "~/work"
context = ["base.md"]
"""


class ConfigTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch.dict("os.environ", HOME=str(home), CORVUS_CONFIG=""))
        self.enterContext(chdir(home))
        self.provider = FakeProvider()
        self.config = home / ".config/corvus/config.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text(CONFIG)
        for name in ("normal", "other", "personal/base", "personal/project", "work/base", "cli"):
            path = home / f"{name}.md"
            path.parent.mkdir(exist_ok=True)
            path.write_text(name)

    def cli(self, *args, prompts=()):
        output = io.StringIO()
        with patch("sys.argv", ["corvus", *args]), patch("builtins.input", side_effect=prompts):
            with redirect_stdout(output):
                run(self.provider)
        return output.getvalue()

    def test_defaults_and_ordered_context(self):
        self.cli("ask", "hello", "--project", "demo", "--context", "cli.md",
                 "--context", "./personal/project.md")
        self.assertEqual(self.provider.requests, [([
            {"role": "system", "content": "normal"},
            {"role": "user", "content": "Reference material from base.md:\n\npersonal/base"},
            {"role": "user", "content": "Reference material from project.md:\n\npersonal/project"},
            {"role": "user", "content": "Reference material from cli.md:\n\ncli"},
            {"role": "user", "content": "hello"},
        ], "configured")])

    def test_cli_overrides(self):
        self.cli("ask", "hello", "--model", "explicit", "--profile", "other")
        messages, model = self.provider.requests[-1]
        self.assertEqual(model, "explicit")
        self.assertEqual(messages[0]["content"], "other")
        Path("normal.md").unlink()
        self.cli("ask", "hello", "--system", "cli.md")
        self.assertEqual(self.provider.requests[-1][0][0]["content"], "cli")

    def test_workspace_isolation_and_clear(self):
        self.config.write_text(CONFIG.replace('[defaults]', '[defaults]\nproject = "demo"'))
        output = self.cli("chat", "--workspace", "work",
                          prompts=["hello", "/clear", "/context", "/exit"])
        expected = [
            {"role": "system", "content": "normal"},
            {"role": "user", "content": "Reference material from base.md:\n\nwork/base"},
        ]
        self.assertEqual(json.loads(output.split("\n", 1)[1]), expected)
        self.assertEqual(self.provider.requests, [(
            expected + [{"role": "user", "content": "hello"}], "configured"
        )])

    def test_custom_config_overrides_default(self):
        Path("custom settings.toml").write_text('[defaults]\nmodel = "custom"')
        with patch.dict("os.environ", CORVUS_CONFIG="~/custom settings.toml"):
            self.cli("ask", "hello")
        self.assertEqual(self.provider.requests[-1][1], "custom")

    def test_missing_config(self):
        self.config.unlink()
        self.cli("ask", "hello")
        self.assertEqual(self.provider.requests, [([{"role": "user", "content": "hello"}], "qwen3:8b")])

    def test_no_config_bypasses_invalid_toml(self):
        self.config.write_text("[broken")
        self.cli("ask", "hello", "--no-config", "--context", "~/cli.md")
        self.assertEqual(self.provider.requests, [([
            {"role": "user", "content": "Reference material from cli.md:\n\ncli"},
            {"role": "user", "content": "hello"},
        ], "qwen3:8b")])

    def assert_cli_error(self, message, *args):
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as exit:
            self.cli("ask", "hello", *args)
        self.assertEqual(exit.exception.code, 2)
        self.assertIn(message, errors.getvalue())
        self.assertFalse(self.provider.requests)

    def test_invalid_selections(self):
        self.assert_cli_error("Unknown profile", "--profile", "missing")
        self.assert_cli_error("Unknown workspace", "--workspace", "missing")
        self.assert_cli_error("Unknown workspace", "--workspace", "")
        self.assert_cli_error("Unknown project", "--workspace", "work", "--project", "demo")
        self.assert_cli_error("requires a workspace", "--no-config", "--project", "demo")

    def test_malformed_config(self):
        self.config.write_text("[broken")
        self.assert_cli_error("config.toml")
        self.config.write_text(CONFIG.replace('["base.md"]', '"base.md"'))
        self.assert_cli_error("workspaces.personal.context")
        self.config.write_text("[workspaces.work]\nroot = '~'\ncontex = []")
        self.assert_cli_error("Unknown setting 'contex'")
