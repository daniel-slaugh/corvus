import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from corvus import config, routing, storage
from corvus.__main__ import run
from corvus.providers.base import ProviderError
from corvus.providers.openai import OpenAIProvider
from tests.fake_provider import FakeProvider


def delta(text):
    return {"type": "response.output_text.delta", "delta": text}


COMPLETE = {"type": "response.completed", "response": {"status": "completed"}}


class Events(httpx.SyncByteStream):
    def __init__(self, *events):
        self.events = events
        self.read = 0
        self.closed = False

    def __iter__(self):
        for event in self.events:
            self.read += 1
            if isinstance(event, BaseException):
                raise event
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n\n".encode()

    def close(self):
        self.closed = True


class OpenAITests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=home))
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(home), "CORVUS_CONFIG": "", "OPENAI_API_KEY": "test-credential",
            "OPENAI_CUSTOM_HEADERS": "", "OPENAI_BASE_URL": "https://invalid.example",
        }))
        self.config = home / ".config/corvus/config.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text("[providers.openai]\nenabled = true\n")
        self.provider = OpenAIProvider()
        self.local = FakeProvider("ollama")
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        # Exercise the SDK's actual serialization, status handling and SSE decoder.
        self.http = self.enterContext(patch.object(httpx.HTTPTransport, "handle_request"))
        self.respond(delta("remote reply"), COMPLETE)

    def respond(self, *events):
        body = Events(*events)
        self.http.return_value = httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body,
        )
        return body

    def cli(self, *args, prompts=(), production=False):
        output = io.StringIO()
        with redirect_stdout(output), patch("sys.argv", ["corvus", *args]):
            with patch("sys.stdin.isatty", return_value=True):
                with patch("builtins.input", side_effect=[*prompts, "/exit"]):
                    if production:
                        run()
                    else:
                        run(self.local, self.provider)
        return output.getvalue()

    def test_opt_in_and_lazy_credentials(self):
        del os.environ["OPENAI_API_KEY"]
        for settings in ({}, {"defaults": {"model": "legacy"}}, {"providers": {"openai": {}}}):
            router = routing.Router(routing.production(settings), settings)
            self.assertEqual(router.resolve(None)[0].name, "ollama")
            with self.assertRaisesRegex(ValueError, "disabled"):
                router.resolve("openai/test")
        self.assertIn("ollama", self.cli("models", "--provider", "ollama"))
        self.cli("chat", prompts=["hello"])
        self.assertIn("hello", self.cli("export", "1", production=True))
        self.assertIn("hello", self.cli("sessions", production=True))
        with self.assertRaisesRegex(ProviderError, "OPENAI_API_KEY"):
            self.provider.list_models()
        with self.assertRaisesRegex(ProviderError, "OPENAI_API_KEY"):
            list(self.provider.chat([], "test"))
        self.http.assert_not_called()

    def test_config_validation(self):
        for invalid in ({"api_key": "secret"}, {"base_url": "https://example.org"},
                        {"api_key_env": "sk-not-a-variable"}, {"api_key_env": 123},
                        {"enabled": "yes"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config.validate({"providers": {"openai": invalid}})

    def test_discovery_uses_custom_key_and_official_endpoint(self):
        self.config.write_text('[providers.openai]\nenabled=true\napi_key_env="CORVUS_TEST"')
        os.environ["CORVUS_TEST"] = "custom-credential"
        self.http.return_value = httpx.Response(200, json={
            "object": "list", "data": [{"id": "demo"}, {"id": "specialized"}],
        })
        output = self.cli("models", "--provider", "openai", production=True)
        self.assertIn("openai\tdemo\tremote", output)
        self.assertIn("text chat", self.errors.getvalue())
        request, = self.http.call_args.args
        self.assertEqual(str(request.url), "https://api.openai.com/v1/models")
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.content, b"")
        self.assertEqual(request.headers["Authorization"], "Bearer custom-credential")
        self.assertNotIn("custom-credential", repr(self.provider))

    def test_discovery_failure_isolated(self):
        self.http.return_value = httpx.Response(503, json={"error": {"message": "private"}})
        self.assertIn("ollama\tone", self.cli("models"))
        self.assertIn("Server error", self.errors.getvalue())
        self.assertNotIn("private", self.errors.getvalue())
        self.http.assert_called_once()

    def test_incremental_and_request_format(self):
        body = self.respond(
            delta("one"), {"type": "response.reasoning_text.delta", "delta": "private"},
            delta(" two"), {"type": "response.output_text.done", "text": "one two"}, COMPLETE,
        )
        messages = [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "reference"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "prior"},
            {"role": "user", "content": "question"},
        ]
        stream = self.provider.chat(messages, "demo")
        self.assertEqual(next(stream), "one")
        self.assertEqual(body.read, 1)
        self.assertEqual(list(stream), [" two"])
        self.assertTrue(body.closed)
        self.http.assert_called_once()
        request, = self.http.call_args.args
        self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
        self.assertEqual(json.loads(request.content), {
            "model": "demo", "input": messages, "stream": True, "store": False,
        })

    def test_close_and_interruption(self):
        body = self.respond(delta("first"), delta("unused"), COMPLETE)
        stream = self.provider.chat([], "demo")
        self.assertEqual(next(stream), "first")
        stream.close()
        self.assertTrue(body.closed)
        self.assertEqual(body.read, 1)
        body = self.respond(delta("partial"), KeyboardInterrupt())
        self.cli("chat", "--model", "openai/demo", prompts=["ask", "yes"])
        self.assertTrue(body.closed)
        with storage.connect() as db:
            reply = storage.load_session(db, 1).messages[-1]
        self.assertEqual(reply["status"], "interrupted")
        self.assertEqual(reply["content"], "partial\n[Response interrupted by user]")

    def test_refusal(self):
        done = {"type": "response.refusal.done", "refusal": "Cannot comply"}
        self.respond({"type": "response.refusal.delta", "delta": "Cannot comply"}, done, COMPLETE)
        self.assertEqual(list(self.provider.chat([], "demo")), ["Cannot comply"])
        self.respond(done, COMPLETE)
        self.assertEqual(list(self.provider.chat([], "demo")), ["Cannot comply"])

    def test_failed_incomplete_or_malformed_stream(self):
        for event, message in [
            ({"type": "response.failed", "response": {"error": {"code": "server_error"}}}, "Server"),
            ({"type": "response.incomplete", "response": {
                "incomplete_details": {"reason": "max_output_tokens"}}}, "output limit"),
            ({"type": "error", "code": "context_length_exceeded", "message": "private"}, "Context"),
            ({"type": "response.completed", "response": {"status": "failed"}}, "completion"),
            ("[DONE]", "completion"),
            ("bad JSON", "invalid"),
            (delta(None), "malformed"),
        ]:
            with self.subTest(event=event):
                body = self.respond(delta("partial"), event)
                with self.assertRaisesRegex(ProviderError, message) as caught:
                    list(self.provider.chat([], "demo"))
                self.assertNotIn("private", str(caught.exception))
                self.assertTrue(body.closed)

    def test_sanitized_errors_without_retries(self):
        for status, code, expected in [
            (400, "context_length_exceeded", "Context limit"),
            (401, "invalid_api_key", "credentials"), (403, None, "Permission"),
            (404, "model_not_found", "unavailable"), (429, "insufficient_quota", "quota"),
            (429, None, "Rate limited"), (500, None, "Server"),
        ]:
            with self.subTest(status=status):
                self.http.reset_mock()
                self.http.return_value = httpx.Response(status, json={
                    "error": {"message": "test-credential private", "code": code},
                })
                with self.assertRaisesRegex(ProviderError, expected) as caught:
                    list(self.provider.chat([], "demo"))
                self.assertNotIn("test-credential", str(caught.exception))
                self.assertNotIn("private", str(caught.exception))
                self.http.assert_called_once()

    def test_no_redirect_or_ambient_headers(self):
        self.http.return_value = httpx.Response(307, headers={"Location": "https://invalid.example"})
        with self.assertRaises(ProviderError):
            list(self.provider.chat([], "demo"))
        self.http.assert_called_once()
        os.environ["OPENAI_CUSTOM_HEADERS"] = "Host: invalid.example"
        with self.assertRaisesRegex(ProviderError, "OPENAI_CUSTOM_HEADERS"):
            self.provider.list_models()
        self.http.assert_called_once()

    def test_network_errors(self):
        for failure, text in [(httpx.ReadTimeout, "timed out"), (httpx.ConnectError, "connection")]:
            self.http.reset_mock()
            self.http.side_effect = failure("private")
            with self.assertRaisesRegex(ProviderError, text):
                list(self.provider.chat([], "demo"))
            self.http.assert_called_once()

    def test_portable_session_and_new_approval(self):
        self.cli("chat", "--model", "local", prompts=["start"])
        self.cli("resume", "1", "--model", "openai/demo", prompts=["next", "yes"])
        request, = self.http.call_args.args
        messages = json.loads(request.content)["input"]
        self.assertEqual(messages, [
            {"role": "user", "content": "start"}, {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "next"},
        ])
        self.cli("resume", "1", prompts=["declined", "no"])
        self.http.assert_called_once()
        self.assertEqual(self.errors.getvalue().count("[y/N]"), 2)
        self.cli("resume", "1", "--model", "ollama/local", prompts=["back"])
        self.assertEqual(self.local.requests[-1][0], messages + [
            {"role": "assistant", "content": "remote reply"}, {"role": "user", "content": "back"},
        ])
        with storage.connect() as db:
            rows = storage.load_session(db, 1).messages
        self.assertEqual([r["provider"] for r in rows], ["ollama"] * 2 + ["openai"] * 2 + ["ollama"] * 2)
        self.assertNotIn("test-credential", self.cli("export", "1"))

    def test_no_unauthorized_requests(self):
        path = Path.home() / "context.md"
        path.write_text("private")
        self.cli("chat", "--context", str(path), prompts=["local"])
        self.cli("resume", "1", "--model", "openai/demo", prompts=["blocked"])
        self.cli("chat", "--temporary", "--model", "openai/demo", prompts=["decline", "no"])
        for flag in ("--context", "--system"):
            with self.assertRaises(SystemExit):
                self.cli("ask", "blocked", flag, str(path), "--model", "openai/demo", production=True)
        self.http.assert_not_called()

    def test_unrestricted_ask_includes_files_without_paths(self):
        (Path.home() / "system.md").write_text("instructions")
        (Path.home() / "notes.md").write_text("notes")
        self.config.write_text("""
[providers.openai]
enabled = true
[profiles.p]
system = "~/system.md"
privacy = "unrestricted"
[workspaces.w]
root = "~"
context = ["notes.md"]
privacy = "unrestricted"
""")
        result = self.cli("ask", "hello", "--profile", "p", "--workspace", "w",
                          "--model", "openai/demo", production=True)
        self.assertEqual(result, "remote reply\n")
        self.assertNotIn("[y/N]", self.errors.getvalue())
        request, = self.http.call_args.args
        self.assertEqual(json.loads(request.content)["input"], [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "Reference material from notes.md:\n\nnotes"},
            {"role": "user", "content": "hello"},
        ])
