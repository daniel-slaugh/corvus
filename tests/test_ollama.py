import unittest
from unittest.mock import patch

import httpx

from corvus.providers.base import ProviderError
from corvus.providers.ollama import OllamaProvider
from corvus.routing import production


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.provider = OllamaProvider()
        self.stream = self.enterContext(patch("corvus.providers.ollama.httpx.stream"))
        self.response = self.stream.return_value.__enter__.return_value

    @patch("corvus.providers.ollama.httpx.get")
    def test_model_discovery(self, get):
        self.assertEqual(self.provider.name, "ollama")
        get.return_value.json.return_value = {"models": [{"name": "one"}, {"name": "two"}]}
        self.assertEqual(self.provider.list_models(), ["one", "two"])
        get.assert_called_once_with("http://localhost:11434/api/tags", trust_env=False)
        get.return_value.raise_for_status.assert_called_once()

    @patch("corvus.providers.ollama.httpx.get")
    def test_discovery_errors(self, get):
        get.return_value.json.return_value = {"models": [{}]}
        with self.assertRaisesRegex(ProviderError, "Invalid Ollama model list"):
            self.provider.list_models()
        get.side_effect = httpx.ConnectError("offline")
        with self.assertRaisesRegex(ProviderError, "offline") as caught:
            self.provider.list_models()
        self.assertIs(caught.exception.__cause__, get.side_effect)

    def test_request_and_stream(self):
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hi"},
        ]
        self.response.iter_lines.return_value = [
            '{"message":{"content":"Hello"},"done":false}',
            "",
            '{"message":{"content":" world"},"done":true}',
        ]
        self.assertEqual(list(self.provider.chat(messages, "one")), ["Hello", " world"])
        self.stream.assert_called_once_with(
            "POST", "http://localhost:11434/api/chat",
            json={"model": "one", "messages": messages, "stream": True, "think": False},
            timeout=120, trust_env=False,
        )
        self.response.raise_for_status.assert_called_once()
        self.stream.return_value.__exit__.assert_called_once()

    def test_close_releases_http_stream(self):
        self.response.iter_lines.return_value = ['{"message":{"content":"partial"}}']
        stream = self.provider.chat([], "one")
        self.assertEqual(next(stream), "partial")
        self.stream.return_value.__exit__.assert_not_called()
        stream.close()
        self.stream.return_value.__exit__.assert_called_once()

    def test_empty_final_event(self):
        self.response.iter_lines.return_value = ['{"done":true}']
        self.assertEqual(list(self.provider.chat([], "one")), [])

    def test_stream_errors(self):
        for lines, error in [
            (['{"error":"model unavailable"}'], "model unavailable"),
            (["invalid json"], "Invalid Ollama"),
            (['{"done":"true"}'], "Invalid Ollama"),
            (['{"message":{"content":42}}'], "Invalid Ollama"),
            (['{"message":{"content":"partial"},"done":false}'], "before completion"),
        ]:
            with self.subTest(lines=lines):
                self.response.iter_lines.return_value = lines
                with self.assertRaisesRegex(ProviderError, error):
                    list(self.provider.chat([], "one"))

    def test_transport_error_chaining(self):
        failure = httpx.ReadError("lost connection")
        self.response.iter_lines.side_effect = failure
        with self.assertRaisesRegex(ProviderError, "lost connection") as caught:
            list(self.provider.chat([], "one"))
        self.assertIs(caught.exception.__cause__, failure)
        self.stream.return_value.__exit__.assert_called_once()

    def test_interrupt_propagates(self):
        self.response.iter_lines.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            list(self.provider.chat([], "one"))
        self.stream.return_value.__exit__.assert_called_once()

    @patch("corvus.providers.ollama.httpx.get")
    def test_inference_requires_current_local_evidence(self, get):
        model = {"name": "demo:latest", "details": {"format": "gguf"}, "size": 123}
        get.return_value.json.return_value = {"models": [model]}
        self.assertEqual(self.provider.location("demo"), "local")
        self.assertEqual(self.provider.location("missing"), "unknown")
        model["remote_host"] = "example.org"
        self.assertEqual(self.provider.location("demo"), "remote")
        get.return_value.json.return_value = {"models": [{"name": "demo"}]}
        self.assertEqual(self.provider.location("demo"), "unknown")
        get.side_effect = httpx.ConnectError("offline")
        self.assertEqual(self.provider.location("demo"), "unknown")
        self.assertEqual(self.provider.location("demo:cloud"), "remote")

    @patch("corvus.providers.ollama.httpx.get")
    def test_configured_endpoint(self, get):
        settings = {"providers": {"ollama": {"base_url": "https://example.org/"}}}
        provider = production(settings)[0]
        self.assertEqual(provider.location("demo"), "remote")
        get.assert_not_called()
        get.return_value.json.return_value = {"models": []}
        provider.list_models()
        get.assert_called_once_with("https://example.org/api/tags", trust_env=False)
        for url in ("invalid", "file:///tmp/demo", "http://localhost:99999",
                    "https://user:password@example.org", "http://localhost/api"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "base_url"):
                OllamaProvider(url)
