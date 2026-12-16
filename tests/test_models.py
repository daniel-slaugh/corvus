import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

from corvus.cli import main
from corvus.providers import ModelProvider, ProviderError
from corvus.providers.ollama import OllamaProvider


class ModelTests(unittest.TestCase):
    def test_empty_catalog(self):
        provider = Mock(spec=ModelProvider)
        provider.list_models.return_value = []
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(main(["models"], provider=provider), 0)
        self.assertEqual(output.getvalue(), "No models installed.\n")

    @patch("corvus.providers.ollama.HTTPConnection")
    def test_list(self, connection):
        conn = connection.return_value
        conn.getresponse.return_value.status = 200
        conn.getresponse.return_value.read.return_value = b'{"models":[{"name":"b"},{"name":"a"}]}'
        self.assertEqual(OllamaProvider().list_models(), ["a", "b"])
        connection.assert_called_once_with("127.0.0.1", 11434, timeout=5)
        conn.request.assert_called_once_with("GET", "/api/tags")
        conn.close.assert_called_once()

    @patch("corvus.providers.ollama.HTTPConnection")
    def test_unavailable(self, connection):
        connection.return_value.request.side_effect = ConnectionRefusedError()
        with redirect_stderr(StringIO()) as error:
            self.assertEqual(main(["models"]), 1)
        self.assertIn("Ollama", error.getvalue())

    @patch("corvus.providers.ollama.HTTPConnection")
    def test_invalid_response(self, connection):
        response = connection.return_value.getresponse.return_value
        for status, body in [(302, b""), (200, b"{}"), (200, b'{"models":[{"name":5}]}')]:
            with self.subTest(status=status, body=body):
                response.status = status
                response.read.return_value = body
                with self.assertRaises(ProviderError):
                    OllamaProvider().list_models()
