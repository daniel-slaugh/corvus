import json
from http.client import HTTPConnection, HTTPException

from . import ProviderError


class OllamaProvider:
    def list_models(self) -> list[str]:
        # Direct loopback connection, without proxy discovery or redirects.
        conn = HTTPConnection("127.0.0.1", 11434, timeout=5)
        try:
            conn.request("GET", "/api/tags")
            response = conn.getresponse()
            if response.status != 200:
                raise ProviderError(f"Ollama returned HTTP {response.status}.")
            models = json.loads(response.read())["models"]
            if not isinstance(models, list):
                raise ValueError
            names = [model["name"] for model in models]
            if not all(isinstance(n, str) and n.isprintable() and n.strip() for n in names):
                raise ValueError
            return sorted(names)
        except (OSError, HTTPException) as exc:
            raise ProviderError("Check that Ollama is running on 127.0.0.1:11434.") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError("Invalid model list from Ollama.") from exc
        finally:
            conn.close()
