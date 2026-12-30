import json
from collections.abc import Generator, Sequence

import httpx

from .base import Message, ProviderError

BASE_URL = "http://localhost:11434/api"


class OllamaProvider:
    name = "ollama"
    is_local = True

    def list_models(self) -> list[str]:
        try:
            response = httpx.get(f"{BASE_URL}/tags")
            response.raise_for_status()
            models = response.json()["models"]
            if not isinstance(models, list):
                raise ValueError
            names = [model["name"] for model in models]
            if not all(isinstance(name, str) for name in names):
                raise ValueError
            return names
        except httpx.HTTPError as error:
            raise ProviderError(str(error)) from error
        except (ValueError, KeyError, TypeError) as error:
            raise ProviderError("Invalid Ollama model list") from error

    def chat(
        self, messages: Sequence[Message], model: str
    ) -> Generator[str, None, None]:
        payload = {
            "model": model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "think": False,
            "stream": True,
        }
        try:
            with httpx.stream(
                "POST", f"{BASE_URL}/chat", json=payload, timeout=120
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    content, done = _parse_event(line)
                    if content:
                        yield content
                    if done:
                        return
                raise ProviderError("Ollama stream ended before completion")
        except httpx.HTTPError as error:
            raise ProviderError(str(error)) from error


def _parse_event(line: str) -> tuple[str, bool]:
    try:
        event = json.loads(line)
        if "error" in event:
            raise ProviderError(f"Ollama: {event['error']}")
        done = event.get("done", False)
        content = event.get("message", {}).get("content", "" if done else None)
        if not isinstance(content, str) or not isinstance(done, bool):
            raise ValueError
        return content, done
    except (ValueError, TypeError, AttributeError) as error:
        raise ProviderError("Invalid Ollama stream event") from error
