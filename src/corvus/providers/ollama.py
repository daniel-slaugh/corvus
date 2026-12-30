import json
from collections.abc import Generator, Sequence
from ipaddress import ip_address
from urllib.parse import urlsplit

import httpx

from .base import Location, Message, ProviderError

DEFAULT_URL = "http://localhost:11434"


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str = DEFAULT_URL):
        try:
            url = urlsplit(base_url)
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or url.path not in ("", "/") or url.query or url.fragment or url.port == 0
                    or url.netloc.endswith(":")
                    or any(not c.isprintable() or c.isspace() or c in "?#\\" for c in base_url)):
                raise ValueError
        except ValueError as error:
            raise ValueError("providers.ollama.base_url must be an HTTP(S) origin") from error
        self.api = base_url.rstrip("/") + "/api"
        try:
            self.loopback = ip_address(url.hostname).is_loopback
        except ValueError:
            self.loopback = url.hostname == "localhost"
        self._locations: dict[str, Location] = {}

    def location(self, model: str, *, refresh: bool = True) -> Location:
        if not self.loopback or "cloud" in model.lower():
            return "remote"
        if refresh:
            try:
                self.list_models()
            except ProviderError:
                return "unknown"
        return self._locations.get(model, "unknown")

    def list_models(self) -> list[str]:
        try:
            response = httpx.get(f"{self.api}/tags", trust_env=False)
            response.raise_for_status()
            models = response.json()["models"]
            if not isinstance(models, list):
                raise ValueError
            names = [model["name"] for model in models]
            if not all(isinstance(name, str) for name in names):
                raise ValueError
            self._locations.clear()
            for item in models:
                name = item["name"]
                details = item.get("details")
                location: Location = "unknown"
                if item.get("remote_host") or item.get("remote_model") or "cloud" in name.lower():
                    location = "remote"
                elif (isinstance(details, dict) and details.get("format") == "gguf"
                      and type(item.get("size")) is int and item["size"] > 0):
                    location = "local"
                self._locations[name] = location
                if name.endswith(":latest"):
                    self._locations[name.removesuffix(":latest")] = location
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
                "POST", f"{self.api}/chat", json=payload, timeout=120, trust_env=False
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
