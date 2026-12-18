import json
from collections.abc import Generator

import httpx

BASE_URL = "http://localhost:11434/api"


def list_models() -> list[str]:
    response = httpx.get(f"{BASE_URL}/tags")
    response.raise_for_status()
    return [model["name"] for model in response.json()["models"]]


def ask(
    prompt: str, model: str, context: list[dict[str, str]] | None = None
) -> Generator[str, None, None]:
    messages = (context or []) + [{"role": "user", "content": prompt}]
    return chat(messages, model)


def chat(messages: list[dict[str, str]], model: str) -> Generator[str, None, None]:
    with httpx.stream(
        "POST",
        f"{BASE_URL}/chat",
        json={"model": model, "messages": messages, "think": False, "stream": True},
        timeout=120,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
                if "error" in event:
                    raise httpx.HTTPError(f"Ollama: {event['error']}")
                done = event.get("done", False)
                content = event.get("message", {}).get("content", "" if done else None)
                if not isinstance(content, str) or not isinstance(done, bool):
                    raise ValueError
            except (ValueError, TypeError, AttributeError) as error:
                raise httpx.RemoteProtocolError("Invalid Ollama stream event") from error
            if content:
                yield content
            if done:
                return
        raise httpx.RemoteProtocolError("Ollama stream ended before completion")
