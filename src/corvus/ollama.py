import httpx

BASE_URL = "http://localhost:11434/api"


def list_models() -> list[str]:
    response = httpx.get(f"{BASE_URL}/tags")
    response.raise_for_status()
    return [model["name"] for model in response.json()["models"]]


def ask(prompt: str, model: str, context: list[dict[str, str]] | None = None) -> str:
    messages = (context or []) + [{"role": "user", "content": prompt}]
    return chat(messages, model)


def chat(messages: list[dict[str, str]], model: str) -> str:
    response = httpx.post(
        f"{BASE_URL}/chat",
        json={"model": model, "messages": messages, "think": False, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]
