"""Explicit authentication commands. Status never contacts a provider."""

import os
import sys

from ..providers.base import ProviderError
from . import openai


def manage(command: str, config: dict) -> None:
    if command == "logout":
        print(openai.logout())
        return
    settings = config.get("providers", {}).get("openai", {})
    method = settings.get("auth", "api_key")
    enabled = settings.get("enabled", False)
    if command == "login":
        if not enabled or method != "oauth":
            raise ProviderError('Set enabled = true and auth = "oauth" under [providers.openai].')
        print("Continue with ChatGPT · Eligible requests use your plan or credits.", file=sys.stderr)
        try:
            print(openai.login())
        except KeyboardInterrupt:
            print("ChatGPT sign-in cancelled.", file=sys.stderr)
            raise
        return

    print(f"OpenAI: {'enabled' if enabled else 'disabled'} · auth = {method}")
    if method == "api_key":
        present = bool(os.getenv(settings.get("api_key_env", "OPENAI_API_KEY"), "").strip())
        print("Paid API key billing · key " + ("configured (unverified)" if present else "missing"))
    print(openai.status())
