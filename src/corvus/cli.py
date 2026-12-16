import argparse
import sys

from .providers import ModelProvider, ProviderError
from .providers.ollama import OllamaProvider


def main(argv: list[str] | None = None, *, provider: ModelProvider | None = None) -> int:
    parser = argparse.ArgumentParser(prog="corvus", description="Local-first AI orchestration")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("models", help="List models installed in local Ollama")
    parser.parse_args(argv)
    try:
        names = (provider if provider is not None else OllamaProvider()).list_models()
    except ProviderError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("\n".join(names) or "No models installed.")
    return 0
