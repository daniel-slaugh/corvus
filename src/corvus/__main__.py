import argparse
import json
from pathlib import Path

import httpx

from . import ollama


def chat(model: str, system: list[dict[str, str]]) -> None:
    history: list[dict[str, str]] = []
    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not prompt:
            continue
        if prompt == "/exit":
            return
        if prompt == "/clear":
            history.clear()
            continue
        messages = system + history
        if prompt == "/context":
            print(json.dumps(messages, indent=2, ensure_ascii=False))
            continue

        reply = ollama.ask(prompt, model, messages)
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})
        print(reply)


def main() -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List installed models")

    ask = commands.add_parser("ask", help="Send a prompt to a local model")
    ask.add_argument("prompt")
    chat_parser = commands.add_parser("chat", help="Start an interactive conversation")
    for command in (ask, chat_parser):
        command.add_argument(
            "--model", default="qwen3:8b", help="Model to use (default: %(default)s)"
        )
        command.add_argument(
            "--system", type=Path, metavar="FILE", help="Markdown file with system instructions"
        )

    args = parser.parse_args()
    system = []
    if args.command in ("ask", "chat") and args.system:
        try:
            instructions = args.system.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            parser.error(f"--system: {error}")
        system.append({"role": "system", "content": instructions})

    try:
        if args.command == "models":
            for name in ollama.list_models():
                print(name)
        elif args.command == "ask":
            print(ollama.ask(args.prompt, args.model, system))
        elif args.command == "chat":
            chat(args.model, system)
        else:
            parser.print_help()
    except httpx.HTTPError as error:
        parser.exit(1, f"corvus: {error}\n")


if __name__ == "__main__":
    main()
