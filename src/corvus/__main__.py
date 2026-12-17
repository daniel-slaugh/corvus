import argparse
import json
from pathlib import Path

import httpx

from . import ollama


def read_markdown(filename: str) -> str:
    try:
        return Path(filename).read_text(encoding="utf-8")
    except OSError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    except UnicodeDecodeError as error:
        raise argparse.ArgumentTypeError(f"{filename}: invalid UTF-8") from error


def read_reference(filename: str) -> str:
    return f"Reference material from {Path(filename).name}:\n\n{read_markdown(filename)}"


def chat(
    model: str, system: list[dict[str, str]], context: list[dict[str, str]]
) -> None:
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
        messages = system + context + history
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
            "--system", type=read_markdown, metavar="FILE",
            help="Markdown file with system instructions",
        )
        command.add_argument(
            "--context", type=read_reference, action="append", default=[], metavar="FILE",
            help="Markdown reference file (repeat for multiple files)",
        )

    args = parser.parse_args()
    system = []
    context = []
    if args.command in ("ask", "chat"):
        if args.system is not None:
            system.append({"role": "system", "content": args.system})
        for reference in args.context:
            context.append({"role": "user", "content": reference})

    try:
        if args.command == "models":
            for name in ollama.list_models():
                print(name)
        elif args.command == "ask":
            print(ollama.ask(args.prompt, args.model, system + context))
        elif args.command == "chat":
            chat(args.model, system, context)
        else:
            parser.print_help()
    except httpx.HTTPError as error:
        parser.exit(1, f"corvus: {error}\n")


if __name__ == "__main__":
    main()
