import argparse
import json

import httpx

from . import ollama


def chat(model: str) -> None:
    messages: list[dict[str, str]] = []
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
            messages.clear()
            continue
        if prompt == "/context":
            print(json.dumps(messages, indent=2, ensure_ascii=False))
            continue

        user = {"role": "user", "content": prompt}
        reply = ollama.chat([*messages, user], model)
        messages.append(user)
        messages.append({"role": "assistant", "content": reply})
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

    args = parser.parse_args()
    try:
        if args.command == "models":
            for name in ollama.list_models():
                print(name)
        elif args.command == "ask":
            print(ollama.ask(args.prompt, args.model))
        elif args.command == "chat":
            chat(args.model)
        else:
            parser.print_help()
    except httpx.HTTPError as error:
        parser.exit(1, f"corvus: {error}\n")


if __name__ == "__main__":
    main()
