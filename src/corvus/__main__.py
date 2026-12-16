import argparse

import httpx

from . import ollama


def main() -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List installed models")

    ask = commands.add_parser("ask", help="Send a prompt to a local model")
    ask.add_argument("prompt")
    ask.add_argument("--model", default="qwen3:8b", help="Model to use (default: %(default)s)")

    args = parser.parse_args()
    try:
        if args.command == "models":
            for name in ollama.list_models():
                print(name)
        elif args.command == "ask":
            print(ollama.ask(args.prompt, args.model))
        else:
            parser.print_help()
    except httpx.HTTPError as error:
        parser.exit(1, f"corvus: {error}\n")


if __name__ == "__main__":
    main()
