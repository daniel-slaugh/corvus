import argparse
import json
from contextlib import closing
from pathlib import Path

import httpx

from . import config, ollama


def read_markdown(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: invalid UTF-8") from error


def render_response(
    prompt: str, model: str, messages: list[dict[str, str]], *, interactive: bool = False
) -> str:
    fragments = []
    try:
        with closing(ollama.ask(prompt, model, messages)) as stream:
            for fragment in stream:
                fragments.append(fragment)
                print(fragment, end="", flush=True)
    except KeyboardInterrupt:
        if not interactive:
            raise
        marker = "[Response interrupted by user]"
        if fragments:
            marker = "\n" + marker
        fragments.append(marker)
        print(marker, end="")
    finally:
        print()
    return "".join(fragments)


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

        reply = render_response(prompt, model, messages, interactive=True)
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})


def main() -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List installed models")

    ask = commands.add_parser("ask", help="Send a prompt to a local model")
    ask.add_argument("prompt")
    chat_parser = commands.add_parser("chat", help="Start an interactive conversation")
    for command in (ask, chat_parser):
        command.add_argument("--model", help="Model to use (fallback: qwen3:8b)")
        command.add_argument("--profile", help="System prompt profile")
        command.add_argument("--workspace", help="Workspace for reference files")
        command.add_argument("--project", help="Project within the selected workspace")
        command.add_argument("--no-config", action="store_true", help="Ignore config.toml")
        command.add_argument(
            "--system", type=Path, metavar="FILE",
            help="Markdown file with system instructions",
        )
        command.add_argument(
            "--context", type=Path, action="append", default=[], metavar="FILE",
            help="Markdown reference file (repeat for multiple files)",
        )

    args = parser.parse_args()
    try:
        if args.command == "models":
            for name in ollama.list_models():
                print(name)
            return
        if args.command is None:
            parser.print_help()
            return

        try:
            model, system_path, files = config.resolve(args)
            system = []
            context = []
            if system_path is not None:
                system.append({"role": "system", "content": read_markdown(system_path)})
            for path in files:
                reference = f"Reference material from {path.name}:\n\n{read_markdown(path)}"
                context.append({"role": "user", "content": reference})
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))

        if args.command == "ask":
            render_response(args.prompt, model, system + context)
        else:
            chat(model, system, context)
    except httpx.HTTPError as error:
        parser.exit(1, f"corvus: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
