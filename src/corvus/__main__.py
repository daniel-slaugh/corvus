import argparse
import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import httpx

from . import config, ollama
from .sessions import SessionStore, open_store


def read_markdown(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: invalid UTF-8") from error


def render_response(
    prompt: str, model: str, messages: list[dict[str, str]], *, interactive: bool = False
) -> tuple[str, str]:
    status = "complete"
    fragments = []
    try:
        with closing(ollama.ask(prompt, model, messages)) as stream:
            for fragment in stream:
                fragments.append(fragment)
                print(fragment, end="", flush=True)
    except KeyboardInterrupt:
        if not interactive:
            raise
        status = "interrupted"
        marker = "[Response interrupted by user]"
        if fragments:
            marker = "\n" + marker
        fragments.append(marker)
        print(marker, end="")
    finally:
        print()
    return "".join(fragments), status


def chat(
    model: str, base: list[dict[str, str]], store: SessionStore | None,
    session_id: int | None, system_path: Path | None, files: list[Path],
) -> None:
    history = []
    if store and session_id is not None:
        history = [
            {"role": row["role"], "content": row["content"]}
            for row in store.messages(session_id)
        ]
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
            session_id = None
            continue
        messages = base + history
        if prompt == "/context":
            print(json.dumps(messages, indent=2, ensure_ascii=False))
            continue

        if store:
            session_id = store.append(
                session_id, "user", prompt, "ollama", model,
                system=system_path, files=tuple(files),
            )
        reply, status = render_response(prompt, model, messages, interactive=True)
        if store:
            store.append(session_id, "assistant", reply, "ollama", model, status)
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})


def main() -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List installed models")

    ask = commands.add_parser("ask", help="Send a prompt to a local model")
    ask.add_argument("prompt")
    chat_parser = commands.add_parser("chat", help="Start an interactive conversation")
    chat_parser.add_argument("--temporary", action="store_true", help="Disable session storage")
    commands.add_parser("sessions", help="List saved conversations")
    resume = commands.add_parser("resume", help="Continue a saved conversation")
    resume.add_argument("id", type=int)
    resume.add_argument("--model", help="Override the last model")
    export = commands.add_parser("export", help="Print a conversation as Markdown")
    export.add_argument("id", type=int)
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

        persistent = args.command != "ask" and not getattr(args, "temporary", False)
        with open_store() if persistent else nullcontext() as store:
            if args.command == "sessions":
                print("ID    Last active (UTC)    Model             Title")
                for row in store.recent():
                    stamp = row["updated"][:16].replace("T", " ")
                    print(f"{row['id']:<5} {stamp}     {row['model']:<17} {row['title']}")
                return
            if args.command == "export":
                print(store.markdown(args.id))
                return

            session_id = None
            if args.command == "resume":
                session_id = args.id
                row = store.get(session_id)
                model = args.model or row["model"]
                system_path = Path(row["system_path"]) if row["system_path"] else None
                files = [Path(name) for name in json.loads(row["context_paths"])]
            else:
                model, system_path, files = config.resolve(args)

            base = []
            if system_path is not None:
                base.append({"role": "system", "content": read_markdown(system_path)})
            for path in files:
                reference = f"Reference material from {path.name}:\n\n{read_markdown(path)}"
                base.append({"role": "user", "content": reference})

            if args.command == "ask":
                render_response(args.prompt, model, base)
            else:
                chat(model, base, store, session_id, system_path, files)
    except (OSError, ValueError, RuntimeError, OverflowError) as error:
        parser.error(str(error))
    except (httpx.HTTPError, sqlite3.Error) as error:
        parser.exit(1, f"corvus: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
