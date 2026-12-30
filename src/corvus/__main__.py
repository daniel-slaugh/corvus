import argparse
import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

from . import config, storage
from .providers.base import Message, Provider, ProviderError
from .providers.ollama import OllamaProvider


def read_markdown(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: invalid UTF-8") from error


def render_response(
    provider: Provider, model: str, messages: list[Message], *, interactive: bool = False
) -> tuple[str, bool]:
    interrupted = False
    fragments = []
    try:
        with closing(provider.chat(messages, model)) as stream:
            for fragment in stream:
                fragments.append(fragment)
                print(fragment, end="", flush=True)
    except KeyboardInterrupt:
        if not interactive:
            raise
        interrupted = True
        marker = "[Response interrupted by user]"
        if fragments:
            marker = "\n" + marker
        fragments.append(marker)
        print(marker, end="")
    finally:
        print()
    return "".join(fragments), interrupted


def load_context(system_path: Path | None, files: list[Path]) -> list[Message]:
    messages: list[Message] = []
    if system_path is not None:
        messages.append({"role": "system", "content": read_markdown(system_path)})
    for path in files:
        reference = f"Reference material from {path.name}:\n\n{read_markdown(path)}"
        messages.append({"role": "user", "content": reference})
    return messages


def export_markdown(session: storage.Session) -> None:
    print(f"# {session.title}")
    for message in session.messages:
        role = message["role"].capitalize()
        print(f"\n## {role} ({message['provider']} / {message['model']})\n")
        print(message["content"])


def chat(
    provider: Provider, model: str, system_path: Path | None, files: list[Path],
    db: sqlite3.Connection | None,
    session: storage.Session | None = None,
) -> None:
    context = load_context(system_path, files)
    session_id = None
    history: list[Message] = []
    if session is not None:
        session_id = session.id
        history = [
            {"role": row["role"], "content": row["content"]} for row in session.messages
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
        messages = context + history
        if prompt == "/context":
            print(json.dumps(messages, indent=2, ensure_ascii=False))
            continue

        if db is not None:
            session_id = storage.append_message(
                db, session_id, "user", prompt, provider.name, model,
                system_path=system_path, files=files,
            )
        messages.append({"role": "user", "content": prompt})
        reply, interrupted = render_response(provider, model, messages, interactive=True)
        if db is not None:
            storage.append_message(
                db, session_id, "assistant", reply, provider.name, model, interrupted=interrupted,
            )
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": reply})


def main() -> None:
    run(OllamaProvider())


def run(provider: Provider) -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List installed models")

    ask = commands.add_parser("ask", help="Send a prompt to a local model")
    ask.add_argument("prompt")
    chat_parser = commands.add_parser("chat", help="Start an interactive conversation")
    chat_parser.add_argument("--temporary", action="store_true", help="Do not save this chat")
    commands.add_parser("sessions", help="List saved conversations")
    resume = commands.add_parser("resume", help="Continue a saved conversation")
    export = commands.add_parser("export", help="Print a Markdown transcript")
    for command in (resume, export):
        command.add_argument("id", type=int, help="Session ID")
    resume.add_argument("--model", help="Override the last model for new turns")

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
            for name in provider.list_models():
                print(name)
            return
        if args.command is None:
            parser.print_help()
            return

        if args.command in ("sessions", "resume", "export"):
            with storage.connect() as db:
                if args.command == "sessions":
                    print("ID\tLast activity (UTC)\tModel\tTitle")
                    for row in storage.list_sessions(db):
                        stamp = row["last_activity"][:19].replace("T", " ")
                        print(f"{row['id']}\t{stamp}\t{row['model']}\t{row['title']}")
                    return
                session = storage.load_session(db, args.id)
                if args.command == "export":
                    export_markdown(session)
                else:
                    model = args.model or session.messages[-1]["model"]
                    chat(provider, model, session.system_path, session.files, db, session)
            return

        model, system_path, files = config.resolve(args)
        if args.command == "ask":
            messages = load_context(system_path, files)
            messages.append({"role": "user", "content": args.prompt})
            render_response(provider, model, messages)
        else:
            with nullcontext() if args.temporary else storage.connect() as db:
                chat(provider, model, system_path, files, db)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    except (ProviderError, sqlite3.Error) as error:
        parser.exit(1, f"corvus: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
