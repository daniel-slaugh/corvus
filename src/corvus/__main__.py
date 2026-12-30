import argparse
import json
import sqlite3
import sys
from contextlib import closing, nullcontext
from pathlib import Path

from . import config, routing, storage
from .privacy import Context, decision
from .providers.base import Location, Message, Provider, ProviderError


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


def load_context(context: Context) -> list[Message]:
    system_path = context.system_path
    messages: list[Message] = []
    if system_path is not None:
        messages.append({"role": "system", "content": read_markdown(system_path)})
    for path in context.files:
        reference = f"Reference material from {path.name}:\n\n{read_markdown(path)}"
        messages.append({"role": "user", "content": reference})
    return messages


def export_markdown(session: storage.Session) -> None:
    print(f"# {session.title}")
    for message in session.messages:
        role = message["role"].capitalize()
        print(f"\n## {role} ({message['provider']} / {message['model']})\n")
        print(message["content"])


def show_status(
    provider: Provider, model: str, context: Context, session_id: int | None, count: int
) -> None:
    print(f"Provider: {provider.name}\nModel: {model}\nInference: {provider.location(model)}")
    for label, value in (("Workspace", context.workspace), ("Project", context.project),
                         ("Profile", context.profile), ("Session", session_id)):
        if value is not None:
            print(f"{label}: {value}")
    print(f"Privacy: {context.privacy}\nContext files: {len(context.files)}\nHistory messages: {count}")


def authorize(
    provider: Provider, model: str, location: Location, context: Context, count: int
) -> bool:
    action = decision(context.privacy, location)
    if action == "allow":
        return True
    if action == "deny":
        print(f"Local-only context blocked for {provider.name}/{model} ({location}).", file=sys.stderr)
        return False
    system = context.system_path.name if context.system_path else None
    files = [path.name for path in context.files]
    print(f"Provider: {provider.name}  Model: {model}  Inference: {location}\n"
          f"System: {system!r}  Context files: {files!r}\n"
          f"History messages: {count}  Privacy: {context.privacy}", file=sys.stderr)
    if not sys.stdin.isatty():
        print("Confirmation requires an interactive terminal.", file=sys.stderr)
        return False
    print("Send this conversation and subsequent turns to this destination? [y/N] ",
          end="", flush=True, file=sys.stderr)
    try:
        return input().strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False


def chat(
    provider: Provider, model: str, context: Context, db: sqlite3.Connection | None,
    session: storage.Session | None = None,
) -> None:
    references = load_context(context)
    approval = None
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
            approval = None
            history.clear()
            session_id = None
            continue
        if prompt == "/status":
            show_status(provider, model, context, session_id, len(history))
            continue
        messages = references + history
        if prompt == "/context":
            print(json.dumps(messages, indent=2, ensure_ascii=False))
            continue

        location = provider.location(model)
        scope = (provider.name, model, location, context)
        if approval != scope:
            approval = None
            if not authorize(provider, model, location, context, len(history)):
                print("Message not sent.", file=sys.stderr)
                continue
            approval = scope
        if db is not None:
            session_id = storage.append_message(
                db, session_id, "user", prompt, provider.name, model,
                context=context,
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
    run()


def run(*providers: Provider) -> None:
    parser = argparse.ArgumentParser(prog="corvus")
    commands = parser.add_subparsers(dest="command")
    models = commands.add_parser("models", help="List available models")
    models.add_argument("--provider", help="Only list models from this provider")

    ask = commands.add_parser("ask", help="Send a prompt to a model")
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
        if args.command is None:
            parser.print_help()
            return

        if args.command in ("models", "resume", "ask", "chat"):
            settings = {} if getattr(args, "no_config", False) else config.load_config()
            router = routing.Router(providers or routing.production(settings), settings)

        if args.command == "models":
            rows, failures = router.discover(args.provider)
            print("Provider\tModel\tInference")
            for row in rows:
                print(*row, sep="\t")
            for failure in failures:
                print(failure, file=sys.stderr)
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
                    last = session.messages[-1]
                    provider, model = router.resolve(args.model, (last["provider"], last["model"]))
                    context = config.apply_policy(session.context, settings)
                    chat(provider, model, context, db, session)
            return

        provider, model = router.resolve(args.model)
        context = config.resolve(args, settings)
        if args.command == "ask":
            messages = load_context(context)
            if not authorize(provider, model, provider.location(model), context, 0):
                parser.exit(1, "Message not sent.\n")
            messages.append({"role": "user", "content": args.prompt})
            render_response(provider, model, messages)
        else:
            with nullcontext() if args.temporary else storage.connect() as db:
                chat(provider, model, context, db)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    except (ProviderError, sqlite3.Error) as error:
        parser.exit(1, f"corvus: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
