# Corvus

*Context Orchestration and Retrieval Via User Sovereignty*

Corvus is a local-first, provider-agnostic AI orchestration platform focused on digital sovereignty and granular control over context, tools, and agents.

The first goal is to select a few notes, work with a local model, and carry the result into another session without copying files into a provider's app.

## Run the starter

With Python 3.12 or newer and uv installed, run these commands from the repository root.

```sh
uv run corvus --help
uv run corvus models
uv run python -m unittest discover -s tests -v
```

The models command lists installed models through a running local Ollama server. It does not download models or start the server. The tests use simulated responses and run offline with the standard library.

For a checkout without uv, use `PYTHONPATH=src python3 -m corvus --help` and `PYTHONPATH=src python3 -m unittest discover -s tests -v` on macOS or Linux.

## Project map

- `src/corvus/cli.py` parses commands and displays results.
- `src/corvus/providers/` defines the provider interface and local Ollama adapter.
- `tests/` exercises the CLI and adapter without a live service.
- [Design and roadmap](docs/design.md) separates planned capabilities from the current implementation.
- [Agent instructions](AGENTS.md) give coding assistants a shared starting point.
