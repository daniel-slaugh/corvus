# Design and roadmap

## Current scope

The CLI lists models from a local Ollama server. The provider interface covers discovery only. There is no inference, storage, tool execution, or background worker yet.

## Decisions

- Start with a Python CLI so each request and response is easy to inspect. Add a desktop interface once the core works independently of the terminal.
- Keep ordinary Markdown files in the user's existing PARA layout as authoritative sources. Any search index should be rebuildable. Keep generated drafts separate from originals.
- Separate work and personal sessions, including their retrieval scope and history. Allow users to inspect the exact context before sending it. A provider switch must respect the destination's permissions for the entire conversation.
- Distinguish a model that generates a response from an agent that can use tools. Local model access grants no implicit permission to act. Require explicit grants for files, execution and outbound transfers.
- Begin with user-initiated assistance. Add bounded, inspectable tasks later. Unattended scheduling is deferred.

## Next increments

1. Add local chat against a selected installed model. Test two turns with a fake provider and inspect the request sent on each turn.
2. Add explicit note selection, preview, and a test proving an unselected note stays out of the request.
3. Save local session records and portable Markdown handoffs. Preserve the distinction between user decisions and model proposals.
4. Introduce a single read-only tool with argument validation, an execution limit and a visible action record. Test denials before adding writes.
5. Evaluate additional providers, Codex and Claude Code adapters, and MCP tools. Add semantic retrieval only when simple search misses useful context.

Revisit storage, provider costs and sandboxing before enabling automated execution. A project folder or Git worktree alone does not isolate a process.
