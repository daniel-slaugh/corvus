# corvus
A local first, provider agnostic AI orchestration platform focused on digital sovereignty and granular control over context, tools, and agents

## Local chat history

```sh
corvus chat
corvus sessions
corvus resume 1
corvus resume 1 --model qwen3:14b
corvus export 1 > conversation.md
corvus chat --temporary
```

Use an ID from `corvus sessions` and a model from `corvus models`. The first
prompt creates a session. Its first 64 characters serve as the title.
Corvus commits each prompt before calling Ollama, then saves the reply when
streaming finishes. Ctrl+C during generation saves the partial reply with an
interruption marker. A provider failure leaves the prompt in history.

- `/context` shows the active instructions, references and conversation.
- `/clear` keeps the instructions and references. The next prompt starts a
  separate conversation. Existing history stays available.
- `/exit` ends the chat. Resume uses the last model unless overridden.

History is **plain text** in SQLite at `~/.local/share/corvus/corvus.db`.
Corvus saves absolute paths to instructions and reference files. Resume
rereads their current contents, ignores new workspace defaults and stops
if a file is missing. The transcript can contain excerpts from those files.
Export prints only the conversation and related metadata to standard output.

Use `chat --temporary` or one-shot `ask` to skip Corvus storage entirely.
`--no-config` only disables configuration loading.
