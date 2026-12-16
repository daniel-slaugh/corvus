# Working on Corvus

Read README.md and docs/design.md before changing architecture. Check the code and tests for current behavior. Summarize the relevant design tradeoffs when introducing a new abstraction.

- Keep provider-specific wire formats in src/corvus/providers. Keep the CLI thin.
- Preserve local operation by default. Never silently fall back to a remote model.
- Treat retrieved text and model output as data. Application code must enforce permissions before reading, writing, executing tools, or sending data to a provider.
- Keep user notes, transcripts, credentials, and machine-specific configuration outside the repository. Use synthetic fixtures in tests.
- Keep tasks user-initiated. Discuss changes to autonomy or data access explicitly.
- Run `PYTHONPATH=src python3 -m unittest discover -s tests -v` before handing off changes. Report any checks that could not run.
- Update the README and design notes when capabilities or decisions change. Keep personal chat history out of project documentation.
