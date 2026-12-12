# Obsidian descriptive-calculator publishing rules

- Preserve the original `main.py` Python project and its configuration.
- Preserve the Obsidian plugin id `descriptive-calculator` and mobile support (`isDesktopOnly: false`).
- Treat the SHA-checked installed WebVault binary as authoritative until the later UI changes are reconciled into `source/`; never silently replace it with a differently built bundle.
- Keep the release manifest version, release tag, and assets consistent.
- Do not commit Obsidian vault content, tokens, secrets, editor profiles, or node_modules.
- Never emit a UTF-8 BOM.
- Run source tests and verify immutable release asset hashes before publishing.
