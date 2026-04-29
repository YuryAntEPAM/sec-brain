# sec-brain — Agent Guidelines

## Project Overview

**sec-brain** is an AI-powered second brain that captures information from Outlook emails,
Microsoft Teams chats/meetings, web pages, YouTube videos, and documents (PDF/Word), processes
them with Azure OpenAI, and saves structured Markdown notes into a local Obsidian vault
organised by source type.

Stack: **Python 3.11+**, **Azure OpenAI**, **Microsoft Graph API**, **Obsidian (local vault)**.

---

## Build / Run / Lint / Test Commands

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
.venv\Scripts\activate             # Windows

# Install all dependencies
pip install -r requirements.txt

# Install dev dependencies (lint, test, type-check)
pip install -r requirements-dev.txt

# Run the full application (CLI entry point)
python -m sec_brain.cli

# --- Linting & formatting ---
ruff check .                        # fast linter (replaces flake8)
ruff format .                       # formatter (replaces black)
mypy sec_brain/                     # static type checking

# Fix lint issues automatically
ruff check . --fix

# --- Testing ---
pytest                              # run all tests
pytest tests/unit/                  # run only unit tests
pytest tests/integration/           # run only integration tests

# Run a SINGLE test file
pytest tests/unit/test_email_processor.py

# Run a SINGLE test by name
pytest tests/unit/test_email_processor.py::test_extract_action_items

# Run tests with coverage
pytest --cov=sec_brain --cov-report=term-missing

# Pre-commit (runs ruff + mypy + pytest on changed files)
pre-commit run --all-files
```

---

## Project Structure

```
sec-brain/
├── sec_brain/                  # main package
│   ├── __init__.py
│   ├── cli.py                  # Click-based CLI entry point
│   ├── config.py               # settings loaded from .env via pydantic-settings
│   ├── ai/
│   │   ├── client.py           # Azure OpenAI client wrapper
│   │   ├── prompts.py          # all system/user prompt templates
│   │   └── summariser.py       # summarise / extract / tag logic
│   ├── sources/
│   │   ├── base.py             # abstract BaseSource class
│   │   ├── outlook.py          # Microsoft Graph API — email ingestion
│   │   ├── teams.py            # Microsoft Graph API — Teams chats/meetings
│   │   ├── web.py              # URL fetcher + HTML-to-markdown
│   │   ├── youtube.py          # YouTube transcript extraction
│   │   └── documents.py        # PDF / Word document parser
│   ├── vault/
│   │   ├── writer.py           # writes .md files into Obsidian vault
│   │   ├── templates.py        # Jinja2 note templates per source type
│   │   └── linker.py           # adds [[wiki-links]] and #tags
│   └── scheduler/
│       └── sync.py             # APScheduler background sync jobs
├── tests/
│   ├── unit/                   # pure unit tests, no external calls
│   └── integration/            # tests against real APIs (need env vars)
├── .env.example                # template for required env variables
├── pyproject.toml              # project metadata, tool config
├── requirements.txt
├── requirements-dev.txt
└── AGENTS.md
```

---

## CLI Help Text

Every Click command and group **must** have an up-to-date docstring that serves as its
`--help` text. Keep help text in sync whenever you:

- Add a new command or command group to `sec_brain/cli.py`
- Add a new source type (new file under `sec_brain/sources/`)
- Change behaviour that affects how a command works (e.g. chunking thresholds,
  supported file formats, fallback strategies)

### Rules

1. **Group docstrings** (`@cli.group()`, `@capture.group()`, etc.) must list all child
   commands with a one-line description each.
2. **Command docstrings** must describe:
   - What the command does (one sentence)
   - Any non-obvious behaviour (chunking, fallbacks, limits)
   - Supported input formats where relevant
   - At least one `Example:` block using `\b` to preserve formatting
3. Use `\b` before literal blocks (examples, bullet lists) to prevent Click from
   reflowing the text.
4. After adding or modifying a command, verify the help renders correctly:

```bash
python -m sec_brain.cli --help
python -m sec_brain.cli capture --help
python -m sec_brain.cli capture document --help
```

---

### Python Version & Typing

- Target **Python 3.11+**. Use `match` statements, `tomllib`, and modern union syntax (`X | Y`).
- **All functions and methods must have full type annotations** — parameters and return types.
- Use `from __future__ import annotations` only when needed for forward references.
- Prefer `TypeAlias` for complex type definitions. Use `TypeVar` and `Generic` for reusable abstractions.
- Use `dataclass` or `pydantic.BaseModel` for structured data — never bare dicts for domain objects.

```python
# Good
def extract_summary(text: str, max_tokens: int = 500) -> str:
    ...

# Bad
def extract_summary(text, max_tokens=500):
    ...
```

### Imports

Order imports with `ruff` (isort-compatible):
1. Standard library
2. Third-party packages
3. Local `sec_brain.*` imports

Separate each group with a blank line. Use absolute imports only — no relative imports.

```python
import os
from pathlib import Path

import httpx
from pydantic import BaseModel

from sec_brain.ai.client import AzureAIClient
```

### Formatting

- `ruff format` enforces style (88-char line length, same as black).
- Strings: double quotes (`"..."`).
- Trailing commas in multi-line collections and function signatures.
- No semicolons. One statement per line.

### Naming Conventions

| Element | Convention | Example |
|---------|-----------|---------|
| Modules | `snake_case` | `outlook.py` |
| Classes | `PascalCase` | `EmailProcessor` |
| Functions/methods | `snake_case` | `fetch_recent_emails()` |
| Constants | `UPPER_SNAKE_CASE` | `MAX_TOKENS = 4096` |
| Private methods | leading underscore | `_parse_body()` |
| Async functions | prefix with verb, no special marker | `async def fetch_emails()` |
| Type aliases | `PascalCase` | `NoteMetadata = dict[str, str]` |

### Async Patterns

- Use `async/await` throughout for I/O-bound operations (Graph API calls, LLM calls, file writes).
- Use `asyncio.gather()` for concurrent independent tasks.
- Never use `asyncio.run()` inside library code — only in `cli.py` entry points.

### Error Handling

- Use custom exceptions defined in `sec_brain/exceptions.py` (e.g., `GraphAPIError`, `SummarisationError`).
- Never silently swallow exceptions. Log with context then re-raise or handle explicitly.
- Use `structlog` for structured logging. Include relevant context fields.

```python
# Good
try:
    result = await client.fetch_email(email_id)
except httpx.HTTPStatusError as exc:
    logger.error("email_fetch_failed", email_id=email_id, status=exc.response.status_code)
    raise GraphAPIError(f"Failed to fetch email {email_id}") from exc

# Bad
try:
    result = await client.fetch_email(email_id)
except Exception:
    pass
```

### Configuration & Secrets

- All secrets and paths are loaded via `pydantic-settings` from `.env` (never hardcoded).
- Settings live in `sec_brain/config.py` as a `Settings(BaseSettings)` class.
- Access settings via a module-level singleton: `from sec_brain.config import settings`.

```python
# .env.example
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4o
GRAPH_CLIENT_ID=...
GRAPH_CLIENT_SECRET=...
GRAPH_TENANT_ID=...
OBSIDIAN_VAULT_PATH=/Users/you/Documents/Obsidian/MyVault
```

### Testing

- Unit tests use `pytest` + `pytest-asyncio` + `unittest.mock`.
- Mock all external I/O (Graph API, Azure OpenAI, filesystem) in unit tests.
- Integration tests are gated by a `pytest.mark.integration` marker and require real env vars.
- Test file naming: `test_<module>.py`. Test function naming: `test_<behaviour_description>`.
- Use `pytest.fixture` for shared setup; avoid class-based test structure unless truly needed.

### Obsidian Note Format

Every generated note must begin with YAML frontmatter:

```markdown
---
source: outlook | teams | web | youtube | document
captured_at: 2026-04-02T14:30:00
tags: [meeting, action-items, project-x]
original_url: https://...
---

# Title

## Summary
...

## Key Points
- ...

## Action Items
- [ ] ...

## Links
- [[Related Note]]
```

---

## Architecture Decisions

- **Azure OpenAI over raw OpenAI**: corporate data must not leave the company tenant.
- **Microsoft Graph API** for Outlook/Teams — requires an Azure AD app registration with
  `Mail.Read`, `Chat.Read`, `OnlineMeetings.Read`, `Calendars.Read` permissions.
- **youtube-transcript-api** for YouTube (no API key needed for public videos); fall back to
  `yt-dlp` for age-restricted or auto-generated transcripts.
- **markdownify** + **trafilatura** for web page extraction (trafilatura for main content,
  markdownify for conversion).
- **APScheduler** with `AsyncIOScheduler` for background syncs (e.g. email every 15 min).
- **Click** for the CLI interface.
- **Obsidian** vault is written as plain `.md` files — no Obsidian plugin dependency required.

---

## Key Dependencies (planned)

```
openai>=1.30          # Azure OpenAI SDK
msgraph-sdk           # Microsoft Graph API
httpx                 # async HTTP client
pydantic>=2.0         # data validation and settings
pydantic-settings     # .env loading
click                 # CLI
jinja2                # note templates
trafilatura           # web content extraction
markdownify           # HTML to Markdown
youtube-transcript-api# YouTube transcripts
pymupdf               # PDF parsing
python-docx           # Word document parsing
apscheduler           # background scheduling
structlog             # structured logging
```

Dev:
```
pytest pytest-asyncio pytest-cov
ruff mypy
pre-commit
```
