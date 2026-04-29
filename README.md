# sec-brain

AI-powered second brain — captures Outlook emails, Teams chats, web pages, YouTube videos and documents into an Obsidian vault using Azure OpenAI.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
cp .env.example .env   # fill in your Azure OpenAI + vault path
sec-brain --help
```
