# Episode 1 commands (for the video description)

Checked on the official pages 2026-12-07.

## 1. Install uv (Python + packages)
Source: https://docs.astral.sh/uv/getting-started/installation/
- macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- Check: `uv --version`

## 2. Install Ollama (runs the model on your laptop)
Source: https://ollama.com/download
- Linux: `curl -fsSL https://ollama.com/install.sh | sh`
- Windows (PowerShell): `irm https://ollama.com/install.ps1 | iex` (or the OllamaSetup.exe installer)
- macOS: download Ollama.dmg from https://ollama.com/download/mac

## 3. Get the model (3.3 GB download, once)
```
ollama pull qwen3.5:4b
ollama run qwen3.5:4b --think=false "Explain overfitting in one sentence."
```

## 4. Create the project
```
uv init --no-package my-first-ai
cd my-first-ai
uv add ollama
git init        # uv already does this if you're not inside another git repo
code .
```

## 5. Run it
```
uv run summarize.py notes.txt
uv run summarize_long.py long.txt
```

Test book: Alice's Adventures in Wonderland, Lewis Carroll, Project Gutenberg eBook #11 (public domain), https://www.gutenberg.org/ebooks/11
