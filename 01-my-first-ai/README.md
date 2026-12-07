# my-first-ai

Summarize any text file with an AI model that runs on your own laptop. No API key, no internet needed after setup.

- `summarize.py`: sends the whole file to the model and asks for 5 bullet points. Good for short files.
- `summarize_long.py`: for long files. Cuts the text into pieces, summarizes each piece, then summarizes the summaries (map-reduce). If the joined summaries are still too long, it repeats.

## Setup (one time)
1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download).
2. Download the model (about 3.3 GB): `ollama pull qwen3.5:4b`
3. In this folder: `uv sync` (installs the exact package versions from `uv.lock`)

## Run
```
uv run summarize.py notes.txt
uv run summarize_long.py long.txt
```

## Why two scripts?
The model only reads a limited amount of text at once (its context window; Ollama's default is 4,096 tokens, and in our tests it cut any input longer than about 2,050 tokens).
`long.txt` is about 38,000 tokens, so `summarize.py` silently sees only the last ~5% of it, and no warning is printed.
`summarize_long.py` splits the file into 6,000-character pieces (`CHUNK_SIZE`, about 1,500 tokens) so every part gets read.

## Test files
- `notes.txt`: one page of study notes, written for this project.
- `long.txt`: *Alice's Adventures in Wonderland* by Lewis Carroll, from [Project Gutenberg eBook #11](https://www.gutenberg.org/ebooks/11) (public domain, Gutenberg header and footer removed).
