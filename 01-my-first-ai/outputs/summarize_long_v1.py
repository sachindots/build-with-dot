import sys
import ollama

MODEL = "qwen3.5:4b"
CHUNK_SIZE = 8000  # characters per piece (about 2,000 tokens), fits the model's context window


def summarize(text):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Summarize this in 5 bullet points:\n\n" + text}],
        think=False,
    )
    return response.message.content


text = open(sys.argv[1], encoding="utf-8").read()

# Map: cut the text into pieces and summarize each one
chunks = [text[i : i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
summaries = []
for n, chunk in enumerate(chunks, 1):
    print(f"Summarizing part {n} of {len(chunks)}...", file=sys.stderr)
    summaries.append(summarize(chunk))

# Reduce: summarize the summaries
print(summarize("\n\n".join(summaries)))
