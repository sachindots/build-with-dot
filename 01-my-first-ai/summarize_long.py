import sys
import ollama

MODEL = "qwen3.5:4b"
CHUNK_SIZE = 6000  # characters per piece (about 1,500 tokens), small enough for the model to read whole


def summarize(text):
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": "Summarize this in 5 bullet points:\n\n" + text}],
        think=False,
    )
    return response.message.content


text = open(sys.argv[1], encoding="utf-8").read()

# Map: cut the text into pieces and summarize each one.
# Reduce: join the summaries. Still too long? Do it again.
while len(text) > CHUNK_SIZE:
    chunks = [text[i : i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
    print(f"Summarizing {len(chunks)} pieces...", file=sys.stderr)
    text = "\n\n".join(summarize(chunk) for chunk in chunks)

print(summarize(text))
