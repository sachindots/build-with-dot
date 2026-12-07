import sys
import ollama

MODEL = "qwen3.5:4b"

text = open(sys.argv[1], encoding="utf-8").read()

response = ollama.chat(
    model=MODEL,
    messages=[{"role": "user", "content": "Summarize this in 5 bullet points:\n\n" + text}],
    think=False,  # skip the model's hidden "thinking" step: faster answers
)
print(response.message.content)
