<div align="center">

# 🛠️ build-with-dot

**Small, real AI projects you can run on a normal laptop.**<br>
Code from the videos on Instagram [@sachin.dots](https://www.instagram.com/sachin.dots/): one useful AI thing, every day.

![License: MIT](https://img.shields.io/badge/code-MIT-22c55e)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/setup-uv-de5fe9)
![Tested on RTX 3060 6GB](https://img.shields.io/badge/tested%20on-RTX%203060%206GB-76b900?logo=nvidia&logoColor=white)
![Projects](https://img.shields.io/badge/projects-3-f97316)

</div>

> **Every result here is real.** The outputs folders hold what actually came out, including the runs that failed. Failures teach more than demos.

## Projects

| # | Project | What you'll learn | Difficulty | Needs |
|:-:|---|---|:-:|---|
| 01 | [**My first AI script**](01-my-first-ai/) | Run an AI model on your laptop, call it from Python, and fix the "file too long" trap with map-reduce | 🟢 Beginner | Any laptop, 4 GB free disk |
| 02 | [**Chronos-3 vs Easter**](02-chronos3-easter/) | Forecast electricity use with Amazon's new model, and test if a plain-English note helps | 🟡 Intermediate | GPU helps, CPU works |
| 03 | [**Molmo 3: point and measure**](03-molmo3-kettles/) | Ask an AI to find objects in a photo and guess how far away they are | 🟡 Intermediate | GPU 6 GB + 16 GB RAM |

---

<details open>
<summary><b>01 · My first AI script</b>: summarize any text file, offline</summary>
<br>

```bash
cd 01-my-first-ai
ollama pull qwen3.5:4b
uv sync
uv run summarize.py notes.txt
```

What happened when we fed it a whole book (*Alice in Wonderland*, ~38,000 tokens):

| Approach | What the model saw | Result | Time |
|---|---|---|:-:|
| ❌ Plain script | only the last ~2,000 tokens | summary of the ending, no warning | 3 s |
| ❌ Map-reduce, 1 combine step | every piece, but the combine step got cut | made things up | 4.5 min |
| ✅ Map-reduce, repeat until it fits | 25 → 5 → 2 pieces → 1 | whole story, start to finish | ~6 min |

➡️ [Full walkthrough](01-my-first-ai/) · [Setup commands](01-my-first-ai/SETUP.md) · [Real outputs](01-my-first-ai/outputs/)
</details>

<details>
<summary><b>02 · Chronos-3 vs Easter</b>: did the note help? (no)</summary>
<br>

<img src="02-chronos3-easter/chart.png" width="420" alt="Chronos-3 forecast vs actual GB electricity demand over Easter 2025">

| Forecast | Average error |
|---|:-:|
| Numbers only | **1.00 GW** |
| With a note about last Easter | 1.04 GW |

The note made it *slightly worse*: last year's holiday dip was bigger than this year's. A note only helps if it's right.

➡️ [Code + how it works](02-chronos3-easter/)
</details>

<details>
<summary><b>03 · Molmo 3</b>: point at things in a photo, guess the distance</summary>
<br>

<img src="03-molmo3-kettles/outputs/molmo3-kettles.png" width="420" alt="Molmo 3 marks the front kettle at 0.41 m and the back kettle at 0.68 m">

| Asked | Model's answer |
|---|---|
| How far is each kettle? | front **0.41 m**, back **0.68 m** |
| Where are the handles? | front 0.54 m, back 0.69 m |
| Where's the spoon? | 🎯 dot on the spoon |

➡️ [Code + what didn't work](03-molmo3-kettles/)
</details>

---

<details>
<summary><b>❓ New to this? Set up once (10 minutes)</b></summary>
<br>

1. Install **uv** (Python + packages): `curl -LsSf https://astral.sh/uv/install.sh | sh` (Windows: see [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/))
2. Install **Ollama** (runs models locally): [ollama.com/download](https://ollama.com/download)
3. Install **Git**, then get this repo:
   ```bash
   git clone https://github.com/sachindots/build-with-dot.git
   cd build-with-dot
   ```
4. Open any project folder and follow its README.
</details>

<details>
<summary><b>💬 Stuck or got a cool result?</b></summary>
<br>

Open an [issue](https://github.com/sachindots/build-with-dot/issues) with what you ran and the error, or comment on the video. ⭐ Star the repo if it helped: it tells me which projects to build next.
</details>

<div align="center"><sub>Code: MIT. Data, texts and photos keep their own licences, listed in each project's README.</sub></div>
