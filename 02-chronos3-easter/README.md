# Chronos-3 vs Easter 2025

Amazon's Chronos-3 (`amazon/chronos-3-base`) forecasts two weeks of Great Britain's daily electricity demand
(Mon 14 to Sun 27 April 2025) twice: (a) from the numbers alone, (b) with a plain-English note that Good Friday and
Easter Monday are bank holidays. Both are scored against what really happened.

## Run

```bash
uv venv .venv --python 3.12 && VIRTUAL_ENV=.venv uv pip install "chronos-forecasting>=3.0" pandas matplotlib jupyter && .venv/bin/python forecast.py
```

The first run downloads the model (~1 GB) and the text encoder Qwen3-Embedding-0.6B (~1.2 GB). It runs on a GPU if
there is one (here an RTX 3060 Laptop GPU, 6 GB), else on the CPU. `forecast.ipynb` is the same code as a notebook.

## Result (whatever came out; nothing tuned)

See `results.json`. Over the 14 days the note did **not** help: MAE 1.00 GW without it, 1.04 GW with it (MAPE 4.33% vs
4.48%). The note moved Easter Monday's forecast down by 3.5 GW, but this year's real Easter Monday drop was
smaller than last year's, so that day got worse (error 1.41 to 2.11 GW).

## How the note reaches the model

Chronos-3 does not read raw text. A translator LLM rewrites the note into fixed sentence forms with dated
"episodes" (the event markers), and a Qwen3 embedding of those sentences is prepended to the series. The library's
translator calls Claude on AWS Bedrock; we have no AWS account, so the reply was written by hand (by Claude, following
the library's own v1 translation prompt) and checked by the library's own reply reader. The note's sizes come only
from the context (Easter 2024), never from the held-out days. Following the prompt's rule, Good Friday's 2024
drop (0.6 GW) counted as negligible, so only Easter Monday got a statement. Translation: `note_translation.json`.

## Files

`forecast.py`, `forecast.ipynb`, `results.json`, `forecasts.csv` (day by day), `chart.png` (1080x1080),
`note_translation.json`, `data/` (downloaded on first run, not in the repo).

## Sources

- Data: NESO Historic Demand Data, https://www.neso.energy/data-portal/historic-demand-data. Licence: NESO Open Data
  Licence, https://www.neso.energy/data-portal/neso-open-licence. Series: daily mean of `ND` (National Demand), GW.
- Model: https://huggingface.co/amazon/chronos-3-base (Apache-2.0); code: https://github.com/amazon-science/chronos-forecasting
  (`chronos-forecasting` 3.0.0); text example: `notebooks/chronos-3-text.ipynb` in that repo.
- Chronos-3's training cutoff is 2025-01-15 (model card), so April 2025 is unseen.
