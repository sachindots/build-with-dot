"""Chronos-3 on GB electricity demand over Easter 2025: numbers only vs. numbers + a plain-English note.

Run: .venv/bin/python forecast.py   (writes results.json, chart.png, forecasts.csv, note_translation.json)
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from chronos import Chronos3Pipeline
from chronos.chronos3.text.translation import Translator

HERE = Path(globals().get("__file__", "forecast.py")).resolve().parent
DATA = HERE / "data"
NESO = "https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource"
FILES = {  # NESO "Historic Demand Data", one CSV per year
    2023: f"{NESO}/bf5ab335-9b40-4ea4-b93a-ab4af7bce003/download/demanddata_2023.csv",
    2024: f"{NESO}/f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata_2024.csv",
    2025: f"{NESO}/b2bde559-3455-4021-b179-dfe60c0337b0/download/demanddata_2025.csv",
}
MODEL = "amazon/chronos-3-base"
CUTOFF = pd.Timestamp("2025-04-13")  # last context day (Sunday)
H = 14  # forecast Mon 14 Apr - Sun 27 Apr 2025
EVENTS = {"Good Friday": pd.Timestamp("2025-04-18"), "Easter Monday": pd.Timestamp("2025-04-21")}
LAST_YEAR = {"Good Friday": pd.Timestamp("2024-03-29"), "Easter Monday": pd.Timestamp("2024-04-01")}


def load_daily() -> pd.DataFrame:
    """Daily mean of National Demand (ND, MW per half hour) in GW."""
    DATA.mkdir(exist_ok=True)
    frames = []
    for year, url in FILES.items():
        path = DATA / f"demanddata_{year}.csv"
        if not path.exists():
            pd.read_csv(url).to_csv(path, index=False)
        frames.append(pd.read_csv(path, usecols=["SETTLEMENT_DATE", "ND"]))
    raw = pd.concat(frames)
    raw["timestamp"] = pd.to_datetime(raw["SETTLEMENT_DATE"], format="mixed")
    df = raw.groupby("timestamp", as_index=False)["ND"].mean()
    df["target"] = df.pop("ND") / 1000
    df.insert(0, "item_id", "gb_demand")
    return df


df = load_daily()
context = df[df.timestamp <= CUTOFF].reset_index(drop=True)
actual = df[(df.timestamp > CUTOFF) & (df.timestamp <= CUTOFF + pd.Timedelta(days=H))].reset_index(drop=True)
assert len(actual) == H and context.timestamp.diff().dropna().eq(pd.Timedelta(days=1)).all()
series = context.set_index("timestamp")["target"]

# --- The note: its numbers come only from the context (Easter 2024), never from the held-out window. ---
week = pd.Timedelta(days=7)
drops = {}
for name, day in LAST_YEAR.items():
    usual = (series[day - week] + series[day + week]) / 2  # same weekday a week either side
    drops[name] = round(usual - series[day], 1)
NOTE = (
    "Easter 2025 in Great Britain: Good Friday (18 April) and Easter Monday (21 April) are bank holidays, "
    "so offices, schools and factories close and electricity demand drops on those two days. "
    f"Last Easter (2024) daily demand was about {drops['Good Friday']} GW below a normal day on Good Friday "
    f"and about {drops['Easter Monday']} GW below on Easter Monday."
)

# --- Translating the note. Chronos-3 reads structured statements, not raw text. The library's BedrockTranslator
# asks Claude on AWS Bedrock to write them; we have no AWS account, so the agent that built this (Claude) wrote the
# reply by hand from the library's own v1 translation prompt, and the library's own reader (read_reply) checks it
# and turns it into statements. The event markers are the dated episodes in each statement's anchor.
first_day = CUTOFF + pd.Timedelta(days=1)
value_range = series.max() - series.min()
negligible = 0.1 * series.iloc[-len(series) // 8 :].quantile([0.25, 0.75]).diff().iloc[-1]  # prompt STEP 5c


def holiday_statement(name: str) -> dict | None:
    step = (EVENTS[name] - first_day).days
    if drops[name] < negligible:  # the prompt drops changes below 0.1 x IQR of the last eighth
        return None
    r = drops[name] / value_range
    date = EVENTS[name].strftime("%Y-%m-%d")
    return {
        "sentence": f"a one-off negative shock, at {step} steps into the forecast window, a one-step impulse, "
        f"with a peak height around {r:.2f} of the context range.",
        "type": "jump",
        "direction": "down",
        "source": "text",
        "confidence": "medium",
        "anchor": {"kind": "point", "episodes": [{"start_step": step, "end_step": step, "start_date": date, "end_date": date}]},
    }


statements = [s for s in map(holiday_statement, EVENTS) if s]
REPLY = {
    "per_variate": [{"variate": "target", "statements": statements}],
    "unplaced_events": [f"{n}: drop below the negligible size" for n in EVENTS if holiday_statement(n) is None],
}


class HandTranslator(Translator):
    """Returns the reply above instead of calling an LLM."""

    def _complete(self, system, user, tool):
        return REPLY


device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = Chronos3Pipeline.from_pretrained(MODEL, device_map=device)
texts = HandTranslator(
    max_attempts=1, text_version=pipeline.model.text_config.text_version, context_length=pipeline.model_context_length
).translate_df(context, NOTE, prediction_length=H, strict=True)
texts.save(HERE / "note_translation.json")

timings = {}
t0 = time.perf_counter()
plain = pipeline.predict_df(context, prediction_length=H)
timings["numbers_only"] = time.perf_counter() - t0
t0 = time.perf_counter()
noted = pipeline.predict_df(context, prediction_length=H, text=texts)
timings["with_note"] = time.perf_counter() - t0  # includes the first-use load of the text encoder


def scores(pred: pd.DataFrame) -> dict:
    y, p = actual["target"].to_numpy(), pred["predictions"].to_numpy()
    out = {"MAE_GW": float(np.mean(np.abs(y - p))), "MAPE_pct": float(np.mean(np.abs(y - p) / y) * 100)}
    for name, day in EVENTS.items():
        i = int((day - first_day).days)
        out[f"abs_error_{name.replace(' ', '_')}_GW"] = float(abs(y[i] - p[i]))
    return {k: round(v, 3) for k, v in out.items()}


results = {
    "dataset": "GB National Demand (ND), daily mean of half-hourly values, GW",
    "source": "NESO Historic Demand Data, https://www.neso.energy/data-portal/historic-demand-data",
    "source_files": list(FILES.values()),
    "licence": "NESO Open Data Licence, https://www.neso.energy/data-portal/neso-open-licence",
    "context": f"{context.timestamp.min():%Y-%m-%d} to {CUTOFF:%Y-%m-%d} ({len(context)} days)",
    "held_out_window": f"{actual.timestamp.min():%Y-%m-%d} to {actual.timestamp.max():%Y-%m-%d} ({H} days)",
    "events": {k: f"{v:%Y-%m-%d}" for k, v in EVENTS.items()},
    "model": MODEL,
    "chronos_forecasting_version": __import__("importlib.metadata").metadata.version("chronos-forecasting"),
    "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    "runtime_seconds": {k: round(v, 2) for k, v in timings.items()},
    "a_numbers_only": scores(plain),
    "b_with_note": scores(noted),
    "note": NOTE,
    "note_translation": {
        "how": "Written by Claude from chronos' v1 translation prompt instead of BedrockTranslator (no AWS); "
        "checked and converted by chronos' own reply reader. Saved in note_translation.json.",
        "statements": [{"type": s.type, "episodes": s.episodes, "sentence": s.sentence} for s in texts.items["gb_demand"].statements],
        "unplaced_events": REPLY["unplaced_events"],
    },
    "metric_note": "MAE and MAPE of the median forecast over all 14 held-out days; lower is better.",
}
(HERE / "results.json").write_text(json.dumps(results, indent=2, default=str))
pd.DataFrame(
    {"date": actual.timestamp, "actual_GW": actual.target, "numbers_only_GW": plain.predictions.values, "with_note_GW": noted.predictions.values}
).round(3).to_csv(HERE / "forecasts.csv", index=False)

# --- Chart: 1080x1080, dark. At dpi 100, 28 px = 20.2 pt, so every label is >= 21 pt. ---
BG, GREY, GOLD = "#0B0F14", "#8A94A6", "#F5C451"
plt.rcParams.update({"font.size": 22, "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white"})
fig, ax = plt.subplots(figsize=(10.8, 10.8), dpi=100, facecolor=BG)
ax.set_facecolor(BG)
hist = context.tail(14)
for i, (name, day) in enumerate(EVENTS.items()):
    ax.axvspan(day - pd.Timedelta(hours=12), day + pd.Timedelta(hours=12), color=GOLD, alpha=0.13, lw=0)
    ax.text(day, 0.99 - 0.07 * i, name, transform=ax.get_xaxis_transform(), ha="right" if i == 0 else "left", va="top", fontsize=21, color=GOLD)
ax.axvline(CUTOFF + pd.Timedelta(hours=12), color=GREY, ls=":", lw=2)
ax.text(CUTOFF, 0.02, "forecast starts ", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=21, color=GREY)
ax.plot(hist.timestamp, hist.target, color="white", lw=3, alpha=0.55)
ax.plot(actual.timestamp, actual.target, color="white", lw=4, marker="o", ms=8, label="Actual")
ax.plot(plain.timestamp, plain.predictions, color=GREY, lw=4, ls="--", label=f"Numbers only (MAE {results['a_numbers_only']['MAE_GW']:.2f} GW)")
ax.plot(noted.timestamp, noted.predictions, color=GOLD, lw=4, label=f"With the note (MAE {results['b_with_note']['MAE_GW']:.2f} GW)")
ax.set_title("Chronos-3 vs Easter 2025\nGB electricity demand", fontsize=30, color="white", loc="left", pad=20)
ax.set_ylabel("Daily demand (GW)", fontsize=24)
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.tick_params(labelsize=22)
ax.grid(color="white", alpha=0.08)
for side in ax.spines.values():
    side.set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), frameon=False, fontsize=22)
fig.text(0.02, 0.012, "Data: NESO Historic Demand Data (NESO Open Data Licence)", fontsize=21, color=GREY)
fig.subplots_adjust(left=0.13, right=0.94, top=0.85, bottom=0.30)
fig.savefig(HERE / "chart.png", facecolor=BG)

print(json.dumps({k: results[k] for k in ["device", "runtime_seconds", "a_numbers_only", "b_with_note", "note"]}, indent=2))
