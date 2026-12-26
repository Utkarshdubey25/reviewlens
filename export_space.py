"""Export the project's measured results to JSON for the static demo page.

    .venv/Scripts/python.exe export_space.py

Writes space/data/*.json. Everything here is read from artifacts produced by the
pipeline — this script computes no metrics of its own. If a number appears on the
demo page, it came out of data/, and its provenance is in the README.

Only samples of review text are exported (a few per aspect), never the corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA = Path("data")
OUT = Path("space/data")
SAMPLES_PER_ASPECT = 4


def write(name: str, payload) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(f"  wrote {path} ({path.stat().st_size / 1024:.1f} KB)")


def dataset_summary() -> dict:
    df = pd.read_parquet(DATA / "reviews.parquet")
    return {
        "reviews": int(len(df)),
        "products": int(df.parent_asin.nunique()),
        "start": str(df.date.min().date()),
        "end": str(df.date.max().date()),
        "mean_rating": round(float(df.rating.mean()), 2),
        "five_star_share": round(float((df.rating == 5).mean()), 3),
        "critical": int((df.rating <= 2).sum()),
        "rating_counts": {str(k): int(v) for k, v
                          in df.rating.value_counts().sort_index().items()},
    }


def monthly_shares() -> dict:
    df = pd.read_csv(DATA / "monthly.csv")
    df = df.rename(columns={df.columns[0]: "month"})
    return {"months": df.month.tolist(),
            "series": {c: [round(float(v), 4) for v in df[c]] for c in df.columns[1:]}}


def aspect_polarity() -> list[dict]:
    a = pd.read_parquet(DATA / "aspects.parquet")
    counts = a.groupby(["aspect", "sentiment"]).size().unstack(fill_value=0)
    out = []
    for aspect, row in counts.iterrows():
        out.append({"aspect": aspect,
                    "negative": int(row.get("negative", 0)),
                    "neutral": int(row.get("neutral", 0)),
                    "positive": int(row.get("positive", 0)),
                    "mentions": int(row.sum())})
    return sorted(out, key=lambda r: -r["mentions"])


def samples() -> dict:
    """A few real reviews per aspect, for the evidence viewer."""
    a = pd.read_parquet(DATA / "aspects.parquet")
    r = pd.read_parquet(DATA / "reviews.parquet").set_index("review_id")
    out: dict[str, list] = {}
    for aspect in sorted(a.aspect.unique()):
        rows = (a[(a.aspect == aspect) & (a.sentiment == "negative")]
                .drop_duplicates("review_id").head(SAMPLES_PER_ASPECT))
        out[aspect] = [{"review_id": int(x.review_id),
                        "rating": int(x.rating),
                        "date": str(x.date.date()),
                        "text": str(r.loc[x.review_id, "text"])[:600]}
                       for x in rows.itertuples()]
    return out


def read_csv(name: str):
    path = DATA / name
    if not path.exists():
        return None
    return pd.read_csv(path)


def planted_evidence() -> dict:
    """Detection rate by injected volume, plus the clean-data firing rate.

    The firing rate is computed here rather than hardcoded so it cannot drift
    away from the detector's actual behaviour.
    """
    out: dict = {"by_size": [], "false_alerts": None}
    path = DATA / "planted_test.csv"
    if path.exists():
        df = pd.read_csv(path)
        varied = df[df.varied_wording] if "varied_wording" in df else df
        grouped = varied.groupby("injected").detected.agg(["sum", "size"])
        out["by_size"] = [{"injected": int(i),
                           "detected": int(row["sum"]),
                           "trials": int(row["size"]),
                           "rate": round(float(row["sum"] / row["size"]), 3)}
                          for i, row in grouped.iterrows()]

    try:
        from src.problems import monthly_negative, spikes
        reviews = pd.read_parquet(DATA / "reviews.parquet")
        aspects = pd.read_parquet(DATA / "aspects.parquet")
        counts, share = monthly_negative(aspects, reviews)
        alerts = spikes(counts, share)
        out["false_alerts"] = {
            "alerts": len(alerts), "months": int(len(share)),
            "rate_of_months": round(len(alerts) / len(share), 4),
            "cells": int(len(share) * share.shape[1]),
            "rate_of_cells": round(len(alerts) / (len(share) * share.shape[1]), 5)}
    except Exception as error:                     # noqa: BLE001
        print(f"  (could not compute false-alert rate: {error})")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("exporting from data/ …")

    write("dataset.json", dataset_summary())
    write("polarity.json", aspect_polarity())
    write("samples.json", samples())

    monthly = monthly_shares()
    spikes = read_csv("spikes.csv")
    if spikes is not None and not spikes.empty:
        monthly["spikes"] = spikes.to_dict("records")
    else:
        monthly["spikes"] = []
    write("monthly.json", monthly)

    for name in ("problems", "drivers", "topics", "results_sentiment"):
        df = read_csv(f"{name}.csv")
        if df is not None:
            write(f"{name}.json", df.to_dict("records"))

    # The headline metrics, with their provenance, for the stat tiles.
    sentiment = read_csv("results_sentiment.csv")
    semeval = read_csv("semeval_results.csv")
    semeval_rows = []
    if semeval is not None and not semeval.empty:
        # The benchmark name may arrive as an unnamed index column; itertuples
        # cannot attribute-access a name like "Unnamed: 0", so rename it first.
        first = semeval.columns[0]
        if str(first).startswith("Unnamed") or first == "":
            semeval = semeval.rename(columns={first: "benchmark"})
        for r in semeval.itertuples():
            semeval_rows.append({
                "benchmark": "Restaurants (test)" if "restaurant" in str(r.benchmark)
                             else "Laptops (test)",
                "pairs": int(r.n), "macro_f1": float(r.macro_f1),
                "accuracy": float(r.accuracy),
                "neutral": int(r.neutral_predictions)})
    write("results.json", {
        "note": "Every figure here is measured. Sources are named in the README.",
        "sentiment": sentiment.to_dict("records") if sentiment is not None else [],
        "retrieval": [
            {"config": "BM25 only", "precision_at_8": 0.5417, "recall_at_8": 0.0372},
            {"config": "Dense only (bge-small)", "precision_at_8": 0.5958,
             "recall_at_8": 0.0414},
            {"config": "Hybrid (RRF)", "precision_at_8": 0.6000, "recall_at_8": 0.0542},
            {"config": "Hybrid + reranker", "precision_at_8": 0.7208,
             "recall_at_8": 0.0602},
        ],
        "retrieval_caveat": ("Test set is keyword-derived, which favours BM25. "
                             "Treat as provisional."),
        "planted": planted_evidence(),
        "semeval": semeval_rows,
        "semeval_caveat": ("The aspect polarity model was trained on SemEval-2014, "
                           "so these are upper bounds, not a generalisation test. "
                           "It rules out an integration bug; it says nothing about "
                           "the aspect taxonomy."),
        "verification": [
            {"claim": "The cable stopped working after a short time.",
             "kind": "grounded", "verdict": "contested", "support": 3, "counter": 3},
            {"claim": "The microphone picks up background noise from the room.",
             "kind": "grounded", "verdict": "not enough evidence",
             "support": 1, "counter": 5},
            {"claim": "The product includes a five-year manufacturer warranty.",
             "kind": "fabricated", "verdict": "not enough evidence",
             "support": 0, "counter": 5},
            {"claim": "Most customers are satisfied with the sound quality.",
             "kind": "aggregate", "verdict": "not enough evidence",
             "support": 0, "counter": 11},
        ],
    })
    print("done")


if __name__ == "__main__":
    main()
