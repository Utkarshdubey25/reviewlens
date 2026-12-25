"""Stage 5: problem discovery — spikes, priority, rating drivers, topics.

    .venv/Scripts/python.exe -m src.problems

Writes data/problems.csv, data/monthly.csv, data/topics.csv.

Four different business questions, and each output answers exactly one:

    spikes    what changed recently?
    priority  what should we fix first?
    drivers   which complaints actually accompany low ratings?
    topics    what are people complaining about that we did not think to ask?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_REVIEWS = 10          # never alert on thinner evidence than this
Z_THRESHOLD = 3.0
BASELINE_MONTHS = 6
MIN_PERIODS = 3           # without this the first months score NaN and the
                          # detector is silent for a whole season


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet("data/reviews.parquet"),
            pd.read_parquet("data/aspects.parquet"))


def monthly_negative(aspects: pd.DataFrame,
                     reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Negative mentions per aspect per month, and that as a SHARE of all reviews.

    The share matters: raw counts conflate volume with rate, and review volume
    itself varies seasonally.
    """
    total = reviews.groupby(reviews.date.dt.to_period("M")).size()
    neg = (aspects[aspects.sentiment == "negative"]
           .drop_duplicates(["review_id", "aspect"]))
    counts = (neg.groupby([neg.date.dt.to_period("M"), "aspect"]).size()
              .unstack(fill_value=0).reindex(total.index, fill_value=0))
    return counts, counts.div(total, axis=0)


def spikes(counts: pd.DataFrame, share: pd.DataFrame, z: float = Z_THRESHOLD,
           minimum: int = MIN_REVIEWS) -> list[dict]:
    """Months where an aspect's share is unusually high vs the previous six."""
    past = share.shift(1).rolling(BASELINE_MONTHS, min_periods=MIN_PERIODS)
    score = (share - past.mean()) / past.std().clip(lower=0.01)
    flags = (score > z) & (counts >= minimum)

    out = []
    for aspect in flags.columns:
        for month in flags.index[flags[aspect]]:
            out.append({"month": str(month), "aspect": aspect,
                        "reviews": int(counts.loc[month, aspect]),
                        "share": round(float(share.loc[month, aspect]), 4),
                        "z": round(float(score.loc[month, aspect]), 2)})
    return sorted(out, key=lambda r: -r["z"])


def priority(aspects: pd.DataFrame, reviews: pd.DataFrame,
             share: pd.DataFrame) -> pd.DataFrame:
    """score = frequency x severity x (1 + growth). Multiplicative on purpose:
    a problem must be somewhat common, somewhat severe and not shrinking to rank
    highly. Each term is written out so the ranking is auditable, not magic."""
    rows = []
    for aspect in share.columns:
        neg = (aspects[(aspects.aspect == aspect) & (aspects.sentiment == "negative")]
               .drop_duplicates("review_id"))
        if len(neg) < MIN_REVIEWS:
            continue
        frequency = len(neg) / len(reviews)              # how common
        severity = (5 - neg.rating.mean()) / 4           # how angry, 0 to 1
        recent = share[aspect].tail(3).mean()
        earlier = share[aspect].iloc[-9:-3].mean()
        growth = max((recent - earlier) / (share[aspect].mean() + 1e-9), 0)
        rows.append({"aspect": aspect, "reviews": len(neg),
                     "frequency": round(frequency, 4),
                     "severity": round(severity, 3),
                     "growth": round(growth, 3),
                     "score": round(frequency * severity * (1 + growth), 5)})
    return (pd.DataFrame(rows).sort_values("score", ascending=False)
            .reset_index(drop=True))


def drivers(aspects: pd.DataFrame, reviews: pd.DataFrame) -> pd.Series:
    """Association between aspects and 1-2 star reviews. CORRELATION, not cause."""
    from sklearn.linear_model import LogisticRegression

    neg = aspects[aspects.sentiment == "negative"]
    X = pd.crosstab(neg.review_id, neg.aspect).clip(upper=1)
    X = X.reindex(reviews.review_id, fill_value=0)
    y = reviews.set_index("review_id").rating.le(2).astype(int).reindex(X.index)
    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X, y)
    return pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False)


def topics(aspects: pd.DataFrame, minimum: int = 30) -> pd.DataFrame:
    """Complaint themes the aspect list does not cover."""
    from bertopic import BERTopic

    sentences = (aspects[aspects.sentiment == "negative"].sentence
                 .drop_duplicates().tolist())
    print(f"  clustering {len(sentences):,} unique negative sentences")
    model = BERTopic(min_topic_size=minimum, verbose=False)
    model.fit_transform(sentences)
    info = model.get_topic_info()
    info.to_csv("data/topics.csv", index=False)
    return info


def main() -> None:
    reviews, aspects = load()
    counts, share = monthly_negative(aspects, reviews)

    share.set_index(share.index.astype(str)).to_csv("data/monthly.csv")
    ranked = priority(aspects, reviews, share)
    ranked.to_csv("data/problems.csv", index=False)

    found = spikes(counts, share)
    pd.DataFrame(found, columns=["month", "aspect", "reviews", "share", "z"]
                 ).to_csv("data/spikes.csv", index=False)

    driver_scores = drivers(aspects, reviews)
    driver_scores.round(4).rename("coefficient").to_csv("data/drivers.csv")

    print(f"{len(reviews):,} reviews | {len(aspects):,} aspect mentions | "
          f"{len(share)} months\n")

    print("prioritised problems")
    print(ranked.to_string(index=False))

    print(f"\nspikes detected: {len(found)}  (data/spikes.csv)")
    for s in found:
        print(f"  {s['month']}  {s['aspect']:<12} {s['reviews']:>4} reviews "
              f"({s['share']:.1%} of that month, z={s['z']})")

    print("\nrating drivers (positive = more common in 1-2 star reviews)")
    print(driver_scores.round(3).to_string())

    print("\ntopics")
    print(topics(aspects).head(12)[["Topic", "Count", "Name"]].to_string(index=False))


if __name__ == "__main__":
    main()
