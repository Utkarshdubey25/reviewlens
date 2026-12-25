"""Stage 10: does the spike detector find a problem we planted?

    .venv/Scripts/python.exe -m src.planted_test

This answers "how do you know it finds real problems?" — and the honest answer
is: I can prove it detects a problem I injected, at what size, and with what
false-alert rate. I cannot prove it catches every real one, because real
problems are not labelled.

Two numbers matter together. A detector that flags everything has a perfect
detection rate and is worthless, so always report the false-alert rate on the
unchanged data alongside the detection rate.
"""

from __future__ import annotations

import pandas as pd

from src.aspects import analyse
from src.problems import monthly_negative, spikes

MONTHS = ["2021-03", "2021-09", "2022-06"]
SIZES = [10, 25, 50, 100]

WORDINGS = {
    "durability": [
        "It broke and stopped working after one week.",
        "The unit died on me after a few days of use.",
        "Stopped working entirely, very poor build quality.",
        "It fell apart almost immediately, the build quality is terrible.",
    ],
    "sound": [
        "There is a constant buzzing noise in the audio.",
        "The sound output is muffled and distorted.",
        "Audio quality is poor, it hums constantly.",
    ],
}


def run(mutations: bool = True) -> pd.DataFrame:
    reviews = pd.read_parquet("data/reviews.parquet")
    baseline = pd.read_parquet("data/aspects.parquet")
    rows = []

    for month in MONTHS:
        for aspect, lines in WORDINGS.items():
            for n in SIZES:
                fake = pd.DataFrame({
                    "review_id": range(10**6, 10**6 + n),
                    "date": pd.Timestamp(month + "-15"),
                    "rating": 1,
                    "text": [(lines[i % len(lines)] + f" (variant {i})")
                             if mutations else lines[0] for i in range(n)]})
                all_reviews = pd.concat([reviews, fake], ignore_index=True)
                all_aspects = pd.concat([baseline, analyse(fake)],
                                        ignore_index=True)
                counts, share = monthly_negative(all_aspects, all_reviews)
                flagged = {(s["month"], s["aspect"]) for s in spikes(counts, share)}
                rows.append({"month": month, "aspect": aspect, "injected": n,
                             "varied_wording": mutations,
                             "detected": (month, aspect) in flagged})
    return pd.DataFrame(rows)


def main() -> None:
    reviews = pd.read_parquet("data/reviews.parquet")
    aspects = pd.read_parquet("data/aspects.parquet")

    counts, share = monthly_negative(aspects, reviews)
    clean_alerts = spikes(counts, share)
    months = len(share)
    print(f"FALSE ALARMS on unchanged data: {len(clean_alerts)} alerts across "
          f"{months} months ({len(clean_alerts) / months:.1%} of months)")
    for alert in clean_alerts[:10]:
        print(f"  {alert['month']}  {alert['aspect']}  "
              f"{alert['reviews']} reviews  z={alert['z']}")

    print("\nPLANTED DETECTION (identical wording)")
    flat = run(mutations=False)
    print(flat.to_string(index=False))

    print("\nPLANTED DETECTION (varied wording — the realistic case)")
    varied = run(mutations=True)
    print(varied.to_string(index=False))

    summary = (varied.groupby("injected")
               .agg(detected=("detected", "sum"), trials=("detected", "size")))
    summary["detection_rate"] = (summary.detected / summary.trials).round(2)
    print("\nDetection rate by injected volume (varied wording):")
    print(summary.to_string())

    varied.to_csv("data/planted_test.csv", index=False)
    print("\nwrote data/planted_test.csv")
    print("\nReport this as: minimum detectable burst of N reviews, at a "
          "false-alert rate of X% per month. Do NOT report it as real-world "
          "recall.")


if __name__ == "__main__":
    main()
