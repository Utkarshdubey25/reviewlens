"""Stage 1: EDA. Writes charts to data/eda/ and prints reading material.

Run from the project root:
    .venv/Scripts/python.exe -m src.explore

The charts go straight into the README. The printed reviews are the point:
read them before writing the aspect list in stage 4.
"""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")           # no display needed
import matplotlib.pyplot as plt  # noqa: E402

EDA = Path("data/eda")
BLUE = "#4C6EF5"


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(EDA / f"{name}.png", dpi=130)
    plt.close(fig)
    print(f"  saved data/eda/{name}.png")


def chart_ratings(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 3))
    df.rating.value_counts().sort_index().plot.bar(ax=ax, color=BLUE)
    ax.set_title("Rating distribution")
    ax.set_xlabel("stars")
    ax.set_ylabel("reviews")
    save(fig, "ratings")


def chart_volume(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    df.groupby(df.date.dt.to_period("M")).size().plot(ax=ax, color=BLUE)
    ax.set_title("Reviews per month")
    ax.set_ylabel("reviews")
    save(fig, "volume")


def chart_length(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    df.text.str.split().str.len().clip(upper=400).plot.hist(
        bins=40, ax=ax, color=BLUE)
    ax.set_title("Review length")
    ax.set_xlabel("words (clipped at 400)")
    save(fig, "length")


def chart_drift(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3))
    monthly = df.groupby(df.date.dt.to_period("M")).agg(
        mean_rating=("rating", "mean"),
        mean_words=("text", lambda s: s.str.split().str.len().mean()))
    monthly["mean_words"] = monthly["mean_words"] / 100   # scale for one axis
    monthly.plot(ax=ax)
    ax.set_title("Mean rating (left) and review length/100 over time")
    save(fig, "drift")


def chart_products(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    df.parent_asin.value_counts().plot.hist(bins=30, ax=ax, color=BLUE)
    ax.set_title("Reviews per product")
    ax.set_xlabel("reviews")
    save(fig, "products")


def main() -> None:
    EDA.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/reviews.parquet")
    print(f"{len(df):,} reviews, {df.parent_asin.nunique()} products\n")

    print("charts:")
    for chart in (chart_ratings, chart_volume, chart_length,
                  chart_drift, chart_products):
        chart(df)

    print("\nratings:")
    print(df.rating.value_counts().sort_index().to_string())
    print("\nmonthly mean rating (last 12):")
    print(df.groupby(df.date.dt.to_period("M")).rating.mean().tail(12).to_string())

    # Now go and actually read these.
    pd.set_option("display.max_colwidth", 400)
    print("\n" + "=" * 70)
    print("20 NEGATIVE REVIEWS — read every one")
    print("=" * 70)
    for t in df[df.rating <= 2].sample(20, random_state=1).text:
        print(f"\n- {t[:500]}")
    print("\n" + "=" * 70)
    print("20 POSITIVE REVIEWS — read every one")
    print("=" * 70)
    for t in df[df.rating >= 4].sample(20, random_state=1).text:
        print(f"\n- {t[:500]}")


if __name__ == "__main__":
    main()
