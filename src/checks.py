"""Data invariants for every stage's output.

    .venv/Scripts/python.exe -m src.checks

Exit code 0 = everything that exists is valid. Exit code 1 = something is wrong.
Run this after every pipeline stage — it is the cheapest bug-catcher you have.

Artifacts that don't exist yet are skipped, so this works from stage 1 onward.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

DATA = Path("data")
FAILURES: list[str] = []
SKIPPED: list[str] = []


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def require(path: Path, how: str) -> Path:
    """A missing artifact is a SKIP, not a failure.

    Checks verify the correctness of what exists. Which stages remain unbuilt is
    the job of /next. If a fresh project reported five failures for files no one
    has written yet, you would learn to ignore failures — so absence is skipped.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} ({how})")
    return path


def check_reviews() -> None:
    df = pd.read_parquet(require(DATA / "reviews.parquet", "run: python -m src.prepare"))

    expect(list(df.columns) == ["review_id", "parent_asin", "date", "rating", "text"],
           f"unexpected columns: {list(df.columns)}")
    expect(pd.api.types.is_datetime64_any_dtype(df.date),
           f"date must be datetime64, got {df.date.dtype} — check prepare.py")
    expect(df.date.is_monotonic_increasing,
           "rows must be sorted by date — the time-based split depends on it")
    expect(df.review_id.tolist() == list(range(len(df))),
           "review_id must be 0..n-1 in row order")
    expect(df.review_id.is_unique, "duplicate review_id")
    expect(df.text.notna().all(), "null review text")
    expect(df.text.is_unique, "duplicate review text — dedupe failed")
    expect(df.rating.dtype.kind == "i",
           f"rating must be an integer dtype, got {df.rating.dtype} — "
           f"casting is explicit in prepare.py; do not rely on inference")
    expect(df.rating.between(1, 5).all(), f"rating outside 1-5: {sorted(df.rating.unique())}")
    expect(df.text.str.split().str.len().min() >= 5, "review shorter than 5 words")
    expect(0 < len(df) <= 20_000, f"unexpected row count {len(df)}")

    print(f"    {len(df):,} reviews | {df.parent_asin.nunique()} products | "
          f"{df.date.min():%Y-%m} to {df.date.max():%Y-%m} | "
          f"mean rating {df.rating.mean():.2f}")


def check_questions() -> None:
    path = require(DATA / "questions.csv",
                   "write 30 by hand — see the README's stage table; "
                   "use python -m src.find_reviews to locate ids")
    df = pd.read_csv(path)

    expect(list(df.columns) == ["question", "relevant_ids"],
           f"unexpected columns: {list(df.columns)}")
    expect(len(df) >= 30, f"need >= 30 questions, have {len(df)}")
    expect(df.question.is_unique, "duplicate questions")

    unanswerable = df.relevant_ids.astype(str).str.upper().str.strip() == "NONE"
    expect(unanswerable.sum() >= 5,
           f"need >= 5 unanswerable questions (relevant_ids = NONE), have {unanswerable.sum()}")

    ids = set(pd.read_parquet(DATA / "reviews.parquet").review_id)
    dangling = []
    for row in df[~unanswerable].itertuples():
        for token in str(row.relevant_ids).split(";"):
            if token.strip() and int(token) not in ids:
                dangling.append((row.question[:40], token.strip()))
    expect(not dangling, f"relevant_ids not in reviews.parquet: {dangling[:5]}")

    print(f"    {len(df)} questions | {unanswerable.sum()} unanswerable | "
          f"{len(df) - unanswerable.sum()} answerable")


def check_aspects() -> None:
    df = pd.read_parquet(require(DATA / "aspects.parquet", "run: python -m src.aspects"))
    reviews = pd.read_parquet(DATA / "reviews.parquet")

    needed = {"review_id", "date", "rating", "sentence", "aspect", "sentiment"}
    expect(needed.issubset(df.columns), f"missing columns: {needed - set(df.columns)}")
    expect(df.sentiment.isin(["positive", "negative", "neutral"]).all(),
           f"unexpected sentiment labels: {sorted(df.sentiment.unique())}")

    from src.aspects import ASPECTS
    expect(set(df.aspect) <= set(ASPECTS),
           f"aspects outside the configured list: {set(df.aspect) - set(ASPECTS)}")
    expect(df.review_id.isin(reviews.review_id).all(), "aspect rows for unknown reviews")

    coverage = df.review_id.nunique() / len(reviews)
    expect(coverage > 0.05, f"coverage is {coverage:.1%} — threshold likely too high")

    print(f"    {len(df):,} mentions | coverage {coverage:.1%} of reviews")
    print(df.groupby(["aspect", "sentiment"]).size().unstack(fill_value=0).to_string())


def check_problems() -> None:
    df = pd.read_csv(require(DATA / "problems.csv", "run: python -m src.problems"))

    needed = {"aspect", "reviews", "frequency", "severity", "growth", "score"}
    expect(needed.issubset(df.columns), f"missing columns: {needed - set(df.columns)}")
    expect(df.score.is_monotonic_decreasing, "problems.csv must be sorted by score desc")
    expect(df.severity.between(0, 1).all(), "severity must be in 0-1")
    expect(df.growth.ge(0).all(), "growth is clamped at 0 by definition")

    recomputed = df.frequency * df.severity * (1 + df.growth)
    drift = (recomputed - df.score).abs().max()
    expect(drift < 1e-4, f"score does not match frequency*severity*(1+growth) (drift {drift})")

    print(f"    {len(df)} ranked aspects | top: {df.iloc[0].aspect} "
          f"({df.iloc[0].score:.5f})")


def check_predictions() -> None:
    paths = sorted(DATA.glob("preds_*.parquet"))
    if not paths:
        raise FileNotFoundError(
            "data/preds_*.parquet (run: python -m src.sentiment)")

    from sklearn.metrics import f1_score

    from src.sentiment import splits

    _, test = splits()
    valid = set(test.review_id)
    for path in paths:
        df = pd.read_parquet(path)
        expect(list(df.columns) == ["review_id", "label", "pred"],
               f"{path.name}: unexpected columns {list(df.columns)}")
        expect(set(df.review_id) <= valid,
               f"{path.name}: contains rows outside the test split (leakage?)")
        expect(set(df.pred.unique()) <= {0, 1}, f"{path.name}: pred must be 0/1")
        print(f"    {path.stem[6:]:<12} n={len(df):<6} "
              f"macro F1={f1_score(df.label, df.pred, average='macro'):.4f}")


CHECKS = [
    ("reviews", check_reviews),
    ("questions", check_questions),
    ("predictions", check_predictions),
    ("aspects", check_aspects),
    ("problems", check_problems),
]


def main() -> None:
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    print("ReviewLens data checks\n")

    for name, func in CHECKS:
        if only and name not in only:
            continue
        try:
            func()
            print(f"  [ok]   {name}")
        except AssertionError as error:
            print(f"  [FAIL] {name}: {error}")
            FAILURES.append(name)
        except FileNotFoundError as error:
            print(f"  [skip] {name}: {error}")
            SKIPPED.append(name)
        print()

    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        sys.exit(1)
    print("all checks passed" + (f" ({len(SKIPPED)} skipped)" if SKIPPED else ""))


if __name__ == "__main__":
    main()
