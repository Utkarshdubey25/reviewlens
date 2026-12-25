"""Stage 3a: TF-IDF + logistic regression sentiment baseline.

    .venv/Scripts/python.exe -m src.sentiment

Writes data/preds_tfidf.parquet with columns review_id, label, pred.

Labels come from star ratings: rating > 3 is positive, rating < 3 is negative,
rating == 3 is dropped as genuinely ambiguous. Star ratings are a NOISY proxy for
sentiment, not sentiment itself — a 2-star review can praise the product at
length and dock stars for a late delivery. Say that out loud when you report
these numbers.

The split is by TIME, not at random. Train on the older 80%, test on the newest
20%, which is the real deployment situation: score reviews written after the
model was trained. A random split leaks future vocabulary across the boundary
and inflates the score.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import make_pipeline

TRAIN_FRACTION = 0.8


@lru_cache(maxsize=1)
def splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split. Cached — importing this is cheap."""
    df = pd.read_parquet("data/reviews.parquet")
    df = df[df.rating != 3].copy()
    df["label"] = (df.rating > 3).astype(int)          # 1 = positive
    df = df.sort_values("date").reset_index(drop=True)
    cut = int(len(df) * TRAIN_FRACTION)
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


def save_predictions(name: str, test: pd.DataFrame, pred) -> None:
    path = f"data/preds_{name}.parquet"
    pd.DataFrame({"review_id": test.review_id, "label": test.label,
                  "pred": pred}).to_parquet(path, index=False)
    print(f"wrote {path}")


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"))


def main() -> None:
    train, test = splits()
    print(f"train {len(train):,} ({train.date.min():%Y-%m} to {train.date.max():%Y-%m})")
    print(f"test  {len(test):,} ({test.date.min():%Y-%m} to {test.date.max():%Y-%m})\n")

    model = build_model()
    model.fit(train.text, train.label)
    pred = model.predict(test.text)

    print(classification_report(test.label, pred, digits=3,
                                target_names=["negative", "positive"]))
    print(f"macro F1: {f1_score(test.label, pred, average='macro'):.4f}")

    majority = max(test.label.mean(), 1 - test.label.mean())
    print(f"\ncontext: predicting the majority class every time scores "
          f"{majority:.3f} accuracy and 0.500 macro F1")

    save_predictions("tfidf", test, pred)


if __name__ == "__main__":
    main()
