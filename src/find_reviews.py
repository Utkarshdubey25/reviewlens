"""Stage 2 helper: find review ids for building data/questions.csv.

Finding the relevant ids by hand is the slow part of writing a test set. This
prints candidates so you can read them and pick the ones that genuinely answer
your question.

    python -m src.find_reviews "cable"
    python -m src.find_reviews "battery" --n 10
    python -m src.find_reviews "sound quality" --ids-only   # paste into questions.csv
    python -m src.find_reviews --unusual                    # low-rating rare-word search

Reminder: judge each candidate by reading it. A review that merely contains the
word is not a review that answers the question, and padding relevant_ids with
loose matches makes your precision@k look worse for no reason.
"""

from __future__ import annotations

import argparse

import pandas as pd

MAX_WIDTH = 240


def show(df: pd.DataFrame, hits: pd.DataFrame) -> None:
    for row in hits.itertuples():
        print(f"\n[{row.review_id}]  {row.rating}★  {row.date:%Y-%m}")
        print(f"  {row.text[:MAX_WIDTH]}"
              f"{'...' if len(row.text) > MAX_WIDTH else ''}")
    print(f"\n{len(hits)} of {len(df):,} reviews matched "
          f"({len(hits) / len(df):.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keywords", nargs="+", help="words to search for")
    parser.add_argument("--n", type=int, default=6, help="how many to show")
    parser.add_argument("--ids-only", action="store_true",
                        help="print ids separated by ';' for pasting into questions.csv")
    parser.add_argument("--max-rating", type=int, default=5)
    parser.add_argument("--unusual", action="store_true",
                        help="sort by rarest match first, to surface rare complaints")
    args = parser.parse_args()

    df = pd.read_parquet("data/reviews.parquet")
    pattern = "|".join(args.keywords)
    hits = df[df.text.str.contains(pattern, case=False, regex=True, na=False)]
    hits = hits[hits.rating <= args.max_rating]

    if hits.empty:
        print(f"No reviews matched {args.keywords}. Try a broader term, or check "
              f"that the vocabulary you expect is actually in this corpus.")
        return

    if args.unusual:
        # Shorter reviews first: a rare complaint is often stated in one sentence.
        hits = hits.assign(words=hits.text.str.split().str.len())
        hits = hits.sort_values("words")
    else:
        hits = hits.sort_values("rating")

    if args.ids_only:
        print(";".join(str(i) for i in hits.head(args.n).review_id))
        return

    show(df, hits.head(args.n))


if __name__ == "__main__":
    main()
