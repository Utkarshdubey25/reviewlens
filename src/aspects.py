"""Stage 4: sentence-level aspect extraction and polarity.

    .venv/Scripts/python.exe -m src.aspects            # full corpus
    .venv/Scripts/python.exe -m src.aspects --limit 500 # quick test run

Writes data/aspects.parquet: one row per (sentence, aspect) match, with polarity.

Two steps, and it is worth keeping them separate in your head:

  1. WHICH aspect is this sentence about? Match the sentence against a written
     DESCRIPTION of each aspect by embedding similarity. Matching descriptions
     rather than bare keywords buys recall: "it died after a week" contains no
     keyword but is close to "broke, stopped working, build quality".
  2. WHAT polarity is it? An ABSA model reads (sentence, aspect) together.

The aspect list below is a starting point. It must be revised after you have read
100 reviews — the aspects have to come from what customers actually write about,
not from what you assume they write about.
"""

from __future__ import annotations

import argparse
import re
import time

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Descriptions must be POLARITY-NEUTRAL. Writing them with one-sided words
# ("broke", "fell apart") biases that aspect toward negative, because the
# description's embedding then sits nearest negative sentences — and that bias
# propagates into the priority score and spike detection downstream. Describe
# what the aspect is ABOUT, not how people feel about it.
ASPECTS = {
    "sound":       "sound quality, tone, audio output, microphone pickup, noise level",
    "durability":  "build quality, how long it lasts, reliability, materials, wear over time",
    "price":       "price, value for money, cost, what you get for the money",
    "delivery":    "shipping, delivery time, packaging, condition on arrival",
    "ease of use": "setup, instructions, how easy it is to use, configuration, learning curve",
}
THRESHOLD = 0.55          # tune on data/dev_labels.csv
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
ABSA_MODEL = "yangheng/deberta-v3-base-absa-v1.1"
ABSA_BATCH = 16           # small: the ABSA model is ~180M params, 4 GB VRAM

SPLIT = re.compile(r"(?<=[.!?])\s+|<br\s*/?>|\n+")

_embedder: SentenceTransformer | None = None
_absa = None


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL, device=device())
    return _embedder


def absa():
    global _absa
    if _absa is None:
        _absa = pipeline("text-classification", model=ABSA_MODEL, device=device())
    return _absa


def sentences_of(reviews: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in reviews.itertuples():
        for sentence in SPLIT.split(str(r.text)):
            sentence = sentence.strip()
            if len(sentence.split()) >= 4:          # shorter carries no aspect
                rows.append({"review_id": r.review_id, "date": r.date,
                             "rating": r.rating, "sentence": sentence})
    return pd.DataFrame(rows)


def match_aspects(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    names = list(ASPECTS)
    sentence_vecs = embedder().encode(df.sentence.tolist(),
                                      normalize_embeddings=True, batch_size=64,
                                      show_progress_bar=True)
    aspect_vecs = embedder().encode(list(ASPECTS.values()),
                                    normalize_embeddings=True)
    sims = sentence_vecs @ aspect_vecs.T

    df = df.assign(aspect=[names[i] for i in sims.argmax(1)],
                   match=sims.max(1))
    return df[df.match >= threshold].reset_index(drop=True)


def analyse(reviews: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    df = match_aspects(sentences_of(reviews), threshold)
    if df.empty:
        return df
    pairs = [{"text": s, "text_pair": a} for s, a in zip(df.sentence, df.aspect)]
    df["sentiment"] = [o["label"].lower() for o in
                       absa()(pairs, batch_size=ABSA_BATCH, truncation=True)]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N reviews (quick test run)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    reviews = pd.read_parquet("data/reviews.parquet")
    if args.limit:
        reviews = reviews.head(args.limit)
    print(f"{len(reviews):,} reviews | device {device()} | "
          f"threshold {args.threshold}\n")

    started = time.time()
    all_sentences = sentences_of(reviews)
    print(f"{len(all_sentences):,} sentences of >= 4 words")

    matched = match_aspects(all_sentences, args.threshold)
    coverage = matched.review_id.nunique() / len(reviews)
    print(f"{len(matched):,} matched ({len(matched) / len(all_sentences):.1%} of "
          f"sentences, {coverage:.1%} of reviews) in {time.time() - started:.0f}s")

    if matched.empty:
        raise SystemExit("Nothing matched — lower the threshold and retry.")

    pairs = [{"text": s, "text_pair": a}
             for s, a in zip(matched.sentence, matched.aspect)]
    matched["sentiment"] = [o["label"].lower() for o in
                            absa()(pairs, batch_size=ABSA_BATCH, truncation=True)]

    matched.to_parquet("data/aspects.parquet", index=False)
    print(f"\nwrote data/aspects.parquet — {len(matched):,} rows in "
          f"{time.time() - started:.0f}s\n")
    print(matched.groupby(["aspect", "sentiment"]).size()
          .unstack(fill_value=0).to_string())
    print("\ncoverage by aspect (share of reviews mentioning it):")
    print((matched.groupby("aspect").review_id.nunique() / len(reviews))
          .sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
