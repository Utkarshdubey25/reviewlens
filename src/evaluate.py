"""Stage 10: compute every metric from the artifacts earlier stages produced.

    .venv/Scripts/python.exe -m src.evaluate
    USE_RERANK=1 .venv/Scripts/python.exe -m src.evaluate    # reranker ablation

Writes data/results.csv, which is what the README results table is copied from.
Metrics whose inputs do not exist yet are reported as unavailable, never guessed.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from src.retrieval import search

DATA = "data"
K = 8


def retrieval_metrics(k: int = K) -> dict:
    """Precision@k and recall@k against data/questions.csv."""
    path = f"{DATA}/questions.csv"
    if not os.path.exists(path):
        return {"status": "no questions.csv"}
    qs = pd.read_csv(path)

    answerable = qs[qs.relevant_ids.astype(str).str.upper().str.strip() != "NONE"]
    rows = []
    for q in answerable.itertuples():
        relevant = {int(i) for i in str(q.relevant_ids).split(";") if i.strip()}
        hits = [h["review_id"] for h in search(q.question, k=k)]
        found = sum(1 for h in hits if h in relevant)
        rows.append({"question": q.question, "hits": found,
                     "precision": found / k,
                     "recall": found / len(relevant) if relevant else 0.0})
    if not rows:
        return {"status": "no answerable questions"}

    df = pd.DataFrame(rows)
    return {"questions": len(df),
            f"precision@{k}": round(df.precision.mean(), 4),
            f"recall@{k}": round(df.recall.mean(), 4),
            "questions_with_zero_hits": int((df.hits == 0).sum())}


def abstention_metrics() -> dict:
    """Unanswerable questions should retrieve weakly. This is the guardrail check."""
    path = f"{DATA}/questions.csv"
    if not os.path.exists(path):
        return {"status": "no questions.csv"}
    qs = pd.read_csv(path)
    unanswerable = qs[qs.relevant_ids.astype(str).str.upper().str.strip() == "NONE"]
    if unanswerable.empty:
        return {"unanswerable_questions": 0}

    # A retriever always returns SOMETHING. What matters is whether the top hit
    # is clearly weaker than for a real question.
    top_scores = []
    from src.retrieval import index
    import torch
    df, embedder, vectors, _ = index()
    for q in unanswerable.itertuples():
        from src.retrieval import QUERY_PREFIX
        qv = embedder.encode(QUERY_PREFIX + q.question, normalize_embeddings=True)
        top_scores.append(float((vectors @ qv).max()))

    answerable = qs[qs.relevant_ids.astype(str).str.upper().str.strip() != "NONE"]
    real_scores = []
    for q in answerable.head(len(unanswerable)).itertuples():
        from src.retrieval import QUERY_PREFIX
        qv = embedder.encode(QUERY_PREFIX + q.question, normalize_embeddings=True)
        real_scores.append(float((vectors @ qv).max()))

    return {"unanswerable_questions": len(unanswerable),
            "mean_top_cosine_unanswerable": round(float(np.mean(top_scores)), 4),
            "mean_top_cosine_answerable": round(float(np.mean(real_scores)), 4),
            "separation": round(float(np.mean(real_scores) - np.mean(top_scores)), 4)}


def sentiment_metrics() -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(f"{DATA}/preds_*.parquet")):
        name = os.path.basename(path)[len("preds_"):-len(".parquet")]
        df = pd.read_parquet(path)
        from sklearn.metrics import f1_score
        rows.append({"model": name, "n": len(df),
                     "macro_f1": round(f1_score(df.label, df.pred,
                                                average="macro"), 4),
                     "accuracy": round(float((df.label == df.pred).mean()), 4)})
    return pd.DataFrame(rows)


def sentiment_comparison() -> pd.DataFrame:
    """Macro F1 restricted to rows that EVERY model predicted — the fair table.

    TF-IDF and DistilBERT score the whole test split; the LLM only labelled 500
    rows. Scoring each on its own rows compares three different questions and
    flatters whichever model saw the easiest subset. Intersecting review_ids
    removes that. Report this table, and say that you intersected.
    """
    paths = sorted(glob.glob(f"{DATA}/preds_*.parquet"))
    if not paths:
        return pd.DataFrame()

    frames = {}
    for path in paths:
        name = os.path.basename(path)[len("preds_"):-len(".parquet")]
        frames[name] = pd.read_parquet(path).set_index("review_id")

    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    if not common:
        return pd.DataFrame()

    from sklearn.metrics import f1_score
    rows = []
    for name, frame in frames.items():
        sub = frame.loc[common]
        per_class = f1_score(sub.label, sub.pred, average=None, labels=[0, 1],
                             zero_division=0)
        rows.append({"model": name, "n": len(sub),
                     "macro_f1": round(f1_score(sub.label, sub.pred,
                                                average="macro"), 4),
                     "negative_f1": round(per_class[0], 4),
                     "positive_f1": round(per_class[1], 4),
                     "accuracy": round(float((sub.label == sub.pred).mean()), 4)})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False)


def verification_metrics() -> dict:
    path = f"{DATA}/claims_labelled.csv"
    if not os.path.exists(path):
        return {"status": "no claims_labelled.csv (needs hand labelling)"}
    from src.verify import verify

    df = pd.read_csv(path)
    agree = 0
    for row in df.itertuples():
        ids = [int(i) for i in str(row.review_ids).split(";") if i.strip()]
        agree += int(verify(row.claim, ids)["verdict"]
                     == str(row.human_verdict).strip().lower())
    return {"claims": len(df), "agreement_with_human": round(agree / len(df), 4)}


def aspect_metrics() -> dict:
    path = f"{DATA}/dev_labels.csv"
    if not os.path.exists(path):
        return {"status": "no dev_labels.csv (needs hand labelling)"}
    labels = pd.read_csv(path)
    preds = pd.read_parquet(f"{DATA}/aspects.parquet")
    merged = labels.merge(preds[["review_id", "sentence", "aspect", "sentiment"]]
                          .drop_duplicates(["review_id", "sentence"]),
                          on=["review_id", "sentence"], how="left")
    matched = merged.dropna(subset=["aspect"])
    if matched.empty:
        return {"status": "no overlap between labels and aspects"}
    return {"labelled_rows": len(labels),
            "matched_rows": len(matched),
            "aspect_accuracy": round(float((matched.aspect == matched.aspect_label)
                                           .mean()), 4)}


def main() -> None:
    """Optionally run one section: python -m src.evaluate sentiment

    Sections matter because the retrieval ones load embedding models onto the
    GPU — running everything while a training job is in flight will contend for
    VRAM and can OOM.
    """
    import sys

    sections = sys.argv[1:] or ["retrieval", "abstention", "sentiment",
                                "aspects", "verification"]
    print(f"reranker: {'ON' if os.getenv('USE_RERANK') == '1' else 'off'} | "
          f"sections: {', '.join(sections)}\n")

    if "retrieval" in sections:
        print("RETRIEVAL")
        for key, value in retrieval_metrics().items():
            print(f"  {key}: {value}")
        print()

    if "abstention" in sections:
        print("ABSTENTION")
        for key, value in abstention_metrics().items():
            print(f"  {key}: {value}")
        print()

    if "sentiment" in sections:
        print("SENTIMENT — every model on the whole test split it predicted")
        full = sentiment_metrics()
        print(full.to_string(index=False) if not full.empty
              else "  no predictions yet")
        print("\nSENTIMENT — fair comparison, intersected rows only")
        fair = sentiment_comparison()
        if fair.empty:
            print("  need at least one prediction file")
        else:
            print(fair.to_string(index=False))
            fair.to_csv(f"{DATA}/results_sentiment.csv", index=False)
            print(f"  wrote {DATA}/results_sentiment.csv")
        print()

    if "aspects" in sections:
        print("ASPECTS")
        for key, value in aspect_metrics().items():
            print(f"  {key}: {value}")
        print()

    if "verification" in sections:
        print("VERIFICATION")
        for key, value in verification_metrics().items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
