"""External check: how does the ABSA model behave on SemEval-2014 Task 4?

    .venv/Scripts/python.exe -m src.semeval_check

Downloads the official XML (not the repository's loading script — that would mean
executing third-party code, so the XML is parsed here directly), runs the aspect
polarity model over the labelled (sentence, aspect term) pairs, and scores it.

READ THIS BEFORE QUOTING THE NUMBER.

`yangheng/deberta-v3-base-absa-v1.1` was TRAINED on SemEval-2014 restaurant and
laptop data. Scoring it on the official test split of the same benchmark is
therefore not an independent generalisation test — the model has seen this
distribution, and likely these sentences. The number is an upper bound.

So what is it for? It answers a narrower, still useful question: **is the aspect
polarity component wired up correctly?** If the model scores poorly on its own home
benchmark, the low aspect precision in this project would suggest an integration
bug rather than a threshold problem. This check rules that out.

It does NOT validate the aspect *taxonomy* — this project uses 5 fixed aspects
(sound, durability, price, delivery, ease of use) while SemEval uses open-ended
terms (food, service, ambience…). Nothing here measures whether the right aspect
was matched, which is what `data/dev_labels.csv` is for and remains unmeasured.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import xml.etree.ElementTree as ET

import pandas as pd

DEST = pathlib.Path("data/external/semeval")
REPO = "alexcadillon/SemEval2014Task4"
FILES = {
    "restaurants_train.xml": "SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/Restaurants_Train_v2.xml",
    "restaurants_test.xml": "ABSA_Gold_TestData/Restaurants_Test_Gold.xml",
    "laptops_test.xml": "ABSA_Gold_TestData/Laptops_Test_Gold.xml",
}
KEEP = {"positive", "negative"}          # drop neutral and conflict


def download() -> None:
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    DEST.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        target = DEST / local
        if target.exists():
            print(f"  cached   {local}")
            continue
        path = hf_hub_download(REPO, remote, repo_type="dataset")
        target.write_bytes(pathlib.Path(path).read_bytes())
        print(f"  fetched  {local}")


def parse(local: str) -> pd.DataFrame:
    """Official SemEval XML -> one row per (sentence, aspect term, polarity)."""
    root = ET.parse(DEST / local).getroot()
    rows = []
    for sentence in root.iter("sentence"):
        text = sentence.findtext("text") or ""
        for term in sentence.iter("aspectTerm"):
            polarity = (term.get("polarity") or "").lower()
            if polarity in KEEP:
                rows.append({"sentence": text, "aspect": term.get("term"),
                             "polarity": polarity})
    return pd.DataFrame(rows)


LABELS = ["negative", "positive"]


def score(df: pd.DataFrame) -> dict:
    """Macro F1 over the TWO labelled classes.

    The true labels are only positive/negative (neutral and conflict are dropped
    above), but the model may still PREDICT neutral. Passing the label list
    explicitly keeps that third class out of the report — otherwise sklearn scores
    a class with zero support as F1 0.0 and drags macro F1 from ~0.89 down to
    ~0.60, which is a number about the report, not about the model. Neutral
    predictions are counted as errors, which is correct: they are wrong here.
    """
    import torch
    from transformers import pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    absa = pipeline("text-classification",
                    model="yangheng/deberta-v3-base-absa-v1.1", device=device)
    pairs = [{"text": r.sentence, "text_pair": r.aspect} for r in df.itertuples()]
    preds = [o["label"].lower() for o in absa(pairs, batch_size=16, truncation=True)]
    df = df.assign(pred=preds)

    off_class = int((~df.pred.isin(LABELS)).sum())
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    print(classification_report(df.polarity, df.pred, labels=LABELS, digits=3,
                                zero_division=0))
    if off_class:
        print(f"predicted neutral on {off_class} of {len(df)} pairs "
              f"({off_class / len(df):.1%}) — counted as errors, since the truth "
              f"is never neutral here")
    macro = f1_score(df.polarity, df.pred, average="macro", labels=LABELS,
                     zero_division=0)
    print(f"macro F1 (pos/neg) : {macro:.4f}")
    print(f"accuracy           : {accuracy_score(df.polarity, df.pred):.4f}")
    return {"n": len(df), "macro_f1": round(float(macro), 4),
            "accuracy": round(float(accuracy_score(df.polarity, df.pred)), 4),
            "neutral_predictions": off_class}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    download()
    results = {}
    for name in ("restaurants_test.xml", "laptops_test.xml"):
        df = parse(name)
        if args.limit:
            df = df.head(args.limit)
        if df.empty:
            continue
        print(f"\n=== {name} — {len(df)} labelled pairs "
              f"({df.polarity.value_counts().to_dict()}) ===")
        results[name] = score(df)

    # Write the benchmark name as a real column, not as an unnamed index —
    # an index becomes "Unnamed: 0" on read, which cannot be attribute-accessed.
    out = pd.DataFrame(results).T.rename_axis("benchmark").reset_index()
    out.to_csv("data/semeval_results.csv", index=False)
    print("\n=== summary ===")
    print(out.to_string())
    print("\nwrote data/semeval_results.csv")
    print("\nCAVEAT: this model was trained on SemEval-2014. These are upper "
          "bounds, not a generalisation test. Report it as a sanity check on the "
          "component, never as evidence the project generalises.")


if __name__ == "__main__":
    main()
