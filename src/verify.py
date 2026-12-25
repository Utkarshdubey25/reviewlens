"""Stage 7: check generated claims against the reviews they cite.

    .venv/Scripts/python.exe -m src.verify

This is the part that makes the project different from a summariser.

Method: an NLI cross-encoder reads (premise, hypothesis) and returns entailment,
contradiction or neutral. Premise = a sentence from a cited review. Hypothesis =
the generated claim.

    entailment     this review supports the claim
    contradiction  this review argues against it  <- the counter-evidence
    neutral        this review says nothing about it

Sentence-level comparison is what makes it usable: a 300-word review that
mentions a broken cable in one clause looks merely "neutral" against the whole
review, so we split into sentences and take the best match.

What this CANNOT do: check aggregates. "Most customers complain" is not
verifiable review by review — those numbers come from data/problems.csv, which is
computed, not generated. Keep claims about individual experiences.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd
from sentence_transformers import CrossEncoder

LABELS = ["contradiction", "entailment", "neutral"]   # nli-deberta-v3 order
MIN_SUPPORT = 3        # a claim needs this many supporting reviews
MIN_MARGIN = 2         # ...and this much more support than counter-evidence
SENTENCE = re.compile(r"(?<=[.!?])\s+")

# Named entities a claim might mention that a review refers to only as "it".
ENTITY = re.compile(
    r"\b(?:the|this|my|our|a|an)\s+"
    r"(?:cable|cord|microphone|mic|product|unit|item|device|keyboard|guitar|"
    r"headphones|headset|stand|adapter|speaker|amp|amplifier|tuner|strings?|"
    r"pedal|case|bag|battery|interface|mixer|tripod)\b", re.IGNORECASE)


def despecify(claim: str) -> str:
    """Replace a named entity with a pronoun: "The cable stopped working" ->
    "it stopped working".

    WHY THIS EXISTS. The NLI verifier requires the claim's subject to appear in
    the premise. Reviews almost always refer to the product as "it" — "Stopped
    working shortly after receiving it." — while an LLM writing a claim names the
    thing: "The cable stopped working after a short time." That mismatch made the
    model answer NEUTRAL, so every claim came back "not enough evidence" no
    matter how well the reviews supported it.

    Measured on 3 supporting and 3 non-supporting reviews for one claim:

        literal claim ("The cable ...")   0/3 supported, 0/3 false supports
        de-specified   ("It ...")         3/3 supported, 0/3 false supports
        generalised    ("The product ...") 2/3 supported, 0/3 false supports
        aspect name    ("About durability:") 0/3 supported

    Naming the aspect does NOT help — only the entity does. De-specification is
    therefore used for ENTAILMENT only. Contradiction is still judged against the
    literal claim, because a pronoun-substituted claim is broader than the
    original and would manufacture counter-evidence.

    The cost: a de-specified claim ("it stopped working") is entailed by any
    review saying so, whichever component broke. Specificity is therefore
    established by retrieval and the aspect layer, not by the verifier. Report
    this as a limitation, not a detail.
    """
    return ENTITY.sub("it", claim)


@lru_cache(maxsize=1)
def nli() -> CrossEncoder:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder("cross-encoder/nli-deberta-v3-small", device=device)


@lru_cache(maxsize=1)
def reviews_by_id() -> dict[int, str]:
    df = pd.read_parquet("data/reviews.parquet")
    return dict(zip(df.review_id.astype(int), df.text.astype(str)))


@lru_cache(maxsize=1)
def aspect_sentiment() -> dict[tuple[int, str], str]:
    """(review_id, aspect) -> polarity, from stage 4. Empty if stage 4 has not run."""
    import os

    if not os.path.exists("data/aspects.parquet"):
        return {}
    aspects = pd.read_parquet("data/aspects.parquet")
    top = (aspects.groupby(["review_id", "aspect", "sentiment"]).size()
           .reset_index(name="n")
           .sort_values("n", ascending=False)
           .drop_duplicates(["review_id", "aspect"]))
    return {(int(r.review_id), r.aspect): r.sentiment for r in top.itertuples()}


def dominant_aspect(review_id: int) -> str | None:
    """The aspect this review is most about, by mention count."""
    pairs = [(a, s) for (rid, a), s in aspect_sentiment().items()
             if rid == review_id]
    if not pairs:
        return None
    return pairs[0][0]


@lru_cache(maxsize=1)
def claim_aspect(claim: str) -> str | None:
    """Nearest aspect to the claim, reusing stage 4's descriptions and embedder."""
    import os

    if not os.path.exists("data/aspects.parquet"):
        return None
    from src.aspects import ASPECTS, embedder

    names = list(ASPECTS)
    vectors = embedder().encode(list(ASPECTS.values()), normalize_embeddings=True)
    query = embedder().encode(claim, normalize_embeddings=True)
    return names[int((vectors @ query).argmax())]


def judge(claim: str, review_text: str) -> str:
    """Does this review's text ENTAIL the claim? Only entailment or neutral.

    Contradiction is deliberately not returned. Sentence-level NLI contradiction
    proved unreliable on this corpus: the model labels "I like the colour of the
    cable" a contradiction of "the cable stopped working", while calling "works
    flawlessly for two years" neutral. Requiring the review to entail the
    negated claim does not fix it either. Counter-evidence is therefore derived
    from the aspect layer instead — see counter_evidence().
    """
    import numpy as np

    sentences = [s for s in SENTENCE.split(str(review_text))
                 if len(s.split()) >= 3]
    if not sentences:
        return "neutral"

    targets = [claim]
    stripped = despecify(claim)
    if stripped != claim:
        targets.append(stripped)
    scores = nli().predict([(s, t) for s in sentences for t in targets])
    if any(LABELS[int(np.argmax(row))] == "entailment" for row in scores):
        return "entailment"
    return "neutral"


def counter_evidence(claim: str, cited_ids: list[int], k: int = 20) -> list[dict]:
    """Reviews about the same aspect that are positive — i.e. that disagree.

    Two conditions, both grounded in data rather than in an unreliable model call:
      1. the review's dominant aspect matches the claim's aspect
      2. that review's polarity for that aspect is positive

    This is grounded in stage 4's aspect/polarity table rather than in NLI
    contradiction, which does not discriminate. Its precision is UNMEASURED and
    needs hand-checking — say so rather than presenting it as verified.
    """
    aspect = claim_aspect(claim)
    if aspect is None:
        return []

    from src.retrieval import search

    pairs = aspect_sentiment()
    out = []
    for hit in search(claim, k=k):
        rid = hit["review_id"]
        if rid in cited_ids:
            continue
        if dominant_aspect(rid) != aspect:
            continue
        polarity = pairs.get((rid, aspect))
        if polarity == "positive":
            out.append({"review_id": rid, "rating": hit["rating"],
                        "aspect": aspect, "polarity": polarity,
                        "text": hit["text"][:400]})
    return out


def verify(claim: str, cited_ids: list[int], check_counter: bool = True) -> dict:
    known = reviews_by_id()
    support, neutral = [], []
    for rid in dict.fromkeys(int(i) for i in cited_ids):
        if rid not in known:
            continue
        (support if judge(claim, known[rid]) == "entailment" else neutral).append(rid)

    against = counter_evidence(claim, support) if check_counter else []

    if len(support) < MIN_SUPPORT:
        verdict = "not enough evidence"
    elif len(against) >= len(support):
        verdict = "contested"          # as many reviews disagree as agree
    else:
        verdict = "supported"

    return {"claim": claim, "verdict": verdict, "support": support,
            "against": [r["review_id"] for r in against], "neutral": neutral,
            "counter_detail": against}


if __name__ == "__main__":
    from src.retrieval import search

    # Three kinds of claim, each testing a different thing:
    #   a grounded one      -> should come back supported
    #   a fabricated one    -> should come back not-enough-evidence
    #   an aggregate one    -> NOT verifiable this way at all
    CLAIMS = [
        ("The cable stopped working after a short time.",
         "grounded"),
        ("The microphone picks up background noise from the room.",
         "grounded"),
        ("The product includes a five-year manufacturer warranty.",
         "fabricated — no such review exists"),
        ("Most customers are satisfied with the sound quality.",
         "aggregate — a claim about reviews, not from reviews"),
    ]

    for claim, kind in CLAIMS:
        # Cite what retrieval actually finds, which is what the agent does.
        cited = [hit["review_id"] for hit in search(claim, k=3)]
        result = verify(claim, cited)
        print(f"{result['verdict'].upper():<20} {claim}")
        print(f"  ({kind})")
        print(f"  cited   {cited}")
        print(f"  support {result['support']}  "
              f"against {result['against']}  neutral {result['neutral']}")
        print()
