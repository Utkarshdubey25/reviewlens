# ReviewLens

**Customer intelligence that shows how much each conclusion can be trusted.**

ReviewLens reads customer reviews for one product category, learns which aspects
people complain about, watches those complaints over time, and answers business
questions with evidence you can check. Its selling point is not that it summarises —
commercial tools do that better. It is that every generated claim is verified
against the reviews it cites, disagreeing reviews are surfaced rather than hidden,
problems are ranked by a published formula, and the system says *"not enough
evidence"* instead of guessing.

> **Status: stage 1 of 6 — data preparation.** This README is the skeleton; the
> results table below fills in as each stage is measured. Cells marked `—` have not
> been measured yet. Nothing here is estimated.

---

## How it works

```
reviews ──► aspect sentiment ──┬──► monthly shares ──► spikes + priority ──┐
                               └──► rating drivers                          │
                                                                           ▼
question ───────────────────────────────────────────────────► agent (tools) ──► claims
                        hybrid index (BM25 + bge-small) ──────┘                    │
                                                                                   ▼
                                                             NLI verify ──► supported /
                                                                            contested /
                                                                            not enough evidence
```

| Stage | What it does | Artifact |
| --- | --- | --- |
| 1 | Clean, filter and sample Amazon Reviews 2023 (Musical Instruments) | `data/reviews.parquet` |
| 2 | Write 30 test questions *before* building the retriever | `data/questions.csv` |
| 3 | Compare TF-IDF, fine-tuned DistilBERT and an LLM on a time-based split | `data/preds_*.parquet` |
| 4 | Sentence-level aspect extraction and polarity | `data/aspects.parquet` |
| 5 | Spike detection, priority ranking, rating drivers, topic discovery | `data/problems.csv` |
| 6 | Hybrid retrieval (BM25 + dense, RRF) with an optional reranker | in-memory index |
| 7 | NLI claim verification with counter-evidence and abstention | verdict dicts |
| 8 | Tool-calling agent over reviews *and* computed statistics | answers |
| 9 | Streamlit dashboard | — |
| 10 | Labelled sets, ablations, planted tests, error analysis | `data/results.csv` |

Full build plan, including the reasoning behind each choice: [`ROADMAP.md`](ROADMAP.md).

## Results

Every cell traces to a file in `data/`. `—` means **not yet measured**; it does not
mean "expected to be good".

### Sentiment (time-based split, macro F1)

| Model | Macro F1 | Accuracy | Seconds / row |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | — | — | — |
| DistilBERT (fine-tuned) | — | — | — |
| LLM (500-row sample) | — | — | — |

### Aspects

| Configuration | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Similarity threshold 0.45 | — | — | — |
| Similarity threshold (tuned on dev) | — | — | — |
| SemEval-2014 restaurant (external) | — | — | — |

### Retrieval (30 questions)

| Configuration | Precision@8 | Recall@8 |
| --- | --- | --- |
| BM25 only | — | — |
| Dense only (bge-small) | — | — |
| Hybrid (RRF) | — | — |
| Hybrid + cross-encoder reranker | — | — |
| Abstention on unanswerable questions | false-answer rate: — | |

### Problem discovery

| Test | Result |
| --- | --- |
| Planted burst, 25 reviews, varied wording | detected: — |
| Minimum detectable burst size | — |
| False alerts on unchanged data | — per month |

### Verification

| Measure | Value |
| --- | --- |
| Agreement with 100 hand-labelled claims | — |
| Claims marked "not enough evidence" | — |
| Counter-evidence found on contested claims | — |

### Human evaluation

| Measure | Value |
| --- | --- |
| Insight correctness (1–5, n raters) | — |
| Insight usefulness (1–5) | — |

## What makes this different

| Commercial review-analytics tools | ReviewLens |
| --- | --- |
| Summary, confident tone | Per-claim verdict with a support count |
| Shows representative quotes | Shows supporting **and contradicting** reviews |
| Ranks by volume | Ranks by frequency × severity × growth |
| Always answers | Abstains below an evidence threshold |
| Accuracy claimed in marketing | Accuracy measured on its own labelled set |

## Running it

```bash
python -m venv .venv
source .venv/Scripts/activate        # Git Bash on Windows
pip install -r requirements-core.txt # stages 1-2; see requirements.txt for the rest

export HF_TOKEN=hf_...               # optional: faster, less rate-limited downloads

python -m src.prepare                # download, clean, sample
python -m src.explore                # charts + 40 reviews to read by hand
python -m src.checks                 # verify data invariants
```

Dataset: [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023),
Musical Instruments — the 50 most-reviewed products, 2019–2022, 20,000 reviews.
The raw file is a few hundred MB and is cached by `huggingface_hub` outside the
repo, so re-running `prepare` is fast.

The agent (stage 8) needs an LLM that supports tool calling. Copy `.env.example`
to `.env` and fill it in — Groq, Google AI Studio and Ollama all work.

## Where it fails

To be filled in honestly as each stage is evaluated. Known limitations from the
design: star ratings are noisy proxy labels; reviewers are self-selected, so
complaint shares are shares *of reviewers*, not of customers; spike detection is
validated only on planted data; the NLI verifier has its own error rate; the
generated summary is not verified (only the claims are); and rating drivers show
correlation, not causation.

## Next

Stage 1: generate `data/reviews.parquet` and the EDA charts, then read 100 reviews
by hand — the aspect list and the spike explanations come from that reading.
