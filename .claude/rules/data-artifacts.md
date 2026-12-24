---
paths:
  - "data/**"
  - "README.md"
---

# Data artifacts and honest numbers

## Artifacts are products of scripts, not hand-edited files

Everything in `data/` is regenerable. If a value in an artifact is wrong, fix the
script that produced it and re-run — never edit the file. Hand-edited artifacts
cannot be reproduced, and reproducibility is the whole point of the results table.

| Artifact | Produced by | Consumed by |
| --- | --- | --- |
| `reviews.parquet` | `src.prepare` | everything |
| `eda/*.png` | `src.explore` | README |
| `preds_*.parquet` | `src.sentiment` / `src.finetune` / `src.llm_label` | `src.evaluate` |
| `questions.csv` | **you, by hand** | `src.evaluate` |
| `dev_labels.csv`, `test_labels.csv` | LLM pre-label + **you correct every row** | threshold tuning, final metrics |
| `aspects.parquet` | `src.aspects` | `src.problems` |
| `problems.csv`, `monthly.csv`, `topics.csv` | `src.problems` | `src.agent`, `app.py` |
| `claims_labelled.csv` | **you, by hand** | `src.evaluate` |
| `results.csv` | `src.evaluate` | README results table |

The three "you, by hand" rows are the project's ground truth. They are the only
files where a human is the source — treat them as read-only once frozen.

## `review_id` is a stable contract

`review_id` is `0..n-1` in date order and must never be reassigned. It is the key
joining `reviews` → `aspects` → predictions → verification support lists. Any
change to the sample size or filters in `prepare.py` renumbers every review and
silently invalidates `questions.csv` and every hand-labelled row.

If you must change sampling, say so and regenerate the labelled sets.

## Numbers in the README must come from files, not from memory

Every cell of the results table traces to a real run. Rules:

- A metric that has not been measured gets `—`, never an estimate.
- Never round up, never quote a baseline you did not run, never quote a
  configuration you did not evaluate.
- If a measured result is worse than expected, report it anyway. In this project
  a measured negative result ("the reranker did not help") is a *finding*.
- An empty cell is honest; a plausible-looking invented one is fraud, and an
  interviewer who asks "how did you get this?" will find out.
