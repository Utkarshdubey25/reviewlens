---
description: Audit the README results table against the artifacts on disk
---

Check every measured claim in the README's results table against the files that
should back it. Report discrepancies only — do not rewrite the table yourself
without being asked.

For each row, find the source of truth and confirm the number:

| Table row | Source of truth |
| --- | --- |
| Sentiment (TF-IDF / DistilBERT / LLM) | `data/preds_*.parquet` recomputed, or `data/results.csv` |
| LLM seconds per row | `data/llm_cost.csv` |
| Aspects (precision/recall/F1) | `data/dev_labels.csv` vs `data/aspects.parquet` |
| Retrieval precision@8 (4 configs) | `data/questions.csv` + the rerun with `USE_RERANK=0/1` |
| Abstention | the `NONE` rows of `data/questions.csv` |
| Spikes | output of `src.planted_test` |
| Verification agreement | `data/claims_labelled.csv` |
| Human insight scores | the raw ratings |

Report:

1. **Unbacked** — a number in the README with no artifact behind it. This is the
   serious one. Say exactly which row and what evidence is missing.
2. **Stale** — an artifact has changed since the README was written (compare file
   mtimes), so the number may no longer reproduce.
3. **Placeholder** — an `—` or `TODO` still sitting in the table.
4. **Overclaimed** — a cell stated with more precision or more confidence than the
   measurement supports (e.g. a metric quoted to 4 decimals from 30 questions, or
   a planted-test detection rate written up as a real-world recall figure).

Be direct about category 1 and 4. The credibility of this project rests entirely
on the results table being traceable, and an interviewer will ask.
