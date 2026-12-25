---
description: Report which roadmap stage we are on, from artifacts on disk
---

Work out where this project actually is by looking at what exists, not by asking.

Inspect, in this order:

```
data/reviews.parquet      stage 1  data prepared
data/eda/*.png            stage 1  EDA done
data/questions.csv        stage 2  test set written
data/preds_*.parquet      stage 3  sentiment compared
data/dev_labels.csv       stage 3  hand-labelled dev rows
data/aspects.parquet      stage 4  aspects extracted
data/problems.csv         stage 5  problems ranked
data/monthly.csv          stage 5  monthly shares
data/topics.csv           stage 5  BERTopic run
data/claims_labelled.csv  stage 10 verification hand-checked
data/results.csv          stage 10 metrics computed
app.py                    stage 9  dashboard
README.md results table   stage 12 filled in
```

Then read the stage table in `README.md` for that stage's **Done when** line —
or `ROADMAP.md` if it is present locally (it is gitignored, so a fresh clone
will not have it).

Report, compactly:

- **Done:** the stages whose artifacts exist, one line each.
- **Current:** the earliest stage whose artifact is missing.
- **Next:** the concrete first action for that stage — the exact command, or the
  exact thing the user must do by hand (writing 30 questions, reading 100 reviews,
  correcting 300 labels). Say plainly when the next action is human work, because
  those are the steps that actually take the calendar time.
- **Blocked:** anything missing that a later stage depends on.

Do not run anything. Do not start the next stage. This command reports position.
