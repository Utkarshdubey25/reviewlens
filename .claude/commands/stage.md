---
description: Run a pipeline stage, then verify its output
argument-hint: "[prepare|explore|sentiment|finetune|llm_label|aspects|problems|retrieval|verify|agent|planted_test|evaluate]"
---

Run stage `$ARGUMENTS` and then verify it.

1. **Check the module exists.** If `src/$ARGUMENTS.py` is absent, do not write it
   from scratch — check the README's stage table (or `ROADMAP.md` if present
   locally) for that stage's design and confirm the plan with the user first.

2. **Run it:**
   ```bash
   .venv/Scripts/python.exe -m src.$ARGUMENTS
   ```
   Long stages (aspects, topics, embeddings) can take minutes. Run with a generous
   timeout. Show the tail of the output, not the whole log.

3. **Verify:**
   ```bash
   .venv/Scripts/python.exe -m src.checks
   ```

4. **Report**, in this order and nothing more:
   - what artifact was written and its row count
   - any number the stage printed that belongs in the results table
   - what failed, if anything

Do not declare success on a run whose output you did not read. If the stage printed
zero rows, a `NaN`, or a coverage figure below what the roadmap expects, that is a
failure to report even though the process exited 0.
