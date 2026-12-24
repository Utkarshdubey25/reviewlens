---
description: Verify the pipeline's data invariants and report what is broken
argument-hint: "[reviews|questions|predictions|aspects|problems]"
---

Run the data invariant checks:

```bash
.venv/Scripts/python.exe -m src.checks $ARGUMENTS
```

Then:

1. If every check passes, say so in one line and stop. Do not narrate the output.
2. If a check fails, report the failing invariant and the **root cause** — not just
   the assertion text. Read the producing script before proposing a fix, and name
   the file and line you would change.
3. If something was skipped because its artifact does not exist yet, that is
   expected for stages you have not reached. Say which stage produces it.

Never "fix" a failing check by weakening the check. The check encodes a real
invariant (sorted dates, stable ids, no leakage into the test split). If the
invariant itself is wrong, say why and get agreement before changing it.
