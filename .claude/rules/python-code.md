---
paths:
  - "src/**"
  - "app.py"
  - "mcp_server.py"
---

# Python conventions for ReviewLens

## Running anything

Always call the venv interpreter directly. Activation does not persist between
shells, so a bare `python` picks up the *system* interpreter and fails on imports.

```bash
.venv/Scripts/python.exe -m src.prepare     # correct
python -m src.prepare                       # wrong — system python, no pandas
```

Every module is run as `python -m src.<name>` **from the project root**. That is
why `src/__init__.py` exists; without it, `from src.x import y` breaks.

## Shape of a stage module

Every stage script follows the same skeleton — keep it that way so stages stay
comparable and re-runnable:

```python
"""Stage N: <what it does>.

Run: .venv/Scripts/python.exe -m src.<name>
Writes: data/<artifact>.parquet
"""
CONSTANTS = ...                     # tunables at module level, named, never inline

def <pure_function>(...) -> pd.DataFrame:   # testable, no prints, no I/O
    ...

def main() -> None:                          # all I/O and printing lives here
    ...

if __name__ == "__main__":
    main()
```

`prepare.py`, `explore.py` and `checks.py` already follow this. Match them.

## Rules

- **Print the shape.** After any transform, `print(df.shape)` or a count. Silent
  empty DataFrames are the most common bug in this project and they do not raise.
- **Never tune on the test split.** `src/sentiment.py:splits()` gives a
  time-based train/test split. Thresholds, aspect lists and model choices are
  tuned on `data/dev_labels.csv` only. Touching the test set invalidates every
  number in the README.
- **No notebooks.** Scripts are diffable, re-runnable and reviewable. If you want
  to explore, add a function to `explore.py`.
- **`pathlib`, not string paths.** Data files are relative to the project root.
- **No bare `except:`.** Catch what you mean; if you must catch broadly, log the
  error and re-raise or return an explicit failure value.
- **Fail loudly on missing artifacts.** If `data/aspects.parquet` is absent, raise
  with the command that creates it, e.g. `raise FileNotFoundError("run: python -m
  src.aspects")`.
- **Add a check function.** When a stage writes a new artifact, add its invariants
  to `src/checks.py`. That is the verification loop — see the `/check` command.
