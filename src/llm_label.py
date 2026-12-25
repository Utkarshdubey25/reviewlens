"""Stage 3c: label 500 test reviews with the LLM, for the cost/accuracy comparison.

    .venv/Scripts/python.exe -m src.llm_label

Writes data/preds_llm.parquet and data/llm_cost.csv. Needs a working .env
(see .env.example). Scoring the same rows as the other two models is the whole
point: it makes the comparison fair.

The interesting result here is not usually accuracy — it is seconds per row.
That number is the argument for fine-tuned small encoders on high-volume
classification, and it is what a reviewer will remember.
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.sentiment import save_predictions, splits

SAMPLE = 500
PROMPT = ('Classify the sentiment of this product review as "positive" or '
          '"negative". Reply with JSON only: {"label": "positive"}\n\n'
          "Review:\n")


def label(client: OpenAI, text: str) -> int:
    reply = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": PROMPT + text[:2000]}])
    value = json.loads(reply.choices[0].message.content)["label"].lower()
    return int(value.startswith("pos"))


def main() -> None:
    load_dotenv()
    missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
               if not os.environ.get(k)]
    if missing:
        raise SystemExit(
            f"Missing {', '.join(missing)} in .env. Copy .env.example to .env "
            f"and fill it in — see the provider notes in that file.")

    _, test = splits()
    test = test.sample(min(SAMPLE, len(test)), random_state=42).reset_index(drop=True)
    print(f"labelling {len(test)} test reviews with {os.environ['LLM_MODEL']}\n")

    client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                    api_key=os.environ["LLM_API_KEY"])

    started = time.time()
    preds, failures = [], 0
    for i, text in enumerate(test.text, 1):
        try:
            preds.append(label(client, text))
        except Exception as error:                      # rate limit, bad JSON
            failures += 1
            preds.append(1)                             # fall back to positive
            if failures <= 3:
                print(f"  row {i} failed: {type(error).__name__}: {error}")
        if i % 50 == 0:
            rate = (time.time() - started) / i
            print(f"  {i}/{len(test)}  {rate:.3f}s per row")

    elapsed = time.time() - started
    if failures:
        print(f"\n{failures} rows fell back to the default label — "
              f"treat the score as approximate")

    save_predictions("llm", test, preds)
    pd.DataFrame([{"model": os.environ["LLM_MODEL"], "rows": len(test),
                   "seconds": round(elapsed, 1), "failures": failures,
                   "seconds_per_row": round(elapsed / len(test), 4)}]
                 ).to_csv("data/llm_cost.csv", index=False)
    print(f"wrote data/llm_cost.csv — {elapsed:.0f}s for {len(test)} rows "
          f"({elapsed / len(test):.3f}s/row)")


if __name__ == "__main__":
    main()
