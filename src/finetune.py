"""Stage 3b: fine-tuned DistilBERT sentiment classifier.

    .venv/Scripts/python.exe -m src.finetune

Writes data/preds_distilbert.parquet. Uses the GPU when one is available.

Fine-tuning a 66M-parameter encoder is a different decision from fine-tuning a
7B LLM: it is cheap, it finishes in minutes, it runs on a laptop GPU, and every
design choice is explainable. That distinction is worth stating in an interview.

NOT BIT-REPRODUCIBLE. Two runs at seed 42 gave macro F1 0.919849 and 0.920019 —
identical accuracy, but different predictions on some rows, because cuDNN
reductions are not deterministic in float accumulation order. Report the score as
~0.92, not to four decimals. Add
`torch.use_deterministic_algorithms(True)` if you need exactness and can accept
the slowdown.
"""

from __future__ import annotations

import torch
from datasets import Dataset
from sklearn.metrics import classification_report, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from src.sentiment import save_predictions, splits

MODEL = "distilbert-base-uncased"
MAX_LENGTH = 192
BATCH = 32
EPOCHS = 2

_tokenizer = AutoTokenizer.from_pretrained(MODEL)


def encode(df):
    data = Dataset.from_pandas(df[["text", "label"]], preserve_index=False)
    return data.map(
        lambda b: _tokenizer(b["text"], truncation=True, padding="max_length",
                             max_length=MAX_LENGTH),
        batched=True)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)} "
              f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    train, test = splits()
    print(f"train {len(train):,} | test {len(test):,}\n")

    trainer = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(MODEL,
                                                                num_labels=2),
        args=TrainingArguments(
            output_dir="data/distilbert",
            num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH,
            per_device_eval_batch_size=64,
            learning_rate=2e-5,
            fp16=(device == "cuda"),      # harmless on CPU, ~2x faster on GPU
            save_strategy="no",
            report_to="none",
            seed=42,
            logging_steps=200),
        train_dataset=encode(train))

    trainer.train()

    # Save the trained model — deployment needs this artifact, and without it
    # the score in the README cannot be reproduced without retraining.
    trainer.save_model("data/distilbert")
    _tokenizer.save_pretrained("data/distilbert")
    print("saved model to data/distilbert")

    pred = trainer.predict(encode(test)).predictions.argmax(1)
    print()
    print(classification_report(test.label, pred, digits=3,
                                target_names=["negative", "positive"]))
    print(f"macro F1: {f1_score(test.label, pred, average='macro'):.4f}")

    save_predictions("distilbert", test, pred)


if __name__ == "__main__":
    main()
