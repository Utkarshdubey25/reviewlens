"""Stage 1: raw Amazon Reviews 2023 file -> data/reviews.parquet.

Run from the project root:
    .venv/Scripts/python.exe -m src.prepare

Writes data/reviews.parquet with columns:
    review_id (int64, 0..n-1, stable), parent_asin, date (datetime64), rating (int), text
"""

import os
from pathlib import Path

# Windows without Developer Mode cannot create symlinks, so the Hugging Face cache
# falls back to copying and warns about it in six lines on every run. Harmless —
# it only means the cache uses more disk. Must be set before huggingface_hub loads.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

REPO = "McAuley-Lab/Amazon-Reviews-2023"
CATEGORY = "Musical_Instruments"
FILE = f"raw/review_categories/{CATEGORY}.jsonl"

YEARS = (2019, 2022)      # review window
TOP_PRODUCTS = 50         # keep the 50 most-reviewed products
MAX_REVIEWS = 20_000      # final sample size
MIN_WORDS = 5             # drop "good", "ok", ...
SEED = 42

OUT = Path("data/reviews.parquet")


def find_file() -> str:
    """The dataset's filenames change occasionally — fail with a useful message."""
    from huggingface_hub import HfApi

    files = [f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
             if CATEGORY in f and "review" in f.lower()]
    if not files:
        raise FileNotFoundError(
            f"No review file for {CATEGORY!r} in {REPO}. "
            f"Inspect the repo and set FILE manually.")
    return sorted(files)[0]


def download() -> Path:
    try:
        return Path(hf_hub_download(REPO, FILE, repo_type="dataset"))
    except Exception as error:                      # noqa: BLE001 - any 404 shape
        print(f"Could not fetch {FILE}: {error}")
        FILE_ACTUAL = find_file()
        print(f"Falling back to {FILE_ACTUAL}")
        return Path(hf_hub_download(REPO, FILE_ACTUAL, repo_type="dataset"))


def load_raw(path: Path) -> pd.DataFrame:
    """Read in chunks: the raw file is a few hundred MB."""
    parts = []
    for chunk in pd.read_json(path, lines=True, chunksize=100_000,
                              compression="infer", dtype=False):
        # dtype=False switches off read_json's own type guessing, so every column
        # arrives untyped and we cast each one we keep. Explicit beats inferred:
        # dtypes then cannot drift between pandas versions.
        chunk["date"] = pd.to_datetime(chunk["timestamp"], unit="ms")
        chunk = chunk[chunk["date"].dt.year.between(*YEARS)]

        chunk["rating"] = pd.to_numeric(chunk["rating"], errors="coerce")
        chunk = chunk[chunk["rating"].between(1, 5)]
        chunk["rating"] = chunk["rating"].astype("int8")

        # user_id is deliberately never loaded — not needed, so not stored.
        parts.append(chunk[["parent_asin", "date", "rating", "text"]])
    return pd.concat(parts, ignore_index=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    print(f"raw rows in window: {len(df):,}")

    keep = df["parent_asin"].value_counts().head(TOP_PRODUCTS).index
    df = df[df["parent_asin"].isin(keep)]
    print(f"after top-{TOP_PRODUCTS} products: {len(df):,}")

    words = df["text"].fillna("").str.split().str.len()
    df = df[words >= MIN_WORDS]
    df = df.drop_duplicates(subset="text")
    print(f"after length filter + dedupe: {len(df):,}")

    df = df.sample(min(len(df), MAX_REVIEWS), random_state=SEED)
    # Sorted by date: the time-based train/test split in src/sentiment.py relies on this.
    df = df.sort_values("date").reset_index(drop=True)
    df["review_id"] = df.index.astype("int64")
    return df[["review_id", "parent_asin", "date", "rating", "text"]]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = build(load_raw(download()))
    df.to_parquet(OUT, index=False)

    print(f"\nwrote {OUT} — {len(df):,} reviews")
    print(f"period {df.date.min():%Y-%m} to {df.date.max():%Y-%m}")
    print(f"products: {df.parent_asin.nunique()}")
    print("\nratings:")
    print(df.rating.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
