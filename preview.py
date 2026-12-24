"""Stage 1 preview dashboard.

    .venv/Scripts/python.exe -m streamlit run preview.py

This is NOT the final app. `app.py` — the real dashboard with the tool-calling
agent and per-claim verification — is built at stage 9. This preview exists so
you can see what stage 1 produced, and so you can do the one thing stage 4
depends on: read reviews.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="ReviewLens — stage 1", page_icon="🔍",
                   layout="wide")

STAGES = [
    ("Data preparation", True),
    ("Test questions — 30, hand-written", False),
    ("Sentiment comparison", False),
    ("Aspect extraction", False),
    ("Problem discovery", False),
    ("Hybrid retrieval", False),
    ("Claim verification", False),
    ("Tool-calling agent", False),
    ("Dashboard", False),
    ("Evaluation & deployment", False),
]


@st.cache_data
def load() -> pd.DataFrame:
    df = pd.read_parquet("data/reviews.parquet")
    df["words"] = df.text.str.split().str.len()
    return df


def status_dot(done: bool) -> str:
    return "🟢" if done else "⚪"


df = load()
done = sum(1 for _, ok in STAGES if ok)

# ---------------------------------------------------------------- sidebar ----
with st.sidebar:
    st.header("Build progress")
    st.progress(done / len(STAGES), text=f"{done} of {len(STAGES)} parts done")
    for i, (name, ok) in enumerate(STAGES, 1):
        st.caption(f"{status_dot(ok)} {i}. {name}")

    st.divider()
    st.header("Dataset")
    st.caption(f"{len(df):,} reviews")
    st.caption(f"{df.parent_asin.nunique()} products")
    st.caption(f"{df.date.min():%b %Y} → {df.date.max():%b %Y}")
    st.caption(f"median {int(df.words.median())} words")

    st.divider()
    st.caption("Data checks pass — dates sorted, ids stable, no nulls. "
               "Run `python -m src.checks` to re-verify.")

# ----------------------------------------------------------------- header ----
st.title("ReviewLens")
st.caption("Customer intelligence that shows how much each conclusion can be "
           "trusted — stage 1 preview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Reviews", f"{len(df):,}")
c2.metric("Products", df.parent_asin.nunique())
c3.metric("Mean rating", f"{df.rating.mean():.2f}")
c4.metric("5-star share", f"{(df.rating == 5).mean():.0%}")

overview, explore, reading, nextup = st.tabs(
    ["📊 Overview", "🔎 Explore reviews", "📖 Reading mode", "🗺️ What's next"])

# --------------------------------------------------------------- overview ----
with overview:
    left, right = st.columns(2)

    with left:
        st.subheader("Rating distribution")
        st.bar_chart(df.rating.value_counts().sort_index(),
                     x_label="stars", y_label="reviews")
        st.caption("Heavily skewed — this is why stage 3 reports macro F1, not "
                   "accuracy. Predicting \"positive\" every time would score "
                   f"{(df.rating > 3).mean():.0%} accuracy and be useless.")

    with right:
        st.subheader("Reviews per month")
        st.line_chart(df.set_index("date").resample("MS").size(),
                      x_label="month", y_label="reviews")
        st.caption("Spike detection in stage 5 compares each month against the "
                   "previous six, so it needs this volume to be reasonably stable.")

    left, right = st.columns(2)
    with left:
        st.subheader("Mean rating over time")
        st.line_chart(df.set_index("date").resample("MS").rating.mean(),
                      x_label="month", y_label="mean stars")

    with right:
        st.subheader("Review length")
        st.bar_chart(df.words.clip(upper=200).value_counts().sort_index(),
                     x_label="words (clipped at 200)", y_label="reviews")
        st.caption(f"Median {int(df.words.median())} words, longest "
                   f"{df.words.max():,}. Reviews are short and self-contained, "
                   "which is why the retrieval unit is the whole review rather "
                   "than a fixed-size chunk.")

# ---------------------------------------------------------------- explore ----
with explore:
    q = st.text_input("Search review text", placeholder="cable, battery, buzz, instructions…")

    f1, f2, f3 = st.columns([1, 1, 2])
    stars = f1.multiselect("Stars", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5])
    limit = f2.slider("Max results", 10, 200, 25, step=5)
    sort = f3.radio("Sort by", ["Most recent", "Lowest rating", "Longest"],
                    horizontal=True)

    hits = df[df.rating.isin(stars)]
    if q:
        mask = hits.text.str.contains(q, case=False, regex=False, na=False)
        hits = hits[mask]
        st.caption(f"{len(hits):,} of {len(df):,} reviews contain \"{q}\""
                   f" ({len(hits) / len(df):.1%})")

    if sort == "Most recent":
        hits = hits.sort_values("date", ascending=False)
    elif sort == "Lowest rating":
        hits = hits.sort_values(["rating", "date"], ascending=[True, False])
    else:
        hits = hits.sort_values("words", ascending=False)

    if hits.empty:
        st.warning("No reviews matched. Try a broader term — or note that a "
                   "missing vocabulary is itself a finding worth recording.")
    else:
        for row in hits.head(limit).itertuples():
            stars_txt = "★" * row.rating + "☆" * (5 - row.rating)
            with st.expander(
                    f"[{row.review_id}]  {stars_txt}  ·  {row.date:%b %Y}  ·  "
                    f"{row.words} words"):
                st.write(row.text)

# ---------------------------------------------------------- reading mode ----
with reading:
    st.subheader("Read reviews by hand")
    st.caption("This is stage 4's input. The aspect list — sound, durability, "
               "price, delivery, ease of use — must come from what customers "
               "actually write, not from guesswork. Read 100 before writing it.")

    if "seed" not in st.session_state:
        st.session_state.seed = 1
    if st.button("Reshuffle"):
        st.session_state.seed += 1

    n = st.slider("Reviews per side", 5, 30, 20, step=5)
    neg_col, pos_col = st.columns(2)

    with neg_col:
        st.markdown(f"**{n} critical reviews (1–2★)**")
        for row in df[df.rating <= 2].sample(n, random_state=st.session_state.seed).itertuples():
            st.markdown(f"`{row.review_id}` · {row.rating}★ · {row.date:%b %Y}")
            st.caption(row.text[:700])

    with pos_col:
        st.markdown(f"**{n} positive reviews (4–5★)**")
        for row in df[df.rating >= 4].sample(n, random_state=st.session_state.seed).itertuples():
            st.markdown(f"`{row.review_id}` · {row.rating}★ · {row.date:%b %Y}")
            st.caption(row.text[:700])

    st.info("Found a review that praises one thing and criticises another? "
            "That is the whole justification for aspect-level sentiment over "
            "one label per review. Keep it — it is a good interview example.")

# ------------------------------------------------------------- what's next ----
with nextup:
    st.subheader("Part 2 — write the test set")

    st.markdown("""
Write `data/questions.csv` with 30 questions, **before** the retriever exists.
A test set written after the fact is quietly biased toward whatever the retriever
happens to do well.

| Column | Contents |
| --- | --- |
| `question` | the question, e.g. *"What do customers say about cables breaking?"* |
| `relevant_ids` | review ids separated by `;`, or `NONE` for unanswerable |

- At least **5 must be unanswerable** (`NONE`) — they test abstention, which is
  the project's differentiator.
- Find candidate ids with `python -m src.find_reviews "cable" --ids-only`, then
  **read each one** and keep only the reviews that genuinely answer the question.
- Verify with `python -m src.checks questions`.
""")

    st.subheader("Then: parts 3 onward")
    st.markdown("""
| Part | Stage | Artifact |
| --- | --- | --- |
| 3 | Sentiment comparison | `data/preds_*.parquet` |
| 4 | Aspect extraction | `data/aspects.parquet` |
| 5 | Problem discovery | `data/problems.csv` |
| 6 | Hybrid retrieval | precision@8 for 4 configurations |
| 7 | Claim verification | agreement with 100 hand-labelled claims |
| 8 | Tool-calling agent | cited, verdict-tagged answers |
| 9 | Dashboard | `app.py` — the real one |
| 10 | Evaluation & deployment | public URL + filled results table |
""")

    st.warning("the ROADMAP.md in this repo is the full plan for all 10 parts. "
               "Read the relevant section before starting each one.")
