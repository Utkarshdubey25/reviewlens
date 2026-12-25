"""ReviewLens — the dashboard.

    .venv/Scripts/python.exe -m streamlit run app.py

Every number shown here is read from a file in data/, produced by a script in
src/. Nothing is computed in the UI, so what you see is what was measured.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path("data")

st.set_page_config(page_title="ReviewLens", page_icon="🔍", layout="wide")


def read_csv(name: str) -> pd.DataFrame | None:
    path = DATA / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def reviews() -> pd.DataFrame:
    return pd.read_parquet(DATA / "reviews.parquet")


@st.cache_data
def review_lookup() -> dict[int, tuple[str, int]]:
    df = reviews()
    return {int(r.review_id): (str(r.text), int(r.rating)) for r in df.itertuples()}


overview, problems_tab, evidence, ask_tab = st.tabs(
    ["📊 Overview", "🚩 Problems", "🔍 Evidence", "💬 Ask"])

# --------------------------------------------------------------- overview ----
with overview:
    st.title("ReviewLens")
    st.caption("Customer intelligence that shows how much each conclusion can "
               "be trusted")

    df = reviews()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(df):,}")
    c2.metric("Products", df.parent_asin.nunique())
    c3.metric("Mean rating", f"{df.rating.mean():.2f}")
    c4.metric("Critical (1-2★)", f"{(df.rating <= 2).sum():,}")

    monthly = read_csv("monthly.csv")
    if monthly is not None:
        st.subheader("Share of reviews mentioning each problem")
        monthly = monthly.set_index(monthly.columns[0])
        st.line_chart(monthly, x_label="month", y_label="share of reviews")
        st.caption("A share, not a count — review volume varies seasonally, so a "
                   "raw count would confuse 'more complaints' with 'more reviews'.")
    else:
        st.info("Run `python -m src.problems` to build the problem tables.")

# --------------------------------------------------------------- problems ----
with problems_tab:
    st.header("Ranked problems")
    problems = read_csv("problems.csv")
    if problems is None:
        st.info("Run `python -m src.problems` first.")
    else:
        st.dataframe(problems, width="stretch", hide_index=True)
        st.caption("score = frequency × severity × (1 + growth). Multiplicative, "
                   "so a problem must be somewhat common, somewhat severe and not "
                   "shrinking to rank highly. All three terms are shown so the "
                   "ranking is auditable.")

        left, right = st.columns(2)
        with left:
            drivers = read_csv("drivers.csv")
            if drivers is not None:
                st.subheader("Rating drivers")
                col = drivers.columns[1]
                st.bar_chart(drivers.set_index(drivers.columns[0])[col],
                             horizontal=True)
                st.caption("Association with 1-2★ reviews. Correlation, not cause.")
        with right:
            spikes = read_csv("spikes.csv")
            st.subheader("Detected spikes")
            if spikes is not None and not spikes.empty:
                st.dataframe(spikes, width="stretch", hide_index=True)
                st.caption("z-score against the previous six months, with a "
                           "minimum review count so a 1→3 jump cannot alert.")
            else:
                st.caption("No spikes above threshold.")

        topics = read_csv("topics.csv")
        if topics is not None:
            st.subheader("Topics found by BERTopic")
            st.dataframe(topics.head(15)[["Topic", "Count", "Name"]],
                         width="stretch", hide_index=True)
            st.caption("Complaint themes the aspect list did not anticipate.")

# --------------------------------------------------------------- evidence ----
with evidence:
    st.header("Evidence")
    st.caption("Every claim the agent makes cites review ids. Look them up here.")

    lookup = review_lookup()
    rid = st.number_input("Review id", min_value=0,
                          max_value=max(lookup), step=1, value=0)
    if int(rid) in lookup:
        text, stars = lookup[int(rid)]
        st.markdown("★" * stars + "☆" * (5 - stars))
        st.write(text)
    else:
        st.warning("No review with that id.")

    with st.expander("Browse reviews by keyword"):
        q = st.text_input("Contains", placeholder="cable, buzz, instructions…")
        stars_filter = st.multiselect("Stars", [1, 2, 3, 4, 5], default=[1, 2])
        if q:
            df = reviews()
            hits = df[df.text.str.contains(q, case=False, regex=False, na=False)
                      & df.rating.isin(stars_filter)]
            st.caption(f"{len(hits):,} matches")
            for row in hits.head(25).itertuples():
                st.markdown(f"`{row.review_id}` · {row.rating}★ · {row.date:%b %Y}")
                st.caption(row.text[:600])

# -------------------------------------------------------------------- ask ----
with ask_tab:
    st.header("Ask about the reviews")
    st.caption("The agent searches reviews and reads statistics, then every claim "
               "it makes is checked against the reviews it cites.")

    question = st.text_input("Question", max_chars=300,
                             placeholder="Why are people unhappy with the cables?")

    if question:
        try:
            from src.agent import ask, configured
        except Exception as error:
            st.error(f"Could not load the agent: {error}")
        else:
            if not configured():
                st.warning(
                    "No LLM configured. Copy `.env.example` to `.env` and fill in "
                    "`LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. The model must "
                    "support tool calling. Groq, Google AI Studio and Ollama all "
                    "have free options.")
            else:
                with st.spinner("Searching reviews and statistics…"):
                    try:
                        result = ask(question)
                    except Exception as error:
                        st.error(f"Could not answer: {type(error).__name__}: {error}")
                        result = None

                if result:
                    st.caption(f"Summary · {result['steps']} steps · "
                               f"tools: {', '.join(result['tools_used']) or 'NONE'} "
                               f"· NOT verified")
                    if not result.get("grounded", True):
                        st.error(
                            "**Ungrounded answer.** The agent called no tools, so "
                            "this summary was generated without retrieving any "
                            "evidence. It may read fluently and be entirely "
                            "invented — which is the failure this project exists "
                            "to catch. Treat it as empty.")
                    st.write(result["summary"])

                    if not result["claims"]:
                        st.info("No verifiable claims were produced. If the "
                                "question is not covered by these reviews, that "
                                "is the correct answer — not a bug.")

                    lookup = review_lookup()
                    icons = {"supported": "✅", "contested": "⚠️",
                             "not enough evidence": "❓"}
                    for claim in result["claims"]:
                        icon = icons.get(claim["verdict"], "•")
                        with st.expander(
                                f"{icon} {claim['verdict'].upper()} — {claim['claim']}"):
                            st.write("**Supporting reviews:**",
                                     claim["support"] or "none")
                            for sid in claim["support"][:3]:
                                st.caption(f"[{sid}] {lookup.get(sid, ('', 0))[0][:280]}")
                            if claim["against"]:
                                st.write("**Possible counter-evidence:**",
                                         claim["against"])
                                for sid in claim["against"][:3]:
                                    st.caption(f"[{sid}] {lookup.get(sid, ('', 0))[0][:280]}")
                            else:
                                st.caption("No contradicting reviews found in the "
                                           "top 20 retrieved for this claim.")
                    st.caption("The summary is generated text and is **not** "
                               "verified. Only the individual claims above are "
                               "checked against their cited reviews.")
