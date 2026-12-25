"""BOOTSTRAP HELPER: generate a provisional data/questions.csv.

    .venv/Scripts/python.exe -m src.make_questions

=============================================================================
READ THIS BEFORE USING THE OUTPUT FOR ANYTHING YOU REPORT.
=============================================================================

The roadmap says the 30 test questions must be written BY HAND. This script
exists so the pipeline can be exercised end to end before that happens. It does
NOT replace hand-writing them, for one specific reason:

    These questions are built by KEYWORD SEARCH over the same corpus the
    retriever searches. So relevant_ids are, by construction, the reviews a
    keyword match finds. That biases the test set toward BM25 — the exact-match
    retriever — and understates dense and hybrid retrieval.

Any precision@k computed from this file is a real measurement of a BIASED test
set. Report it only as "provisional, keyword-derived", never as the project's
retrieval quality. Replace it with hand-written questions before you put a
number in the README, and keep the unanswerable ones — those stay valid.

The 6 unanswerable questions ARE sound as written: they ask about things these
reviews genuinely do not cover, so they test abstention honestly.
"""

from __future__ import annotations

import re

import pandas as pd


def noncapturing(pattern: str) -> str:
    """Python warns when a regex with capture groups is used in str.contains.
    We only care whether it matched, so make every group non-capturing."""
    return re.sub(r"\((?!\?)", "(?:", pattern)

MAX_IDS_PER_QUESTION = 6

# (question, regex of keywords that find the reviews answering it)
TOPICS = [
    ("Why do customers complain about cables?", r"cable|cord"),
    ("What do buyers say about sound quality?", r"sound quality|sounds? (great|good|bad|terrible)|audio quality"),
    ("How do buyers describe the build quality?", r"build quality|well built|flimsy|sturdy|cheaply made"),
    ("Is the product considered good value for money?", r"value for (the )?money|worth (the|every) (price|penny)|great price|overpriced"),
    ("What problems do customers report with shipping?", r"shipping|arrived (late|damaged|broken)|delivery"),
    ("Are the instructions hard to follow?", r"instructions|manual|directions|setup was"),
    ("Does the microphone pick up background noise?", r"background noise|picks up|picks up everything|noise cancelling"),
    ("What do customers say about battery life?", r"battery|charge last|rechargeable"),
    ("Do customers complain about the stand being unstable?", r"stand|tripod|wobbl|stable|tipped over"),
    ("Are the headphones comfortable to wear?", r"comfortab|uncomfortable|hurts my ears|too tight"),
    ("Do customers have trouble connecting via USB?", r"usb|connect(ing)? to (my )?(computer|laptop|pc)"),
    ("What do customers say about buzzing or humming noises?", r"buzz|hum|static noise"),
    ("Did products arrive damaged?", r"arrived damaged|damaged in (transit|shipping)|broken on arrival"),
    ("Are parts missing from the box?", r"missing (part|piece|screw|adapter)|didn't come with"),
    ("How accurate is the tuner?", r"tuner|tuning|in tune"),
    ("How do customers describe the key action?", r"key action|keys feel|keyboard feel|weighted keys"),
    ("Do customers mention distortion from the amplifier?", r"distort|clipping|amp (is )?(bad|great)"),
    ("Do the strings break easily?", r"string(s)? (broke|snapped|break)"),
    ("Is the carrying case good quality?", r"carrying case|gig bag|case is"),
    ("Is the metronome easy to use?", r"metronome"),
    ("Do customers have problems with wireless connections?", r"wireless|bluetooth|pair(ing|ed)?"),
    ("Do customers notice audio latency or delay?", r"latency|delay|lag"),
    ("Is the volume output loud enough?", r"volume|too quiet|not loud enough|loud"),
    ("What do customers say about recording quality?", r"record(ing)? quality|recordings? sound"),
    ("Do the pedals hold up over time?", r"pedal"),
    ("How stable is the tripod?", r"tripod"),
    ("Do customers mention the packaging?", r"packag"),
    ("Is it compatible with a laptop or computer?", r"compatible with (my )?(laptop|computer|pc|mac)"),
    ("Do customers mention the weight of the product?", r"heavy|lightweight|weight"),
    ("What do customers say about customer service?", r"customer service|support team|contacted (the )?(company|seller)"),
]

# Questions these reviews genuinely do NOT cover. They test abstention, which is
# the project's differentiator — so they have to be VERIFIED absent, not assumed.
#
# The first version of this list was guessed and 4 of its 6 questions turned out
# to be answerable: "mobile app" matched 126 reviews, "customer support" 220,
# "returns" 159, "warranty" 86. A system answering those correctly would have
# been scored as failing to abstain. These six were chosen because each has
# ZERO keyword matches across all 20,000 reviews — check them yourself with the
# snippet in the README's abstention section before trusting this file.
UNANSWERABLE = [
    "Does the product support 5G connectivity?",
    "Is there a student or education discount?",
    "Does it include cloud storage or sync?",
    "Is the firmware open source?",
    "Can it be paid for in instalments?",
    "Is there a loyalty or rewards programme?",
]


def main() -> None:
    df = pd.read_parquet("data/reviews.parquet")
    rows = []

    for question, pattern in TOPICS:
        hits = df[df.text.str.contains(noncapturing(pattern), case=False,
                                       regex=True, na=False)]
        if hits.empty:
            print(f"  no matches, skipping: {question}")
            continue
        # EVERY matching review is relevant, not a sample of them.
        #
        # The first version kept only the 6 lowest-rated matches, which made the
        # "relevant" set an arbitrary fraction of the real one: the retriever
        # returned other, equally relevant reviews and was scored as missing
        # entirely. That produced precision@8 of 0.03 and 21 of 30 questions with
        # zero hits — a measurement of my sampling, not of retrieval. Sorted by
        # review_id so the file is deterministic and unbiased.
        hits = hits.sort_values("review_id")
        rows.append({"question": question,
                     "relevant_ids": ";".join(str(i) for i in hits.review_id)})

    for question in UNANSWERABLE:
        rows.append({"question": question, "relevant_ids": "NONE"})

    out = pd.DataFrame(rows)
    out.to_csv("data/questions.csv", index=False)

    answerable = (out.relevant_ids != "NONE").sum()
    print(f"\nwrote data/questions.csv — {len(out)} questions "
          f"({answerable} answerable, {len(out) - answerable} unanswerable)")

    weak = [r.question for r in out.itertuples()
            if r.relevant_ids != "NONE" and len(str(r.relevant_ids).split(";")) < 3]
    if weak:
        print(f"\n{len(weak)} questions have fewer than 3 relevant reviews:")
        for q in weak:
            print(f"  - {q}")

    print("\n" + "!" * 72)
    print("PROVISIONAL TEST SET — keyword-derived, therefore biased toward BM25.")
    print("Replace with hand-written questions before reporting precision@k.")
    print("The unanswerable questions are sound as written.")
    print("!" * 72)


if __name__ == "__main__":
    main()
