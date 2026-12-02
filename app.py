"""The web page RAs use.  Run with:  streamlit run app.py"""
import csv
from datetime import datetime

import streamlit as st

import config
from rag import HandbookBot

st.set_page_config(page_title="RA Handbook Assistant", page_icon="📘")
st.title("📘 RA Handbook Assistant")
st.caption(
    "Answers come only from Residence Life documents, with the section shown. "
    "In an emergency, call 911 first. Don't ask a chatbot."
)
if config.DEMO_MODE:
    source_note = {
        "public": "Answers come from a public, redacted version of a real RA on-call handbook "
                  "(internal phone numbers removed). RAs use a private version with the full handbook.",
    }.get(config.DOCS_KIND, "Answers come from a *fictional* sample RA handbook, not real university "
                            "policy. The real version runs privately for RAs on the actual handbook.")
    st.info(
        f"**Demo version.** {source_note} It answers only from the handbook, cites the "
        "section, and says it isn't sure when the handbook doesn't cover a question."
        + (f" [How it works →]({config.PROJECT_URL})" if config.PROJECT_URL else "")
    )


@st.cache_resource(show_spinner="Getting the handbook ready (first load takes a minute)...")
def load_bot():
    # On a fresh server (e.g. Streamlit Cloud) there's no index yet, so build it once.
    if not config.EMBEDDINGS_PATH.exists():
        from ingest import build_index

        build_index()
    return HandbookBot()


def log_row(filename: str, row: dict):
    """Append a row to logs/<filename>. These logs feed step 5 (real-user fixes)."""
    config.LOGS_DIR.mkdir(exist_ok=True)
    path = config.LOGS_DIR / filename
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            w.writeheader()
        w.writerow(row)


bot = load_bot()

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: question, answer, sources, rated

# Replay the conversation so far
for i, turn in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        for src in turn["sources"]:
            with st.expander(f"Source: {src['label']}"):
                st.write(src["text"])

        if not turn["rated"]:
            up, down, _ = st.columns([1, 1, 8])
            for col, emoji, rating in ((up, "👍", "up"), (down, "👎", "down")):
                if col.button(emoji, key=f"{rating}-{i}"):
                    log_row("feedback.csv", {
                        "time": datetime.now().isoformat(timespec="seconds"),
                        "question": turn["question"],
                        "answer": turn["answer"],
                        "rating": rating,
                    })
                    turn["rated"] = True
                    st.rerun()
        else:
            st.caption("Thanks for the feedback!")

asked = len(st.session_state.history)
limit_reached = config.DEMO_MODE and asked >= config.DEMO_MAX_QUESTIONS

# First visit: clickable example questions, so visitors see it work in one click
clicked = None
if not st.session_state.history:
    st.write("**Try one:**")
    for j, example in enumerate(config.EXAMPLE_QUESTIONS):
        if st.button(example, key=f"example-{j}", use_container_width=True):
            clicked = example

if limit_reached:
    st.info(f"That's the {config.DEMO_MAX_QUESTIONS}-question limit for this demo. Thanks for trying it!")
    typed = None
else:
    typed = st.chat_input("Ask about policies, procedures, emergencies...")

question = clicked or typed
if question:
    with st.spinner("Checking the handbook..."):
        ans = bot.ask(question)
    log_row("questions.csv", {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": ans.text,
        "fallback": ans.fallback,
        "top_section": ans.retrieved[0].label if ans.retrieved else "",
        "top_score": round(ans.retrieved[0].score, 3) if ans.retrieved else "",
        "rewritten_as": ans.rewritten or "",
    })
    st.session_state.history.append({
        "question": question,
        "answer": ans.text,
        "sources": [{"label": h.label, "text": h.text} for h in ans.sources],
        "rated": False,
    })
    st.rerun()