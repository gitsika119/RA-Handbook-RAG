"""Step 4: score the bot on a fixed set of questions, so changes can be measured.

Usage:
    python evaluate.py --label baseline
    # ...change chunking / prompt / MIN_SIMILARITY...
    python evaluate.py --label "section-titles-in-embeddings"

Each run saves a detailed CSV in results/ and adds one line to results/history.csv,
which is your before/after table.

eval/questions.csv columns:
    question         what an RA would actually type
    expected_answer  the correct answer, in your own words
    expected_section part of the section title that holds the answer (blank if unanswerable)
    answerable       yes / no  ("no" = the bot should say it isn't sure)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import config
from rag import HandbookBot

QUESTIONS_PATH = config.QUESTIONS_PATH

JUDGE_PROMPT = """You are grading a chatbot's answer against a reference answer.
Mark it correct if it contains the key facts of the reference answer and nothing
that contradicts it. Extra correct detail is fine. Wording does not matter.
Reply in JSON: {"correct": true or false, "reason": "<one short sentence>"}"""


def judge(chat, question: str, expected: str, got: str) -> tuple[bool, str]:
    reply = chat.complete([
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"Question: {question}\nReference: {expected}\nChatbot: {got}"},
    ])
    # Some free models wrap JSON in ```code fences``` or add text around it.
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    if "correct" not in data:
        correct = bool(re.search(r'"?correct"?\s*:\s*true', reply, re.IGNORECASE))
        return correct, "(judge reply wasn't clean JSON) " + reply[:120]
    return bool(data["correct"]), data.get("reason", "")


def suggest_threshold(rows: list[dict]) -> str:
    """Compare best-match scores of questions the docs cover vs ones they don't."""
    yes = [r["top_score"] for r in rows if r["answerable"] and r["retrieval_hit"]]
    no = [r["top_score"] for r in rows if not r["answerable"]]
    if not yes or not no:
        return "Need both answerable and unanswerable questions to suggest MIN_SIMILARITY."
    lo_yes, hi_no = min(yes), max(no)
    msg = f"Best-match scores: covered questions ≥ {lo_yes:.2f}, uncovered questions ≤ {hi_no:.2f}. "
    if hi_no < lo_yes:
        return msg + f"Try MIN_SIMILARITY = {(lo_yes + hi_no) / 2:.2f} (currently {config.MIN_SIMILARITY})."
    return msg + ("They overlap, so the threshold can't separate them alone. Keep MIN_SIMILARITY "
                  f"low (≈ {min(lo_yes, hi_no) - 0.02:.2f}) and let the chat model decline.")


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(label: str, bot: HandbookBot | None = None, questions_path: Path = QUESTIONS_PATH) -> dict:
    bot = bot or HandbookBot()
    questions = load_questions(questions_path)
    rows = []

    for i, q in enumerate(questions, start=1):
        answerable = q["answerable"].strip().lower() in {"yes", "y", "true", "1"}
        ans = bot.ask(q["question"])

        # Did retrieval find the right section? (only meaningful for answerable questions)
        want = q.get("expected_section", "").strip().lower()
        retrieval_hit = any(want in h.section.lower() for h in ans.retrieved) if want else None

        if answerable:
            if ans.fallback:
                correct, reason = False, "Bot said it wasn't sure, but the documents do cover this."
            else:
                correct, reason = judge(bot.chat, q["question"], q["expected_answer"], ans.text)
        else:
            correct = ans.fallback
            reason = "Correctly declined." if correct else "Should have said it wasn't sure (made something up)."

        rows.append({
            "question": q["question"],
            "answerable": answerable,
            "correct": correct,
            "retrieval_hit": retrieval_hit,
            "top_section": ans.retrieved[0].label if ans.retrieved else "",
            "top_score": round(ans.retrieved[0].score, 3) if ans.retrieved else "",
            "rewritten_as": ans.rewritten or "",
            "bot_answer": ans.text,
            "expected_answer": q["expected_answer"],
            "reason": reason,
        })
        mark = "✓" if correct else "✗"
        print(f"{mark} [{i:>2}/{len(questions)}] {q['question'][:70]}")

    # -------------------------------------------------- summary
    n = len(rows)
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]
    hit_rows = [r for r in rows if r["retrieval_hit"] is not None]
    pct = lambda part, whole: round(100 * len(part) / len(whole), 1) if whole else None

    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "overall_accuracy": pct([r for r in rows if r["correct"]], rows),
        "answerable_accuracy": pct([r for r in ans_rows if r["correct"]], ans_rows),
        "declined_correctly": pct([r for r in unans_rows if r["correct"]], unans_rows),
        "retrieval_hit_rate": pct([r for r in hit_rows if r["retrieval_hit"]], hit_rows),
        "n_questions": n,
        "embedder": bot.embedder.name,
        "chat_model": bot.chat.name,
        "top_k": config.TOP_K,
        "query_rewrite": config.QUERY_REWRITE,
        "min_similarity": config.MIN_SIMILARITY,
        "max_chunk_chars": config.MAX_CHUNK_CHARS,
    }

    # -------------------------------------------------- save
    config.RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)
    detail_path = config.RESULTS_DIR / f"run_{stamp}_{safe_label}.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    history_path = config.RESULTS_DIR / "history.csv"
    past = []
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as f:
            past = list(csv.DictReader(f))
    previous = past[-1] if past else None
    # Rewrite the whole file so new settings columns line up with older runs.
    fields = list(summary.keys())
    for row in past:
        fields += [k for k in row if k not in fields]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(past + [summary])

    # -------------------------------------------------- report
    print(f"\n=== {label} ===")
    for key in ("overall_accuracy", "answerable_accuracy", "declined_correctly", "retrieval_hit_rate"):
        line = f"{key:<22} {summary[key]}%"
        if previous and previous.get(key) not in (None, "", "None") and summary[key] is not None:
            delta = summary[key] - float(previous[key])
            line += f"   ({delta:+.1f} vs '{previous['label']}')"
        print(line)
    print(f"\n{suggest_threshold(rows)}")
    print(f"\nDetails: {detail_path}\nHistory: {history_path}")
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print(f"\n{len(wrong)} wrong. Look at these first:")
        for r in wrong:
            print(f"  - {r['question']}\n      {r['reason']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run", help="name for this run, e.g. baseline")
    parser.add_argument("--questions", default=str(QUESTIONS_PATH), help="CSV of test questions")
    args = parser.parse_args()
    print(f"Questions: {args.questions}\n")
    run(args.label, questions_path=Path(args.questions))