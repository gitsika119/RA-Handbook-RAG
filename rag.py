"""Step 3: find the top sections for a question and answer only from them."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np

import config

SYSTEM_PROMPT = f"""You are a helpful assistant for Resident Assistants (RAs).
Answer the RA's question using ONLY the numbered sources provided.

Rules:
- If the sources do not contain the answer, reply with exactly: "{config.FALLBACK_ANSWER}"
  Do not guess and do not use outside knowledge.
- Cite the source number(s) you used in square brackets, e.g. [1] or [1][3].
- Keep answers short and practical: steps or a few sentences.
- For anything involving immediate danger, always include the emergency step from the sources first."""


@dataclass
class Hit:
    doc: str
    section: str
    page: int | None
    text: str
    score: float

    @property
    def label(self) -> str:
        page = f", p. {self.page}" if self.page else ""
        return f"{self.doc} — {self.section}{page}"


@dataclass
class Answer:
    text: str
    sources: list[Hit]     # sections the model actually cited
    retrieved: list[Hit]   # everything retrieved, for debugging / eval
    fallback: bool


class HandbookBot:
    def __init__(self, embedder=None, chat=None):
        from providers import Chat, get_embedder

        if not config.EMBEDDINGS_PATH.exists():
            raise SystemExit("No index found. Run `python ingest.py` first.")
        self.embedder = embedder or get_embedder()
        self.chat = chat or Chat()
        self.vectors = np.load(config.EMBEDDINGS_PATH)
        self.chunks = json.loads(config.CHUNKS_PATH.read_text())

        built_with = json.loads(config.INDEX_META_PATH.read_text()).get("embedder")
        if built_with != self.embedder.name:
            raise SystemExit(
                f"The index was built with {built_with} but you're now using {self.embedder.name}.\n"
                "Re-run `python ingest.py`."
            )

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question: str, k: int = config.TOP_K) -> list[Hit]:
        q = self.embedder.embed_query(question)
        scores = self.vectors @ q
        top = np.argsort(scores)[::-1][:k]
        return [Hit(**self.chunks[i], score=float(scores[i])) for i in top]

    # ------------------------------------------------------------ answering
    def ask(self, question: str, k: int = config.TOP_K) -> Answer:
        hits = self.retrieve(question, k)

        # Nothing relevant at all: skip the LLM call entirely.
        if not hits or hits[0].score < config.MIN_SIMILARITY:
            return Answer(config.FALLBACK_ANSWER, [], hits, fallback=True)

        context = "\n\n".join(f"[{i}] {h.label}\n{h.text}" for i, h in enumerate(hits, start=1))
        text = self.chat.complete([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n\n{context}\n\nQuestion: {question}"},
        ])

        if config.FALLBACK_ANSWER.lower().rstrip(".") in text.lower():
            return Answer(config.FALLBACK_ANSWER, [], hits, fallback=True)

        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        sources = [hits[n - 1] for n in cited] or hits[:1]
        return Answer(text, sources, hits, fallback=False)


if __name__ == "__main__":
    # Quick command-line test:  python rag.py "What do I do if a resident is locked out?"
    import sys

    bot = HandbookBot()
    ans = bot.ask(" ".join(sys.argv[1:]) or "What do I do if a resident is locked out?")
    print(ans.text, "\n")
    for h in ans.sources:
        print(f"  source: {h.label}  (similarity {h.score:.2f})")
