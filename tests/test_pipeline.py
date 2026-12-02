"""Offline tests: fake embedding + chat providers stand in for the real ones, so these
run with no API key and no model download.   Run:  python -m pytest -q
"""
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import ingest  # noqa: E402
import providers  # noqa: E402
from ingest import Chunk, heading_of, split_long  # noqa: E402

STOP = {"the", "a", "an", "is", "to", "of", "and", "or", "in", "on", "do", "i", "what", "how", "my", "for", "at"}


def bow_vector(text, dim=512):
    """Crude bag-of-words embedding: good enough to test that retrieval is wired up."""
    v = np.zeros(dim, dtype=np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        if w not in STOP:
            v[zlib.crc32(w.rstrip("s").encode()) % dim] += 1  # stable across runs
    return v if v.any() else np.ones(dim, dtype=np.float32) * 1e-3


class FakeEmbedder:
    name = "fake:bow"

    def embed_documents(self, texts):
        return providers._normalise([bow_vector(t) for t in texts])

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeOpenAIClient:
    """Mimics client.chat.completions.create for the providers.Chat wrapper."""

    def __init__(self, fail_times=0, fail_status=429):
        self.fail_times = fail_times
        self.fail_status = fail_status
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, model, messages, temperature=0, **kwargs):
        if self.fail_times:
            self.fail_times -= 1
            err = Exception("temporary failure")
            err.status_code = self.fail_status
            raise err
        system, user = messages[0]["content"], messages[-1]["content"]
        if "Rewrite" in system:  # query rewriting: translate casual words to handbook terms
            content = user.lower().replace("stuck", "lockout master key").replace("weed", "drugs")
        elif "grading" in system:  # the eval judge, answering in a messy-but-valid way
            content = '```json\n{"correct": true, "reason": "fake judge"}\n```'
        else:  # the answerer: echo source 1 with a citation
            first = user.split("[1]", 1)[1].split("\n\n[2]", 1)[0]
            content = f"{first.strip()[:200]} [1]"
        return NS(choices=[NS(message=NS(content=content))])


def fake_chat(**kw):
    return providers.Chat(client=FakeOpenAIClient(**kw), model="fake-model", provider="groq")


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(config, "EMBEDDINGS_PATH", tmp_path / "embeddings.npy")
    monkeypatch.setattr(config, "CHUNKS_PATH", tmp_path / "chunks.json")
    monkeypatch.setattr(config, "INDEX_META_PATH", tmp_path / "meta.json")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    ingest.build_index(FakeEmbedder(), docs_dir=config.SAMPLE_DIR)
    from rag import HandbookBot

    return HandbookBot(embedder=FakeEmbedder(), chat=fake_chat())


def test_headings():
    assert heading_of("## 3. Lockouts") == "3. Lockouts"
    assert heading_of("4.2 Lockout Fees") == "4.2 Lockout Fees"
    assert heading_of("FIRE ALARM") == "Fire Alarm"
    assert heading_of("Residents get two free lockouts per semester.") is None
    assert heading_of("") is None


def test_long_sections_are_split():
    text = "\n\n".join(["word " * 100] * 10)  # ~5000 chars
    parts = split_long(Chunk("d.md", "Big", None, text))
    assert len(parts) > 1
    assert parts[0].section.startswith("Big (part 1/")


def test_index_built(bot):
    sections = {c["section"] for c in bot.chunks}
    assert "3. Lockouts" in sections and "Fire Alarm" in sections
    assert bot.vectors.shape[0] == len(bot.chunks)


def test_retrieval_and_answer(bot):
    ans = bot.ask("resident locked out lockout master key")
    assert "Lockouts" in ans.retrieved[0].section
    assert not ans.fallback and ans.sources[0].section == "3. Lockouts"


def test_fallback_when_nothing_matches(bot):
    ans = bot.ask("zzz qqq xyzzy")
    assert ans.fallback and ans.text == config.FALLBACK_ANSWER


def test_index_embedder_mismatch_is_caught(bot):
    from rag import HandbookBot

    other = FakeEmbedder()
    other.name = "something-else"
    with pytest.raises(SystemExit, match="Re-run"):
        HandbookBot(embedder=other, chat=fake_chat())


def test_rate_limit_retry(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    chat = fake_chat(fail_times=2)
    out = chat.complete([{"role": "system", "content": "x"}, {"role": "user", "content": "[1] a\n\n[2] b"}])
    assert out.endswith("[1]")


def test_server_busy_503_is_retried(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    chat = fake_chat(fail_times=2, fail_status=503)
    out = chat.complete([{"role": "system", "content": "x"}, {"role": "user", "content": "[1] a\n\n[2] b"}])
    assert out.endswith("[1]")


def test_gives_up_with_clear_message(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    chat = fake_chat(fail_times=99, fail_status=503)
    with pytest.raises(SystemExit, match="overloaded"):
        chat.complete([{"role": "user", "content": "hi"}])


def test_real_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    chat = fake_chat(fail_times=1, fail_status=401)  # e.g. bad API key
    with pytest.raises(Exception, match="temporary failure"):
        chat.complete([{"role": "user", "content": "hi"}])


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        providers.Chat(provider="groq")


def test_eval_runs(bot, capsys):
    import evaluate

    summary = evaluate.run("test", bot=bot, questions_path=config.ROOT / "eval" / "questions.csv")
    assert summary["n_questions"] == 20
    assert summary["chat_model"] == "groq:fake-model"
    assert (config.RESULTS_DIR / "history.csv").exists()
    assert "MIN_SIMILARITY" in capsys.readouterr().out


def test_private_handbook_splits_cleanly():
    """The transcribed handbook (if present) splits into named sections."""
    path = config.PRIVATE_DIR / "ra_on_call_handbook.md"
    if not path.exists():
        pytest.skip("no private handbook")
    sections = [c.section for c in ingest.chunk_document(path)]
    assert any(s.startswith("Elevators") for s in sections)
    assert any(s.startswith("Quiet Hours") for s in sections)
    assert len(sections) > 30


def test_private_questions_point_at_real_sections():
    """Every expected_section in the private questions matches a real section title."""
    import csv
    qpath, hpath = config.PRIVATE_DIR / "questions.csv", config.PRIVATE_DIR / "ra_on_call_handbook.md"
    if not (qpath.exists() and hpath.exists()):
        pytest.skip("no private data")
    titles = [c.section.lower() for c in ingest.chunk_document(hpath)]
    for row in csv.DictReader(qpath.open(encoding="utf-8")):
        want = row["expected_section"].strip().lower()
        if want:
            assert any(want in t for t in titles), f"no section matches {want!r}"


def test_public_handbook_has_no_internal_oncall_numbers():
    """Safety check: nothing in data/public may contain the internal (814) 777-xxxx on-call lines."""
    if not config.PUBLIC_DIR.is_dir():
        pytest.skip("no public folder")
    for f in config.PUBLIC_DIR.iterdir():
        if f.suffix.lower() in {".md", ".txt", ".csv"}:
            assert not re.search(r"777[-\s.]?\d{4}", f.read_text(encoding="utf-8")), f"internal number in {f.name}"


def test_query_rewrite_rescues_weak_search(bot, monkeypatch):
    """A casual question with no handbook words gets rewritten and finds the right section."""
    monkeypatch.setattr(config, "QUERY_REWRITE", True)
    monkeypatch.setattr(config, "REWRITE_IF_BELOW", 0.99)
    ans = bot.ask("resident stuck outside their door")
    assert ans.rewritten and "lockout" in ans.rewritten
    assert "Lockouts" in ans.retrieved[0].section


def test_no_rewrite_when_search_is_strong(bot, monkeypatch):
    monkeypatch.setattr(config, "QUERY_REWRITE", True)
    monkeypatch.setattr(config, "REWRITE_IF_BELOW", 0.0)
    assert bot.ask("resident locked out lockout master key").rewritten is None


def test_history_merges_new_columns(bot):
    import csv, evaluate
    qs = config.ROOT / "eval" / "questions.csv"
    evaluate.run("one", bot=bot, questions_path=qs)
    hist = config.RESULTS_DIR / "history.csv"
    rows = list(csv.DictReader(hist.open(encoding="utf-8")))
    rows[0].pop("query_rewrite")  # simulate an old run without the new column
    with hist.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    evaluate.run("two", bot=bot, questions_path=qs)
    rows = list(csv.DictReader(hist.open(encoding="utf-8")))
    assert [r["label"] for r in rows] == ["one", "two"] and rows[1]["query_rewrite"] == "True"


def test_rewriter_sees_clean_section_titles(bot):
    """The rewrite prompt lists the handbook's titles, without page numbers or part labels."""
    from rag import REWRITE_PROMPT
    titles = bot.section_titles
    assert "- 3. Lockouts" in titles and "- Fire Alarm" in titles
    assert "(p." not in titles and "(part" not in titles
    assert "{titles}" not in REWRITE_PROMPT.format(titles=titles)