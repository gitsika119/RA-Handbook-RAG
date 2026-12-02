"""Central settings. Change things here instead of hunting through the code."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads API keys from a .env file if there is one

ROOT = Path(__file__).parent

# Where things live. The first folder that contains documents is used:
#   data/private/  the full real handbook (git ignores it; private RA app only)
#   data/public/   the redacted handbook, for the public demo (only once approved)
#   data/docs/     fictional sample data (always safe to publish)
PRIVATE_DIR = ROOT / "data" / "private"
PUBLIC_DIR = ROOT / "data" / "public"
SAMPLE_DIR = ROOT / "data" / "docs"
_DOC_TYPES = {".pdf", ".md", ".txt"}


def _has_docs(folder: Path) -> bool:
    return folder.is_dir() and any(p.suffix.lower() in _DOC_TYPES for p in folder.iterdir())


DOCS_KIND, DOCS_DIR = next(
    (kind, folder)
    for kind, folder in (("private", PRIVATE_DIR), ("public", PUBLIC_DIR), ("sample", SAMPLE_DIR))
    if _has_docs(folder) or kind == "sample"
)

# Test questions: the questions.csv next to the documents in use, else the sample set
QUESTIONS_PATH = DOCS_DIR / "questions.csv" if (DOCS_DIR / "questions.csv").exists() \
    else ROOT / "eval" / "questions.csv"
INDEX_DIR = ROOT / "index"                 # embeddings.npy + chunks.json are written here
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
INDEX_META_PATH = INDEX_DIR / "meta.json"
LOGS_DIR = ROOT / "logs"                   # questions + thumbs up/down from real RAs
RESULTS_DIR = ROOT / "results"             # evaluation runs

# ------------------------------------------------------------------ providers
# Embeddings (turning text into vectors for search)
#   "local"  -> free, runs on your laptop, no key. Downloads ~90 MB the first time.
#   "openai" -> needs OPENAI_API_KEY (paid)
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "local")
LOCAL_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Upgrade experiment for later: "BAAI/bge-small-en-v1.5" (usually better at search)//FAIL
OPENAI_EMBED_MODEL = "text-embedding-3-small"

# Answers (the chat model). All of these speak the OpenAI API, so the code is the same.
CHAT_PROVIDER = os.getenv("CHAT_PROVIDER", "gemini")
CHAT_PROVIDERS = {
    # Free tier, no credit card, doesn't train on your data. Key: console.groq.com
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    # Default. Free key from Google AI Studio (aistudio.google.com). Note: free-tier
    # inputs may be used by Google to improve its products.
    # Model names change often. If this one errors, pick a current Flash model from
    # ai.google.dev/gemini-api/docs/models (Flash-Lite models have looser free limits).
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3.5-flash-lite",
        # Gemini "thinks" before answering; handbook lookups don't need much of it, and
        # low effort makes replies noticeably faster.
        "extra": {"reasoning_effort": "low"},
    },
    # Fully local and private: install Ollama, then `ollama pull llama3.1`
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": None,
        "model": "llama3.1",
    },
    "openai": {
        "base_url": None,
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o",
    },
}

# ------------------------------------------------------------------ chunking
MAX_CHUNK_CHARS = 1800   # sections longer than this get split by paragraph
MIN_CHUNK_CHARS = 40     # drop near-empty sections (e.g. a heading with no text)

# ------------------------------------------------------------------ retrieval
TOP_K = 3
# Query rewriting: if the best match scores below REWRITE_IF_BELOW, the chat model rewrites
# the question in handbook wording ("weed" -> "drugs") and searches again. Only weak
# searches pay for the extra call. Tune REWRITE_IF_BELOW with the eval's top_score column.
QUERY_REWRITE = True
REWRITE_IF_BELOW = 0.5
# If even the best section scores below this cosine similarity, skip the chat model
# and say "not sure": the documents almost certainly don't cover the question.
# Good values depend on the embedding model. evaluate.py prints a suggested value.
MIN_SIMILARITY = 0.25

FALLBACK_ANSWER = "I'm not sure, check with your supervisor."

# ------------------------------------------------------------------ public demo
# Set DEMO_MODE = "true" in the hosted app's Secrets for the public, recruiter-facing copy:
# shows a "fictional sample data" banner and caps questions per visitor to protect the
# free API quota.
DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}
DEMO_MAX_QUESTIONS = 10
PROJECT_URL = os.getenv("PROJECT_URL", "")  # optional link to the GitHub Pages write-up

# Clickable examples shown before the first question. They fit both the sample and
# the real handbook; "Wi-Fi password" shows off the "I'm not sure" behaviour.
EXAMPLE_QUESTIONS = [
    "Someone is stuck in the elevator. What do I do?",
    "When do quiet hours start on a weeknight?",
    "What's the Wi-Fi password for the building?",
]