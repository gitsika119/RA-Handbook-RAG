"""Embedding + chat providers, so the rest of the code doesn't care which service is used."""
from __future__ import annotations

import os
import time

import numpy as np

import config


def _normalise(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


# ------------------------------------------------------------------ embeddings

class LocalEmbedder:
    """Free embeddings that run on your own computer (sentence-transformers)."""

    def __init__(self, model_name: str = config.LOCAL_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = f"local:{model_name}"
        self.model = SentenceTransformer(model_name)
        # bge models search better when the question gets this prefix
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: " if "bge" in model_name else ""
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.model.encode(texts, batch_size=32, show_progress_bar=len(texts) > 50))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self.model.encode([self.query_prefix + text]))[0]


class OpenAIEmbedder:
    def __init__(self, client=None, model: str = config.OPENAI_EMBED_MODEL):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client, self.model, self.name = client, model, f"openai:{model}"

    def embed_documents(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), batch_size):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + batch_size])
            vectors.extend(d.embedding for d in resp.data)
        return _normalise(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def get_embedder():
    if config.EMBED_PROVIDER == "local":
        return LocalEmbedder()
    if config.EMBED_PROVIDER == "openai":
        return OpenAIEmbedder()
    raise SystemExit(f"Unknown EMBED_PROVIDER: {config.EMBED_PROVIDER!r}")


# ------------------------------------------------------------------ chat

class Chat:
    """Any OpenAI-compatible chat API (Groq, Gemini, Ollama, OpenAI)."""

    def __init__(self, client=None, model: str | None = None, provider: str | None = None):
        provider = provider or config.CHAT_PROVIDER
        if provider not in config.CHAT_PROVIDERS:
            raise SystemExit(f"Unknown CHAT_PROVIDER: {provider!r}")
        p = config.CHAT_PROVIDERS[provider]
        if client is None:
            from openai import OpenAI

            key = os.getenv(p["key_env"]) if p["key_env"] else "ollama"
            if not key:
                raise SystemExit(f"Missing {p['key_env']}. Add it to your .env file (see README).")
            # timeout: give up on a single request after 60s instead of hanging silently
            client = OpenAI(api_key=key, base_url=p["base_url"], max_retries=0, timeout=60)
        self.client = client
        self.model = model or p["model"]
        self.extra = p.get("extra", {})  # provider-specific options, e.g. Gemini reasoning_effort
        self.name = f"{provider}:{self.model}"

    # 429 = rate limited; 500/502/503/504 = the provider's servers are busy or down.
    # Both are temporary on free tiers, so wait and try again.
    RETRY_STATUS = {429, 500, 502, 503, 504}
    RETRY_ERRORS = {"APITimeoutError", "APIConnectionError"}

    def complete(self, messages: list[dict], max_tries: int = 6) -> str:
        """Send messages, waiting and retrying on rate limits and temporary server errors."""
        for attempt in range(max_tries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0, **self.extra
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as e:  # noqa: BLE001
                status = getattr(e, "status_code", None)
                temporary = status in self.RETRY_STATUS or type(e).__name__ in self.RETRY_ERRORS
                if not temporary or attempt == max_tries - 1:
                    if temporary:
                        raise SystemExit(
                            f"{self.name} kept failing ({status or type(e).__name__}) after {max_tries} tries. "
                            "The service is probably overloaded: try again in a few minutes, or switch "
                            "model/provider in config.py."
                        ) from e
                    raise
                wait = 5 * 2**attempt  # 5, 10, 20, 40, 80 seconds
                reason = "rate limited" if status == 429 else f"server busy ({status or type(e).__name__})"
                print(f"  ({reason}, waiting {wait}s and retrying...)")
                time.sleep(wait)
        raise RuntimeError("unreachable")