# RA Handbook Assistant

Ask an RA on-call question, get the answer from the handbook with the section it came from.

## [Try it!](https://ra-handbook-rag.streamlit.app/)
<img width="1902" height="878" alt="image" src="https://github.com/user-attachments/assets/a2d759f5-982b-418a-b572-3e03d9cd2448" />


Heads up: it can be slow. It runs on a free model, so it gets rate-limited and retries.

## How it works

Splits the handbook by section, finds the 3 closest matches to your question, and answers only from those. If the match is weak, it first rewrites the question in the handbook's own wording (so "smell weed" finds the Drugs section).

## When it doesn't know

If the handbook doesn't cover it, it says "I'm not sure, check with your supervisor" instead of guessing.

## Evaluation

`evaluate.py` scores it on a set of real RA questions, including ones it should decline.
 
 100% on 20 questions (up from 95%) after adding query rewriting that uses the handbook's section titles.

## Stack

Python, Streamlit, NumPy, sentence-transformers, Gemini (free tier).

---

## Setup (about 10 minutes)

1. Get a free Gemini API key at **aistudio.google.com** (sign in with Google → Get API key). No credit card.
2. In a terminal:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes PyTorch, so this one takes a few minutes
```

3. Create a file named .env containing GEMINI_API_KEY=your-key.

If you get a "model not found" error, Google has renamed its models again: pick a current
Flash model from ai.google.dev/gemini-api/docs/models and put it in `config.py` under
`"gemini"` → `"model"`.

## Run it

```bash
python ingest.py                   # 1. split + embed the documents (re-run when docs change)
                                   #    first run downloads the ~90 MB embedding model
streamlit run app.py               # 2. opens the web page in your browser
python rag.py "Where do we go during a fire alarm?"   # or test from the terminal
```

## Files

| File | What it does |
|---|---|
| `ingest.py` | Reads PDFs / .md / .txt, splits them **by section heading** (Markdown `#`, numbered like `4.2 Lockouts`, or ALL CAPS), splits very long sections by paragraph, embeds each chunk with its doc and section name, and saves `index/embeddings.npy` + `index/chunks.json`. |
| `rag.py` | Embeds the question, takes the top 3 sections by cosine similarity, and asks the chat model to answer **only** from them with `[1]`-style citations. If the best match is below `MIN_SIMILARITY`, it falls back without calling the chat model at all. If the match is weak, it rewrites the question in the handbook's wording first.|
| `providers.py` | The embedding and chat back ends. Every chat provider speaks the OpenAI API, so switching is just a different `base_url` and key. Waits and retries automatically when a free-tier rate limit is hit. |
| `app.py` | The Streamlit chat page: shows sources in expanders, logs every question to `logs/questions.csv`, and logs good/bad to `logs/feedback.csv`. |
| `evaluate.py` | Scores the bot on `data/public/questions.csv` and records each run in `results/history.csv`. |
| `config.py` | All the settings (providers, models, chunk size, top-k, threshold) in one place. |
| `tests/` | Offline tests using fake providers: `python -m pytest -q` (no key or download needed). |

## Switching providers

Set these in `.env`, then re-run `python ingest.py` if you changed the embedder
(the app refuses to run against an index built with a different embedder).

| Setting | Options | Notes |
|---|---|---|
| `CHAT_PROVIDER` | `gemini` (default), `groq`, `ollama`, `openai` | Gemini: free key from Google AI Studio; free-tier inputs may be used to improve Google's products. Groq: free, no card, doesn't train on your data. Ollama: fully offline and private (install Ollama, then `ollama pull llama3.1`). OpenAI: paid. |
| `EMBED_PROVIDER` | `local` (default), `openai` | Local is free and private. |


**Free-tier rate limits:** free plans limit requests per minute, so an eval run
may pause now and then ("rate limited, waiting 10s..."). That's expected; it carries
on by itself.
