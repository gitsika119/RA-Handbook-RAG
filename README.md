# RA Handbook Assistant

An RA types a question and gets an answer drawn only from Residence Life documents,
with the source section shown. If the documents don't cover the question, it says
*"I'm not sure, check with your supervisor."*

Built with Python, NumPy vector search, and Streamlit. **Runs for free because I'm broke:** embeddings are
computed locally with sentence-transformers, and answers come from Google Gemini's free
tier (through the OpenAI Python library). The chat provider is a one-line switch between
Gemini, Groq, Ollama (fully local) and OpenAI.

> The documents in `data/docs/` are **fictional sample data**. Real Residence Life
> documents should only be used with supervisor approval, and kept out of the public
> repo (see "Using real documents" below).

## Setup (about 10 minutes)

1. Get a free Gemini API key at **aistudio.google.com** (sign in with Google → Get API key). No credit card.
2. In a terminal:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes PyTorch, so this one takes a few minutes
cp .env.example .env               # Windows: copy .env.example .env
```

3. Open `.env` and paste the key after `GEMINI_API_KEY=`.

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

## How it works

| File | What it does |
|---|---|
| `ingest.py` | Reads PDFs / .md / .txt, splits them **by section heading** (Markdown `#`, numbered like `4.2 Lockouts`, or ALL CAPS), splits very long sections by paragraph, embeds each chunk with its doc and section name, and saves `index/embeddings.npy` + `index/chunks.json`. |
| `rag.py` | Embeds the question, takes the top 3 sections by cosine similarity, and asks the chat model to answer **only** from them with `[1]`-style citations. If the best match is below `MIN_SIMILARITY`, it falls back without calling the chat model at all. |
| `providers.py` | The embedding and chat back ends. Every chat provider speaks the OpenAI API, so switching is just a different `base_url` and key. Waits and retries automatically when a free-tier rate limit is hit. |
| `app.py` | The Streamlit chat page: shows sources in expanders, logs every question to `logs/questions.csv`, and logs 👍/👎 to `logs/feedback.csv`. |
| `evaluate.py` | Scores the bot on `eval/questions.csv` and records each run in `results/history.csv`. |
| `config.py` | All the settings (providers, models, chunk size, top-k, threshold) in one place. |
| `tests/` | Offline tests using fake providers: `python -m pytest -q` (no key or download needed). |

## Switching providers

Set these in `.env`, then re-run `python ingest.py` if you changed the embedder
(the app refuses to run against an index built with a different embedder).

| Setting | Options | Notes |
|---|---|---|
| `CHAT_PROVIDER` | `gemini` (default), `groq`, `ollama`, `openai` | Gemini: free key from Google AI Studio; free-tier inputs may be used to improve Google's products. Groq: free, no card, doesn't train on your data. Ollama: fully offline and private (install Ollama, then `ollama pull llama3.1`). OpenAI: paid. |
| `EMBED_PROVIDER` | `local` (default), `openai` | Local is free and private. |

Comparing providers on the same eval set is a strong interview story in itself
("I benchmarked a free open-weight model against GPT-4o on 20 real questions").

**Free-tier rate limits:** free plans limit requests per minute, so an eval run
may pause now and then ("rate limited, waiting 10s..."). That's expected; it carries
on by itself.

## Using real documents

1. Get approval from your Residence Life supervisor.
2. Put the real files in `data/private/` (already ignored by git). PDFs can go in as they are.
3. Re-run `python ingest.py`. It uses `data/private/` automatically whenever that folder
   has documents in it (it prints which folder it read), and `evaluate.py` uses
   `data/private/questions.csv` if it exists.

The public GitHub repo then shows the code with the sample data only.

## Evaluate, improve, re-evaluate (the part that makes this impressive)

1. Rewrite `eval/questions.csv` with ~20 **real** questions RAs ask, with correct answers
   from the real documents. Include 3–4 questions the documents *don't* cover
   (`answerable = no`), because a bot that admits "I'm not sure" is a feature.
2. Get a baseline: `python evaluate.py --label baseline`
3. Change **one** thing, then re-run with a new label. The script prints the change vs the
   last run, and lists the questions it got wrong.

Things worth trying, one at a time:
- `TOP_K` 3 → 5
- `MIN_SIMILARITY`: **do this one first.** The default of 0.25 is a guess, and the right value depends on the embedding model. Every eval run prints a suggested value based on your questions' scores.
- `MAX_CHUNK_CHARS`: smaller or larger sections
- Include the parent heading in subsection titles (e.g. "Duty Rotation > 2.2 Rounds")
- `LOCAL_EMBED_MODEL` → `BAAI/bge-small-en-v1.5` (usually better at search; re-run `ingest.py` afterwards)
- A different chat model or provider (e.g. a smaller, faster Groq model vs the default)
- Tweak the rules in `SYSTEM_PROMPT` in `rag.py`

What the metrics mean:
- **overall_accuracy**: share of all questions handled correctly (the headline number)
- **answerable_accuracy**: correct answers on questions the docs cover
- **declined_correctly**: on questions the docs *don't* cover, how often it said "not sure" instead of making something up
- **retrieval_hit_rate**: how often the right section was in the top-k. If this is low, fix chunking and embeddings. If it's high but accuracy is low, fix the prompt.

## Real users

Share the app with 3–5 RAs. They just open a link; nobody runs any Python.

Free hosting on Streamlit Community Cloud:
1. Push the project to a **private** GitHub repo. The server needs the handbook, so in this
   private repo delete the `data/private/` line from `.gitignore`. Never make this repo
   public (git history keeps the handbook even if you delete it later). For a public
   portfolio version, make a separate repo with only the sample data.
2. At share.streamlit.io, sign in with GitHub → **Create app** → pick the repo, branch
   `main`, main file `app.py`. Under **Advanced settings → Secrets**, add
   `GEMINI_API_KEY = "your-key"`. Deploy. The first start installs packages and builds
   the index, so it takes a few minutes.
3. The app is private because the repo is private. Click **Share** in the app and invite
   each RA by email. They sign in with that email and only invited people can open it.
   (Free accounts get one private app.)

Note: on Streamlit Cloud, files written by the app (the `logs/` CSVs) are wiped whenever
the app restarts or redeploys. For a small pilot, the simplest fix is to run it on your
own laptop and share it over campus Wi-Fi (`streamlit run app.py` prints a Network URL),
or check and copy the logs often. Then every week or so:

1. Open `logs/feedback.csv` (👎 answers) and `logs/questions.csv` (`fallback = True` rows).
2. Add the good ones to `eval/questions.csv` with the correct answer.
3. Fix the cause, re-run `evaluate.py`, and note the before/after.

That gives a line like: *"5 RAs used it over 3 weeks; I grew the test set from 20 to 45
real questions and took accuracy from 70% to 91%."*