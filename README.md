# ⚡ Energy Docs Agent

A small **RAG + tool-calling AI agent** that answers energy questions for small businesses
from a set of documents, calculates energy costs with a deterministic tool, and is measured
with an **evaluation pipeline** (tool accuracy, keyword checks, LLM-as-judge, latency, tokens, cost).

Built with Python and the Google Gemini API (`google-genai`).

**[Interactive map of the project](https://dimitrisvolotopoulos.github.io/energy-docs-agent/agent-map.html)**: every file, how they connect, and the journey of one question step by step.

## What it does

- Answers questions **only from the provided documents** and cites the source.
- Says "I couldn't find it" instead of inventing facts.
- Uses a **calculator tool** for consumption/cost, so the LLM never does arithmetic in its head.
- Handles **multi-step questions** (e.g. find the tariff in the docs → calculate the cost).
- Works in Greek and English.

## Architecture

```
            ┌──────────────── ingest.py (offline) ────────────────┐
 docs/ ───► │ load PDF/MD → chunk (900 chars, 150 overlap) → embed │ ──► index/ (vectors.npy + chunks.json)
            └──────────────────────────────────────────────────────┘

 user question
      │
      ▼
 ┌──────────── agent.py: agent loop (max 6 steps) ────────────┐
 │  Gemini + system prompt + tool declarations                 │
 │     │ function call?                                        │
 │     ├─ search_documents(query) ──► embed query → cosine     │
 │     │                              similarity → top-4 chunks│
 │     ├─ calculate_energy_cost(W, h, days, €/kWh)             │
 │     │                                                       │
 │     └─ no call → final answer with citations                │
 └─────────────────────────────────────────────────────────────┘
      │
      ▼
 chat.py (terminal) / app_streamlit.py (web demo) / run_eval.py (evaluation)
```

**Design choices**
- **No vector DB**: for a few hundred chunks, NumPy cosine similarity is enough and keeps the
  project simple. For production, I would move to a managed vector store (e.g. Vertex AI Vector
  Search, pgvector) or Gemini's File Search.
- **Manual agent loop** instead of a framework, to show exactly how tool calling works.
- **Low temperature (0.2)** and strict system-prompt rules to reduce hallucinations.
- **Tool errors are returned to the model** instead of crashing, so it can recover.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
# put your key from https://aistudio.google.com/apikey in .env

python ingest.py            # build the index from docs/
python chat.py              # chat in the terminal
streamlit run app_streamlit.py   # or the web demo
python run_eval.py          # run the evaluation -> eval/report.md
```

To use your own documents, put PDFs / .md / .txt files in `docs/`, run `python ingest.py`
again and update `eval/eval_set.json` with questions about them.

## Evaluation

`eval/eval_set.json` contains test cases with the expected tools, keywords that must appear
in the answer, and a reference answer. Cases cover simple lookups, multi-step calculations,
eligibility reasoning, an English question and an **out-of-scope question** (the agent must
refuse to invent an answer).

| Metric | What it checks |
|---|---|
| tool_accuracy | Did the agent call the expected tools? |
| keyword_accuracy | Does the answer contain the key facts? |
| avg_judge_score | LLM-as-judge (1–5) vs. the reference answer |
| latency / tokens / cost | Operational metrics per question |

**Results**  (9 test cases, `gemini-3.5-flash-lite`):

| Metric | Value |
|---|---|
| model | gemini-3.5-flash-lite |
| tool_accuracy | 1.0 (9/9) |
| keyword_accuracy | 1.0 (9/9) |
| avg_judge_score | 5.0 / 5 |
| avg_latency_s | 7.32 |
| avg tokens per question (in / out) | 2645 / 105 |

**Model choice:** I first used `gemini-3.8-flash`, but on the free tier it took over
60 seconds per answer. I switched to `gemini-3.5-flash-lite`: latency dropped to about
7 seconds and the evaluation showed no drop in quality. Note that 9 test cases written
by me is a small set, so these results are a sanity check, not proof of quality.

## Cost estimate (method)

Monthly cost ≈ questions per month × (avg input tokens × input price + avg output tokens × output price) / 1M
+ embedding cost for new documents (one-off) + hosting.

The eval reports average tokens per question; set `PRICE_INPUT_PER_M` / `PRICE_OUTPUT_PER_M`
in `.env` from the [Gemini pricing page](https://ai.google.dev/gemini-api/docs/pricing) to get
a per-question cost estimate. Example: 10,000 questions/month × average tokens from the eval.

## Limitations and next steps

- The sample document in `docs/` is **fictional** and only for testing.
- Keyword checks are simple; the LLM judge can itself be wrong → spot-check by hand.
- Next: hybrid search (BM25 + embeddings), re-ranking, conversation memory limits,
  guardrails for personal data, logging/monitoring, deployment on Cloud Run.

## Project structure

```
config.py          settings, retry on rate limits, cost estimate
ingest.py          load → chunk → embed → save index
tools.py           retriever + calculator + tool declarations
agent.py           system prompt + agent loop
chat.py            terminal chat
app_streamlit.py   web demo showing the tool calls
run_eval.py        evaluation pipeline
eval/eval_set.json test cases
docs/              documents to search
```
