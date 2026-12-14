# Agentic ML Workbench

An end-to-end project for the agents and ML engineering role. It covers retrieval, a trained intent classifier, a tool-using agent with a step limit and an auditable trace, an evaluation gate, and a containerised API.

It runs fully offline by default. The agent's decisions come from a deterministic rule policy, so no API keys or model downloads are needed. An OpenAI-compatible chat model can be switched in for the policy.

## What is in the box

| Area | Where | What it does |
| --- | --- | --- |
| Ingestion | `src/aml/data/ingest.py` | Splits Markdown documents into paragraph-aligned chunks. |
| Embeddings | `src/aml/retrieval/embedder.py` | Deterministic hashing embedder with a stable MD5 hash. Dependency-free. |
| Vector index | `src/aml/retrieval/index.py` | Exact cosine search with save and load. |
| Intent model | `src/aml/ml/intent.py` | TF-IDF plus logistic regression with a stratified split and a seeded run. |
| Experiment log | `src/aml/ml/tracking.py` | One JSON record per run, with params and metrics. |
| Tools | `src/aml/agent/tools.py` | `search_docs`, `calculate` (AST-based, no `eval`), `classify_intent`. |
| Policies | `src/aml/agent/policy.py` | `RulePolicy` (offline) and `ChatPolicy` (OpenAI-compatible, JSON output). |
| Agent loop | `src/aml/agent/runner.py` | Step-limited loop that recovers from unknown tools and keeps a full trace. |
| Evaluation | `src/aml/eval/harness.py`, `scripts/evaluate.py` | Recall@k and answer accuracy. Fails the build below thresholds. |
| API | `src/aml/serve/api.py` | `POST /api/ask`, `POST /api/classify`, `GET /api/health`. |
| Delivery | `Dockerfile`, `.github/workflows/ci.yml` | Non-root container with a health check. CI runs tests, builds artifacts, runs the eval gate, and builds the image. |

## Live demo

- API docs (Swagger UI): https://agentic-ml-workbench.vercel.app/docs
- Health: https://agentic-ml-workbench.vercel.app/api/health
- Try it: `curl -s https://agentic-ml-workbench.vercel.app/api/ask -H 'content-type: application/json' -d '{"question": "What is 12 * (3 + 4)"}'`

It runs as a serverless function on Vercel's free tier. Services are built on the first request, so that request is slower. Each function instance keeps its own copy, and nothing is written to disk.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest -q                          # unit and API tests
python scripts/build_artifacts.py  # builds artifacts/index.npz and the intent model, logs a run
python scripts/evaluate.py         # evaluation gate; exits 1 if below thresholds
uvicorn aml.serve.api:app --app-dir src --reload
```

Then try it:

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "How does the calculator stay safe?"}'

curl -s localhost:8000/api/classify -H 'content-type: application/json' \
  -d '{"text": "how do I roll out a new version"}'
```

## Docker

```bash
docker build -t aml-workbench .
docker run -p 8000:8000 aml-workbench
```

## Using a real LLM for the agent

Create a `ChatPolicy` from environment variables and pass it to `Agent` in `src/aml/serve/api.py`:

```bash
export AML_LLM_BASE_URL=https://api.openai.com/v1
export AML_LLM_API_KEY=...          # never commit this
export AML_LLM_MODEL=gpt-4o-mini
```

`ChatPolicy` asks the model for JSON, either a tool call or a final answer. The same step limit and trace apply, so a misbehaving model cannot loop forever.

## Evaluation

`data/eval_questions.jsonl` holds labelled questions. Each one names the document that should be retrieved and a phrase the answer must contain.

Current results with the offline policy:

| Metric | Value | Gate |
| --- | --- | --- |
| recall@3 | 0.80 | ≥ 0.70 |
| answer accuracy | 0.70 | ≥ 0.70 |
| intent accuracy (held-out) | 0.50 | not gated yet |

The intent number is modest because the dataset has 57 examples across 5 labels, so the held-out split has only about a dozen items. Each example moves the score noticeably. Adding labelled examples is the most useful next step for that model. The eval script does not gate on it yet.

## Design decisions

- **Offline by default.** Tests and CI never depend on a network or a paid API, which keeps them fast and reproducible.
- **No `eval` anywhere.** The calculator parses the expression into an AST and evaluates only whitelisted nodes.
- **Bounded agents.** A step limit ends runaway loops. Every tool call is recorded, so each answer can be audited.
- **Stable hashing.** The embedder uses MD5, not Python's randomized `hash()`, so vectors match across processes.
- **Artifacts are not committed.** Building them is a CI or local step, and each run writes its metrics to `artifacts/runs/`.
- **Trust boundary on model files.** `joblib` can execute code when loaded, so only load models this project produced.

## Project layout

```
src/aml/          library code (config, data, retrieval, ml, agent, eval, serve)
scripts/          build_artifacts.py and evaluate.py
data/             documents, intent examples, evaluation questions
tests/            unit tests (core) and API tests
artifacts/        generated index, model and run logs (git-ignored)
```

## Roadmap

- Swap the hashing embedder for a sentence-transformers model and compare recall@k.
- Add more intent examples and gate on held-out accuracy.
- Add a `ChatPolicy` evaluation mode, with a cost and latency report per run.
- Track runs in MLflow instead of JSON files once there is more than one model.
