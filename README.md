# Agentic ATS

> **Synthetic data. Class project. Not for real hiring decisions.**

Given one job description and a pool of resumes, Agentic ATS produces a ranked shortlist in which
every "meets requirement" claim cites a line copied word for word from the resume. A human
recruiter makes the final call, and nothing is ever sent to a candidate.

The project asks whether a small multi-agent system beats keyword and embedding baselines at
finding qualified candidates who use different wording ("hidden gems") and at rejecting resumes
that only list keywords. The design is in [docs/specs/SPEC.md](docs/specs/SPEC.md).

## Reviewer onboarding

New to the project? Follow these short guides:

1. [Project overview](docs/onboarding/01-overview.md)
2. [Run it locally](docs/onboarding/02-run-locally.md)
3. [Demo and grading guide](docs/onboarding/03-demo-and-grading.md)
4. [Deploy and run the hosted demo](docs/onboarding/04-deployment.md)

## Status

| Part | State |
|---|---|
| Synthetic data and answer key | Built. [Generator guide](docs/data-generator.md) |
| Chunking, redaction, embeddings, Chroma, MCP | Built. Offline `hash` and local `fastembed` options. [Guide](docs/mcp-server.md) |
| Baseline retrieval | BM25 and embedding retrieval functions exist; not wired into API run modes or evaluation yet. |
| Agents and screening pipeline | Requirements, Search, and Evaluator agents with an orchestrator are implemented. The Verifier is not implemented, so citations are not checked before claims affect scores. |
| REST API | Jobs, run creation/status, and clarification routes are implemented. Decision, trace, candidate-detail, and evaluation routes are still outstanding; `keyword` and `embedding` run modes return 501. |
| Streamlit UI | Public dashboard is connected to the API. It displays an illustrative sample by default and supports passcode-gated live runs. Recruiter decisions, trace, and evaluation views are outstanding. |
| End-to-end smoke | Local and hosted UI-to-API screening have been exercised through the shortlist; runs stop at `awaiting_review`. This does not validate evaluation quality or complete recruiter review. |
| Evaluation | `run_eval`, comparison metrics, and a report are not implemented yet. |
| Incidents | Six incidents are logged; five are fixed and INC-006 (citation verification) remains open. See the [incident index](docs/incidents/README.md). |
| Deployment | Live on Render: [dashboard](https://agentic-ats-dashboard.onrender.com) and [API health](https://agentic-ats-api.onrender.com/api/health). |

## Run it locally

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

### Offline smoke test

This generates template data, builds a word-matching index, and starts the API without API keys.
It is for local wiring and development—not for screening results or evaluation.

```powershell
uv sync
uv run python scripts/generate_data.py --offline   # 1 job, 50 resumes, answer key -> data/generated/
uv run python scripts/ingest.py --offline          # vector store -> chroma/
$env:EMBEDDING_PROVIDER = "hash"
uv run python -m uvicorn ats.main:app              # http://localhost:8000
```

In a second terminal, start the dashboard:

```powershell
uv run streamlit run streamlit_app.py               # http://localhost:8501
```

The API health check is `http://localhost:8000/api/health`. The MCP endpoint is
`http://localhost:8000/mcp/` (connect MCP Inspector or another MCP client). The offline setup
supports local API/UI wiring, but starting an agentic screening run still requires an LLM provider
and key.

### Run screening with Claude

Copy `.env.example` to `.env`, then configure the app's LLM and embedding providers. For example:

```dotenv
EMBEDDING_PROVIDER=fastembed
LLM_PROVIDER=claude
LLM_MODEL=claude-haiku-5-5
LLM_API_KEY=your-Anthropic-key
STRONG_HIT=0.506
```

Then generate the index with the configured embedding model and start the API and UI as above:

```powershell
uv run python scripts/ingest.py
```

The first `fastembed` use downloads the model. The generator has separate `DATAGEN_LLM_*` settings;
the offline generator does not need them. App LLM providers are configurable (`claude`, `groq`, or
`openai`); only the selected provider is used. `STRONG_HIT=0.506` is calibrated for the current
seed-42 dataset with `BAAI/bge-small-en-v1.5`; recalibrate if the embedding model or dataset changes.
Run cost and token budgets are configurable in `.env`.

## Deployment

The API and dashboard are deployed on Render. See the [hosted deployment guide](docs/onboarding/04-deployment.md)
for service settings, secrets, validation, and demo steps. The API Docker image builds the FastEmbed
model, offline synthetic dataset, and Chroma index into the image; no LLM key is needed at build
time. Test the image locally:

```powershell
docker build --tag agentic-ats .
docker run --rm --publish 8000:8000 agentic-ats
```

Then check `http://localhost:8000/api/health`. Keep all credentials in service secret settings,
never in the image or repository. The dashboard defaults to a clearly labeled illustrative
shortlist; live screening requires `LIVE_RUN_PASSCODE`.

## Configuration and secrets

Copy `.env.example` to `.env` and fill in what you need. `.env` is gitignored; never commit keys.
`LLM_API_KEY` is used for agentic screening; `DATAGEN_LLM_API_KEY` is separate and only needed for
LLM-generated resume text. Set `MCP_API_KEY` and `APP_API_KEY` on any public deployment to protect
resume data and API routes.

## Tests

```powershell
uv run python -m pytest -q
uv run ruff check .
uv run ruff format --check .
```

Tests need no network and no keys. CI runs the same three commands on every pull request.

## Team

Abdullah Rafiq, Sairamya Macha, Noah Velez. Ownership and milestones are in
[SPEC §16](docs/specs/SPEC.md#16-ownership-and-milestones).
