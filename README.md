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

## Status

| Part | State |
|---|---|
| Synthetic data and answer key | Built. [Generator guide](docs/data-generator.md) |
| Chunking, redaction, embeddings, Chroma, MCP | Built. Offline `hash` and local `fastembed` options. [Guide](docs/mcp-server.md) |
| Baseline retrieval | BM25 and embedding retrieval functions exist; not wired into API run modes or evaluation yet. |
| Agents and screening pipeline | Requirements, Search, and Evaluator agents with an orchestrator are implemented. The Verifier is not implemented, so citations are not checked before claims affect scores. |
| REST API | Jobs, run creation/status, and clarification routes are implemented. Decision, trace, candidate-detail, and evaluation routes are still outstanding; `keyword` and `embedding` run modes return 501. |
| Streamlit UI | Starts and refreshes agentic runs and displays shortlists. Recruiter decisions, trace, and evaluation views are outstanding. |
| End-to-end smoke | Local UI-to-API screening has been exercised through the shortlist; runs stop at `awaiting_review`. This does not validate evaluation quality or complete recruiter review. |
| Evaluation | `run_eval`, comparison metrics, and a report are not implemented yet. |
| Incidents | Six incidents are logged; five are fixed and INC-006 (citation verification) remains open. See the [incident index](docs/incidents/README.md). |
| Deployment | Not deployed; no live URLs yet. |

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
```

Then generate the index with the configured embedding model and start the API and UI as above:

```powershell
uv run python scripts/ingest.py
```

The first `fastembed` use downloads the model. The generator has separate `DATAGEN_LLM_*` settings;
the offline generator does not need them. App LLM providers are configurable (`claude`, `groq`, or
`openai`); only the selected provider is used. Run cost and token budgets are configurable in
`.env`.

## Deployment preparation

The API Docker image builds the FastEmbed model, offline synthetic dataset, and Chroma index into
the image; no LLM key is needed at build time. Test the image locally:

```powershell
docker build --tag agentic-ats .
docker run --rm --publish 8000:8000 agentic-ats
```

Then check `http://localhost:8000/api/health` and `http://localhost:8000/api/jobs`. For a hosted
service, keep `LLM_API_KEY`, `APP_API_KEY`, and `MCP_API_KEY` in the host's secret settings, never
in the image or repository. Persist `RUNS_DIR` on a mounted volume if run history must survive
restarts.

The dashboard defaults to a clearly labeled, synthetic example shortlist. Live screening is only
available after a visitor enters the `LIVE_RUN_PASSCODE`. Configure `API_BASE_URL`, `APP_API_KEY`,
and `LIVE_RUN_PASSCODE` as secrets/environment variables in the UI host. Keep `LLM_API_KEY` in the
API host's secret settings; do not put it in the UI host or repository. If `LIVE_RUN_PASSCODE` is
unset, live screening stays disabled.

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
