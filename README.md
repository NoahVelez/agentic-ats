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
| Baseline retrieval | BM25 and embedding retrieval functions exist and are compared against the agents by `scripts/run_eval.py`; not wired into the API run modes yet (501). |
| Agents and screening pipeline | Requirements, Search, Evaluator, and Verifier agents with an orchestrator are implemented. The Verifier checks every met or partial claim (quote in code, support by the LLM) and sends rejections back to the Evaluator before they affect scores. The hosted demo needs a redeploy to include the Verifier. |
| REST API | Jobs, run creation/status, and clarification routes are implemented. Decision, trace, candidate-detail, and evaluation routes are still outstanding; `keyword` and `embedding` run modes return 501. |
| Streamlit UI | Public dashboard is connected to the API. It displays an illustrative sample by default and supports passcode-gated live runs. Recruiter decisions, trace, and evaluation views are outstanding. |
| End-to-end smoke | Local and hosted UI-to-API screening have been exercised through the shortlist; runs stop at `awaiting_review`. This does not validate evaluation quality or complete recruiter review. |
| Evaluation | `scripts/run_eval.py` scores keyword, embedding, and agentic ranking against the planted answer key, plus a gold-requirements mode. Cases, thresholds (set before the first run), and results: [eval/README.md](eval/README.md). 3 of 8 thresholds met; search recall is the bottleneck (INC-008). |
| Incidents | Ten incidents are logged (eight induced). INC-006 is fixed by the Verifier; INC-008 (search misses planted fits) is open. See the [incident index](docs/incidents/README.md). |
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

## Team contributions and implementation status

This section summarizes how each person's work fits into the shared Agentic ATS system. Colors
credit the contributor recorded in Git history for implemented work. The
[SPEC §16 ownership table](docs/specs/SPEC.md#16-ownership-and-milestones) records planned
responsibilities; when someone else implemented that work, this summary credits the implementer.
The diagram separates contributor attribution from component implementation status.

### Color key

| Color | Contributor |
|---|---|
| Blue | Noah Velez |
| Green | Sairamya Macha |
| Purple | Abdullah Rafiq |

### How the contributions connect

```mermaid
flowchart LR
    Seed[Committed job seed] --> Generator[Synthetic data generator]
    Generator --> Profiles[Generated candidate profiles]
    Generator --> AnswerKey["Answer-key implementation (Noah)"]
    Profiles --> Ingest[Chunking, redaction, embeddings, Chroma]
    AnswerKey --> Ingest
    Ingest --> MCP[FastMCP server and resume tools]
    MCP --> Agents[Requirements, Search, and Evaluator agents]
    Orchestrator --> Verifier["Verifier agent and verify loop (Abdullah)"]
    MCP -. quote-check tool .-> Verifier
    Agents --> Orchestrator[Orchestrator]
    Orchestrator --> API[FastAPI routes]
    API --> UI[Streamlit dashboard]
    UI --> Shortlist[Ranked shortlist for recruiter review]

    Retrieval["BM25 and embedding retrieval (implemented by Noah)"] --> Metrics["Evaluation: run_eval, metrics, thresholds, report (Abdullah)"]
    AnswerKey --> Metrics
    Orchestrator --> Metrics
    Orchestrator --> TraceWriter["Trace writer module (Noah)"]
    Orchestrator --> TraceEvents["Trace event integration (Sairamya)"]
    API -. induced failure tests .-> Incidents["Incident log and process (INC-001 to 006 by Sairamya)"]
    Metrics --> NewIncidents["INC-006 fix and INC-007 to 010 (Abdullah)"]
    Docker[Docker image and Render deployment] --> API
    Docker --> Ingest

    classDef noah fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px;
    classDef sairamya fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px;
    classDef abdullah fill:#f3e8ff,stroke:#9333ea,color:#581c87,stroke-width:2px;

    class Seed,Generator,Profiles,AnswerKey,Ingest,MCP,Retrieval,TraceWriter,Docker noah;
    class Agents,Orchestrator,API,UI,Shortlist,TraceEvents,Incidents sairamya;
    class Metrics,Verifier,NewIncidents abdullah;
```

### Contributions and status

| Contributor | Main contribution areas | Current status |
|---|---|---|
| **Noah** | Synthetic profile and answer-key implementation, chunking and PII redaction, FastEmbed and Chroma, FastMCP server/tools, baseline retrieval, trace-writer module, and deployment. | These implemented components are attributed to Noah in the current Git history. Baseline retrieval is not wired into the live API modes or an evaluation report. |
| **Sairamya** | Requirements, Search, and Evaluator agents; orchestrator; FastAPI routes; Streamlit UI; trace-event integration; current incident-log entries. | The agentic screening path and hosted UI/API work end to end through a ranked shortlist. Run tracing and incident entries are present in Sairamya-authored changes. In-app recruiter decisions and trace views remain outstanding. |
| **Abdullah** | Verifier agent and the verify / re-evaluate loop; evaluation (`scripts/run_eval.py`, `src/ats/eval/`): pre-committed cases and thresholds, baseline comparison, retrieval recall, unsupported-claim rate, gold-requirements mode; incidents INC-007 to INC-010 and the INC-006 fix; induced-failure scripts. | Implemented on `feat/abdullah-verifier-eval` with tests; official results in [eval/README.md](eval/README.md). |

### Suggested presentation handoff

1. **Noah:** explain where the synthetic profiles and answer key come from, how resume text becomes
   searchable evidence, and how the hosted image is prepared.
2. **Sairamya:** show how the agents use the API and dashboard to produce the shortlist; describe
   the trace and incident-log work present in the repository.
3. **Abdullah:** the Verifier (what it decides and why rejections loop back), the evaluation
   (baselines, thresholds set before the run, results and misses), and the incidents it found.
4. **Together:** state that the shortlist ends at `awaiting_review`; a recruiter decision workflow is
   future work.

### Attribution note

This summary uses file-level commit authors across the available repository history for implemented
work, and the SPEC for original responsibility assignments. Git does not capture unrecorded
contributions or work committed under a different identity.

For the shared live walkthrough, use the
[demo and grading guide](docs/onboarding/03-demo-and-grading.md).
