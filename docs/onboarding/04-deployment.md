# 04 — Deploy and run the hosted demo

This guide describes the public Render deployment and how to validate it safely.

> **Synthetic data only. This class project is not for real hiring decisions.**

## Live services

| Service | URL | What it does |
|---|---|---|
| Streamlit dashboard | [agentic-ats-dashboard.onrender.com](https://agentic-ats-dashboard.onrender.com) | Displays the sample and starts passcode-gated live runs. |
| FastAPI | [agentic-ats-api.onrender.com](https://agentic-ats-api.onrender.com) | Serves jobs, runs, and the MCP tools used by the agents. |
| API health | [agentic-ats-api.onrender.com/api/health](https://agentic-ats-api.onrender.com/api/health) | Confirms the API and resume index are ready. |

```mermaid
flowchart LR
    Reviewer --> UI[Streamlit dashboard]
    UI -->|APP_API_KEY| API[FastAPI service]
    API --> Agents[Requirements, Search, Evaluator]
    Agents --> MCP[MCP resume tools]
    MCP --> Index[Chroma index]
    Index --> Resumes[Generated synthetic resumes]
    Agents --> Claude[Claude API]
    Agents --> Verifier[Verifier]
    Verifier --> Claude
    Verifier -->|Rejected claims| Agents
    Verifier --> API
    API --> UI
```

## How the services are configured

The API runs from the repository's Dockerfile. During the image build, the project downloads the
FastEmbed model, generates 50 synthetic resumes offline from the committed job seed, and builds the
Chroma index. This preparation does not call Claude.

The Streamlit dashboard runs as a separate Python service from `streamlit_app.py`. Its build and
start commands are:

```text
Build:  pip install uv && uv sync --locked --no-dev
Start:  uv run --no-sync streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port $PORT
```

Configure these values in Render's environment settings. Do not put secret values in GitHub,
documentation, or screenshots.

| Variable | Service | Purpose |
|---|---|---|
| `APP_API_KEY` | API and dashboard | Shared secret; the dashboard sends it to protected API routes. Use the same secret value in both services. |
| `MCP_API_KEY` | API only | Protects MCP access. Generate a separate random value; do not reuse `APP_API_KEY`. |
| `PORT=8000` | API | Matches the port exposed by the API Dockerfile. |
| `STRONG_HIT=0.506` | API | Calibrated search threshold for the current seed-42 dataset and `BAAI/bge-small-en-v1.5` model. |
| `LLM_PROVIDER=claude` | API | Selects Anthropic Claude for live screening. |
| `LLM_MODEL=claude-haiku-5-5` | API | Model used by the live screening service. |
| `LLM_API_KEY` | API only | Anthropic credential. Add it only when enabling billable live screening. |
| `API_BASE_URL` | Dashboard | Set to `https://agentic-ats-api.onrender.com`. |
| `LIVE_RUN_PASSCODE` | Dashboard only | Separate passcode required to unlock live runs. If unset, live screening stays disabled. |

`STRONG_HIT` depends on the embedding model and generated dataset. The value above was measured
with `uv run python scripts/calibrate.py`; rerun calibration if either changes. It unblocks the
search agent but is not a guarantee of ranking quality.

## Validate the hosted demo

1. Open the dashboard and allow time for the free service to wake up after inactivity.
2. Confirm the sidebar says **Backend connected** and **Vector store loaded: True**.
3. Show the precomputed shortlist. It is a hardcoded illustrative example, not the output of a
   live agent run.
4. For a live demo, enter the passcode, start one screening run, and refresh its status.
5. Expand **Run usage** to show token counts and estimated cost.
6. Explain that `awaiting_review` means the ranked shortlist is ready. The hosted API now runs the
   Verifier before returning the shortlist (deployed at `a92fc74`); the dashboard does not expose
   per-stage trace events. In-app recruiter decisions are not implemented.

The live run uses generated synthetic resumes, not real applicant data. Starting a run can incur
Anthropic charges. Do not repeat runs unnecessarily, and do not present scores as hiring decisions.

## Free-service limitations

Render's free services can sleep after inactivity, so the first request may take 50 seconds or more.
Run history is stored in the container's local `RUNS_DIR` by default and may be lost after a
restart or redeploy. The generated resume dataset and index are rebuilt into the API image, but
run history is not persistent without a persistent disk.

The current workflow ends at `awaiting_review`. The recruiter decision flow remains future work;
see the [demo and grading guide](03-demo-and-grading.md) for the full list of limitations.
