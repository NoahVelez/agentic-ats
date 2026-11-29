# 02 — Run it locally

These steps are for a reviewer using Windows PowerShell from the repository root.

## 1. Install and prepare synthetic data

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
uv run python scripts/generate_data.py --offline
uv run python scripts/ingest.py --offline
```

This creates template resumes and an offline, word-matching index. The generated files and index
stay local; they are not committed.

## 2. Start the API

In the same PowerShell window:

```powershell
$env:EMBEDDING_PROVIDER = "hash"
uv run python -m uvicorn ats.main:app
```

Check `http://localhost:8000/api/health`. A healthy offline setup reports that the vector store is
loaded. The MCP endpoint is `http://localhost:8000/mcp/`.

## 3. Start the dashboard

Open a second PowerShell window in the repository root:

```powershell
$env:EMBEDDING_PROVIDER = "hash"
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`. The offline setup lets you inspect the app and confirm API
connectivity. **It cannot run agentic screening without an LLM provider and key.** The `hash`
embedder is for wiring and tests, not for results or evaluation.

## 4. Optional: run screening with Claude

For a real agentic run, copy `.env.example` to `.env` and set:

```dotenv
EMBEDDING_PROVIDER=fastembed
LLM_PROVIDER=claude
LLM_MODEL=claude-haiku-5-5
LLM_API_KEY=your-Anthropic-key
```

Use your own authorized Anthropic key; do not put it in the repository. The app expects the
provider name `claude` (not `anthropic`). Build the index with the selected embedder:

```powershell
uv run python scripts/ingest.py
```

Then start the API and dashboard as above. The first FastEmbed run downloads the local embedding
model. A live LLM run can incur provider charges; check the configured token and cost budgets
before starting one.

## What to expect

1. The dashboard connects to the API and lists the seeded job.
2. Select the job and start candidate screening.
3. Refresh the run status until the shortlist appears.
4. Expand candidates to see scores, flags, requirement claims, and quoted evidence.
5. The current run ends at `awaiting_review`. There are no in-app recruiter decision controls yet.

For a full walkthrough and an honest checklist of what the demo proves, continue to the
[demo and grading guide](03-demo-and-grading.md).
