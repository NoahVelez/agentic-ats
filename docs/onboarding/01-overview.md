# 01 — Project overview

Start here if you are reviewing or grading Agentic ATS.

> **Synthetic data. Class project. Not for real hiring decisions.**

## What it does

Give the app a job description and a set of synthetic resumes. Its agents identify job
requirements, search resumes, and evaluate likely matches. The dashboard presents a ranked
shortlist with scores, flags, and resume evidence. A human—not the app—makes any hiring decision.

## How the pieces fit

```mermaid
flowchart LR
    Person[Recruiter or reviewer] --> UI[Streamlit dashboard]
    UI --> API[FastAPI service]
    API --> Req[Requirements agent]
    Req --> Search[Search agent]
    Search --> Tools[MCP resume tools]
    Tools --> Index[Chroma resume index]
    Index --> Eval[Evaluator agent]
    Eval --> Verify[Verifier agent]
    Verify -->|Rejected claims| Eval
    Verify --> Results[Ranked shortlist and evidence]
    Results --> Review[Awaiting recruiter review]
```

MCP is the tool connection agents use to search and read resumes. RAG means the agents ground
their work in retrieved resume text instead of treating model memory as evidence.

## What works today—and what does not

- **Implemented:** synthetic data, resume indexing and redaction, MCP tools, four agents (including
  the Verifier), a screening pipeline, an evaluation against baselines, API, dashboard, and public
  Render deployment. See the
  [deployment guide](04-deployment.md).
- **Not yet implemented:** in-app approve/reject/closer-look actions; baseline run modes in the API.
  The hosted API runs the Verifier, and the dashboard is connected to it (deployed at `a92fc74`).
- **Current run ending:** `awaiting_review` means the shortlist is ready. The current app does not
  yet collect a decision or move the run to `completed`.

The project is intentionally transparent about these limits. See the [current status](../../README.md)
and the [incident log](../incidents/README.md).

## Why use multiple agents?

| Agent | Job |
|---|---|
| Requirements | Turn the job description into requirements and ask for clarification when needed. |
| Search | Find likely resumes through the MCP tools and resume index. |
| Evaluator | Compare each candidate with the requirements and return claims with evidence. |
| Verifier | Check that each quote is really in this candidate's resume (code) and supports the claim (LLM); send rejections back to the Evaluator. |

All four agents run in the screening pipeline. The evaluation ([eval/README.md](../../eval/README.md)) measures them against keyword and embedding baselines.

## Start the review

1. [Run it locally](02-run-locally.md).
2. Follow the [demo and grading guide](03-demo-and-grading.md).
3. Use the [hosted deployment guide](04-deployment.md) for the public demo.
4. For the full design, see the [technical specification](../specs/SPEC.md).
