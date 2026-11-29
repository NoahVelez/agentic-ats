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
    Eval --> Results[Ranked shortlist and evidence]
    Results --> Review[Awaiting recruiter review]
```

MCP is the tool connection agents use to search and read resumes. RAG means the agents ground
their work in retrieved resume text instead of treating model memory as evidence.

## What works today—and what does not

- **Implemented:** synthetic data, resume indexing and redaction, MCP tools, three agents, a
  screening pipeline, API, dashboard, and public Render deployment. See the
  [deployment guide](04-deployment.md).
- **Not yet implemented:** the Verifier that checks citations before they affect scores; in-app
  approve/reject/closer-look actions; baseline comparison and evaluation report.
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
| Verifier | Planned: check that evidence belongs to the candidate and supports the claim. |

The first three agents run today. The Verifier is planned work, not part of the current live path.

## Start the review

1. [Run it locally](02-run-locally.md).
2. Follow the [demo and grading guide](03-demo-and-grading.md).
3. Use the [hosted deployment guide](04-deployment.md) for the public demo.
4. For the full design, see the [technical specification](../specs/SPEC.md).
