# 03 — Demo and grading guide

This guide helps a reviewer see the intended behavior, verify the assignment requirements, and
distinguish completed work from planned work.

## A short demo

### Before presenting

- Start the API and dashboard using [the local run guide](02-run-locally.md).
- For a fresh agentic run, confirm Claude settings and available API budget first.
- Keep the demo on synthetic resumes only.

### Walkthrough

1. **State the problem:** keyword search can miss a qualified resume that describes experience
   differently, and can overvalue resumes that merely repeat job keywords.
2. **Show the selected job description** in the dashboard.
3. **Start a screening run.** Explain that separate agents handle requirements, search, and
   evaluation, while MCP tools retrieve resume information.
4. **Show the ranked shortlist.** Expand a candidate to show requirement claims, quoted resume
   evidence, scores, and any flags.
5. **Be clear about the handoff:** the run reaches `awaiting_review`; a recruiter is expected to
   make the final decision. The current dashboard does not save approve/reject decisions.
6. **Show the incident log** and one or two regression tests to demonstrate how failures were
   investigated and fixed.
7. **Name the remaining limits:** citation verification, in-app review actions, baseline comparison,
   evaluation metrics, and public deployment are not complete.

```mermaid
flowchart LR
    A[Choose job] --> B[Start screening]
    B --> C[Requirements and search]
    C --> D[Evaluate candidates]
    D --> E[Review ranked shortlist and evidence]
    E --> F[Recruiter decides outside the current app]
```

## Assignment requirements checklist

The source is the course [project requirements](../specs/project_requirements.md).

| Requirement | Evidence to show | Current status |
|---|---|---|
| Multi-agent system | Requirements, Search, and Evaluator agents working together. | **Demonstrated locally.** |
| At least one enrichment | MCP resume tools and RAG over the indexed synthetic resumes. | **Implemented.** |
| Working UI | Streamlit dashboard connected to the API. | **Demonstrated locally.** |
| Public hosting and live URL | Public API and dashboard URLs. | **Not done yet.** Do not present localhost as public hosting. |
| GitHub repo and secrets discipline | `.env.example`, ignored local `.env`, and committed source/docs. | **In place; keep keys out of commits and screenshots.** |
| Incident log | At least four induced incidents, expected vs. actual behavior, fixes, and regression evidence. | **Six induced entries are logged; five fixed, one open.** See the [incident index](../incidents/README.md). |
| Teamwork | Ownership in the spec and collaboration in the repository history. | **Show the ownership table and relevant commits if asked.** |
| Explain what works and what fails | A truthful demo plus known limitations. | **Required for a strong defense; use this guide's unfinished-work list.** |

## Good questions to be ready for

- **Why agents instead of one model call?** Requirements, retrieval, and evaluation are separate
  jobs with different inputs and outputs.
- **Why MCP and RAG?** Agents retrieve candidate-specific resume text through tools; their evidence
  can be shown to the reviewer.
- **Does the agent choose who gets hired?** No. It ranks a shortlist; the recruiter makes the final
  decision.
- **Are citations verified today?** Not end to end. The quote-checking MCP tool exists, but the
  Verifier is not wired into the screening pipeline. Do not claim that every displayed claim has
  passed verification.
- **Has the system beaten the baselines?** Not established yet. The evaluation runner and comparison
  report are outstanding.
- **Is it hosted publicly?** Not yet. Public hosting is a course requirement and remains open work.

For the full design and planned workflow, see the [technical specification](../specs/SPEC.md).
