# 03 — Demo and grading guide

This guide helps a reviewer see the intended behavior, verify the assignment requirements, and
distinguish completed work from planned work.

## A short demo

### Before presenting

- Open the [hosted dashboard](https://agentic-ats-dashboard.onrender.com). Free services can take
  50 seconds or more to wake up; allow time for a cold start.
- The dashboard's two-candidate sample is illustrative. For a live run, use the passcode and
  confirm Claude access and available API budget first. See the [deployment guide](04-deployment.md).
- Keep the demo on synthetic resumes only.

### Walkthrough

1. **State the problem:** keyword search can miss a qualified resume that describes experience
   differently, and can overvalue resumes that merely repeat job keywords.
2. **Show the selected job description** in the dashboard.
3. **Show the illustrative sample**, then distinguish it from generated synthetic resumes used by a
   live run.
4. **Start one live screening run** if API access and budget are available. Explain that separate
   agents handle requirements, search, and evaluation, while MCP tools retrieve resume information.
5. **Show the ranked shortlist.** Expand a candidate to show requirement claims, quoted resume
   evidence, scores, and any flags.
6. **Be clear about the handoff:** the run reaches `awaiting_review`; a recruiter is expected to
   make the final decision. The current dashboard does not save approve/reject decisions.
7. **Show the incident log** and one or two regression tests to demonstrate how failures were
   investigated and fixed.
8. **Show the evaluation** ([eval/README.md](../../eval/README.md)): the cases and thresholds set
   before the run, the baselines next to the agents, and the misses (search recall, INC-008).
9. **Name the remaining limits:** in-app review actions, search recall, and baseline run modes in
   the API are not complete.

```mermaid
flowchart LR
    A[Choose job] --> B[Start screening]
    B --> C[Requirements and search]
    C --> D[Evaluate candidates]
    D --> V[Verify claims]
    V -->|Rejected claims| D
    V --> E[Review ranked shortlist and evidence]
    E --> F[Recruiter decides outside the current app]
```

## Assignment requirements checklist

The source is the course [project requirements](../specs/project_requirements.md).

| Requirement | Evidence to show | Current status |
|---|---|---|
| Multi-agent system | Requirements, Search, Evaluator, and Verifier agents working together. | **Demonstrated locally and in the hosted synthetic run.** |
| At least one enrichment | MCP resume tools and RAG over the indexed synthetic resumes. | **Implemented.** |
| Working UI | Streamlit dashboard connected to the API. | **Hosted and demonstrated.** |
| Public hosting and live URL | Public API and dashboard URLs. | **Deployed.** [Dashboard](https://agentic-ats-dashboard.onrender.com) · [API health](https://agentic-ats-api.onrender.com/api/health). |
| GitHub repo and secrets discipline | `.env.example`, ignored local `.env`, and committed source/docs. | **In place; keep keys out of commits and screenshots.** |
| Incident log | At least four induced incidents, expected vs. actual behavior, fixes, and regression evidence. | **Ten entries (eight induced); INC-008 open.** See the [incident index](../incidents/README.md). |
| Teamwork | Ownership in the spec and collaboration in the repository history. | **Show the ownership table and relevant commits if asked.** |
| Explain what works and what fails | A truthful demo plus known limitations. | **Required for a strong defense; use this guide's unfinished-work list.** |

## Good questions to be ready for

- **Why agents instead of one model call?** Requirements, retrieval, and evaluation are separate
  jobs with different inputs and outputs.
- **Why MCP and RAG?** Agents retrieve candidate-specific resume text through tools; their evidence
  can be shown to the reviewer.
- **Does the agent choose who gets hired?** No. It ranks a shortlist; the recruiter makes the final
  decision.
- **Are citations verified today?** Yes, in the pipeline: every met or partial claim is checked by
  the Verifier, and claims that still fail after re-evaluation score zero (`unverified`). An LLM
  judge can still be persuaded by misleading text. The deterministic checks catch the planted
  prompt-injection wording in INC-010; do not claim immunity to all prompt-injection attempts. The
  hosted demo includes the Verifier (deployed at `a92fc74`).
- **Has the system beaten the baselines?** Partly. With the true requirements, the Evaluator and
  Verifier rank all 6 hidden gems in and all 6 keyword stuffers out, ahead of both baselines. End to
  end, search returns only about half the planted fits, so the embedding baseline still wins on
  hidden-gem recall. See [eval/README.md](../../eval/README.md).
- **Is it hosted publicly?** Yes. The [dashboard](https://agentic-ats-dashboard.onrender.com) and
  [API health endpoint](https://agentic-ats-api.onrender.com/api/health) are hosted on Render.

For the full design and planned workflow, see the [technical specification](../specs/SPEC.md).
