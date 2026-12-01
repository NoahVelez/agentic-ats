# Agentic ATS: presentation walkthrough

## Deployed frontend and backend flow

The dashboard and API are separate Render services. MCP is exposed by the API service; it is not a
third deployed service.

```mermaid
flowchart LR
    Reviewer[Reviewer] --> UI
    Inspector[MCP Inspector]

    subgraph Frontend["Render dashboard service"]
        UI["Streamlit dashboard<br/>agentic-ats-dashboard.onrender.com"]
    end

    subgraph Backend["Render API service: Uvicorn + FastAPI"]
        REST["REST API<br/>/api/*"]
        Run["Background run task"]
        Agents["Orchestrator + agents"]
        MCP["FastMCP tools and resources"]
        Chroma[("Chroma resume index")]
        RunData[("Run state and JSONL traces")]

        REST -->|POST /api/runs| Run
        Run --> Agents
        Agents -->|In-process MCP client| MCP
        MCP --> Chroma
        Agents --> RunData
        REST <-->|Read/write run state| RunData
        MCP -->|Trace resource| RunData
    end

    UI <-->|HTTPS REST requests| REST
    Inspector -->|HTTPS Streamable HTTP /mcp/| MCP
```

- The dashboard loads jobs and submits screening runs through the REST API, then polls for status
  and results.
- FastAPI starts the run in a background task. The agents call the MCP tools in-process to search
  Chroma and retrieve resume evidence.
- The same backend also mounts those MCP tools and trace resources at `/mcp/`, so Inspector can
  connect directly to the API service.

## Component workflow

```mermaid
flowchart LR
    Seed[Job seed] --> Generator[Synthetic data generator]
    Generator --> Profiles[Candidate resumes]
    Generator --> AnswerKey[Code-controlled answer key]
    Profiles --> Ingest[Chunk, redact, embed]
    AnswerKey -. proof validation .-> Ingest
    Ingest --> Chroma[Chroma vector store]

    Orchestrator[Orchestrator] --> Requirements[Requirements agent]
    Requirements --> Search[Search agent]
    Search --> MCP[MCP resume tools]
    MCP --> Chroma
    Chroma --> MCP
    MCP --> Evaluator[Evaluator agent]
    Evaluator --> Verifier[Verifier]
    Verifier -->|Rejected claims| Evaluator
    Verifier --> API[FastAPI]
    API --> UI[Streamlit dashboard]
    UI --> Shortlist[Ranked shortlist for review]

    Baselines[BM25 and whole-resume embedding baselines] --> Evaluation[Standalone evaluation]
    AnswerKey --> Evaluation
    Orchestrator --> Evaluation

    classDef noah fill:#dbeafe,stroke:#2563eb,color:#172554,stroke-width:2px;
    classDef sairamya fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px;
    classDef abdullah fill:#f3e8ff,stroke:#9333ea,color:#581c87,stroke-width:2px;

    class Seed,Generator,Profiles,AnswerKey,Ingest,Chroma,MCP,Baselines noah;
    class Orchestrator,Requirements,Search,Evaluator,API,UI,Shortlist sairamya;
    class Verifier,Evaluation abdullah;
```

**Color key:** blue = Noah; green = Sairamya; purple = Abdullah.

### Walk the chart block by block

Follow these bullets in order, moving left to right across the chart:

1. **Job seed (Noah):** defines the job and its requirements for the generated example.
2. **Synthetic data generator (Noah):** creates candidate facts and resume content from the seed.
3. **Candidate resumes (Noah):** are synthetic profiles, not real applicant records.
4. **Code-controlled answer key (Noah):** records the expected candidate facts for evaluation.
   The agents do not receive this answer key.
5. **Chunk, redact, embed (Noah):** splits resumes into searchable sections, removes personal
   details, and creates embeddings. The answer key is used to validate planted proof, not indexed
   as agent evidence.
6. **Chroma vector store (Noah):** stores the resume chunks and metadata so the system can retrieve
   relevant evidence.
7. **Orchestrator (Sairamya):** runs the screening stages and coordinates the agents.
8. **Requirements agent (Sairamya):** turns the job description into requirements and can ask for
   clarification.
9. **Search agent (Sairamya):** creates searches for candidates who may meet those requirements.
10. **MCP resume tools (Noah):** give agents a controlled way to search Chroma and fetch
    candidate-specific chunks and quote checks.
11. **Evaluator agent (Sairamya):** assesses each candidate against the requirements and returns
    claims supported by resume evidence.
12. **Verifier (Abdullah):** checks quote identity and exact text in code, then asks an LLM whether
    the evidence supports the claim. Rejected claims go back to the Evaluator.
13. **FastAPI (Sairamya):** accepts run requests and serves run progress and results to the UI.
14. **Streamlit dashboard (Sairamya):** lets the reviewer choose a job, start a run, and inspect
    the returned results.
15. **Ranked shortlist for review (Sairamya):** presents candidates and evidence. The run ends at
    `awaiting_review`; the dashboard does not record a hiring decision.
16. **BM25 and whole-resume embedding baselines (Noah):** provide simpler rankings for comparison;
    they are not API screening modes.
17. **Standalone evaluation (Abdullah):** compares the agentic pipeline and baselines against the
    answer key and reports metrics. The latest official result met 3 of 8 thresholds.
