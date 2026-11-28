# Incident log

This is a running record of what broke in the system. Entries are either **discovered** (it broke on
us) or **induced** (we broke it on purpose to find an edge). Each entry uses the template in SPEC
§14.

**Induced entries: 6** (5 fixed, 1 open). The minimum for the final presentation is 4.

| ID | Title | Type | SPEC §14 | Status | Regression test |
|---|---|---|---|---|---|
| [INC-001](INC-001-malformed-evaluator-json.md) | Malformed Evaluator JSON for one candidate failed the whole run | induced (live Claude) | — | fixed | `tests/agents/test_evaluator.py::test_evaluator_retries_once_after_an_invalid_response` and 4 more |
| [INC-002](INC-002-runaway-search.md) | Runaway search — the cap held, but the run hid that search never succeeded | induced | #3 | fixed | `tests/agents/test_search.py::test_search_trace_reports_round_cap_when_pool_never_good_enough` |
| [INC-003](INC-003-failed-evaluation-leaves-tasks-running.md) | A failed evaluation left the other evaluations stuck in the server | induced | — | fixed | `tests/agents/test_orchestrator.py::test_failed_evaluation_cancels_the_other_evaluations` |
| [INC-004](INC-004-run-token-budget-exhausted.md) | Run token budget exhausted mid-evaluation | induced | #3 | fixed | `tests/api/test_api.py::test_run_stops_when_the_token_budget_is_exceeded` |
| [INC-005](INC-005-mcp-connection-lost-mid-run.md) | MCP connection lost mid-run | induced | #6 | fixed | `tests/api/test_api.py::test_inc005_mcp_connection_lost_mid_run_fails_cleanly` |
| [INC-006](INC-006-wrong-candidate-citation.md) | Forged citations are accepted and can rank a candidate first | induced | #1 | **open** (Verifier) | `tests/api/test_api.py::test_inc006_claim_citing_another_candidates_chunk_does_not_score` (strict xfail) |

## How the induced failures were run

- **INC-001** used one real Claude Haiku 5.5 run ($0.029). A launcher wrapped `create_llm_client`
  in that one process and cut the first Evaluator response in half. Nothing in the repo was changed.
- **INC-002 to INC-006** ran against the real FastAPI app, the real MCP server, and the real Chroma
  index (fastembed, 50 resumes). The LLM was a fake that answers in Claude's format, with usage
  modelled on Haiku 5.5. These runs cost nothing and wrote to a scratch runs directory. Each entry's
  regression test reproduces it in CI.

Run IDs in INC-002 to INC-006 refer to those scratch runs, so their trace excerpts are quoted in the
entries.

## Not logged yet

SPEC §14 planned induced failures not yet run:

- **#2 Paraphrased quote:** needs the Verifier and the unsupported-claim rate (SPEC §11).
- **#4 Retrieval miss:** needs recall@k (SPEC §11).
- **#5 PII leak:** the redaction and response filter are Noah's.
- **#7 Prompt injection in a resume:** needs real Claude to be meaningful, costing about $0.002 for
  one evaluation.

Discovered incidents worth writing up:

- FastMCP returned dataclass `Root` objects, which made every live run fail. Fixed in `13fe488`.
- The run stage never advanced past `requirements`.
- A failed run's trace did not add up to its usage. Fixed alongside INC-004.
- Hidden gems are lost at search: 2 of the 6 reached the pool in the latest live run.
