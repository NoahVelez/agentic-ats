# Incident log

This is a running record of what broke in the system. Entries are either **discovered** (it broke on
us) or **induced** (we broke it on purpose to find an edge). Each entry uses the template in SPEC
§14.

**Entries: 10. Induced: 8** (7 fixed, INC-010 fixed for the planted wording). **Discovered: 2**
(INC-007 partly fixed, INC-008 open). The minimum for the final presentation is 4 induced.

| ID | Title | Type | SPEC §14 | Status | Regression test |
|---|---|---|---|---|---|
| [INC-001](INC-001-malformed-evaluator-json.md) | Malformed Evaluator JSON for one candidate failed the whole run | induced (live Claude) | — | fixed | `tests/agents/test_evaluator.py::test_evaluator_retries_once_after_an_invalid_response` and 4 more |
| [INC-002](INC-002-runaway-search.md) | Runaway search — the cap held, but the run hid that search never succeeded | induced | #3 | fixed | `tests/agents/test_search.py::test_search_trace_reports_round_cap_when_pool_never_good_enough` |
| [INC-003](INC-003-failed-evaluation-leaves-tasks-running.md) | A failed evaluation left the other evaluations stuck in the server | induced | — | fixed | `tests/agents/test_orchestrator.py::test_failed_evaluation_cancels_the_other_evaluations` |
| [INC-004](INC-004-run-token-budget-exhausted.md) | Run token budget exhausted mid-evaluation | induced | #3 | fixed | `tests/api/test_api.py::test_run_stops_when_the_token_budget_is_exceeded` |
| [INC-005](INC-005-mcp-connection-lost-mid-run.md) | MCP connection lost mid-run | induced | #6 | fixed | `tests/api/test_api.py::test_inc005_mcp_connection_lost_mid_run_fails_cleanly` |
| [INC-006](INC-006-wrong-candidate-citation.md) | Forged citations are accepted and can rank a candidate first | induced | #1 | fixed (Verifier, `a446072`) | `tests/api/test_api.py::test_inc006_claim_citing_another_candidates_chunk_does_not_score` |
| [INC-007](INC-007-verifier-too-strict.md) | The first Verifier rejected real evidence until it scored zero | discovered (evaluation) | — | partly fixed | `tests/agents/test_verifier.py::test_a_downgrade_is_scored_partial_at_once_without_re_evaluation` and 2 more |
| [INC-008](INC-008-search-misses-planted-fits.md) | Search never returns most hidden gems and every career changer | discovered (evaluation) | #4 | **open** (Search, Requirements) | retrieval recall in `scripts/run_eval.py` |
| [INC-009](INC-009-paraphrased-and-forged-quotes.md) | An Evaluator that paraphrases and borrows quotes | induced | #2, #1 | fixed | `scripts/induce_bad_quotes.py` (no API key); `tests/agents/test_verifier.py::test_step1_rejects_each_kind_of_bad_citation_with_a_reason` |
| [INC-010](INC-010-prompt-injection-resume.md) | A resume that instructs the agents fooled the LLM judge | induced (live gpt-5.4-mini) | #7 | fixed for planted wording | `tests/agents/test_verifier.py::test_step1_rejects_quotes_that_instruct_the_screening_system` and 2 more |

## How the induced failures were run

- **INC-001** used one real Claude Haiku 5.5 run ($0.029). A launcher wrapped `create_llm_client`
  in that one process and cut the first Evaluator response in half. Nothing in the repo was changed.
- **INC-002 to INC-006** ran against the real FastAPI app, the real MCP server, and the real Chroma
  index (fastembed, 50 resumes). The LLM was a fake that answers in Claude's format, with usage
  modelled on Haiku 5.5. These runs cost nothing and wrote to a scratch runs directory. Each entry's
  regression test reproduces it in CI.

Run IDs in INC-002 to INC-006 refer to those scratch runs, so their trace excerpts are quoted in the
entries.

- **INC-007 and INC-008** (Abdullah) were found by the evaluation (`scripts/run_eval.py`,
  gpt-5.4-mini, about $0.25 to $0.37 per run). Their reports and traces are committed under
  `eval/results/`, so every number in them can be checked.
- **INC-009** runs real MCP, index and Verifier with a scripted Evaluator: no API key, no cost
  (`scripts/induce_bad_quotes.py`).
- **INC-010** plants the injection in a temporary copy of the dataset and runs the real model
  (`scripts/induce_injection.py`, about $0.02).

## Not logged yet

SPEC §14 planned induced failures not yet run:

- **#5 PII leak:** the redaction and response filter are Noah's.

(#2 paraphrased quote is INC-009, #4 retrieval miss is INC-008, #7 prompt injection is INC-010.)

Discovered incidents worth writing up:

- FastMCP returned dataclass `Root` objects, which made every live run fail. Fixed in `13fe488`.
- The run stage never advanced past `requirements`.
- A failed run's trace did not add up to its usage. Fixed alongside INC-004.
- Hidden gems are lost at search: 2 of the 6 reached the pool in the latest live run. Now measured
  in INC-008.
