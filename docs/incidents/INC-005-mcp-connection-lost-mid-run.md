# INC-005: MCP connection lost mid-run

- Type: induced (SPEC §14 planned failure #6)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)

## What we did

We replaced the API's MCP client with one that raises `ConnectionError("MCP connection lost
(induced)")` on every `search_candidate` call after the 40th MCP call. That point falls in the
middle of evaluation: Requirements and Search had finished and several evaluations were running. We
used the real API, MCP server and index with a fake LLM; it cost nothing.

## What we expected

SPEC §14 #6 requires that the run fails cleanly, keeps its trace, and shows no partial shortlist as
if it were complete.

## What actually happened

- The run failed cleanly, with status `failed` and an empty shortlist. Its trace ends with
  `stage_failed` (with the tokens spent so far), `run_failed` (`ConnectionError`) and
  `run_finished`, and the trace sums match the run's usage.
- The recruiter-facing error was unhelpful: `Screening run failed. Check the application logs.` It
  was the same text for every non-budget failure, so a recruiter or a demo audience could not tell a
  lost connection from a model error.

## What the system showed us (trace excerpt, run_id, screenshot)

- Before the change, run `run_a417468406ac4539a296d9577e54d797`:
  `error: Screening run failed. Check the application logs.`
- After the change, run `run_e037ba50bb6f45719bc54696a8fb6b88`:

```
error: Screening run failed during evaluating (ConnectionError). Check the application logs.
evaluating  evaluator  stage_failed  tok=6500/10000 $0.0056
evaluating             run_failed    {"error_type": "ConnectionError"}
failed                 run_finished  {"status": "failed", ...}
MCP tool calls attempted: 42
```

## What we changed (PR/commit)

`src/ats/api/__init__.py`: the error for a non-budget failure now names the stage and the exception
type, for example `failed during evaluating (ConnectionError)`. It still leaves out the exception
message, which can contain provider details.

## How we know the change worked (test name, metric before/after)

`tests/api/test_api.py::test_inc005_mcp_connection_lost_mid_run_fails_cleanly` checks that:

- the status is `failed`;
- the error text is exact;
- the shortlist is empty;
- the trace has `run_failed` with `ConnectionError` at `evaluating`;
- the trace token sums match the run.

## What we still can't prove

- We injected the failure at the client's `call_tool`. A real network drop over the HTTP MCP
  transport, or a server crash, may surface as a different exception or as a hang. There is no
  timeout around MCP calls.
- There is no resume. A failed run must be started again from scratch, paying again for the
  Requirements call and every evaluation that had finished.
