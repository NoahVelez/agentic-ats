# INC-003: A failed evaluation left the other evaluations stuck in the server

- Type: induced
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)

## What we did

We made the first candidate's Evaluator output invalid twice, so the retry is used up and that
evaluation fails. At that moment other evaluations are still running (`EVAL_CONCURRENCY = 5`) or
waiting for a slot. We used the real API, MCP server and index with a fake LLM that takes 0.2 s per
call.

After the run failed, we kept the event loop alive for 5 s, as a long-running uvicorn server would,
and counted LLM calls, MCP calls and pending tasks. We ran this twice: once with the original
`evaluate_candidates` (plain `asyncio.gather`) and once with the current one.

## What we expected

`asyncio.gather` does not cancel the other tasks when one fails. So we expected the remaining
evaluations to keep calling the LLM after the run was already marked `failed`, spending money on
results nobody would see.

## What actually happened

The expected leak did not happen, but a different one did:

| | Original `gather` | Current (explicit cancel) |
|---|---|---|
| LLM calls after the run failed (5 s) | 0 | 0 |
| MCP calls after the run failed | 0 | 0 |
| Evaluation tasks still pending 5 s later | **11** | **0** |

When the run failed, its MCP client session closed. The leftover evaluations then waited on that
closed session indefinitely: they neither spent money nor finished. In a long-running server, every
failed run would leave tasks like these behind until the process restarts.

## What the system showed us (trace excerpt, run_id, screenshot)

- Original code, `run_8d05698efe634845be96e6fa51e3fda1`:
  `tasks still pending 5s after the run failed: 11 ['old.<locals>.one']`
- Current code, `run_30c8aa1196d9437da0747832f434ef26`:
  `tasks still pending 5s after the run failed: 0 []`

Both runs show the same trace:

```
evaluating  evaluator  stage_failed  tok=7800/12000 $0.0068
evaluating             run_failed    {"error_type": "ValueError"}
failed                 run_finished  {"status": "failed", ...}
```

## What we changed (PR/commit)

`src/ats/orchestrator.py`, `evaluate_candidates`: if any evaluation fails, the rest are cancelled
and awaited before the error is raised. This was added earlier the same day as part of the run
budget work (INC-004). This incident is the first time it was measured.

## How we know the change worked (test name, metric before/after)

- `tests/agents/test_orchestrator.py::test_failed_evaluation_cancels_the_other_evaluations`: every
  evaluation that started is cancelled, the rest never start, and no task is left pending. With the
  cancel loop removed, this test fails (it hits the 5 s timeout).
- Pending tasks after a failed run: 11 before the change, 0 after.

## What we still can't prove

- That the HTTP MCP transport behaves like the in-process one. There, the leftover tasks might fail
  rather than wait.
- Whether Anthropic bills for a request whose client is cancelled mid-response. If it does, cancelled
  calls cost money that `usage` does not record.
