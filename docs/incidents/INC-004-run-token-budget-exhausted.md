# INC-004: Run token budget exhausted mid-evaluation

- Type: induced (related to SPEC §14 planned failure #3)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)

## What we did

We set `RUN_TOKEN_BUDGET=20000`. Each fake LLM call uses 3,300 tokens, modelled on Claude Haiku 5.5
and priced with its real price table. So the Requirements call plus 5 evaluations (19,800 tokens)
fit, and the next evaluation crosses the limit. 5 evaluations run at once, so several are in flight
when the budget runs out. We used the real API, MCP server and index; it cost nothing.

Before this work, `RUN_TOKEN_BUDGET` and `RUN_COST_BUDGET_USD` existed in `config.py` but nothing
enforced them.

## What we expected

- The run stops with `status=failed` and a message that names the budget.
- No new LLM call starts once the budget is spent, and evaluations still in flight are cancelled.
- The spend up to the stop is recorded, and the trace adds up to it.

## What actually happened

As expected:

- 7 calls completed and were recorded: 23,100 tokens and $0.0079. The overshoot was 3,100 tokens,
  exactly one call: the call that crossed the line had already been paid for.
- 3 more calls were in flight and were cancelled before returning. No call started after the stop.
- No shortlist was saved, and the recruiter sees the budget message, not a generic error.

## What the system showed us (trace excerpt, run_id, screenshot)

Run `run_2d3bd7627f5e4d8f9daed6dbb4a7c071`:

```
error: Run stopped: token budget exceeded (23,100 of 20,000 tokens).
evaluating  evaluator  stage_failed     tok=7800/12000 $0.0068
evaluating             budget_exceeded  {"reason": "budget_exceeded", "message": "Run stopped: token budget exceeded (23,100 of 20,000 tokens)."}
failed                 run_finished     {"status": "failed", "run_tokens_in": 9100, "run_tokens_out": 14000, "run_cost_usd": 0.00791}
trace tokens_in sum 9100 == run 9100: True
```

## What we changed (PR/commit)

- `src/ats/llm.py`: `BudgetedLLMClient` checks both budgets before and after every call.
  `BudgetExceededError` stops the run. Usage from before a clarification pause counts toward the
  budget. `OpenAICompatibleClient` now counts tokens, so the token budget also works for Groq and
  OpenAI.
- `src/ats/api/__init__.py`: every run's client is wrapped in the budget, and a budget stop gets its
  own message and a `budget_exceeded` trace event.
- `src/ats/orchestrator.py`: in-flight evaluations are cancelled on failure (see INC-003). A failed
  stage writes `stage_failed` with its tokens, so a failed run's trace still adds up.

## How we know the change worked (test name, metric before/after)

- `tests/agents/test_requirements.py`:
  - `test_budgeted_client_stops_after_the_call_that_exceeds_the_token_budget`
  - `test_budgeted_client_counts_usage_from_before_a_clarification_pause`
  - `test_budgeted_client_enforces_the_cost_budget`
- `tests/api/test_api.py`:
  - `test_run_stops_when_the_token_budget_is_exceeded`: exactly 2 calls, and the trace sums match.
  - `test_run_stops_when_the_cost_budget_is_exceeded`: exactly 1 call.
- With the budget check disabled, 5 of these tests fail.

## What we still can't prove

- The overshoot is not bounded by a fixed number of tokens. It is one call plus whatever was in
  flight (up to `EVAL_CONCURRENCY` calls).
- Whether Anthropic bills for the cancelled in-flight requests. If it does, the real bill is higher
  than `usage` shows.
- The cost budget only works for models in the price table (Claude). For Groq and OpenAI, cost is
  recorded as $0 and only the token budget applies.
- The `.env` model is `claude-sonnet-4-6`, estimated at about $0.79 a run against the $1.00 default
  budget. We have not measured a Sonnet 4.6 run, so a long run might hit the budget.
