# INC-001: Malformed Evaluator JSON for one candidate failed the whole run

- Type: induced (reproducing a discovered failure)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)

## What we did

An earlier live run, `run_bdb9ee41469042f1845f2fbe6212f29d` (Claude Haiku 5.5), failed during
evaluation. For one candidate, Claude left the `chunk_id` key out of a claim. `Claim` requires the
key to be present (it can be `null`), so validation failed:

```
ValueError: Invalid Evaluator output: 1 validation error for CandidateEvaluation
claims.2.chunk_id
  Field required [type=missing, input_value={'requirement_id': 'R3', ...I experience is shown."}, ...]
```

After the fix below, we broke the Evaluator on purpose during a real end-to-end run. We started the
API with Claude Haiku 5.5 from a launcher that wraps `create_llm_client` for that one process. The
launcher cut the **first real Evaluator response in half** before the Evaluator saw it. Everything
else in the run was unmodified: real Claude, real MCP server, real index.

## What we expected

- The broken response is rejected and that candidate alone is retried, at most once.
- The retry goes to real Claude and produces a valid evaluation.
- The run completes, every candidate in the pool is evaluated, and the wasted call's tokens are
  counted in the run's usage and the trace.

## What actually happened

As expected. Run `run_1c866c493cd748af9b9820c96a06f7f3` reached `awaiting_review` in about 51 s:

- 20 of 20 candidates were evaluated, with 140 claims; all 87 met or partial claims cite a quote and
  a chunk from the right candidate.
- `cand_0045` (a planted keyword stuffer) was rejected on attempt 1, retried, and then correctly
  flagged `missing_must_have` (rank 18, score 1.0). Its evaluation took 11.5 s against a median of
  9.2 s.
- Usage was 67,967 input and 44,576 output tokens, **$0.029085**. The trace sums match these
  exactly, and the extra call is included.

Before the fix, the same failure (run `run_bdb9…`) discarded 17 finished evaluations, about $0.025,
and the recruiter saw only a generic error.

## What the system showed us (trace excerpt, run_id, screenshot)

Server log, run `run_1c866c493cd748af9b9820c96a06f7f3`:

```
FAULT: cut real response for cand_0045 from 2795 to 1397 chars (call 2)
Evaluator response for cand_0045 was invalid (attempt 1 of 2): Evaluator returned invalid JSON: Unterminated string starting at: line 30 column 20 (char 1377)
FAULT: retry call sent to real Claude (call 7)
```

`runs/run_1c866c493cd748af9b9820c96a06f7f3/trace.jsonl`:

```json
{"stage": "evaluating", "agent": "evaluator", "event": "candidate_evaluated", "input": {"candidate_id": "cand_0045"}, "output": {"met": 0, "partial": 1, "missing": 6, "unverified": 0}, "latency_ms": 11525}
{"stage": "evaluating", "agent": "evaluator", "event": "stage_completed", "output": {"candidates": 20}, "tokens_in": 66628, "tokens_out": 42696, "cost_usd": 0.0280108}
{"stage": "awaiting_review", "event": "run_finished", "output": {"status": "awaiting_review", "run_tokens_in": 67967, "run_tokens_out": 44576, "run_cost_usd": 0.0290847}}
```

## What we changed (PR/commit)

In `src/ats/agents/evaluator.py`. `src/ats/models.py` (Noah's) is unchanged.

- `_fill_omitted_evidence_fields`: a claim that leaves out `quote` or `chunk_id` gets `null` for it.
  This adds no evidence. A met or partial claim without both is still rejected, and a missing claim
  with evidence is still rejected.
- `MAX_EVALUATOR_ATTEMPTS = 2`: an invalid response is retried once, for that candidate only, and the
  retry prompt includes the rejection reason. Truncation, refusals, budget stops and MCP errors are
  not retried. A second invalid response still fails the run, so a broken prompt cannot loop.

## How we know the change worked (test name, metric before/after)

- `tests/agents/test_evaluator.py`:
  - `test_evaluator_accepts_missing_claim_that_omits_quote_and_chunk_id`, which uses the shape seen
    live. With the fix disabled, it fails.
  - `test_evaluator_still_rejects_met_or_partial_claim_that_omits_evidence` (6 cases)
  - `test_evaluator_retries_once_after_an_invalid_response`
  - `test_evaluator_retry_is_bounded`
  - `test_evaluator_does_not_retry_errors_raised_by_the_llm_client`
- Live, before and after the fix:
  - Before: `run_bdb9…`, failed with 17 of 19 evaluated.
  - After: `run_1c866…`, completed with 20 of 20, recovering from the induced fault.

## What we still can't prove

- How often Claude produces malformed output on its own. The two later live runs had 0 natural
  retries, so we have no rate.
- Whether one retry is enough when the model fails the same way twice in a row. We only tested a
  single injected fault.
- The retry checks only that the JSON is well formed and complete. It does not check that the quote
  really appears in the cited chunk; that is the Verifier's job (see INC-006).
