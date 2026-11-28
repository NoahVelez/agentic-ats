# INC-002: Runaway search — the cap held, but the run hid that search never succeeded

- Type: induced (SPEC §14 planned failure #3)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)

## What we did

We set `STRONG_HIT=1.0`. A chunk would need cosine similarity 1.0 to count as a strong hit, so the
Search agent's stop condition (10–20 candidates with a strong hit) can never be met. We ran the full
pipeline with the real API, MCP server and Chroma index (fastembed, 50 resumes) and a fake LLM that
answers like Claude, so the run cost nothing.

## What we expected

- The search loop stops at `MAX_SEARCH_ROUNDS = 3`. Each round is bounded by `MAX_SEARCH_QUERIES = 10`
  and `MAX_POOL_SIZE = 20`.
- Someone reading the run can tell that search stopped because it hit the cap, not because the pool
  was good enough.

## What actually happened

- The cap held: exactly 3 rounds, each deciding to broaden, then the pool was capped at 20.
- But the run looked completely normal. It went on to evaluate all 20 candidates and reached
  `awaiting_review`, spending the full evaluation cost on a pool with **0** strong candidates.
- Nothing in the run state or the trace said why search stopped. The trace only showed how many
  candidates each round found.

## What the system showed us (trace excerpt, run_id, screenshot)

Before the change, `run_683a1eab3ec0452faa8a0743a837171a`:

```
searching  search  search_round     r=1  {"candidates": 16}
searching  search  search_round     r=2  {"candidates": 23}
searching  search  search_round     r=3  {"candidates": 18}
searching  search  agent_completed       {"rounds": 3, "candidate_ids": "20 ids"}
...
awaiting_review    run_finished          {"status": "awaiting_review", ...}
```

After the change, `run_163e51573c484935be9a7c7701371d50`:

```
searching  search  search_round     r=1  {"candidates_this_round": 16, "pool_size": 16, "strong_candidates": 0, "decision": "broaden"}
searching  search  search_round     r=2  {"candidates_this_round": 23, "pool_size": 20, "strong_candidates": 0, "decision": "broaden"}
searching  search  search_round     r=3  {"candidates_this_round": 18, "pool_size": 20, "strong_candidates": 0, "decision": "round_cap"}
searching  search  agent_completed       {"rounds": 3, "stop_reason": "round_cap", "strong_candidates": 0, ...}
```

With the calibrated threshold (`STRONG_HIT=0.522`), the same job stops after round 1 with
`"stop_reason": "enough_strong_candidates", "strong_candidates": 16`.

## What we changed (PR/commit)

- `src/ats/agents/search.py`: the previously unused `trace` parameter of `run_search_agent` is now a
  per-round callback. Each round reports its queries, the candidates it found, the pool size, the
  number of strong candidates, and its decision: `broaden`, `narrow`, `enough_strong_candidates` or
  `round_cap`.
- `src/ats/orchestrator.py`: writes those rounds to the trace as they happen. Before, they were
  reconstructed afterwards. The Search `agent_completed` event now carries `stop_reason` and
  `strong_candidates`.

## How we know the change worked (test name, metric before/after)

- `tests/agents/test_search.py`:
  - `test_search_trace_reports_round_cap_when_pool_never_good_enough`: decisions `broaden`,
    `broaden`, `round_cap`.
  - `test_search_trace_reports_enough_strong_candidates`
  - The existing `test_search_stops_after_maximum_three_rounds` (the cap itself).
- `tests/api/test_api.py::test_screening_run_saves_a_trace_whose_usage_matches_the_run`: rounds are
  numbered 1..n and never exceed the cap.

## What we still can't prove

- Whether the run should evaluate a pool that hit `round_cap` at all. It currently spends the full
  evaluation budget on it. That is a product decision for the team.
- The recruiter does not see `stop_reason`; only the trace does. `RunState` has no field for it, and
  `RunState` is in Noah's `models.py`.
- The budget cannot stop search, because search makes no LLM calls. Only the round, query and pool
  caps bound it.
