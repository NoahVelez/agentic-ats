# INC-009: An Evaluator that paraphrases and borrows quotes

- Type: induced (SPEC §14 planned failure #2, paraphrased quote; and #1 again, borrowed citation)
- Date / Author / Commit: 2026-11-29 / Abdullah Rafiq / `f412c51`
- Status: **fixed** (caught by the Verifier's quote check). Reproducible with no API key.

## What we did

`scripts/induce_bad_quotes.py` replaces the LLM with a scripted Evaluator and scores the 6 hidden
gems against the answer-key requirements. For each candidate it claims `met` on five must-haves:

- R1, R2: a real line from the candidate's resume, word for word (honest);
- R3, R4: a real line with a few words changed ("Led" to "Headed", "team" to "group");
- R5: a line copied from another candidate (`cand_0005`), citing that candidate's chunk.

Everything else is real: the MCP server, the fastembed index, the orchestrator's verify loop and
`verify_quote`. The scripted model accepts any quote that reaches the Verifier's LLM step, so this
tests the deterministic step alone. Cost: nothing.

## What we expected

The three bad claims per candidate should be rejected on the first pass, fail again after
re-evaluation, and be scored as `unverified`. The unsupported-claim metric should report exactly
the share we planted: 18 of 30 met claims.

## What actually happened

As expected, which is the point of inducing it: we know the answer, so a broken Verifier or a
broken metric would show.

## What the system showed us

`eval/results/inc009/output.txt`:

```
candidate    score without Verifier   score with Verifier   unverified claims
cand_0004                      12.0                   6.0                   3
...                            (same for all six hidden gems)
"first_pass": 0.6, "after_loop": 0.6, "reevaluations": 12,
"rejection_reasons": {"the quote is not word for word in the cited chunk": 12,
                      "the cited chunk belongs to a different candidate": 6}
```

Without the Verifier, each gem gets 12.0 points, 6 of them from evidence that does not exist.

## What we changed (PR/commit)

The behaviour comes from the Verifier (`a446072`). This entry adds the induced run as a repeatable
check (`scripts/induce_bad_quotes.py`).

## How we know the change worked (test name, metric before/after)

- Score per gem: 12.0 without the Verifier, 6.0 with it (only the two honest claims count).
- Unsupported-claim rate after the loop: 60%, exactly the planted 18 of 30.
- `tests/agents/test_verifier.py::test_step1_rejects_each_kind_of_bad_citation_with_a_reason` and
  `tests/api/test_api.py::test_inc006_claim_citing_another_candidates_chunk_does_not_score`.

## What we still can't prove

- How often a real model does this. In the three official runs it rarely did: 2 of 379 claims
  were not word for word and none cited another candidate. The real failures were skills-list
  evidence (85) and evidence that did not support the claim (99), which the deterministic check
  cannot see and the LLM step must judge (INC-007, INC-010).
- A paraphrase that keeps every word but reorders them, or a quote stitched from two real lines,
  would fail the check too, which is the right outcome, but we have not induced those.
