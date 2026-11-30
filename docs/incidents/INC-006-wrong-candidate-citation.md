# INC-006: Forged citations are accepted and can rank a candidate first — FIXED

- Type: induced (SPEC §14 planned failure #1)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)
- Status: **fixed** in `a446072` by the Verifier agent (SPEC §4.4, Abdullah Rafiq). Originally
  blocked on the Verifier; see the follow-up at the end.

## What we did

The fake LLM evaluated the first candidate honestly. For the second candidate, it returned two forged
`met` claims:

1. **R2** quotes the first candidate's real text and cites that candidate's chunk
   (`cand_0035:summary:0`).
2. **R3** quotes "Built 40 executive dashboards in Tableau", which does not appear in the resume,
   and cites the candidate's own `experience:0` chunk.

We used the real API, MCP server and index; it cost nothing.

## What we expected

The proposal promises that "the Verifier rejects any citation whose candidate ID doesn't match" and
that "code checks the quote appears verbatim". Both forged claims should be rejected, or downgraded
to `unverified`, and kept out of the score.

## What actually happened

Both forged claims were accepted. The candidate (`cand_0046`) scored 8.0 out of a possible 8.0 and
was ranked **#1** in the shortlist. The Evaluator only checks that met and partial claims have *a*
quote and *a* chunk ID. Nothing checks that the chunk belongs to the candidate or that the quote is
in it.

Noah's `verify_quote` MCP tool (`src/ats/rag/quotes.py`) already makes both checks, but nothing in
the pipeline calls it. The Verifier agent does not exist yet.

## What the system showed us (trace excerpt, run_id, screenshot)

Run `run_de70f30cc99745c9b96c476d8a86385d`:

```
victim cand_0035 | thief cand_0046 -> rank 1 score 8.0 flags []
  R1 met  chunk=cand_0046:summary:0     quote='Detail-oriented coordinator with 5 years in office administr'
  R2 met  chunk=cand_0035:summary:0     quote='Organized administrative professional with 6 years of experi'
  R3 met  chunk=cand_0046:experience:0  quote='Built 40 executive dashboards in Tableau'
```

## What we changed (PR/commit)

No fix yet. Checking citations is the Verifier's job (SPEC §4.4 step 1), and the Verifier is owned
by Abdullah, so we did not build a separate check in the Evaluator. We added a test that will start
passing once the Verifier is in place.

## How we know the change worked (test name, metric before/after)

`tests/api/test_api.py::test_inc006_claim_citing_another_candidates_chunk_does_not_score` is marked
`xfail(strict=True)`. It currently fails on its score assertion: every candidate gets R1's full
weight from a forged citation. When the Verifier lands, the test will start passing. Because the
marker is strict, pytest will then report an error until the marker is removed, so the fix cannot go
unnoticed.

## What we still can't prove

- How often real Claude cites the wrong chunk or paraphrases a quote. That needs the
  unsupported-claim rate metric (SPEC §11, Abdullah).
- Until this is fixed, every met or partial claim on the dashboard is unchecked. The citations look
  authoritative, but they are not verified.

## Follow-up: fixed (2026-11-29, Abdullah Rafiq, `a446072`)

The Verifier agent (`src/ats/agents/verifier.py`) now runs after evaluation. Its step 1 calls
`verify_quote` for every met or partial claim, so both forged claims above fail without an LLM
call: R2 as `wrong_candidate` and R3 as `not_verbatim`. Rejected claims go back to the Evaluator
with the reason, at most `MAX_VERIFY_ROUNDS` times, and a claim that still fails is scored as
`unverified` (zero).

- The regression test is no longer `xfail`. It passes and now also asserts that the forged claim
  ends up `unverified`, not just that the score is zero.
- `scripts/induce_bad_quotes.py` re-runs the induced failure on all six hidden gems with no API
  key: 12.0 points each without the Verifier, 6.0 with it, every forged or paraphrased claim
  caught (INC-009).

The open question above, how often a real model cites the wrong chunk or paraphrases, now has a
measured answer. In the three official evaluation runs (`eval/results/20261130T034116Z`, 379 met
or partial claims, gpt-5.4-mini), no claim cited another candidate's chunk and 2 were not word for
word. The real problems were different: 85 claims quoted a skills list and 99 quoted lines that did
not support the claim, which INC-007 and INC-010 cover.

