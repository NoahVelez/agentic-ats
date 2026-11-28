# INC-006: Forged citations are accepted and can rank a candidate first — OPEN

- Type: induced (SPEC §14 planned failure #1)
- Date / Author / Commit: 2026-11-28 / Sairamya Macha / uncommitted on `feat/sairamya-agents` (base `9728d2c`)
- Status: **open**. Blocked on the Verifier agent (SPEC §4.4, owner: Abdullah).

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
