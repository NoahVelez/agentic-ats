# INC-007: The first Verifier rejected real evidence until it scored zero

- Type: discovered (by the evaluation, SPEC §11 gold-requirements mode)
- Date / Author / Commit: 2026-11-29 / Abdullah Rafiq / found at `a446072`, changed in `c2ae58b`
  and `f412c51`
- Status: **partly fixed**. Unsupported claims after the loop meet the threshold; hidden gems and
  career changers are still often scored partial instead of met.

## What we did

Ran gold-requirements mode (`scripts/run_eval.py --runs 0 --gold`): the answer key's 7
requirements, all 28 planted candidates, the real Evaluator and the first version of the Verifier
(gpt-5.4-mini). Gold mode skips search, so it measures the Evaluator and Verifier on their own.

## What we expected

The Verifier should reject fake or unrelated evidence and accept real evidence, including hidden
gems' evidence phrased differently from the requirement. Requirement-level accuracy should rise
after the verify loop.

## What actually happened

Accuracy rose only from 63% to 68%, and **19% of met or partial claims ended up `unverified`**,
scoring zero. Career changers were 25% accurate, hidden gems 57%. Hidden gems ranked in the top 16
of the 28 planted candidates: 2 of 6.

## What the system showed us (trace excerpt, run_id)

Run `run_a7625406a5ac438b819f6697a4a9957b` (`eval/results/inc007-iterations/20261130T033126Z`),
first-pass rejections:

```
career_changer cand_0001 R4 truth=partial | not supported: The quote shows a pilot and comparison, but not clear A/B test design/analysis.
hidden_gem     cand_0004 R3 truth=met     | not supported: The quote shows Looker dashboard/view work, not Tableau or Power BI specifically.
hidden_gem     cand_0017 R3 truth=met     | not supported: Qlik screens are not Tableau or Power BI, so this is only related dashboard experience
```

Three causes:

1. **Partial claims were judged as if they claimed met.** A career changer's pilot comparison is
   meant to be partial evidence for A/B testing; the Verifier rejected it for not being full proof.
2. **The Verifier never saw a requirement's accepted equivalents**, so Looker or Qlik dashboards
   were rejected against "Tableau or Power BI".
3. **"Real but only related" was a rejection.** The claim went back to the Evaluator, which often
   said `met` again, was rejected again, and after `MAX_VERIFY_ROUNDS` became `unverified`:
   worth nothing, less than the partial credit it deserved.

## What we changed (PR/commit)

- `c2ae58b`: the prompt now judges each claim at its own verdict, and every requirement is sent
  with its `accepted_equivalents`. The Verifier can answer `"should_be": "partial"` for real but
  related evidence; the orchestrator scores those claims as partial at once instead of sending
  them back (`_apply_downgrades` in `src/ats/orchestrator.py`).
- `f412c51`: quotes from the skills section are rejected in code (see INC-010), so the looser
  partial rule cannot be used by keyword stuffers.

## How we know the change worked (test name, metric before/after)

Gold mode, same 28 candidates, one run per version (`eval/results/inc007-iterations/` and the
official `eval/results/20261130T034116Z`):

| Version | Accuracy, Evaluator alone | Accuracy after loop | Unverified after loop | Gems in top 16 | Stuffers kept out |
|---|---|---|---|---|---|
| `a446072` first Verifier | 63% | 68% | 19% | 2 of 6 | 2 of 6 |
| + verdict-aware, equivalents | 65% | 62% | 21% | 5 of 6 | 4 of 6 |
| `c2ae58b` + partial downgrade | 66% | 62% | 5% | 4 of 6 | 4 of 6 |
| `f412c51` + skills-list check (final) | 61% | 68% | 8% | **6 of 6** | **6 of 6** |

Tests: `tests/agents/test_verifier.py::test_step2_sees_the_verdict_and_the_accepted_equivalents`,
`::test_step2_can_downgrade_a_met_claim_to_partial_instead_of_rejecting_it`,
`::test_a_downgrade_is_scored_partial_at_once_without_re_evaluation`.

## What we still can't prove

- Each row is one run with an LLM, and the Evaluator alone varies from 61% to 66% between runs of
  the same code, so differences of a few points are within noise. The ranking gains (gems and
  stuffers) are the clearest effect.
- Hidden gems are still only 33% accurate at the requirement level: the Verifier often reads
  evidence phrased differently from the requirement as related, and downgrades a true `met` to
  `partial`. They still rank well because partial earns half the weight.
- Measured afterwards (`scripts/judge_sample.py`, see "Checking the LLM judge" in
  `eval/README.md`): of 33 judge decisions, 17 of 18 accepts were right but only 2 of 15
  rejections or downgrades. A Qlik dashboard was still rejected for "Tableau or Power BI" with
  the equivalents in the prompt. The judge prompt is the next thing to fix.
- The second version made accuracy worse before the third improved it. Without the evaluation we
  would have shipped the change that felt right.
