# INC-008: Search never returns most hidden gems and every career changer

- Type: discovered (by the evaluation's retrieval-recall metric, SPEC §11 and §14 failure #4)
- Date / Author / Commit: 2026-11-29 / Abdullah Rafiq / measured at `f412c51`
- Status: **open**. Measured and explained; the fix is in the Search agent and the Requirements
  agent, owned by Sairamya, and is listed below for the team.

## What we did

Ran the full pipeline three times on the 50-resume dataset (`scripts/run_eval.py --runs 3`,
gpt-5.4-mini, fastembed bge-small, `MAX_POOL_SIZE=20`) and measured **retrieval recall**: of the 16
planted candidates who belong on the shortlist, how many are in the search pool *before* any LLM
evaluation.

## What we expected

At least 80% of planted fits in the pool (the threshold in `eval/README.md`, set before the run).
A hidden gem is phrased differently from the job ad, which is exactly what embedding search is
supposed to handle.

## What actually happened

Retrieval recall was **48% (44% to 50%)**. All 6 clear fits were found every time. **4 of the 6
hidden gems and all 4 career changers were never returned in any run.** A candidate search never
returns is never evaluated, so nothing downstream can see the miss: the shortlist simply has no
hidden gems.

Two more signs of the same problem upstream:

- The Requirements agent writes stricter must-haves than the job asks for, for example "Has at
  least 3 years of people management experience with direct reports" for "People management
  experience". It wrote 7 to 9 requirements per run; the job has 7.
- The agents flagged 13 to 19 of the 19 to 20 pooled candidates as missing a must-have, so their
  own shortlist was 1 to 7 people per run.

## What the system showed us (run_id, report)

`eval/results/20261130T034116Z/report.md`:

```
Retrieval recall (planted fits in the search pool, before evaluation) | 48% (44% to 50%)
Planted fits search never returned in any run: cand_0001, cand_0007, cand_0008, cand_0017,
cand_0018, cand_0039, cand_0044, cand_0049.
```

The same three runs' traces (`*.trace.jsonl`) show every search query and the pool each returned.
Gold mode, which skips search and the Requirements agent, ranks **all 6 hidden gems** in the top 16
of the 28 planted candidates. The same Evaluator and Verifier find them once they are given them.

## What we changed (PR/commit)

Nothing in the Search or Requirements agents. They are a teammate's code, and this was found the
night before the presentation. What we added is the measurement: `metrics.retrieval_recall` and
the per-run list of missed candidates, so a fix can be checked.

Proposed fixes, for the team:

1. Search with the job's own requirement wording and its equivalents, not only the generated text.
2. Search experience chunks only. `docs/mcp-server.md` already notes that bge-small separates
   candidates poorly otherwise.
3. Keep generated requirements to what the job says; extra conditions ("3+ years", "with direct
   reports") belong in a clarifying question, not a must-have.

## How we know the change worked

Not fixed yet. The check is ready: rerun `scripts/run_eval.py --runs 3` and compare retrieval recall
and the "never returned" list against this entry.

## What we still can't prove

- Whether bge-small or the Search agent's queries are the larger cause. Comparing the embedding
  baseline (which ranks whole resumes and puts 5 of 6 gems in its top 16) with the agent's
  chunk-level search suggests the queries, but we have not isolated it.
- One job description only. A second job would show whether the same archetypes are lost.
