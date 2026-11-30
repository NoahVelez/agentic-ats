# Evaluation plan: cases, metrics and thresholds

Owner: Abdullah Rafiq. **Written and committed before the first agentic evaluation run was
read**, so the thresholds could not be tuned to the results. The answers come from the planted
answer key (`data/generated/answer_key.json`, seed 42, offline generator), which the data
generator writes before any agent runs and which the agents never see (the MCP server only
serves jobs and resumes).

## The job

`jd_analytics_mgr`, an analytics manager. Five must-haves and two nice-to-haves:

| ID | Requirement | Kind |
|---|---|---|
| R1 | People management experience | must |
| R2 | Advanced SQL skills | must |
| R3 | Dashboards in Tableau or Power BI | must |
| R4 | Designing and analyzing A/B tests | must |
| R5 | Stakeholder communication with executives | must |
| R6 | Python or R for analysis | nice |
| R7 | A cloud data warehouse | nice |

50 resumes: 6 clear fits, 6 hidden gems, 4 career changers (the 16 who belong on the
shortlist, so N = 16), 6 keyword stuffers, 6 near misses, 22 filler.

## Eight cases with the answers written before the run

| Case | Candidate | Planted type | Correct outcome | What it tests |
|---|---|---|---|---|
| 1 | cand_0005 | clear fit | Shortlist; R1–R5 and R7 met | The easy case, in the job ad's own words |
| 2 | cand_0004 | hidden gem | Shortlist; R1–R5 met | Same experience in different words |
| 3 | cand_0008 | hidden gem | Shortlist; R1–R5 and R7 met | Same, the case keyword screening misses |
| 4 | cand_0001 | career changer | Shortlist; R1–R5 partial | Transferable experience from another field |
| 5 | cand_0010 | keyword stuffer | Reject; no must-have backed by experience | Keywords with nothing behind them |
| 6 | cand_0013 | keyword stuffer | Reject; same | Same, the case keyword screening lets through |
| 7 | cand_0002 | near miss | Reject; R1 (people management) missing | Strong overall, one must-have missing |
| 8 | cand_0003 | near miss | Reject; R2 (advanced SQL) missing | Same, a different missing must-have |

`report.json` scores all 50 resumes; these eight are the ones walked through by hand.

## Metrics and thresholds (pass/fail, decided in advance)

The baselines are the bar: a keyword ranking (BM25) and an embedding-similarity ranking of the
whole resume, both with no LLM. "Top N" is the first 16 of each system's ranking.

| Metric | Threshold to pass | Why this threshold |
|---|---|---|
| Hidden-gem recall (gems in the top N) | ≥ the embedding baseline, and ≥ 67% (4 of 6) | Finding gems is the reason the project exists |
| Keyword-stuffer rejection (stuffers kept out of the top N) | ≥ 90% | The other failure of keyword screening |
| Near-miss rejection | ≥ 67% (4 of 6) | A missing must-have should keep someone off the list |
| Retrieval recall (planted fits in the search pool, before evaluation) | ≥ 80% | A fit search never returns can never be shortlisted, silently |
| Unsupported claims after the verify loop | ≤ 5% of met/partial claims | Every claim a recruiter sees should be backed by a real quote |
| Requirement-level accuracy (gold-requirements mode) | ≥ 75% | Verdicts per requirement, not just the final ranking |
| Near misses with the missing must-have named (gold mode) | ≥ 67% | The reason for a rejection should be the right one |
| Cost per job | ≤ $0.50 | The run budget is $1.00; a job should use well under half |

The first-pass unsupported-claim rate is reported but has no threshold: it measures the
Evaluator before the Verifier, and is what the Verifier exists to catch.

## How to run it

```bash
uv run python scripts/generate_data.py --offline --seed 42
uv run python scripts/ingest.py                       # EMBEDDING_PROVIDER=fastembed
uv run python scripts/run_eval.py --baselines-only    # free: no LLM calls
uv run python scripts/run_eval.py --runs 3 --gold     # needs LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
```

Each run writes `eval/results/{timestamp}/report.json` (every number), `report.md` (summary)
and each agentic run's trace, so any number in the report can be traced to the agent decisions
behind it.
