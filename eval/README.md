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

## Results

Official run: [`results/20261130T034116Z`](results/20261130T034116Z/report.md), on the final code
(3 agentic runs; mean, then min to max; plus one gold-requirements run). gpt-5.4-mini, fastembed
bge-small, dataset seed 42 (offline generator). Every agent decision behind these numbers is in
the run's `*.trace.jsonl` files.

| Metric | Keyword | Embedding | Agentic | Threshold | Pass? |
|---|---|---|---|---|---|
| Hidden-gem recall (top 16) | 0% | 83% | 28% (17–33%) | ≥ embedding, ≥ 67% | No |
| Keyword-stuffer rejection (top 16) | 0% | 100% | 61% (50–67%) | ≥ 90% | No |
| Near-miss rejection (top 16) | 33% | 17% | 0% | ≥ 67% | No |
| Retrieval recall (search pool) | n/a | n/a | 48% (44–50%) | ≥ 80% | No |
| Unsupported claims after the verify loop | n/a | n/a | 5% (4–6%) | ≤ 5% | Yes |
| Requirement-level accuracy (gold mode) | n/a | n/a | 68% (Evaluator alone: 61%) | ≥ 75% | No |
| Near misses with the gap named (gold mode) | n/a | n/a | 100% | ≥ 67% | Yes |
| Cost per job | $0 | $0 | $0.23 ($0.20–0.26) | ≤ $0.50 | Yes |

**3 of 8 thresholds met.** What the numbers say:

- **With the right requirements and candidates, the Evaluator and Verifier beat both baselines.**
  In gold mode (answer-key requirements, all 28 planted candidates, no search), all 6 hidden gems
  rank in the top 16 (embedding baseline: 5 of 6; keyword: 0) and all 6 keyword stuffers stay out
  of it. Requirement-level accuracy rises from 61% (Evaluator alone) to 68% after the verify loop;
  every keyword stuffer gets the right verdict on every requirement, and every near miss has its
  missing must-have named. The weak spots are hidden gems (33%) and career changers (39%) at the
  requirement level: evidence phrased differently from the requirement is often scored partial
  rather than met ([INC-007](../docs/incidents/INC-007-verifier-too-strict.md)).
- **End to end, the bottleneck is upstream of evaluation.** Search returned 48% of the 16 planted
  fits; 8 were never returned in any run (4 of the 6 hidden gems and all 4 career changers), and
  a candidate search never returns cannot be shortlisted
  ([INC-008](../docs/incidents/INC-008-search-misses-planted-fits.md)). The Requirements agent
  also writes stricter must-haves than the job asks for ("at least 3 years of people management
  with direct reports" for "people management experience"), and the agents then flagged 13 to 19
  of the 19 to 20 pooled candidates as missing a must-have.
- **Top 16 vs the agents' own decision.** With a pool of about 20, the top 16 includes most of the
  flagged candidates, which is why stuffer and near-miss rejection look poor there. Excluding
  flagged candidates (a view added after the first run, not part of the plan above) gives 100%
  stuffer rejection and 83% near-miss rejection, but only because the agents shortlisted 1 to 7
  people per run, and no hidden gems. That is over-rejection, not a win.
- **About 64% of the Evaluator's met or partial claims fail verification on the first pass**
  (skills-list quotes, quotes not word for word, evidence that does not support the claim). After
  re-evaluation, 5% remain and are scored as unverified.

## Checking the LLM judge

The Verifier's step 2 is an LLM judging another LLM's claims, so its decisions were checked by
hand and against the answer key (`scripts/judge_sample.py`, results in
[`results/judge-check`](results/judge-check/hand-grades.md)). The script ran the Evaluator and
both Verifier steps once on the eight cases above (gpt-5.4-mini, about $0.03) and saved all 33
decisions the judge made.

- **Hand check, 5 decisions** picked by a fixed rule, graded blind before reading the judge's
  answers: **agreement 2 of 5 (40%)**. Against the answer key the hand grades were right on 4 of
  5, the judge on 3 of 5.
- **All 33 decisions against the answer key** (`judge_sample.py --score`, no API key needed):

| Judge decision | Count | Right | Wrong |
|---|---|---|---|
| Accepted the claim | 18 | 17 | 1 (too generous) |
| Downgraded met to partial | 7 | 0 | 7 (the truth was met) |
| Rejected the claim | 8 | 2 | 6 (real evidence) |
| **Total** | **33** | **19 (58%)** | **14** |

**What it means:** when the judge accepts a claim it is almost always right; when it rejects or
downgrades one it is usually wrong, because it reads evidence worded differently from the
requirement as only related (Qlik for Tableau, PostgreSQL window functions for "advanced SQL").
This is the open part of [INC-007](../docs/incidents/INC-007-verifier-too-strict.md), now
measured. Strict is the safer direction for a screener (a rejected claim goes back to the
Evaluator, and a recruiter reads every quote), but it costs hidden gems credit they earned. The
claims that are really unsupported, such as keyword stuffers' skills-list quotes, are mostly
stopped by the deterministic step 1 before the judge sees them: only 2 of these 33 were truly
missing. Limits: one run, eight candidates, one grader.

Earlier runs, kept as evidence: [`results/20261130T033726Z`](results/20261130T033726Z/report.md)
is the same evaluation before the prompt-injection fix
([INC-010](../docs/incidents/INC-010-prompt-injection-resume.md)); the Verifier iterations
before it are described in INC-007.
