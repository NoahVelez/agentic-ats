# Evaluation: jd_analytics_mgr

2026-11-30T03:41:16+00:00 · dataset seed 42 (offline generator), 50 resumes, planted shortlist N = 16 · LLM openai:gpt-5.4-mini · embeddings fastembed:default

Planted: 6 clear_fit, 6 hidden_gem, 6 keyword_stuffer, 6 near_miss, 4 career_changer, 22 filler.

| Metric (top N of the ranking) | Keyword | Embedding | Agentic (3 runs) |
|---|---|---|---|
| Hidden-gem recall | 0% | 83% | 28% (17% to 33%) |
| Shortlist recall (all who belong) | 38% | 69% | 48% (44% to 50%) |
| Shortlist precision | 38% | 69% | 48% (44% to 50%) |
| Keyword-stuffer rejection | 0% | 100% | 61% (50% to 67%) |
| Near-miss rejection | 33% | 17% | 0% |

Agentic system only:

| Metric | Value |
|---|---|
| Retrieval recall (planted fits in the search pool, before evaluation) | 48% (44% to 50%) |
| Unsupported claims, first pass (rejected by the Verifier) | 64% (61% to 71%) |
| Unsupported claims after the verify loop (scored as unverified) | 5% (4% to 6%) |
| Cost per job (USD) | $0.234 ($0.200 to $0.263) |
| Time per job | 44s (39s to 50s) |

The agents flagged 13 to 19 of the 19 to 20 pooled candidates as missing a must-have. Their own decision (added after the first run; flagged candidates excluded): hidden-gem recall 0%, stuffer rejection 100%, near-miss rejection 83% (67% to 100%).

Planted fits search never returned in any run: cand_0001, cand_0007, cand_0008, cand_0017, cand_0018, cand_0039, cand_0044, cand_0049.

Missed in some runs only: cand_0004.

Gold-requirements mode (28 planted candidates, answer-key requirements, no search):

| Metric | Value |
|---|---|
| Requirement-level accuracy, after the verify loop | 68% |
| Requirement-level accuracy, Evaluator alone | 61% |
| Near misses with the missing must-have named | 100% |
| Unsupported claims, first pass | 53% |
| Unsupported claims after the loop | 8% |
| Hidden gems ranked in the top N of the 28 | 100% |
| Keyword stuffers kept out of the top N | 100% |
| Cost (USD) | $0.265 |

Accuracy by archetype: career_changer 39%, clear_fit 100%, hidden_gem 33%, keyword_stuffer 100%, near_miss 60%.
