# Evaluation: jd_analytics_mgr

2026-11-30T03:37:25+00:00 · dataset seed 42 (offline generator), 50 resumes, planted shortlist N = 16 · LLM openai:gpt-5.4-mini · embeddings fastembed:default

Planted: 6 clear_fit, 6 hidden_gem, 6 keyword_stuffer, 6 near_miss, 4 career_changer, 22 filler.

| Metric (top N of the ranking) | Keyword | Embedding | Agentic (3 runs) |
|---|---|---|---|
| Hidden-gem recall | 0% | 83% | 28% (17% to 33%) |
| Shortlist recall (all who belong) | 38% | 69% | 44% (38% to 50%) |
| Shortlist precision | 38% | 69% | 44% (38% to 50%) |
| Keyword-stuffer rejection | 0% | 100% | 39% (17% to 67%) |
| Near-miss rejection | 33% | 17% | 11% (0% to 33%) |

Agentic system only:

| Metric | Value |
|---|---|
| Retrieval recall (planted fits in the search pool, before evaluation) | 44% (38% to 50%) |
| Unsupported claims, first pass (rejected by the Verifier) | 57% (50% to 71%) |
| Unsupported claims after the verify loop (scored as unverified) | 6% (3% to 7%) |
| Cost per job (USD) | $0.247 ($0.217 to $0.279) |
| Time per job | 48s (44s to 53s) |

The agents flagged 15 to 17 of the 17 to 20 pooled candidates as missing a must-have. Their own decision (added after the first run; flagged candidates excluded): hidden-gem recall 11% (0% to 17%), stuffer rejection 100%, near-miss rejection 94% (83% to 100%).

Planted fits search never returned in any run: cand_0001, cand_0007, cand_0017, cand_0018, cand_0039, cand_0044, cand_0049.

Missed in some runs only: cand_0004, cand_0005, cand_0008.

Gold-requirements mode (28 planted candidates, answer-key requirements, no search):

| Metric | Value |
|---|---|
| Requirement-level accuracy, after the verify loop | 61% |
| Requirement-level accuracy, Evaluator alone | 64% |
| Near misses with the missing must-have named | 83% |
| Unsupported claims, first pass | 48% |
| Unsupported claims after the loop | 5% |
| Hidden gems ranked in the top N of the 28 | 67% |
| Keyword stuffers kept out of the top N | 67% |
| Cost (USD) | $0.260 |

Accuracy by archetype: career_changer 36%, clear_fit 98%, hidden_gem 38%, keyword_stuffer 67%, near_miss 60%.
