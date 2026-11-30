# Evaluation: jd_analytics_mgr

2026-11-30T03:33:10+00:00 · dataset seed 42 (offline generator), 50 resumes, planted shortlist N = 16 · LLM openai:gpt-5.4-mini · embeddings fastembed:default

Planted: 6 clear_fit, 6 hidden_gem, 6 keyword_stuffer, 6 near_miss, 4 career_changer, 22 filler.

| Metric (top N of the ranking) | Keyword | Embedding |
|---|---|---|
| Hidden-gem recall | 0% | 83% |
| Shortlist recall (all who belong) | 38% | 69% |
| Shortlist precision | 38% | 69% |
| Keyword-stuffer rejection | 0% | 100% |
| Near-miss rejection | 33% | 17% |

Gold-requirements mode (28 planted candidates, answer-key requirements, no search):

| Metric | Value |
|---|---|
| Requirement-level accuracy, after the verify loop | 62% |
| Requirement-level accuracy, Evaluator alone | 65% |
| Near misses with the missing must-have named | 100% |
| Unsupported claims, first pass | 42% |
| Unsupported claims after the loop | 21% |
| Cost (USD) | $0.371 |

Accuracy by archetype: career_changer 36%, clear_fit 100%, hidden_gem 45%, keyword_stuffer 50%, near_miss 69%.
