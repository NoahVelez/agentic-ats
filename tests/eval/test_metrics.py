"""Evaluation metrics against the planted answer key (SPEC §11)."""

from ats.eval import metrics
from ats.eval.report import estimate_cost, render_markdown
from ats.models import SHORTLIST_ARCHETYPES, CandidateEvaluation, Claim


def ids_of(answer_key, *archetypes):
    return [c.candidate_id for c in answer_key.candidates if c.archetype in archetypes]


def perfect_ranking(answer_key):
    belong = ids_of(answer_key, *SHORTLIST_ARCHETYPES)
    rest = [c.candidate_id for c in answer_key.candidates if c.candidate_id not in belong]
    return belong + rest


def test_a_perfect_ranking_scores_full_marks(answer_key):
    m = metrics.ranking_metrics(answer_key, perfect_ranking(answer_key))

    assert m["top_n"] == answer_key.shortlist_size == 16
    assert m["hidden_gem_recall"] == 1.0
    assert m["shortlist_recall"] == m["shortlist_precision"] == 1.0
    assert m["stuffer_rejection"] == m["near_miss_rejection"] == 1.0


def test_a_keyword_style_failure_is_caught(answer_key):
    """Stuffers on top, gems at the bottom: the failure the project exists to fix."""
    stuffers = ids_of(answer_key, "keyword_stuffer")
    gems = ids_of(answer_key, "hidden_gem")
    others = [
        c.candidate_id for c in answer_key.candidates if c.candidate_id not in stuffers + gems
    ]

    m = metrics.ranking_metrics(answer_key, stuffers + others + gems)

    assert m["hidden_gem_recall"] == 0.0
    assert m["stuffer_rejection"] == 0.0
    assert m["ranks_by_archetype"]["keyword_stuffer"] == [1, 2, 3, 4, 5, 6]


def test_retrieval_recall_names_the_fits_search_missed(answer_key):
    belong = ids_of(answer_key, *SHORTLIST_ARCHETYPES)
    gems = ids_of(answer_key, "hidden_gem")
    pool = [cid for cid in belong if cid not in gems[:2]]

    r = metrics.retrieval_recall(answer_key, pool)

    assert r["recall"] == round(14 / 16, 4)
    assert r["by_archetype"]["hidden_gem"] == {"found": 4, "planted": 6}
    assert r["missed"] == sorted(gems[:2])


def test_unsupported_claim_rates_before_and_after_the_loop():
    summaries = [
        {
            "claims_checked": 6,
            "first_pass_rejected": 2,
            "reevaluations": 1,
            "unverified": 0,
            "first_pass_reasons": [
                {"requirement_id": "R1", "reason": "not supported: Excel"},
                {"requirement_id": "R2", "reason": "the quote is not word for word"},
            ],
        },
        {"claims_checked": 4, "first_pass_rejected": 1, "reevaluations": 2, "unverified": 1},
    ]

    rates = metrics.unsupported_claim_rates(summaries)

    assert rates["first_pass"] == 0.3
    assert rates["after_loop"] == 0.1
    assert rates["reevaluations"] == 3
    assert rates["rejection_reasons"] == {"not supported": 1, "the quote is not word for word": 1}


def evaluation_from_key(candidate_key, override=None):
    override = override or {}
    claims = []
    for r in candidate_key.requirements:
        verdict = override.get(r.requirement_id, r.verdict)
        has_quote = verdict in ("met", "partial", "unverified")
        claims.append(
            Claim(
                requirement_id=r.requirement_id,
                verdict=verdict,
                quote="q" if has_quote else None,
                chunk_id="c" if has_quote else None,
                reasoning="r",
            )
        )
    return CandidateEvaluation(candidate_id=candidate_key.candidate_id, claims=claims)


def test_requirement_accuracy_counts_unverified_as_missing(answer_key):
    near = next(c for c in answer_key.candidates if c.archetype == "near_miss")
    gap = next(r.requirement_id for r in near.requirements if r.verdict == "missing")
    met = next(r.requirement_id for r in near.requirements if r.verdict == "met")

    exact = metrics.requirement_accuracy(answer_key, [evaluation_from_key(near)])
    one_wrong = metrics.requirement_accuracy(
        answer_key, [evaluation_from_key(near, {gap: "unverified", met: "missing"})]
    )

    assert exact["accuracy"] == 1.0
    total = len(near.requirements)
    assert one_wrong["accuracy"] == round((total - 1) / total, 4)  # unverified == missing: right
    assert one_wrong["confusion"]["met"]["missing"] == 1


def test_near_miss_gap_is_named_only_when_no_missing_must_have_is_called_met(answer_key):
    near = [c for c in answer_key.candidates if c.archetype == "near_miss"][:2]
    gap = next(r.requirement_id for r in near[1].requirements if r.verdict == "missing")
    evaluations = [evaluation_from_key(near[0]), evaluation_from_key(near[1], {gap: "met"})]

    result = metrics.near_miss_gap_named(answer_key, evaluations)

    assert result["near_misses"] == 2
    assert result["gap_named"] == 0.5
    assert [d["named"] for d in result["details"]] == [True, False]


def test_cost_uses_the_clients_own_cost_or_estimates_from_tokens():
    assert estimate_cost("claude-haiku-5-5", 1000, 1000, reported=0.0123) == 0.0123
    assert estimate_cost("gpt-5.4-mini", 1_000_000, 100_000) == 0.75 + 0.45
    assert estimate_cost("some-unpriced-model", 1000, 1000) == 0.0


def test_the_markdown_summary_puts_baselines_next_to_the_agents(answer_key):
    ranking = metrics.ranking_metrics(answer_key, perfect_ranking(answer_key))
    spread = {"mean": 1.0, "min": 1.0, "max": 1.0}
    report = {
        "job_id": answer_key.job_id,
        "created_at": "2026-11-30T00:00:00+00:00",
        "dataset": {
            "seed": 42,
            "generator": "offline",
            "resumes": 50,
            "shortlist_size": 16,
            "planted": {"hidden_gem": 6},
        },
        "settings": {"llm_provider": "openai", "llm_model": "m", "embedding": "e"},
        "baselines": {"keyword": ranking, "embedding": ranking},
        "agentic_runs": [{"retrieval": {"missed": []}}],
        "agentic_summary": {
            k: spread
            for k in (
                "hidden_gem_recall",
                "shortlist_recall",
                "shortlist_precision",
                "stuffer_rejection",
                "near_miss_rejection",
                "retrieval_recall",
                "unsupported_first_pass",
                "unsupported_after_loop",
            )
        }
        | {"cost_usd": {"mean": 0.1, "min": 0.1, "max": 0.1}, "seconds": spread},
    }

    text = render_markdown(report)

    assert "| Hidden-gem recall | 100% | 100% | 100% |" in text
    assert "Retrieval recall" in text and "$0.100" in text
