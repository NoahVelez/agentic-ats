"""Evaluation metrics against the planted answer key (SPEC §11).

Every function here is pure: it takes the answer key and what a system produced
(a ranking, a search pool, claims, verification summaries) and returns numbers.
The same functions score the keyword baseline, the embedding baseline and the
agentic system, so the comparison is like for like.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from ats.models import (
    ARCHETYPES,
    SHORTLIST_ARCHETYPES,
    CandidateEvaluation,
    JobAnswerKey,
)


def _archetypes(key: JobAnswerKey) -> dict[str, str]:
    return {c.candidate_id: c.archetype for c in key.candidates}


def _share(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def ranking_metrics(key: JobAnswerKey, ranked_ids: list[str], top_n: int | None = None) -> dict:
    """Score a ranking: who made the top N (the shortlist), by planted archetype.

    ``top_n`` defaults to the answer key's planted shortlist size, so a perfect
    system puts exactly the clear fits, hidden gems and career changers on top.
    """
    top_n = top_n or key.shortlist_size
    archetype = _archetypes(key)
    top = ranked_ids[:top_n]
    counts = Counter(archetype.get(cid, "unknown") for cid in top)
    planted = Counter(c.archetype for c in key.candidates)
    should_list = sum(planted[a] for a in SHORTLIST_ARCHETYPES)
    listed_right = sum(counts[a] for a in SHORTLIST_ARCHETYPES)

    ranks: dict[str, list[int]] = {a: [] for a in ARCHETYPES}
    for position, cid in enumerate(ranked_ids, start=1):
        if cid in archetype:
            ranks[archetype[cid]].append(position)

    return {
        "top_n": top_n,
        "ranked": len(ranked_ids),
        "hidden_gem_recall": _share(counts["hidden_gem"], planted["hidden_gem"]),
        "shortlist_recall": _share(listed_right, should_list),
        "shortlist_precision": _share(listed_right, len(top)),
        "stuffer_rejection": _share(
            planted["keyword_stuffer"] - counts["keyword_stuffer"], planted["keyword_stuffer"]
        ),
        "near_miss_rejection": _share(
            planted["near_miss"] - counts["near_miss"], planted["near_miss"]
        ),
        "top_n_by_archetype": {a: counts[a] for a in ARCHETYPES},
        "ranks_by_archetype": {a: r for a, r in ranks.items() if r},
    }


def retrieval_recall(key: JobAnswerKey, pool_ids: list[str]) -> dict:
    """Of the candidates who belong on the shortlist, how many did search find?

    Measured on the search pool, before any LLM evaluation, so a retrieval miss
    is told apart from an evaluation mistake. A candidate missing here can never
    be shortlisted, and nothing downstream shows it.
    """
    archetype = _archetypes(key)
    pool = set(pool_ids)
    should_find = [cid for cid, a in archetype.items() if a in SHORTLIST_ARCHETYPES]
    by_archetype = {}
    for a in sorted(SHORTLIST_ARCHETYPES):
        ids = [cid for cid in should_find if archetype[cid] == a]
        by_archetype[a] = {"found": sum(cid in pool for cid in ids), "planted": len(ids)}

    return {
        "pool_size": len(pool),
        "recall": _share(sum(cid in pool for cid in should_find), len(should_find)),
        "by_archetype": by_archetype,
        "missed": sorted(cid for cid in should_find if cid not in pool),
    }


def unsupported_claim_rates(summaries: list[dict[str, Any]]) -> dict:
    """How often the Evaluator's evidence failed verification, before and after the loop.

    ``first_pass`` is the share of met or partial claims the Verifier rejected the
    first time; ``after_loop`` is the share still rejected after re-evaluation,
    which were downgraded to unverified and kept out of the score.
    """
    checked = sum(s["claims_checked"] for s in summaries)
    first = sum(s["first_pass_rejected"] for s in summaries)
    final = sum(s["unverified"] for s in summaries)
    reasons = Counter(
        r["reason"].split(":")[0] for s in summaries for r in s.get("first_pass_reasons", [])
    )
    return {
        "claims_checked": checked,
        "first_pass_rejected": first,
        "first_pass": _share(first, checked),
        "unverified_after_loop": final,
        "after_loop": _share(final, checked),
        "reevaluations": sum(s["reevaluations"] for s in summaries),
        "rejection_reasons": dict(reasons),
    }


def requirement_accuracy(key: JobAnswerKey, evaluations: list[CandidateEvaluation]) -> dict:
    """Requirement-level verdict accuracy against the answer key (gold-requirements mode).

    Only meaningful when the agents used the answer key's requirement IDs.
    ``unverified`` counts as ``missing``: a claim that could not be backed up
    is not credited.
    """
    expected = {
        (c.candidate_id, r.requirement_id): r.verdict
        for c in key.candidates
        for r in c.requirements
    }
    archetype = _archetypes(key)
    confusion: dict[str, Counter] = {}
    by_archetype: dict[str, list[int]] = {}

    for ev in evaluations:
        for claim in ev.claims:
            truth = expected.get((ev.candidate_id, claim.requirement_id))
            if truth is None:
                continue
            said = "missing" if claim.verdict == "unverified" else claim.verdict
            confusion.setdefault(truth, Counter())[said] += 1
            hits = by_archetype.setdefault(archetype[ev.candidate_id], [0, 0])
            hits[0] += said == truth
            hits[1] += 1

    total = sum(sum(row.values()) for row in confusion.values())
    correct = sum(confusion.get(v, Counter())[v] for v in confusion)
    return {
        "claims": total,
        "accuracy": _share(correct, total),
        "confusion": {truth: dict(row) for truth, row in sorted(confusion.items())},
        "accuracy_by_archetype": {a: _share(h[0], h[1]) for a, h in sorted(by_archetype.items())},
    }


def near_miss_gap_named(key: JobAnswerKey, evaluations: list[CandidateEvaluation]) -> dict:
    """For each near miss, did the system name the must-have it lacks (gold-requirements mode)?

    The gap is named when every must-have the answer key marks missing gets a
    verdict other than ``met``.
    """
    must = {r.id for r in key.requirements if r.kind == "must"}
    by_id = {ev.candidate_id: ev for ev in evaluations}
    results = []
    for c in key.candidates:
        if c.archetype != "near_miss" or c.candidate_id not in by_id:
            continue
        gaps = {r.requirement_id for r in c.requirements if r.verdict == "missing"} & must
        said = {cl.requirement_id: cl.verdict for cl in by_id[c.candidate_id].claims}
        named = bool(gaps) and all(said.get(g) not in (None, "met") for g in gaps)
        results.append({"candidate_id": c.candidate_id, "gaps": sorted(gaps), "named": named})

    return {
        "near_misses": len(results),
        "gap_named": _share(sum(r["named"] for r in results), len(results)),
        "details": results,
    }
