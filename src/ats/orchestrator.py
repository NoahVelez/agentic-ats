"""Plain-Python orchestration for the Agentic ATS workflow."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastmcp import Client

from ats.agents.evaluator import run_evaluator_agent
from ats.agents.requirements import run_requirements_agent
from ats.agents.search import run_search_agent
from ats.agents.verifier import DOWNGRADE_PREFIX, run_verifier_agent
from ats.config import Settings, get_settings
from ats.llm import LLMClient
from ats.models import (
    CandidateEvaluation,
    CandidatePool,
    ClarificationRequest,
    RequirementSet,
    ShortlistEntry,
    TraceEvent,
    VerificationResult,
)
from ats.tracing import append_event

StageName = Literal["searching", "evaluating", "verifying"]
StageCallback = Callable[[StageName], None]
"""Called with the next stage name ("searching", "evaluating", "verifying") as a run advances."""


def _extract_mcp_result(result: Any) -> Any:
    """Extract structured data from a FastMCP tool result."""
    if getattr(result, "is_error", False):
        raise RuntimeError("An MCP tool returned an error.")

    data = getattr(result, "data", None)

    if data is not None:
        return data

    structured = getattr(result, "structured_content", None)

    if isinstance(structured, dict):
        return structured.get("result", structured)

    raise RuntimeError("The MCP tool returned no usable data.")


def _write_trace(
    runs_dir: Path,
    run_id: str,
    *,
    stage: str,
    event: str,
    agent: str | None = None,
    round_number: int | None = None,
    tool: str | None = None,
    input_data: dict[str, Any] | None = None,
    output_data: dict[str, Any] | None = None,
    latency_ms: int = 0,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float = 0.0,
) -> None:
    """Write one event using the project's existing trace format."""
    trace_event = TraceEvent(
        ts=datetime.now(UTC),
        run_id=run_id,
        stage=stage,
        agent=agent,
        event=event,
        round=round_number,
        tool=tool,
        input=input_data or {},
        output=output_data or {},
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )

    append_event(runs_dir, trace_event)


def _usage(llm_client: Any) -> tuple[int, int, float]:
    """The LLM client's running (tokens_in, tokens_out, cost_usd), or zeros."""
    return (
        getattr(llm_client, "tokens_in", 0) or 0,
        getattr(llm_client, "tokens_out", 0) or 0,
        float(getattr(llm_client, "cost_usd", 0.0) or 0.0),
    )


def _trace_stage_failure(
    tracer: RunTracer | None, stage: str, agent: str, timer: _StageTimer
) -> None:
    """Record a failed stage with the time and LLM usage it consumed.

    Without this, the tokens a failed stage spent would appear on no event and
    the trace would no longer add up to the run's totals.
    """
    if tracer is not None:
        tracer.event(stage, "stage_failed", agent=agent, **timer.fields())


class RunTracer:
    """Write one run's events to ``runs/{run_id}/trace.jsonl``.

    Tokens and cost are put on stage-level events only, so summing the trace
    gives the run's totals without double counting. A failure to write the
    trace is logged and never stops the run.
    """

    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id

    def event(self, stage: str, event: str, **fields: Any) -> None:
        try:
            _write_trace(self.runs_dir, self.run_id, stage=stage, event=event, **fields)
        except Exception:
            logging.warning("Could not write trace event %s for run %s", event, self.run_id)


class _StageTimer:
    """Measure a stage's wall-clock time and the LLM usage it added."""

    def __init__(self, llm_client: Any) -> None:
        self.llm_client = llm_client
        self.started = time.perf_counter()
        self.usage_before = _usage(llm_client)

    def fields(self) -> dict[str, Any]:
        tokens_in, tokens_out, cost = _usage(self.llm_client)
        return {
            "latency_ms": int((time.perf_counter() - self.started) * 1000),
            "tokens_in": tokens_in - self.usage_before[0],
            "tokens_out": tokens_out - self.usage_before[1],
            "cost_usd": cost - self.usage_before[2],
        }


def score_candidate(
    requirements: RequirementSet,
    evaluation: CandidateEvaluation,
) -> tuple[float, list[str]]:
    """Calculate weighted points from verified claims.

    Met = 1.0, partial = 0.5, missing = 0.
    Unverified claims do not contribute to the score, and unverified must-haves
    are flagged for conservative ranking.
    """
    requirement_by_id = {requirement.id: requirement for requirement in requirements.requirements}

    score = 0.0
    flags: list[str] = []

    for claim in evaluation.claims:
        requirement = requirement_by_id.get(claim.requirement_id)

        if requirement is None:
            continue

        if claim.verdict == "unverified":
            if requirement.kind == "must":
                flags.append("unverified_must_have")
            continue

        if claim.verdict == "met":
            score += requirement.weight

        elif claim.verdict == "partial":
            score += requirement.weight * 0.5

        if requirement.kind == "must" and claim.verdict == "missing":
            flags.append("missing_must_have")

    return score, sorted(set(flags))


async def evaluate_candidates(
    requirements: RequirementSet,
    candidate_pool: CandidatePool,
    mcp_client: Client,
    *,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: RunTracer | None = None,
) -> list[CandidateEvaluation]:
    """Evaluate candidates concurrently within the configured limit.

    If one evaluation fails (including a spent budget), the others are
    cancelled so they cannot keep calling the LLM.
    """
    settings = settings or get_settings()
    semaphore = asyncio.Semaphore(settings.eval_concurrency)

    async def evaluate_one(candidate_id: str) -> CandidateEvaluation:
        async with semaphore:
            started = time.perf_counter()
            evaluation = await run_evaluator_agent(
                requirements,
                candidate_id,
                mcp_client,
                llm_client=llm_client,
                settings=settings,
            )

        if tracer is not None:
            verdicts = [claim.verdict for claim in evaluation.claims]
            tracer.event(
                "evaluating",
                "candidate_evaluated",
                agent="evaluator",
                input_data={"candidate_id": candidate_id},
                output_data={
                    verdict: verdicts.count(verdict)
                    for verdict in ("met", "partial", "missing", "unverified")
                },
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        return evaluation

    tasks = [
        asyncio.ensure_future(evaluate_one(candidate_id))
        for candidate_id in candidate_pool.candidate_ids
    ]

    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _merge_claims(
    current: CandidateEvaluation, fresh: CandidateEvaluation, requirement_ids: set[str]
) -> CandidateEvaluation:
    """Take the re-evaluated claims for ``requirement_ids`` and keep every other claim.

    Claims that already passed verification stay as they were, so a re-evaluation
    can only change what was rejected.
    """
    fresh_by_id = {claim.requirement_id: claim for claim in fresh.claims}
    claims = [
        fresh_by_id.get(claim.requirement_id, claim)
        if claim.requirement_id in requirement_ids
        else claim
        for claim in current.claims
    ]
    return CandidateEvaluation(candidate_id=current.candidate_id, claims=claims)


def _apply_downgrades(
    current: CandidateEvaluation, result: VerificationResult
) -> tuple[CandidateEvaluation, VerificationResult, int]:
    """Score "real but related" evidence as partial at once, instead of re-evaluating it.

    Only true rejections (fake, unrelated or skills-list evidence) go back to the Evaluator.
    """
    downgrade_ids = {
        item.claim.requirement_id
        for item in result.rejected
        if item.reason.startswith(DOWNGRADE_PREFIX)
    }
    if not downgrade_ids:
        return current, result, 0

    claims = [
        claim.model_copy(update={"verdict": "partial"})
        if claim.requirement_id in downgrade_ids
        else claim
        for claim in current.claims
    ]
    rejected = [r for r in result.rejected if r.claim.requirement_id not in downgrade_ids]
    return (
        CandidateEvaluation(candidate_id=current.candidate_id, claims=claims),
        VerificationResult(
            candidate_id=result.candidate_id, passed=not rejected, rejected=rejected
        ),
        len(downgrade_ids),
    )


async def verify_candidates(
    requirements: RequirementSet,
    evaluations: list[CandidateEvaluation],
    mcp_client: Client,
    *,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    tracer: RunTracer | None = None,
) -> tuple[list[CandidateEvaluation], list[dict[str, Any]]]:
    """Verify every candidate's claims and send rejections back to the Evaluator (SPEC 4.5).

    For each candidate: verify; while claims are rejected and fewer than
    ``max_verify_rounds`` re-evaluations have run, re-evaluate that candidate with
    the rejections as feedback and verify only the replaced claims. Claims still
    rejected after the cap are downgraded to ``unverified``, which scores nothing.

    Returns the final evaluations and one summary per candidate (first-pass and
    final rejection counts), which the evaluation report uses for the
    unsupported-claim rate. Like evaluation, one failure cancels the rest.
    """
    settings = settings or get_settings()
    semaphore = asyncio.Semaphore(settings.eval_concurrency)

    async def verify_one(evaluation: CandidateEvaluation) -> tuple[CandidateEvaluation, dict]:
        candidate_id = evaluation.candidate_id
        started = time.perf_counter()
        current = evaluation
        reevaluations = 0

        async with semaphore:
            result = await run_verifier_agent(
                requirements, current, mcp_client, llm_client=llm_client, settings=settings
            )
            first_pass = list(result.rejected)
            current, result, downgraded = _apply_downgrades(current, result)

            while result.rejected and reevaluations < settings.max_verify_rounds:
                reevaluations += 1
                rejected_ids = {item.claim.requirement_id for item in result.rejected}
                fresh = await run_evaluator_agent(
                    requirements,
                    candidate_id,
                    mcp_client,
                    llm_client=llm_client,
                    settings=settings,
                    feedback=result.rejected,
                )
                current = _merge_claims(current, fresh, rejected_ids)
                replaced = CandidateEvaluation(
                    candidate_id=candidate_id,
                    claims=[c for c in current.claims if c.requirement_id in rejected_ids],
                )
                result = await run_verifier_agent(
                    requirements, replaced, mcp_client, llm_client=llm_client, settings=settings
                )
                current, result, more = _apply_downgrades(current, result)
                downgraded += more

        unverified_ids = {item.claim.requirement_id for item in result.rejected}
        if unverified_ids:
            current = CandidateEvaluation(
                candidate_id=candidate_id,
                claims=[
                    claim.model_copy(update={"verdict": "unverified"})
                    if claim.requirement_id in unverified_ids
                    else claim
                    for claim in current.claims
                ],
            )

        checked = sum(claim.verdict in ("met", "partial") for claim in evaluation.claims)
        summary = {
            "candidate_id": candidate_id,
            "claims_checked": checked,
            "first_pass_rejected": len(first_pass),
            "downgraded_to_partial": downgraded,
            "reevaluations": reevaluations,
            "unverified": len(unverified_ids),
            "first_pass_reasons": [
                {"requirement_id": item.claim.requirement_id, "reason": item.reason}
                for item in first_pass
            ],
        }

        if tracer is not None:
            tracer.event(
                "verifying",
                "candidate_verified",
                agent="verifier",
                input_data={"candidate_id": candidate_id},
                output_data={k: v for k, v in summary.items() if k != "candidate_id"},
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

        return current, summary

    tasks = [asyncio.ensure_future(verify_one(evaluation)) for evaluation in evaluations]

    try:
        results = list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    return [evaluation for evaluation, _ in results], [summary for _, summary in results]


def rank_candidates(
    requirements: RequirementSet,
    evaluations: list[CandidateEvaluation],
) -> list[ShortlistEntry]:
    """Score and rank candidates, placing missing-must-have candidates last."""
    ranked = []

    for evaluation in evaluations:
        score, flags = score_candidate(requirements, evaluation)

        ranked.append(
            {
                "candidate_id": evaluation.candidate_id,
                "score": score,
                "flags": flags,
                "evaluation": evaluation,
            }
        )

    ranked.sort(
        key=lambda candidate: (
            any(
                flag in candidate["flags"] for flag in ("missing_must_have", "unverified_must_have")
            ),
            -candidate["score"],
            candidate["candidate_id"],
        )
    )

    return [
        ShortlistEntry(
            rank=index,
            candidate_id=candidate["candidate_id"],
            score=candidate["score"],
            flags=candidate["flags"],
            evaluation=candidate["evaluation"],
        )
        for index, candidate in enumerate(ranked, start=1)
    ]


async def prepare_screening(
    job_id: str,
    mcp_client: Client,
    *,
    recruiter_answers: dict[str, Any] | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    on_stage: StageCallback | None = None,
    tracer: RunTracer | None = None,
) -> ClarificationRequest | tuple[RequirementSet, CandidatePool]:
    """Run requirements analysis, pause for clarification, then search resumes."""
    settings = settings or get_settings()

    timer = _StageTimer(llm_client)
    try:
        requirements_result = await run_requirements_agent(
            job_id,
            mcp_client,
            recruiter_answers=recruiter_answers,
            llm_client=llm_client,
            settings=settings,
        )
    except BaseException:
        _trace_stage_failure(tracer, "requirements", "requirements", timer)
        raise

    if isinstance(requirements_result, ClarificationRequest):
        if tracer is not None:
            tracer.event(
                "requirements",
                "clarification_requested",
                agent="requirements",
                input_data={"job_id": job_id},
                output_data={"question_ids": [q.id for q in requirements_result.questions]},
                **timer.fields(),
            )
        return requirements_result

    if tracer is not None:
        tracer.event(
            "requirements",
            "agent_completed",
            agent="requirements",
            input_data={
                "job_id": job_id,
                "recruiter_answers": len(recruiter_answers or {}),
            },
            output_data={
                "requirement_ids": [r.id for r in requirements_result.requirements],
                "must_haves": sum(r.kind == "must" for r in requirements_result.requirements),
            },
            **timer.fields(),
        )

    if on_stage is not None:
        on_stage("searching")

    search_rounds: list[dict[str, Any]] = []

    def trace_search_round(search_round: dict[str, Any]) -> None:
        search_rounds.append(search_round)
        if tracer is not None:
            tracer.event(
                "searching",
                "search_round",
                agent="search",
                round_number=search_round["round"],
                input_data={"queries": search_round["queries"]},
                output_data={
                    key: value
                    for key, value in search_round.items()
                    if key not in ("round", "queries")
                },
            )

    timer = _StageTimer(llm_client)
    try:
        candidate_pool = await run_search_agent(
            requirements_result,
            mcp_client,
            trace=trace_search_round,
            settings=settings,
        )
    except BaseException:
        _trace_stage_failure(tracer, "searching", "search", timer)
        raise

    if tracer is not None:
        last_round = search_rounds[-1] if search_rounds else {}
        tracer.event(
            "searching",
            "agent_completed",
            agent="search",
            input_data={"max_rounds": settings.max_search_rounds},
            output_data={
                "rounds": len(candidate_pool.queries),
                # "round_cap" means the pool is whatever the last round found,
                # not a pool the agent judged good enough.
                "stop_reason": last_round.get("decision"),
                "strong_candidates": last_round.get("strong_candidates"),
                "candidate_ids": candidate_pool.candidate_ids,
            },
            **timer.fields(),
        )

    return requirements_result, candidate_pool


async def run_screening_pipeline(
    job_id: str,
    mcp_client: Client,
    *,
    recruiter_answers: dict[str, Any] | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
    on_stage: StageCallback | None = None,
    tracer: RunTracer | None = None,
) -> (
    ClarificationRequest
    | tuple[
        RequirementSet,
        CandidatePool,
        list[CandidateEvaluation],
        list[ShortlistEntry],
    ]
):
    """Run requirements, search, evaluation, verification, scoring, and ranking."""

    settings = settings or get_settings()

    screening = await prepare_screening(
        job_id,
        mcp_client,
        recruiter_answers=recruiter_answers,
        llm_client=llm_client,
        settings=settings,
        on_stage=on_stage,
        tracer=tracer,
    )

    if isinstance(screening, ClarificationRequest):
        return screening

    requirements, candidate_pool = screening

    if on_stage is not None:
        on_stage("evaluating")

    timer = _StageTimer(llm_client)
    try:
        evaluations = await evaluate_candidates(
            requirements,
            candidate_pool,
            mcp_client,
            llm_client=llm_client,
            settings=settings,
            tracer=tracer,
        )
    except BaseException:
        _trace_stage_failure(tracer, "evaluating", "evaluator", timer)
        raise

    if tracer is not None:
        tracer.event(
            "evaluating",
            "stage_completed",
            agent="evaluator",
            output_data={"candidates": len(evaluations)},
            **timer.fields(),
        )

    if on_stage is not None:
        on_stage("verifying")

    timer = _StageTimer(llm_client)
    try:
        evaluations, summaries = await verify_candidates(
            requirements,
            evaluations,
            mcp_client,
            llm_client=llm_client,
            settings=settings,
            tracer=tracer,
        )
    except BaseException:
        _trace_stage_failure(tracer, "verifying", "verifier", timer)
        raise

    if tracer is not None:
        tracer.event(
            "verifying",
            "stage_completed",
            agent="verifier",
            output_data={
                "candidates": len(summaries),
                "claims_checked": sum(s["claims_checked"] for s in summaries),
                "first_pass_rejected": sum(s["first_pass_rejected"] for s in summaries),
                "reevaluations": sum(s["reevaluations"] for s in summaries),
                "unverified": sum(s["unverified"] for s in summaries),
            },
            **timer.fields(),
        )

    shortlist = rank_candidates(requirements, evaluations)

    if tracer is not None:
        tracer.event(
            "ranking",
            "shortlist_ranked",
            output_data={
                "ranked": [
                    {"candidate_id": e.candidate_id, "score": e.score, "flags": e.flags}
                    for e in shortlist
                ],
            },
        )

    return requirements, candidate_pool, evaluations, shortlist
