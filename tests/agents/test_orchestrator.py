from unittest.mock import AsyncMock

import pytest

from ats.models import (
    CandidateEvaluation,
    CandidatePool,
    Claim,
    ClarificationRequest,
    Question,
    Requirement,
    RequirementSet,
)
from ats.orchestrator import (
    prepare_screening,
    rank_candidates,
    run_screening_pipeline,
    score_candidate,
)


def make_requirements():
    return RequirementSet(
        job_id="job-001",
        requirements=[
            Requirement(
                id="r1",
                text="Python experience",
                kind="must",
                weight=3,
            ),
            Requirement(
                id="r2",
                text="SQL experience",
                kind="nice",
                weight=2,
            ),
        ],
    )


def test_score_candidate():
    requirements = make_requirements()
    evaluation = CandidateEvaluation(
        candidate_id="candidate-001",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="met",
                quote="Used Python for data analysis",
                chunk_id="chunk-1",
                reasoning="Direct evidence",
            ),
            Claim(
                requirement_id="r2",
                verdict="partial",
                quote="Worked with relational databases",
                chunk_id="chunk-2",
                reasoning="Partial evidence",
            ),
        ],
    )

    score, flags = score_candidate(requirements, evaluation)
    assert score == 4.0
    assert flags == []


def test_missing_must_have_adds_flag():
    requirements = make_requirements()
    evaluation = CandidateEvaluation(
        candidate_id="candidate-002",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="missing",
                quote=None,
                chunk_id=None,
                reasoning="No supporting evidence",
            ),
            Claim(
                requirement_id="r2",
                verdict="met",
                quote="Used SQL",
                chunk_id="chunk-3",
                reasoning="Direct evidence",
            ),
        ],
    )

    score, flags = score_candidate(requirements, evaluation)
    assert score == 2.0
    assert flags == ["missing_must_have"]


def test_unverified_claim_does_not_contribute():
    requirements = make_requirements()
    evaluation = CandidateEvaluation(
        candidate_id="candidate-003",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="unverified",
                quote=None,
                chunk_id=None,
                reasoning="Verification failed",
            ),
        ],
    )

    score, flags = score_candidate(requirements, evaluation)
    assert score == 0.0
    assert flags == ["unverified_must_have"]


def test_rank_candidates_places_missing_must_have_last():
    requirements = make_requirements()

    eligible = CandidateEvaluation(
        candidate_id="candidate-001",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="met",
                quote="Python experience",
                chunk_id="chunk-1",
                reasoning="Evidence found",
            ),
        ],
    )

    missing_must = CandidateEvaluation(
        candidate_id="candidate-002",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="missing",
                quote=None,
                chunk_id=None,
                reasoning="No evidence",
            ),
            Claim(
                requirement_id="r2",
                verdict="met",
                quote="SQL experience",
                chunk_id="chunk-2",
                reasoning="Evidence found",
            ),
        ],
    )

    shortlist = rank_candidates(requirements, [missing_must, eligible])

    assert shortlist[0].candidate_id == "candidate-001"
    assert shortlist[1].candidate_id == "candidate-002"
    assert "missing_must_have" in shortlist[1].flags


def test_rank_candidates_places_unverified_must_have_last():
    requirements = RequirementSet(
        job_id="job-001",
        requirements=[
            Requirement(
                id="r1",
                text="Python experience",
                kind="must",
                weight=1,
            ),
            Requirement(
                id="r2",
                text="SQL experience",
                kind="nice",
                weight=10,
            ),
        ],
    )
    verified_must = CandidateEvaluation(
        candidate_id="candidate-001",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="met",
                quote="Python experience",
                chunk_id="chunk-1",
                reasoning="Evidence found",
            ),
        ],
    )
    unverified_must = CandidateEvaluation(
        candidate_id="candidate-002",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="unverified",
                quote=None,
                chunk_id=None,
                reasoning="Verification failed",
            ),
            Claim(
                requirement_id="r2",
                verdict="met",
                quote="SQL experience",
                chunk_id="chunk-2",
                reasoning="Evidence found",
            ),
        ],
    )

    shortlist = rank_candidates(requirements, [unverified_must, verified_must])

    assert shortlist[0].candidate_id == "candidate-001"
    assert shortlist[1].candidate_id == "candidate-002"
    assert shortlist[1].flags == ["unverified_must_have"]


@pytest.mark.asyncio
async def test_pipeline_returns_clarification_request(monkeypatch):
    clarification = ClarificationRequest(
        questions=[
            Question(
                id="q1",
                text="How many years of Python experience are required?",
            )
        ]
    )

    mock_prepare = AsyncMock(return_value=clarification)

    monkeypatch.setattr(
        "ats.orchestrator.prepare_screening",
        mock_prepare,
    )

    result = await run_screening_pipeline(
        "job-001",
        AsyncMock(),
    )

    assert isinstance(result, ClarificationRequest)
    assert len(result.questions) == 1
    mock_prepare.assert_awaited_once()


@pytest.mark.asyncio
async def test_pipeline_returns_ranked_shortlist(monkeypatch):
    requirements = make_requirements()

    pool = CandidatePool(
        candidate_ids=["candidate-001"],
        queries=[],
    )

    evaluation = CandidateEvaluation(
        candidate_id="candidate-001",
        claims=[
            Claim(
                requirement_id="r1",
                verdict="met",
                quote="Used Python",
                chunk_id="chunk-1",
                reasoning="Direct evidence",
            ),
        ],
    )

    async def mock_prepare(*args, **kwargs):
        return requirements, pool

    async def mock_evaluate(*args, **kwargs):
        return [evaluation]

    monkeypatch.setattr(
        "ats.orchestrator.prepare_screening",
        mock_prepare,
    )
    monkeypatch.setattr(
        "ats.orchestrator.evaluate_candidates",
        mock_evaluate,
    )

    async def mock_verify(requirements, evaluations, *args, **kwargs):
        return evaluations, []

    monkeypatch.setattr("ats.orchestrator.verify_candidates", mock_verify)

    result = await run_screening_pipeline(
        "job-001",
        AsyncMock(),
    )

    assert result[0] == requirements
    assert result[1] == pool
    assert len(result[2]) == 1
    assert result[3][0].candidate_id == "candidate-001"
    assert result[3][0].score == 3.0


async def test_pipeline_reports_search_evaluation_and_verification_stages(monkeypatch):
    requirements = make_requirements()
    pool = CandidatePool(candidate_ids=["candidate-001"], queries=[])
    stages = []

    async def mock_requirements(*args, **kwargs):
        stages.append("requirements-ran")
        return requirements

    async def mock_search(*args, **kwargs):
        stages.append("search-ran")
        return pool

    async def mock_evaluate(*args, **kwargs):
        stages.append("evaluate-ran")
        return []

    monkeypatch.setattr("ats.orchestrator.run_requirements_agent", mock_requirements)
    monkeypatch.setattr("ats.orchestrator.run_search_agent", mock_search)
    monkeypatch.setattr("ats.orchestrator.evaluate_candidates", mock_evaluate)

    await run_screening_pipeline("job-001", AsyncMock(), on_stage=stages.append)

    assert stages == [
        "requirements-ran",
        "searching",
        "search-ran",
        "evaluating",
        "evaluate-ran",
        "verifying",
    ]


async def test_clarification_pause_does_not_report_later_stages(monkeypatch):
    clarification = ClarificationRequest(questions=[Question(id="Q1", text="Is SQL required?")])
    stages = []

    monkeypatch.setattr(
        "ats.orchestrator.run_requirements_agent",
        AsyncMock(return_value=clarification),
    )
    mock_search = AsyncMock()
    monkeypatch.setattr("ats.orchestrator.run_search_agent", mock_search)

    result = await prepare_screening("job-001", AsyncMock(), on_stage=stages.append)

    assert result is clarification
    assert stages == []
    mock_search.assert_not_awaited()


# --- INC-003: a failed evaluation must not leave the others running ---------------------------


@pytest.mark.asyncio
async def test_failed_evaluation_cancels_the_other_evaluations(monkeypatch):
    import asyncio

    from ats.config import Settings
    from ats.models import CandidatePool
    from ats.orchestrator import evaluate_candidates

    started, cancelled = [], []

    async def fake_evaluator(requirements, candidate_id, mcp_client, **kwargs):
        started.append(candidate_id)
        if candidate_id == "bad":
            await asyncio.sleep(0.01)
            raise ValueError("Evaluator output was invalid after 2 attempts")
        try:
            await asyncio.sleep(30)  # would hold an LLM call or an MCP session
        except asyncio.CancelledError:
            cancelled.append(candidate_id)
            raise

    monkeypatch.setattr("ats.orchestrator.run_evaluator_agent", fake_evaluator)
    pool = CandidatePool(candidate_ids=["bad", "c1", "c2", "c3", "c4", "c5", "c6"], queries=[])

    with pytest.raises(ValueError, match="invalid after 2 attempts"):
        await asyncio.wait_for(
            evaluate_candidates(
                make_requirements(),
                pool,
                mcp_client=None,
                settings=Settings(_env_file=None, eval_concurrency=3),
            ),
            timeout=5,
        )

    # Every evaluation that started (including one that took the slot "bad"
    # freed) was cancelled mid-call; the rest never started. Nothing is left pending.
    assert {"c1", "c2"} <= set(cancelled)
    assert sorted(cancelled) == sorted(c for c in started if c != "bad")
    assert len(started) < len(pool.candidate_ids)
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert pending == []
