import json
from types import SimpleNamespace

import pytest

from ats.agents.evaluator import (
    parse_model_response,
    run_evaluator_agent,
)
from ats.models import Requirement, RequirementSet


class FakeLLMClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def complete(self, system, user):
        self.calls.append({"system": system, "user": user})
        return self.response


class FakeMCPClient:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))

        if name == "get_candidate_chunks":
            return SimpleNamespace(
                is_error=False,
                data=self.chunks,
                structured_content=None,
            )

        if name == "search_candidate":
            return SimpleNamespace(
                is_error=False,
                data=self.chunks,
                structured_content=None,
            )

        return SimpleNamespace(
            is_error=True,
            data=None,
            structured_content=None,
        )


@pytest.fixture
def requirements():
    return RequirementSet(
        job_id="job_001",
        requirements=[
            Requirement(
                id="R1",
                text="Experience with Python",
                kind="must",
                weight=3,
                equivalents=[],
                assumption=None,
            ),
            Requirement(
                id="R2",
                text="Experience with SQL",
                kind="nice",
                weight=2,
                equivalents=[],
                assumption=None,
            ),
        ],
    )


@pytest.fixture
def chunks():
    return [
        {
            "chunk_id": "chunk_001",
            "candidate_id": "candidate_001",
            "section": "experience",
            "text": "Developed Python applications for data analysis.",
        },
        {
            "chunk_id": "chunk_002",
            "candidate_id": "candidate_001",
            "section": "projects",
            "text": "Used SQL to query and analyze business data.",
        },
    ]


def valid_evaluation():
    return {
        "candidate_id": "candidate_001",
        "claims": [
            {
                "requirement_id": "R1",
                "verdict": "met",
                "quote": "Developed Python applications for data analysis.",
                "chunk_id": "chunk_001",
                "reasoning": "The candidate used Python in data analysis.",
            },
            {
                "requirement_id": "R2",
                "verdict": "met",
                "quote": "Used SQL to query and analyze business data.",
                "chunk_id": "chunk_002",
                "reasoning": "The candidate used SQL to analyze data.",
            },
        ],
    }


def test_parse_model_response_valid_json():
    result = parse_model_response('{"candidate_id": "candidate_001", "claims": []}')
    assert result["candidate_id"] == "candidate_001"


def test_parse_model_response_rejects_invalid_json():
    with pytest.raises(ValueError):
        parse_model_response("not valid JSON")


@pytest.mark.asyncio
async def test_evaluator_returns_candidate_evaluation(requirements, chunks):
    llm = FakeLLMClient(json.dumps(valid_evaluation()))
    mcp = FakeMCPClient(chunks)

    result = await run_evaluator_agent(
        requirements=requirements,
        candidate_id="candidate_001",
        mcp_client=mcp,
        llm_client=llm,
    )

    assert result.candidate_id == "candidate_001"
    assert len(result.claims) == 2
    assert result.claims[0].verdict == "met"
    assert result.claims[1].verdict == "met"


@pytest.mark.asyncio
async def test_evaluator_calls_required_mcp_tools(requirements, chunks):
    llm = FakeLLMClient(json.dumps(valid_evaluation()))
    mcp = FakeMCPClient(chunks)

    await run_evaluator_agent(
        requirements=requirements,
        candidate_id="candidate_001",
        mcp_client=mcp,
        llm_client=llm,
    )

    called_tools = [call[0] for call in mcp.calls]

    assert "get_candidate_chunks" in called_tools
    assert "search_candidate" in called_tools


@pytest.mark.asyncio
async def test_evaluator_rejects_wrong_candidate_id(requirements, chunks):
    evaluation = valid_evaluation()
    evaluation["candidate_id"] = "different_candidate"

    llm = FakeLLMClient(json.dumps(evaluation))
    mcp = FakeMCPClient(chunks)

    with pytest.raises(ValueError):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=mcp,
            llm_client=llm,
        )


@pytest.mark.asyncio
async def test_evaluator_rejects_missing_requirement_claim(requirements, chunks):
    evaluation = valid_evaluation()
    evaluation["claims"].pop()

    llm = FakeLLMClient(json.dumps(evaluation))
    mcp = FakeMCPClient(chunks)

    with pytest.raises(ValueError):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=mcp,
            llm_client=llm,
        )


@pytest.mark.asyncio
async def test_evaluator_rejects_met_claim_without_quote(requirements, chunks):
    evaluation = valid_evaluation()
    evaluation["claims"][0]["quote"] = ""

    llm = FakeLLMClient(json.dumps(evaluation))
    mcp = FakeMCPClient(chunks)

    with pytest.raises(ValueError):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=mcp,
            llm_client=llm,
        )


async def test_evaluator_accepts_fastmcp_dataclass_chunks(requirements, chunks):
    """Regression: FastMCP returns generated dataclass ``Root`` objects,
    which have attributes but no ``model_dump``. The Evaluator used to
    reject them with "Invalid candidate chunk returned by MCP"."""
    from dataclasses import make_dataclass

    Root = make_dataclass(
        "Root",
        [("chunk_id", str), ("candidate_id", str), ("section", str), ("text", str)],
    )
    llm = FakeLLMClient(json.dumps(valid_evaluation()))
    mcp = FakeMCPClient([Root(**chunk) for chunk in chunks])

    result = await run_evaluator_agent(
        requirements=requirements,
        candidate_id="candidate_001",
        mcp_client=mcp,
        llm_client=llm,
    )

    assert result.candidate_id == "candidate_001"
    assert "chunk_001" in llm.calls[0]["user"]


async def test_evaluator_rejects_malformed_chunk(requirements):
    llm = FakeLLMClient(json.dumps(valid_evaluation()))
    mcp = FakeMCPClient([{"chunk_id": "chunk_001"}])

    with pytest.raises(ValueError, match="Invalid candidate chunk"):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=mcp,
            llm_client=llm,
        )


def test_parse_model_response_accepts_prose_around_json():
    response = (
        'Evaluation complete.\n```json\n{"candidate_id": "candidate_001", "claims": []}\n```\nDone.'
    )

    assert parse_model_response(response)["candidate_id"] == "candidate_001"


# --- Omitted evidence fields and the bounded retry ---------------------------------------------


class SequenceLLMClient:
    """Fake LLM client that returns the given responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, system, user):
        self.calls.append({"system": system, "user": user})
        return self.responses[len(self.calls) - 1]


def evaluation_with_missing_claim_omitting_evidence_keys():
    """Shape seen live from Claude: a missing claim with no quote/chunk_id keys at all."""
    evaluation = valid_evaluation()
    evaluation["claims"][1] = {
        "requirement_id": "R2",
        "verdict": "missing",
        "reasoning": "No SQL experience is shown.",
    }
    return evaluation


@pytest.mark.asyncio
async def test_evaluator_accepts_missing_claim_that_omits_quote_and_chunk_id(requirements, chunks):
    llm = FakeLLMClient(json.dumps(evaluation_with_missing_claim_omitting_evidence_keys()))

    result = await run_evaluator_agent(
        requirements=requirements,
        candidate_id="candidate_001",
        mcp_client=FakeMCPClient(chunks),
        llm_client=llm,
    )

    missing = result.claims[1]
    assert (missing.verdict, missing.quote, missing.chunk_id) == ("missing", None, None)
    # The met claim's evidence is untouched, and no retry was needed.
    assert result.claims[0].chunk_id == "chunk_001"
    assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["met", "partial"])
@pytest.mark.parametrize("omitted", [("quote",), ("chunk_id",), ("quote", "chunk_id")])
async def test_evaluator_still_rejects_met_or_partial_claim_that_omits_evidence(
    requirements, chunks, verdict, omitted
):
    evaluation = valid_evaluation()
    evaluation["claims"][0]["verdict"] = verdict
    for key in omitted:
        del evaluation["claims"][0][key]

    llm = FakeLLMClient(json.dumps(evaluation))

    with pytest.raises(ValueError, match="R1 needs a quote and chunk_id"):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=FakeMCPClient(chunks),
            llm_client=llm,
        )


@pytest.mark.asyncio
async def test_evaluator_retries_once_after_an_invalid_response(requirements, chunks):
    invalid = valid_evaluation()
    invalid["claims"].pop()  # no claim for R2

    llm = SequenceLLMClient(json.dumps(invalid), json.dumps(valid_evaluation()))

    result = await run_evaluator_agent(
        requirements=requirements,
        candidate_id="candidate_001",
        mcp_client=FakeMCPClient(chunks),
        llm_client=llm,
    )

    assert [claim.requirement_id for claim in result.claims] == ["R1", "R2"]
    assert len(llm.calls) == 2
    # The retry tells the model what was wrong; the first prompt did not.
    assert "previous response was rejected" not in llm.calls[0]["user"]
    assert "exactly one claim for every requirement" in llm.calls[1]["user"]


@pytest.mark.asyncio
async def test_evaluator_retry_is_bounded(requirements, chunks):
    llm = FakeLLMClient("not JSON at all")

    with pytest.raises(ValueError, match="invalid after 2 attempts"):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=FakeMCPClient(chunks),
            llm_client=llm,
        )

    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_evaluator_does_not_retry_errors_raised_by_the_llm_client(requirements, chunks):
    class TruncatingLLM:
        calls = 0

        async def complete(self, system, user):
            TruncatingLLM.calls += 1
            raise ValueError("Claude response was truncated at max_tokens=16000.")

    with pytest.raises(ValueError, match="truncated"):
        await run_evaluator_agent(
            requirements=requirements,
            candidate_id="candidate_001",
            mcp_client=FakeMCPClient(chunks),
            llm_client=TruncatingLLM(),
        )

    assert TruncatingLLM.calls == 1
