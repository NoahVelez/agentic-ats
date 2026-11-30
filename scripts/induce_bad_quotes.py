"""Induced failure (INC-009): an Evaluator that quotes resumes slightly wrong. No API key needed.

A scripted stand-in for the LLM evaluates the six hidden gems against the answer-key
requirements, and on purpose:

    R1, R2   quotes a real line from the candidate's resume, word for word (honest)
    R3, R4   paraphrases a real line: same meaning, a few words changed (SPEC §14 failure #2)
    R5       quotes another candidate's line and cites that candidate's chunk (forged)

Everything else is real: the MCP server, the vector store, the orchestrator's verify loop and the
Verifier's quote check. The scripted model accepts every quote that reaches the Verifier's LLM
step, so this run tests the deterministic step alone.

It prints each candidate's score with and without the verify loop, and the unsupported-claim
rates from the evaluation metrics. If the Verifier or the metric were broken, the "with Verifier"
scores would match the "without" ones and the after-loop rate would stay high.

    uv run python scripts/induce_bad_quotes.py
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import ats  # noqa: F401
except ImportError:  # allow running without installing the package
    sys.path.insert(0, str(ROOT / "src"))

from fastmcp import Client  # noqa: E402

from ats.config import Settings  # noqa: E402
from ats.data import load_answer_key  # noqa: E402
from ats.eval import metrics  # noqa: E402
from ats.mcp_server import Runtime, create_mcp  # noqa: E402
from ats.models import CandidatePool, RequirementSet  # noqa: E402
from ats.orchestrator import evaluate_candidates, score_candidate, verify_candidates  # noqa: E402

PARAPHRASE = [
    ("Led", "Headed"),
    ("led", "headed"),
    ("Built", "Created"),
    ("built", "created"),
    ("team", "group"),
    ("analysts", "analytics staff"),
    ("weekly", "every week"),
]


def paraphrase(text: str) -> str:
    for old, new in PARAPHRASE:
        if re.search(rf"\b{old}\b", text):
            return re.sub(rf"\b{old}\b", new, text, count=1)
    return "In short, " + text[0].lower() + text[1:]


class BadQuotingLLM:
    """Plays the Evaluator (and an all-accepting Verifier step 2) without any API call."""

    def __init__(self, stolen_chunk: dict) -> None:
        self.stolen = stolen_chunk
        self.tokens_in = self.tokens_out = 0
        self.cost_usd = 0.0

    async def complete(self, system: str, user: str) -> str:
        if system.startswith("You are the Verifier agent"):
            return '{"rejected": []}'

        candidate_id = re.search(r"Candidate ID: (\S+)", user).group(1)
        requirements = json.loads(user.split("Requirements:\n", 1)[1].split("\n\nResume", 1)[0])
        chunks = json.loads(
            user.split("Resume evidence retrieved through MCP:\n", 1)[1].split("\n\nReturn", 1)[0]
        )
        lines = [
            (c["chunk_id"], line.strip())
            for c in chunks
            if c["section"] == "experience"
            for line in c["text"].splitlines()
            if len(line.strip()) > 25
        ]
        claims = []
        for i, req in enumerate(requirements):
            chunk_id, line = lines[i % len(lines)]
            if req["id"] in ("R1", "R2"):
                quote = line
            elif req["id"] in ("R3", "R4"):
                quote = paraphrase(line)
            elif req["id"] == "R5":
                chunk_id, quote = self.stolen["chunk_id"], self.stolen["line"]
            else:
                claims.append(
                    {
                        "requirement_id": req["id"],
                        "verdict": "missing",
                        "quote": None,
                        "chunk_id": None,
                        "reasoning": "Not checked in this run.",
                    }
                )
                continue
            claims.append(
                {
                    "requirement_id": req["id"],
                    "verdict": "met",
                    "quote": quote,
                    "chunk_id": chunk_id,
                    "reasoning": "Induced failure INC-009.",
                }
            )
        return json.dumps({"candidate_id": candidate_id, "claims": claims})


async def main() -> None:
    settings = Settings()
    key = load_answer_key(settings.data_dir).jobs[0]
    runtime = Runtime(settings)
    requirements = RequirementSet(job_id=key.job_id, requirements=key.requirements)
    gems = [c.candidate_id for c in key.candidates if c.archetype == "hidden_gem"]
    victim = next(c for c in key.candidates if c.archetype == "clear_fit")
    proof = next(r for r in victim.requirements if r.proof)

    async with Client(create_mcp(runtime)) as client:
        victim_chunks = (
            await client.call_tool("get_candidate_chunks", {"candidate_id": victim.candidate_id})
        ).data
        stolen_chunk = next(c for c in victim_chunks if proof.proof in c.text)
        llm = BadQuotingLLM({"chunk_id": stolen_chunk.chunk_id, "line": proof.proof})

        pool = CandidatePool(candidate_ids=gems, queries=[])
        first = await evaluate_candidates(
            requirements, pool, client, llm_client=llm, settings=settings
        )
        final, summaries = await verify_candidates(
            requirements, first, client, llm_client=llm, settings=settings
        )

    print(f"Induced bad quotes on {len(gems)} hidden gems; stolen line from {victim.candidate_id}")
    print(
        f"{'candidate':<11}{'score without Verifier':>24}{'score with Verifier':>22}"
        f"{'unverified claims':>20}"
    )
    for before, after, summary in zip(first, final, summaries, strict=True):
        print(
            f"{before.candidate_id:<11}{score_candidate(requirements, before)[0]:>24.1f}"
            f"{score_candidate(requirements, after)[0]:>22.1f}{summary['unverified']:>20}"
        )
    rates = metrics.unsupported_claim_rates(summaries)
    print(json.dumps(rates, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
