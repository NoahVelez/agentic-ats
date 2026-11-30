"""Sample the Verifier's LLM judge (step 2) for a hand check of its decisions.

Runs the real Evaluator and the Verifier's two steps once on the eight cases in
eval/README.md, with the answer key's requirements (as in gold mode), and records every claim
the LLM judge saw: the requirement, the claimed verdict, the quote, and the judge's decision
(supported, downgrade to partial, or reject). Then picks five by a rule fixed before anyone
looks at them: shuffled with a fixed seed, two the judge accepted, one it downgraded, two it
rejected (topped up from the rest if a group is short).

    uv run python scripts/judge_sample.py           # needs LLM_PROVIDER, LLM_MODEL, LLM_API_KEY
    uv run python scripts/judge_sample.py --score   # free: score saved decisions against the key

The first form writes eval/results/judge-check/judgments.json (every decision) and blind.md
(the five, without the judge's answers, for a person to grade first). ``--score`` reads
judgments.json back and checks every decision against the answer key: accepting is right when
the evidence really is at the claimed level or better, downgrading is right when the truth is
partial, and rejecting is right when the truth is missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import ats  # noqa: F401
except ImportError:  # allow running without installing the package
    sys.path.insert(0, str(ROOT / "src"))

from fastmcp import Client  # noqa: E402

from ats.agents.evaluator import run_evaluator_agent  # noqa: E402
from ats.agents.verifier import DOWNGRADE_PREFIX, check_quotes, check_support  # noqa: E402
from ats.config import Settings  # noqa: E402
from ats.data import load_answer_key  # noqa: E402
from ats.llm import create_llm_client  # noqa: E402
from ats.mcp_server import Runtime, create_mcp  # noqa: E402
from ats.models import RequirementSet  # noqa: E402

CASES = [
    "cand_0005",
    "cand_0004",
    "cand_0008",
    "cand_0001",
    "cand_0010",
    "cand_0013",
    "cand_0002",
    "cand_0003",
]
OUT = ROOT / "eval" / "results" / "judge-check"
SEED = 7
PICK = {"accepted": 2, "downgraded": 1, "rejected": 2}


async def main() -> None:
    settings = Settings()
    key = load_answer_key(settings.data_dir).jobs[0]
    requirements = RequirementSet(job_id=key.job_id, requirements=key.requirements)
    by_req = {r.id: r for r in key.requirements}
    llm = create_llm_client(settings)
    judgments = []

    async with Client(create_mcp(Runtime(settings))) as client:
        for cid in CASES:
            evaluation = await run_evaluator_agent(
                requirements, cid, client, llm_client=llm, settings=settings
            )
            passed, _ = await check_quotes(evaluation, client)
            rejected = await check_support(requirements, passed, llm_client=llm, settings=settings)
            decided = {r.claim.requirement_id: r.reason for r in rejected}
            for claim in passed:
                reason = decided.get(claim.requirement_id)
                if reason is None:
                    decision = "accepted"
                elif reason.startswith(DOWNGRADE_PREFIX):
                    decision = "downgraded"
                else:
                    decision = "rejected"
                req = by_req[claim.requirement_id]
                judgments.append(
                    {
                        "candidate_id": cid,
                        "requirement_id": claim.requirement_id,
                        "requirement": req.text,
                        "accepted_equivalents": req.equivalents,
                        "claimed_verdict": claim.verdict,
                        "quote": claim.quote,
                        "chunk_id": claim.chunk_id,
                        "judge_decision": decision,
                        "judge_reason": reason,
                    }
                )

    rng = random.Random(SEED)
    rng.shuffle(judgments)
    sample = []
    for group, n in PICK.items():
        sample += [j for j in judgments if j["judge_decision"] == group][:n]
    rest = [j for j in judgments if j not in sample]
    sample += rest[: 5 - len(sample)]
    rng.shuffle(sample)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "judgments.json").write_text(
        json.dumps({"all": judgments, "sample": sample}, indent=2), encoding="utf-8"
    )
    lines = ["# Hand check of the LLM judge: grade these before reading judgments.json", ""]
    for i, j in enumerate(sample, 1):
        lines += [
            f"## Case {i}: {j['requirement_id']}, claimed `{j['claimed_verdict']}`",
            f"- Requirement: {j['requirement']}",
            f"- Accepted equivalents: {', '.join(j['accepted_equivalents']) or 'none'}",
            f'- Quote: "{j["quote"]}"',
            "- Your grade (supported / should be partial / reject):",
            "",
        ]
    (OUT / "blind.md").write_text("\n".join(lines), encoding="utf-8")
    counts = {g: sum(j["judge_decision"] == g for j in judgments) for g in PICK}
    print(f"{len(judgments)} judge decisions {counts}; 5 sampled -> {OUT / 'blind.md'}")


RANK = {"missing": 0, "partial": 1, "met": 2}


def judge_was_right(decision: str, claimed: str, truth: str) -> bool:
    if decision == "accepted":
        return RANK[truth] >= RANK[claimed]
    if decision == "downgraded":
        return truth == "partial"
    return truth == "missing"


def score() -> None:
    settings = Settings()
    key = load_answer_key(settings.data_dir).jobs[0]
    truth = {
        (c.candidate_id, r.requirement_id): r.verdict
        for c in key.candidates
        for r in c.requirements
    }
    judgments = json.loads((OUT / "judgments.json").read_text(encoding="utf-8"))["all"]
    print(f"{'decision':<11} {'count':>5} {'right':>5}")
    total = 0
    for group in PICK:
        rows = [j for j in judgments if j["judge_decision"] == group]
        right = sum(
            judge_was_right(
                group, j["claimed_verdict"], truth[(j["candidate_id"], j["requirement_id"])]
            )
            for j in rows
        )
        total += right
        print(f"{group:<11} {len(rows):>5} {right:>5}")
    print(f"{'total':<11} {len(judgments):>5} {total:>5}  ({total / len(judgments):.0%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="score saved decisions; no LLM")
    if parser.parse_args().score:
        score()
    else:
        asyncio.run(main())
