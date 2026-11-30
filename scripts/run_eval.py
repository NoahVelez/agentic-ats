"""Evaluate the agentic system against both baselines on the planted answer key (SPEC §11).

Three systems face the same job and the same 50 synthetic resumes:

    keyword     BM25 ranking of the whole resume (no LLM)
    embedding   cosine similarity of the whole resume (no LLM)
    agentic     Requirements -> Search -> Evaluator -> Verifier -> ranking (the real pipeline)

plus a gold-requirements mode, which hands the answer key's requirements straight to the
Evaluator and Verifier for every planted (non-filler) candidate, so requirement-level verdicts
can be scored against the key.

    uv run python scripts/run_eval.py --baselines-only        # free: no LLM calls
    uv run python scripts/run_eval.py --runs 3 --gold         # full report

Reads the same settings as the server (LLM_*, EMBEDDING_*, DATA_DIR, CHROMA_DIR). Run
generate_data.py and ingest.py first. Writes eval/results/{timestamp}.json and a Markdown
summary beside it, plus each agentic run's trace.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
try:
    import ats  # noqa: F401
except ImportError:  # allow running without installing the package
    sys.path.insert(0, str(ROOT / "src"))

from fastmcp import Client  # noqa: E402

from ats.config import Settings  # noqa: E402
from ats.data import load_answer_key  # noqa: E402
from ats.eval import metrics  # noqa: E402
from ats.eval.report import estimate_cost, render_markdown  # noqa: E402
from ats.llm import BudgetedLLMClient, create_llm_client  # noqa: E402
from ats.mcp_server import Runtime, create_mcp  # noqa: E402
from ats.models import ClarificationRequest, RequirementSet  # noqa: E402
from ats.orchestrator import (  # noqa: E402
    RunTracer,
    evaluate_candidates,
    prepare_screening,
    rank_candidates,
    verify_candidates,
)
from ats.rag import baselines  # noqa: E402
from ats.tracing import TRACE_FILE  # noqa: E402

RESULTS_DIR = ROOT / "eval" / "results"

# What the evaluation answers when the Requirements agent asks the recruiter a question. Real
# recruiters answer case by case; a fixed, neutral answer keeps runs comparable.
AUTO_ANSWER = "No extra preference. Use the job description as written."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--job", help="job id (default: the first job in the answer key)")
    p.add_argument("--runs", type=int, default=1, help="agentic runs, for variance (default 1)")
    p.add_argument("--gold", action="store_true", help="also run gold-requirements mode")
    p.add_argument("--baselines-only", action="store_true", help="skip every LLM call")
    p.add_argument("--out", type=Path, default=RESULTS_DIR, help="results folder")
    return p


class Usage:
    """Wrap one LLM client per run so each run's tokens, time and cost are reported apart."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = BudgetedLLMClient(
            create_llm_client(settings),
            token_budget=settings.run_token_budget,
            cost_budget_usd=settings.run_cost_budget_usd,
        )
        self.started = time.perf_counter()

    def report(self) -> dict[str, Any]:
        tokens_in, tokens_out = self.client.tokens_in, self.client.tokens_out
        return {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": estimate_cost(
                self.settings.llm_model, tokens_in, tokens_out, self.client.cost_usd
            ),
            "seconds": round(time.perf_counter() - self.started, 1),
        }


def new_tracer(settings: Settings) -> RunTracer:
    run_id = f"run_{uuid4().hex}"
    (Path(settings.runs_dir) / run_id).mkdir(parents=True, exist_ok=True)
    return RunTracer(settings.runs_dir, run_id)


def run_baselines(runtime: Runtime, key, job) -> dict[str, Any]:
    pool = len(key.candidates)
    kw = baselines.keyword_baseline(runtime.store, job.job_id, job.text, pool)
    em = baselines.embedding_baseline(runtime.store, job.job_id, job.text, pool)
    return {
        "keyword": metrics.ranking_metrics(key, [r.candidate_id for r in kw]),
        "embedding": metrics.ranking_metrics(key, [r.candidate_id for r in em]),
    }


async def run_agentic(runtime: Runtime, key, job, client: Client) -> dict[str, Any]:
    """One full pipeline run, stage by stage, keeping what the report needs."""
    settings = runtime.settings
    usage = Usage(settings)
    tracer = new_tracer(settings)
    answers: dict[str, str] | None = None
    questions: list[str] = []

    screening = await prepare_screening(
        job.job_id, client, llm_client=usage.client, settings=settings, tracer=tracer
    )
    if isinstance(screening, ClarificationRequest):
        questions = [q.text for q in screening.questions]
        answers = {q.id: AUTO_ANSWER for q in screening.questions}
        screening = await prepare_screening(
            job.job_id,
            client,
            recruiter_answers=answers,
            llm_client=usage.client,
            settings=settings,
            tracer=tracer,
        )
    requirements, pool = screening

    first_pass = await evaluate_candidates(
        requirements, pool, client, llm_client=usage.client, settings=settings, tracer=tracer
    )
    evaluations, summaries = await verify_candidates(
        requirements, first_pass, client, llm_client=usage.client, settings=settings, tracer=tracer
    )
    shortlist = rank_candidates(requirements, evaluations)
    # Candidates the search never found are ranked below everyone it found.
    ranked = [entry.candidate_id for entry in shortlist]
    flagged = [entry.candidate_id for entry in shortlist if "missing_must_have" in entry.flags]

    return {
        "run_id": tracer.run_id,
        "clarifying_questions": questions,
        "requirements": [r.model_dump() for r in requirements.requirements],
        "retrieval": metrics.retrieval_recall(key, pool.candidate_ids),
        "ranking": metrics.ranking_metrics(key, ranked),
        # Added after the first run (not in the pre-registered plan): the agents' own decision,
        # i.e. the ranking without candidates the system itself flagged as missing a must-have.
        "decision": metrics.ranking_metrics(key, [c for c in ranked if c not in flagged]),
        "flagged_missing_must_have": len(flagged),
        "verification": metrics.unsupported_claim_rates(summaries),
        "usage": usage.report(),
        "shortlist": [
            {"rank": e.rank, "candidate_id": e.candidate_id, "score": e.score, "flags": e.flags}
            for e in shortlist
        ],
    }


async def run_gold(runtime: Runtime, key, client: Client) -> dict[str, Any]:
    """Answer-key requirements, no search: Evaluator + Verifier on every planted candidate."""
    from ats.models import CandidatePool

    settings = runtime.settings
    usage = Usage(settings)
    tracer = new_tracer(settings)
    requirements = RequirementSet(job_id=key.job_id, requirements=key.requirements)
    planted = [c.candidate_id for c in key.candidates if c.archetype != "filler"]
    pool = CandidatePool(candidate_ids=planted, queries=[])

    first_pass = await evaluate_candidates(
        requirements, pool, client, llm_client=usage.client, settings=settings, tracer=tracer
    )
    evaluations, summaries = await verify_candidates(
        requirements, first_pass, client, llm_client=usage.client, settings=settings, tracer=tracer
    )
    shortlist = rank_candidates(requirements, evaluations)

    return {
        "run_id": tracer.run_id,
        "candidates": len(planted),
        "requirement_accuracy_first_pass": metrics.requirement_accuracy(key, first_pass),
        "requirement_accuracy": metrics.requirement_accuracy(key, evaluations),
        "near_miss": metrics.near_miss_gap_named(key, evaluations),
        "ranking_of_planted": metrics.ranking_metrics(key, [e.candidate_id for e in shortlist]),
        "verification": metrics.unsupported_claim_rates(summaries),
        "usage": usage.report(),
    }


def spread(values: list[float | None]) -> dict[str, float | None]:
    xs = [v for v in values if v is not None]
    if not xs:
        return {"mean": None, "min": None, "max": None}
    return {"mean": round(sum(xs) / len(xs), 4), "min": min(xs), "max": max(xs)}


async def main_async(args: argparse.Namespace) -> Path:
    settings = Settings()
    answer_key = load_answer_key(settings.data_dir)
    key = (
        next(j for j in answer_key.jobs if j.job_id == args.job) if args.job else answer_key.jobs[0]
    )
    runtime = Runtime(settings)
    job = runtime.jobs[key.job_id]

    report: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "job_id": key.job_id,
        "dataset": {
            "seed": answer_key.seed,
            "generator": answer_key.generator,
            "resumes": len(key.candidates),
            "planted": {
                a: sum(c.archetype == a for c in key.candidates) for a in metrics.ARCHETYPES
            },
            "shortlist_size": key.shortlist_size,
        },
        "settings": {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "embedding": f"{settings.embedding_provider}:{settings.embedding_model or 'default'}",
            "max_search_rounds": settings.max_search_rounds,
            "max_verify_rounds": settings.max_verify_rounds,
            "max_pool_size": settings.max_pool_size,
            "strong_hit": settings.strong_hit,
        },
        "baselines": run_baselines(runtime, key, job),
        "agentic_runs": [],
    }

    out_dir = args.out
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_folder = out_dir / stamp
    run_folder.mkdir(parents=True, exist_ok=True)

    if not args.baselines_only:
        async with Client(create_mcp(runtime)) as client:
            for i in range(args.runs):
                print(f"agentic run {i + 1} of {args.runs} ...", flush=True)
                report["agentic_runs"].append(await run_agentic(runtime, key, job, client))
            if args.gold:
                print("gold-requirements run ...", flush=True)
                report["gold"] = await run_gold(runtime, key, client)

        runs = report["agentic_runs"]

    if runs := report["agentic_runs"]:
        report["agentic_summary"] = {
            name: spread([r["ranking"][name] for r in runs])
            for name in (
                "hidden_gem_recall",
                "shortlist_recall",
                "shortlist_precision",
                "stuffer_rejection",
                "near_miss_rejection",
            )
        } | {
            "retrieval_recall": spread([r["retrieval"]["recall"] for r in runs]),
            "unsupported_first_pass": spread([r["verification"]["first_pass"] for r in runs]),
            "unsupported_after_loop": spread([r["verification"]["after_loop"] for r in runs]),
            "cost_usd": spread([r["usage"]["cost_usd"] for r in runs]),
            "seconds": spread([r["usage"]["seconds"] for r in runs]),
        }
        report["agentic_decision_summary"] = {
            name: spread([r["decision"][name] for r in runs])
            for name in ("hidden_gem_recall", "stuffer_rejection", "near_miss_rejection")
        }

    if not args.baselines_only:
        # Keep each run's trace with the report, so every number can be checked.
        for run in report["agentic_runs"] + ([report["gold"]] if "gold" in report else []):
            src = Path(settings.runs_dir) / run["run_id"] / TRACE_FILE
            if src.exists():
                shutil.copy(src, run_folder / f"{run['run_id']}.trace.jsonl")

    (run_folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (run_folder / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return run_folder


def main() -> None:
    args = build_parser().parse_args()
    folder = asyncio.run(main_async(args))
    print((folder / "report.md").read_text(encoding="utf-8"))
    print(f"Saved to {folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}")


if __name__ == "__main__":
    main()
