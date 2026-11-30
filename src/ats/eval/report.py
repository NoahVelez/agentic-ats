"""Cost estimate and the Markdown summary of an evaluation report (SPEC §11)."""

from __future__ import annotations

from typing import Any

# USD per million tokens (input, output) for OpenAI models, Standard tier, from
# developers.openai.com/api/docs/pricing (checked 2026-09-28). The app's LLM client only
# prices Claude models; for these it counts tokens with cost 0, so the report estimates.
OPENAI_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}


def estimate_cost(model: str, tokens_in: int, tokens_out: int, reported: float = 0.0) -> float:
    """The client's own cost when it has one (Claude), else an estimate from token counts."""
    if reported:
        return round(reported, 4)
    prices = OPENAI_PRICES_PER_MTOK.get(model)
    if prices is None:
        return 0.0
    return round((tokens_in * prices[0] + tokens_out * prices[1]) / 1e6, 4)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def _spread(s: dict[str, float | None], fmt=_pct) -> str:
    if s["mean"] is None:
        return "n/a"
    if s["min"] == s["max"]:
        return fmt(s["mean"])
    return f"{fmt(s['mean'])} ({fmt(s['min'])} to {fmt(s['max'])})"


def render_markdown(report: dict[str, Any]) -> str:
    """A short human-readable summary; report.json holds every number."""
    d = report["dataset"]
    s = report["settings"]
    kw, em = report["baselines"]["keyword"], report["baselines"]["embedding"]
    runs = report.get("agentic_runs", [])
    lines = [
        f"# Evaluation: {report['job_id']}",
        "",
        f"{report['created_at']} · dataset seed {d['seed']} ({d['generator']} generator), "
        f"{d['resumes']} resumes, planted shortlist N = {d['shortlist_size']} · "
        f"LLM {s['llm_provider']}:{s['llm_model']} · embeddings {s['embedding']}",
        "",
        f"Planted: {', '.join(f'{v} {k}' for k, v in d['planted'].items())}.",
        "",
    ]

    header = "| Metric (top N of the ranking) | Keyword | Embedding |"
    rule = "|---|---|---|"
    summary = report.get("agentic_summary")
    if summary:
        header += f" Agentic ({len(runs)} run{'s' if len(runs) != 1 else ''}) |"
        rule += "---|"
    lines += [header, rule]
    rows = [
        ("Hidden-gem recall", "hidden_gem_recall"),
        ("Shortlist recall (all who belong)", "shortlist_recall"),
        ("Shortlist precision", "shortlist_precision"),
        ("Keyword-stuffer rejection", "stuffer_rejection"),
        ("Near-miss rejection", "near_miss_rejection"),
    ]
    for label, name in rows:
        row = f"| {label} | {_pct(kw[name])} | {_pct(em[name])} |"
        if summary:
            row += f" {_spread(summary[name])} |"
        lines.append(row)

    if summary:
        lines += [
            "",
            "Agentic system only:",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Retrieval recall (planted fits in the search pool, before evaluation) "
            f"| {_spread(summary['retrieval_recall'])} |",
            f"| Unsupported claims, first pass (rejected by the Verifier) "
            f"| {_spread(summary['unsupported_first_pass'])} |",
            f"| Unsupported claims after the verify loop (scored as unverified) "
            f"| {_spread(summary['unsupported_after_loop'])} |",
            f"| Cost per job (USD) | {_spread(summary['cost_usd'], lambda v: f'${v:.3f}')} |",
            f"| Time per job | {_spread(summary['seconds'], lambda v: f'{v:.0f}s')} |",
        ]
        decision = report.get("agentic_decision_summary")
        if decision:
            flagged = [r["flagged_missing_must_have"] for r in runs]
            pools = [r["retrieval"]["pool_size"] for r in runs]
            lines += [
                "",
                f"The agents flagged {min(flagged)} to {max(flagged)} of the {min(pools)} to "
                f"{max(pools)} pooled candidates as missing a must-have. Their own decision "
                "(added after the first run; flagged candidates excluded): hidden-gem recall "
                f"{_spread(decision['hidden_gem_recall'])}, stuffer rejection "
                f"{_spread(decision['stuffer_rejection'])}, near-miss rejection "
                f"{_spread(decision['near_miss_rejection'])}.",
            ]
        never = sorted(set.intersection(*(set(r["retrieval"]["missed"]) for r in runs)))
        sometimes = sorted({m for r in runs for m in r["retrieval"]["missed"]} - set(never))
        if never:
            lines += ["", f"Planted fits search never returned in any run: {', '.join(never)}."]
        if sometimes:
            lines += ["", f"Missed in some runs only: {', '.join(sometimes)}."]

    gold = report.get("gold")
    if gold:
        ra, ra0 = gold["requirement_accuracy"], gold["requirement_accuracy_first_pass"]
        lines += [
            "",
            f"Gold-requirements mode ({gold['candidates']} planted candidates, answer-key "
            "requirements, no search):",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Requirement-level accuracy, after the verify loop | {_pct(ra['accuracy'])} |",
            f"| Requirement-level accuracy, Evaluator alone | {_pct(ra0['accuracy'])} |",
            f"| Near misses with the missing must-have named "
            f"| {_pct(gold['near_miss']['gap_named'])} |",
            f"| Unsupported claims, first pass | {_pct(gold['verification']['first_pass'])} |",
            f"| Unsupported claims after the loop | {_pct(gold['verification']['after_loop'])} |",
            f"| Hidden gems ranked in the top N of the {gold['candidates']} "
            f"| {_pct(gold['ranking_of_planted']['hidden_gem_recall'])} |",
            f"| Keyword stuffers kept out of the top N "
            f"| {_pct(gold['ranking_of_planted']['stuffer_rejection'])} |",
            f"| Cost (USD) | ${gold['usage']['cost_usd']:.3f} |",
            "",
            "Accuracy by archetype: "
            + ", ".join(f"{a} {_pct(v)}" for a, v in ra["accuracy_by_archetype"].items())
            + ".",
        ]

    return "\n".join(lines) + "\n"
