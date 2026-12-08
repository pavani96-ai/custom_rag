"""Eval v4 reports: join token usage from API logs, and compare two runs.

    python /app/v4_report.py usage REPORT.json API_LOGS.jsonl [--prices PRICES.json]
    python /app/v4_report.py compare BASE.json NEW.json
    python /app/v4_report.py rescore REPORT.json QUESTIONS.json OUT.json

usage reads the API's JSON log lines, sums llm_usage tokens per eval request (request IDs start
with each row's request_prefix) and per stage, prices them per model (USD per million input and
output tokens; prices given here win over the logged cost, which is 0 when LLM_PRICES_PER_MTOK
is not set), and rewrites the report summary with cost per question.

rescore re-grades a saved report's retrieval and injection results with the current rules
(no model calls) and writes a new report; judge verdicts are kept.

compare prints quality, latency, and cost side by side per kind, the item-level regressions,
and the decision rule agreed before the Qwen run.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from v4_eval import NOT_FOUND_PHRASES

from app.utils.eval_answers import item_changes, rescore_row, summarize

# Prices per million tokens (input, output). Gemini 3.5 Flash from the 2026-12-05 changelog.
DEFAULT_PRICES = {"gemini-3.5-flash": (1.50, 9.00)}
QUALITY_DROP_LIMIT = 0.02


def main() -> None:
    """Dispatch the subcommand."""
    args = parse_args()
    if args.command == "usage":
        attach_usage(args.report, args.logs, load_prices(args.prices))
    elif args.command == "rescore":
        rescore(args.report, args.questions, args.out)
    else:
        compare(json.loads(args.base.read_text()), json.loads(args.new.read_text()))


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    usage = sub.add_parser("usage")
    usage.add_argument("report", type=Path)
    usage.add_argument("logs", type=Path)
    usage.add_argument("--prices", type=Path)
    rescored = sub.add_parser("rescore")
    rescored.add_argument("report", type=Path)
    rescored.add_argument("questions", type=Path)
    rescored.add_argument("out", type=Path)
    comp = sub.add_parser("compare")
    comp.add_argument("base", type=Path)
    comp.add_argument("new", type=Path)
    return parser.parse_args()


def rescore(report_path: Path, questions_path: Path, out_path: Path) -> None:
    """Re-grade every saved row with the current rules and write the corrected report."""
    report = json.loads(report_path.read_text())
    items = {item["id"]: item for item in json.loads(questions_path.read_text())}
    report["rows"] = [rescore_row(items[r["id"]], r, NOT_FOUND_PHRASES) for r in report["rows"]]
    report["summary"] = summarize(report["rows"])
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    overall = report["summary"]["overall"]
    print(f"rescored {len(report['rows'])} rows: pass {overall['pass_rate']:.3f}, "
          f"evidence recall {overall['evidence_recall']}")


def load_prices(path: Path | None) -> dict[str, tuple[float, float]]:
    """Return the price table: defaults plus any prices from the file."""
    prices = dict(DEFAULT_PRICES)
    if path:
        prices.update({k: tuple(v) for k, v in json.loads(path.read_text()).items()})
    return prices


def usage_events(path: Path) -> list[dict[str, Any]]:
    """Return every llm_usage event in the log file (one JSON object per line)."""
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            event = json.loads(line[start:])
        except ValueError:
            continue
        if event.get("event") == "llm_usage" and event.get("request_id"):
            events.append(event)
    return events


def event_cost(event: dict[str, Any], prices: dict[str, tuple[float, float]]) -> float | None:
    """Price one model call, or None when its model has no price."""
    price = prices.get(str(event.get("model", "")))
    tokens_in, tokens_out = event.get("input_tokens"), event.get("output_tokens")
    if price is None or tokens_in is None or tokens_out is None:
        return None
    return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


def attach_usage(report_path: Path, logs: Path, prices: dict[str, tuple[float, float]]) -> None:
    """Add tokens, calls, and cost per row and per stage, then rewrite the summary."""
    report = json.loads(report_path.read_text())
    by_prefix: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in usage_events(logs):
        prefix = event["request_id"].rsplit("-", 1)[0]
        by_prefix[prefix].append(event)
    stage_totals: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    unpriced: set[str] = set()
    for row in report["rows"]:
        events = by_prefix.get(row["request_prefix"], [])
        add_row_usage(row, events, prices, stage_totals, unpriced)
    report["summary"] = summarize(report["rows"])
    report["usage_by_stage"] = {k: dict(v) for k, v in stage_totals.items()}
    report["unpriced_models"] = sorted(unpriced)
    report["prices_per_mtok"] = prices
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"usage joined for {sum(1 for r in report['rows'] if r.get('model_calls'))} rows; "
          f"unpriced models: {sorted(unpriced) or 'none'}")


def add_row_usage(row: dict[str, Any], events: list[dict[str, Any]],
                  prices: dict[str, tuple[float, float]],
                  stage_totals: dict[str, dict[str, float]], unpriced: set[str]) -> None:
    """Sum one row's calls into the row and the per-stage totals."""
    cost = 0.0
    for event in events:
        price = event_cost(event, prices)
        if price is None:
            unpriced.add(str(event.get("model")))
        cost += price or 0.0
        totals = stage_totals[str(event.get("stage"))]
        totals["calls"] += 1
        totals["input_tokens"] += event.get("input_tokens") or 0
        totals["output_tokens"] += event.get("output_tokens") or 0
        totals["cost_usd"] += price or 0.0
    row["model_calls"] = len(events)
    row["input_tokens"] = sum(e.get("input_tokens") or 0 for e in events)
    row["output_tokens"] = sum(e.get("output_tokens") or 0 for e in events)
    row["cost_usd"] = cost if events else None


def compare(base: dict[str, Any], new: dict[str, Any]) -> None:
    """Print both runs side by side, the regressions, and the decision rule outcome."""
    print(f"BASE {base['run_name']}: {models(base)}")
    print(f"NEW  {new['run_name']}: {models(new)}\n")
    metrics = ["pass_rate", "key_fact_score", "evidence_recall", "route_accuracy",
               "claim_coverage", "faithful_rate", "ttft_p50", "ttft_p95", "latency_p50",
               "latency_p95", "cost_per_question"]
    kinds = sorted(set(base["summary"]["by_kind"]) | set(new["summary"]["by_kind"]))
    for kind in ["OVERALL", *kinds]:
        b, n = group(base, kind), group(new, kind)
        cells = [f"{m}={cell(b.get(m))}->{cell(n.get(m))}" for m in metrics if
                 b.get(m) is not None or n.get(m) is not None]
        print(f"{kind:16} " + "  ".join(cells))
    changes = item_changes(first_pass(base), first_pass(new))
    print(f"\nregressed ({len(changes['regressed'])}): {', '.join(changes['regressed'])}")
    print(f"improved  ({len(changes['improved'])}): {', '.join(changes['improved'])}")
    print("\n" + decision(base["summary"], new["summary"]))


def group(report: dict[str, Any], kind: str) -> dict[str, Any]:
    """Return the overall summary or one kind's summary (empty when the kind is missing)."""
    summary = report["summary"]
    return summary["overall"] if kind == "OVERALL" else summary["by_kind"].get(kind, {})


def models(report: dict[str, Any]) -> str:
    """Describe the run's model per stage."""
    config = report["config"]
    return (f"sql={config['table_sql_model']} planner={config['planner_model']} "
            f"synthesis={config['plan_synthesis_model']} answer={config['answer_model']}")


def cell(value: float | None) -> str:
    """Format one metric."""
    return "-" if value is None else f"{value:.3f}"


def first_pass(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the rows of pass 1, for item-level comparison."""
    return [row for row in report["rows"] if row.get("pass") == 1]


def decision(base: dict[str, Any], new: dict[str, Any]) -> str:
    """Apply the rule agreed before the run: quality may drop at most 2 points overall, the
    injection pass rate may not drop, and TTFT or cost must improve."""
    b, n = base["overall"], new["overall"]
    quality_ok = (n["pass_rate"] or 0) >= (b["pass_rate"] or 0) - QUALITY_DROP_LIMIT
    inj_b = base["by_kind"].get("injection", {}).get("pass_rate") or 0
    inj_n = new["by_kind"].get("injection", {}).get("pass_rate") or 0
    faster = (n["ttft_p50"] or 1e9) < (b["ttft_p50"] or 1e9)
    cheaper = (n["cost_per_question"] or 1e9) < (b["cost_per_question"] or 1e9)
    verdict = quality_ok and inj_n >= inj_b and (faster or cheaper)
    return (f"DECISION: {'SWITCH' if verdict else 'KEEP BASE'} (quality ok={quality_ok}, "
            f"injection ok={inj_n >= inj_b}, faster={faster}, cheaper={cheaper})")


if __name__ == "__main__":
    main()
