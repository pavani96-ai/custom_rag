"""Summarize and compare agent eval reports (no model calls):
`python -m agents.evaluation.eval_report ...`

    summary REPORT [--grades GRADES] [--api-logs LOGS]
    compare REPORT [REPORT ...] [--grades GRADES ...] [--api-logs LOGS]

A report is the JSON `agents.evaluation.eval_cli` prints. GRADES maps a question ID to "pass",
"partial", or "fail", written by hand-grading each answer against the paper passages. LOGS are
the RAG API's JSON log lines: the cost of the calls the API made for a row (found by its trace
ID) is added to the row's own model cost, so `direct` and the loops are priced on the same basis.
Prints the failed rows first.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from agents.llm.prompts import Row


def load_api_costs(path: Path | None) -> dict[str, float]:
    """Sum the cost of every llm_usage event in the API logs, per request ID."""
    costs: dict[str, float] = defaultdict(float)
    if path is None:
        return costs
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        start = line.find("{")
        try:
            event = json.loads(line[start:]) if start >= 0 else {}
        except ValueError:
            continue
        if event.get("event") == "llm_usage" and event.get("request_id"):
            costs[event["request_id"]] += event.get("cost_usd") or 0.0
    return costs


def percentile(values: list[float], share: float) -> float | None:
    """The value at `share` (0 to 1) of the sorted values, or None when there are none."""
    ordered = sorted(values)
    return ordered[round(share * (len(ordered) - 1))] if ordered else None


def mean(values: list[float]) -> float | None:
    """The mean, or None for no values."""
    return round(statistics.fmean(values), 4) if values else None


def summarize(rows: list[Row], grades: dict[str, str], api_costs: dict[str, float]) -> Row:
    """Pass rate, paper recall, citation validity, steps, latency, and cost for some rows."""
    answered = [r for r in rows if "error" not in r]
    graded = [grades[r["id"]] for r in rows if r["id"] in grades]
    costs = [r["cost_usd"] + api_costs.get(r["trace_id"], 0.0) for r in answered]
    return {
        "n": len(rows), "errors": len(rows) - len(answered), "graded": len(graded),
        "pass_rate": round(graded.count("pass") / len(graded), 3) if graded else None,
        "pass_or_partial": round(1 - graded.count("fail") / len(graded), 3) if graded else None,
        "paper_recall": mean(
            [r["paper_recall"] for r in answered if r["paper_recall"] is not None]
        ),
        "citation_validity": mean([1.0 if r["citations_valid"] else 0.0 for r in answered]),
        "steps": mean([r["steps"] for r in answered]),
        "seconds_p50": percentile([r["seconds"] for r in answered], 0.5),
        "seconds_p95": percentile([r["seconds"] for r in answered], 0.95),
        "cost_per_question": mean(costs),
    }


def summarize_report(report: Row, grades: dict[str, str], api_costs: dict[str, float]) -> Row:
    """Summarize a whole report and each question kind in it."""
    rows = report["rows"]
    kinds = sorted({r["kind"] for r in rows})
    return {
        "mode": report["mode"], "overall": summarize(rows, grades, api_costs),
        "by_kind": {k: summarize([r for r in rows if r["kind"] == k], grades, api_costs)
                    for k in kinds},
    }


def print_failures(report: Row) -> None:
    """Print every row that errored, before any number (bug-first)."""
    for row in report["rows"]:
        if "error" in row:
            print(f"FAILED {report['mode']} {row['id']}: {row['error']}")


def print_summary(summary: Row) -> None:
    """Print one mode's overall and per-kind numbers, one line each."""
    for name, group in [("OVERALL", summary["overall"]), *summary["by_kind"].items()]:
        cells = "  ".join(f"{key}={value}" for key, value in group.items())
        print(f"{summary['mode']:9} {name:14} {cells}")


def worse_than_base(base_grades: Row, grades: Row) -> list[str]:
    """Question IDs the other mode graded lower than the base mode did."""
    rank = {"pass": 2, "partial": 1, "fail": 0}
    return [i for i in grades if i in base_grades and rank[grades[i]] < rank[base_grades[i]]]


def load_json(path: Path | None) -> Any:
    """Read a JSON file, or return an empty dict when no path was given."""
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def main(argv: list[str] | None = None) -> int:
    """Print the summary of one report, or compare several (the first is the baseline)."""
    parser = argparse.ArgumentParser(description="Summarize or compare agent eval reports.")
    parser.add_argument("command", choices=["summary", "compare"])
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--grades", nargs="*", type=Path, default=[])
    parser.add_argument("--api-logs", type=Path, default=None)
    args = parser.parse_args(argv)
    reports = [load_json(path) for path in args.reports]
    grades = [load_json(path) for path in args.grades] + [{}] * len(reports)
    api_costs = load_api_costs(args.api_logs)
    for report in reports:
        print_failures(report)
    summaries = [summarize_report(r, g, api_costs) for r, g in zip(reports, grades, strict=False)]
    for summary in summaries:
        print_summary(summary)
    if args.command == "compare":
        for other, other_grades in zip(summaries[1:], grades[1:], strict=False):
            worse = worse_than_base(grades[0], other_grades)
            print(f"{other['mode']} is worse than {summaries[0]['mode']} on: {', '.join(worse)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
