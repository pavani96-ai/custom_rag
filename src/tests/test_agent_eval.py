"""Agent eval runner and report: marker checks, recall, error rows, and the summary numbers."""

import asyncio
import json
from pathlib import Path

import pytest

from agents.evaluation import eval_cli
from agents.evaluation.eval_cli import markers_valid, paper_recall, run_item
from agents.evaluation.eval_report import load_api_costs, summarize, worse_than_base


def test_markers_and_recall() -> None:
    """A marker past the sources is invalid; recall is the share of expected papers cited."""
    assert markers_valid("a [1] b [2]", 2) and not markers_valid("a [3]", 2)
    assert markers_valid("no markers", 0)
    assert paper_recall(["a.pdf", "b.pdf"], ["a.pdf", "c.pdf"]) == 0.5
    assert paper_recall([], ["a.pdf"]) is None


def test_run_item_keeps_an_error_row_and_adds_recall() -> None:
    """A failing question becomes an error row; a good one gets its seconds and recall."""
    async def boom(item: dict) -> dict:
        """Fail like a model outage."""
        raise RuntimeError("Gemini generation is unavailable.")

    async def ok(item: dict) -> dict:
        """Answer citing one file."""
        return {"cited_files": ["a.pdf"], "steps": 3, "cost_usd": 0.01, "citations_valid": True}

    item = {"id": "L01", "kind": "lookup", "expected_files": ["a.pdf"]}
    failed = asyncio.run(run_item(boom, item))
    good = asyncio.run(run_item(ok, item))
    assert failed["error"].startswith("RuntimeError") and failed["paper_recall"] is None
    assert good["paper_recall"] == 1.0 and "error" not in good and "seconds" in good


def test_summary_adds_api_cost_and_skips_errors(tmp_path: Path) -> None:
    """Cost is the row's own plus the API's for its trace ID; error rows are not averaged."""
    logs = tmp_path / "api.jsonl"
    logs.write_text(
        'x {"event": "llm_usage", "request_id": "t1", "cost_usd": 0.02}\n'
        'x {"event": "llm_usage", "request_id": "t1", "cost_usd": 0.01}\n'
        '{"event": "other", "request_id": "t1"}\n'
    )
    rows = [
        {"id": "L01", "kind": "lookup", "trace_id": "t1", "cost_usd": 0.01, "steps": 4,
         "seconds": 10.0, "paper_recall": 1.0, "citations_valid": True},
        {"id": "L02", "kind": "lookup", "error": "RagError 502"},
    ]
    summary = summarize(rows, {"L01": "pass", "L02": "fail"}, load_api_costs(logs))
    assert summary["errors"] == 1 and summary["cost_per_question"] == 0.04
    assert summary["pass_rate"] == 0.5 and summary["pass_or_partial"] == 0.5
    assert json.dumps(summary)


def test_worse_than_base_lists_lower_grades() -> None:
    """A question graded lower than the base mode's grade is reported."""
    base = {"a": "pass", "b": "partial", "c": "fail"}
    other = {"a": "partial", "b": "partial", "c": "pass"}
    assert worse_than_base(base, other) == ["a"]


def test_mesh_mode_runs_the_gateways_graph_on_the_workers_without_discovery(
    agent_settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mesh` calls the worker services (RemoteMesh), builds no models here, and cannot discover."""
    seen: dict = {}
    monkeypatch.setattr(eval_cli, "RemoteMesh", lambda settings: ("remote", settings))
    monkeypatch.setattr(
        eval_cli, "build_supervisor_graph",
        lambda mesh, settings, can_discover: seen.update(mesh=mesh, can_discover=can_discover),
    )
    monkeypatch.setattr(eval_cli, "build_models", lambda settings: pytest.fail("no local models"))
    eval_cli.build_eval_graph("mesh", None, agent_settings, None)
    assert seen == {"mesh": ("remote", agent_settings), "can_discover": False}
    assert "mesh" in eval_cli.MODES
