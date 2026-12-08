"""RAGAS retrieval scores for a saved eval v4 report, with no model calls.

Usage (inside the eval image, see `make eval-v4-ragas`):
    python /app/ragas_scores.py /evals/v4/questions.json /evals/v4/report-<name>.json \
        /evals/v4/ragas-<name>.json

For every /ask row with passages and gold passages (evidence quotes, or a broad item's claim
quotes; app/utils/v4_eval.reference_contexts), computes two RAGAS metrics:
- context recall (NonLLMContextRecall): share of gold passages found in at least one passage;
- context precision (NonLLMContextPrecisionWithReference): average precision of the ranked
  passages, a passage counting as relevant when it matches a gold passage.
Both use RAGAS's own scoring with a partial-match similarity (PartialMatch below) instead of the
default whole-string Levenshtein, which scores a quote inside a longer passage 0. Precision is a
lower bound: a passage that answers the question but is not a gold quote counts as irrelevant.
Answer scores (faithfulness, correctness) are graded by hand, not here.
"""

import argparse
import asyncio
import json
import typing as t
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragas.callbacks import Callbacks
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import NonLLMContextPrecisionWithReference, NonLLMContextRecall
from ragas.metrics.base import MetricType, SingleTurnMetric
from ragas.run_config import RunConfig
from rapidfuzz import fuzz

from app.utils.eval_answers import (
    RAGAS_MATCH_THRESHOLD,
    match_text,
    mean_by_kind,
    reference_contexts,
)


@dataclass
class PartialMatch(SingleTurnMetric):
    """Share (0 to 1) of the shorter text found in the longer one, ignoring case and spacing."""

    name: str = "partial_match"
    _required_columns: t.Dict[MetricType, t.Set[str]] = field(
        default_factory=lambda: {MetricType.SINGLE_TURN: {"reference", "response"}}
    )

    def init(self, run_config: RunConfig) -> None:
        """Nothing to set up: no model."""

    async def _single_turn_ascore(self, sample: SingleTurnSample, callbacks: Callbacks) -> float:
        """Score one passage against one gold passage."""
        reference, response = match_text(sample.reference or ""), match_text(sample.response or "")
        if not reference or not response:
            return 0.0
        return fuzz.partial_ratio(reference, response) / 100

    async def _ascore(self, row: t.Dict, callbacks: Callbacks) -> float:
        """Score a row given as a dict."""
        return await self._single_turn_ascore(SingleTurnSample(**row), callbacks)


RECALL = NonLLMContextRecall(_distance_measure=PartialMatch(), threshold=RAGAS_MATCH_THRESHOLD)
PRECISION = NonLLMContextPrecisionWithReference(
    distance_measure=PartialMatch(), threshold=RAGAS_MATCH_THRESHOLD
)


def main() -> None:
    """Score every scorable row and write the per-row and per-kind results."""
    args = parse_args()
    items = {item["id"]: item for item in json.loads(args.questions.read_text(encoding="utf-8"))}
    report = json.loads(args.report.read_text(encoding="utf-8"))
    rows = [score_row(items[row["id"]], row) for row in report["rows"] if row["id"] in items]
    scored = [row for row in rows if row["context_recall"] is not None]
    result = {
        "run_name": report.get("run_name"), "threshold": RAGAS_MATCH_THRESHOLD,
        "scored_rows": len(scored),
        "context_recall": mean_by_kind(scored, "context_recall"),
        "context_precision": mean_by_kind(scored, "context_precision"),
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print_table(result)


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    return parser.parse_args()


def score_row(item: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Return a row's RAGAS retrieval scores; None when it has no passages or no gold passages."""
    result = {"id": row["id"], "kind": row["kind"], "context_recall": None,
              "context_precision": None}
    references = reference_contexts(item)
    passages = [text for text in row.get("contexts") or [] if text.strip()]
    if not references or not passages:
        return result
    sample = SingleTurnSample(retrieved_contexts=passages, reference_contexts=references)
    result["context_recall"] = asyncio.run(RECALL.single_turn_ascore(sample))
    result["context_precision"] = asyncio.run(PRECISION.single_turn_ascore(sample))
    return result


def print_table(result: dict[str, Any]) -> None:
    """Print recall and precision per question kind."""
    print(f"RAGAS retrieval scores ({result['scored_rows']} rows, match >= {result['threshold']})")
    print(f"{'kind':<18}{'recall':>8}{'precision':>11}")
    for kind, recall in result["context_recall"].items():
        precision = result["context_precision"][kind]
        print(f"{kind:<18}{recall:>8.2f}{precision:>11.2f}")


if __name__ == "__main__":
    main()
