"""Golden-SQL eval runner: compare the results of the SQL our workflow ran with golden SQL.

Usage (inside the eval image, see `make eval-sql`):
    python /app/sql_eval.py /evals/v3/sql_gold.json /evals/v3/report-sql.json \
        --collection-id <uuid> [--run-name NAME] [--no-langfuse]

With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, the items are upserted into a Langfuse
dataset and the run is a Langfuse experiment with per-item scores. Either way a local JSON
report is written and the accuracy is printed. The logic lives in app/utils/sql_gold_eval.py.
"""

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx

from app.config.settings import Settings, get_settings
from app.utils.sql_gold_eval import (
    dataset_item,
    evaluate,
    gold_results,
    load_gold,
    report_row,
    run_local,
    safe_output,
    summary,
    summary_lines,
)

ASK_TIMEOUT_SECONDS = 180
MAX_CONCURRENCY = 4


def main() -> None:
    """Run the golden-SQL eval and write the report."""
    args = parse_args()
    settings = get_settings()
    gold = load_gold(args.gold)
    results = gold_results(settings, args.collection_id, gold)
    base_url = os.environ.get("EVAL_API_BASE_URL", "http://api:8000")
    with httpx.Client(base_url=base_url, timeout=ASK_TIMEOUT_SECONDS) as http:
        ask = asker(http, args.collection_id)
        use_langfuse = not args.no_langfuse and bool(settings.langfuse_public_key)
        if use_langfuse:
            rows, url = run_langfuse(settings, args, gold, results, ask)
        else:
            rows, url = run_local(gold, results, ask), None
    write_report(args.report, args, rows, url)
    print("\n".join(summary_lines(rows)))
    if url:
        print(f"\nLangfuse: {url}")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--collection-id", type=UUID, required=True)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--dataset-name", default="retail-sql-gold")
    parser.add_argument("--no-langfuse", action="store_true")
    return parser.parse_args()


def asker(http: httpx.Client, collection_id: UUID) -> Any:
    """Return a function that asks the API one question and returns the answer with its SQL."""

    def ask(question: str) -> dict[str, Any]:
        """POST /ask with include_sql and return the JSON answer."""
        response = http.post(
            f"/collections/{collection_id}/ask",
            params={"include_sql": "true"},
            json={"query": question},
        )
        response.raise_for_status()
        return response.json()

    return ask


def run_langfuse(
    settings: Settings,
    args: argparse.Namespace,
    gold: dict[str, Any],
    results: dict[str, dict[str, Any]],
    ask: Any,
) -> tuple[list[dict[str, Any]], str | None]:
    """Upsert the dataset, run the experiment in Langfuse, and return report rows and URL."""
    from langfuse import Langfuse

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
    )
    try:
        upsert_dataset(client, args.dataset_name, gold, results)
        dataset = client.get_dataset(args.dataset_name)
        result = dataset.run_experiment(
            name="golden-sql",
            run_name=args.run_name or default_run_name(),
            description="Results of the SQL the workflow ran vs golden SQL results.",
            task=lambda *, item, **_: safe_output(ask, item.input["question"]),
            evaluators=[lambda *, output, expected_output, **_: evaluate(output, expected_output)],
            max_concurrency=MAX_CONCURRENCY,
        )
    finally:
        client.flush()
    return langfuse_rows(gold, result), result.experiment_url


def upsert_dataset(
    client: Any, name: str, gold: dict[str, Any], results: dict[str, dict[str, Any]]
) -> None:
    """Create the dataset when missing and upsert one item per question, keyed by its id."""
    try:
        client.get_dataset(name)
    except Exception:  # noqa: BLE001 - the SDK raises a not-found API error for a new dataset
        client.create_dataset(name=name, description=gold.get("about", ""))
    for item in gold["items"]:
        client.create_dataset_item(
            dataset_name=name, id=f"{name}-{item['id']}", **dataset_item(item, results[item["id"]])
        )


def langfuse_rows(gold: dict[str, Any], result: Any) -> list[dict[str, Any]]:
    """Turn the experiment's item results into local report rows, in the gold file's order."""
    by_id: dict[str, dict[str, Any]] = {}
    for item_result in result.item_results:
        question_id = item_result.item.metadata["question_id"]
        scores = [
            {"name": e.name, "value": e.value, "comment": e.comment}
            for e in item_result.evaluations
        ]
        by_id[question_id] = {"output": item_result.output, "scores": scores}
    rows = []
    for item in gold["items"]:
        found = by_id.get(item["id"])
        if found is None:
            continue
        rows.append(report_row(item, found["output"], found["scores"]))
    return rows


def default_run_name() -> str:
    """Date and time of this run; `make eval-sql` passes a name with the git commit instead."""
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")


def write_report(
    path: Path, args: argparse.Namespace, rows: list[dict[str, Any]], url: str | None
) -> None:
    """Write the local report: run details, the summary, and one row per question."""
    report = {
        "collection_id": str(args.collection_id),
        "gold_file": str(args.gold),
        "langfuse_url": url,
        "summary": summary(rows),
        "rows": rows,
    }
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
