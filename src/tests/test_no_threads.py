"""The request path starts no threads of its own (owner, 2026-12-09)."""

from pathlib import Path

APP = Path(__file__).resolve().parent.parent / "app"
REQUEST_PATH = [
    "api", "db", "guardrails", "rag/retrieval", "rag/services", "rag/orchestration",
    "rag/routing", "rag/providers", "utils",
]
FORBIDDEN = ("ThreadPoolExecutor", "to_thread", "run_in_executor", "import threading")


def test_request_path_modules_never_offload_work_to_threads() -> None:
    """No thread pool, no to_thread, no run_in_executor: blocking work is made async instead."""
    found = [
        f"{path.relative_to(APP)}: {word}"
        for folder in REQUEST_PATH
        for path in sorted((APP / folder).rglob("*.py"))
        if not path.name.startswith("eval_")  # offline eval helpers, not the request path
        for word in FORBIDDEN
        if word in path.read_text()
    ]
    assert found == []
