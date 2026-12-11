"""Patch a name in every route module that uses it (the route pipelines share helpers)."""

from typing import Any

import pytest

from app.api import answer_pipeline, question_router
from app.rag.memory import memory
from app.rag.routing import classifier
from app.rag.services import hybrid_pipeline, multistep_pipeline, sql_pipeline, summary_pipeline
from app.rag.structured import table_query

ROUTE_MODULES = (
    question_router, answer_pipeline, hybrid_pipeline, sql_pipeline, summary_pipeline,
    multistep_pipeline, classifier, memory, table_query,
)


def patch_routes(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    """Set the name on each route module that has it; fail when none has it."""
    modules = [module for module in ROUTE_MODULES if hasattr(module, name)]
    assert modules, f"no route module has {name}"
    for module in modules:
        monkeypatch.setattr(module, name, value)
