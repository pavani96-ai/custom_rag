"""Corrective check: a multihop question's passages are checked, and a missing fact is searched."""

from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from async_fakes import aresult

from app.config.settings import Settings
from app.rag.services import hybrid_pipeline, sufficiency
from app.schema.models import CitedPassage, Passage, SearchIn

pytestmark = pytest.mark.anyio


def passage(text: str) -> Passage:
    """Build a passage with its own chunk ID."""
    return Passage(
        chunk_id=uuid4(), document_id=uuid4(), filename="novel.txt", page=1, text=text, score=1.0
    )


def settings(**values: Any) -> Settings:
    """Settings with a project, neighbors off, and any overrides."""
    return Settings(
        google_cloud_project="test", neighbor_chunks=0, neighbor_chunks_multihop=0, **values
    )


def cited(text: str) -> CitedPassage:
    """Build one cited passage."""
    return CitedPassage(source_id=1, passage=passage(text), rerank_score=1.0)


def test_the_reply_is_cleaned_into_short_search_questions() -> None:
    """Sufficient gives none; otherwise distinct non-empty questions unlike the question."""
    clean = sufficiency.clean_missing
    assert clean('{"sufficient": true, "missing": ["x?"]}', "q?", 3) == []
    reply = '{"sufficient": false, "missing": ["a?", " a? ", "", "Q?", "b?", "c?", "d?"]}'
    assert clean(reply, "q?", 3) == ["a?", "b?", "c?"]
    assert clean("not json", "q?", 3) == []


async def test_a_failed_check_or_a_switch_off_asks_for_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any provider error means enough; with the switch off, or no passages, no model call."""
    calls: list[str] = []

    async def failing(*args: Any) -> str:
        calls.append("asked")
        raise RuntimeError("504")

    monkeypatch.setattr(sufficiency, "_ask_model", failing)
    sources = [cited("text")]
    assert await sufficiency.missing_questions(settings(), "q?", sources) == []
    assert calls == ["asked"]
    off = settings(sufficiency_check=False)
    assert await sufficiency.missing_questions(off, "q?", sources) == []
    assert await sufficiency.missing_questions(settings(), "q?", []) == []
    assert calls == ["asked"]


class Recorder:
    """Records the searches and reranks of retrieve_sources."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.searches: list[tuple[str, int]] = []
        self.part_searches: list[list[str]] = []
        self.single: list[str] = []

    async def search(self, db: Any, cid: Any, body: SearchIn, embedder: Any, s: Settings) -> list:
        """Record the query and candidate count."""
        self.searches.append((body.query, body.top_k))
        return [passage(body.query)]

    async def rerank_parts(self, searches: list, s: Settings, multihop: bool = False) -> list:
        """Record the questions of a rerank over several searches."""
        self.part_searches.append([query for query, _ in searches])
        return [cited("merged")]

    async def rerank(self, passages: list, query: str, top_n: int, s: Settings, m: bool) -> list:
        """Record a single rerank."""
        self.single.append(query)
        return [cited(passages[0].text)]


def patched(
    monkeypatch: pytest.MonkeyPatch, missing: list[str]
) -> tuple[Recorder, list[str]]:
    """Patch search, rerank, and the check; return the recorder and the checked questions."""
    recorder = Recorder()
    asked: list[str] = []
    monkeypatch.setattr(hybrid_pipeline, "search_passages", recorder.search)
    monkeypatch.setattr(hybrid_pipeline, "rerank_part_sources", recorder.rerank_parts)
    monkeypatch.setattr(hybrid_pipeline, "rerank_sources", recorder.rerank)
    monkeypatch.setattr(sufficiency, "missing_questions", aresult(
        lambda s, question, sources: asked.append(question) or missing
    ))
    return recorder, asked


async def test_a_multihop_question_searches_again_for_what_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One search, one check, then one search per missing fact and a rerank over all of them."""
    recorder, asked = patched(monkeypatch, ["part one?", "part two?"])
    config = settings()
    body = SearchIn(query="whole?", multihop=True)
    await hybrid_pipeline.retrieve_sources(Mock(), uuid4(), body, Mock(), config)
    assert asked == ["whole?"]
    assert recorder.searches == [
        ("whole?", config.rerank_candidates), ("part one?", config.question_part_candidates),
        ("part two?", config.question_part_candidates),
    ]
    assert recorder.single == ["whole?"]
    assert recorder.part_searches == [["whole?", "part one?", "part two?"]]


async def test_enough_passages_or_no_multihop_means_one_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enough: no second search. A plain question or a plan step: no check call at all."""
    recorder, asked = patched(monkeypatch, [])
    multihop = SearchIn(query="whole?", multihop=True)
    await hybrid_pipeline.retrieve_sources(Mock(), uuid4(), multihop, Mock(), settings())
    assert asked == ["whole?"] and recorder.part_searches == []
    await hybrid_pipeline.retrieve_sources(
        Mock(), uuid4(), SearchIn(query="q?"), Mock(), settings()
    )
    await hybrid_pipeline.retrieve_sources(
        Mock(), uuid4(), multihop, Mock(), settings(), check=False
    )
    assert asked == ["whole?"]
    assert len(recorder.searches) == 3 and recorder.part_searches == []


async def test_each_check_is_counted_by_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check that finds gaps counts as retried, a full one as enough, an error as failed."""
    counted: list[str] = []
    monkeypatch.setattr(sufficiency, "record_sufficiency", counted.append)
    replies = iter([
        '{"sufficient": false, "missing": ["a?"]}', '{"sufficient": true, "missing": []}', None,
    ])

    async def ask(*args: Any) -> str:
        """Give the next pretend reply, or fail when there is none."""
        reply = next(replies)
        if reply is None:
            raise RuntimeError("504")
        return reply

    monkeypatch.setattr(sufficiency, "_ask_model", ask)
    for _ in range(3):
        await sufficiency.missing_questions(settings(), "q?", [cited("text")])
    assert counted == ["retried", "enough", "failed"]
