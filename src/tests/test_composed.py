"""Tests for combining partial answers. The synthesis model is a fake; no provider call is made."""

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from app.config.settings import get_settings
from app.rag.routing import composed
from app.rag.routing.composed import MAX_CONTEXT_CHARS, Part, chained_question, collect_sources
from app.schema.models import CitedPassage, Passage


def source(source_id: int, chunk_id: Any) -> CitedPassage:
    """Build a cited passage for a given chunk."""
    passage = Passage(
        chunk_id=chunk_id, document_id=uuid4(), filename="a.pdf", page=1, text="t", score=0.5
    )
    return CitedPassage(source_id=source_id, passage=passage, rerank_score=0.7)


class FakeLLM:
    """Returns a fixed text from complete()."""

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> SimpleNamespace:
        """Record the prompt and return the scripted text, or raise the scripted error."""
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.text)


def test_combine_returns_the_model_text_and_lists_parts_in_order(monkeypatch: Any) -> None:
    """The synthesis prompt carries the question and every part, numbered in order."""
    llm = FakeLLM(text="  Revenue is 15 and the policy says yes.  ")
    monkeypatch.setattr(composed, "build_llm", lambda settings, model=None: llm)
    parts = [Part(answer="revenue is 15"), Part(answer="policy says yes")]
    text = composed.combine_parts(settings=get_settings(), question="Q?", parts=parts)
    assert text == "Revenue is 15 and the policy says yes."
    prompt = llm.prompts[0]
    assert "Question: Q?" in prompt
    assert prompt.index("Part 1: revenue is 15") < prompt.index("Part 2: policy says yes")


def test_combine_joins_parts_when_the_model_fails(monkeypatch: Any) -> None:
    """A failed synthesis call does not fail the turn; the parts are joined instead."""
    llm = FakeLLM(error=RuntimeError("provider down"))
    monkeypatch.setattr(composed, "build_llm", lambda settings, model=None: llm)
    parts = [Part(answer="first"), Part(answer="second")]
    text = composed.combine_parts(settings=get_settings(), question="Q?", parts=parts)
    assert text == "first\n\nsecond"


def test_collect_sources_renumbers_and_drops_repeats() -> None:
    """A passage used by two parts appears once, numbered in order of first use."""
    shared = uuid4()
    parts = [
        Part(answer="a", sources=[source(1, shared), source(2, uuid4())]),
        Part(answer="b", sources=[source(1, shared)]),
    ]
    numbered = collect_sources(parts)
    assert [item.source_id for item in numbered] == [1, 2]
    assert numbered[0].passage.chunk_id == shared


def test_chained_question_adds_previous_answer() -> None:
    """The next step's question carries the previous answer as context."""
    text = chained_question("what does the note say?", "Product A sold most.")
    assert text == "what does the note say?\n\nAnswer from the previous step: Product A sold most."


def test_chained_question_trims_long_previous_answers() -> None:
    """A long previous answer is cut to a fixed length before it joins the question."""
    text = chained_question("more?", "x" * (MAX_CONTEXT_CHARS + 500))
    assert text.count("x") == MAX_CONTEXT_CHARS
