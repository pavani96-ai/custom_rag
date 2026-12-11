"""Tests for PII masking at the RAG's routes and the RAG model fallback."""

import pytest
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, CompletionResponse

from app.api.answer_pipeline import mask_request
from app.config.settings import Settings
from app.rag.providers import llm as llm_module
from app.rag.providers.llm import FallbackLLM, build_llm, fallback_model
from app.schema import models

pytestmark = pytest.mark.anyio


class Outage(Exception):
    """A provider error that carries an HTTP status, as the Google SDK's errors do."""

    def __init__(self, code: int) -> None:
        """Keep the status code."""
        super().__init__("provider error")
        self.code = code


class FakeModel:
    """A model that fails with `error` (or answers `text`), and records its calls."""

    def __init__(self, text: str = "", error: Exception | None = None, fail_stream_at: int = -1):
        """Set the reply, the error to raise, and where a stream breaks (-1: never)."""
        self.text, self.error, self.calls, self.fail_stream_at = text, error, 0, fail_stream_at

    async def achat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        """Raise the error or answer the text."""
        self.calls += 1
        if self.error:
            raise self.error
        return ChatResponse(message=ChatMessage(content=self.text))

    async def acomplete(self, prompt, formatted=False, **kwargs):  # type: ignore[no-untyped-def]
        """Raise the error or complete with the text."""
        self.calls += 1
        if self.error:
            raise self.error
        return CompletionResponse(text=self.text)

    async def astream_chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
        """Return a stream of the text's words; it breaks at `fail_stream_at` when set."""
        self.calls += 1

        async def stream():  # type: ignore[no-untyped-def]
            """Yield each word, raising the error at the chosen chunk."""
            for index, word in enumerate(self.text.split()):
                if index == self.fail_stream_at and self.error:
                    raise self.error
                yield ChatResponse(message=ChatMessage(content=word), delta=word)

        return stream()


def wrapped(primary: FakeModel, fallback: FakeModel) -> FallbackLLM:
    """Wrap the two fakes as the RAG does."""
    return FallbackLLM(primary, fallback, "primary")  # type: ignore[arg-type]


def test_a_question_and_its_history_are_masked_before_the_pipeline_sees_them() -> None:
    """Every entry point gets the masked copy; the switch turns it off; the original is kept."""
    settings = Settings()
    body = models.AskIn(
        query="Who is ana@example.com?",
        history=[models.HistoryMessage(role="user", content="My card is 4111 1111 1111 1111")],
    )
    masked = mask_request(body, settings)
    assert masked.query == "Who is [EMAIL]?" and "4111" not in masked.history[0].content
    assert body.query == "Who is ana@example.com?"
    assert mask_request(models.ChatIn(query="call 415-555-0132"), settings).query == "call [PHONE]"
    off = settings.model_copy(update={"mask_pii": False})
    assert mask_request(body, off) is body


async def test_an_outage_falls_back_for_chat_and_complete_but_a_bad_request_does_not() -> None:
    """A 503 is answered by the other model; a 400 or a bad reply is raised, with no second call."""
    fallback = FakeModel("from fallback")
    llm = wrapped(FakeModel(error=Outage(503)), fallback)
    reply = await llm.achat([ChatMessage(content="hi")])
    assert reply.message.content == "from fallback"
    assert (await llm.acomplete("hi")).text == "from fallback" and fallback.calls == 2

    spare = FakeModel("never")
    with pytest.raises(Outage):
        await wrapped(FakeModel(error=Outage(400)), spare).achat([ChatMessage(content="hi")])
    assert spare.calls == 0


async def test_a_stream_falls_back_only_before_its_first_chunk() -> None:
    """A stream that fails at the start continues on the fallback; one that broke midway is
    raised, so a half-sent answer is never joined to another model's."""
    start = wrapped(
        FakeModel("one two", Outage(503), fail_stream_at=0), FakeModel("alpha beta")
    )
    chunks = [c.delta async for c in await start.astream_chat([ChatMessage(content="hi")])]
    assert chunks == ["alpha", "beta"]

    midway = wrapped(FakeModel("one two", Outage(503), fail_stream_at=1), FakeModel("alpha beta"))
    got = []
    with pytest.raises(Outage):
        async for chunk in await midway.astream_chat([ChatMessage(content="hi")]):
            got.append(chunk.delta)
    assert got == ["one"]


def test_the_models_back_each_other_up_and_the_switch_and_judge_opt_out(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Answer model and small model fall back to one another; off, or the same model, means none."""
    built: list[str] = []

    def fake_build(settings, model, config, timeout_ms=None):  # type: ignore[no-untyped-def]
        """Record the model asked for instead of calling Gemini."""
        built.append(model)
        return FakeModel()

    monkeypatch.setattr(llm_module, "build_gemini", fake_build)
    settings = Settings(gemini_model="big", gemini_summary_model="small")
    assert fallback_model(settings, "big") == "small" and fallback_model(settings, "small") == "big"
    same = settings.model_copy(update={"gemini_summary_model": "big"})
    assert fallback_model(same, "big") is None
    assert isinstance(build_llm(settings), FallbackLLM) and built == ["big", "small"]
    assert not isinstance(build_llm(settings, fallback=False), FallbackLLM)
    off = settings.model_copy(update={"model_fallback": False})
    assert not isinstance(build_llm(off), FallbackLLM)


def test_a_model_is_built_once_and_reused(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Building a client costs a Vertex call, so the same arguments reuse one model."""
    built: list[str] = []

    def fake_build(settings, model, config, timeout_ms=None):  # type: ignore[no-untyped-def]
        """Count the builds instead of calling Gemini."""
        built.append(model)
        return FakeModel()

    monkeypatch.setattr(llm_module, "build_gemini", fake_build)
    settings = Settings(gemini_model="big", gemini_summary_model="small")
    first = build_llm(settings, fallback=False)
    assert build_llm(settings, fallback=False) is first and built == ["big"]
    assert build_llm(settings, "small", fallback=False) is not first
    assert build_llm(settings.model_copy(), fallback=False) is not first


def test_warm_up_builds_the_models_the_request_path_asks_for(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """After warm-up the answer, memory, table SQL and summary callers build nothing more."""
    from uuid import uuid4

    from app.rag.memory.memory import build_memory
    from app.rag.services import hybrid_pipeline, summary_pipeline

    built: list[str] = []

    def fake_build(settings, model, config, timeout_ms=None):  # type: ignore[no-untyped-def]
        """Count the builds instead of calling Gemini."""
        built.append(model)
        return FakeModel()

    monkeypatch.setattr(llm_module, "build_gemini", fake_build)
    settings = Settings(gemini_model="big", gemini_summary_model="small")
    llm_module.warm_models(settings)
    count = len(built)
    assert count > 0
    hybrid_pipeline._answer_llm(settings)
    summary_pipeline.summary_llm(settings)
    build_memory(settings, uuid4())
    llm_module.build_plan_llm(
        settings, settings.table_sql_thinking_level, settings.table_sql_model,
        settings.table_sql_model_timeout_ms,
    )
    assert len(built) == count
