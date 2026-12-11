"""Tests for the graded research graph over a mocked RAG and a scripted model."""

import json
from uuid import UUID

import httpx
import pytest
from agent_fixtures import COLLECTION_ID, passage_json
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from agents.exceptions import CitationError, ModelOutputError
from agents.llm import schemas
from agents.llm.client import AgentLlm
from agents.llm.grading import grade_passages
from agents.llm.prompts import ANSWER_FAILED, CITATION_REJECTED, NOT_ANSWERABLE
from agents.llm.synthesis import checked_answer, write_answer
from agents.retrieval.factory import build_rag_client
from agents.retrieval.models import Passage
from agents.supervisor import research
from agents.supervisor.state import MeshState
from app.config.settings import Settings

COLLECTION = UUID(COLLECTION_ID)


class ScriptedLlm:
    """A model that returns queued replies in order and records every prompt it was sent."""

    def __init__(self, *replies: BaseModel, cost: float = 0.01) -> None:
        """Queue the replies; each call costs `cost` USD."""
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.cost = cost

    async def reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str
    ) -> schemas.Reply[T]:
        """Return the next queued reply, which must be of the asked schema."""
        self.prompts.append(prompt)
        value = self.replies.pop(0)
        assert isinstance(value, schema)
        return schemas.Reply(value, self.cost)


def grade(
    *relevant: int, total: int = 3, sufficient: bool = True, missing: str = ""
) -> schemas.GradeResult:
    """Return a grader reply that keeps the given passage numbers out of `total`."""
    grades = [schemas.PassageGrade(passage=n, relevant=n in relevant) for n in range(1, total + 1)]
    return schemas.GradeResult(grades=grades, sufficient=sufficient, missing=missing)


def rag_with(rounds: list[list[int]], seen: list[httpx.Request]) -> httpx.MockTransport:
    """Return a RAG whose Nth /search answers with the passages numbered in rounds[N]."""

    def handle(request: httpx.Request) -> httpx.Response:
        """Record the request and answer the next round."""
        seen.append(request)
        numbers = rounds[min(len(seen), len(rounds)) - 1]
        return httpx.Response(200, json=[passage_json(n, f"Text {n}.") for n in numbers])

    return httpx.MockTransport(handle)


def models(grader: ScriptedLlm, writer: ScriptedLlm) -> schemas.ResearchModels:
    """Bundle the two scripted models."""
    return schemas.ResearchModels(grader=grader, writer=writer)


async def run(
    settings: Settings, transport: httpx.MockTransport, grader: ScriptedLlm, writer: ScriptedLlm,
):
    """Answer one question on the research graph; return (trace ID, answer)."""
    rag = build_rag_client(settings, transport=transport)
    graph = research.build_research_graph(rag, settings, models(grader, writer))
    return await research.answer_research_question(graph, "What is CRAG?", COLLECTION, settings)


@pytest.mark.anyio
async def test_enough_passages_give_a_cited_answer(
    agent_settings: Settings, spans: InMemorySpanExporter
) -> None:
    """One search, one grade, one answer: citations are renumbered and the cost adds up."""
    seen: list[httpx.Request] = []
    grader = ScriptedLlm(grade(2, 3))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Y [2] and X [1]."))
    trace_id, answer = await run(agent_settings, rag_with([[1, 2, 3]], seen), grader, writer)

    assert answer.text == "Y [1] and X [2]."
    assert [c.page for c in answer.citations] == [3, 2]
    assert answer.limited_by is None
    assert len(seen) == 1 and len(grader.prompts) == 1 and len(writer.prompts) == 1
    assert "Text 1." in grader.prompts[0] and "Text 1." not in writer.prompts[0]
    names = {
        s.name for s in spans.get_finished_spans() if format(s.context.trace_id, "032x") == trace_id
    }
    assert {"node.retrieve", "node.grade", "node.synthesize"} <= names


@pytest.mark.anyio
async def test_not_enough_rewrites_the_query_and_searches_again(agent_settings: Settings) -> None:
    """A grade of "not enough" runs the rewriter, and the next search uses the new query."""
    seen: list[httpx.Request] = []
    grader = ScriptedLlm(
        grade(1, total=2, sufficient=False, missing="the dataset"),
        schemas.QueryRewrite(query="CRAG benchmark dataset"),
        grade(1, 3, total=3),
    )
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Found [1][2]."))
    _, answer = await run(agent_settings, rag_with([[1, 2], [2, 3]], seen), grader, writer)

    queries = [json.loads(r.read())["query"] for r in seen]
    assert queries == ["What is CRAG?", "CRAG benchmark dataset"]
    assert "the dataset" in grader.prompts[1]
    assert answer.limited_by is None
    assert [c.page for c in answer.citations] == [1, 3]


@pytest.mark.anyio
async def test_rewrite_cap_answers_with_what_is_missing(agent_settings: Settings) -> None:
    """After the last allowed rewrite the answer is written and says what is still missing."""
    capped = agent_settings.model_copy(update={"agent_max_rewrites": 1})
    insufficient = grade(1, total=1, sufficient=False, missing="the training data")
    grader = ScriptedLlm(insufficient, schemas.QueryRewrite(query="again"), insufficient)
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Partly [1]."))
    seen: list[httpx.Request] = []
    _, answer = await run(capped, rag_with([[1]], seen), grader, writer)

    assert len(seen) == 2 and len(grader.prompts) == 3
    assert answer.limited_by == "rewrites"
    assert answer.text.endswith("Not found in the retrieved passages: the training data")


@pytest.mark.anyio
async def test_citation_to_an_unknown_passage_is_withheld(agent_settings: Settings) -> None:
    """An answer that cites a passage number it was not given is not returned."""
    grader = ScriptedLlm(grade(1, total=1))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Claim [7]."))
    _, answer = await run(agent_settings, rag_with([[1]], []), grader, writer)
    assert answer.text == CITATION_REJECTED
    assert answer.citations == [] and answer.limited_by == "citations"


@pytest.mark.anyio
async def test_unanswerable_question_says_so_without_citations(agent_settings: Settings) -> None:
    """A writer that says answerable=false gives the fixed message."""
    grader = ScriptedLlm(grade(1, total=1))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=False, text=""))
    _, answer = await run(agent_settings, rag_with([[1]], []), grader, writer)
    assert answer.text == NOT_ANSWERABLE and answer.citations == []


@pytest.mark.anyio
async def test_refusal_names_what_the_grader_said_is_missing(agent_settings: Settings) -> None:
    """A refusal after an insufficient grade says what was still needed, like a partial answer."""
    missing = "a comparison of the files"
    grader = ScriptedLlm(grade(1, total=1, sufficient=False, missing=missing))
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=False, text=""))
    capped = agent_settings.model_copy(update={"agent_max_rewrites": 0})
    _, answer = await run(capped, rag_with([[1]], []), grader, writer)
    assert answer.text.startswith(NOT_ANSWERABLE)
    assert "a comparison of the files" in answer.text and answer.citations == []


@pytest.mark.anyio
async def test_nothing_retrieved_makes_no_model_call(agent_settings: Settings) -> None:
    """With no passages and no rewrites allowed, the answer says so and no model is called."""
    capped = agent_settings.model_copy(update={"agent_max_rewrites": 0})
    grader, writer = ScriptedLlm(), ScriptedLlm()
    _, answer = await run(capped, rag_with([[]], []), grader, writer)
    assert answer.text.startswith("No passages") and not grader.prompts and not writer.prompts


@pytest.mark.anyio
async def test_step_cap_quotes_the_passages_that_passed(agent_settings: Settings) -> None:
    """A cap hit after grading answers with the kept passages and names the cap."""
    capped = agent_settings.model_copy(update={"agent_max_steps": 2})
    grader, writer = ScriptedLlm(grade(1, 2)), ScriptedLlm()
    _, answer = await run(capped, rag_with([[1, 2, 3]], []), grader, writer)
    assert answer.limited_by == "steps" and not writer.prompts
    assert answer.text.startswith("This question reached its steps limit")
    assert [c.page for c in answer.citations] == [1, 2]


@pytest.mark.anyio
async def test_recursion_limit_is_a_backstop(agent_settings: Settings) -> None:
    """LangGraph's recursion limit ends a run the caps did not, with what is kept so far."""
    tight = agent_settings.model_copy(update={"agent_recursion_limit": 5, "agent_max_rewrites": 5})
    insufficient = grade(1, total=1, sufficient=False)
    grader = ScriptedLlm(*[insufficient, schemas.QueryRewrite(query="q")] * 4)
    _, answer = await run(tight, rag_with([[1]], []), grader, ScriptedLlm())
    assert answer.limited_by == "recursion"


def test_route_after_grade_covers_every_branch() -> None:
    """Rewrite only while the grader wants one and rewrites are left."""
    base: MeshState = {"question": "q", "collection_id": COLLECTION, "trace_id": "t"}
    assert research.route_after_grade({**base, "decision": "enough"}, 2) == "synthesize"
    rewrite = {**base, "decision": "rewrite"}
    assert research.route_after_grade({**rewrite, "rewrites": 1}, 2) == "rewrite"
    assert research.route_after_grade({**rewrite, "rewrites": 2}, 2) == "synthesize"
    assert research.route_after_grade({**base, "decision": "rewrite"}, 0) == "synthesize"


def passages(*numbers: int) -> list[Passage]:
    """Return passages built from the API payload shape."""
    return [Passage.model_validate(passage_json(n)) for n in numbers]


def test_merge_passages_skips_chunks_already_seen() -> None:
    """New passages go after the known ones and a repeated chunk is not added twice."""
    merged = research.merge_passages(passages(1, 2), passages(2, 3))
    assert [p.page for p in merged] == [1, 2, 3]


def test_checked_answer_rejects_bad_markers() -> None:
    """A marker outside the shown passages, or no marker at all, is a CitationError."""
    for text in ("Claim [4].", "Claim [0].", "No marker.", "Claim [1, 4]."):
        with pytest.raises(CitationError):
            checked_answer(text, passages(1, 2, 3), "")


def test_a_grouped_citation_is_split_checked_and_renumbered() -> None:
    """[3, 1] cites both passages: they become [1][2] and both appear as citations."""
    answer = checked_answer("Both agree [3, 1].", passages(1, 2, 3), "")
    assert answer.text == "Both agree [1][2]."
    assert [c.page for c in answer.citations] == [3, 1]


@pytest.mark.anyio
async def test_grader_ignores_numbers_it_was_not_shown(agent_settings: Settings) -> None:
    """A verdict for passage 9 of 2 is ignored; an ungraded passage is not kept."""
    reply = schemas.GradeResult(
        grades=[
            schemas.PassageGrade(passage=1, relevant=True),
            schemas.PassageGrade(passage=9, relevant=True),
        ],
        sufficient=True,
    )
    grading = await grade_passages(ScriptedLlm(reply), "q", passages(1, 2), agent_settings)
    assert [p.page for p in grading.relevant] == [1] and grading.sufficient


@pytest.mark.anyio
async def test_grader_keeps_no_more_than_the_cap_in_rank_order(agent_settings: Settings) -> None:
    """Of 5 passages all marked relevant, only the first 2 are kept when the cap is 2."""
    settings = agent_settings.model_copy(update={"agent_max_kept_passages": 2})
    grading = await grade_passages(ScriptedLlm(grade(1, 2, 3, 4, 5, total=5)), "q", passages(
        1, 2, 3, 4, 5), settings)
    assert [p.page for p in grading.relevant] == [1, 2]


@pytest.mark.anyio
async def test_prompts_ask_for_every_paper_when_the_question_spans_several(
    agent_settings: Settings,
) -> None:
    """The grader and the writer are told each paper must be covered, and see each source."""
    grader = ScriptedLlm(grade(1, 2, total=2))
    question = "What do these papers claim?"
    grading = await grade_passages(grader, question, passages(1, 2), agent_settings)
    assert "every paper shown" in grader.prompts[0] and "source=" in grader.prompts[0]
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Paper one [1]. Paper two [2]."))
    await write_answer(writer, question, grading.relevant, "", agent_settings)
    assert "answer for each paper in turn" in writer.prompts[0]


@pytest.mark.anyio
async def test_model_reply_that_misses_its_schema_is_an_error() -> None:
    """GeminiJson validates the JSON text and raises ModelOutputError for a bad reply."""
    from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole

    from agents.llm.client import GeminiJson

    class FakeLlm:
        """A LlamaIndex-like model with one chat reply."""

        def __init__(self, text: str) -> None:
            """Keep the reply text."""
            self.text = text

        async def achat(self, messages: object, **kwargs: object) -> ChatResponse:
            """Return the reply with Gemini-style usage."""
            usage = {"prompt_token_count": 1_000_000, "candidates_token_count": 0}
            message = ChatMessage(role=MessageRole.ASSISTANT, content=self.text)
            return ChatResponse(message=message, raw={"usage_metadata": usage})

    settings = Settings(llm_prices_per_mtok={"m": (2.0, 8.0)})
    good = GeminiJson(FakeLlm('{"query": "x"}'), "m", settings)  # type: ignore[arg-type]
    reply = await good.reply("p", schemas.QueryRewrite, "agent_rewrite")
    assert reply.value.query == "x" and reply.cost_usd == pytest.approx(2.0)
    bad = GeminiJson(FakeLlm("not json"), "m", settings)  # type: ignore[arg-type]
    with pytest.raises(ModelOutputError):
        await bad.reply("p", schemas.QueryRewrite, "agent_rewrite")

    class CutOffLlm:
        """A model whose reply ends before it is complete, and one that fails otherwise."""

        def __init__(self, message: str) -> None:
            """Keep the error text."""
            self.message = message

        async def achat(self, messages: object, **kwargs: object) -> ChatResponse:
            """Raise as LlamaIndex does."""
            raise RuntimeError(self.message)

    cut = GeminiJson(CutOffLlm("Response was terminated early: MAX_TOKENS"), "m", settings)  # type: ignore[arg-type]
    with pytest.raises(ModelOutputError):
        await cut.reply("p", schemas.QueryRewrite, "agent_rewrite")
    other = GeminiJson(CutOffLlm("boom"), "m", settings)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="boom"):
        await other.reply("p", schemas.QueryRewrite, "agent_rewrite")


def test_scripted_llm_satisfies_the_protocol() -> None:
    """The test double has the AgentLlm shape the nodes rely on."""
    llm: AgentLlm = ScriptedLlm()
    assert llm is not None


class BrokenLlm:
    """A model whose reply ends early (MAX_TOKENS), as the client reports it."""

    async def reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str
    ) -> schemas.Reply[T]:
        """Raise the error the client raises for a reply that ended before it was complete."""
        raise ModelOutputError(stage)


@pytest.mark.anyio
async def test_a_reply_that_ends_early_quotes_the_kept_passages(agent_settings: Settings) -> None:
    """A writer reply cut off mid-answer gives the graded passages, not a crashed run."""
    grader = ScriptedLlm(grade(1, total=1))
    _, answer = await run(agent_settings, rag_with([[1]], []), grader, BrokenLlm())
    assert answer.text.startswith(ANSWER_FAILED) and answer.citations
    assert answer.limited_by == "answer"


class GradesThenBreaks(ScriptedLlm):
    """A grader that answers its queued replies, then returns an unusable reply."""

    async def reply[T: BaseModel](
        self, prompt: str, schema: type[T], stage: str
    ) -> schemas.Reply[T]:
        """Return the next queued reply, or fail like a reply that ended early."""
        if not self.replies:
            raise ModelOutputError(stage)
        return await super().reply(prompt, schema, stage)


@pytest.mark.anyio
async def test_an_unusable_grade_keeps_the_passages_an_earlier_grade_kept(
    agent_settings: Settings,
) -> None:
    """The second grade breaks: the answer is written from the first grade's kept passage."""
    grader = GradesThenBreaks(
        grade(1, total=2, sufficient=False, missing="the dataset"),
        schemas.QueryRewrite(query="again"),
    )
    writer = ScriptedLlm(schemas.DraftAnswer(answerable=True, text="Found [1]."))
    _, answer = await run(agent_settings, rag_with([[1, 2], [2, 3]], []), grader, writer)

    assert [c.page for c in answer.citations] == [1]
    assert answer.limited_by is None
    with pytest.raises(ModelOutputError):
        await run(agent_settings, rag_with([[1]], []), GradesThenBreaks(), writer)
