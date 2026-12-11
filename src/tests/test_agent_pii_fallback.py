"""Tests for PII masking at the gateway and the model fallback."""

import httpx
import pytest
from test_agent_gateway import ask
from test_agent_research import ScriptedLlm, grade

from agents.exceptions import ModelOutputError
from agents.llm.client import FallbackLlm
from agents.llm.schemas import DraftAnswer, Reply, StandaloneQuestion
from app.config.settings import Settings
from app.utils.pii import mask_pii

pytestmark = pytest.mark.anyio


class Outage(Exception):
    """A provider error that carries an HTTP status, as the Google SDK's errors do."""

    def __init__(self, code: int) -> None:
        """Keep the status code."""
        super().__init__("provider error")
        self.code = code


class Failing:
    """A model that always raises the given error."""

    def __init__(self, error: Exception) -> None:
        """Keep the error and count the calls."""
        self.error = error
        self.calls = 0

    async def reply(self, prompt: str, schema: type, stage: str) -> Reply:
        """Raise the error."""
        self.calls += 1
        raise self.error


def test_personal_data_is_masked_and_research_text_is_not() -> None:
    """Emails, cards (Luhn only), SSNs, phones, IPs and pasted keys are masked; arXiv IDs,
    years, dates and a long number that is not a card are left alone."""
    text = (
        "Mail ana@example.com or call +1 415-555-0132. Card 4111 1111 1111 1111, "
        "not 1234 5678 9012 3456. SSN 123-45-6789 from 10.0.0.12 with key "
        "AIzaSyA1234567890abcdefghijklmnopqrstuv. See arXiv:2005.11401v4, 2023-05-01, 999.1.1.1."
    )
    masked, found = mask_pii(text)
    assert "ana@example.com" not in masked and "4111" not in masked and "123-45" not in masked
    assert "AIza" not in masked and "415-555" not in masked and "10.0.0.12" not in masked
    assert "arXiv:2005.11401v4" in masked and "2023-05-01" in masked and "999.1.1.1" in masked
    assert "1234 5678 9012 3456" in masked
    assert found == {"secret": 1, "email": 1, "ssn": 1, "card": 1, "phone": 1, "ip": 1}


async def test_the_question_is_masked_before_the_rag_and_the_models(
    agent_settings: Settings,
) -> None:
    """The RAG's search and the grader's prompt see the placeholder, never the address."""
    from test_agent_research import rag_with

    seen: list[httpx.Request] = []
    grader = ScriptedLlm(grade(1, 2, 3))
    writer = ScriptedLlm(DraftAnswer(answerable=True, text="Found [1]."))
    response, _ = await ask(
        agent_settings, rag_with([[1, 2, 3]], seen), grader, writer,
        query="What is CRAG? Mail me at ana@example.com",
    )
    assert response.status_code == 200
    assert b"ana@example.com" not in seen[0].content and b"[EMAIL]" in seen[0].content
    assert all("ana@example.com" not in prompt for prompt in grader.prompts + writer.prompts)


async def test_a_provider_outage_falls_back_once_and_other_errors_do_not() -> None:
    """A 503 or a timeout is answered by the other model; a bad reply or a 400 is raised."""
    good = ScriptedLlm(StandaloneQuestion(question="ok"), StandaloneQuestion(question="ok"))
    outage = Failing(Outage(503))
    reply = await FallbackLlm(outage, good).reply("p", StandaloneQuestion, "stage")
    assert reply.value.question == "ok" and outage.calls == 1 and len(good.prompts) == 1

    timed_out = await FallbackLlm(Failing(TimeoutError()), good).reply(
        "p", StandaloneQuestion, "stage"
    )
    assert timed_out.value.question == "ok"

    for error in (ModelOutputError("stage"), Outage(400)):
        spare = ScriptedLlm()
        with pytest.raises(type(error)):
            await FallbackLlm(Failing(error), spare).reply("p", StandaloneQuestion, "stage")
        assert spare.prompts == []
