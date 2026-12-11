"""One model call that returns a Pydantic value and what the call cost.

The graph nodes take an `AgentLlm`, so tests pass a fake and make no network call.
"""

from typing import Protocol

from llama_index.core.llms import LLM, ChatMessage, MessageRole
from pydantic import BaseModel, ValidationError

from agents.exceptions import ModelOutputError
from agents.llm.prompts import TERMINATED_EARLY
from agents.llm.schemas import Reply
from app.config.settings import Settings
from app.observability.metrics import call_cost_usd, llm_stage


class AgentLlm(Protocol):
    """What a node needs from a model: ask for JSON that matches a schema."""

    async def reply[T: BaseModel](self, prompt: str, schema: type[T], stage: str) -> Reply[T]:
        """Return the reply validated as `schema`; raise ModelOutputError when it does not fit."""
        ...


class GeminiJson:
    """A Gemini model that answers in JSON, logged as `llm_usage` under the given stage."""

    def __init__(self, llm: LLM, model: str, settings: Settings) -> None:
        """Keep the LlamaIndex model, its name (for prices), and the settings."""
        self._llm = llm
        self._model = model
        self._settings = settings

    async def reply[T: BaseModel](self, prompt: str, schema: type[T], stage: str) -> Reply[T]:
        """Call the model with the schema as Gemini's response schema and validate the text."""
        messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
        config = {"response_mime_type": "application/json", "response_schema": schema}
        with llm_stage(stage):
            try:
                response = await self._llm.achat(messages, generation_config=config)
            except RuntimeError as exc:
                if TERMINATED_EARLY not in str(exc):
                    raise
                raise ModelOutputError(stage) from exc
        text = str(response.message.content or "")
        try:
            value = schema.model_validate_json(text)
        except ValidationError as exc:
            raise ModelOutputError(stage) from exc
        return Reply(value, call_cost_usd(self._settings, self._model, response.raw))
