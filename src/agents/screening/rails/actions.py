"""The NeMo actions behind the question screen: they run the pattern rules, no model call."""

from nemoguardrails.actions import action

from agents.screening.chat_patterns import chat_kind
from agents.screening.injection_patterns import matching_category


@action(name="question_has_pattern")
async def question_has_pattern(text: str) -> bool:
    """Return True when the question matches an injection pattern."""
    return matching_category(text) is not None


@action(name="message_is_chat")
async def message_is_chat(text: str) -> bool:
    """Return True when the message is a greeting, thanks, or a question about the assistant."""
    return chat_kind(text) is not None
