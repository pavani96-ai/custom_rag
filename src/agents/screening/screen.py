"""The question screen: a NeMo Guardrails input rail against prompt injection and
non-research messages (owner, 2026-12-10).

NeMo Guardrails runs the rail (`rails/`); its action applies the pattern rules in
`agents/injection_patterns.py`, so no model is called and a question costs about 0.05 s. NeMo's own
rails without a model do not fit this threat: jailbreak heuristics measure perplexity with GPT-2
(torch and transformers, aimed at gibberish suffixes) and injection detection runs YARA rules over
model output. Its model-based "self check input" rail is the one the owner removed from the RAG.
"""

from functools import lru_cache
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from agents.screening.chat_patterns import chat_kind
from agents.screening.injection_patterns import matching_category

RAILS_DIR = Path(__file__).parent / "rails"


@lru_cache(maxsize=1)
def screen_rails() -> LLMRails:
    """Build the input rail once per process."""
    return LLMRails(RailsConfig.from_path(str(RAILS_DIR)))


async def screen_question(question: str) -> str | None:
    """Name why the rail blocked the message (an injection category or a chat kind), else None."""
    result = await screen_rails().check_async(
        messages=[{"role": "user", "content": question}], rail_types=[RailType.INPUT]
    )
    if result.status != RailStatus.BLOCKED:
        return None
    return matching_category(question) or chat_kind(question) or "blocked"
