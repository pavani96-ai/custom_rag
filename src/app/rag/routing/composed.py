"""Combine the partial answers of a composed question into one answer.

Each part is answered on its own (parallel) or in order (multistep). This module holds the shared
part type, the source renumbering, and the single synthesis call that writes the final answer.
"""

from dataclasses import dataclass, field

from app.config.settings import Settings
from app.observability import get_logger
from app.rag.prompts.prompts import PLAIN_TEXT_RULE
from app.rag.providers.llm import build_llm
from app.schema.models import CitedPassage

logger = get_logger(__name__)

PART_FAILED = "This part could not be answered."
MAX_CONTEXT_CHARS = 1000


@dataclass(frozen=True)
class Part:
    """The answer to one sub-question and the document passages it used."""

    answer: str
    sources: list[CitedPassage] = field(default_factory=list)


def combine_parts(*, settings: Settings, question: str, parts: list[Part]) -> str:
    """Write one answer from the partial answers. If the model fails, join the parts instead."""
    try:
        response = build_llm(settings).complete(synthesis_prompt(question, parts))
        return str(response.text).strip()
    except Exception:
        logger.exception("composed_synthesis_failed")
        return "\n\n".join(part.answer for part in parts)


def synthesis_prompt(question: str, parts: list[Part]) -> str:
    """Build the synthesis prompt from the question and each partial answer, in order."""
    partials = "\n\n".join(
        f"Part {number}: {part.answer}" for number, part in enumerate(parts, start=1)
    )
    return (
        f"{PLAIN_TEXT_RULE}\n"
        "Write one answer to the question using only the partial answers below. "
        "If a part says it could not be answered, say which part is missing.\n\n"
        f"Question: {question}\n\nPartial answers:\n{partials}\n"
    )


def collect_sources(parts: list[Part]) -> list[CitedPassage]:
    """Gather the sources of every part and renumber them 1..n in order of first use."""
    gathered = [source for part in parts for source in part.sources]
    return renumber(gathered)


def renumber(sources: list[CitedPassage]) -> list[CitedPassage]:
    """Drop repeated passages and number the rest 1..n in order of first use."""
    seen: dict[str, CitedPassage] = {}
    for source in sources:
        seen.setdefault(str(source.passage.chunk_id), source)
    return [
        CitedPassage(source_id=index, passage=source.passage, rerank_score=source.rerank_score)
        for index, source in enumerate(seen.values(), start=1)
    ]


def chained_question(text: str, previous_answer: str) -> str:
    """Add the previous step's answer, trimmed to a fixed length, to a sub-question."""
    context = previous_answer[:MAX_CONTEXT_CHARS]
    return f"{text}\n\nAnswer from the previous step: {context}"
