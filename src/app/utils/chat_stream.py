"""Chat turn helpers: prompt assembly, streamed generation, citation checks, and SSE frames."""

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

from llama_index.llms.google_genai import GoogleGenAI

from app.guardrails.untrusted import model_text
from app.observability.metrics import llm_stage
from app.rag.providers.llm import make_messages
from app.schema.models import CitedPassage, Passage

# Matches [1], [1][2], and [1, 2]. The group holds the comma-separated IDs.
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A marker can only hold digits, commas, and spaces. Longer runs are text, not a marker.
MAX_MARKER_CHARS = 40
MARKER_SPACE = " \t"


def cited_ids(text: str) -> list[int]:
    """Return the distinct source IDs cited in the text, in order of first appearance."""
    numbers = (
        number for group in CITATION_PATTERN.findall(text) for number in re.findall(r"\d+", group)
    )
    return list(dict.fromkeys(int(number) for number in numbers))


def citations_are_valid(ids: list[int], source_count: int) -> bool:
    """Return True when every cited ID refers to a passage that was supplied."""
    return all(1 <= index <= source_count for index in ids)


def build_contents(
    question: str, history: list[dict[str, str]], sources: list[CitedPassage], summary: str = "",
) -> str:
    """Serialize the question, summary of older turns, recent turns, and passages as JSON.

    Everything is data inside the JSON, so stored text cannot act as instructions. The parts
    that stay the same from turn to turn come first and the question last, so Gemini's prompt
    cache can reuse the shared prefix.
    """
    return json.dumps(
        {
            "conversation_summary": summary,
            "history": history,
            "passages": [
                {
                    "source_id": source.source_id, "document": document_label(source.passage),
                    "text": model_text(source.passage),
                }
                for source in sources
            ],
            "question": question,
        }
    )


def document_label(passage: Passage) -> str:
    """Name the passage's document for the model: its title and file, or the file alone.

    Without it the model could not tell which paper a passage came from (BRD05, BRD16:
    results credited to the wrong paper; 2026-12-08).
    """
    if passage.document_title:
        return f"{passage.document_title} ({passage.filename})"
    return passage.filename


def strip_citation_markers(text: str) -> str:
    """Remove [n] citation markers and the spaces before them, then trim the ends."""
    return re.sub(rf"[{MARKER_SPACE}]*{CITATION_PATTERN.pattern}", "", text).strip()


class CitationMarkerFilter:
    """Remove citation markers from streamed text, even when one arrives split across deltas.

    Spaces before a possible marker wait until the next character decides whether the
    marker is real. A real marker and its spaces are dropped. Anything else is released.
    """

    def __init__(self) -> None:
        """Start with nothing held."""
        self._pending_space = ""
        self._held = ""

    def feed(self, text: str) -> str:
        """Return the part of the text that is safe to show now."""
        return "".join(self._consume(char) for char in text)

    def flush(self) -> str:
        """Return whatever is still held at the end of the stream."""
        if self._held:
            return self._release(self._take_held())
        emitted, self._pending_space = self._pending_space, ""
        return emitted

    def _consume(self, char: str) -> str:
        """Process one character and return the text it releases."""
        if self._held:
            return self._consume_held(char)
        if char == "[":
            self._held = char
            return ""
        if char in MARKER_SPACE:
            self._pending_space += char
            return ""
        return self._release(char)

    def _consume_held(self, char: str) -> str:
        """Extend a possible marker, then decide when it is a marker or plain text."""
        self._held += char
        if char == "]":
            return self._finish_marker()
        if char == "[":
            return self._release_before_new_marker()
        if not (char.isdigit() or char in ", ") or len(self._held) > MAX_MARKER_CHARS:
            return self._release(self._take_held())
        return ""

    def _finish_marker(self) -> str:
        """Drop the held text if it is a marker, otherwise release it as plain text."""
        if CITATION_PATTERN.fullmatch(self._held):
            self._take_held()
            self._pending_space = ""
            return ""
        return self._release(self._take_held())

    def _release_before_new_marker(self) -> str:
        """Release the held text that was not a marker, then start holding the new '['."""
        not_a_marker = self._held[:-1]
        self._held = "["
        return self._release(not_a_marker)

    def _take_held(self) -> str:
        """Empty the held text and return it."""
        held, self._held = self._held, ""
        return held

    def _release(self, text: str) -> str:
        """Return the waiting spaces followed by the given text."""
        emitted = self._pending_space + text
        self._pending_space = ""
        return emitted


async def stream_answer(llm: GoogleGenAI, contents: str, instruction: str) -> AsyncIterator[str]:
    """Yield answer text as the model produces it, without blocking. Callers join the pieces.

    Token usage is logged by the usage handler when the stream ends (app.observability.metrics).
    """
    messages = make_messages(instruction, contents)
    with llm_stage("chat"):
        stream = await llm.astream_chat(messages)
    async for chunk in stream:
        if chunk.delta:
            yield chunk.delta


@dataclass(frozen=True)
class ChatStatus:
    """A progress note in a routed answer stream, sent as a status event, not answer text."""

    text: str


def sse_frame(event: str, data: dict) -> str:
    """Format one server-sent event with a JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def cited_passages(sources: list[CitedPassage], ids: list[int]) -> list[CitedPassage]:
    """Return the supplied passages that the answer cited, in citation order."""
    return [sources[index - 1] for index in ids]


async def raise_in_stream(error: BaseException) -> AsyncIterator[str]:
    """A stream that raises the error, so the chat sends it as an error event."""
    raise error
    yield ""  # pragma: no cover  (makes this an async generator)


async def text_stream(*pieces: str) -> AsyncIterator[str]:
    """A stream that yields the given pieces of text, in order."""
    for piece in pieces:
        yield piece
