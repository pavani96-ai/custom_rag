"""Answer broad and thematic questions from collection community reports (GraphRAG v2 way).

Follows the LlamaIndex GraphRAG v2 cookbook (GraphRAGQueryEngine): find the entities closest to
the question, take the communities those entities belong to, answer the question from each
community's report (map, in parallel), then combine those answers into one (reduce). Only
communities of this collection whose documents are all ready are read, most matched entities
first, at most GRAPH_BROAD_COMMUNITIES. No matching community means no answer here, and the
caller uses document search.
"""

import contextvars
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from app.config.settings import Settings
from app.guardrails.untrusted import user_question
from app.observability.llm_usage import llm_stage
from app.observability.tracing import timed_stage
from app.rag.graph.collection_communities import (
    COLLECTION_COMMUNITY_VERSION,
    COLLECTION_SCOPE,
    COMMUNITY_LABEL,
)
from app.rag.graph.search import seed_entities
from app.rag.prompts.prompts import MAP_PROMPT, REDUCE_PROMPT
from app.rag.providers.llm import build_llm
from app.rag.routing.summary import _summary_llm
from app.rag.storage.graph_store import get_graph_store

NONE_REPLY = "NONE"
# Seeds are fetched across all collections' entities, then matched against this collection's
# communities, so more are fetched than the cookbook's similarity_top_k.
SEED_OVERFETCH = 5
COMMUNITIES_QUERY = f"""
MATCH (c:`{COMMUNITY_LABEL}` {{collection_id: $collection_id, scope: $scope, version: $version}})
WHERE all(d IN c.document_ids WHERE d IN $document_ids)
WITH c, size([m IN c.members WHERE m IN $seeds]) AS matched
WHERE matched > 0
RETURN c.text AS text ORDER BY matched DESC, c.size DESC LIMIT $limit
"""


def relevant_reports(
    settings: Settings, question: str, collection_id: str, document_ids: list[str]
) -> list[str]:

    """Return the reports of the communities holding the question's closest entities."""
    store = get_graph_store(settings)
    with timed_stage("graph_broad_seeds"):
        seeds = seed_entities(
            store, question, settings, settings.graph_broad_entities * SEED_OVERFETCH
        )
    if not seeds:
        return []
    rows = store.structured_query(
        COMMUNITIES_QUERY,
        param_map={
            "collection_id": collection_id, "scope": COLLECTION_SCOPE,
            "version": COLLECTION_COMMUNITY_VERSION, "document_ids": document_ids, "seeds": seeds,
            "limit": settings.graph_broad_communities,
        },
    )
    return [row["text"] for row in rows or [] if row["text"]]


def community_answers(settings: Settings, question: str, reports: list[str]) -> list[str]:

    """Answer the question from each report in parallel (map); drop NONE replies."""

    llm = build_llm(settings, model=settings.gemini_summary_model, timeout_ms=60_000)
    wrapped = user_question(question)

    def read(report: str) -> str:
        """Return one community's answer to the question."""
        return str(llm.complete(MAP_PROMPT.format(report=report, question=wrapped)).text).strip()

    context = contextvars.copy_context()
    with timed_stage("graph_broad_map"), llm_stage("graph_broad_map"):
        with ThreadPoolExecutor(settings.graph_global_workers) as pool:
            answers = list(pool.map(lambda report: context.copy().run(read, report), reports))
    return [text for text in answers if text and not text.upper().startswith(NONE_REPLY)]


def combine_prompt(question: str, answers: list[str]) -> str:

    """Build the reduce prompt from the community answers."""

    context = "\n\n".join(f"Answer {number}:\n{text}" for number, text in enumerate(answers, 1))
    return REDUCE_PROMPT.format(context=context, question=user_question(question))


def answer_broad(settings: Settings, question: str, reports: list[str]) -> str | None:

    """Map over the reports, then combine; None when no report answers the question."""

    answers = community_answers(settings, question, reports)
    if not answers:
        return None
    with timed_stage("graph_broad_reduce"), llm_stage("graph_broad_reduce"):
        return str(_summary_llm(settings).complete(combine_prompt(question, answers)).text)


def stream_broad(settings: Settings, question: str, reports: list[str]) -> Iterator[str] | None:

    """Like answer_broad, but stream the combining call."""

    answers = community_answers(settings, question, reports)
    if not answers:
        return None
    with llm_stage("graph_broad_reduce"):  # set only while the stream is created
        stream = _summary_llm(settings).stream_complete(combine_prompt(question, answers))
    return (response.delta for response in stream if response.delta)
