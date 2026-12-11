"""Mark document chunks that contain instructions aimed at an AI assistant (indirect injection).

Runs at ingest, after chunking and before embedding, as a LlamaIndex transformation. A chunk
that matches an instruction-like pattern (patterns.py) goes to the NeMo document rail, or every
chunk does when GUARDRAILS_DOC_SCAN is "all". A chunk the rail blocks gets the metadata
`injection_risk` and `injection_reason`; it is kept, because dropping it could lose evidence.
At question time the answer model sees it marked as untrusted (or not at all, with
GUARDRAILS_DOC_ACTION=exclude). If the rail cannot run, a chunk that matched a pattern stays
flagged, since marking it only changes its wording for the model.
"""

from collections.abc import Sequence
from typing import Any

from llama_index.core.schema import BaseNode, TransformComponent
from pydantic import PrivateAttr

from app.config.settings import Settings
from app.guardrails.patterns import injection_reason
from app.guardrails.rails import Verdict, check_chunks
from app.observability.logs import get_logger

logger = get_logger(__name__)

RISK_KEY = "injection_risk"
REASON_KEY = "injection_reason"
MODEL_RAIL_REASON = "model_rail"


def scan_chunks(settings: Settings, texts: list[str]) -> list[str]:
    """Return one reason per chunk: "" for a safe chunk, else why it is flagged."""
    if not settings.guardrails_enabled:
        return [""] * len(texts)
    reasons = [injection_reason(text) for text in texts]
    scan_all = settings.guardrails_doc_scan == "all"
    chosen = [i for i, reason in enumerate(reasons) if reason or scan_all]
    verdicts = check_chunks(settings, [texts[i] for i in chosen])
    for index, verdict in zip(chosen, verdicts, strict=True):
        reasons[index] = _final_reason(reasons[index], verdict)
    return reasons


def _final_reason(pattern_reason: str, verdict: Verdict) -> str:
    """Combine a chunk's pattern match with the document rail's verdict."""
    if verdict.failed:
        return pattern_reason
    if verdict.allowed:
        return ""
    return pattern_reason or MODEL_RAIL_REASON


class InjectionScanner(TransformComponent):
    """Ingestion transformation that flags nodes whose text tries to instruct the assistant."""

    _settings: Settings = PrivateAttr()

    def __init__(self, settings: Settings, **kwargs: Any) -> None:
        """Keep the settings that decide whether and how to scan."""
        super().__init__(**kwargs)
        self._settings = settings

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        """Flag risky nodes in place and return all of them."""
        reasons = scan_chunks(self._settings, [node.get_content() for node in nodes])
        for node, reason in zip(nodes, reasons, strict=True):
            if reason:
                _mark(node, reason)
        flagged = sum(1 for reason in reasons if reason)
        logger.info("document_scan", chunks=len(nodes), flagged=flagged)
        return nodes


def _mark(node: BaseNode, reason: str) -> None:
    """Add the risk metadata and keep it out of the embedded and model-visible text."""
    node.metadata[RISK_KEY] = True
    node.metadata[REASON_KEY] = reason
    node.excluded_embed_metadata_keys += [RISK_KEY, REASON_KEY]
    node.excluded_llm_metadata_keys += [RISK_KEY, REASON_KEY]
