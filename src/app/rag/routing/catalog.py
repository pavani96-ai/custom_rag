"""The no-evidence reply that also names what the collection holds."""

from app.rag.prompts import prompts
from app.schema.models import DocumentSummary


def no_evidence_text(documents: list[DocumentSummary], limit: int) -> str:
    """Return INSUFFICIENT_EVIDENCE followed by up to `limit` file names, or alone when empty."""
    if not documents:
        return prompts.INSUFFICIENT_EVIDENCE
    shown = [document.filename for document in documents[:limit]]
    extra = len(documents) - len(shown)
    return prompts.DOCUMENT_LIST_REPLY.format(
        evidence=prompts.INSUFFICIENT_EVIDENCE, count=len(documents),
        noun="document" if len(documents) == 1 else "documents", names=", ".join(shown),
        more=prompts.DOCUMENT_LIST_MORE.format(count=extra) if extra > 0 else "",
    )
