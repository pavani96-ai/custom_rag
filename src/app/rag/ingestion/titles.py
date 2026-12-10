"""Document titles and section kinds, written into chunk metadata at ingest.

A text document's title is read by LlamaIndex's TitleExtractor with the small model: one call per
chunk for the first TITLE_EXTRACT_NODES chunks, then one call that picks the title. The title is
stored on the document (migration 0013) with the identity of the text it was read from, so a
reindex with the same text makes no model call. A table file's title is its file name.

A chunk's section kind is "references" when one of its layout headings is a reference list
(References, Bibliography). The graph never reads those chunks (2026-12-08); search reads them
like any other chunk (the section filter was removed, owner 2026-12-08).
"""

import re

import structlog
from llama_index.core.extractors import TitleExtractor
from llama_index.core.schema import TextNode

from app.config.settings import Settings
from app.db.database import Db
from app.db.document_titles import store_title, stored_title
from app.observability.metrics import llm_stage
from app.rag.prompts.prompts import TITLE_COMBINE_PROMPT, TITLE_NODE_PROMPT
from app.rag.providers.llm import build_llm
from app.utils.fingerprint import fingerprint_parts

logger = structlog.get_logger(__name__)

# Bump when the title prompts or inputs change, so stored titles are read again.
# 2: chunks are read with their headings (the layout reader keeps a paper's title line there).
TITLE_VERSION = "2"
MAX_TITLE_CHARS = 300
REFERENCES = "references"
BODY = "body"
HEADING_SEPARATOR = " > "
REFERENCE_HEADING = re.compile(
    r"^\s*(?:[\dIVX]+\.?\s*)?(?:references|bibliography|works cited)\s*$", re.IGNORECASE
)


def section_kind(headings: str) -> str:
    """Return "references" when one of the chunk's headings is a reference list, else "body"."""
    parts = headings.split(HEADING_SEPARATOR) if headings else []
    return REFERENCES if any(REFERENCE_HEADING.match(part) for part in parts) else BODY


def title_text(text: str, headings: str) -> str:
    """Return a chunk as the title reader sees it: its headings, then its text.

    The reader may put a paper's title line in the first chunk's headings, not in its text
    (CRAG's title was missed and GraphRAG's was invented without them; 2026-12-08).
    """
    return f"{headings}\n\n{text}" if headings else text


def title_identity(texts: list[str], model: str) -> str:
    """Hash the chunks a title is read from, the model, and the title prompt version."""
    return fingerprint_parts([TITLE_VERSION, model, *texts], separator="\0")


def document_title(db: Db, document_id: str, texts: list[str], settings: Settings) -> str:
    """Return the document's title: the stored one for the same text, else read and stored.

    "" when the model call fails; nothing is stored then, so the next index run tries again.
    """
    model = settings.gemini_summary_model
    first = texts[: settings.title_extract_nodes]
    identity = title_identity(first, model)
    cached = stored_title(db, document_id, identity)
    if cached is not None:
        return cached
    title = read_title(settings, first, model)
    if title:
        store_title(db, document_id, title, identity)
    return title


def read_title(settings: Settings, texts: list[str], model: str) -> str:
    """Ask TitleExtractor for the title of the text; "" when there is no text or a call fails."""
    if not texts:
        return ""
    extractor = TitleExtractor(
        llm=build_llm(settings, model=model), nodes=len(texts),
        node_template=TITLE_NODE_PROMPT, combine_template=TITLE_COMBINE_PROMPT, num_workers=1,
    )
    try:
        with llm_stage("title_extract"):
            found = extractor.extract([TextNode(text=text) for text in texts])
    except Exception as error:  # a title is optional; indexing goes on without one
        logger.warning("title_extract_failed", error=type(error).__name__)
        return ""
    return clean_title(found[0].get("document_title", "")) if found else ""


def clean_title(text: object) -> str:
    """Return the title on one line, without surrounding quotes, cut to MAX_TITLE_CHARS."""
    return " ".join(str(text).split()).strip("\"'").strip()[:MAX_TITLE_CHARS]
