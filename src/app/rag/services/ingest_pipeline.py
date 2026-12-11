"""Pure ingest steps: read document pages, split them into chunks, and derive stable chunk IDs."""

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode

from app.config.settings import Settings
from app.rag.prompts.patterns import LAYOUT_SUFFIXES
from app.rag.providers.layout_reader import read_layout
from app.rag.structured.table_cards import TableCard
from app.utils.fingerprint import fingerprint

# tidy_text writes paragraph breaks as one blank line; the splitter prefers to cut there.
PARAGRAPH_BREAK = "\n\n"


@dataclass(frozen=True)
class Chunk:
    """One searchable passage with its page and stable ID."""

    chunk_id: str
    page: int
    text: str
    headings: str = ""
    position: int = 0


def normalize(text: str) -> str:
    """Collapse runs of whitespace so equal text hashes the same way."""
    return " ".join(text.split())


def tidy_text(text: str) -> str:
    """Collapse spaces inside each line but keep line and paragraph breaks.

    Lines keep their order; blank-line runs become one blank line (a paragraph break). Used for
    the stored text of plain-text pages, so tables of contents, dialogue turns, and paragraphs
    stay apart (H06, N013, 2026-12-08: the whole novel had been one line per chunk).
    """
    lines = [" ".join(line.split()) for line in text.splitlines()]
    paragraphs = "\n".join(lines).split("\n\n")
    kept = [paragraph.strip("\n") for paragraph in paragraphs]
    return "\n\n".join(paragraph for paragraph in kept if paragraph)


def extract_pages(data: bytes, suffix: str) -> list[str]:
    """Return the extracted text of each page or section, in order, for a file with this suffix.

    The bytes are written to a private temporary folder that is deleted before returning.
    A file type without its own reader, such as plain text, comes back as one section.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"original{suffix}"
        path.write_bytes(data)
        documents = _read_documents(path)
    return [document.text for document in documents]


def _read_documents(path: Path) -> list[Document]:
    """Load one file with LlamaIndex's SimpleDirectoryReader, raising on a read error."""
    reader = SimpleDirectoryReader(input_files=[str(path)], raise_on_error=True)
    return reader.load_data()


def chunk_id_for(document_id: str, page: int, index: int, text: str) -> str:
    """Derive a stable ID from the document, its locator, and the normalized text hash."""
    text_hash = fingerprint(normalize(text))
    locator = f"{document_id}|page:{page}|chunk:{index}|{text_hash}"
    return str(uuid5(NAMESPACE_URL, locator))


def build_chunks(document_id: str, pages: list[str], settings: Settings) -> list[Chunk]:
    """Split every page into chunks, numbering pages from 1."""
    documents = _page_documents(document_id, pages)
    if not documents:
        return []
    nodes = _split_documents(documents, settings)
    return _to_chunks(document_id, nodes)


def build_table_card_chunks(document_id: str, cards: list[TableCard]) -> list[Chunk]:
    """Turn each sheet's table card into chunks, one page per sheet, headed by the sheet name.

    A table file is searched by its cards (columns, value lists, sample rows, key values), never
    by its rows; numbers come from SQL (2026-12-07, owner's decision). Never summarized, never
    in the graph.
    """
    chunks: list[Chunk] = []
    for page, card in enumerate(cards, start=1):
        for index, text in enumerate(card.texts):
            chunk_id = chunk_id_for(document_id, page, index, text)
            chunks.append(Chunk(chunk_id, page, text, headings=card.sheet, position=len(chunks)))
    return chunks


def _page_documents(document_id: str, pages: list[str]) -> list[Document]:
    """Wrap each non-empty page as a LlamaIndex document that keeps its page number."""
    return [
        Document(
            id_=f"{document_id}:{page_number}", text=cleaned, metadata={"page": page_number},
            excluded_embed_metadata_keys=["page"],
        )
        for page_number, page_text in enumerate(pages, start=1)
        if (cleaned := tidy_text(page_text))
    ]


def _split_documents(documents: list[Document], settings: Settings) -> list[BaseNode]:
    """Split page documents by character budget, using raw text for the chunk size."""
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_chars, chunk_overlap=settings.chunk_overlap_chars, tokenizer=list,
        paragraph_separator=PARAGRAPH_BREAK, include_prev_next_rel=False,
    )
    pipeline = IngestionPipeline(transformations=[splitter], disable_cache=True)
    return list(pipeline.run(documents=documents))


def _to_chunks(document_id: str, nodes: list[BaseNode]) -> list[Chunk]:
    """Turn split nodes into chunks with stable IDs. Numbering restarts at each page."""
    chunks: list[Chunk] = []
    next_index: dict[int, int] = {}
    for position, node in enumerate(nodes):
        page = node.metadata["page"]
        index = next_index.get(page, 0)
        text = node.get_content()
        chunk_id = chunk_id_for(document_id, page, index, text)
        chunks.append(Chunk(chunk_id, page, text, position=position))
        next_index[page] = index + 1
    return chunks


def uses_layout_reader(suffix: str) -> bool:
    """Return True when the layout ingestor reads this file type (PDF, DOCX, PPTX, HTML)."""
    return suffix.lower() in LAYOUT_SUFFIXES


def build_layout_chunks(
    document_id: str, data: bytes, suffix: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Read a file with the layout ingestor, chunk its blocks, and return (pages, chunks).

    Blocks under one heading on one page are joined up to LAYOUT_CHUNK_CHARS; a table is a chunk
    of its own, split by rows with its header repeated when it is longer than that.
    """
    document = read_layout(data, suffix, settings)
    pieces = [piece for block in document.chunks() for piece in _block_pieces(block, settings)]
    chunks = _layout_chunks(document_id, _joined(pieces, settings.layout_chunk_chars))
    return _layout_page_count(document.json), chunks


@dataclass(frozen=True)
class _Piece:
    """One layout block's text with the page and heading path it sits under."""

    page: int
    headings: str
    text: str
    is_table: bool = False


def _block_pieces(block: Any, settings: Settings) -> list[_Piece]:
    """Turn one paragraph, list item, or table block into pieces no longer than a chunk."""
    page = block.page_idx + 1 if block.page_idx >= 0 else 1
    headings = " > ".join(
        parent.to_text() for parent in block.parent_chain() if parent.tag == "header"
    )
    if block.tag == "table":
        return [
            _Piece(page, headings, text, is_table=True)
            for text in _table_texts(block, settings.layout_chunk_chars)
        ]
    text = block.to_text(include_children=True, recurse=True).strip()
    if not text:
        return []
    return [_Piece(page, headings, part) for part in _split_long(text, settings)]


def _split_long(text: str, settings: Settings) -> list[str]:
    """Split a block longer than a chunk at sentence ends, as the plain reader does."""
    if len(text) <= settings.layout_chunk_chars:
        return [text]
    splitter = SentenceSplitter(
        chunk_size=settings.layout_chunk_chars, chunk_overlap=settings.chunk_overlap_chars,
        tokenizer=list, paragraph_separator=PARAGRAPH_BREAK, include_prev_next_rel=False,
    )
    return splitter.split_text(text)


def _table_texts(table: Any, limit: int) -> list[str]:
    """Return a table as Markdown, cut by rows into parts of at most limit characters.

    Every part starts with the header row, so each value keeps its column heading.
    """
    header = "\n".join(row.to_text() for row in table.headers).strip()
    parts: list[str] = []
    current = header
    for row in table.rows:
        line = row.to_text().strip()
        if current != header and len(current) + len(line) + 1 > limit:
            parts.append(current)
            current = header
        current = f"{current}\n{line}" if current else line
    if current and current != header:
        parts.append(current)
    return parts or ([header] if header else [])


def _joined(pieces: list[_Piece], limit: int) -> list[_Piece]:
    """Join neighboring text pieces with the same page and headings, up to limit characters."""
    joined: list[_Piece] = []
    for piece in pieces:
        last = joined[-1] if joined else None
        if last and _can_join(last, piece, limit):
            text = f"{last.text}{PARAGRAPH_BREAK}{piece.text}"
            joined[-1] = _Piece(last.page, last.headings, text)
        else:
            joined.append(piece)
    return joined


def _can_join(last: _Piece, piece: _Piece, limit: int) -> bool:
    """Return True when the piece continues the last one: same page and headings, still short."""
    if last.is_table or piece.is_table:
        return False
    same_place = (last.page, last.headings) == (piece.page, piece.headings)
    return same_place and len(last.text) + len(piece.text) + len(PARAGRAPH_BREAK) <= limit


def _layout_chunks(document_id: str, pieces: list[_Piece]) -> list[Chunk]:
    """Turn pieces into chunks with stable IDs, numbered within each page."""
    chunks: list[Chunk] = []
    next_index: dict[int, int] = {}
    for piece in pieces:
        if not normalize(piece.text):
            continue
        index = next_index.get(piece.page, 0)
        chunk_id = chunk_id_for(document_id, piece.page, index, piece.text)
        chunks.append(Chunk(chunk_id, piece.page, piece.text, piece.headings, len(chunks)))
        next_index[piece.page] = index + 1
    return chunks


def _layout_page_count(blocks: list[dict[str, Any]]) -> int:
    """Return the page count from the highest block page index, counting one for no pages.

    Pages with no text have no blocks, so a document ending in blank pages counts short.
    """
    pages = [block.get("page_idx", -1) for block in blocks]
    return max(max(pages, default=-1) + 1, 1)
