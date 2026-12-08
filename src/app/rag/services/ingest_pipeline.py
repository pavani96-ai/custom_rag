"""Pure ingest steps: read document pages, split them into chunks, and derive stable chunk IDs."""

import json
import re
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from docling.datamodel.base_models import FormatToExtensions, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.serializer.base import BaseDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument
from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader

from app.config.settings import Settings
from app.rag.structured.table_query import TableCard
from app.utils.fingerprint import fingerprint

# Every file type the installed Docling reads goes to Docling; only the rest use
# SimpleDirectoryReader and SentenceSplitter (owner, 2026-12-08: "if and only if the document
# cannot be handled by Docling"). The list comes from Docling, so a new Docling format needs no
# change here. Docling reads .json only as its own document format, so .json is left out (a JSON
# upload is a table file and never reaches the chunker).
DOCLING_SUFFIXES = frozenset(
    f".{extension}" for extensions in FormatToExtensions.values() for extension in extensions
) - {".json"}
# Docling reads .txt as Markdown, so plain-text titles ("CHAPTER XVII.") give it no structure,
# only bigger chunks. A .txt goes to Docling only when it has Markdown headings (owner,
# 2026-12-08: on the novel, Docling chunks passed 53 of 64 hand-graded questions, the sentence
# splitter 58).
MARKDOWN_HEADING = re.compile(rb"^#{1,6}[ \t]+\S", re.MULTILINE)
TXT_MIN_HEADINGS = 2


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


def is_docling_suffix(suffix: str) -> bool:
    """Return True when the installed Docling reads files with this suffix."""
    return suffix.lower() in DOCLING_SUFFIXES


def uses_docling(suffix: str, data: bytes) -> bool:
    """Return True when Docling chunks this file: a type it reads, and a .txt with headings."""
    if not is_docling_suffix(suffix):
        return False
    return suffix.lower() != ".txt" or has_markdown_headings(data)


def has_markdown_headings(data: bytes) -> bool:
    """Return True when the text has at least TXT_MIN_HEADINGS Markdown heading lines."""
    return len(MARKDOWN_HEADING.findall(data)) >= TXT_MIN_HEADINGS


def build_docling_chunks(
    document_id: str, data: bytes, suffix: str, settings: Settings
) -> tuple[int, list[Chunk]]:
    """Convert a file with DoclingReader, chunk it with HybridChunker, and return (pages, chunks).

    The bytes are written to a private temporary folder that is deleted before chunking.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"original{suffix.lower()}"
        path.write_bytes(data)
        documents = _load_docling_documents(path)
    nodes = _parse_docling_nodes(documents, settings)
    chunks = _docling_chunks(document_id, nodes)
    return _docling_page_count(documents), chunks


def _load_docling_documents(path: Path) -> list[Document]:
    """Convert one file with Docling and export it as its JSON document model."""
    reader = DoclingReader(
        doc_converter=_docling_converter(), export_type=DoclingReader.ExportType.JSON
    )
    return reader.load_data(file_path=path)


@lru_cache(maxsize=1)
def _docling_converter() -> DocumentConverter:
    """Return a Docling converter with OCR off: it reads only a file's own text layer.

    Scanned pages and images give no text here, so indexing sends them to Document AI, the
    one OCR engine (2026-12-07, owner's decision; RapidOCR was removed).
    """
    options = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
        }
    )


def _parse_docling_nodes(documents: list[Document], settings: Settings) -> list[BaseNode]:
    """Split Docling documents into nodes, one per structure-aware chunk."""
    chunker = _hybrid_chunker(settings.docling_tokenizer, settings.docling_max_tokens)
    parser = DoclingNodeParser(chunker=chunker)
    return parser.get_nodes_from_documents(documents)


class MarkdownTableProvider(ChunkingSerializerProvider):
    """Chunk serializer that writes tables as Markdown, with a header row over every column.

    Docling's default writes each cell as "row, column = value", which loses which value
    belongs to which column when header cells are merged. A Markdown table keeps every value
    under its column heading.
    """

    def get_serializer(self, doc: DoclingDocument) -> BaseDocSerializer:
        """Return the chunking serializer with the Markdown table serializer."""
        return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())


@lru_cache(maxsize=4)
def _hybrid_chunker(tokenizer: str, max_tokens: int) -> HybridChunker:
    """Build the token-aware chunker once per tokenizer, since loading a tokenizer is slow.

    Tables are written as Markdown, and a table split across chunks repeats its header row.
    """
    return HybridChunker(
        tokenizer=tokenizer, max_tokens=max_tokens, serializer_provider=MarkdownTableProvider(),
        repeat_table_header=True,
    )


def _docling_chunks(document_id: str, nodes: list[BaseNode]) -> list[Chunk]:
    """Turn Docling nodes into chunks with stable IDs, numbered within each page."""
    chunks: list[Chunk] = []
    next_index: dict[int, int] = {}
    for node in nodes:
        text = node.get_content()
        if not normalize(text):
            continue
        page = _first_page(node.metadata)
        index = next_index.get(page, 0)
        headings = " > ".join(str(heading) for heading in node.metadata.get("headings") or [])
        chunk_id = chunk_id_for(document_id, page, index, text)
        chunks.append(Chunk(chunk_id, page, text, headings, position=len(chunks)))
        next_index[page] = index + 1
    return chunks


def _first_page(metadata: dict[str, Any]) -> int:
    """Return the lowest page number in a chunk's provenance, or 1 when none is recorded."""
    pages = [
        prov.get("page_no")
        for item in metadata.get("doc_items") or []
        for prov in item.get("prov") or []
    ]
    numbers = [page for page in pages if isinstance(page, int)]
    return min(numbers) if numbers else 1


def _docling_page_count(documents: list[Document]) -> int:
    """Return the page count recorded in the Docling JSON, counting one for a file without pages.

    Blank pages still count, so this reads the document's page table, not the chunks.
    """
    counts = [len(json.loads(document.text).get("pages") or {}) for document in documents]
    return max(sum(counts), 1)
