"""Pure ingest steps: read document pages, split them into chunks, and derive stable chunk IDs."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from llama_index.core import Document, SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader

from app.config.settings import Settings

# File types that Docling converts with layout and tables. Other types use SimpleDirectoryReader.
DOCLING_SUFFIXES = frozenset(
    {
        ".pdf",
        ".docx",
        ".pptx",
        ".xlsx",
        ".xls",
        ".html",
        ".md",
        ".csv",
        ".png",
        ".jpg",
        ".jpeg",
    }
)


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
    text_hash = hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()
    locator = f"{document_id}|page:{page}|chunk:{index}|{text_hash}"
    return str(uuid5(NAMESPACE_URL, locator))


def build_chunks(document_id: str, pages: list[str], settings: Settings) -> list[Chunk]:
    """Split every page into chunks, numbering pages from 1."""
    documents = _page_documents(document_id, pages)
    if not documents:
        return []
    nodes = _split_documents(documents, settings)
    return _to_chunks(document_id, nodes)


def _page_documents(document_id: str, pages: list[str]) -> list[Document]:
    """Wrap each non-empty page as a LlamaIndex document that keeps its page number."""
    return [
        Document(
            id_=f"{document_id}:{page_number}",
            text=cleaned,
            metadata={"page": page_number},
            excluded_embed_metadata_keys=["page"],
        )
        for page_number, page_text in enumerate(pages, start=1)
        if (cleaned := normalize(page_text))
    ]


def _split_documents(documents: list[Document], settings: Settings) -> list[BaseNode]:
    """Split page documents by character budget, using raw text for the chunk size."""
    splitter = SentenceSplitter(
        chunk_size=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        tokenizer=list,
        include_prev_next_rel=False,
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
    """Return True when Docling should convert files with this suffix."""
    return suffix.lower() in DOCLING_SUFFIXES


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
    """Return a Docling converter with RapidOCR on for PDFs and images, so scans are read."""
    options = PdfPipelineOptions(do_ocr=True, ocr_options=RapidOcrOptions())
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


@lru_cache(maxsize=4)
def _hybrid_chunker(tokenizer: str, max_tokens: int) -> HybridChunker:
    """Build the token-aware chunker once per tokenizer, since loading a tokenizer is slow."""
    return HybridChunker(tokenizer=tokenizer, max_tokens=max_tokens)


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
        headings = _heading_path(node.metadata)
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


def _heading_path(metadata: dict[str, Any]) -> str:
    """Join a chunk's heading path, outermost first, as ' > ' separated text."""
    return " > ".join(str(heading) for heading in metadata.get("headings") or [])


def _docling_page_count(documents: list[Document]) -> int:
    """Return the page count recorded in the Docling JSON, counting one for a file without pages.

    Blank pages still count, so this reads the document's page table, not the chunks.
    """
    counts = [len(json.loads(document.text).get("pages") or {}) for document in documents]
    return max(sum(counts), 1)
