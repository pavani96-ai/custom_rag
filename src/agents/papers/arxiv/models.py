"""The arXiv paper metadata QueryMesh keeps. Feed text is data, never instructions."""

from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from agents.llm.prompts import ARXIV_ID_PATTERN, VERSION_SUFFIX


def split_ref(ref: str) -> tuple[str, int | None]:
    """Split an ID with an optional version suffix into (arxiv_id, version or None)."""
    match = VERSION_SUFFIX.search(ref)
    if match is None:
        return ref, None
    return ref[: match.start()], int(match[1])


class ArxivPaper(BaseModel):
    """One version of one paper, as the arXiv API lists it."""

    model_config = ConfigDict(frozen=True)

    arxiv_id: str = Field(pattern=ARXIV_ID_PATTERN)
    version: int = Field(ge=1)
    title: str
    published: datetime
    updated: datetime
    primary_category: str

    @property
    def versioned_id(self) -> str:
        """Return the ID with its version, e.g. 2411.01234v2."""
        return f"{self.arxiv_id}v{self.version}"

    @property
    def filename(self) -> str:
        """Return the file name the RAG stores, e.g. arxiv_2411.01234v2.pdf."""
        return f"arxiv_{self.versioned_id.replace('/', '_')}.pdf"


@dataclass(frozen=True)
class FeedPage:
    """One page of results: the parsed papers, the raw entry count, and the query's total."""

    papers: list[ArxivPaper]
    entries: int
    skipped: int
    total_results: int
