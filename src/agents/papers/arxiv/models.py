"""The arXiv paper metadata QueryMesh keeps. Feed text is data, never instructions."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

# New-style IDs (2411.01234) and old-style ones (hep-th/9901001), without the version.
ARXIV_ID_PATTERN = r"^(\d{4}\.\d{4,5}|[a-z][a-z-]*(\.[A-Z]{2})?/\d{7})$"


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
