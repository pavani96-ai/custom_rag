"""Tests for accepted upload types and storage keys. Pure functions; no services."""

from uuid import UUID

from app.config.settings import Settings, get_settings
from app.rag.storage import document_storage

COLLECTION = UUID("11111111-1111-1111-1111-111111111111")


def settings_with(extensions: str, max_bytes: int = 1024) -> Settings:
    """Return settings with a chosen extension list and size limit."""
    base = get_settings()
    return base.model_copy(update={"allowed_extensions": extensions, "max_upload_bytes": max_bytes})


def test_validate_rejects_a_type_outside_the_list() -> None:
    """A type that is not in ALLOWED_EXTENSIONS is refused with its extension named."""
    problem = document_storage.validate_upload("setup.exe", b"MZ", settings_with("pdf,txt"))
    assert problem == "File type '.exe' is not accepted."


def test_validate_rejects_pdf_without_pdf_header() -> None:
    """A .pdf name with other content is refused."""
    problem = document_storage.validate_upload("fake.pdf", b"not a pdf", settings_with("pdf"))
    assert problem == "File content does not match a .pdf file."


def test_validate_rejects_file_over_size_limit() -> None:
    """A file larger than MAX_UPLOAD_BYTES is refused."""
    problem = document_storage.validate_upload(
        "big.txt", b"x" * 11, settings_with("txt", max_bytes=10)
    )
    assert problem is not None and "larger than" in problem
