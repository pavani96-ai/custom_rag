"""Tests for accepted upload types and storage keys. Pure functions; no services."""

from uuid import UUID

import pytest

from app.config.settings import Settings, get_settings
from app.rag.storage.document_storage import (
    allowed_suffixes,
    file_suffix,
    original_key,
    validate_upload,
)

COLLECTION = UUID("11111111-1111-1111-1111-111111111111")


def settings_with(extensions: str, max_bytes: int = 1024) -> Settings:
    """Return settings with a chosen extension list and size limit."""
    base = get_settings()
    return base.model_copy(update={"allowed_extensions": extensions, "max_upload_bytes": max_bytes})


def test_default_extensions_include_common_document_types() -> None:
    """The default list covers the document types SimpleDirectoryReader reads."""
    suffixes = allowed_suffixes(get_settings())
    assert {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md"} <= suffixes


def test_allowed_extensions_are_normalized() -> None:
    """Spaces, case, and leading dots in the setting do not change what is accepted."""
    assert allowed_suffixes(settings_with(" PDF, .Txt ,")) == {".pdf", ".txt"}


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("report.PDF", ".pdf"),
        ("notes.docx", ".docx"),
        ("noext", ""),
        ("../../etc/passwd", ""),
        ("bad.ex/e", ""),
        ("name.averyveryverylongsuffix", ""),
    ],
)
def test_file_suffix_is_lowercase_and_safe(filename: str, expected: str) -> None:
    """Only short alphanumeric extensions become part of a storage key."""
    assert file_suffix(filename) == expected


def test_validate_accepts_an_allowed_type() -> None:
    """A text file within the size limit passes validation."""
    assert validate_upload("notes.txt", b"hello", settings_with("txt")) is None


def test_validate_rejects_a_type_outside_the_list() -> None:
    """A type that is not in ALLOWED_EXTENSIONS is refused with its extension named."""
    problem = validate_upload("setup.exe", b"MZ", settings_with("pdf,txt"))
    assert problem == "File type '.exe' is not accepted."


def test_validate_rejects_pdf_without_pdf_header() -> None:
    """A .pdf name with other content is refused."""
    problem = validate_upload("fake.pdf", b"not a pdf", settings_with("pdf"))
    assert problem == "File content does not match a .pdf file."


def test_validate_rejects_file_over_size_limit() -> None:
    """A file larger than MAX_UPLOAD_BYTES is refused."""
    problem = validate_upload("big.txt", b"x" * 11, settings_with("txt", max_bytes=10))
    assert problem is not None and "larger than" in problem


def test_original_key_keeps_the_extension() -> None:
    """The storage key ends with the file's extension so the stored type is clear."""
    assert original_key(COLLECTION, "a" * 64, ".docx") == (
        f"collections/{COLLECTION}/originals/{'a' * 64}.docx"
    )


def test_default_extensions_include_images() -> None:
    """PNG and JPEG uploads are accepted by default so Docling can OCR them."""
    assert {".png", ".jpg", ".jpeg"} <= allowed_suffixes(get_settings())


def test_validate_accepts_an_image_with_matching_bytes() -> None:
    """A PNG whose content starts with the PNG signature passes."""
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 16
    assert validate_upload("scan.png", png, settings_with("png,jpg")) is None


def test_validate_rejects_an_image_with_wrong_bytes() -> None:
    """A file named .png that is really text is refused before it is stored."""
    problem = validate_upload("scan.png", b"not an image", settings_with("png"))
    assert problem == "File content does not match a .png file."


def test_validate_accepts_a_jpeg_with_jpeg_bytes() -> None:
    """A .jpg file starting with the JPEG marker passes."""
    assert validate_upload("photo.jpg", b"\xff\xd8\xff\xe0rest", settings_with("jpg")) is None
