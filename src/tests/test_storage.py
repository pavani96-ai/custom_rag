"""Tests for the storage adapters. Uses a temporary folder; no cloud calls."""

from pathlib import Path

import pytest

from app.exception_handling.exceptions import StorageError
from app.rag.storage.document_storage import LocalStorage


def test_local_storage_writes_bytes_under_key(tmp_path: Path) -> None:
    """A saved original lands at root/key with the same bytes."""
    LocalStorage(tmp_path).save("collections/c1/originals/abc.pdf", b"%PDF-1.4")
    assert (tmp_path / "collections/c1/originals/abc.pdf").read_bytes() == b"%PDF-1.4"


@pytest.mark.parametrize("key", ["../escape.pdf", "/abs.pdf", "a/../../b.pdf", ""])
def test_local_storage_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    """Keys that leave the root folder are refused before any write."""
    with pytest.raises(StorageError):
        LocalStorage(tmp_path).save(key, b"x")
