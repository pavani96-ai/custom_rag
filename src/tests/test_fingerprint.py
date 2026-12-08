"""Fingerprints must keep the exact bytes of the old hashes, or every stored key goes stale."""

import hashlib

from app.rag.ingestion.graph_build import GRAPH_VERSION, graph_identity
from app.rag.services.summary_pipeline import SUMMARY_VERSION, summary_identity
from app.utils.fingerprint import fingerprint, fingerprint_parts


def test_fingerprint_hashes_bytes_and_utf8_text_alike() -> None:
    """Text is hashed as its UTF-8 bytes, so a stored original and its text agree."""
    assert fingerprint(b"caf\xc3\xa9") == hashlib.sha256("café".encode()).hexdigest()
    assert fingerprint("café") == fingerprint("café".encode())


def test_parts_are_separated_so_shifted_boundaries_differ() -> None:
    """("ab", "c") and ("a", "bc") get different fingerprints."""
    assert fingerprint_parts(["ab", "c"]) != fingerprint_parts(["a", "bc"])


def test_graph_identity_is_unchanged() -> None:
    """The graph identity equals the hash it had before the helper, so graphs are not rebuilt."""
    chunks = [("c1", "first text"), ("c2", "second")]
    old = hashlib.sha256(f"m\n{GRAPH_VERSION}\n10\n".encode())
    for chunk_id, text in chunks:
        old.update(f"{chunk_id}\n{hashlib.sha256(text.encode()).hexdigest()}\n".encode())
    assert graph_identity(chunks, "m", 10) == old.hexdigest()


def test_summary_identity_is_unchanged() -> None:
    """The summary identity equals the old NUL-separated hash, so stored summaries still match."""
    old = hashlib.sha256()
    for part in (SUMMARY_VERSION, "model", "a", "b"):
        old.update(part.encode())
        old.update(b"\0")
    assert summary_identity(["a", "b"], "model") == old.hexdigest()
