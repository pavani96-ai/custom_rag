"""Builders for fake arXiv API responses, shaped like the real Atom feed."""

from datetime import datetime

FEED_HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<feed xmlns="http://www.w3.org/2005/Atom" '
    'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" '
    'xmlns:arxiv="http://arxiv.org/schemas/atom">'
)


def entry(arxiv_id: str, version: int, updated: str, title: str = "A  Paper\n Title") -> str:
    """Return one Atom entry for a paper version, updated at an ISO time like 2026-12-01."""
    stamp = f"{updated}T12:00:00Z"
    return (
        f"<entry><id>http://arxiv.org/abs/{arxiv_id}v{version}</id>"
        f"<updated>{stamp}</updated><published>{stamp}</published>"
        f"<title>{title}</title><summary>Abstract.</summary>"
        '<arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>'
        "</entry>"
    )


def feed(*entries: str, total: int | None = None) -> bytes:
    """Return a feed page holding the entries; total defaults to the entry count."""
    count = len(entries) if total is None else total
    body = f"<opensearch:totalResults>{count}</opensearch:totalResults>" + "".join(entries)
    return (FEED_HEAD + body + "</feed>").encode()


def utc(day: str) -> datetime:
    """Return midnight UTC of an ISO date like 2026-12-01."""
    return datetime.fromisoformat(f"{day}T00:00:00+00:00")
