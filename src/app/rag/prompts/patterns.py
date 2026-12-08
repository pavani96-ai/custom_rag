"""Shared patterns: regular expressions, compiled once, and file signatures."""

import re

# A safe file extension: a dot and 1 to 10 lowercase letters or digits, such as '.docx'.
FILE_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9]{1,10}$")

# Leading bytes that every file of this type starts with. Checked before storing.
FILE_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF",), ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
}

# Collection roles that may change documents and settings.
WRITE_ROLES = frozenset({"owner", "editor"})
# The Authorization header scheme for Google ID tokens.
BEARER_PREFIX = "Bearer "
