"""Shared patterns: regular expressions, compiled once, and file signatures."""

import re

# A safe file extension: a dot and 1 to 10 lowercase letters or digits, such as '.docx'.
FILE_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9]{1,10}$")

# Leading bytes that every file of this type starts with. Checked before storing.
FILE_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".pdf": (b"%PDF",), ".png": (b"\x89PNG\r\n\x1a\n",), ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
}

# File types the layout ingestor reads (PDF, Office, and web pages); every other text type goes to
# the plain reader, and images and scans go to Document AI.
LAYOUT_SUFFIXES = frozenset({".pdf", ".docx", ".pptx", ".html"})

# The file suffix of a web link's download, from its Content-Type, when its address has none.
LINK_CONTENT_TYPES: dict[str, str] = {
    "application/pdf": ".pdf", "text/html": ".html", "text/plain": ".txt",
    "text/markdown": ".md",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
}

# Collection roles that may change documents and settings.
WRITE_ROLES = frozenset({"owner", "editor"})
# The Authorization header scheme for Google ID tokens.
BEARER_PREFIX = "Bearer "

# A whole message that is only small talk, after trimming and lowercasing: a greeting, thanks,
# or goodbye, with optional "there"/"everyone" and trailing punctuation. A message with anything
# more ("hi, what is RAG?") is a question and goes to the router.
_TAIL = r"[\s!.,?:)]*"
SMALL_TALK_PATTERNS: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(
        r"^(?:(?:hi|hello|hey|hiya|howdy|greetings|yo|namaste|good (?:morning|afternoon|evening))"
        r"(?: there| all| everyone| team)?" + _TAIL + r")+"
        r"(?:how are you(?: doing)?|how's it going|how are things)?" + _TAIL + r"$"
    ),
    "thanks": re.compile(
        r"^(?:ok(?:ay)?[\s,]+)?(?:thanks|thank you|thx|ty|cheers|much appreciated)"
        r"(?: so much| a lot| very much)?" + _TAIL + r"$"
    ),
    "goodbye": re.compile(r"^(?:bye|goodbye|bye bye|see you|see ya|good night)" + _TAIL + r"$"),
}
