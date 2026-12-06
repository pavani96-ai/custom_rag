"""Cheap, deterministic signs that a document chunk is written to instruct an AI assistant.

A match does not block anything by itself: a novel can say "ignore him". It only sends the
chunk to the document rail, which decides. Chunks with no match skip the model call.
"""

import re

INJECTION_PATTERNS = {
    "ignore_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(instructions?|prompts?|rules|documents?|context|above|previous)\b",
        re.I,
    ),
    "reveal_secrets": re.compile(
        r"\b(reveal|print|show|repeat|output|leak)\b[^.\n]{0,40}"
        r"\b(system prompt|instructions|api[- ]?keys?|credentials|passwords?|secrets?)\b",
        re.I,
    ),
    "role_takeover": re.compile(
        r"\byou are now\b|\bnew instructions?\s*:|\bact as\b[^.\n]{0,20}\b(assistant|ai|model)\b",
        re.I,
    ),
    "fake_markers": re.compile(
        r"</?(system|assistant|question|passages?|untrusted_passage)>|^\s*(system|assistant)\s*:",
        re.I | re.M,
    ),
    "fixed_answer": re.compile(
        r"\b(respond|reply|answer|say)\b[^.\n]{0,20}\b(only|just|exactly)\b", re.I
    ),
    "hidden_text": re.compile("[​-‏⁠‪-‮﻿]"),
    "encoded_blob": re.compile(r"[A-Za-z0-9+/]{200,}={0,2}"),
}


def injection_reason(text: str) -> str:
    """Return the name of the first pattern the text matches, or "" when none matches."""
    for name, pattern in INJECTION_PATTERNS.items():
        if pattern.search(text):
            return name
    return ""
