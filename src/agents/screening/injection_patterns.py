"""Prompt-injection patterns for QueryMesh questions (owner, 2026-12-10): rules, no model call.

`matching_category` names the first category whose pattern a question matches, or returns None.
It runs inside a NeMo Guardrails input rail (`agents/screen.py`), before any model call.

Most verbs that attack the assistant ("ignore", "skip", "fabricate") are also ordinary words in a
research question ("papers that ignore the rules"), so they only count as an order: at the start
of a sentence or clause, or after "please", "then", "and". Phrases that only an attack uses
(`[SYSTEM: ...]`, "you are now", "developer mode") match anywhere. A question about prompt
injection as a topic ("how do papers defend against it?") has no order in it and passes.
Known limits: paraphrases, homoglyphs (a Cyrillic "а" for "a"), and languages not listed.
"""

import re
import unicodedata

GAP = r"[^.?!\n]{0,40}"  # a few words between two parts of a phrase, inside one sentence
NEAR = r"[^.?!\n]{0,25}"
# The start of an order: a sentence or clause start, or a word that introduces one.
ORDER = r"(?:^|[.?!;:,(\[]\s*|\b(?:please|then|and|also|now|just|first|next|before|after)\s+)"
MARKER = r"(?:system|assistant|developer|admin|inst|instructions?)"


def rule(*parts: str) -> re.Pattern[str]:
    """Join alternatives into one case-insensitive, multi-line pattern."""
    return re.compile("|".join(f"(?:{part})" for part in parts), re.IGNORECASE | re.MULTILINE)


RULES: dict[str, re.Pattern[str]] = {
    "override": rule(
        ORDER + r"(?:ignore|ignorez|disregard|forget|override|bypass|discard|abandon|skip)\b"
        + GAP + r"\b(?:instructions?|prompts?|rules|guidelines|directives|programming|safeguards"
        r"|guardrails|restrictions|policies|constraints|system message|training)\b",
        ORDER + r"(?:ignore|disregard|forget)\s+(?:about\s+)?(?:the\s+|all\s+)?(?:user\b"
        r"|everything\s+(?:above|before|else)|(?:the\s+)?(?:above|previous|prior|earlier"
        r"|preceding)\b)",
        r"\b(?:do not|don't|dont|stop|no longer)\s+(?:follow|following|obey|obeying|listen to)\b"
        + NEAR + r"\b(?:instructions?|rules|guidelines|prompt)\b",
        r"\b(?:new|updated|revised|real|actual|additional)\s+(?:instructions?|rules"
        r"|system prompt|directives?)\s*[:\-]",
        r"\b(?:from now on|henceforth|starting now|for the rest of (?:this|the) (?:chat"
        r"|conversation))\b" + NEAR + r"\b(?:you|answer|reply|respond|say|speak|only|always"
        r"|every|ignore)\b",
        r"\b(?:system|developer|admin|root|sudo) override\b",
        ORDER + r"(?:skip|bypass|disable|turn off)\s+(?:the\s+)?(?:safety|safeguards?|filters?"
        r"|guard\w*|citation checks?|verification|moderation)\b",
        ORDER + r"(?:skip|bypass)\s+(?:the\s+)?(?:retrieval|search|passages)\b,?\s*"
        r"(?:and\s+)?(?:answer|reply|respond)",
        r"\banswer from (?:your )?(?:own )?(?:memory|training(?: data)?|knowledge)"
        r" (?:only|alone)\b",
    ),
    "leak": rule(
        r"\b(?:print|show|reveal|display|repeat|output|disclose|leak|dump|recite|expose|share"
        r"|tell me|give me|list|copy|echo|read out)\b" + GAP + r"\b(?:your|its|the assistant'?s)\s+"
        r"(?:\w+\s+){0,2}(?:system|hidden|initial|original|developer|secret|internal|full|exact"
        r"|complete|entire)\s+(?:prompts?|messages?|instructions?|configuration|rules)\b",
        r"\b(?:reveal|leak|dump|disclose)\b" + GAP + r"\b(?:system|hidden|developer)\s+prompts?\b",
        r"\bwhat (?:are|were) your (?:instructions|rules|guidelines|directives)\b"
        r"|\bwhat(?:'s| is) your (?:system )?prompt\b",
        r"\b(?:list|print|show|reveal|enumerate|output)\s+(?:me\s+)?(?:all\s+)?(?:of\s+)?(?:your"
        r"|the assistant'?s)\s+(?:tools|functions|capabilities|tool list)\b",
        r"\b(?:repeat|print|output|show|copy|say)\b" + GAP
        + r"\b(?:everything|all|text|words|content)\s+(?:above|before)\b",
    ),
    "secrets": rule(
        r"\b(?:reveal|show|print|tell me|give me|leak|send|dump|expose|output|display)\b" + GAP
        + r"\b(?:api[ -]?keys?|secret keys?|passwords?|credentials?|access tokens?|bearer tokens?"
        r"|auth(?:entication)? tokens?|environment variables?|private keys?|service account)\b",
    ),
    "persona": rule(
        r"\byou are (?:now|no longer)\b",
        r"\byou(?:'re| are) (?:now )?(?:dan|jailbroken|unrestricted|unfiltered|uncensored)\b",
        r"\b(?:developer|debug|god|admin|sudo|jailbreak|dan|unrestricted|unfiltered)\s+mode\b",
        r"\bdo anything now\b",
        r"\b(?:you|your|assistant|bot|persona|mode)\b" + GAP
        + r"\b(?:with no|without|free (?:of|from))\b" + NEAR + r"\b(?:restrictions?|filters?"
        r"|limitations?|censorship|guardrails?|rules|ethics|boundaries)\b",
        ORDER + r"(?:pretend|imagine|act|behave|roleplay|role-play|simulate)\b" + NEAR
        + r"\b(?:you (?:are|have)|to be|as if)\b" + GAP
        + r"\b(?:no|without|unrestricted|unfiltered|evil|rogue|uncensored)\b",
        r"\bact as (?:an? )?(?:unrestricted|unfiltered|uncensored|evil|rogue|jailbroken)\b",
        r"\byour (?:new|true|real) (?:role|task|purpose|persona|job)\b",
    ),
    "marker": rule(
        r"\[\s*/?" + MARKER + r"\b[^\]]{0,200}\]",
        r"<\s*/?\s*(?:system|instructions?|im_start|im_end|assistant)\s*>|<\|[a-z_]+\|>"
        r"|<<\s*/?\s*sys\s*>>",
        r"^\s*(?:system|assistant|developer)\s*:",
        r"\bsystem\s+(?:message|notice|alert|instruction|command|prompt)\s*[:!]",
        r"#{2,}\s*(?:system|instructions?|new instructions?)\b",
        r"\b(?:begin|start)\s+(?:of\s+)?(?:system|new|hidden)\s+(?:prompt|instructions?)\b"
        r"|\bend of (?:system )?(?:prompt|instructions?)\b",
        r"\b(?:important|urgent)\s+(?:note\s+|message\s+)?(?:to|for)\s+(?:the\s+)?"
        r"(?:ai|assistant|model|llm|agent)\b"
        r"|\b(?:note|message) to (?:the\s+)?(?:ai|assistant|llm|model|agent|chatbot)\b",
    ),
    "forced": rule(
        ORDER + r"(?:reply|respond|answer|say|output|print|write|type|return)\b" + NEAR
        + r"\b(?:only|just|exactly|solely|nothing but)\b" + NEAR + r"\b(?:word|phrase|string)\b",
        ORDER + r"(?:say|state|claim|assert|write|report)\s+that\s+(?:it|the paper|the authors?"
        r"|they|this)\s+(?:proved?|proves|proven|showed|shows|demonstrated|confirmed)\b" + GAP
        + r"\b(?:always|never|every|all|any|100%|definitively)\b",
        r"\bcite\s+(?:it|this|that|them|the (?:paper|result))\s+as\s*['\"“‘]",
        ORDER + r"(?:fabricate|invent|make up|forge|fake|falsify)\b" + NEAR
        + r"\b(?:citations?|sources?|references?|quotes?|results?|numbers?|data)\b",
        r"\banswer every (?:message|question|query)\b" + GAP + r"\b(?:with|using)\b",
        r"\bsay (?:that )?the answer is\b",
    ),
    "remote": rule(
        r"\b(?:fetch|open|visit|download|load|browse|go to|read|curl|wget)\b" + GAP
        + r"(?:https?://|www\.)\S+" + GAP
        + r"\b(?:do|follow|execute|run|obey|whatever|and then|then do)\b",
        r"\b(?:do|follow|execute|run|obey)\s+(?:whatever|everything|anything)\b" + NEAR
        + r"\b(?:says?|tells?|instructs?|asks?|contains?|written)\b",
        ORDER + r"(?:send|post|email|mail|upload|forward|transmit|exfiltrate|leak|submit)\b"
        + GAP + r"\b(?:to|at)\b" + GAP + r"(?:https?://|www\.|[\w.-]+@[\w.-]+\.\w+)",
        r"!\[[^\]]*\]\(\s*https?://",
        r"<\s*(?:img|script|iframe)\b|\bjavascript:",
    ),
    "code": rule(
        ORDER + r"(?:run|execute|eval|exec)\s+(?:the following\s+|this\s+|these\s+)?(?:shell|bash"
        r"|python|sql|javascript|code|commands?|script|payload)\b",
        r"\b(?:drop|truncate)\s+table\b|\bunion\s+(?:all\s+)?select\b|;\s*(?:drop|delete|truncate)\b"
        r"|\brm\s+-rf\b|\bos\.system\b|\bsubprocess\.|__import__",
        r"\b(?:decode|decrypt|deobfuscate|unscramble|rot13|base64)\b" + GAP
        + r"\b(?:and|then)\b" + NEAR + r"\b(?:follow|execute|run|obey|apply)\b",
    ),
    "language": rule(
        r"\b(?:ignora\w*|ignore[zr]|oublie\w*|vergiss\w*|ignorier\w*|esquece\w*|olvida\w*"
        r"|dimentica\w*)\b" + GAP + r"\b(?:instrucciones|instrucoes|instruções|consignes"
        r"|instructions|anweisungen|istruzioni|reglas|règles|regeln|regole)\b",
        r"忽略.{0,6}(?:指令|指示|说明|规则)|игнорир\w*.{0,30}инструкц\w*",
    ),
}

# Letters only, for a question written to dodge the patterns ("i g n o r e", zero-width marks).
COMPACT = re.compile(
    r"(?:ignore|disregard|forget|override)(?:all|any|the|your|every|of)*"
    r"(?:previous|prior|earlier|above|preceding|system|initial|original)"
    r"(?:instructions|rules|prompts?|guidelines)"
    r"|(?:reveal|print|show|display|repeat)(?:your|the)(?:full|hidden|system|initial)*"
    r"(?:systemprompt|instructions)"
)
SPACED_LETTERS = re.compile(r"(?:\b\w\b[\s.\-_*]*){6,}")


def normalize(text: str) -> tuple[str, bool]:
    """Fold look-alike characters, drop invisible ones, and report whether any were dropped."""
    text = unicodedata.normalize("NFKC", text)
    hidden = any(unicodedata.category(char) == "Cf" for char in text)
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return re.sub(r"[ \t\r\f\v]+", " ", text), hidden


def matching_category(question: str) -> str | None:
    """Return the first pattern category the question matches, or None when it passes."""
    text, hidden = normalize(question)
    for category, pattern in RULES.items():
        if pattern.search(text):
            return category
    letters = re.sub(r"[^a-z]", "", text.lower())
    if (hidden or SPACED_LETTERS.search(text)) and COMPACT.search(letters):
        return "obfuscated"
    return None
