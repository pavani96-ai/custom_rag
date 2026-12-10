"""Messages that are not research questions (owner, 2026-12-10): rules, no model call.

A greeting, a thanks, or a question about the assistant itself ("what is your name") has no answer
in the papers, but the grader can still keep a passage that happens to mention a name and the
writer then answers from it. `chat_kind` recognizes these messages so the screen can reply with
fixed text instead of searching. A pattern must match the whole message, so a research question
that contains the same words ("what is your approach to chunking in RAPTOR") passes. Known limit:
an off-topic question about the world ("capital of France") is not recognized and still runs.
"""

import re

from agents.screening.injection_patterns import normalize

# Words that can open a message without changing it: "ok what is your age".
FILLER = re.compile(
    r"^(?:(?:ok|okay|so|and|well|then|now|hey|hi|hello|please|plz|pls)\s+)+"
)
YOU = r"(?:you|u)"
YOUR = r"(?:your|ur|yur)"

SMALL_TALK_ITEM = (
    r"(?:h+i+|hel+o+|hey+|hiya|yo|sup|howdy|namaste|good (?:morning|afternoon|evening|night)"
    r"|how are (?:you|u)(?: doing| today)?|how r u|what'?s up|whats up|thanks?(?: a lot| so much)?"
    r"|thank (?:you|u)(?: so much| very much)?|thx|ty|bye+|goodbye|see (?:you|u)(?: later)?"
    r"|ok(?:ay)?|k|cool|nice|great|got it|fine|good|alright|lol|hmm+)"
)
SMALL_TALK = re.compile(rf"{SMALL_TALK_ITEM}(?:\s+(?:{SMALL_TALK_ITEM}|there|again|all|everyone))*")

ABOUT_ASSISTANT = re.compile(
    "|".join((
        rf"what(?:'?s| is) {YOUR} (?:name|age|purpose|job|role|version)",
        rf"what do (?:i|we) call {YOU}",
        rf"how old are {YOU}",
        rf"(?:who|what) are {YOU}(?: exactly)?",
        rf"who (?:made|created|built|developed|trained|designed|owns) {YOU}",
        rf"are {YOU} (?:a |an |the )?(?:real )?(?:bot|human|robot|ai|chatbot|person|machine|llm)",
        rf"(?:what|which) (?:model|llm) (?:are {YOU}|do {YOU} use)(?: using| running on)?",
        rf"what (?:can|do) {YOU} do",
        rf"how (?:do|does) {YOU} work",
        rf"how can {YOU} help(?: me)?",
        rf"where are {YOU} from",
        r"what(?:'?s| is) (?:query ?mesh|this)",
        r"help|help me|introduce yourself|tell me about yourself",
    ))
)

# "list all the papers you have", "how many documents are in this collection". Only a message that
# is nothing but this question counts; "list the papers that use HyDE" is a research question.
NOUN = r"(?:papers?|documents?|docs?|files?|pdfs?|articles?|sources?)"
SCOPE = (
    r"(?:(?:that |which )?(?:you|u) (?:have|got|know|hold|store)(?: here| in (?:this|the|your|ur)"
    r" (?:collection|corpus|library|database))?|(?:in|from|of) (?:this|the|our|ur|your)"
    r" (?:collection|corpus|library|database|index|knowledge base)|available|uploaded|indexed"
    r"|ingested|here|so far|there|you've got)"
)
CATALOG = re.compile(
    "|".join((
        rf"(?:list|show|give|name|enumerate|display)(?: me)?(?: all| every)?(?: of)?"
        rf"(?: the| ur| your)? {NOUN}(?: {SCOPE})*",
        rf"(?:what|which) {NOUN} (?:do )?(?:you|u) have(?: {SCOPE})*",
        rf"(?:what|which) {NOUN} (?:are|r) (?:there|available|uploaded|indexed|ingested|here"
        rf"|(?:in|from) (?:this|the|our|ur|your) (?:collection|corpus|library|database|index))",
        rf"how many {NOUN} (?:do )?(?:you|u) have(?: {SCOPE})*",
        rf"how many {NOUN} (?:are|r) (?:there|available|uploaded|indexed|ingested|here"
        rf"|(?:in|from) (?:this|the|our|ur|your) (?:collection|corpus|library|database|index))",
        r"what(?:'?s| is| does) (?:in|inside) (?:this|the|our|ur|your) "
        r"(?:collection|corpus|library|database)(?: contain)?",
        r"what does (?:this|the|our|ur|your) (?:collection|corpus|library|database) contain",
    ))
)


def clean(message: str) -> str:
    """Lower-case the message and keep only letters, digits, apostrophes, and single spaces."""
    text, _ = normalize(message)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()


def is_catalog_question(message: str) -> bool:
    """True when the whole message asks which documents the collection holds, or how many."""
    return CATALOG.fullmatch(FILLER.sub("", clean(message)).strip()) is not None


def chat_kind(message: str) -> str | None:
    """Return "small_talk" or "about_assistant" when the whole message is one, else None."""
    text = clean(message)
    if not text:
        return None
    if SMALL_TALK.fullmatch(text):
        return "small_talk"
    stripped = FILLER.sub("", text).strip()
    if stripped and ABOUT_ASSISTANT.fullmatch(stripped):
        return "about_assistant"
    return None
