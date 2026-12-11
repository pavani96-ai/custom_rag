"""Fixed replies for a blocked question or a blocked answer, and how an answer ended."""

from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE, OFF_TOPIC_REPLY, SMALL_TALK_REPLIES

QUESTION_REFUSAL = (
    "I can't follow that request. Ask a question about the contents of your documents or data."
)
ANSWER_REFUSAL = "I can't share that. Ask a question about the contents of your documents."

# How an answer ended, for the outcome counter and the Langfuse trace score. Any other text is
# "answered". Fixed replies are matched whole, so an answer that quotes one is still answered.
FIXED_REPLY_OUTCOMES = {
    QUESTION_REFUSAL: "blocked_question",
    ANSWER_REFUSAL: "blocked_answer",
    OFF_TOPIC_REPLY: "off_topic",
    INSUFFICIENT_EVIDENCE: "insufficient_evidence",
    **{reply: "small_talk" for reply in SMALL_TALK_REPLIES.values()},
}


def answer_outcome(answer: str) -> str:
    """Return how an answer ended: one of FIXED_REPLY_OUTCOMES' values, or "answered".

    A no-evidence reply may carry the collection's file names after it, so it matches by prefix.
    """
    text = answer.strip()
    if text.startswith(INSUFFICIENT_EVIDENCE):
        return "insufficient_evidence"
    return FIXED_REPLY_OUTCOMES.get(text, "answered")
