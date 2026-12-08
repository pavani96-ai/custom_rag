"""Prompt rules added after the 2026-12-07 clean eval (off-topic, attribution, SQL, summaries)."""

from app.rag.prompts import prompts


def test_every_answering_prompt_refuses_off_topic_questions() -> None:
    """Owner: an off-topic question is never answered from general knowledge (O08)."""
    for text in (
        prompts.SYSTEM_INSTRUCTION, prompts.STREAM_INSTRUCTION, prompts.SUMMARY_INSTRUCTIONS,
        prompts.SYNTHESIS_PROMPT,
    ):
        assert prompts.OFF_TOPIC_RULE in text
    assert prompts.OFF_TOPIC_REPLY in prompts.OFF_TOPIC_RULE


def test_summary_route_needs_a_document_in_the_collection() -> None:
    """A general-knowledge question that names no document is not a summary (O08)."""
    criteria = prompts.ROUTE_CRITERIA["summary"]
    assert "in this collection" in criteria
    assert "general-knowledge question that names no document" in criteria


def test_answers_keep_each_statement_with_its_person() -> None:
    """N014, N025, N027 moved an action or belief to another character."""
    assert prompts.ATTRIBUTION_RULE in prompts.SYSTEM_INSTRUCTION
    assert prompts.ATTRIBUTION_RULE in prompts.STREAM_INSTRUCTION


def test_sql_adds_no_unasked_conditions_and_keeps_rows_with_missing_values() -> None:
    """M06 added a period_end self-join; M05 dropped the top row because revenue was NULL."""
    assert "Add no join, filter, or condition the question does not ask for" in prompts.SQL_PROMPT
    assert "Do not drop rows because a column the question does not filter on is NULL" in (
        prompts.SQL_PROMPT
    )


def test_sql_sorts_missing_values_last() -> None:
    """F07: ORDER BY buybacks DESC put a NULL row first, so the answer was RGA with None."""
    assert "add NULLS LAST so a row whose sorted value is missing never comes first" in (
        prompts.SQL_PROMPT
    )


def test_sql_prompt_still_formats() -> None:
    """The new rules add no format fields."""
    text = prompts.SQL_PROMPT.format(params="", tables="t(a)", question="How many?")
    assert "How many?" in text


def test_summaries_credit_results_and_read_the_right_table_cell() -> None:
    """SUM10 credited GraphRAG alone; SUM12 read the wrong table cell."""
    assert "Credit each result to the exact method, group, or filer" in (
        prompts.SUMMARY_INSTRUCTIONS
    )
    assert "row and column that match it" in prompts.SUMMARY_INSTRUCTIONS


def test_sql_compares_with_one_record_through_a_scalar_subquery() -> None:
    """M06 still matched other companies to Apple's period_end after the no-unasked-join rule."""
    assert "scalar subquery on that record alone" in prompts.SQL_PROMPT


def test_summary_focus_asks_whether_the_question_is_about_the_document() -> None:
    """O04 (another book's plot) got the cached summary of the only document."""
    text = prompts.SUMMARY_FOCUS_PROMPT.format(filename="red_house.txt", question="Q?")
    assert "about_document" in text and "red_house.txt" in text


def test_answers_give_the_part_the_passages_support() -> None:
    """H01, N001, N012, N015 refused a two-part question when one part was in the passages."""
    assert prompts.PARTIAL_ANSWER_RULE in prompts.SYSTEM_INSTRUCTION
    assert prompts.PARTIAL_ANSWER_RULE in prompts.STREAM_INSTRUCTION
    assert "never merge separate scenes" in prompts.ATTRIBUTION_RULE


def test_answers_cover_each_named_part_and_name_no_unnamed_speaker() -> None:
    """N003 left out a named person; N013 gave an unattributed line to Audrey (2026-12-08)."""
    for text in (prompts.SYSTEM_INSTRUCTION, prompts.STREAM_INSTRUCTION):
        assert prompts.PER_PART_RULE in text
    assert "do not name a speaker" in prompts.ATTRIBUTION_RULE
    assert "keep the order the passages give" in prompts.ATTRIBUTION_RULE
