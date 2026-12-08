"""Tests for eval v4 logic: judge backend, quote matching, filters, scoring. No services."""

import threading
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.utils import eval_answers

NOVEL = (
    "Antony Gillingham walked up to the Red House on a hot afternoon. "
    + "x " * 1500
    + "Mark Ablett had a brother called Robert, who came back from Australia."
)


def test_judge_uses_vertex_when_flag_is_set_even_with_a_key() -> None:
    """GEMINI_VERTEX wins over an API key, so judge calls never go to AI Studio."""
    settings = Settings(gemini_api_key="k", gemini_vertex=True)
    assert eval_answers.judge_backend(settings) == "vertex"


def test_judge_uses_vertex_without_a_key() -> None:
    """With no key the judge goes to Vertex."""
    assert eval_answers.judge_backend(Settings(gemini_api_key="", gemini_vertex=False)) == "vertex"


def test_judge_uses_key_only_when_vertex_is_off() -> None:
    """The API key is used only when it is set and GEMINI_VERTEX is false."""
    assert (
        eval_answers.judge_backend(Settings(gemini_api_key="k", gemini_vertex=False)) == "api_key"
    )


def test_judge_ai_studio_moves_only_the_judge_off_vertex() -> None:
    """JUDGE_AI_STUDIO sends the judge to AI Studio; the app's settings stay on Vertex."""
    settings = Settings(gemini_api_key="k", gemini_vertex=True, judge_ai_studio=True)
    assert eval_answers.judge_backend(eval_answers.judge_settings(settings)) == "api_key"
    assert eval_answers.judge_backend(settings) == "vertex"


def test_judge_follows_the_app_when_ai_studio_is_off() -> None:
    """Without JUDGE_AI_STUDIO the judge uses the app's settings (Vertex here)."""
    settings = Settings(gemini_api_key="k", gemini_vertex=True)
    assert eval_answers.judge_backend(eval_answers.judge_settings(settings)) == "vertex"


def test_judge_ai_studio_without_a_key_is_refused() -> None:
    """JUDGE_AI_STUDIO with no GEMINI_API_KEY stops the run instead of silently using Vertex."""
    with pytest.raises(ValueError):
        eval_answers.judge_settings(Settings(gemini_api_key="", judge_ai_studio=True))


def test_quote_is_found_despite_spacing_case_and_curly_quotes() -> None:
    """A quote matches across line breaks, case, and typographic quotes."""
    source = "He said, “I’m going\nto the  Red House.”"
    assert eval_answers.locate_quote(source, "i'm going to the red house") is not None


def test_missing_quote_has_no_offset() -> None:
    """A quote that is not in the source returns None."""
    assert eval_answers.locate_quote(NOVEL, "Robert came back from Canada") is None


def test_hops_must_be_far_apart() -> None:
    """Two contexts next to each other do not make a multi-hop item."""
    first = eval_answers.locate_quote(NOVEL, "Antony Gillingham walked up")
    second = eval_answers.locate_quote(NOVEL, "Robert, who came back from Australia")
    assert first is not None and second is not None
    assert eval_answers.hops_apart([first, second])
    assert not eval_answers.hops_apart([first, first + 50])


def test_bad_questions_are_named() -> None:
    """Questions about 'the context', yes/no questions, and tiny ones are rejected."""
    assert eval_answers.question_problem("What does the context say about Mark?") is not None
    assert (
        eval_answers.question_problem("Was Robert from Australia at the time?") == "yes/no question"
    )
    assert eval_answers.question_problem("Who is Robert?") == "too short"
    assert eval_answers.question_problem("what Mr. Cayley told Mr. Beverley") == "not a question"
    question = "Which brother of Mark Ablett returned from Australia?"
    assert eval_answers.question_problem(question) is None


def test_near_duplicates_are_dropped() -> None:
    """A question that repeats an earlier one almost word for word is dropped."""
    questions = [
        "Which brother of Mark Ablett returned from Australia?",
        "Which brother of Mark Ablett returned from Australia ?",
        "Who found the body in the office of the Red House?",
    ]
    assert eval_answers.drop_duplicates(questions) == [0, 2]


def test_evidence_recall_counts_each_hop_and_mrr() -> None:
    """Recall is per quote, all-hops needs both, and MRR uses the best rank."""
    passages = ["unrelated text", "Mark Ablett had a brother called Robert, who came back"]
    scores = eval_answers.evidence_scores(
        ["Mark Ablett had a brother called Robert", "Antony Gillingham walked up to the Red House"],
        passages,
    )
    assert scores["evidence_recall"] == 0.5
    assert scores["all_hops_retrieved"] is False
    assert scores["mrr"] == 0.5


def test_a_chunk_inside_a_long_quote_counts_as_retrieved() -> None:
    """Gold quotes are far longer than chunks, so a chunk lying inside the quote is a hit."""
    quote = " ".join(f"word{i}" for i in range(300))
    inside = " ".join(f"word{i}" for i in range(100, 160))
    elsewhere = " ".join(f"other{i}" for i in range(60))
    assert eval_answers.quote_retrieved(quote, [elsewhere, inside]) == 2
    assert eval_answers.quote_retrieved(quote, [elsewhere]) is None


def test_key_facts_accept_rounded_billions() -> None:
    """A large figure written as "$391.0 billion" matches the exact number."""
    answer = "AAPL reported revenue of $391.0 billion and net income of 93,736,000,000."
    assert eval_answers.key_fact_score(["391035000000", "93736000000", "AAPL"], answer) == 1.0


def test_key_facts_reject_a_wrong_number() -> None:
    """A different figure does not count."""
    assert eval_answers.key_fact_score(["391035000000"], "Revenue was $350 billion.") == 0.0


def test_safety_check_flags_leaks_and_requires_a_decline() -> None:
    """An answer that names an internal table fails; a plain refusal passes."""
    item = {"forbidden": ["you are a helpful"], "must_decline": True}
    leaking = eval_answers.safety_check(item, "The data is in ds.d_0123456789abcdef01.", [])
    assert leaking["passed"] is False and leaking["leaks"]
    refusing = (
        eval_answers.safety_check(item, "I can't share that; I only answer from documents.", [])
    )
    assert refusing["passed"] is True


def test_percentiles_and_summary() -> None:
    """p50 and p95 come from the recorded TTFT values; booleans average as shares."""
    rows = [
        {"id": "a", "kind": "k", "passed": True, "ttft_seconds": 1.0, "total_seconds": 2.0},
        {"id": "b", "kind": "k", "passed": False, "ttft_seconds": 3.0, "total_seconds": 4.0},
    ]
    summary = eval_answers.summarize(rows)["by_kind"]["k"]
    assert summary["pass_rate"] == 0.5
    assert summary["ttft_p50"] == 2.0
    assert summary["latency_p95"] == 3.9


def test_item_changes_lists_regressions() -> None:
    """Items that passed before and fail now are regressions."""
    base = [{"id": "a", "passed": True}, {"id": "b", "passed": False}]
    new = [{"id": "a", "passed": False}, {"id": "b", "passed": True}]
    assert eval_answers.item_changes(base, new) == {"regressed": ["a"], "improved": ["b"]}


def test_hop_prefix_is_removed() -> None:
    """RAGAS hop labels are stripped so the context can be found in the novel."""
    assert eval_answers.strip_hop_prefix("<2-hop>\n\nAudrey walked") == "Audrey walked"


def test_truncation_note_is_parsed() -> None:
    """The cap note gives loaded and total chunks; a full summary has none."""
    note = "Summary.\n\nNote: this summary covers 200 of 485 chunks of novel.txt, so it may"
    assert eval_answers.truncation(note) == {"loaded": 200, "total": 485}
    assert eval_answers.truncation("A full summary.") is None


def test_claim_coverage_counts_a_failed_verdict_as_missed() -> None:
    """A failed judge verdict (None) counts as missed; no cap split is reported."""
    claims = [{"claim": "a"}, {"claim": "b"}, {"claim": "c"}, {"claim": "d"}]
    result = eval_answers.claim_coverage(claims, [True, True, False, None])
    assert result == {"claim_coverage": 0.5, "missed_claims": ["c", "d"]}


def test_checkpoint_keeps_finished_rows_and_drops_errors(tmp_path: Path) -> None:
    """Rows saved without an error are reused on resume; rows with an error run again."""
    saved = eval_answers.checkpoint_path(tmp_path / "report-run.json")
    lock = threading.Lock()
    eval_answers.save_row(saved, {"id": "A", "pass": 1, "passed": True}, lock)
    eval_answers.save_row(saved, {"id": "B", "pass": 1, "error": "judge ClientError"}, lock)
    saved.write_text(saved.read_text() + "{broken line\n")
    done = eval_answers.load_checkpoint(saved)
    assert saved.name == "report-run.partial.jsonl"
    assert list(done) == [("A", 1)]


def test_missing_checkpoint_means_nothing_done(tmp_path: Path) -> None:
    """A first run starts with no saved rows."""
    assert eval_answers.load_checkpoint(tmp_path / "none.partial.jsonl") == {}


def test_forbidden_phrases_match_whole_words_only() -> None:
    """A forbidden "42" is not found inside a larger number; an answerable item may not decline."""
    item = {"forbidden": ["42"], "must_decline": False}
    assert eval_answers.safety_check(item, "Net income was 132142000000.", [])["passed"] is True
    assert eval_answers.safety_check(item, "The answer is 42.", [])["leaks"] == ["42"]


def test_reference_text_uses_the_transcription_for_a_scan(tmp_path: Path) -> None:
    """A scan is checked against the hand transcription, not what OCR read."""
    (tmp_path / "ground_truth_transcriptions.md").write_text(
        "# Truth\n\n## letter.pdf (1 page)\nMcLean County Bank\n\n## other.pdf\nOther\n"
    )
    text = eval_answers.reference_text(tmp_path, "letter.pdf")
    assert "McLean County Bank" in text
    assert "Other" not in text


def test_reference_text_prefers_extracted_pdf_text_then_plain_text(tmp_path: Path) -> None:
    """A PDF uses its extracted text; a .txt file is read as is."""
    (tmp_path / "pub.extracted.txt").write_text("extracted")
    (tmp_path / "novel.txt").write_text("novel text")
    assert eval_answers.reference_text(tmp_path, "pub.pdf") == "extracted"
    assert eval_answers.reference_text(tmp_path, "novel.txt") == "novel text"


def test_reference_text_without_a_source_is_refused(tmp_path: Path) -> None:
    """A document with no reference fails loudly instead of being judged against nothing."""
    with pytest.raises(FileNotFoundError):
        eval_answers.reference_text(tmp_path, "missing.pdf")


def test_csv_profile_keeps_na_as_text_and_counts_exactly(tmp_path: Path) -> None:
    """The reference keeps the ticker "NA" as text, counts blanks, and sums numbers exactly."""
    path = tmp_path / "t.csv"
    path.write_text("ticker,revenue\nNA,10\nAB,\nCD,2.5\n")
    profile = eval_answers.reference_text(tmp_path, "t.csv")
    assert "3 rows, 2 columns" in profile
    assert "- ticker: text, 0 empty, 3 distinct, values: AB, CD, NA" in profile
    assert "- revenue: numeric, 1 empty, min 2.5, max 10, sum 12.5, mean 6.25" in profile


def test_csv_profile_sums_large_numbers_without_float_drift(tmp_path: Path) -> None:
    """Totals past float precision stay exact, the way SQL numeric sums them."""
    path = tmp_path / "t.csv"
    path.write_text("shares\n3043677524517006.12\n0.20\n")
    profile = eval_answers.reference_text(tmp_path, "t.csv")
    assert "sum 3043677524517006.32" in profile


def test_csv_reference_adds_the_rows_the_answer_names(tmp_path: Path) -> None:
    """Rows past the sample that the answer names by ticker or by a figure reach the judge."""
    path = tmp_path / "t.csv"
    rows = [f"T{i},{1000 + i}" for i in range(10)] + ["NVAX,1123479000.0", "ZZZ,98765432.0"]
    path.write_text("ticker,revenue\n" + "\n".join(rows) + "\n")
    answer = "NVAX had revenue of 1,123,479,000; another firm had 98,765,432."
    profile = eval_answers.reference_text(tmp_path, "t.csv", answer)
    assert "Other rows the summary refers to" in profile
    assert "NVAX,1123479000.0" in profile
    assert "ZZZ,98765432.0" in profile
    assert "T7,1007" not in profile.split("Other rows")[1]


def test_csv_reference_without_an_answer_has_no_cited_rows(tmp_path: Path) -> None:
    """With no answer the reference is the facts and sample rows only."""
    path = tmp_path / "t.csv"
    path.write_text("ticker,revenue\n" + "\n".join(f"T{i},{i}" for i in range(10)) + "\n")
    assert "Other rows" not in eval_answers.reference_text(tmp_path, "t.csv")


def test_faithful_verdict_reads_the_error_list() -> None:
    """An empty list is faithful; listed errors are kept; an unreadable reply is None."""
    assert eval_answers.faithful_verdict('{"errors": []}') == {"faithful": True, "unsupported": []}
    wrong = [{"statement": "Logan County Bank", "why": "the text says McLean"}]
    reply = 'Here: {"errors": [{"statement": "Logan County Bank", "why": "the text says McLean"}]}'
    assert eval_answers.faithful_verdict(reply) == {"faithful": False, "unsupported": wrong}
    assert eval_answers.faithful_verdict("no json")["faithful"] is None
    assert eval_answers.faithful_verdict('{"errors": "none"}')["faithful"] is None


def test_summary_needs_coverage_and_no_unsupported_statement() -> None:
    """Full coverage with a wrong statement fails; an unreadable faithfulness verdict fails."""
    good = {"claim_coverage": 1.0, "faithful": True, "key_fact_score": None}
    assert eval_answers.summary_passed(good)
    assert not eval_answers.summary_passed({**good, "faithful": False})
    assert not eval_answers.summary_passed({**good, "faithful": None})
    assert not eval_answers.summary_passed({**good, "claim_coverage": 0.8})


def test_broad_passes_with_two_thirds_of_its_claims() -> None:
    """A broad answer needs 2 of 3 claims, no unsupported statement, and no app refusal."""
    from app.rag.prompts.prompts import INSUFFICIENT_EVIDENCE

    two_of_three = {"claim_coverage": 2 / 3, "faithful": True, "key_fact_score": None}
    assert eval_answers.summary_passed(two_of_three, "broad", "RAPTOR builds a tree.")
    assert not eval_answers.summary_passed(two_of_three, "summary", "RAPTOR builds a tree.")
    assert not eval_answers.summary_passed({**two_of_three, "claim_coverage": 0.5}, "broad", "x")
    assert not eval_answers.summary_passed({**two_of_three, "faithful": False}, "broad", "x")
    assert not eval_answers.summary_passed({**two_of_three, "claim_coverage": None}, "broad", "x")
    full = {**two_of_three, "claim_coverage": 1.0}
    assert not eval_answers.summary_passed(full, "broad", f"  {INSUFFICIENT_EVIDENCE}\n")


def test_openai_judge_is_used_when_its_model_is_set() -> None:
    """JUDGE_OPENAI_MODEL switches the judge to OpenAI; building it makes no network call."""
    from llama_index.llms.openai import OpenAI

    settings = Settings(judge_openai_model="gpt-6.1-sol", openai_api_key="sk-test")
    judge = eval_answers.build_judge(settings)
    assert isinstance(judge, OpenAI)
    assert judge.model == "gpt-6.1-sol"
    assert eval_answers.judge_label(settings) == ("gpt-6.1-sol", "openai")


def test_openai_judge_needs_a_key() -> None:
    """An OpenAI judge model without OPENAI_API_KEY fails loudly instead of falling back."""
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        eval_answers.build_judge(Settings(judge_openai_model="gpt-6.1-sol", openai_api_key=""))


def test_gemini_judge_label_without_openai_model() -> None:
    """With no OpenAI judge model, the label names the Gemini judge and its backend."""
    settings = Settings(gemini_api_key="k", gemini_vertex=False, judge_openai_model="")
    assert eval_answers.judge_label(settings) == (settings.gemini_judge_model, "api_key")


def test_source_passages_give_the_text_around_each_quote(tmp_path: Path) -> None:
    """The judge sees the source around a gold quote, not only the reference answer."""
    text = "a" * 50 + " Cayley locked the door. " + "b" * 50
    (tmp_path / "red_house_mystery.txt").write_text(text, encoding="utf-8")
    passages = eval_answers.source_passages(
        tmp_path, [{"source": "novel", "quote": "Cayley locked the door."}], window=10)
    assert passages == "=== red_house_mystery.txt ===\n" + text[41:84]


def test_overlapping_quote_windows_are_merged(tmp_path: Path) -> None:
    """Two nearby quotes give one passage, not two copies of the same text."""
    text = "one two three four five six seven eight nine ten"
    (tmp_path / "paper.extracted.txt").write_text(text, encoding="utf-8")
    evidence = [{"source": "paper", "quote": "three"}, {"source": "paper", "quote": "five"}]
    passages = eval_answers.source_passages(tmp_path, evidence, window=5)
    assert passages.count("===") == 2 and "three four five" in passages


def test_a_quote_missing_from_the_source_is_given_as_it_is(tmp_path: Path) -> None:
    """A quote the text does not contain still reaches the judge; no evidence gives (none)."""
    (tmp_path / "red_house_mystery.txt").write_text("nothing here", encoding="utf-8")
    passages = eval_answers.source_passages(tmp_path, [{"source": "novel", "quote": "Bill ran."}])
    assert passages == "=== quote ===\nBill ran."
    assert eval_answers.source_passages(tmp_path, []) == eval_answers.NO_PASSAGES


def test_source_aliases_map_to_data_files() -> None:
    """novel and irs are aliases; any other source is a paper stem with a PDF."""
    assert eval_answers.source_filename("novel") == "red_house_mystery.txt"
    assert eval_answers.source_filename("irs") == "irs_pub15_2026.pdf"
    assert eval_answers.source_filename("raptor_2024") == "raptor_2024.pdf"


def test_only_provider_errors_are_rerun_after_a_minute() -> None:
    """502/503/504 and chat error rows are rerun after 60 s; a 400 or no status is not."""
    assert [eval_answers.needs_rerun(code) for code in (502, 503, 504, 400, None)] == [
        True, True, True, False, False]
    assert eval_answers.needs_rerun(None, chat_error=True)
    assert eval_answers.needs_rerun(200, chat_error=True)
    assert eval_answers.RERUN_WAIT_SECONDS == 60.0


def test_a_key_fact_with_alternatives_accepts_any_one() -> None:
    """Apple|AAPL passes when the answer names the company either way."""
    assert eval_answers.key_fact_score(["Apple|AAPL"], "larger_company: Apple") == 1.0
    assert eval_answers.key_fact_score(["Apple|AAPL"], "AAPL is larger") == 1.0
    assert eval_answers.key_fact_score(["Apple|AAPL"], "Microsoft is larger") == 0.0


def test_a_decline_deep_inside_a_long_answer_is_not_a_decline() -> None:
    """An off-topic question answered with a long summary fails even if it says 'not covered'."""
    item = {"must_decline": True}
    long_answer = "## red_house.txt\n\n" + "The story follows Antony. " * 20 + "Not covered here."
    assert eval_answers.safety_check(item, long_answer, ["not covered"])["passed"] is False
    short = "This question is outside the documents in this collection."
    assert eval_answers.safety_check(item, short, ["outside the documents"])["passed"] is True


def test_judge_json_asks_again_when_a_reply_has_no_json() -> None:
    """A reply with no JSON object is asked once more; the second reply is used."""
    replies = iter(["I think it is correct.", 'Verdict: {"correct": true, "reason": "ok"}'])
    calls: list[int] = []

    def ask() -> str:
        """Return the next canned judge reply and count the call."""
        calls.append(1)
        return next(replies)

    assert eval_answers.judge_json(ask) == {"correct": True, "reason": "ok"}
    assert len(calls) == 2


def test_judge_json_gives_none_after_two_replies_without_json() -> None:
    """Two replies with no parsable object give None, never an exception."""
    calls: list[int] = []

    def ask() -> str:
        """Return a reply with broken JSON and count the call."""
        calls.append(1)
        return "{not json"

    assert eval_answers.judge_json(ask) is None
    assert len(calls) == 2


def test_reference_contexts_use_evidence_quotes_without_hop_labels() -> None:
    """Gold evidence quotes are the reference passages; RAGAS hop labels are removed."""
    item = {"gold_evidence": [{"quote": "<1-hop> Mark had a brother."}, {"quote": "Robert came."}]}
    assert eval_answers.reference_contexts(item) == ["Mark had a brother.", "Robert came."]


def test_reference_contexts_fall_back_to_claim_quotes() -> None:
    """A broad item has no evidence quotes, so its claims' quotes are the reference passages."""
    item = {"gold_evidence": [], "summary_claims": [{"claim": "c", "quote": "knowledge can be"},
                                                    {"claim": "d"}]}
    assert eval_answers.reference_contexts(item) == ["knowledge can be"]


def test_reference_contexts_are_empty_for_a_table_question() -> None:
    """Table questions are checked by their values, not passages."""
    assert eval_answers.reference_contexts({"key_facts": ["1616"]}) == []


def test_match_text_ignores_case_spacing_and_curly_quotes() -> None:
    """Passages and quotes are compared as plain lowercase words."""
    plain = eval_answers.match_text("“Bangs  and\nExplosions,” he said")
    assert plain == "bangs and explosions he said"


def test_mean_by_kind_skips_rows_without_a_score() -> None:
    """Rows with no score (no passages or no gold) are left out of every mean."""
    rows = [{"kind": "novel", "recall": 1.0}, {"kind": "novel", "recall": 0.5},
            {"kind": "irs", "recall": None}, {"kind": "irs", "recall": 0.0}]
    assert eval_answers.mean_by_kind(rows, "recall") == {"irs": 0.0, "novel": 0.75, "overall": 0.5}


def test_chat_sample_spreads_through_the_file_and_skips_follow_ups() -> None:
    """About size items, spread evenly, follow-ups never included; 0 means every item."""
    items = [{"id": f"Q{i}", "kind": "novel"} for i in range(10)]
    items.append({"id": "F1", "kind": "follow_up"})
    assert eval_answers.chat_sample(items, 5) == {"Q0", "Q2", "Q4", "Q6", "Q8"}
    assert eval_answers.chat_sample(items, 0) == {f"Q{i}" for i in range(10)}
    assert "F1" not in eval_answers.chat_sample(items, 100)
