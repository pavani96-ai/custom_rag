"""Eval v4: generate multi-hop questions about the novel with RAGAS, filter them, write a review.

Runs inside the eval image (see `make eval-v4-novel`). Every model call goes to Vertex AI: the
script refuses to start when the judge would use a Gemini API key.

Steps:
1. Split the novel into ~2,500-character chunks at paragraph breaks.
2. RAGAS builds a knowledge graph of the chunks (summaries, themes, entities, links) and
   generates candidates: multi-hop specific, multi-hop abstract, and single-hop specific.
3. Filters: each reference context must be found in the novel; multi-hop items need contexts
   far apart; bad or duplicate questions are dropped; a second judge call must find the
   reference answer supported by the contexts.
4. Writes evals/v4/novel_candidates.json (every candidate with its filter result) and
   evals/v4/review.md (kept items, for the owner to approve).
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from llama_index.core.llms import ChatMessage
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import (
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
    SingleHopSpecificQuerySynthesizer,
)

from app.config.settings import Settings, get_settings
from app.rag.providers.embedder import JinaEmbedder
from app.rag.providers.llm import JinaLlamaEmbedding, build_llm
from app.utils.v4_eval import (
    drop_duplicates,
    hops_apart,
    judge_backend,
    locate_quote,
    question_problem,
    strip_hop_prefix,
)

CHUNK_CHARS = 2500
SUPPORT_PROMPT = (
    "You check an exam question about a novel. Using ONLY the evidence passages, decide whether "
    "the reference answer is fully supported and the question has one clear answer. Reply with "
    'JSON only: {{"supported": true|false, "reason": "<one sentence>"}}.\n\n'
    "Evidence:\n{evidence}\n\nQuestion: {question}\nReference answer: {answer}\n"
)
JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def main() -> None:
    """Generate, filter, and write the novel candidates."""
    args = parse_args()
    settings = get_settings()
    require_vertex(settings)
    novel = args.novel.read_text(encoding="utf-8")
    chunks = split_novel(novel)
    if args.max_chunks:
        chunks = chunks[: args.max_chunks]
    print(f"chunks: {len(chunks)}", file=sys.stderr)
    llm = build_llm(settings, settings.gemini_judge_model)
    samples = generate(settings, llm, chunks, args.size)
    rows = [check_candidate(novel, sample) for sample in samples]
    mark_duplicates(rows)
    for row in rows:
        if row["problem"] is None:
            row["problem"] = support_problem(llm, row)
    args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    write_review(args.review, [row for row in rows if row["problem"] is None])
    print_counts(rows)


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("novel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--size", type=int, default=90)
    parser.add_argument("--max-chunks", type=int, default=0, help="use only the first N (smoke)")
    return parser.parse_args()


def require_vertex(settings: Settings) -> None:
    """Stop unless judge calls go to Vertex AI (owner's rule: no AI Studio key)."""
    if judge_backend(settings) != "vertex" or not settings.google_cloud_project:
        sys.exit("Refusing to run: set GEMINI_VERTEX=true (or no GEMINI_API_KEY) and a project.")
    print(
        f"generator backend: vertex ({settings.google_cloud_location}), "
        f"model {settings.gemini_judge_model}",
        file=sys.stderr,
    )


def split_novel(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Group paragraphs into chunks of about size characters."""
    chunks: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if current and len(current) + len(paragraph) > size:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def generate(settings: Settings, llm: Any, chunks: list[str], size: int) -> list[dict[str, Any]]:
    """Run the RAGAS generator over the chunks and return its samples as dicts."""
    passage = JinaEmbedder(settings, "retrieval.passage")
    query = JinaEmbedder(settings, "retrieval.query")
    embedding = JinaLlamaEmbedding(passage, query, settings.embed_batch_size)
    generator = TestsetGenerator.from_llama_index(llm=llm, embedding_model=embedding)
    distribution = [
        (MultiHopSpecificQuerySynthesizer(llm=generator.llm), 0.5),
        (MultiHopAbstractQuerySynthesizer(llm=generator.llm), 0.2),
        (SingleHopSpecificQuerySynthesizer(llm=generator.llm), 0.3),
    ]
    testset = generator.generate_with_chunks(
        chunks,
        testset_size=size,
        query_distribution=distribution,
        run_config=RunConfig(max_workers=4, timeout=180, max_retries=3),
        raise_exceptions=False,
    )
    return testset.to_pandas().to_dict(orient="records")


def check_candidate(novel: str, sample: dict[str, Any]) -> dict[str, Any]:
    """Locate each reference context in the novel and apply the question filters."""
    contexts = [strip_hop_prefix(c) for c in sample.get("reference_contexts") or []]
    offsets = [locate_quote(novel, context) for context in contexts]
    synthesizer = str(sample.get("synthesizer_name", ""))
    multi = "multi_hop" in synthesizer
    row = {
        "question": str(sample.get("user_input", "")).strip(),
        "reference_answer": str(sample.get("reference", "")).strip(),
        "synthesizer": synthesizer,
        "contexts": contexts,
        "offsets": offsets,
        "hops": len(contexts),
        "problem": question_problem(str(sample.get("user_input", ""))),
    }
    if row["problem"] is None and (not contexts or None in offsets):
        row["problem"] = "a reference context is not in the novel"
    elif row["problem"] is None and multi and not hops_apart([o for o in offsets if o]):
        row["problem"] = "hops are too close together"
    return row


def mark_duplicates(rows: list[dict[str, Any]]) -> None:
    """Mark near-duplicate questions among the rows that are still usable."""
    usable = [index for index, row in enumerate(rows) if row["problem"] is None]
    kept = set(drop_duplicates([rows[index]["question"] for index in usable]))
    for position, index in enumerate(usable):
        if position not in kept:
            rows[index]["problem"] = "duplicate"


def support_problem(llm: Any, row: dict[str, Any]) -> str | None:
    """Ask the judge whether the evidence supports the answer; return a problem or None."""
    evidence = "\n---\n".join(row["contexts"])
    prompt = SUPPORT_PROMPT.format(
        evidence=evidence, question=row["question"], answer=row["reference_answer"]
    )
    try:
        reply = llm.chat([ChatMessage(role="user", content=prompt)]).message.content or ""
        verdict = json.loads(JSON_OBJECT.search(reply).group(0))  # type: ignore[union-attr]
    except (AttributeError, ValueError) as error:
        return f"support check failed: {error}"
    row["support_reason"] = verdict.get("reason", "")
    return None if verdict.get("supported") is True else "answer not supported by evidence"


def write_review(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the kept candidates as a Markdown list the owner can approve or edit."""
    lines = ["# Eval v4 novel questions: review", "", "Mark each item KEEP, EDIT, or DROP.", ""]
    for number, row in enumerate(rows, start=1):
        lines += [
            f"## N{number:03d} ({row['synthesizer']}, {row['hops']} contexts) - KEEP",
            f"**Q:** {row['question']}",
            f"**A:** {row['reference_answer']}",
        ]
        lines += [f"> {context[:400]}..." for context in row["contexts"]]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def print_counts(rows: list[dict[str, Any]]) -> None:
    """Print how many candidates each filter removed and how many remain."""
    counts: dict[str, int] = {}
    for row in rows:
        key = row["problem"] or "kept"
        counts[key] = counts.get(key, 0) + 1
    for key, value in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"{value:4d}  {key}")


if __name__ == "__main__":
    main()
