"""Build a test dataset from a local PDF and evaluate answers with Ragas metrics.

A labeled dataset (every sample has a kind, as in evals/v2/questions.json) is scored per sample:
deterministic checks for route, expected values, and not-found answers on every question, and
Ragas on document, summary, and multistep answers. Metrics that need retrieved passages are
skipped for answers without passages (routed answers have none).

Usage from Python:

    dataset = create_eval_dataset([Path("docs/demo-docs/Transformer_Theory_Notes.pdf")])
    # Fill in dataset.samples[i].response and .retrieved_contexts with your system's output.
    metrics = create_metrics(client, settings)
    result = evaluate(dataset=dataset, metrics=metrics)

The dataset is built from the PDF directly. It never calls the running API.
"""

import argparse
import asyncio
import inspect
import json
import math
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from llama_index.core import Settings as LlamaSettings
from llama_index.core.llama_dataset.generator import RagDatasetGenerator
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
from llama_index.core.schema import TextNode
from pydantic import BaseModel, PrivateAttr
from ragas import EvaluationDataset, SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.base import Metric
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

from app.config.settings import Settings, get_settings
from app.rag.providers.document_ai import ocr_pages
from app.rag.providers.embedder import JinaEmbedder
from app.rag.services.pipeline import (
    build_docling_chunks,
    extract_pages,
    is_docling_suffix,
    normalize,
)
from app.utils.eval_checks import check_answer, summarize_checks
from app.utils.v4_eval import judge_backend

# Judge calls write whole questions from long PDF pages, so they need more than the API's 30 s.
JUDGE_TIMEOUT_MS = 180_000
# Gemini errors that usually pass on a retry: rate limit, unavailable, and deadline exceeded.
TRANSIENT_STATUS_CODES = {429, 503, 504}
GENERATE_ATTEMPTS = 3
# Multistep answers can take over a minute, so each question gets this long.
ASK_TIMEOUT_SECONDS = 180
# Labeled kinds that Ragas judges. Table answers are checked by exact values instead.
# Follow-ups and vague questions mix routes; Ragas skips metrics an answer has no input for.
RAGAS_KINDS = {"document", "summary", "multistep", "follow_up", "vague"}


def get_gemini_client(
    settings: Settings, timeout_ms: int | None = None
) -> genai.Client:
    """Build the judge client with the app's rule: Vertex AI when GEMINI_VERTEX is true or no
    API key is set, else the Gemini API key."""
    options = types.HttpOptions(
        api_version="v1", timeout=timeout_ms or settings.generation_timeout_ms
    )
    if judge_backend(settings) == "api_key":
        key = settings.gemini_api_key.get_secret_value().strip()
        return genai.Client(api_key=key, http_options=options)
    if settings.google_cloud_project:
        return vertex_client(settings, options)
    raise ValueError(
        "Set GOOGLE_CLOUD_PROJECT (Vertex AI) or GEMINI_API_KEY in .env for the eval judge."
    )


def vertex_client(settings: Settings, options: types.HttpOptions) -> genai.Client:
    """Build a Gemini client on Vertex AI in the configured project and location."""
    return genai.Client(
        vertexai=True,
        project=settings.google_cloud_project,
        location=settings.google_cloud_location,
        http_options=options,
    )


def get_vertex_judge_client(settings: Settings, timeout_ms: int | None = None) -> genai.Client:
    """Build the judge client on Vertex AI only; refuse to run on a Gemini API key."""
    if not settings.google_cloud_project:
        raise ValueError("Set GOOGLE_CLOUD_PROJECT: the v4 eval runs its judge on Vertex AI only.")
    options = types.HttpOptions(
        api_version="v1", timeout=timeout_ms or settings.generation_timeout_ms
    )
    print(
        f"judge backend: vertex (project {settings.google_cloud_project}, "
        f"location {settings.google_cloud_location})",
        file=sys.stderr,
    )
    return vertex_client(settings, options)


def is_transient(error: Exception) -> bool:
    """Return True when a Gemini error is worth retrying."""
    return isinstance(error, errors.APIError) and error.code in TRANSIENT_STATUS_CODES


def generate_with_retry(client: genai.Client, model: str, prompt: str) -> Any:
    """Call Gemini for dataset generation, retrying transient errors with backoff."""
    for attempt in range(1, GENERATE_ATTEMPTS + 1):
        try:
            return client.models.generate_content(model=model, contents=prompt)
        except errors.APIError as error:
            if not is_transient(error) or attempt == GENERATE_ATTEMPTS:
                raise
            print(
                f"Gemini returned {error.code}; retrying (attempt {attempt + 1} of "
                f"{GENERATE_ATTEMPTS})",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(5 * attempt)
    raise RuntimeError("unreachable: retry loop always returns or raises")


class DatasetGemini(CustomLLM):
    """Route LlamaIndex dataset generation through the shared Google SDK client."""

    model: str
    _client: genai.Client = PrivateAttr()

    def __init__(self, client: genai.Client, model: str) -> None:
        """Store the client and the model name used for generation."""
        super().__init__(model=model)
        self._client = client

    @property
    def metadata(self) -> LLMMetadata:
        """Describe the model to LlamaIndex."""
        return LLMMetadata(model_name=self.model, context_window=65536, num_output=2048)

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Return Gemini's text for one prompt."""
        response = generate_with_retry(self._client, self.model, prompt)
        if not response.text:
            raise ValueError("Gemini returned no text during dataset generation.")
        return CompletionResponse(text=response.text)

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Run the blocking completion in a worker thread."""
        return await asyncio.to_thread(self.complete, prompt, formatted, **kwargs)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        """Yield the whole completion as one chunk; generation does not need streaming."""
        response = self.complete(prompt, formatted=formatted, **kwargs)
        yield CompletionResponse(text=response.text, delta=response.text)


class GeminiJudge(InstructorBaseRagasLLM):
    """Give Ragas metrics Gemini structured JSON output that matches a Pydantic model."""

    def __init__(self, client: genai.Client, model: str) -> None:
        """Store the client and the judge model name."""
        self.client = client
        self.model = model

    def generate(self, prompt: str, response_model: type[BaseModel]) -> BaseModel:
        """Ask Gemini for JSON matching response_model and validate the result."""
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_model,
            ),
        )
        return response_model.model_validate_json(response.text or "")

    async def agenerate(
        self, prompt: str, response_model: type[BaseModel]
    ) -> BaseModel:
        """Run the blocking judge call in a worker thread."""
        return await asyncio.to_thread(self.generate, prompt, response_model)


def is_usable(question: str, reference_answer: str | None, seen: set[str]) -> bool:
    """Reject empty questions, empty answers, and duplicate questions (case-insensitive)."""
    key = question.casefold()
    return bool(question) and bool((reference_answer or "").strip()) and key not in seen


def to_samples(generated: list[Any]) -> list[SingleTurnSample]:
    """Convert LlamaIndex examples into Ragas samples, dropping unusable ones."""
    samples: list[SingleTurnSample] = []
    seen: set[str] = set()
    for example in generated:
        question = normalize(example.query)
        if not is_usable(question, example.reference_answer, seen):
            continue
        seen.add(question.casefold())
        samples.append(
            SingleTurnSample(
                user_input=question,
                reference=normalize(example.reference_answer),
                reference_contexts=[
                    normalize(context) for context in example.reference_contexts or []
                ],
            )
        )
    return samples


def supported_files(inputs: list[Path], allowed: set[str]) -> list[Path]:
    """Expand folders to their supported files, sorted by name; explicit files are kept as given."""
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(path for path in item.iterdir() if path.is_file())
            files.extend(
                path for path in found if path.suffix.lower().lstrip(".") in allowed
            )
        else:
            files.append(item)
    return files


def read_source_texts(path: Path, settings: Settings) -> list[str]:
    """Return the text of each chunk, page, or section of one file, without the API.

    Layout-rich files go through Docling, as in ingestion. A PDF with no text layer goes to
    Document AI OCR. Other files with no text return nothing.
    """
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if is_docling_suffix(suffix):
        _, chunks = build_docling_chunks("eval", data, suffix, settings)
        texts = [chunk.text for chunk in chunks]
    else:
        texts = extract_pages(data, suffix)
    if any(text.strip() for text in texts):
        return texts
    if suffix != ".pdf":
        return []
    if not settings.document_ai_processor_id:
        raise ValueError(
            f"{path.name} has no text layer. Set DOCUMENT_AI_PROCESSOR_ID to OCR it."
        )
    return ocr_pages(data, settings)


def create_eval_dataset(
    inputs: list[Path], questions_per_page: int = 2
) -> EvaluationDataset:
    """Generate test questions and reference answers from local files, without the API.

    Samples come back with user_input, reference, and reference_contexts. Fill in response
    and retrieved_contexts before passing the dataset to evaluate.
    """
    if questions_per_page < 1:
        raise ValueError("questions_per_page must be positive")
    settings = get_settings()
    allowed = {
        ext.strip().lower()
        for ext in settings.allowed_extensions.split(",")
        if ext.strip()
    }
    texts: list[str] = []
    for path in supported_files(inputs, allowed):
        file_texts = read_source_texts(path, settings)
        if not any(text.strip() for text in file_texts):
            print(f"Skipped {path.name}: no text found", file=sys.stderr, flush=True)
        texts.extend(file_texts)
    nodes = [TextNode(text=normalize(text)) for text in texts if text.strip()]
    # Count tokens by characters so LlamaIndex does not download a tokenizer.
    LlamaSettings.tokenizer = list
    with closing(get_gemini_client(settings, timeout_ms=JUDGE_TIMEOUT_MS)) as client:
        generator = RagDatasetGenerator(
            nodes=nodes,
            llm=DatasetGemini(client, settings.gemini_judge_model),
            num_questions_per_chunk=questions_per_page,
        )
        generated = generator.generate_dataset_from_nodes().examples
    samples = to_samples(generated)
    if not samples:
        raise ValueError("The generator produced no usable evaluation examples.")
    return EvaluationDataset(samples=samples)


class IngestionEmbeddings(BaseRagasEmbedding):
    """Embed with the same Jina model the ingestion pipeline uses, for Ragas metrics."""

    def __init__(self, embedder: JinaEmbedder) -> None:
        """Wrap the ingestion embedder."""
        self._embedder = embedder

    def embed_text(self, text: str) -> list[float]:
        """Embed one text."""
        return self._embedder.embed([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed several texts in one request."""
        return self._embedder.embed(list(texts))

    async def aembed_text(self, text: str) -> list[float]:
        """Run the blocking embedding call in a worker thread."""
        return await asyncio.to_thread(self.embed_text, text)

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        """Run the blocking batch call in a worker thread."""
        return await asyncio.to_thread(self.embed_texts, texts)


def create_metrics(client: genai.Client, settings: Settings) -> list[Metric]:
    """Create the Ragas metrics: Gemini judges answers, Jina embeds for relevancy.

    factual_correctness in recall mode measures how much of the reference the answer covers,
    and needs no retrieved passages, so it also scores routed answers.
    """
    judge = GeminiJudge(client, settings.gemini_judge_model)
    # Same model as ingestion; the query task matches how the API embeds user questions.
    embeddings = IngestionEmbeddings(JinaEmbedder(settings, "retrieval.query"))
    return [
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=embeddings),
        ContextRecall(llm=judge),
        ContextPrecision(llm=judge),
        FactualCorrectness(llm=judge, mode="recall"),
    ]


def metric_inputs(metric: Metric, sample: SingleTurnSample) -> dict[str, Any]:
    """Pass each metric only the sample fields its ascore method accepts."""
    fields = sample.model_dump()
    parameters = inspect.signature(metric.ascore).parameters
    return {name: fields[name] for name in parameters if name in fields}


def has_inputs(inputs: dict[str, Any]) -> bool:
    """True when every input a metric needs is present and not empty."""
    return all(value not in (None, "", []) for value in inputs.values())


def finite_or_none(value: float | None) -> float | None:
    """Return the score as a float, or None when no finite number was produced."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


async def evaluate_async(
    dataset: EvaluationDataset, metrics: list[Metric]
) -> dict[str, list[float | None]]:
    """Score every sample with every metric, one sample at a time."""
    scores: dict[str, list[float | None]] = {metric.name: [] for metric in metrics}
    for sample in dataset.samples:
        for metric in metrics:
            inputs = metric_inputs(metric, sample)
            if not has_inputs(inputs):
                scores[metric.name].append(None)
                continue
            scores[metric.name].append(await score_once(metric, inputs))
    return scores


async def score_once(metric: Metric, inputs: dict[str, Any]) -> float | None:
    """Score one sample with one metric. A failed judge call gives None instead of ending
    the run, so one dropped connection does not lose every other score."""
    try:
        result = await metric.ascore(**inputs)
    except Exception as failure:  # noqa: BLE001 - any judge failure skips only this score
        print(f"{metric.name} failed: {type(failure).__name__}", flush=True)
        return None
    return finite_or_none(result.value)


def evaluate(
    dataset: EvaluationDataset, metrics: list[Metric]
) -> dict[str, list[float | None]]:
    """Return per-sample scores for each metric, keyed by metric name."""
    return asyncio.run(evaluate_async(dataset, metrics))


def load_dataset(path: Path, limit: int = 0) -> EvaluationDataset:
    """Read a dataset JSON file written by generate; limit 0 keeps every sample."""
    samples = json.loads(path.read_text())["samples"]
    if limit > 0:
        samples = samples[:limit]
    return EvaluationDataset(samples=[SingleTurnSample(**sample) for sample in samples])


def ask_api(
    http: httpx.Client,
    collection_id: str,
    question: str,
    top_k: int,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Ask the running API one question and return its answer with the retrieved passages.

    history holds earlier messages of the conversation, oldest first, for a follow-up.
    """
    payload: dict[str, Any] = {"query": question, "top_k": top_k}
    if history:
        payload["history"] = history
    response = http.post(
        f"/collections/{collection_id}/ask",
        params={"include_contexts": "true"},
        json=payload,
    )
    response.raise_for_status()
    return response.json()


def fill_from_api(
    dataset: EvaluationDataset, http: httpx.Client, collection_id: str, top_k: int
) -> EvaluationDataset:
    """Set each sample's response and retrieved_contexts from what the RAG API returns."""
    for sample in dataset.samples:
        answer = ask_api(http, collection_id, sample.user_input, top_k)
        sample.response = answer["answer"]
        passages = answer.get("retrieved_contexts") or []
        sample.retrieved_contexts = [item["passage"]["text"] for item in passages]
    return dataset


def average(values: list[float | None]) -> float | None:
    """Mean of the finite scores, or None when every score is missing."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def ask_labeled(
    http: httpx.Client,
    collection_id: str,
    sample: dict[str, Any],
    top_k: int,
    phrases: list[str],
) -> dict[str, Any]:
    """Ask one labeled question, time it, and run the deterministic checks on the answer.

    A follow-up first sends its earlier turns; only the last question is timed and checked.
    """
    try:
        history = conversation_history(http, collection_id, sample, top_k)
    except httpx.HTTPError as failure:
        history = []
        print(f"{sample['id']}: earlier turn failed: {type(failure).__name__}", flush=True)
    started = time.perf_counter()
    try:
        answer = ask_api(http, collection_id, sample["user_input"], top_k, history)
        error = None
    except httpx.HTTPError as failure:
        answer, error = {"answer": ""}, f"{type(failure).__name__}: {failure}"
    text = answer.get("answer") or ""
    route = answer.get("route")
    passages = answer.get("retrieved_contexts") or []
    row = {key: sample[key] for key in ("id", "kind", "user_input", "reference", "expected_route")}
    row.update(
        intended_question=sample.get("intended_question"),
        standalone_question=answer.get("standalone_question"),
        history=history,
        route=route,
        response=text,
        retrieved_contexts=[item["passage"]["text"] for item in passages],
        seconds=round(time.perf_counter() - started, 2),
        error=error,
        checks=check_answer(sample, text, route, phrases),
    )
    print(f"{row['id']}: route={route} passed={row['checks']['passed']}", flush=True)
    return row


def conversation_history(
    http: httpx.Client, collection_id: str, sample: dict[str, Any], top_k: int
) -> list[dict[str, str]]:
    """Ask a sample's earlier turns in order, each with the turns before it, and return them
    with the API's answers as chat history."""
    history: list[dict[str, str]] = []
    for turn in sample.get("earlier_turns") or []:
        answer = ask_api(http, collection_id, turn, top_k, history)
        history += [
            {"role": "user", "content": turn},
            {"role": "assistant", "content": answer.get("answer") or ""},
        ]
    return history


def ragas_sample(row: dict[str, Any]) -> SingleTurnSample:
    """Build the Ragas sample for a row. A follow-up is judged against the question it means,
    since the judge does not see the earlier turns."""
    return SingleTurnSample(
        user_input=row.get("intended_question") or row["user_input"],
        reference=row["reference"],
        response=row["response"],
        retrieved_contexts=row["retrieved_contexts"],
    )


def ragas_by_row(rows: list[dict[str, Any]], settings: Settings) -> None:
    """Score the document, summary, and multistep answers with Ragas, stored on each row."""
    judged = [row for row in rows if row["kind"] in RAGAS_KINDS and not row["error"]]
    if not judged:
        return
    dataset = EvaluationDataset(samples=[ragas_sample(row) for row in judged])
    with closing(get_gemini_client(settings)) as client:
        scores = evaluate(dataset, create_metrics(client, settings))
    for index, row in enumerate(judged):
        row["ragas"] = {name: values[index] for name, values in scores.items()}


def ragas_averages(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Average each Ragas metric per kind, over the rows that have a score."""
    averages: dict[str, dict[str, float | None]] = {}
    for kind in sorted({row["kind"] for row in rows if "ragas" in row}):
        scored = [row["ragas"] for row in rows if row["kind"] == kind and "ragas" in row]
        names = scored[0].keys()
        averages[kind] = {name: average([scores[name] for scores in scored]) for name in names}
    return averages


def score_labeled(
    dataset_path: Path, report_path: Path, collection_id: str, top_k: int, limit: int
) -> dict[str, Any]:
    """Ask every labeled question, check and judge the answers, and write a report."""
    settings = get_settings()
    payload = json.loads(dataset_path.read_text())
    samples = payload["samples"][:limit] if limit > 0 else payload["samples"]
    phrases = payload.get("not_found_phrases") or []
    base_url = settings.eval_api_base_url
    with httpx.Client(base_url=base_url, timeout=ASK_TIMEOUT_SECONDS) as http:
        rows = [ask_labeled(http, collection_id, sample, top_k, phrases) for sample in samples]
    write_report(report_path, labeled_report(settings, collection_id, rows))
    ragas_by_row(rows, settings)
    report = labeled_report(settings, collection_id, rows)
    write_report(report_path, report)
    return report


def labeled_report(
    settings: Settings, collection_id: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build the labeled report: checks per kind, Ragas averages, and every row."""
    return {
        "judge_model": settings.gemini_judge_model,
        "rag_model": settings.gemini_model,
        "collection_id": collection_id,
        "samples": len(rows),
        "checks": summarize_checks(rows),
        "ragas_averages": ragas_averages(rows),
        "rows": rows,
    }


def write_report(report_path: Path, report: dict[str, Any]) -> None:
    """Write the report as indented JSON."""
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def is_labeled(dataset_path: Path) -> bool:
    """True when every sample in the dataset file has a kind label."""
    samples = json.loads(dataset_path.read_text())["samples"]
    return bool(samples) and all("kind" in sample for sample in samples)


def score_dataset(
    dataset_path: Path, report_path: Path, collection_id: str, top_k: int, limit: int
) -> dict[str, Any]:
    """Query the running API for every sample, score the answers, and write a report."""
    if is_labeled(dataset_path):
        return score_labeled(dataset_path, report_path, collection_id, top_k, limit)
    settings = get_settings()
    dataset = load_dataset(dataset_path, limit)
    with httpx.Client(base_url=settings.eval_api_base_url, timeout=120) as http:
        dataset = fill_from_api(dataset, http, collection_id, top_k)
    with closing(get_gemini_client(settings)) as client:
        scores = evaluate(dataset, create_metrics(client, settings))
    report = {
        "judge_model": settings.gemini_judge_model,
        "rag_model": settings.gemini_model,
        "samples": len(dataset.samples),
        "averages": {name: average(values) for name, values in scores.items()},
        "scores": scores,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    """Define the generate and score subcommands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Write eval questions from a PDF.")
    generate.add_argument("inputs", type=Path, nargs="+")
    generate.add_argument("output", type=Path)
    generate.add_argument("--questions-per-page", type=int, default=2)
    score = commands.add_parser(
        "score", help="Query the running API and score the answers."
    )
    score.add_argument("dataset", type=Path)
    score.add_argument("report", type=Path)
    score.add_argument("--collection-id", required=True)
    score.add_argument("--top-k", type=int, default=5)
    score.add_argument("--limit", type=int, default=0)
    return parser


def run_generate(args: argparse.Namespace) -> None:
    """Write the dataset generated from the input files to a JSON file for manual editing."""
    dataset = create_eval_dataset(args.inputs, args.questions_per_page)
    samples = [sample.model_dump(exclude_none=True) for sample in dataset.samples]
    args.output.write_text(
        json.dumps({"samples": samples}, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"Wrote {len(samples)} samples to {args.output}", flush=True)


def run_score(args: argparse.Namespace) -> None:
    """Score the RAG API against a dataset and print the averages."""
    report = score_dataset(
        args.dataset, args.report, args.collection_id, args.top_k, args.limit
    )
    summary = report.get("averages") or {
        "checks": report["checks"],
        "ragas_averages": report["ragas_averages"],
    }
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    """Run the eval command selected on the command line."""
    args = build_parser().parse_args()
    if args.command == "generate":
        run_generate(args)
    else:
        run_score(args)


if __name__ == "__main__":
    main()
