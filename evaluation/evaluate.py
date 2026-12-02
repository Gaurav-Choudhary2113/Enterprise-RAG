"""Benchmark evaluation for retrieval and grounded-answer quality.

Examples
--------
Validate benchmark labels against the raw corpus::

    python -m evaluation.evaluate --validate-only

Compare retrieval configurations on a small smoke-test subset::

    python -m evaluation.evaluate --limit 20

Run answer generation for the reranked configuration and export a Ragas-ready
dataset (this is slower and requires Ollama)::

    python -m evaluation.evaluate --limit 20 --with-answers --ragas-export
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.config import PROJECT_ROOT, QUESTIONS_PATH

from src.ingest import load_documents

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
DEFAULT_CONFIGS = ("dense", "hybrid", "reranked")
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "with",
}


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Fraction of labelled relevant documents present in the first *k* results."""
    if not relevant_doc_ids:
        return 0.0
    return len(set(retrieved_doc_ids[:k]).intersection(relevant_doc_ids)) / len(relevant_doc_ids)


def reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """Return 1/rank for the first relevant result, otherwise zero."""
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> int | None:
    """Return the first one-based relevant rank, which is easy to audit in JSONL."""
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id in relevant_doc_ids:
            return rank
    return None


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    """Read the labelled benchmark and fail early on malformed JSON lines."""
    questions = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                question = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            questions.append(question)
    return questions


def validate_benchmark(questions: list[dict], document_ids: set[str]) -> dict:
    """Check schema and ensure every labelled document exists in the raw corpus."""
    required = {"question_id", "question", "expected_doc_ids", "gold_answer", "answer_facts"}
    duplicate_ids, malformed, missing_documents = [], [], []
    seen = set()

    for row in questions:
        question_id = row.get("question_id")
        if question_id in seen:
            duplicate_ids.append(question_id)
        seen.add(question_id)
        if not required.issubset(row) or not isinstance(row.get("expected_doc_ids"), list):
            malformed.append(question_id or "<missing question_id>")
            continue
        for doc_id in row["expected_doc_ids"]:
            if doc_id not in document_ids:
                missing_documents.append({"question_id": question_id, "doc_id": doc_id})

    return {
        "questions": len(questions),
        "raw_documents": len(document_ids),
        "duplicate_question_ids": duplicate_ids,
        "malformed_questions": malformed,
        "missing_expected_documents": missing_documents,
        "valid": not (duplicate_ids or malformed or missing_documents),
    }


def alignment_summary(report: dict, sample_size: int = 10) -> dict:
    """Keep console output useful while preserving full alignment details on disk."""
    return {
        "questions": report["questions"],
        "raw_documents": report["raw_documents"],
        "duplicate_question_ids": report["duplicate_question_ids"],
        "malformed_questions": report["malformed_questions"],
        "missing_expected_document_count": len(report["missing_expected_documents"]),
        "missing_expected_document_samples": report["missing_expected_documents"][:sample_size],
        "valid": report["valid"],
    }


def fully_aligned_questions(questions: list[dict], document_ids: set[str]) -> list[dict]:
    """Return only questions whose complete expected-document set is available."""
    return [
        row for row in questions
        if set(row["expected_doc_ids"]).issubset(document_ids)
    ]


def _result_doc_ids(results: list[dict]) -> list[str]:
    return [result["doc_id"] for result in results]


def retrieve_configurations(
    question: str, top_k: int, configurations: tuple[str, ...] = DEFAULT_CONFIGS
) -> dict[str, list[dict]]:
    """Run each retrieval configuration while avoiding duplicate dense searches."""
    from src.retrieval import reciprocal_rank_fusion, retrieve_bm25, retrieve_dense
    from src.reranking import rerank

    stages = {}
    dense = retrieve_dense(question, top_k)
    if "dense" in configurations:
        stages["dense"] = dense
    if "hybrid" in configurations or "reranked" in configurations:
        hybrid = reciprocal_rank_fusion([dense, retrieve_bm25(question, top_k)])
        if "hybrid" in configurations:
            stages["hybrid"] = hybrid
        if "reranked" in configurations:
            # Keep the full shortlist for fair Recall@10 / MRR scoring.
            stages["reranked"] = rerank(question, hybrid, top_k=len(hybrid))
    return stages


def _content_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9_./:-]+", text.lower()) if token not in STOP_WORDS}


def answer_fact_coverage(answer: str, answer_facts: list[str], minimum_overlap: float = 0.7) -> float:
    """Deterministic proxy for factual completeness against labelled answer facts.

    This is intentionally reported as a proxy, not as semantic correctness:
    paraphrases can require an LLM judge such as Ragas.
    """
    answer_tokens = _content_tokens(answer)
    if not answer_facts:
        return 0.0
    covered = 0
    for fact in answer_facts:
        fact_tokens = _content_tokens(fact)
        overlap = len(answer_tokens.intersection(fact_tokens)) / max(len(fact_tokens), 1)
        covered += overlap >= minimum_overlap
    return covered / len(answer_facts)


def context_token_support(answer: str, contexts: list[str]) -> float:
    """Lexical grounding diagnostic; use Ragas faithfulness for claim-level judging."""
    answer_tokens = _content_tokens(answer)
    context_tokens = _content_tokens(" ".join(contexts))
    if not answer_tokens:
        return 1.0
    return len(answer_tokens.intersection(context_tokens)) / len(answer_tokens)


def _mean_or_none(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def evaluate_retrieval(questions: list[dict], top_k: int, configurations: tuple[str, ...]) -> tuple[dict, list[dict]]:
    """Measure Recall@1/3/5/10 and MRR for each retrieval configuration."""
    per_question, scores = [], defaultdict(lambda: defaultdict(list))

    for number, row in enumerate(questions, start=1):
        print(f"[evaluation] Retrieval {number}/{len(questions)}: {row['question_id']}")
        stages = retrieve_configurations(row["question"], top_k, configurations)
        relevant = set(row["expected_doc_ids"])
        for name in configurations:
            results = stages[name]
            doc_ids = _result_doc_ids(results)
            record = {
                "question_id": row["question_id"],
                "configuration": name,
                "expected_doc_ids": row["expected_doc_ids"],
                "retrieved_doc_ids": doc_ids,
                "first_relevant_rank": first_relevant_rank(doc_ids, relevant),
            }
            for k in (1, 3, 5, 10):
                score = recall_at_k(doc_ids, relevant, k)
                scores[name][f"recall_at_{k}"].append(score)
                record[f"recall_at_{k}"] = score
            score = reciprocal_rank(doc_ids, relevant)
            scores[name]["mrr"].append(score)
            record["mrr"] = score
            per_question.append(record)

    summary = {
        name: {metric: _mean_or_none(values) for metric, values in metrics.items()}
        for name, metrics in scores.items()
    }
    return summary, per_question


def evaluate_answers(questions: list[dict], retrieval_records: list[dict], configuration: str, context_limit: int) -> tuple[dict, list[dict]]:
    """Generate answers and calculate deterministic answer-quality diagnostics."""
    from src.generator import generate_answer

    records, coverage_scores, support_scores = [], [], []
    for number, row in enumerate(questions, start=1):
        print(f"[evaluation] Answer {number}/{len(questions)}: {row['question_id']}")
        results = retrieve_configurations(
            row["question"], context_limit, (configuration,)
        )[configuration][:context_limit]
        generated = generate_answer(row["question"], results)
        coverage = answer_fact_coverage(generated["answer"], row["answer_facts"])
        support = context_token_support(generated["answer"], [item["text"] for item in results])
        coverage_scores.append(coverage)
        support_scores.append(support)
        records.append({
            "question_id": row["question_id"],
            "question": row["question"],
            "configuration": configuration,
            "answer": generated["answer"],
            "reference": row["gold_answer"],
            "answer_facts": row["answer_facts"],
            "retrieved_contexts": [item["text"] for item in results],
            "retrieved_doc_ids": _result_doc_ids(results),
            "answer_fact_coverage_proxy": coverage,
            "context_token_support_proxy": support,
        })
    return {
        "answer_fact_coverage_proxy": _mean_or_none(coverage_scores),
        "context_token_support_proxy": _mean_or_none(support_scores),
    }, records


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise RAG retrieval and answers.")
    parser.add_argument("--limit", type=int, default=None, help="Use the first N questions for a smoke test.")
    parser.add_argument("--top-k", type=int, default=10, help="Candidates per dense/BM25 retriever.")
    parser.add_argument("--configs", nargs="+", choices=DEFAULT_CONFIGS, default=list(DEFAULT_CONFIGS))
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--allow-partial-benchmark", action="store_true",
        help="Evaluate only questions whose complete ground-truth document set exists. "
             "Use only to diagnose a mismatched benchmark/corpus pair.",
    )
    parser.add_argument("--with-answers", action="store_true", help="Call Ollama and score answer proxies.")
    parser.add_argument("--answer-config", choices=DEFAULT_CONFIGS, default="reranked")
    parser.add_argument("--ragas-export", action="store_true", help="Write answer records in Ragas SingleTurnSample field format.")
    args = parser.parse_args()

    questions = load_questions()
    document_ids = {document["doc_id"] for document in load_documents()}
    alignment = validate_benchmark(questions, document_ids)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "alignment_report.json").write_text(
        json.dumps(alignment, indent=2), encoding="utf-8"
    )
    print(json.dumps(alignment_summary(alignment), indent=2))
    if not alignment["valid"]:
        if not args.allow_partial_benchmark:
            raise SystemExit(
                "Benchmark alignment failed. Details were saved to "
                f"{RESULTS_DIR / 'alignment_report.json'}. Correct labels/corpus before evaluation, "
                "or use --allow-partial-benchmark only for diagnosis."
            )
        questions = fully_aligned_questions(questions, document_ids)
        print(f"[evaluation] Diagnostic mode: using {len(questions)} fully aligned questions.")
    if args.validate_only:
        return

    selected = questions[:args.limit] if args.limit else questions
    retrieval_summary, retrieval_rows = evaluate_retrieval(selected, args.top_k, tuple(args.configs))
    summary = {"alignment": alignment, "retrieval": retrieval_summary, "questions_evaluated": len(selected)}
    write_jsonl(RESULTS_DIR / "retrieval_results.jsonl", retrieval_rows)

    if args.with_answers:
        answer_summary, answer_rows = evaluate_answers(selected, retrieval_rows, args.answer_config, context_limit=5)
        summary["answers"] = answer_summary
        write_jsonl(RESULTS_DIR / "answer_results.jsonl", answer_rows)
        if args.ragas_export:
            # Field names are directly compatible with Ragas SingleTurnSample.
            ragas_rows = [{key: row[key] for key in ("question", "answer", "retrieved_contexts", "reference")}
                          for row in answer_rows]
            write_jsonl(RESULTS_DIR / "ragas_samples.jsonl", ragas_rows)

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nEvaluation summary:")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
