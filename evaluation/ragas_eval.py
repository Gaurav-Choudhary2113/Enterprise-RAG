"""Run Ragas faithfulness and answer-correctness scoring through Ollama's OpenAI API.

First generate samples with::

    python -m evaluation.evaluate --limit 20 --with-answers --ragas-export

Then score them (use a normal instruction-following model as the judge)::

    python -m evaluation.ragas_eval --model qwen3:8b
"""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from src.config import PROJECT_ROOT

DEFAULT_INPUT = PROJECT_ROOT / "evaluation" / "results" / "ragas_samples.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results" / "ragas_scores.json"


async def score_samples(samples: list[dict], model: str) -> list[dict]:
    """Score each answer against its contexts and benchmark reference with Ragas.

    Faithfulness asks whether answer claims are supported by retrieved context.
    Answer correctness compares the answer with the labelled reference answer.
    """
    try:
        from openai import AsyncOpenAI
        from ragas.dataset_schema import SingleTurnSample
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics import Faithfulness
        from ragas.metrics.collections import AnswerCorrectness
    except ImportError as error:
        raise SystemExit("Install evaluation dependencies with `pip install -r requirements.txt`.") from error

    client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    judge_llm = llm_factory(model, client=client, max_tokens=8192)
    judge_embeddings = embedding_factory("openai", model="nomic-embed-text", client=client)
    faithfulness = Faithfulness(llm=judge_llm)
    correctness = AnswerCorrectness(llm=judge_llm, embeddings=judge_embeddings)

    scores = []
    for number, row in enumerate(samples, start=1):
        print(f"[ragas] {number}/{len(samples)}")
        sample = SingleTurnSample(
            user_input=row["question"],
            response=row["answer"],
            retrieved_contexts=row["retrieved_contexts"],
            reference=row["reference"],
        )
        faithfulness_result = await faithfulness.single_turn_ascore(sample)
        correctness_result = await correctness.ascore(
            user_input=row["question"],
            response=row["answer"],
            reference=row["reference"],
        )
        scores.append({
            "question": row["question"],
            "faithfulness": faithfulness_result,
            "answer_correctness": correctness_result.value,
        })
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score RAG answers with Ragas via a local Ollama judge.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", required=True, help="Ollama judge model, e.g. qwen3:8b")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Ragas sample file not found: {args.input}")
    samples = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    if not samples:
        raise SystemExit("Ragas sample file is empty.")

    rows = asyncio.run(score_samples(samples, args.model))
    summary = {
        "samples": len(rows),
        "faithfulness": round(mean(row["faithfulness"] for row in rows), 4),
        "answer_correctness": round(mean(row["answer_correctness"] for row in rows), 4),
        "per_question": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
