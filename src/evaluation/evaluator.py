"""Evaluate one saved RAG result against a curated ground-truth dataset.

The module calculates:
- ROUGE-1, ROUGE-2, and ROUGE-L recall
- sentence-level BLEU-4
- BERTScore precision, recall, and F1
- RAGAS faithfulness, answer relevancy, context precision, and context recall

Run from the project root:
    python -m src.evaluation.evaluator --result results/pilot_rag/<result>.json

Ground-truth CSV columns:
    question_id,document_id,query,ground_truth

Only `query` and `ground_truth` are mandatory. `question_id` and `document_id`
are optional matching fields. Exact query text is used for matching after
whitespace normalization; an ambiguous match is rejected rather than guessed.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "evaluation" / "ground_truth.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation"

VALID_STRATEGIES = {
    "fixed_size",
    "recursive_character",
    "semantic",
}


def normalize_text(value: str) -> str:
    """Normalize whitespace for robust, but still exact, text matching."""
    return " ".join(value.strip().split()).casefold()


def load_ground_truth(dataset_path: Path) -> list[dict[str, str]]:
    """Read the evaluation dataset from a UTF-8 CSV file."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset ground truth tidak ditemukan: {dataset_path}\n"
            "Buat file data/evaluation/ground_truth.csv dan isi pasangan "
            "pertanyaan serta jawaban acuannya terlebih dahulu."
        )

    rows: list[dict[str, str]] = []
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"query", "ground_truth"}
        actual_columns = set(reader.fieldnames or [])
        missing = required_columns - actual_columns
        if missing:
            raise ValueError(
                "Kolom wajib pada ground_truth.csv belum lengkap: "
                + ", ".join(sorted(missing))
            )

        for line_number, raw_row in enumerate(reader, start=2):
            row = {
                key: (value or "").strip()
                for key, value in raw_row.items()
                if key is not None
            }
            if not row.get("query") and not row.get("ground_truth"):
                continue
            if not row.get("query") or not row.get("ground_truth"):
                raise ValueError(
                    f"Baris {line_number} harus memiliki query dan ground_truth."
                )
            rows.append(row)

    if not rows:
        raise ValueError(
            "Dataset ground truth masih kosong. Isi minimal satu pasangan "
            "query dan ground_truth sebelum menjalankan evaluasi."
        )

    return rows


def match_ground_truth(
    result: dict[str, Any],
    dataset_rows: list[dict[str, str]],
) -> dict[str, str]:
    """Match one saved RAG result to exactly one ground-truth row."""
    result_question_id = str(
        result.get("question_id") or result.get("query_id") or ""
    ).strip()
    result_query = str(result.get("query") or "").strip()
    result_document_id = str(
        result.get("document_filter") or result.get("document_id") or ""
    ).strip()

    candidates = dataset_rows

    if result_question_id:
        by_id = [
            row for row in candidates
            if row.get("question_id", "").strip() == result_question_id
        ]
        if by_id:
            candidates = by_id

    if result_query:
        normalized_query = normalize_text(result_query)
        candidates = [
            row for row in candidates
            if normalize_text(row.get("query", "")) == normalized_query
        ]
    else:
        raise ValueError("Hasil RAG tidak memiliki field 'query'.")

    if result_document_id:
        matching_document = [
            row for row in candidates
            if row.get("document_id", "").strip() == result_document_id
        ]
        if matching_document:
            candidates = matching_document

    if len(candidates) == 0:
        raise ValueError(
            "Ground truth tidak ditemukan untuk pertanyaan pada file hasil. "
            "Periksa kesamaan teks query dan document_id di CSV."
        )

    if len(candidates) > 1:
        ids = [row.get("question_id", "(tanpa ID)") for row in candidates]
        raise ValueError(
            "Ditemukan lebih dari satu ground truth yang cocok. Tambahkan "
            "question_id yang unik atau document_id yang tepat. Kandidat: "
            + ", ".join(ids)
        )

    return candidates[0]


def extract_context_texts(result: dict[str, Any]) -> list[str]:
    """Extract plain text from the retrieved-context records in RAG logs."""
    raw_contexts = result.get("retrieved_contexts")
    if not isinstance(raw_contexts, list) or not raw_contexts:
        raise ValueError(
            "Field 'retrieved_contexts' kosong atau tidak ditemukan pada hasil RAG."
        )

    contexts: list[str] = []
    for index, item in enumerate(raw_contexts, start=1):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        else:
            text = ""

        if not text:
            raise ValueError(
                f"Teks retrieved context urutan {index} kosong atau tidak valid."
            )
        contexts.append(text)

    return contexts


def calculate_rouge_and_bleu(
    answer: str,
    reference: str,
) -> dict[str, float]:
    """Calculate ROUGE recall variants and smoothed sentence BLEU-4."""
    try:
        from rouge_score import rouge_scorer
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    except ImportError as error:
        raise ImportError(
            "Dependensi ROUGE/BLEU belum tersedia. Jalankan: "
            "pip install -r requirements-evaluation.txt"
        ) from error

    rouge = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=False,
    )
    rouge_result = rouge.score(reference, answer)

    def tokenize(text: str) -> list[str]:
        # Tokenizer sederhana berbasis Unicode agar tidak membutuhkan
        # unduhan punkt dari NLTK dan tetap dapat memproses bahasa Indonesia.
        return re.findall(r"\w+|[^\w\s]", text.casefold(), flags=re.UNICODE)

    reference_tokens = tokenize(reference)
    answer_tokens = tokenize(answer)
    if not reference_tokens or not answer_tokens:
        raise ValueError("Jawaban dan ground truth harus mengandung token teks.")

    bleu4 = sentence_bleu(
        [reference_tokens],
        answer_tokens,
        weights=(0.25, 0.25, 0.25, 0.25),
        smoothing_function=SmoothingFunction().method1,
    )

    return {
        "rouge1_recall": float(rouge_result["rouge1"].recall),
        "rouge2_recall": float(rouge_result["rouge2"].recall),
        "rougeL_recall": float(rouge_result["rougeL"].recall),
        "bleu4": float(bleu4),
    }


def calculate_bertscore(answer: str, reference: str) -> dict[str, Any]:
    """Calculate multilingual BERTScore for Indonesian answer text."""
    try:
        from bert_score import score as bert_score
    except ImportError as error:
        raise ImportError(
            "Dependensi BERTScore belum tersedia. Jalankan: "
            "pip install -r requirements-evaluation.txt"
        ) from error

    model_type = os.getenv(
        "BERTSCORE_MODEL",
        "bert-base-multilingual-cased",
    )
    device = os.getenv("BERTSCORE_DEVICE") or None

    precision, recall, f1 = bert_score(
        cands=[answer],
        refs=[reference],
        lang="id",
        model_type=model_type,
        verbose=False,
        batch_size=4,
        device=device,
        rescale_with_baseline=False,
    )

    return {
        "bertscore_precision": float(precision[0].item()),
        "bertscore_recall": float(recall[0].item()),
        "bertscore_f1": float(f1[0].item()),
        "model": model_type,
        "language": "id",
        "rescale_with_baseline": False,
    }



async def _calculate_ragas_async(
    query: str,
    answer: str,
    contexts: list[str],
    reference: str,
) -> dict[str, Any]:
    """
    Menjalankan empat metrik RAGAS menggunakan satu event loop.
    Batas token evaluator dinaikkan menjadi minimal 8192.
    """

    try:
        from openai import AsyncOpenAI
        from ragas.embeddings.base import embedding_factory
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )

    except ImportError as error:
        raise ImportError(
            "Dependensi RAGAS belum tersedia atau API tidak sesuai. "
            "Periksa instalasi requirements-evaluation.txt."
        ) from error

    # API configuration
    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY tidak ditemukan. "
            "Periksa konfigurasi .env."
        )

    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    evaluator_model = os.getenv(
        "RAGAS_EVALUATOR_MODEL",
        "gpt-6-luna"
    )

    embedding_model = os.getenv(
        "RAGAS_EMBEDDING_MODEL",
        "text-embedding-3-small"
    )

    # Token configuration
    try:
        configured_tokens = int(
            os.getenv("RAGAS_EVALUATOR_MAX_TOKENS", "8192")
        )
    except ValueError as error:
        raise ValueError(
            "RAGAS_EVALUATOR_MAX_TOKENS harus berupa angka."
        ) from error

    # Pastikan token minimal 8192 meskipun .env masih berisi 4096.
    evaluator_max_tokens = max(8192, configured_tokens)

    print(f"Model evaluator : {evaluator_model}")
    print(f"Max output token: {evaluator_max_tokens}")

    # Initialize asynchronous API client
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=180.0,
        max_retries=2,
    )

    try:
        # Initialize RAGAS LLM
        llm = llm_factory(
            evaluator_model,
            provider="openai",
            client=client,
            max_tokens=evaluator_max_tokens,
        )

        # Initialize embedding model
        embeddings = embedding_factory(
            "openai",
            model=embedding_model,
            client=client,
        )

        # Initialize four evaluation metrics
        metrics = {
            "faithfulness": Faithfulness(
                llm=llm
            ),

            "answer_relevancy": AnswerRelevancy(
                llm=llm,
                embeddings=embeddings,
            ),

            "context_precision": ContextPrecision(
                llm=llm
            ),

            "context_recall": ContextRecall(
                llm=llm
            ),
        }

        # Input data for each metric
        metric_inputs = {
            "faithfulness": {
                "user_input": query,
                "response": answer,
                "retrieved_contexts": contexts,
            },

            "answer_relevancy": {
                "user_input": query,
                "response": answer,
            },

            "context_precision": {
                "user_input": query,
                "reference": reference,
                "retrieved_contexts": contexts,
            },

            "context_recall": {
                "user_input": query,
                "reference": reference,
                "retrieved_contexts": contexts,
            },
        }

        scores = {}

        # Execute metrics sequentially in one event loop
        for metric_name, metric in metrics.items():

            print(
                f"\nMenghitung RAGAS: {metric_name}..."
            )

            try:
                score_result = await metric.ascore(
                    **metric_inputs[metric_name]
                )

                score_value = getattr(
                    score_result,
                    "value",
                    score_result,
                )

                scores[metric_name] = float(score_value)

                print(
                    f"Berhasil: {metric_name} = "
                    f"{scores[metric_name]:.6f}"
                )

            except Exception as error:
                raise RuntimeError(
                    f"Gagal menghitung RAGAS '{metric_name}'. "
                    f"Error: {type(error).__name__}: {error}. "
                    f"Model: {evaluator_model}. "
                    f"Max tokens: {evaluator_max_tokens}."
                ) from error

        # Evaluation metadata
        scores["evaluator_model"] = evaluator_model
        scores["embedding_model"] = embedding_model
        scores["evaluator_max_tokens"] = evaluator_max_tokens

        return scores

    finally:
        await client.close()



def calculate_ragas(
    query: str,
    answer: str,
    contexts: list[str],
    reference: str,
) -> dict[str, Any]:
    """Synchronous CLI wrapper for the single-loop asynchronous RAGAS run."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            _calculate_ragas_async(
                query=query,
                answer=answer,
                contexts=contexts,
                reference=reference,
            )
        )

    raise RuntimeError(
        "calculate_ragas() dipanggil saat event loop sudah aktif. "
        "Jalankan evaluator melalui CLI (python -m src.evaluation.evaluator) "
        "atau gunakan _calculate_ragas_async() dengan await."
    )


def get_package_version(package_name: str) -> str | None:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return None


def evaluate_result(
    result_path: Path,
    dataset_path: Path = DEFAULT_DATASET,
    output_path: Path | None = None,
    include_ragas: bool = True,
) -> Path:
    """Evaluate a single saved RAG result JSON and save an enriched JSON."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)

    if not result_path.exists():
        raise FileNotFoundError(f"File hasil RAG tidak ditemukan: {result_path}")

    with result_path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    if not isinstance(result, dict):
        raise ValueError("File hasil RAG harus berisi objek JSON.")

    strategy = str(result.get("strategy", "")).strip()
    if strategy and strategy not in VALID_STRATEGIES:
        raise ValueError(f"Strategi chunking tidak dikenal: {strategy}")

    query = str(result.get("query", "")).strip()
    answer = str(result.get("answer", "")).strip()
    if not query or not answer:
        raise ValueError("File hasil RAG harus berisi query dan answer yang tidak kosong.")

    rows = load_ground_truth(dataset_path)
    reference_row = match_ground_truth(result, rows)
    reference = reference_row["ground_truth"].strip()
    contexts = extract_context_texts(result)

    print("Menghitung ROUGE dan BLEU...")
    text_scores = calculate_rouge_and_bleu(answer, reference)

    print("Menghitung BERTScore (model dapat diunduh pada proses pertama)...")
    bert_scores = calculate_bertscore(answer, reference)

    ragas_scores: dict[str, Any] | None = None
    if include_ragas:
        print("Menghitung empat metrik RAGAS (menggunakan API evaluator)...")
        ragas_scores = calculate_ragas(
            query=query,
            answer=answer,
            contexts=contexts,
            reference=reference,
        )

    metric_scores: dict[str, Any] = {
        **text_scores,
        "bertscore_precision": bert_scores["bertscore_precision"],
        "bertscore_recall": bert_scores["bertscore_recall"],
        "bertscore_f1": bert_scores["bertscore_f1"],
    }
    if ragas_scores:
        metric_scores.update({
            key: value
            for key, value in ragas_scores.items()
            if key in {
                "faithfulness",
                "answer_relevancy",
                "context_precision",
                "context_recall",
            }
        })

    evaluation = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "question_id": reference_row.get("question_id", ""),
        "ground_truth": reference,
        "metric_scores": metric_scores,
        "metric_configuration": {
            "rouge": "ROUGE-1/2/L recall; stemming disabled",
            "bleu": "sentence BLEU-4; NLTK method1 smoothing",
            "bertscore": {
                "model": bert_scores["model"],
                "language": bert_scores["language"],
                "rescale_with_baseline": bert_scores["rescale_with_baseline"],
            },
            "ragas": {
                "api": "collections",
                "version": get_package_version("ragas"),
                "evaluator_model": (
                    ragas_scores.get("evaluator_model") if ragas_scores else None
                ),
                "embedding_model": (
                    ragas_scores.get("embedding_model") if ragas_scores else None
                ),
                "included": include_ragas,
            },
        },
        "package_versions": {
            "rouge-score": get_package_version("rouge-score"),
            "nltk": get_package_version("nltk"),
            "bert-score": get_package_version("bert-score"),
            "ragas": get_package_version("ragas"),
        },
    }

    enriched_result = dict(result)
    enriched_result["evaluation"] = evaluation

    if output_path is None:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DEFAULT_OUTPUT_DIR / f"{result_path.stem}_evaluated.json"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(enriched_result, file, ensure_ascii=False, indent=2)

    print("\nEVALUASI SELESAI")
    print("=" * 58)
    for metric_name, metric_value in metric_scores.items():
        print(f"{metric_name:<24}: {metric_value:.6f}")
    print("=" * 58)
    print(f"File evaluasi disimpan: {output_path}")

    return output_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluasi satu hasil RAG dengan ROUGE, BLEU, BERTScore, dan RAGAS."
    )
    parser.add_argument(
        "--result",
        required=True,
        help="Path JSON hasil RAG dari results/pilot_rag atau folder hasil eksperimen.",
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path CSV pasangan query dan ground truth.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path output JSON (opsional). Default: results/evaluation/.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Lewati RAGAS untuk uji awal; metrik ROUGE, BLEU, dan BERTScore tetap dihitung.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    result_path = Path(args.result)
    if not result_path.is_absolute():
        result_path = PROJECT_ROOT / result_path

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    output_path = Path(args.output) if args.output else None
    if output_path is not None and not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    try:
        evaluate_result(
            result_path=result_path,
            dataset_path=dataset_path,
            output_path=output_path,
            include_ragas=not args.skip_ragas,
        )
        return 0
    except Exception as error:
        print(
            f"\nEVALUATION ERROR: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
