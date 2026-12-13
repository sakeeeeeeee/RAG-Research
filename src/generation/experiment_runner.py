
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time

from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.evaluation.evaluator import evaluate_result

from src.generation.rag_pipeline import (
    PROJECT_ROOT,
    create_prompt,
    generate_answer,
    initialize_clients,
    load_vectorstore,
    retrieve_context,
)


# ==================================================
# CONFIGURATION
# ==================================================

DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "evaluation" / "ground_truth.csv"
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "experiments_full25"
)

STRATEGIES = (
    "fixed_size",
    "recursive_character",
    "semantic",
)

TOP_K_VALUES = (3, 5, 10)
EXPERIMENT_CORPUS = "full25"


# Mapping sembilan skenario sesuai Bab III.

SCENARIO_CODES = {
    ("fixed_size", 3): "S1",
    ("fixed_size", 5): "S2",
    ("fixed_size", 10): "S3",

    ("recursive_character", 3): "S4",
    ("recursive_character", 5): "S5",
    ("recursive_character", 10): "S6",

    ("semantic", 3): "S7",
    ("semantic", 5): "S8",
    ("semantic", 10): "S9",
}


# ==================================================
# LOAD QUERY SET
# ==================================================

def load_query_dataset(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}"
        )

    required = {
        "question_id",
        "document_id",
        "query",
        "ground_truth",
    }

    rows = []
    seen_ids = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        missing = required - columns

        if missing:
            raise ValueError(
                "Kolom dataset belum lengkap: "
                + ", ".join(sorted(missing))
            )

        for line_number, raw in enumerate(reader, start=2):

            row = {
                key: (value or "").strip()
                for key, value in raw.items()
                if key
            }

            if not any(row.values()):
                continue

            for field in required:

                if not row.get(field):
                    raise ValueError(
                        f"Baris {line_number}: "
                        f"kolom {field} kosong."
                    )

            question_id = row["question_id"]

            if question_id in seen_ids:
                raise ValueError(
                    f"question_id duplikat: {question_id}"
                )

            seen_ids.add(question_id)

            rows.append(row)

    if not rows:
        raise ValueError(
            "Query set masih kosong."
        )

    return rows


# ==================================================
# FILE UTILITIES
# ==================================================

def safe_filename(value: str) -> str:

    cleaned = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        value.strip(),
    )

    return cleaned.strip("_") or "QUESTION"


def get_cached_query_embedding(cache, embeddings, strategy: str, query: str):
    """Reuse one query vector across Top-K values within a strategy."""
    key = (strategy, query)
    if key not in cache:
        cache[key] = embeddings.embed_query(query)
    return cache[key]


def write_json(path: Path, data: dict[str, Any]):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


# ==================================================
# CHECK EXISTING EVALUATION
# ==================================================

def has_all_ragas_scores(path: Path) -> bool:

    try:

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        metrics = (
            data.get("evaluation", {})
            .get("metric_scores", {})
        )

        required = {
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        }

        return required.issubset(metrics)

    except (OSError, json.JSONDecodeError):

        return False


# ==================================================
# CREATE EXPERIMENT SUMMARY
# ==================================================

def build_summary(output_dir: Path):

    evaluated_dir = output_dir / "evaluated"

    summary_path = (
        output_dir / "experiment_summary.csv"
    )

    fields = [
        "question_id",
        "document_id",
        "scenario_id",
        "strategy",
        "top_k",
        "response_time_seconds",
        "rouge1_recall",
        "rouge2_recall",
        "rougeL_recall",
        "bleu4",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]

    metric_fields = fields[6:]

    rows = []

    if evaluated_dir.exists():

        for path in sorted(
            evaluated_dir.glob("*_evaluated.json")
        ):

            try:

                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                evaluation = data.get(
                    "evaluation", {}
                )

                metrics = evaluation.get(
                    "metric_scores", {}
                )

                row = {
                    "question_id": data.get(
                        "question_id", ""
                    ),
                    "document_id": data.get(
                        "document_id", ""
                    ),
                    "scenario_id": data.get(
                        "scenario_id", ""
                    ),
                    "strategy": data.get(
                        "strategy", ""
                    ),
                    "top_k": data.get(
                        "top_k", ""
                    ),
                    "response_time_seconds": data.get(
                        "response_time_seconds", ""
                    ),
                }

                row.update({
                    key: metrics.get(key, "")
                    for key in metric_fields
                })

                rows.append(row)

            except (OSError, json.JSONDecodeError) as error:

                print(
                    f"Peringatan membaca {path.name}: {error}"
                )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with summary_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)

    return summary_path


# ==================================================
# MAIN EXPERIMENT RUNNER
# ==================================================

def run_experiments(args):

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False,
    )

    dataset_path = Path(args.dataset)

    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    output_dir = Path(args.output_dir)

    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    rows = load_query_dataset(dataset_path)

    # Limit untuk pengujian awal.

    if args.limit is not None:

        if args.limit < 1:
            raise ValueError(
                "--limit minimal 1."
            )

        rows = rows[:args.limit]

    strategies = args.strategies
    top_k_values = args.top_k

    # Membuat seluruh kombinasi eksperimen.

    jobs = []

    for row in rows:

        for strategy in strategies:

            for k in top_k_values:

                scenario = SCENARIO_CODES[
                    (strategy, k)
                ]

                jobs.append((
                    row,
                    strategy,
                    k,
                    scenario,
                ))

    # Preview konfigurasi.

    print("\n" + "=" * 65)
    print("RANCANGAN EKSPERIMEN RAG")
    print("=" * 65)

    print("Jumlah pertanyaan :", len(rows))
    print("Strategi          :", strategies)
    print("Nilai Top-K       :", top_k_values)
    print("Total kombinasi   :", len(jobs))

    print(
        "Evaluasi RAGAS    :",
        "Tidak" if args.skip_ragas else "Ya",
    )

    print("Retrieval filter  : Tidak")
    print("Sumber retrieval  : Seluruh korpus")

    if len(rows) != 75 and args.limit is None:

        print(
            "\nPERINGATAN: Bab III menetapkan "
            "75 pertanyaan."
        )

        print(
            f"Dataset sekarang berisi {len(rows)} "
            f"pertanyaan."
        )

        print(
            "Eksperimen utama belum lengkap."
        )

    # Dry run: tidak ada API call.

    if args.dry_run:

        print("\nDAFTAR SKENARIO:")

        for row, strategy, k, scenario in jobs:

            print(
                f"{scenario} | "
                f"{row['question_id']} | "
                f"{strategy} | k={k}"
            )

        print("\nDRY RUN SELESAI.")

        return 0

    # Folder hasil.

    raw_dir = output_dir / "raw"

    evaluated_dir = output_dir / "evaluated"

    raw_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    evaluated_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Inisialisasi API hanya sekali.

    client, embeddings = initialize_clients()

    vectorstores = {}
    query_embedding_cache = {}

    errors = []

    successful = 0
    skipped = 0
    failed = 0

    try:

        # Load vector store per strategi.

        for strategy in strategies:

            print(
                f"\nMemuat vector store: {strategy}"
            )

            vectorstores[strategy] = load_vectorstore(
                strategy,
                embeddings,
                corpus=EXPERIMENT_CORPUS,
            )

        # Jalankan eksperimen.

        for index, job in enumerate(jobs, start=1):

            row, strategy, k, scenario = job

            question_id = row["question_id"]

            filename = (
                f"{safe_filename(question_id)}_"
                f"{scenario}_"
                f"{strategy}_k{k}"
            )

            raw_path = (
                raw_dir / f"{filename}.json"
            )

            evaluated_path = (
                evaluated_dir
                / f"{filename}_evaluated.json"
            )

            print("\n" + "=" * 65)

            print(
                f"PROGRES: {index}/{len(jobs)}"
            )

            print(
                f"Pertanyaan : {question_id}"
            )

            print(
                f"Skenario   : {scenario}"
            )

            print(
                f"Strategi   : {strategy}"
            )

            print(
                f"Top-K      : {k}"
            )

            # Hindari pengulangan hasil yang sudah selesai.

            if (
                evaluated_path.exists()
                and not args.overwrite
            ):

                if (
                    args.skip_ragas
                    or has_all_ragas_scores(
                        evaluated_path
                    )
                ):

                    print(
                        "DILEWATI: hasil evaluasi sudah tersedia."
                    )

                    skipped += 1
                    continue

            try:

                # Gunakan hasil mentah lama jika tersedia.

                if (
                    raw_path.exists()
                    and not args.overwrite
                ):

                    print(
                        "Menggunakan hasil RAG yang sudah tersedia."
                    )

                else:

                    start_time = time.perf_counter()

                    # RETRIEVAL
                    #
                    # document_id tidak digunakan sebagai filter.
                    # Seluruh korpus tetap dapat dicari.

                    query_embedding = get_cached_query_embedding(
                        query_embedding_cache,
                        embeddings,
                        strategy,
                        row["query"],
                    )

                    contexts = retrieve_context(
                        vectorstore=vectorstores[strategy],
                        query=row["query"],
                        k=k,
                        document_id=None,
                        query_embedding=query_embedding,
                    )

                    if not contexts:

                        raise RuntimeError(
                            "Retriever tidak menemukan konteks."
                        )

                    # PROMPT

                    system_prompt, user_prompt = create_prompt(
                        row["query"],
                        contexts,
                    )

                    # GENERATION

                    generation = generate_answer(
                        client=client,
                        query=row["query"],
                        contexts=contexts,
                    )

                    response_time = round(
                        time.perf_counter() - start_time,
                        3,
                    )

                    # SIMPAN RAW RESULT

                    result = {

                        "timestamp": datetime.now().isoformat(),

                        "experiment_id": "FULL_FACTORIAL_3x3",

                        "corpus_id": EXPERIMENT_CORPUS,

                        "scenario_id": scenario,

                        "question_id": question_id,

                        "document_id": row["document_id"],

                        "question_type": row.get(
                            "question_type", ""
                        ),

                        "query": row["query"],

                        "strategy": strategy,

                        "top_k": k,

                        "document_filter": None,

                        "embedding_model": "text-embedding-3-small",

                        "generation_model": generation["model"],

                        "temperature": 0,

                        "answer": generation["answer"],

                        "prompt": {
                            "system": system_prompt,
                            "user": user_prompt,
                        },

                        "retrieved_contexts": contexts,

                        "usage": generation["usage"],

                        "response_time_seconds": response_time,
                    }

                    write_json(
                        raw_path,
                        result,
                    )

                    print(
                        "Hasil RAG disimpan:",
                        raw_path,
                    )

                # EVALUATION

                if (
                    not evaluated_path.exists()
                    or args.overwrite
                    or (
                        not args.skip_ragas
                        and not has_all_ragas_scores(
                            evaluated_path
                        )
                    )
                ):

                    evaluate_result(
                        result_path=raw_path,
                        dataset_path=dataset_path,
                        output_path=evaluated_path,
                        include_ragas=not args.skip_ragas,
                    )

                else:

                    print(
                        "Evaluasi sudah tersedia."
                    )

                successful += 1

            except Exception as error:

                failed += 1

                error_text = (
                    f"{type(error).__name__}: {error}"
                )

                print(
                    "GAGAL:",
                    error_text,
                    file=sys.stderr,
                )

                errors.append({

                    "question_id": question_id,

                    "scenario_id": scenario,

                    "strategy": strategy,

                    "top_k": str(k),

                    "error": error_text,
                })

    finally:

        client.close()

    # Buat ringkasan.

    summary_path = build_summary(
        output_dir
    )

    # Simpan daftar kegagalan.

    if errors:

        error_path = (
            output_dir / "experiment_errors.csv"
        )

        with error_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "question_id",
                    "scenario_id",
                    "strategy",
                    "top_k",
                    "error",
                ],
            )

            writer.writeheader()
            writer.writerows(errors)

        print(
            "File daftar error:",
            error_path,
        )

    # FINAL REPORT

    print("\n" + "=" * 65)

    print("EKSEKUSI EKSPERIMEN SELESAI")

    print("Berhasil :", successful)
    print("Dilewati :", skipped)
    print("Gagal    :", failed)

    print("Ringkasan:", summary_path)

    print("=" * 65)

    return 0 if failed == 0 else 1


# ==================================================
# ARGUMENT PARSER
# ==================================================

def build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "RAG Full Factorial Experiment Runner "
            "3 Chunking x 3 Top-K."
        )
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
    )

    parser.add_argument(
        "--top-k",
        nargs="+",
        type=int,
        choices=TOP_K_VALUES,
        default=list(TOP_K_VALUES),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Batasi jumlah pertanyaan untuk pengujian awal.",
    )

    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Lewati empat metrik RAGAS.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Jalankan ulang hasil yang sudah tersedia.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview tanpa menjalankan API.",
    )

    return parser


# ==================================================
# MAIN
# ==================================================

def main():

    parser = build_parser()

    args = parser.parse_args()

    try:

        return run_experiments(args)

    except Exception as error:

        print(
            f"\nEXPERIMENT ERROR: "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
