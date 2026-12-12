
import json
import sys
from pathlib import Path
from datetime import datetime

from .rag_pipeline import run_rag


# ==========================================
# KONFIGURASI PENGUJIAN
# ==========================================

QUERY = (
    "Apa manfaat penerapan VLAN dalam meningkatkan "
    "keamanan dan kinerja jaringan komputer?"
)

DOCUMENT_ID = "DOC01"
TOP_K = 3

STRATEGIES = [
    "fixed_size",
    "recursive_character",
    "semantic",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "results" / "pilot_rag"


# ==========================================
# MENJALANKAN TIGA STRATEGI
# ==========================================

def compare_strategies():

    comparison_results = []

    print("\n" + "=" * 65)
    print("PERBANDINGAN TIGA STRATEGI RAG")
    print("=" * 65)

    print("Pertanyaan:", QUERY)
    print("Dokumen:", DOCUMENT_ID)
    print("Top-K:", TOP_K)

    for strategy in STRATEGIES:

        print("\n" + "=" * 65)
        print("MENJALANKAN STRATEGI:", strategy.upper())
        print("=" * 65)

        try:
            result = run_rag(
                query=QUERY,
                strategy=strategy,
                k=TOP_K,
                document_id=DOCUMENT_ID,
            )

            comparison_results.append({
                "strategy": strategy,
                "status": "success",
                "answer": result["answer"],
                "model": result["generation_model"],
                "usage": result["usage"],
                "response_time_seconds": (
                    result["response_time_seconds"]
                ),
                "contexts": [
                    {
                        "rank": context["rank"],
                        "chunk_id": context["chunk_id"],
                        "document_id": context["document_id"],
                        "page_numbers": context["page_numbers"],
                        "cosine_distance": (
                            context["cosine_distance"]
                        ),
                    }
                    for context in result["retrieved_contexts"]
                ],
            })

        except Exception as error:

            print(
                f"ERROR pada {strategy}: "
                f"{type(error).__name__}: {error}"
            )

            comparison_results.append({
                "strategy": strategy,
                "status": "failed",
                "error": str(error),
            })

    return comparison_results


# ==========================================
# MEMBUAT RINGKASAN PERBANDINGAN
# ==========================================

def show_comparison(results):

    print("\n\n" + "=" * 85)
    print("RINGKASAN PERBANDINGAN")
    print("=" * 85)

    print(
        f"{'STRATEGI':<25}"
        f"{'INPUT':>10}"
        f"{'OUTPUT':>10}"
        f"{'TOTAL':>10}"
        f"{'WAKTU':>12}"
    )

    print("-" * 85)

    for item in results:

        if item["status"] != "success":
            print(f"{item['strategy']:<25} GAGAL")
            continue

        usage = item["usage"]

        print(
            f"{item['strategy']:<25}"
            f"{usage['input_tokens']:>10}"
            f"{usage['output_tokens']:>10}"
            f"{usage['total_tokens']:>10}"
            f"{item['response_time_seconds']:>11.2f}s"
        )

    print("\n" + "=" * 85)

    for item in results:

        if item["status"] != "success":
            continue

        print("\nSTRATEGI:", item["strategy"].upper())
        print("JAWABAN:")
        print(item["answer"])

        print("\nKONTEKS YANG DITEMUKAN:")

        for context in item["contexts"]:
            print(
                f"- Rank {context['rank']} | "
                f"{context['chunk_id']} | "
                f"Halaman {context['page_numbers']} | "
                f"Distance: {context['cosine_distance']:.6f}"
            )


# ==========================================
# MENYIMPAN HASIL PERBANDINGAN
# ==========================================

def save_comparison(results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    successful = sum(
        1 for item in results
        if item["status"] == "success"
    )

    comparison = {
        "timestamp": datetime.now().isoformat(),
        "document_id": DOCUMENT_ID,
        "query": QUERY,
        "top_k": TOP_K,
        "generation_model": "gpt-6-luna",
        "embedding_model": "text-embedding-3-small",
        "temperature": 0,
        "total_strategies": len(STRATEGIES),
        "successful_strategies": successful,
        "results": results,
    }

    filename = (
        f"comparison_DOC01_k{TOP_K}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )

    output_path = OUTPUT_DIR / filename

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            comparison,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nHASIL PERBANDINGAN DISIMPAN:")
    print(output_path)

    return successful


# ==========================================
# MAIN
# ==========================================

def main():

    try:

        results = compare_strategies()

        show_comparison(results)

        successful = save_comparison(results)

        print("\n" + "=" * 65)

        if successful == 3:
            print("SEMUA STRATEGI BERHASIL DIUJI.")
        else:
            print(
                f"{successful}/3 strategi berhasil. "
                "Periksa pesan error di atas."
            )

        print("=" * 65)

        return 0 if successful == 3 else 1

    except Exception as error:

        print(
            f"ERROR: {type(error).__name__}: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
