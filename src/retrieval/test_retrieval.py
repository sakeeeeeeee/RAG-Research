
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# ==========================================
# KONFIGURASI
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

EMBEDDING_MODEL = "text-embedding-3-small"

COLLECTIONS = {
    "fixed_size": {
        "name": "rag_fixed_size",
        "directory": "fixed_size",
    },
    "recursive_character": {
        "name": "rag_recursive_character",
        "directory": "recursive_character",
    },
    "semantic": {
        "name": "rag_semantic",
        "directory": "semantic",
    },
}

load_dotenv(PROJECT_ROOT / ".env", override=True)


# ==========================================
# MEMUAT VECTOR DATABASE
# ==========================================

def load_vectorstore(strategy):
    config = COLLECTIONS[strategy]

    persist_dir = (
        VECTORSTORE_DIR / config["directory"]
    )

    if not persist_dir.exists():
        raise FileNotFoundError(
            f"Database tidak ditemukan: {persist_dir}"
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=1536,
    )

    vectorstore = Chroma(
        collection_name=config["name"],
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    count = vectorstore._collection.count()

    if count == 0:
        raise ValueError(
            f"Collection {config['name']} masih kosong."
        )

    return vectorstore, count


# ==========================================
# PROSES RETRIEVAL
# ==========================================

def search_documents(
    query,
    strategy,
    k,
    document_id=None,
):
    vectorstore, total_vectors = load_vectorstore(
        strategy
    )

    metadata_filter = None

    if document_id:
        metadata_filter = {
            "document_id": document_id
        }

    results = vectorstore.similarity_search_with_score(
        query=query,
        k=k,
        filter=metadata_filter,
    )

    return results, total_vectors


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Pengujian Retrieval sistem RAG."
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Pertanyaan yang ingin dicari konteksnya.",
    )

    parser.add_argument(
        "--strategy",
        choices=list(COLLECTIONS.keys()),
        required=True,
    )

    parser.add_argument(
        "--document",
        default=None,
        help="Filter kode dokumen, contoh DOC01.",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        choices=[3, 5, 10],
    )

    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: API key tidak ditemukan.")
        return 1

    try:

        results, total_vectors = search_documents(
            query=args.query,
            strategy=args.strategy,
            k=args.k,
            document_id=args.document,
        )

        print("\n" + "=" * 60)
        print("HASIL RETRIEVAL")
        print("=" * 60)

        print("Pertanyaan:", args.query)
        print("Strategi:", args.strategy)
        print("Top-K:", args.k)
        print("Total vektor:", total_vectors)

        if args.document:
            print("Filter dokumen:", args.document)

        print("Hasil ditemukan:", len(results))

        for index, (doc, distance) in enumerate(
            results,
            start=1,
        ):

            metadata = doc.metadata

            print("\n" + "-" * 60)
            print(f"PERINGKAT: {index}")

            print("Document ID:", metadata.get("document_id"))
            print("Chunk ID:", metadata.get("chunk_id"))
            print("Halaman:", metadata.get("page_numbers"))
            print("Cosine distance:", round(distance, 6))
            print("Token:", metadata.get("token_count"))

            print("\nISI KONTEN:")
            print(doc.page_content[:1000])

        print("\n" + "=" * 60)
        print("RETRIEVAL SELESAI.")

        return 0

    except Exception as error:
        print(
            f"\nERROR: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())