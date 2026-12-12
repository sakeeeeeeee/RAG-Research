
import argparse
import json
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# ==========================================
# KONFIGURASI PROYEK
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNK_DIR = PROJECT_ROOT / "data" / "chunks"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536

BATCH_SIZE = 64

STRATEGIES = {
    "fixed_size": {
        "collection": "rag_fixed_size",
        "directory": "fixed_size",
    },
    "recursive_character": {
        "collection": "rag_recursive_character",
        "directory": "recursive_character",
    },
    "semantic": {
        "collection": "rag_semantic",
        "directory": "semantic",
    },
}

load_dotenv(PROJECT_ROOT / ".env", override=True)


# ==========================================
# MEMBACA HASIL CHUNKING
# ==========================================

def load_strategy_chunks(strategy: str):
    """Membaca seluruh file chunk JSON untuk satu strategi."""

    pattern = f"*_{strategy}.json"
    files = sorted(CHUNK_DIR.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"Tidak ditemukan file dengan pola {pattern}"
        )

    documents = []
    ids = []
    total_tokens = 0

    for file_path in files:

        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("strategy") != strategy:
            raise ValueError(
                f"Strategi tidak sesuai pada {file_path.name}"
            )

        for chunk in data.get("chunks", []):

            chunk_id = str(chunk["chunk_id"])
            chunk_text = chunk["text"].strip()

            if not chunk_text:
                raise ValueError(
                    f"Teks kosong ditemukan: {chunk_id}"
                )

            if chunk_id in ids:
                raise ValueError(
                    f"Chunk ID duplikat: {chunk_id}"
                )

            pages = chunk.get("page_numbers", [])

            metadata = {
                "document_id": str(chunk["document_id"]),
                "chunk_id": chunk_id,
                "source_file": str(chunk["source_file"]),
                "strategy": strategy,
                "chunk_index": int(chunk["chunk_index"]),
                "token_count": int(chunk["token_count"]),
                "page_numbers": ",".join(
                    str(page) for page in pages
                ),
                "page_start": int(chunk["page_start"]),
                "page_end": int(chunk["page_end"]),
                "source_char_start": int(
                    chunk["source_char_start"]
                ),
                "source_char_end": int(
                    chunk["source_char_end"]
                ),
            }

            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata,
                )
            )

            ids.append(chunk_id)
            total_tokens += metadata["token_count"]

    return files, documents, ids, total_tokens


# ==========================================
# PERSIAPAN SELURUH STRATEGI
# ==========================================

def prepare_all_strategies():

    prepared = {}

    for strategy in STRATEGIES:

        files, documents, ids, total_tokens = (
            load_strategy_chunks(strategy)
        )

        prepared[strategy] = {
            "files": files,
            "documents": documents,
            "ids": ids,
            "total_tokens": total_tokens,
        }

    return prepared


# ==========================================
# MODE DRY RUN
# ==========================================

def show_dry_run(prepared):

    print("\nPREVIEW PEMBANGUNAN CHROMADB")
    print("=" * 60)

    total_chunks = 0
    total_tokens = 0

    for strategy, config in STRATEGIES.items():

        info = prepared[strategy]

        chunk_count = len(info["documents"])

        print(f"\nStrategi       : {strategy}")
        print(f"Collection     : {config['collection']}")
        print(f"Jumlah dokumen : {len(info['files'])}")
        print(f"Jumlah chunks  : {chunk_count}")
        print(f"Total token    : {info['total_tokens']}")

        total_chunks += chunk_count
        total_tokens += info["total_tokens"]

    print("\n" + "=" * 60)
    print("TOTAL CHUNKS:", total_chunks)
    print("TOTAL TOKEN EMBEDDING:", total_tokens)
    print("MODEL:", EMBEDDING_MODEL)
    print("DIMENSI:", EMBEDDING_DIMENSION)
    print("MODE: DRY RUN - BELUM ADA API CALL")
    print("\nBelum ada embedding yang dikirim ke OpenAI.")


# ==========================================
# MEMBANGUN VECTOR DATABASE
# ==========================================

def build_vectorstore(prepared):

    api_key = __import__("os").getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY tidak ditemukan di file .env."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=EMBEDDING_DIMENSION,
        chunk_size=BATCH_SIZE,
    )

    for strategy, config in STRATEGIES.items():

        info = prepared[strategy]

        documents = info["documents"]
        ids = info["ids"]

        collection_name = config["collection"]

        persist_dir = (
            VECTORSTORE_DIR / config["directory"]
        )

        # Bangun ulang database strategi ini agar
        # tidak mencampurkan indeks lama dan baru.
        if persist_dir.exists():
            shutil.rmtree(persist_dir)

        persist_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("\n" + "=" * 60)
        print("MEMBANGUN:", collection_name)
        print("Jumlah chunks:", len(documents))

        vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(persist_dir),
            collection_configuration={
                "hnsw": {
                    "space": "cosine"
                }
            },
        )

        # Tambahkan dokumen secara bertahap.
        for start in range(0, len(documents), BATCH_SIZE):

            end = min(
                start + BATCH_SIZE,
                len(documents)
            )

            vector_store.add_documents(
                documents=documents[start:end],
                ids=ids[start:end],
            )

            print(
                f"Progress: {end}/{len(documents)} chunks"
            )

        stored_count = vector_store._collection.count()

        if stored_count != len(documents):
            raise RuntimeError(
                f"Jumlah data tidak sesuai pada {collection_name}. "
                f"Diharapkan {len(documents)}, tersimpan {stored_count}."
            )

        print("STATUS: BERHASIL")
        print("Collection:", collection_name)
        print("Data tersimpan:", stored_count)
        print("Lokasi:", persist_dir)

    print("\n" + "=" * 60)
    print("SEMUA VECTOR DATABASE BERHASIL DIBANGUN.")


# ==========================================
# PROGRAM UTAMA
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Membangun ChromaDB untuk penelitian RAG."
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Jalankan embedding dan bangun database.",
    )

    args = parser.parse_args()

    try:

        prepared = prepare_all_strategies()

        # Default hanya preview.
        if not args.execute:
            show_dry_run(prepared)
            return 0

        print("\nPERHATIAN:")
        print("Database pilot pada tiga folder strategi akan dibangun ulang.")
        print("Proses ini menggunakan API embedding dan kredit OpenAI.")

        build_vectorstore(prepared)

        return 0

    except Exception as error:

        print(
            f"\nERROR: {type(error).__name__}: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
