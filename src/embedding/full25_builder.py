"""Safe, resumable builder for the audited full25 chunk corpus."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.embedding.vectorstore_manifest import (
    CORPUS_ID,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    EXPECTED_DOCUMENT_IDS,
    SCHEMA_VERSION,
    STRATEGIES,
    atomic_write_json,
    embedding_identity,
    file_sha256,
    fingerprint,
    parse_page_numbers,
    read_json,
    validate_root_manifest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNK_DIR = PROJECT_ROOT / "data" / "chunks_full25_rebuilt_exact"
VECTORSTORE_ROOT = PROJECT_ROOT / "vectorstore" / "full25"
BATCH_SIZE = 64
COLLECTIONS = {
    strategy: {
        "collection": f"rag_full25_{strategy}",
        "directory": strategy,
    }
    for strategy in STRATEGIES
}
BUILD_CONFIGURATION = {
    "batch_size": BATCH_SIZE,
    "distance_space": "cosine",
    "hnsw": {"space": "cosine"},
    "metadata_schema": "scalar_metadata_page_numbers_json_v1",
}

ROOT_MANIFEST_FIELDS = (
    "schema_version",
    "corpus_id",
    "status",
    "fingerprint",
    "document_ids",
    "provider",
    "endpoint",
    "model",
    "dimensions",
    "build_configuration",
    "strategies",
)


def _expected_files(source_dir: Path, strategy: str) -> list[Path]:
    expected_names = [
        f"{document_id}_{strategy}.json"
        for document_id in EXPECTED_DOCUMENT_IDS
    ]
    actual = sorted(path.name for path in source_dir.glob(f"*_{strategy}.json"))
    if actual != expected_names:
        missing = sorted(set(expected_names) - set(actual))
        extra = sorted(set(actual) - set(expected_names))
        raise ValueError(
            f"Input {strategy} harus memiliki tepat 25 file. "
            f"Missing={missing}; extra={extra}."
        )
    return [source_dir / name for name in expected_names]


def _document_from_chunk(chunk: dict[str, Any], strategy: str) -> tuple[Document, str]:
    required = {
        "chunk_id", "chunk_index", "document_id", "source_file", "strategy",
        "text", "token_count", "page_numbers", "page_start", "page_end",
        "source_char_start", "source_char_end",
    }
    missing = sorted(required - set(chunk))
    if missing:
        raise ValueError(f"Chunk kehilangan field wajib: {missing}")

    document_id = str(chunk["document_id"])
    if document_id not in EXPECTED_DOCUMENT_IDS:
        raise ValueError(f"document_id tidak dikenal: {document_id}")
    if chunk["strategy"] != strategy:
        raise ValueError(f"Strategi chunk tidak sesuai: {chunk['chunk_id']}")
    text = chunk["text"]
    if not isinstance(text, str) or not text.strip() or text != text.strip():
        raise ValueError(f"Teks chunk kosong atau tidak canonical: {chunk['chunk_id']}")

    pages = parse_page_numbers(chunk["page_numbers"])
    if chunk["page_start"] != min(pages) or chunk["page_end"] != max(pages):
        raise ValueError(f"Rentang halaman tidak cocok pada {chunk['chunk_id']}")
    if not isinstance(chunk["token_count"], int) or chunk["token_count"] <= 0:
        raise ValueError(f"token_count tidak valid pada {chunk['chunk_id']}")

    metadata = {
        "document_id": document_id,
        "chunk_id": str(chunk["chunk_id"]),
        "source_file": str(chunk["source_file"]),
        "strategy": strategy,
        "chunk_index": int(chunk["chunk_index"]),
        "token_count": int(chunk["token_count"]),
        # Chroma metadata is scalar; JSON preserves list boundaries/types.
        "page_numbers": json.dumps(pages, separators=(",", ":")),
        "page_start": int(chunk["page_start"]),
        "page_end": int(chunk["page_end"]),
        "source_char_start": int(chunk["source_char_start"]),
        "source_char_end": int(chunk["source_char_end"]),
    }
    return Document(page_content=text, metadata=metadata), str(chunk["chunk_id"])


def load_strategy_chunks(strategy: str, source_dir: Path = CHUNK_DIR) -> dict[str, Any]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Strategi tidak dikenal: {strategy}")

    files = _expected_files(source_dir, strategy)
    documents: list[Document] = []
    ids: list[str] = []
    total_tokens = 0
    file_hashes = []
    parameters_by_document = {}

    for expected_document_id, file_path in zip(EXPECTED_DOCUMENT_IDS, files):
        data = read_json(file_path)
        if data.get("document_id") != expected_document_id:
            raise ValueError(f"document_id pada {file_path.name} tidak cocok dengan nama file.")
        if data.get("strategy") != strategy:
            raise ValueError(f"Strategi pada {file_path.name} tidak cocok.")
        chunks = data.get("chunks")
        if not isinstance(chunks, list) or data.get("total_chunks") != len(chunks):
            raise ValueError(f"total_chunks tidak sesuai dengan daftar pada {file_path.name}.")
        parameters_by_document[expected_document_id] = data.get("parameters", {})
        file_info = file_sha256(file_path)
        file_hashes.append({"file": file_path.name, **file_info})

        for chunk in chunks:
            if chunk.get("document_id") != expected_document_id:
                raise ValueError(f"document_id chunk tidak cocok pada {file_path.name}.")
            document, chunk_id = _document_from_chunk(chunk, strategy)
            documents.append(document)
            ids.append(chunk_id)
            total_tokens += int(chunk["token_count"])

    if len(ids) != len(set(ids)):
        raise ValueError(f"ID chunk duplikat ditemukan pada strategi {strategy}.")
    if not ids:
        raise ValueError(f"Strategi {strategy} tidak memiliki chunk.")

    return {
        "strategy": strategy,
        "files": files,
        "input_files": file_hashes,
        "parameters_by_document": parameters_by_document,
        "documents": documents,
        "ids": ids,
        "total_tokens": total_tokens,
        "chunk_count": len(ids),
        "document_ids": list(EXPECTED_DOCUMENT_IDS),
    }


def prepare_all_strategies(
    source_dir: Path = CHUNK_DIR,
    provider_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Direktori chunk full25 tidak ditemukan: {source_dir}")
    identity = provider_identity or embedding_identity()
    prepared = {}
    all_ids = []
    for strategy in STRATEGIES:
        info = load_strategy_chunks(strategy, source_dir)
        all_ids.extend(info["ids"])
        config_for_fingerprint = {
            "schema_version": SCHEMA_VERSION,
            "corpus_id": CORPUS_ID,
            "strategy": strategy,
            "provider": identity["provider"],
            "endpoint": identity["endpoint"],
            "model": DEFAULT_EMBEDDING_MODEL,
            "dimensions": DEFAULT_EMBEDDING_DIMENSION,
            "build_configuration": BUILD_CONFIGURATION,
            "document_ids": list(EXPECTED_DOCUMENT_IDS),
            "input_files": info["input_files"],
            "parameters_by_document": info["parameters_by_document"],
            "chunk_ids": info["ids"],
        }
        info["fingerprint"] = fingerprint(config_for_fingerprint)
        info["fingerprint_payload"] = config_for_fingerprint
        prepared[strategy] = info
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("ID chunk tidak unik di seluruh tiga strategi.")
    prepared["_identity"] = identity
    prepared["_source_dir"] = str(source_dir.resolve())
    prepared["_root_fingerprint"] = fingerprint({
        strategy: prepared[strategy]["fingerprint"]
        for strategy in STRATEGIES
    })
    return prepared


def _read_store(vector_store: Any) -> tuple[set[str], dict[str, dict[str, Any]]]:
    result = vector_store._collection.get(include=["metadatas"])
    ids = [str(item) for item in result.get("ids", [])]
    metadatas = result.get("metadatas", []) or []
    metadata_by_id = {
        chunk_id: (metadata or {})
        for chunk_id, metadata in zip(ids, metadatas)
    }
    if len(ids) != len(set(ids)):
        raise RuntimeError("Chroma mengembalikan ID duplikat.")
    return set(ids), metadata_by_id


def _verify_store(vector_store: Any, info: dict[str, Any]) -> None:
    actual_ids, metadata_by_id = _read_store(vector_store)
    expected_ids = set(info["ids"])
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise RuntimeError(
            f"Himpunan ID Chroma tidak sama dengan input. Missing={missing[:5]}; extra={extra[:5]}"
        )
    if len(actual_ids) != info["chunk_count"]:
        raise RuntimeError("Jumlah ID Chroma berbeda dari jumlah chunk input.")

    expected_metadata = {
        document.metadata["chunk_id"]: document.metadata
        for document in info["documents"]
    }
    for chunk_id, expected in expected_metadata.items():
        actual = metadata_by_id.get(chunk_id)
        if actual is None:
            raise RuntimeError(f"Metadata tidak ditemukan setelah round-trip: {chunk_id}")
        actual_pages = parse_page_numbers(actual.get("page_numbers"))
        expected_pages = parse_page_numbers(expected["page_numbers"])
        if actual_pages != expected_pages:
            raise RuntimeError(f"page_numbers berubah setelah round-trip: {chunk_id}")
        for field in (
            "document_id", "chunk_id", "source_file", "strategy",
            "page_start", "page_end", "source_char_start", "source_char_end",
        ):
            if str(actual.get(field)) != str(expected.get(field)):
                raise RuntimeError(f"Metadata {field} berubah setelah round-trip: {chunk_id}")


def _strategy_manifest(strategy: str, info: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "corpus_id": CORPUS_ID,
        "status": "COMPLETE",
        "strategy": strategy,
        "fingerprint": info["fingerprint"],
        "provider": identity["provider"],
        "endpoint": identity["endpoint"],
        "model": DEFAULT_EMBEDDING_MODEL,
        "dimensions": DEFAULT_EMBEDDING_DIMENSION,
        "build_configuration": BUILD_CONFIGURATION,
        "document_ids": list(EXPECTED_DOCUMENT_IDS),
        "chunk_count": info["chunk_count"],
        "chunk_ids": info["ids"],
        "chunk_ids_sha256": fingerprint(info["ids"]),
        "parameters_by_document": info["parameters_by_document"],
        "input_files": info["input_files"],
    }


def _root_manifest(prepared: dict[str, Any], status: str = "INCOMPLETE") -> dict[str, Any]:
    identity = prepared["_identity"]
    strategy_entries = {}
    for strategy in STRATEGIES:
        info = prepared[strategy]
        strategy_entries[strategy] = {
            "status": "PENDING",
            "fingerprint": info["fingerprint"],
            "chunk_count": info["chunk_count"],
            "chunk_ids_sha256": fingerprint(info["ids"]),
            "input_files": info["input_files"],
            "parameters_by_document": info["parameters_by_document"],
            "manifest_file": f"{strategy}/manifest.json",
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "corpus_id": CORPUS_ID,
        "status": status,
        "fingerprint": prepared["_root_fingerprint"],
        "source_dir": prepared["_source_dir"],
        "document_ids": list(EXPECTED_DOCUMENT_IDS),
        "provider": identity["provider"],
        "endpoint": identity["endpoint"],
        "model": DEFAULT_EMBEDDING_MODEL,
        "dimensions": DEFAULT_EMBEDDING_DIMENSION,
        "build_configuration": BUILD_CONFIGURATION,
        "strategies": strategy_entries,
    }


def _validate_strategy_manifest(
    manifest_path: Path,
    strategy: str,
    info: dict[str, Any],
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Versi skema manifest tidak cocok: {manifest_path}")
    if manifest.get("status") != "COMPLETE" or manifest.get("strategy") != strategy:
        raise ValueError(f"Manifest strategi belum siap: {manifest_path}")
    if manifest.get("fingerprint") != info["fingerprint"]:
        raise ValueError(f"Fingerprint strategi berubah: {strategy}")
    if manifest.get("chunk_ids") != info["ids"]:
        raise ValueError(f"Daftar ID strategi berubah: {strategy}")
    return manifest


def _make_embeddings(identity: dict[str, Any]) -> Any:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY tidak ditemukan; tidak ada build yang dimulai.")
    return OpenAIEmbeddings(
        model=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSION,
        chunk_size=BATCH_SIZE,
        base_url=identity["endpoint"],
    )


def _collection(vectorstore_factory: Any, strategy: str, embeddings: Any, persist_dir: Path) -> Any:
    return vectorstore_factory(
        collection_name=COLLECTIONS[strategy]["collection"],
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def _close_vectorstore(vector_store: Any) -> None:
    """Close a Chroma client before publishing its Windows directory."""
    client = getattr(vector_store, "_client", None)
    close = getattr(client, "close", None)
    if not callable(close):
        raise RuntimeError("Chroma client tidak menyediakan close(); publikasi dibatalkan.")
    close()


def _make_batches(ids: list[str]) -> list[list[str]]:
    return [ids[start:start + BATCH_SIZE] for start in range(0, len(ids), BATCH_SIZE)]


def _checkpoint_payload(strategy: str, info: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "strategy": strategy,
        "fingerprint": info["fingerprint"],
        "batch_size": BATCH_SIZE,
        "completed_batches": [],
    }


def build_vectorstore(
    prepared: dict[str, Any],
    output_root: Path = VECTORSTORE_ROOT,
    embeddings: Any | None = None,
    vectorstore_factory: Any | None = None,
    resume: bool = False,
) -> Path:
    """Build only under a new full25 root; never remove or replace an index."""
    if set(k for k in prepared if not k.startswith("_")) != set(STRATEGIES):
        raise ValueError("Persiapan harus berisi tepat tiga strategi.")
    identity = prepared["_identity"]
    output_root = Path(output_root)
    root_manifest_path = output_root / "manifest.json"
    factory = vectorstore_factory or Chroma

    load_dotenv(PROJECT_ROOT / ".env", override=False)

    if output_root.exists():
        if not root_manifest_path.is_file():
            raise FileExistsError(
                f"Output root sudah ada tanpa manifest; tidak disentuh: {output_root}"
            )
        existing = read_json(root_manifest_path)
        if existing.get("fingerprint") != prepared["_root_fingerprint"]:
            raise ValueError("Fingerprint input/provider/model/config berbeda; resume ditolak.")
        if existing.get("status") == "COMPLETE":
            validate_root_manifest(output_root)
            return output_root
        if existing.get("status") != "INCOMPLETE":
            raise ValueError("Status root tidak dikenal; tidak dilakukan perubahan.")
        if not resume:
            raise FileExistsError("Build INCOMPLETE tersedia; gunakan --resume setelah checkpoint diverifikasi.")
        root_manifest = existing
    else:
        output_root.parent.mkdir(parents=True, exist_ok=True)
        output_root.mkdir()
        root_manifest = _root_manifest(prepared)
        atomic_write_json(root_manifest_path, root_manifest)

    if embeddings is None:
        embeddings = _make_embeddings(identity)

    stage_root = output_root / ".staging" / prepared["_root_fingerprint"][:16]
    stage_root.mkdir(parents=True, exist_ok=True)

    try:
        for strategy in STRATEGIES:
            info = prepared[strategy]
            final_dir = output_root / strategy
            strategy_entry = root_manifest["strategies"][strategy]

            if final_dir.exists():
                manifest = _validate_strategy_manifest(final_dir / "manifest.json", strategy, info)
                store = _collection(factory, strategy, embeddings, final_dir)
                _verify_store(store, info)
                _close_vectorstore(store)
                strategy_entry.update({
                    "status": "COMPLETE",
                    "manifest_sha256": file_sha256(final_dir / "manifest.json")["sha256"],
                    "chunk_count": manifest["chunk_count"],
                })
                atomic_write_json(root_manifest_path, root_manifest)
                continue

            staging_dir = stage_root / strategy
            staging_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = staging_dir / "checkpoint.json"
            vector_store = _collection(factory, strategy, embeddings, staging_dir)
            batches = _make_batches(info["ids"])

            if checkpoint_path.exists():
                checkpoint = read_json(checkpoint_path)
                if (
                    checkpoint.get("schema_version") != SCHEMA_VERSION
                    or checkpoint.get("strategy") != strategy
                    or checkpoint.get("fingerprint") != info["fingerprint"]
                    or checkpoint.get("batch_size") != BATCH_SIZE
                ):
                    raise ValueError(f"Checkpoint tidak sama dengan fingerprint/config {strategy}.")
                completed_batches = checkpoint.get("completed_batches")
                expected_prefix = [
                    {"batch_index": i, "ids": batch, "ids_sha256": fingerprint(batch)}
                    for i, batch in enumerate(batches[:len(completed_batches)])
                ]
                if completed_batches != expected_prefix:
                    raise ValueError(f"Checkpoint batch tidak cocok untuk {strategy}.")
            else:
                checkpoint = _checkpoint_payload(strategy, info)
                existing_ids, _ = _read_store(vector_store)
                if existing_ids:
                    raise ValueError(
                        f"Index staging {strategy} berisi data tanpa checkpoint; resume ditolak."
                    )
                atomic_write_json(checkpoint_path, checkpoint)
                completed_batches = []

            checkpoint_ids = {
                chunk_id
                for batch in completed_batches
                for chunk_id in batch["ids"]
            }
            stored_ids, _ = _read_store(vector_store)
            if stored_ids != checkpoint_ids:
                raise ValueError(
                    f"ID staging {strategy} berbeda dari checkpoint; resume ditolak."
                )

            id_to_position = {chunk_id: index for index, chunk_id in enumerate(info["ids"])}
            for batch_index in range(len(completed_batches), len(batches)):
                batch_ids = batches[batch_index]
                positions = [id_to_position[chunk_id] for chunk_id in batch_ids]
                batch_documents = [info["documents"][position] for position in positions]
                vector_store.add_documents(documents=batch_documents, ids=batch_ids)

                expected_ids = checkpoint_ids | set(batch_ids)
                stored_ids, _ = _read_store(vector_store)
                if stored_ids != expected_ids:
                    raise RuntimeError(
                        f"ID Chroma setelah batch {batch_index} tidak cocok pada {strategy}."
                    )

                completed_batches.append({
                    "batch_index": batch_index,
                    "ids": batch_ids,
                    "ids_sha256": fingerprint(batch_ids),
                })
                checkpoint["completed_batches"] = completed_batches
                atomic_write_json(checkpoint_path, checkpoint)
                checkpoint_ids = expected_ids

            _verify_store(vector_store, info)
            manifest = _strategy_manifest(strategy, info, identity)
            atomic_write_json(staging_dir / "manifest.json", manifest)
            _close_vectorstore(vector_store)

            if final_dir.exists():
                raise FileExistsError(f"Target strategi sudah ada; tidak ditimpa: {final_dir}")
            # Both paths are under output_root, hence on the same volume. os.rename
            # fails if the destination exists on Windows; no replace/delete is used.
            os.rename(staging_dir, final_dir)
            strategy_entry.update({
                "status": "COMPLETE",
                "manifest_sha256": file_sha256(final_dir / "manifest.json")["sha256"],
                "chunk_count": info["chunk_count"],
            })
            atomic_write_json(root_manifest_path, root_manifest)

        if any(root_manifest["strategies"][s]["status"] != "COMPLETE" for s in STRATEGIES):
            raise RuntimeError("Tidak semua strategi mencapai status COMPLETE.")
        root_manifest["status"] = "COMPLETE"
        root_manifest.pop("last_error", None)
        atomic_write_json(root_manifest_path, root_manifest)
        validate_root_manifest(output_root)
        return output_root
    except Exception as error:
        root_manifest["status"] = "INCOMPLETE"
        root_manifest["last_error"] = f"{type(error).__name__}: {error}"
        atomic_write_json(root_manifest_path, root_manifest)
        raise


def show_dry_run(prepared: dict[str, Any]) -> None:
    print("FULL25 VECTORSTORE PREFLIGHT (tanpa API)")
    print(f"Input: {prepared['_source_dir']}")
    print(f"Provider: {prepared['_identity']['provider']}")
    print(f"Endpoint: {prepared['_identity']['endpoint']}")
    print(f"Model: {DEFAULT_EMBEDDING_MODEL} | dimensi: {DEFAULT_EMBEDDING_DIMENSION}")
    for strategy in STRATEGIES:
        info = prepared[strategy]
        print(
            f"{strategy}: documents={len(info['files'])}, "
            f"chunks={info['chunk_count']}, tokens={info['total_tokens']}, "
            f"fingerprint={info['fingerprint']}"
        )
    print(f"Total embeddings: {sum(prepared[s]['chunk_count'] for s in STRATEGIES)}")
    print("Mode: preflight; no embeddings submitted.")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safe full25 ChromaDB builder.")
    parser.add_argument("--execute", action="store_true", help="Submit chunk texts to the embedding endpoint and build the three stores.")
    parser.add_argument("--resume", action="store_true", help="Resume only an INCOMPLETE build with identical fingerprint and batch checkpoint.")
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    try:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        prepared = prepare_all_strategies()
        if not args.execute:
            show_dry_run(prepared)
            return 0
        if not args.resume:
            print("PERHATIAN: --execute menggunakan API embedding dan biaya provider.")
        build_vectorstore(prepared, resume=args.resume)
        return 0
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
