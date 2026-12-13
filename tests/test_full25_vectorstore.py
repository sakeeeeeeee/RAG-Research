import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.embedding.full25_builder import (
    BATCH_SIZE,
    STRATEGIES,
    build_vectorstore,
    prepare_all_strategies,
)
from src.embedding.vectorstore_manifest import read_json, validate_root_manifest


IDENTITY = {
    "provider": "test-compatible",
    "endpoint": "https://mock.example/v1",
    "model": "text-embedding-3-small",
    "dimensions": 1536,
}


class FakeCollection:
    def __init__(self, store):
        self.store = store

    def count(self):
        return len(self.store)

    def get(self, include=None):
        ids = sorted(self.store)
        return {
            "ids": ids,
            "metadatas": [self.store[item] for item in ids],
        }


class FakeClient:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeChroma:
    stores = {}
    calls_by_collection = {}
    instances = []
    fail_on = None
    add_wrong_id = False

    def __init__(self, collection_name, embedding_function, persist_directory, **kwargs):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.store = self.stores.setdefault(collection_name, {})
        self._collection = FakeCollection(self.store)
        self._client = FakeClient()
        self.instances.append(self)

    def add_documents(self, documents, ids):
        calls = self.calls_by_collection.get(self.collection_name, 0) + 1
        self.calls_by_collection[self.collection_name] = calls
        if self.fail_on == (self.collection_name, calls):
            raise RuntimeError("mock batch failure")
        for document, chunk_id in zip(documents, ids):
            stored_id = f"{chunk_id}_wrong" if self.add_wrong_id else chunk_id
            self.store[stored_id] = dict(document.metadata)


class FakeEmbeddings:
    def __init__(self):
        self.query_calls = []

    def embed_query(self, query):
        self.query_calls.append(query)
        return [0.1, 0.2, 0.3]


def make_chunk_source(root: Path, chunks_per_document: int = 3) -> Path:
    source = root / "data" / "chunks_full25_rebuilt_exact"
    source.mkdir(parents=True)
    for strategy in STRATEGIES:
        for number in range(1, 26):
            document_id = f"DOC{number:02d}"
            chunks = []
            for index in range(1, chunks_per_document + 1):
                chunk_id = f"{document_id}_{strategy.upper()}_{index:04d}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                    "document_id": document_id,
                    "source_file": f"{document_id}.pdf",
                    "strategy": strategy,
                    "text": f"Teks fixture {chunk_id}.",
                    "token_count": 4,
                    "page_numbers": [1, 2],
                    "page_start": 1,
                    "page_end": 2,
                    "source_char_start": index * 10,
                    "source_char_end": index * 10 + 18,
                })
            payload = {
                "document_id": document_id,
                "source_file": f"{document_id}.pdf",
                "strategy": strategy,
                "parameters": {
                    "chunk_size": 1000,
                    "chunk_overlap": 200,
                    "encoding": "cl100k_base",
                },
                "total_chunks": len(chunks),
                "chunks": chunks,
            }
            (source / f"{document_id}_{strategy}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
    return source


class Full25VectorstoreTests(unittest.TestCase):
    def setUp(self):
        FakeChroma.stores = {}
        FakeChroma.calls_by_collection = {}
        FakeChroma.instances = []
        FakeChroma.fail_on = None
        FakeChroma.add_wrong_id = False
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = make_chunk_source(self.root)
        self.prepared = prepare_all_strategies(self.source, IDENTITY)
        self.embeddings = object()

    def tearDown(self):
        self.temp.cleanup()

    def build(self, output_root, resume=False):
        return build_vectorstore(
            self.prepared,
            output_root=output_root,
            embeddings=self.embeddings,
            vectorstore_factory=FakeChroma,
            resume=resume,
        )

    def test_preflight_loads_exact_25_documents_and_three_strategies(self):
        self.assertEqual(set(k for k in self.prepared if not k.startswith("_")), set(STRATEGIES))
        for strategy in STRATEGIES:
            info = self.prepared[strategy]
            self.assertEqual(len(info["document_ids"]), 25)
            self.assertEqual(len(info["files"]), 25)
            self.assertEqual(info["chunk_count"], 75)
            self.assertEqual(len(info["ids"]), len(set(info["ids"])))

    def test_mock_build_completes_only_after_three_exact_id_sets_and_page_roundtrip(self):
        output = self.root / "vectorstore" / "full25"
        self.build(output)

        manifest = validate_root_manifest(output)
        self.assertEqual(manifest["status"], "COMPLETE")
        self.assertEqual(set(manifest["strategies"]), set(STRATEGIES))
        self.assertEqual(manifest["document_ids"], [f"DOC{i:02d}" for i in range(1, 26)])
        for strategy in STRATEGIES:
            strategy_manifest = read_json(output / strategy / "manifest.json")
            self.assertEqual(strategy_manifest["status"], "COMPLETE")
            self.assertEqual(strategy_manifest["chunk_count"], 75)
            self.assertEqual(len(strategy_manifest["chunk_ids"]), 75)
            self.assertEqual(strategy_manifest["provider"], IDENTITY["provider"])
            self.assertEqual(strategy_manifest["endpoint"], IDENTITY["endpoint"])
            self.assertTrue(strategy_manifest["input_files"])

        # Stored page metadata is JSON scalar text and round-trips to integer lists.
        stored = FakeChroma.stores["rag_full25_fixed_size"]
        self.assertEqual(json.loads(next(iter(stored.values()))["page_numbers"]), [1, 2])
        self.assertTrue(all(instance._client.closed for instance in FakeChroma.instances))

    def test_chroma_clients_are_closed_before_each_windows_publication_rename(self):
        import os
        import src.embedding.full25_builder as builder

        output = self.root / "vectorstore" / "full25"
        original_rename = os.rename

        def rename_only_after_close(source, destination):
            self.assertTrue(FakeChroma.instances)
            self.assertTrue(all(instance._client.closed for instance in FakeChroma.instances))
            original_rename(source, destination)

        with patch.object(builder.os, "rename", side_effect=rename_only_after_close):
            self.build(output)

        self.assertEqual(len(FakeChroma.instances), 3)
        self.assertTrue(all(instance._client.closed for instance in FakeChroma.instances))

    def test_pipeline_rejects_incomplete_root_before_opening_chroma(self):
        output = self.root / "vectorstore" / "full25"
        FakeChroma.fail_on = ("rag_full25_recursive_character", 1)
        with self.assertRaisesRegex(RuntimeError, "mock batch failure"):
            self.build(output)
        manifest = read_json(output / "manifest.json")
        self.assertEqual(manifest["status"], "INCOMPLETE")

        import src.generation.rag_pipeline as pipeline
        with patch.object(pipeline, "VECTORSTORE_DIR", output.parent), patch.object(
            pipeline, "Chroma", side_effect=AssertionError("must not open incomplete index")
        ):
            with self.assertRaisesRegex(ValueError, "belum COMPLETE"):
                pipeline.load_vectorstore("fixed_size", object(), corpus="full25")

    def test_same_count_but_wrong_stored_ids_fail_and_root_stays_incomplete(self):
        output = self.root / "vectorstore" / "full25"
        FakeChroma.add_wrong_id = True
        with self.assertRaisesRegex(RuntimeError, "ID Chroma setelah batch"):
            self.build(output)
        self.assertEqual(read_json(output / "manifest.json")["status"], "INCOMPLETE")

    def test_existing_unmanifested_target_is_refused_without_touching_it(self):
        output = self.root / "vectorstore" / "full25"
        sentinel = output / "fixed_size" / "keep.txt"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("preserve", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "tanpa manifest"):
            self.build(output)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")
        self.assertFalse((output / "manifest.json").exists())

    def test_resume_requires_same_fingerprint_and_checkpoint(self):
        output = self.root / "vectorstore" / "full25"
        FakeChroma.fail_on = ("rag_full25_fixed_size", 2)
        with self.assertRaisesRegex(RuntimeError, "mock batch failure"):
            self.build(output)
        incomplete = read_json(output / "manifest.json")
        self.assertEqual(incomplete["status"], "INCOMPLETE")
        # One 64-ID batch was checkpointed; resuming with the same input/config finishes it.
        FakeChroma.fail_on = None
        self.build(output, resume=True)
        self.assertEqual(read_json(output / "manifest.json")["status"], "COMPLETE")

    def test_resume_with_changed_provider_or_endpoint_is_rejected(self):
        output = self.root / "vectorstore" / "full25"
        FakeChroma.fail_on = ("rag_full25_fixed_size", 1)
        with self.assertRaisesRegex(RuntimeError, "mock batch failure"):
            self.build(output)
        calls_before = dict(FakeChroma.calls_by_collection)
        changed = dict(IDENTITY, endpoint="https://another.example/v1")
        changed_prepared = prepare_all_strategies(self.source, changed)
        with self.assertRaisesRegex(ValueError, "Fingerprint input/provider/model/config berbeda"):
            build_vectorstore(
                changed_prepared,
                output_root=output,
                embeddings=self.embeddings,
                vectorstore_factory=FakeChroma,
                resume=True,
            )
        self.assertEqual(FakeChroma.calls_by_collection, calls_before)

    def test_tampered_batch_checkpoint_is_rejected(self):
        output = self.root / "vectorstore" / "full25"
        FakeChroma.fail_on = ("rag_full25_fixed_size", 2)
        with self.assertRaisesRegex(RuntimeError, "mock batch failure"):
            self.build(output)
        stage = output / ".staging" / self.prepared["_root_fingerprint"][:16] / "fixed_size"
        checkpoint_path = stage / "checkpoint.json"
        checkpoint = read_json(checkpoint_path)
        checkpoint["completed_batches"][0]["ids_sha256"] = "bad-checkpoint"
        checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
        FakeChroma.fail_on = None
        with self.assertRaisesRegex(ValueError, "Checkpoint batch tidak cocok"):
            self.build(output, resume=True)
        self.assertEqual(read_json(output / "manifest.json")["status"], "INCOMPLETE")

    def test_all_full25_strategy_paths_load_only_after_manifest_completion(self):
        output = self.root / "vectorstore" / "full25"
        self.build(output)
        import src.generation.rag_pipeline as pipeline
        with patch.object(pipeline, "VECTORSTORE_DIR", output.parent), patch.object(
            pipeline, "Chroma", FakeChroma
        ):
            for strategy in STRATEGIES:
                store = pipeline.load_vectorstore(strategy, object(), corpus="full25")
                self.assertEqual(store._collection.count(), 75)

    def test_query_embedding_cache_reuses_vector_across_topk_calls(self):
        from src.generation.experiment_runner import get_cached_query_embedding
        cache = {}
        embeddings = FakeEmbeddings()
        first = get_cached_query_embedding(cache, embeddings, "fixed_size", "Apa itu RAG?")
        second = get_cached_query_embedding(cache, embeddings, "fixed_size", "Apa itu RAG?")
        third = get_cached_query_embedding(cache, embeddings, "semantic", "Apa itu RAG?")
        self.assertEqual(first, second)
        self.assertEqual(first, third)
        self.assertEqual(embeddings.query_calls, ["Apa itu RAG?", "Apa itu RAG?"])
        self.assertEqual(len(cache), 2)


if __name__ == "__main__":
    unittest.main()
