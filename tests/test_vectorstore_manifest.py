import unittest
from types import SimpleNamespace

from src.embedding.vectorstore_manifest import (
    embedding_identity,
    fingerprint,
    parse_page_numbers,
    sanitize_endpoint,
)
from src.generation.rag_pipeline import retrieve_context


class FakeRetriever:
    def __init__(self):
        self.called = None

    def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
        self.called = {"embedding": embedding, "k": k, "filter": filter}
        return [(
            SimpleNamespace(
                metadata={
                    "chunk_id": "DOC01_FIXED_SIZE_0001",
                    "document_id": "DOC01",
                    "source_file": "DOC01.pdf",
                    "page_numbers": "[1,2]",
                },
                page_content="Contoh konteks.",
            ),
            0.125,
        )]


class ManifestAndRetrievalTests(unittest.TestCase):
    def test_endpoint_identity_drops_credentials_query_and_fragment(self):
        endpoint = sanitize_endpoint("https://user:secret@embed.example/v1/?token=hidden#fragment")
        self.assertEqual(endpoint, "https://embed.example/v1")
        identity = embedding_identity({
            "OPENAI_PROVIDER": "custom-provider",
            "OPENAI_BASE_URL": "https://user:secret@embed.example/v1?token=hidden",
        })
        self.assertEqual(identity["provider"], "custom-provider")
        self.assertEqual(identity["endpoint"], "https://embed.example/v1")
        self.assertNotIn("secret", str(identity))
        self.assertNotIn("hidden", str(identity))

    def test_provider_endpoint_and_model_configuration_affect_fingerprint(self):
        one = embedding_identity({"OPENAI_PROVIDER": "provider-a", "OPENAI_BASE_URL": "https://a.example/v1"})
        two = embedding_identity({"OPENAI_PROVIDER": "provider-b", "OPENAI_BASE_URL": "https://b.example/v1"})
        self.assertNotEqual(fingerprint(one), fingerprint(two))

    def test_page_numbers_roundtrip_json_and_legacy_metadata(self):
        self.assertEqual(parse_page_numbers("[1,2,5]"), [1, 2, 5])
        self.assertEqual(parse_page_numbers("1,2,5"), [1, 2, 5])
        self.assertEqual(parse_page_numbers([1, 2, 5]), [1, 2, 5])
        with self.assertRaises(ValueError):
            parse_page_numbers("[2,1]")

    def test_vector_retrieval_reuses_query_embedding_and_has_no_document_filter(self):
        store = FakeRetriever()
        contexts = retrieve_context(
            vectorstore=store,
            query="Apa itu RAG?",
            k=5,
            document_id=None,
            query_embedding=[0.1, 0.2, 0.3],
        )
        self.assertEqual(store.called["embedding"], [0.1, 0.2, 0.3])
        self.assertEqual(store.called["k"], 5)
        self.assertIsNone(store.called["filter"])
        self.assertEqual(contexts[0]["page_numbers"], [1, 2])
        self.assertEqual(contexts[0]["cosine_distance"], 0.125)


if __name__ == "__main__":
    unittest.main()
