import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tiktoken


class CharacterEncoding:
    """Offline tokenizer double: one Unicode code point per test token."""

    def encode(self, text, *args, **kwargs):
        return list(text)

    def decode_tokens_bytes(self, token_ids):
        return [token.encode("utf-8") for token in token_ids]


with patch("tiktoken.get_encoding", return_value=CharacterEncoding()):
    from src.chunking.chunking import (
        CHUNK_SIZE,
        count_tokens,
        resolve_exact_start_index,
        run_chunking,
    )
    from src.chunking.semantic_chunking import run_semantic_chunking


def make_processed_document(path: Path, pages: list[str]) -> None:
    payload = {
        "document_id": "TEST01",
        "source_file": "TEST01.pdf",
        "pages": [
            {
                "page_number": index,
                "text_for_chunking": text,
            }
            for index, text in enumerate(pages, start=1)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class FixedVectors:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def embed_documents(self, sentences):
        return [[1.0, 0.0, 0.0] for _ in sentences]


class ChunkingTests(unittest.TestCase):
    def assert_chunk_provenance(self, source: str, chunks: list[dict]) -> None:
        for chunk in chunks:
            start = chunk["source_char_start"]
            end = chunk["source_char_end"]
            self.assertEqual(source[start:end], chunk["text"])
            self.assertEqual(len(source[start:end]), end - start)

    def test_fixed_size_unicode_safe_chunks_have_exact_offsets_and_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "processed.json"
            page_one = ("Kata akademik berisi café, naïve, dan data. " * 450).strip()
            page_two = ("Halaman kedua memuat informasi ilmiah dan Unicode. " * 450).strip()
            make_processed_document(source_path, [page_one, page_two])

            result = run_chunking(source_path, root / "chunks", "fixed_size")
            source = page_one + "\n\n" + page_two

            self.assertGreater(len(result["chunks"]), 1)
            self.assert_chunk_provenance(source, result["chunks"])
            self.assertLessEqual(result["statistics"]["maximum_tokens"], CHUNK_SIZE)
            self.assertTrue(all(chunk["page_numbers"] for chunk in result["chunks"]))

            overlaps = [
                count_tokens(source[current["source_char_start"]:previous["source_char_end"]])
                for previous, current in zip(result["chunks"], result["chunks"][1:])
            ]
            self.assertTrue(overlaps)
            self.assertTrue(all(150 <= value <= 250 for value in overlaps), overlaps)

    def test_recursive_chunks_have_exact_offsets_and_token_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "processed.json"
            page_one = ("Paragraf penelitian membahas struktur data dan hasil.\n\n" * 500).strip()
            page_two = ("Pembahasan lanjutan menjelaskan metode dan evaluasi.\n\n" * 500).strip()
            make_processed_document(source_path, [page_one, page_two])

            with patch("tiktoken.get_encoding", return_value=CharacterEncoding()):
                result = run_chunking(source_path, root / "chunks", "recursive_character")
            source = page_one + "\n\n" + page_two

            self.assertGreater(len(result["chunks"]), 1)
            self.assert_chunk_provenance(source, result["chunks"])
            self.assertLessEqual(result["statistics"]["maximum_tokens"], CHUNK_SIZE)
            self.assertTrue(all(chunk["page_numbers"] for chunk in result["chunks"]))

    def test_semantic_chunking_keeps_algorithm_and_exact_offsets_without_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "processed.json"
            sentences = [
                f"Kalimat nomor {index} menjelaskan konsep penelitian secara rinci untuk pengujian semantik."
                for index in range(1, 61)
            ]
            page_one = " ".join(sentences[:30])
            page_two = " ".join(sentences[30:])
            make_processed_document(source_path, [page_one, page_two])

            with patch("tiktoken.get_encoding", return_value=CharacterEncoding()), patch(
                "src.chunking.semantic_chunking.OpenAIEmbeddings", FixedVectors
            ):
                result = run_semantic_chunking(source_path, root / "chunks")

            source = page_one + "\n\n" + page_two
            self.assert_chunk_provenance(source, result["chunks"])
            self.assertEqual(result["parameters"]["embedding_model"], "text-embedding-3-small")
            self.assertEqual(result["parameters"]["overlap"], "not fixed")
            self.assertLessEqual(result["statistics"]["maximum_tokens"], 1000)

    def test_unknown_strategy_fails_without_creating_an_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "processed.json"
            make_processed_document(source_path, ["Isi dokumen untuk fixture."])
            output_dir = root / "chunks"

            with self.assertRaisesRegex(ValueError, "Strategi tidak dikenal"):
                run_chunking(source_path, output_dir, "unknown")

            self.assertFalse(output_dir.exists())

    def test_bad_splitter_offset_is_resolved_by_unique_exact_match(self):
        self.assertEqual(
            resolve_exact_start_index("alpha beta", "beta", -1, -1, 0),
            6,
        )

    def test_ambiguous_exact_match_is_rejected_instead_of_guessed(self):
        with self.assertRaisesRegex(ValueError, "beberapa kecocokan exact"):
            resolve_exact_start_index("abc def abc", "abc", -1, -1, 0)


if __name__ == "__main__":
    unittest.main()
