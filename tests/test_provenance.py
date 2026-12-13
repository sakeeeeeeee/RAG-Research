import unittest

from src.chunking.source_mapping import build_source_text, get_source_pages
from src.evaluation.validate_provenance import validate_chunk_provenance


class ProvenanceValidationTests(unittest.TestCase):
    def setUp(self):
        self.processed = {
            "pages": [
                {"page_number": 1, "text_for_chunking": "Halaman satu berisi teks."},
                {"page_number": 2, "text_for_chunking": "Halaman dua berisi café."},
            ]
        }
        self.source, self.page_ranges = build_source_text(self.processed)

    def make_chunk_data(self, start, end, text, pages):
        return {
            "document_id": "TEST01",
            "strategy": "fixed_size",
            "chunks": [{
                "chunk_id": "TEST01_FIXED_SIZE_0001",
                "document_id": "TEST01",
                "strategy": "fixed_size",
                "text": text,
                "source_char_start": start,
                "source_char_end": end,
                "page_numbers": pages,
                "page_start": min(pages) if pages else None,
                "page_end": max(pages) if pages else None,
            }],
        }

    def test_source_pages_are_computed_from_half_open_ranges(self):
        first = self.page_ranges[0]
        second = self.page_ranges[1]
        self.assertEqual(get_source_pages(first["start_index"], first["end_index"], self.page_ranges), [1])
        self.assertEqual(get_source_pages(first["start_index"], second["end_index"], self.page_ranges), [1, 2])

    def test_exact_substring_and_pages_pass(self):
        start = self.source.index("café") - 8
        end = len(self.source)
        text = self.source[start:end]
        row = validate_chunk_provenance(
            self.processed,
            self.make_chunk_data(start, end, text, [2]),
        )[0]
        self.assertEqual(row["status"], "PASS")
        self.assertTrue(row["exact_text_match"])
        self.assertTrue(row["pages_match"])

    def test_shifted_offset_fails_even_when_range_is_in_bounds(self):
        start = self.source.index("Halaman satu")
        end = start + len("Halaman satu berisi teks.")
        text = self.source[start:end]
        row = validate_chunk_provenance(
            self.processed,
            self.make_chunk_data(start + 1, end + 1, text, [1]),
        )[0]
        self.assertEqual(row["status"], "FAIL")
        self.assertFalse(row["exact_text_match"])

    def test_replacement_character_is_diagnosed_without_repair(self):
        source = "Teks sumber dengan simbol pengganti �."
        processed = {"pages": [{"page_number": 1, "text_for_chunking": source}]}
        chunk_text = source.replace("\ufffd", "?")
        row = validate_chunk_provenance(
            processed,
            self.make_chunk_data(0, len(source), chunk_text, [1]),
        )[0]
        self.assertEqual(row["status"], "FAIL")
        self.assertEqual(row["source_replacement_count"], 1)
        self.assertEqual(row["chunk_replacement_count"], 0)
        self.assertIn("replacement_character_present", row["message"])

    def test_literal_replacement_character_can_still_have_valid_provenance(self):
        source = "Teks sumber dengan simbol pengganti �."
        processed = {"pages": [{"page_number": 1, "text_for_chunking": source}]}
        row = validate_chunk_provenance(
            processed,
            self.make_chunk_data(0, len(source), source, [1]),
        )[0]
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["source_replacement_count"], 1)
        self.assertEqual(row["chunk_replacement_count"], 1)


if __name__ == "__main__":
    unittest.main()
