import unittest

from src.evaluation.validate_ground_truth import (
    EXPECTED_DOCUMENT_IDS,
    EXPECTED_QUESTION_IDS,
    parse_source_pages,
    validate_ground_truth_rows,
)


class GroundTruthValidationTests(unittest.TestCase):
    def valid_rows(self):
        rows = []
        for index, question_id in enumerate(EXPECTED_QUESTION_IDS):
            document_id = EXPECTED_DOCUMENT_IDS[index // 3]
            rows.append({
                "question_id": question_id,
                "document_id": document_id,
                "query": f"Pertanyaan {question_id}",
                "ground_truth": f"Jawaban acuan {question_id}",
                "source_pages": "1, 3–4",
            })
        return rows

    def test_page_parser_supports_lists_and_unicode_ranges(self):
        self.assertEqual(parse_source_pages("1, 3–4, 7"), [1, 3, 4, 7])
        self.assertEqual(parse_source_pages("2-3, 8—9"), [2, 3, 8, 9])

    def test_valid_75_question_dataset_has_no_structural_issues(self):
        rows = self.valid_rows()
        issues = validate_ground_truth_rows(rows, {doc: 10 for doc in EXPECTED_DOCUMENT_IDS})
        self.assertEqual(issues, [])

    def test_duplicate_question_and_wrong_per_document_counts_are_reported(self):
        rows = self.valid_rows()
        rows[1]["question_id"] = rows[0]["question_id"]
        rows.pop()
        issues = validate_ground_truth_rows(rows, {doc: 10 for doc in EXPECTED_DOCUMENT_IDS})
        fields = {issue["field"] for issue in issues}
        self.assertIn("row_count", fields)
        self.assertIn("question_id", fields)
        self.assertIn("document_id", fields)

    def test_invalid_or_out_of_range_pages_are_reported(self):
        rows = self.valid_rows()
        rows[0]["source_pages"] = "0"
        rows[1]["source_pages"] = "11–12"
        issues = validate_ground_truth_rows(rows, {doc: 10 for doc in EXPECTED_DOCUMENT_IDS})
        page_issues = [issue for issue in issues if issue["field"] == "source_pages"]
        self.assertGreaterEqual(len(page_issues), 2)

    def test_missing_answers_are_reported_without_mutating_input(self):
        rows = self.valid_rows()
        original = [dict(row) for row in rows]
        rows[0]["ground_truth"] = ""
        issues = validate_ground_truth_rows(rows, {doc: 10 for doc in EXPECTED_DOCUMENT_IDS})
        self.assertTrue(any(issue["field"] == "ground_truth" for issue in issues))
        self.assertEqual(rows[1:], original[1:])


if __name__ == "__main__":
    unittest.main()
