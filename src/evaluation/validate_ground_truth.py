"""Read-only structural validation for the 75-question ground-truth CSV."""

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "evaluation" / "ground_truth.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_full25"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "results" / "validation"
EXPECTED_DOCUMENT_IDS = [f"DOC{i:02d}" for i in range(1, 26)]
EXPECTED_QUESTION_IDS = [f"Q{i:03d}" for i in range(1, 76)]
REQUIRED_FIELDS = {
    "question_id", "document_id", "query", "ground_truth", "source_pages"
}
PAGE_ITEM = re.compile(r"^\s*(\d+)\s*(?:[–—-]\s*(\d+))?\s*$")


def parse_source_pages(value: str) -> list[int]:
    """Parse comma-separated PDF pages and inclusive ranges."""
    if not value or not value.strip():
        raise ValueError("source_pages kosong")

    pages = []
    for item in value.split(","):
        match = PAGE_ITEM.fullmatch(item)
        if not match:
            raise ValueError(f"format halaman tidak valid: {item.strip()!r}")
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start:
            raise ValueError(f"rentang halaman tidak valid: {item.strip()!r}")
        pages.extend(range(start, end + 1))
    return sorted(set(pages))


def validate_ground_truth_rows(
    rows: list[dict[str, str]],
    page_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Return structural issues; never edits or rewrites reference answers."""
    issues: list[dict[str, Any]] = []

    if len(rows) != 75:
        issues.append({"severity": "ERROR", "row": "", "field": "row_count", "message": f"expected 75 rows, found {len(rows)}"})

    ids = [row.get("question_id", "").strip() for row in rows]
    duplicates = [question_id for question_id, count in Counter(ids).items() if question_id and count > 1]
    for question_id in duplicates:
        issues.append({"severity": "ERROR", "row": question_id, "field": "question_id", "message": "duplicate question_id"})

    if ids != EXPECTED_QUESTION_IDS:
        issues.append({"severity": "ERROR", "row": "", "field": "question_id", "message": "IDs must be Q001–Q075 in dataset order"})

    counts = Counter(row.get("document_id", "").strip() for row in rows)
    if sorted(counts) != EXPECTED_DOCUMENT_IDS:
        issues.append({"severity": "ERROR", "row": "", "field": "document_id", "message": "document_id set does not match DOC01–DOC25"})

    for document_id in EXPECTED_DOCUMENT_IDS:
        if counts[document_id] != 3:
            issues.append({"severity": "ERROR", "row": document_id, "field": "document_id", "message": f"expected 3 questions, found {counts[document_id]}"})

    for line_number, row in enumerate(rows, start=2):
        question_id = row.get("question_id", "")
        document_id = row.get("document_id", "")
        for field in ("question_id", "document_id", "query", "ground_truth", "source_pages"):
            if not row.get(field, "").strip():
                issues.append({"severity": "ERROR", "row": question_id or line_number, "field": field, "message": "required value is empty"})

        if document_id not in page_counts:
            continue
        try:
            pages = parse_source_pages(row.get("source_pages", ""))
        except ValueError as error:
            issues.append({"severity": "ERROR", "row": question_id or line_number, "field": "source_pages", "message": str(error)})
            continue

        page_count = page_counts[document_id]
        invalid = [page for page in pages if page > page_count]
        if invalid:
            issues.append({"severity": "ERROR", "row": question_id or line_number, "field": "source_pages", "message": f"page(s) exceed PDF page count {page_count}: {invalid}"})

    return issues


def load_page_counts(processed_dir: Path) -> dict[str, int]:
    page_counts = {}
    for document_id in EXPECTED_DOCUMENT_IDS:
        path = processed_dir / f"{document_id}.json"
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            page_counts[document_id] = int(data["total_pages"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return page_counts


def read_dataset(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_FIELDS - columns)
        rows = [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in reader
        ]
    return rows, missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ground-truth structure without modifying it.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows, missing_columns = read_dataset(args.dataset)
    page_counts = load_page_counts(args.processed_dir)
    issues = validate_ground_truth_rows(rows, page_counts)
    for column in missing_columns:
        issues.append({"severity": "ERROR", "row": "", "field": "column", "message": f"missing required column: {column}"})
    for document_id in EXPECTED_DOCUMENT_IDS:
        if document_id not in page_counts:
            issues.append({"severity": "ERROR", "row": document_id, "field": "processed_document", "message": "missing or invalid processed document/page count"})

    args.report_dir.mkdir(parents=True, exist_ok=True)
    output = args.output or args.report_dir / (
        f"ground_truth_validation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("severity", "row", "field", "message"))
        writer.writeheader()
        writer.writerows(issues)

    errors = sum(issue["severity"] == "ERROR" for issue in issues)
    print(f"Pertanyaan: {len(rows)} | Dokumen: {len(set(row.get('document_id', '') for row in rows))}")
    print(f"Masalah struktur: {errors}")
    print("Catatan: validasi ini tidak menilai kebenaran semantik jawaban; tinjauan terhadap PDF tetap diperlukan.")
    print(f"Laporan baru: {output}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
