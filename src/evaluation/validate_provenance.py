"""Exact, read-only validation of chunk text offsets and PDF pages."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.chunking.source_mapping import build_source_text, get_source_pages


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks_full25"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed_full25"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "results" / "validation"
DOCUMENT_IDS = [f"DOC{i:02d}" for i in range(1, 26)]
STRATEGIES = ("fixed_size", "recursive_character", "semantic")
FIELDS = (
    "document_id",
    "strategy",
    "chunk_id",
    "status",
    "offset_valid",
    "exact_text_match",
    "pages_match",
    "source_replacement_count",
    "chunk_replacement_count",
    "source_replacement_positions",
    "chunk_replacement_positions",
    "message",
)


def validate_chunk_provenance(
    processed_data: dict[str, Any],
    chunk_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate exact source substring and source-page mapping per chunk."""
    source_text, page_ranges = build_source_text(processed_data)
    rows = []

    for chunk in chunk_data.get("chunks", []):
        chunk_id = str(chunk.get("chunk_id", ""))
        start = chunk.get("source_char_start")
        end = chunk.get("source_char_end")
        text = chunk.get("text")
        offset_valid = (
            isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(end, int)
            and not isinstance(end, bool)
            and 0 <= start <= end <= len(source_text)
        )

        exact_match = (
            offset_valid
            and isinstance(text, str)
            and source_text[start:end] == text
        )

        expected_pages = (
            get_source_pages(start, end, page_ranges)
            if offset_valid else []
        )
        recorded_pages = chunk.get("page_numbers")
        pages_match = (
            offset_valid
            and isinstance(recorded_pages, list)
            and recorded_pages == expected_pages
            and chunk.get("page_start") == (min(expected_pages) if expected_pages else None)
            and chunk.get("page_end") == (max(expected_pages) if expected_pages else None)
        )

        source_span = source_text[start:end] if offset_valid else ""
        source_positions = [
            start + index
            for index, char in enumerate(source_span)
            if char == "\ufffd"
        ]
        chunk_positions = [
            index
            for index, char in enumerate(text if isinstance(text, str) else "")
            if char == "\ufffd"
        ]

        messages = []
        if not offset_valid:
            messages.append("invalid_or_out_of_bounds_character_range")
        elif not exact_match:
            messages.append("chunk_text_differs_from_source_substring")
        if not pages_match:
            messages.append("recorded_pages_differ_from_source_range")
        if source_positions or chunk_positions:
            messages.append("replacement_character_present")

        rows.append({
            "document_id": chunk.get("document_id", chunk_data.get("document_id", "")),
            "strategy": chunk.get("strategy", chunk_data.get("strategy", "")),
            "chunk_id": chunk_id,
            "status": "PASS" if exact_match and pages_match else "FAIL",
            "offset_valid": offset_valid,
            "exact_text_match": bool(exact_match),
            "pages_match": bool(pages_match),
            "source_replacement_count": len(source_positions),
            "chunk_replacement_count": len(chunk_positions),
            "source_replacement_positions": ";".join(map(str, source_positions)),
            "chunk_replacement_positions": ";".join(map(str, chunk_positions)),
            "message": ";".join(messages),
        })

    return rows


def audit_directories(
    chunks_dir: Path,
    processed_dir: Path,
) -> list[dict[str, Any]]:
    """Audit all expected document/strategy files without modifying them."""
    rows = []
    for document_id in DOCUMENT_IDS:
        processed_path = processed_dir / f"{document_id}.json"
        if not processed_path.exists():
            rows.append({
                "document_id": document_id,
                "strategy": "",
                "chunk_id": "",
                "status": "ERROR",
                "offset_valid": False,
                "exact_text_match": False,
                "pages_match": False,
                "source_replacement_count": 0,
                "chunk_replacement_count": 0,
                "source_replacement_positions": "",
                "chunk_replacement_positions": "",
                "message": f"processed_file_missing:{processed_path.name}",
            })
            continue

        try:
            processed_data = json.loads(processed_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            rows.append({
                "document_id": document_id,
                "strategy": "",
                "chunk_id": "",
                "status": "ERROR",
                "offset_valid": False,
                "exact_text_match": False,
                "pages_match": False,
                "source_replacement_count": 0,
                "chunk_replacement_count": 0,
                "source_replacement_positions": "",
                "chunk_replacement_positions": "",
                "message": f"processed_json_error:{type(error).__name__}",
            })
            continue

        for strategy in STRATEGIES:
            chunk_path = chunks_dir / f"{document_id}_{strategy}.json"
            if not chunk_path.exists():
                rows.append({
                    "document_id": document_id,
                    "strategy": strategy,
                    "chunk_id": "",
                    "status": "ERROR",
                    "offset_valid": False,
                    "exact_text_match": False,
                    "pages_match": False,
                    "source_replacement_count": 0,
                    "chunk_replacement_count": 0,
                    "source_replacement_positions": "",
                    "chunk_replacement_positions": "",
                    "message": f"chunk_file_missing:{chunk_path.name}",
                })
                continue

            try:
                chunk_data = json.loads(chunk_path.read_text(encoding="utf-8"))
                rows.extend(validate_chunk_provenance(processed_data, chunk_data))
            except (OSError, json.JSONDecodeError, ValueError, KeyError) as error:
                rows.append({
                    "document_id": document_id,
                    "strategy": strategy,
                    "chunk_id": "",
                    "status": "ERROR",
                    "offset_valid": False,
                    "exact_text_match": False,
                    "pages_match": False,
                    "source_replacement_count": 0,
                    "chunk_replacement_count": 0,
                    "source_replacement_positions": "",
                    "chunk_replacement_positions": "",
                    "message": f"audit_error:{type(error).__name__}:{error}",
                })

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only exact validation of chunk offsets and source pages."
    )
    parser.add_argument("--chunks-dir", type=Path, default=DEFAULT_CHUNKS_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = audit_directories(args.chunks_dir, args.processed_dir)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    output = args.output or args.report_dir / (
        f"provenance_audit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    passed = sum(row["status"] == "PASS" for row in rows)
    failed = sum(row["status"] != "PASS" for row in rows)
    replacement_characters = sum(
        row["chunk_replacement_count"] for row in rows
    )
    print(f"Chunks diperiksa: {len(rows)}")
    print(f"PASS: {passed} | FAIL/ERROR: {failed}")
    print(f"U+FFFD dalam teks chunk: {replacement_characters}")
    print(f"Laporan baru: {output}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
