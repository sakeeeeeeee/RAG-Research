"""Canonical character and page mapping for preprocessed documents."""

from typing import Any


def build_source_text(
    processed_data: dict[str, Any],
) -> tuple[str, list[dict[str, int]]]:
    """Build the exact text used for chunking and its page ranges."""
    if "pages" not in processed_data:
        raise ValueError("JSON tidak memiliki data halaman.")

    text_parts: list[str] = []
    page_ranges: list[dict[str, int]] = []
    current_position = 0

    for page in processed_data["pages"]:
        page_text = page.get("text_for_chunking", "").strip()
        if not page_text:
            continue

        if text_parts:
            separator = "\n\n"
            text_parts.append(separator)
            current_position += len(separator)

        start_index = current_position
        text_parts.append(page_text)
        current_position += len(page_text)

        page_ranges.append({
            "page_number": page["page_number"],
            "start_index": start_index,
            "end_index": current_position,
        })

    full_text = "".join(text_parts)
    if not full_text.strip():
        raise ValueError("Tidak ada teks yang dapat di-chunk.")

    return full_text, page_ranges


def get_source_pages(
    start_index: int,
    end_index: int,
    page_ranges: list[dict[str, int]],
) -> list[int]:
    """Return 1-based PDF page numbers overlapped by a character range."""
    return [
        page["page_number"]
        for page in page_ranges
        if start_index < page["end_index"]
        and end_index > page["start_index"]
    ]
