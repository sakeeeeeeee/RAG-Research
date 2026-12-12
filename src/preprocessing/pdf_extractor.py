
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pymupdf


# Menghapus karakter kontrol yang tidak diperlukan.
# Tab dan newline tetap dipertahankan.
CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]"
)

# Mengenali nomor halaman yang berdiri sendiri.
PAGE_NUMBER_PATTERN = re.compile(
    r"^(?:\d{1,4}|[ivxlcdm]{1,8})$",
    re.IGNORECASE
)

# Mendeteksi kemungkinan kata yang terpotong karena pergantian baris.
# Contoh: pene-\nliti -> kandidat peneliti.
HYPHENATION_PATTERN = re.compile(
    r"(?P<left>[A-Za-zÀ-ÿ]+)-[ \t]*\r?\n"
    r"[ \t]*(?P<right>[a-zà-ÿ][A-Za-zÀ-ÿ]*)"
)


def clean_page_text(raw_text: str) -> tuple[str, list[str]]:
    """
    Membersihkan teks halaman tanpa menghilangkan
    pemisah paragraf dan karakter Unicode yang bermakna.
    """

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHARS.sub("", text)

    lines = text.split("\n")
    removed_page_numbers = []

    # Periksa nomor halaman di bagian awal.
    while lines and PAGE_NUMBER_PATTERN.fullmatch(lines[0].strip()):
        removed_page_numbers.append(lines.pop(0).strip())

    # Periksa nomor halaman di bagian akhir.
    while lines and PAGE_NUMBER_PATTERN.fullmatch(lines[-1].strip()):
        removed_page_numbers.append(lines.pop().strip())

    text = "\n".join(lines)

    # Normalisasi spasi tanpa meratakan seluruh paragraf.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip(), removed_page_numbers


def find_hyphenation_candidates(text: str) -> list[dict[str, str]]:
    """
    Mencatat kandidat kata terpotong.
    Belum melakukan penggabungan otomatis.
    """

    candidates = []

    for match in HYPHENATION_PATTERN.finditer(text):
        left = match.group("left")
        right = match.group("right")

        candidates.append({
            "original": f"{left}-\\n{right}",
            "suggestion": left + right
        })

    return candidates

def get_margin_text_candidates(page) -> list[str]:
    """
    Mengambil teks dari blok yang berada di area
    margin atas dan bawah halaman berdasarkan koordinat PDF.
    """

    page_height = page.rect.height
    top_limit = page_height * 0.15
    bottom_limit = page_height * 0.85

    candidates = []

    blocks = page.get_text("blocks", sort=False)

    for block in blocks:
        if len(block) < 5:
            continue

        x0, y0, x1, y1, block_text = block[:5]

        is_top = y1 <= top_limit
        is_bottom = y0 >= bottom_limit

        if not (is_top or is_bottom):
            continue

        for line in str(block_text).splitlines():
            line = re.sub(r"\s+", " ", line).strip()

            if line and len(line) <= 180:
                candidates.append(line)

    return candidates

def normalize_margin_line(line: str) -> str:
    normalized = re.sub(r"\s+", " ", line).strip().upper()
    normalized = re.sub(r"\d+", "#", normalized)
    return normalized

def find_repeated_margin_lines(
    pages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Mengidentifikasi kandidat header/footer berdasarkan
    teks berulang pada margin fisik halaman.
    """

    occurrences = defaultdict(dict)

    for page in pages:
        for line in page.get("margin_text_candidates", []):

            normalized = normalize_margin_line(line)

            if len(normalized) <= 180:
                occurrences[normalized][
                    page["page_number"]
                ] = line

    min_occurrences = max(
        2,
        math.ceil(len(pages) * 0.5)
    )

    repeated = []

    for normalized, page_lines in occurrences.items():

        if len(page_lines) >= min_occurrences:

            representative = next(iter(page_lines.values()))

            repeated.append({
                "line": representative,
                "normalized_line": normalized,
                "page_numbers": sorted(page_lines.keys()),
                "occurrences": len(page_lines)
            })

    return sorted(
        repeated,
        key=lambda item: item["occurrences"],
        reverse=True
    )


def extract_pdf(
    pdf_path: Path,
    document_id: str
) -> dict[str, Any]:
    """
    Mengekstrak teks PDF per halaman dan mempertahankan
    metadata sumber dokumen.
    """

    if not pdf_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("File input harus berformat PDF.")

    pages_data = []

    with pymupdf.open(pdf_path) as pdf:
        metadata = pdf.metadata or {}
        total_pages = len(pdf)

        for page_index, page in enumerate(pdf):
            page_number = page_index + 1

            raw_text = page.get_text("text", sort=False) or ""

            cleaned_text, removed_numbers = clean_page_text(
                raw_text
            )

            status = "ok" if cleaned_text else "no_text"

            page_data = {
                "page_number": page_number,
                "status": status,
                "text_raw": raw_text,
                "text_cleaned": cleaned_text,
                "removed_page_numbers": removed_numbers,
                "hyphenation_candidates": (
                    find_hyphenation_candidates(cleaned_text)
                ),
                "margin_text_candidates": get_margin_text_candidates(page)
            }

            pages_data.append(page_data)

            if status == "no_text":
                print(
                    f"Peringatan: halaman {page_number} "
                    "tidak menghasilkan teks."
                )

    pages_without_text = [
        page["page_number"]
        for page in pages_data
        if page["status"] == "no_text"
    ]

    # Identifikasi kandidat header/footer berulang.
    repeated_margin_candidates = find_repeated_margin_lines(
        pages_data
    )

    repeated_margin_keys = {
        item["normalized_line"]
        for item in repeated_margin_candidates
    }

    # Buat teks khusus untuk proses chunking.
    for page_data in pages_data:
        kept_lines = []
        removed_lines = []

        for line in page_data["text_cleaned"].splitlines():
            if normalize_margin_line(line) in repeated_margin_keys:
                removed_lines.append(line)
            else:
                kept_lines.append(line)

        page_data["text_for_chunking"] = "\n".join(
            kept_lines
        ).strip()

        # Catat baris yang dikeluarkan untuk audit.
        page_data["removed_repeated_margin_lines"] = removed_lines

    # Gabungan teks normalisasi tanpa menghapus header/footer.
    full_text = "\n\n".join(
        page["text_cleaned"]
        for page in pages_data
        if page["text_cleaned"]
    )

    # Gabungan teks yang akan digunakan untuk chunking.
    full_text_for_chunking = "\n\n".join(
        page["text_for_chunking"]
        for page in pages_data
        if page["text_for_chunking"]
    )

    result = {
        "schema_version": "1.0",
        "document_id": document_id,
        "source_file": pdf_path.name,
        "document_title": metadata.get("title") or pdf_path.stem,
        "total_pages": len(pages_data),
        "pages_with_text": len(pages_data) - len(pages_without_text),
        "pages_without_text": pages_without_text,
        "repeated_margin_line_candidates": repeated_margin_candidates,
        "pages": pages_data,
        "full_text": full_text,
        "full_text_for_chunking": full_text_for_chunking
    }

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ekstraksi teks PDF untuk penelitian RAG."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Lokasi file PDF yang akan diekstrak."
    )

    parser.add_argument(
        "--document-id",
        default=None,
        help="Kode dokumen, misalnya DOC01."
    )

    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Folder penyimpanan hasil JSON."
    )

    args = parser.parse_args()

    pdf_path = Path(args.input)
    document_id = args.document_id or pdf_path.stem
    output_dir = Path(args.output_dir)

    try:
        print(f"Memproses: {pdf_path.name}")

        result = extract_pdf(pdf_path, document_id)

        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"{document_id}.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("\nEkstraksi selesai.")
        print(f"Kode dokumen       : {document_id}")
        print(f"Jumlah halaman     : {result['total_pages']}")
        print(f"Halaman berteks    : {result['pages_with_text']}")
        print(f"Halaman tanpa teks : {len(result['pages_without_text'])}")
        print(
            "Kandidat hyphenation:",
            sum(
                len(page["hyphenation_candidates"])
                for page in result["pages"]
            )
        )
        print(
            "Kandidat header/footer:",
            len(result["repeated_margin_line_candidates"])
        )
        print(f"Hasil JSON         : {output_path}")

        return 0

    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
