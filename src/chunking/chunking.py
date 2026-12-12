
import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any
from bisect import bisect_left, bisect_right

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


# Parameter penelitian berdasarkan Bab III.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Batas pengaman untuk mengantisipasi perubahan
# tokenisasi setelah token dikonversi kembali menjadi teks.
SPLITTER_CHUNK_SIZE = CHUNK_SIZE - 1

ENCODING_NAME = "cl100k_base"

ENCODING = tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    """Menghitung jumlah token menggunakan cl100k_base."""
    return len(ENCODING.encode(text))

def split_fixed_size_unicode_safe(
    full_text: str,
    metadata: dict[str, Any],
) -> list[Document]:
    """
    Token-based splitting dengan batas karakter Unicode yang aman.

    Target internal: 999 token.
    Overlap: 200 token.

    Semua chunk merupakan substring asli dari full_text.
    """

    token_ids = ENCODING.encode(full_text)

    if not token_ids:
        return []

    # Ambil representasi byte dari setiap token.
    token_bytes = ENCODING.decode_tokens_bytes(token_ids)

    source_bytes = full_text.encode("utf-8")

    if b"".join(token_bytes) != source_bytes:
        raise ValueError(
            "Hasil decoding token tidak sama dengan teks sumber."
        )

    # Pemetaan batas byte ke indeks karakter Python.
    byte_to_char = {0: 0}
    byte_position = 0

    for char_index, char in enumerate(full_text, start=1):
        byte_position += len(char.encode("utf-8"))
        byte_to_char[byte_position] = char_index

    # Cari batas token yang juga merupakan batas karakter Unicode.
    safe_boundaries = [(0, 0)]
    byte_position = 0

    for token_index, token_part in enumerate(token_bytes, start=1):
        byte_position += len(token_part)

        char_index = byte_to_char.get(byte_position)

        if char_index is not None:
            safe_boundaries.append(
                (token_index, char_index)
            )

    if safe_boundaries[-1] != (
        len(token_ids),
        len(full_text),
    ):
        raise ValueError(
            "Tidak berhasil menentukan batas akhir teks."
        )

    safe_token_indices = [
        item[0] for item in safe_boundaries
    ]

    char_by_token = dict(safe_boundaries)

    documents = []
    start_token = 0

    while start_token < len(token_ids):

        start_char = char_by_token[start_token]

        max_end_token = min(
            start_token + SPLITTER_CHUNK_SIZE,
            len(token_ids),
        )

        end_position = (
            bisect_right(
                safe_token_indices,
                max_end_token,
            ) - 1
        )

        if (
            end_position < 0
            or safe_token_indices[end_position] <= start_token
        ):
            end_position = bisect_right(
                safe_token_indices,
                start_token,
            )

        # Pastikan teks tidak melebihi batas token.
        while True:

            if end_position >= len(safe_boundaries):
                raise ValueError(
                    "Batas akhir chunk tidak ditemukan."
                )

            end_token, end_char = safe_boundaries[end_position]

            raw_text = full_text[start_char:end_char]
            chunk_text = raw_text.strip()

            if chunk_text:
                leading_whitespace = (
                    len(raw_text) - len(raw_text.lstrip())
                )

                actual_start = (
                    start_char + leading_whitespace
                )

                actual_token_count = count_tokens(chunk_text)

                if actual_token_count <= SPLITTER_CHUNK_SIZE:
                    break

            end_position -= 1

            if (
                end_position < 0
                or safe_token_indices[end_position] <= start_token
            ):
                raise ValueError(
                    "Tidak dapat membuat chunk yang memenuhi "
                    "batas token."
                )

        documents.append(
            Document(
                page_content=chunk_text,
                metadata={
                    **metadata,
                    "start_index": actual_start,
                },
            )
        )

        if end_token >= len(token_ids):
            break

        # Mempertahankan overlap berdasarkan token sumber.
        desired_next_start = max(
            start_token + 1,
            end_token - CHUNK_OVERLAP,
        )

        next_position = bisect_left(
            safe_token_indices,
            desired_next_start,
        )

        if next_position >= len(safe_token_indices):
            break

        next_start_token = safe_token_indices[next_position]

        if next_start_token >= end_token:
            next_start_token = end_token

        if next_start_token <= start_token:
            next_position = bisect_right(
                safe_token_indices,
                start_token,
            )

            if next_position >= len(safe_token_indices):
                break

            next_start_token = safe_token_indices[next_position]

        start_token = next_start_token

    return documents

def load_processed_document(
    input_path: Path,
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """
    Membaca JSON hasil preprocessing dan menggabungkan
    teks antarhalaman sambil mempertahankan posisi halaman.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"File preprocessing tidak ditemukan: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if "pages" not in data:
        raise ValueError("JSON tidak memiliki data halaman.")

    text_parts = []
    page_ranges = []
    current_position = 0

    for page in data["pages"]:
        page_text = page.get("text_for_chunking", "").strip()

        if not page_text:
            continue

        # Mempertahankan pemisah antarkolom halaman.
        if text_parts:
            separator = "\n\n"
            text_parts.append(separator)
            current_position += len(separator)

        start_index = current_position

        text_parts.append(page_text)
        current_position += len(page_text)

        end_index = current_position

        page_ranges.append({
            "page_number": page["page_number"],
            "start_index": start_index,
            "end_index": end_index,
        })

    full_text = "".join(text_parts)

    if not full_text.strip():
        raise ValueError("Tidak ada teks yang dapat di-chunk.")

    return data, full_text, page_ranges


def get_source_pages(
    start_index: int,
    end_index: int,
    page_ranges: list[dict[str, Any]],
) -> list[int]:
    """Menentukan halaman sumber berdasarkan posisi karakter chunk."""

    pages = []

    for page in page_ranges:
        overlaps = (
            start_index < page["end_index"]
            and end_index > page["start_index"]
        )

        if overlaps:
            pages.append(page["page_number"])

    return pages


def create_splitter(strategy: str):
    """Membuat splitter sesuai strategi penelitian."""

    

    if strategy == "recursive_character":
        return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name=ENCODING_NAME,
            chunk_size=SPLITTER_CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
            keep_separator="end",
            strip_whitespace=True,
            add_start_index=True,
        )

    raise ValueError(f"Strategi tidak dikenal: {strategy}")


def run_chunking(
    input_path: Path,
    output_dir: Path,
    strategy: str,
) -> dict[str, Any]:
    """Menjalankan satu strategi chunking dan menyimpan hasilnya."""

    source_data, full_text, page_ranges = (
        load_processed_document(input_path)
    )

    document_id = source_data["document_id"]
    source_file = source_data["source_file"]

    if strategy == "fixed_size":
        split_documents = split_fixed_size_unicode_safe(
            full_text,
            source_document.metadata,
        )
    else:
        splitter = create_splitter(strategy)
        split_documents = splitter.split_documents(
            [source_document]
        )

    source_document = Document(
        page_content=full_text,
        metadata={
            "document_id": document_id,
            "source_file": source_file,
        },
    )

    split_documents = splitter.split_documents([source_document])

    chunks = []

    for index, document in enumerate(split_documents, start=1):
        chunk_text = document.page_content.strip()

        if not chunk_text:
            continue

        start_index = document.metadata.get("start_index")

        if start_index is None:
            raise ValueError(
                "Posisi awal chunk tidak ditemukan. "
                "Periksa konfigurasi add_start_index."
            )

        end_index = start_index + len(chunk_text)

        source_pages = get_source_pages(
            start_index,
            end_index,
            page_ranges,
        )

        if not source_pages:
            raise ValueError(
                f"Halaman sumber tidak ditemukan untuk chunk {index}."
            )

        token_total = count_tokens(chunk_text)

        if token_total > CHUNK_SIZE:
            raise ValueError(
                f"Chunk {index} melebihi batas: {token_total} token."
            )

        chunks.append({
            "chunk_id": (
                f"{document_id}_{strategy.upper()}_{index:04d}"
            ),
            "chunk_index": index,
            "document_id": document_id,
            "source_file": source_file,
            "strategy": strategy,
            "text": chunk_text,
            "token_count": token_total,
            "page_numbers": source_pages,
            "page_start": min(source_pages),
            "page_end": max(source_pages),
            "source_char_start": start_index,
            "source_char_end": end_index,
        })

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"{document_id}_{strategy}.json"
    )

    token_counts = [
        chunk["token_count"] for chunk in chunks
    ]

    result = {
        "document_id": document_id,
        "source_file": source_file,
        "strategy": strategy,
        "parameters": {
            "chunk_size": CHUNK_SIZE,
            "internal_splitter_chunk_size": SPLITTER_CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "encoding": ENCODING_NAME,
        },
        "total_chunks": len(chunks),
        "statistics": {
            "average_tokens": (
                round(statistics.mean(token_counts), 2)
                if token_counts else 0
            ),
            "minimum_tokens": (
                min(token_counts) if token_counts else 0
            ),
            "maximum_tokens": (
                max(token_counts) if token_counts else 0
            ),
        },
        "chunks": chunks,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nStrategi             : {strategy}")
    print(f"Dokumen              : {document_id}")
    print(f"Jumlah chunk         : {len(chunks)}")
    print(
        f"Rata-rata token      : "
        f"{result['statistics']['average_tokens']}"
    )
    print(
        f"Token minimum        : "
        f"{result['statistics']['minimum_tokens']}"
    )
    print(
        f"Token maksimum       : "
        f"{result['statistics']['maximum_tokens']}"
    )
    print(f"File hasil           : {output_path}")

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chunking dokumen akademik untuk penelitian RAG."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Lokasi JSON hasil preprocessing.",
    )

    parser.add_argument(
        "--strategy",
        choices=["fixed", "recursive", "both"],
        default="both",
        help="Strategi chunking yang akan dijalankan.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/chunks",
        help="Folder penyimpanan hasil chunking.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    strategy_map = {
        "fixed": ["fixed_size"],
        "recursive": ["recursive_character"],
        "both": ["fixed_size", "recursive_character"],
    }

    try:
        for strategy in strategy_map[args.strategy]:
            run_chunking(
                input_path=input_path,
                output_dir=output_dir,
                strategy=strategy,
            )

        print("\nProses chunking selesai.")
        return 0

    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
