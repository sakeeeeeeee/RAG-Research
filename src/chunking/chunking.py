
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
from .source_mapping import build_source_text, get_source_pages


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


def resolve_exact_start_index(
    source_text: str,
    chunk_text: str,
    reported_start: Any,
    previous_start: int,
    previous_end: int,
) -> int:
    """Resolve a splitter offset only from an exact, ordered substring match."""
    if (
        isinstance(reported_start, int)
        and not isinstance(reported_start, bool)
        and reported_start > previous_start
        and source_text[reported_start:reported_start + len(chunk_text)] == chunk_text
    ):
        return reported_start

    candidates = []
    position = source_text.find(chunk_text, max(0, previous_start + 1))
    while position >= 0:
        candidates.append(position)
        position = source_text.find(chunk_text, position + 1)

    if not candidates:
        raise ValueError(
            "Chunk tidak dapat dicocokkan secara exact dan berurutan "
            "dengan teks sumber."
        )

    if len(candidates) == 1:
        return candidates[0]

    # Teks identik dapat muncul beberapa kali. Gunakan overlap token yang
    # diharapkan hanya untuk membedakan kandidat exact; jika masih seri,
    # hentikan alih-alih menebak lokasi sumber.
    scored = []
    for candidate in candidates:
        if previous_end > candidate:
            overlap_tokens = count_tokens(source_text[candidate:previous_end])
        else:
            overlap_tokens = 0
        scored.append((abs(overlap_tokens - CHUNK_OVERLAP), candidate))

    scored.sort()
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        raise ValueError(
            "Chunk memiliki beberapa kecocokan exact dengan skor overlap "
            "yang sama; posisi tidak dapat dipilih tanpa keputusan manual."
        )
    return scored[0][1]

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

    full_text, page_ranges = build_source_text(data)
    return data, full_text, page_ranges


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

    source_document = Document(
        page_content=full_text,
        metadata={
            "document_id": document_id,
            "source_file": source_file,
        },
    )

    if strategy == "fixed_size":
        split_documents = split_fixed_size_unicode_safe(
            full_text,
            source_document.metadata,
        )
    elif strategy == "recursive_character":
        splitter = create_splitter(strategy)
        split_documents = splitter.split_documents(
            [source_document]
        )
    else:
        raise ValueError(f"Strategi tidak dikenal: {strategy}")

    chunks = []
    previous_start = -1
    previous_end = 0

    for index, document in enumerate(split_documents, start=1):
        raw_chunk = document.page_content
        chunk_text = raw_chunk.strip()

        if not chunk_text:
            continue

        reported_start = document.metadata.get("start_index")
        leading_whitespace = len(raw_chunk) - len(raw_chunk.lstrip())
        start_index = resolve_exact_start_index(
            source_text=full_text,
            chunk_text=chunk_text,
            reported_start=(
                reported_start + leading_whitespace
                if isinstance(reported_start, int)
                and not isinstance(reported_start, bool)
                else reported_start
            ),
            previous_start=previous_start,
            previous_end=previous_end,
        )
        end_index = start_index + len(chunk_text)

        if full_text[start_index:end_index] != chunk_text:
            raise ValueError(
                f"Teks chunk {index} tidak cocok dengan substring "
                "sumber pada rentang karakter yang dilaporkan. "
                "Chunk tidak disimpan agar offset yang salah tidak "
                "diterima sebagai valid."
            )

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
        previous_start = start_index
        previous_end = end_index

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
