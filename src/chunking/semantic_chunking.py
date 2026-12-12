
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .chunking import (
    load_processed_document,
    count_tokens,
    get_source_pages,
)


# ==========================================
# PARAMETER PENELITIAN
# ==========================================

EMBEDDING_MODEL = "text-embedding-3-small"

MAX_CHUNK_SIZE = 1000
MIN_CHUNK_SIZE = 200

BREAKPOINT_PERCENTILE = 90

ENCODING_NAME = "cl100k_base"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)


# Singkatan umum yang tidak langsung dianggap
# sebagai akhir kalimat.
ABBREVIATIONS = {
    "dr.", "prof.", "ir.", "no.", "vol.",
    "hlm.", "hal.", "dkk.", "dll.", "dst.",
    "e.g.", "i.e.", "et al.", "s.kom.", "m.si."
}


# ==========================================
# 1. PEMISAHAN KALIMAT
# ==========================================

def split_sentences_with_offsets(text: str):
    """
    Memisahkan teks menjadi kalimat dan mempertahankan
    posisi karakter setiap kalimat pada teks sumber.
    """

    spans = []
    cursor = 0

    pattern = re.compile(
        r'[.!?](?:["”’)\]]*)?(?=\s|$)'
    )

    for match in pattern.finditer(text):
        candidate = text[cursor:match.end()].strip()

        if not candidate:
            continue

        last_token = candidate.lower().split()[-1]

        # Hindari pemisahan langsung pada singkatan.
        if (
            match.group(0).startswith(".")
            and last_token in ABBREVIATIONS
        ):
            continue

        start = cursor
        while start < match.end() and text[start].isspace():
            start += 1

        end = match.end()

        while end > start and text[end - 1].isspace():
            end -= 1

        if end > start:
            spans.append((start, end))

        cursor = match.end()

    # Menyimpan sisa teks yang tidak diakhiri tanda baca.
    tail_start = cursor

    while tail_start < len(text) and text[tail_start].isspace():
        tail_start += 1

    tail_end = len(text.rstrip())

    if tail_end > tail_start:
        spans.append((tail_start, tail_end))

    return spans


# ==========================================
# 2. COSINE DISTANCE
# ==========================================

def cosine_distance(vector_a, vector_b):
    """Menghitung cosine distance dua embedding."""

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 1.0

    similarity = dot_product / (norm_a * norm_b)

    # Menghindari nilai similarity di luar rentang
    # akibat pembulatan numerik.
    similarity = max(-1.0, min(1.0, similarity))

    return 1.0 - similarity


def calculate_percentile(values, percentile):
    """Menghitung percentile dengan interpolasi linear."""

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


# ==========================================
# 3. PEMBENTUKAN SEGMENT SEMANTIK
# ==========================================

def create_semantic_groups(
    text,
    sentence_spans,
    distances,
    threshold,
):
    """Membuat kelompok kalimat berdasarkan breakpoint."""

    total_sentences = len(sentence_spans)

    if total_sentences == 0:
        return []

    if threshold is None:
        return [(0, total_sentences)]

    groups = []
    group_start = 0

    for index, distance in enumerate(distances):

        if distance > threshold:
            groups.append((group_start, index + 1))
            group_start = index + 1

    groups.append((group_start, total_sentences))

    return groups


def group_character_bounds(group, sentence_spans):
    """Mengambil batas karakter sebuah kelompok kalimat."""

    start_sentence, end_sentence = group

    return (
        sentence_spans[start_sentence][0],
        sentence_spans[end_sentence - 1][1],
    )


def group_token_count(group, text, sentence_spans):
    start, end = group_character_bounds(
        group,
        sentence_spans,
    )

    return count_tokens(text[start:end].strip())


# ==========================================
# 4. MEMENUHI UKURAN MINIMUM
# ==========================================

def merge_small_semantic_groups(
    groups,
    text,
    sentence_spans,
    distances,
):
    """
    Menggabungkan kelompok yang berukuran kurang dari
    200 token dengan kelompok tetangga yang paling
    dekat secara semantik, selama batas 1000 token
    tidak terlampaui.
    """

    groups = list(groups)

    while True:
        merged = False

        for index, group in enumerate(groups):

            token_total = group_token_count(
                group, text, sentence_spans
            )

            if token_total >= MIN_CHUNK_SIZE:
                continue

            candidates = []

            # Kandidat penggabungan ke kiri.
            if index > 0:
                left_group = groups[index - 1]

                combined = (
                    left_group[0],
                    group[1],
                )

                combined_tokens = group_token_count(
                    combined, text, sentence_spans
                )

                boundary_distance = distances[group[0] - 1]

                if combined_tokens <= MAX_CHUNK_SIZE:
                    candidates.append((
                        boundary_distance,
                        combined_tokens,
                        "left",
                    ))

            # Kandidat penggabungan ke kanan.
            if index < len(groups) - 1:
                right_group = groups[index + 1]

                combined = (
                    group[0],
                    right_group[1],
                )

                combined_tokens = group_token_count(
                    combined, text, sentence_spans
                )

                boundary_distance = distances[group[1] - 1]

                if combined_tokens <= MAX_CHUNK_SIZE:
                    candidates.append((
                        boundary_distance,
                        combined_tokens,
                        "right",
                    ))

            if not candidates:
                continue

            # Gabungkan melewati batas dengan jarak semantik
            # terkecil agar kedua bagian relatif dekat.
            candidates.sort(key=lambda item: item[0])

            direction = candidates[0][2]

            if direction == "left":
                previous = groups[index - 1]

                groups[index - 1] = (
                    previous[0],
                    group[1],
                )

                groups.pop(index)

            else:
                following = groups[index + 1]

                groups[index] = (
                    group[0],
                    following[1],
                )

                groups.pop(index + 1)

            merged = True
            break

        if not merged:
            break

    return groups


# ==========================================
# 5. MEMECAH KELOMPOK YANG TERLALU BESAR
# ==========================================

def split_oversized_segment(text, start, end):
    """
    Jika segment melebihi 1000 token, pecah kembali
    menggunakan separator struktural tanpa overlap tetap.
    """

    segment_text = text[start:end]

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=ENCODING_NAME,
        chunk_size=MAX_CHUNK_SIZE,
        chunk_overlap=0,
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

    documents = splitter.create_documents([segment_text])

    ranges = []
    search_position = 0

    for document in documents:
        chunk_text = document.page_content

        local_start = document.metadata.get("start_index")

        if local_start is None:
            local_start = segment_text.find(
                chunk_text,
                search_position,
            )

        if local_start < 0:
            raise ValueError(
                "Gagal menentukan posisi chunk hasil pemisahan."
            )

        local_end = local_start + len(chunk_text)

        ranges.append((
            start + local_start,
            start + local_end,
        ))

        search_position = local_end

    return ranges



def rebalance_pair_by_sentences(text, start, end):
    """
    Membagi ulang gabungan dua rentang berdasarkan batas kalimat.
    Kedua hasil harus memiliki 200-1000 token.
    """

    sentence_spans = [
        (s, e)
        for s, e in split_sentences_with_offsets(text)
        if s >= start and e <= end
    ]

    if len(sentence_spans) < 2:
        return None

    candidates = []

    for index in range(len(sentence_spans) - 1):
        cut = sentence_spans[index][1]

        left_text = text[start:cut].strip()
        right_text = text[cut:end].strip()

        if not left_text or not right_text:
            continue

        left_tokens = count_tokens(left_text)
        right_tokens = count_tokens(right_text)

        valid = (
            MIN_CHUNK_SIZE <= left_tokens <= MAX_CHUNK_SIZE
            and MIN_CHUNK_SIZE <= right_tokens <= MAX_CHUNK_SIZE
        )

        if valid:
            candidates.append({
                "balance": abs(left_tokens - right_tokens),
                "cut": cut,
                "left_tokens": left_tokens,
                "right_tokens": right_tokens,
            })

    if not candidates:
        return None

    # Pilih pemisahan yang menghasilkan ukuran paling seimbang.
    best = min(
        candidates,
        key=lambda item: item["balance"]
    )

    return [
        (start, best["cut"]),
        (best["cut"], end),
    ]


def merge_small_ranges(ranges, text):
    """
    Menangani chunk di bawah 200 token.

    Tahapan:
    1. Gabungkan dengan tetangga jika total <= 1000 token.
    2. Jika penggabungan melebihi 1000 token, lakukan
       rebalancing berdasarkan batas kalimat.
    3. Hentikan proses dengan error jika tidak ditemukan
       pembagian yang memenuhi batas minimum dan maksimum.
    """

    ranges = sorted(ranges)

    while True:

        small_index = None

        # Cari chunk pertama yang belum memenuhi minimum.
        for index, (start, end) in enumerate(ranges):
            token_total = count_tokens(text[start:end].strip())

            if token_total < MIN_CHUNK_SIZE:
                small_index = index
                break

        # Semua chunk sudah memenuhi ukuran minimum.
        if small_index is None:
            return ranges

        index = small_index
        start, end = ranges[index]

        # --------------------------------------
        # OPSI 1: Penggabungan langsung
        # --------------------------------------

        direct_candidates = []

        if index > 0:
            left_start = ranges[index - 1][0]
            combined_tokens = count_tokens(
                text[left_start:end].strip()
            )

            if combined_tokens <= MAX_CHUNK_SIZE:
                direct_candidates.append((
                    combined_tokens,
                    "left",
                ))

        if index < len(ranges) - 1:
            right_end = ranges[index + 1][1]
            combined_tokens = count_tokens(
                text[start:right_end].strip()
            )

            if combined_tokens <= MAX_CHUNK_SIZE:
                direct_candidates.append((
                    combined_tokens,
                    "right",
                ))

        if direct_candidates:

            _, direction = min(
                direct_candidates,
                key=lambda item: item[0]
            )

            if direction == "left":
                left_start = ranges[index - 1][0]

                ranges[index - 1] = (
                    left_start,
                    end,
                )

                ranges.pop(index)

            else:
                right_end = ranges[index + 1][1]

                ranges[index] = (
                    start,
                    right_end,
                )

                ranges.pop(index + 1)

            continue

        # --------------------------------------
        # OPSI 2: Rebalancing berdasarkan kalimat
        # --------------------------------------

        rebalance_candidates = []

        if index > 0:
            left_start = ranges[index - 1][0]

            pair = rebalance_pair_by_sentences(
                text,
                left_start,
                end,
            )

            if pair:
                first_tokens = count_tokens(
                    text[pair[0][0]:pair[0][1]].strip()
                )

                second_tokens = count_tokens(
                    text[pair[1][0]:pair[1][1]].strip()
                )

                rebalance_candidates.append({
                    "balance": abs(first_tokens - second_tokens),
                    "total": first_tokens + second_tokens,
                    "position": index - 1,
                    "pair": pair,
                })

        if index < len(ranges) - 1:
            right_end = ranges[index + 1][1]

            pair = rebalance_pair_by_sentences(
                text,
                start,
                right_end,
            )

            if pair:
                first_tokens = count_tokens(
                    text[pair[0][0]:pair[0][1]].strip()
                )

                second_tokens = count_tokens(
                    text[pair[1][0]:pair[1][1]].strip()
                )

                rebalance_candidates.append({
                    "balance": abs(first_tokens - second_tokens),
                    "total": first_tokens + second_tokens,
                    "position": index,
                    "pair": pair,
                })

        if not rebalance_candidates:
            raise ValueError(
                f"Chunk berukuran "
                f"{count_tokens(text[start:end].strip())} token "
                "tidak dapat digabung atau diseimbangkan "
                "tanpa melanggar batas 200-1000 token. "
                "Perlu pemeriksaan manual."
            )

        # Pilih hasil yang paling seimbang.
        best = min(
            rebalance_candidates,
            key=lambda item: (
                item["balance"],
                item["total"],
            )
        )

        position = best["position"]

        # Ganti dua rentang lama dengan dua rentang baru.
        ranges[position:position + 2] = best["pair"]



# ==========================================
# 6. PROSES UTAMA SEMANTIC CHUNKING
# ==========================================

def run_semantic_chunking(input_path, output_dir):

    source_data, full_text, page_ranges = (
        load_processed_document(input_path)
    )

    document_id = source_data["document_id"]
    source_file = source_data["source_file"]

    print("Memproses dokumen:", document_id)

    sentence_spans = split_sentences_with_offsets(
        full_text
    )

    sentences = [
        full_text[start:end]
        for start, end in sentence_spans
    ]

    if not sentences:
        raise ValueError("Tidak ditemukan kalimat untuk embedding.")

    print("Jumlah kalimat:", len(sentences))
    print("Menghasilkan embedding...")

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        chunk_size=100,
    )

    sentence_vectors = embeddings.embed_documents(
        sentences
    )

    if len(sentence_vectors) != len(sentences):
        raise ValueError(
            "Jumlah embedding tidak sesuai jumlah kalimat."
        )

    # Menghitung jarak semantik antar kalimat berurutan.
    distances = [
        cosine_distance(
            sentence_vectors[index],
            sentence_vectors[index + 1],
        )
        for index in range(len(sentence_vectors) - 1)
    ]

    threshold = calculate_percentile(
        distances,
        BREAKPOINT_PERCENTILE,
    )

    groups = create_semantic_groups(
        full_text,
        sentence_spans,
        distances,
        threshold,
    )

    groups = merge_small_semantic_groups(
        groups,
        full_text,
        sentence_spans,
        distances,
    )

    # Mengubah kelompok semantik menjadi rentang karakter.
    semantic_ranges = [
        group_character_bounds(group, sentence_spans)
        for group in groups
    ]

    # Memecah kelompok yang melebihi batas maksimum.
    final_ranges = []

    for start, end in semantic_ranges:

        token_total = count_tokens(
            full_text[start:end].strip()
        )

        if token_total > MAX_CHUNK_SIZE:
            final_ranges.extend(
                split_oversized_segment(
                    full_text,
                    start,
                    end,
                )
            )
        else:
            final_ranges.append((start, end))

    # Memeriksa kembali ukuran minimum.
    final_ranges = merge_small_ranges(
        final_ranges,
        full_text,
    )

    # ======================================
    # MENYUSUN OUTPUT DAN METADATA
    # ======================================

    chunks = []

    for index, (start, end) in enumerate(
        final_ranges,
        start=1,
    ):
        raw_chunk = full_text[start:end]

        leading = len(raw_chunk) - len(raw_chunk.lstrip())
        actual_start = start + leading

        chunk_text = raw_chunk.strip()
        actual_end = actual_start + len(chunk_text)

        if not chunk_text:
            continue

        token_total = count_tokens(chunk_text)

        if token_total > MAX_CHUNK_SIZE:
            raise ValueError(
                f"Chunk {index} memiliki {token_total} token, "
                "melebihi batas maksimum."
            )

        source_pages = get_source_pages(
            actual_start,
            actual_end,
            page_ranges,
        )

        if not source_pages:
            raise ValueError(
                f"Halaman sumber tidak ditemukan pada chunk {index}."
            )

        chunks.append({
            "chunk_id": (
                f"{document_id}_SEMANTIC_{index:04d}"
            ),
            "chunk_index": index,
            "document_id": document_id,
            "source_file": source_file,
            "strategy": "semantic",
            "text": chunk_text,
            "token_count": token_total,
            "page_numbers": source_pages,
            "page_start": min(source_pages),
            "page_end": max(source_pages),
            "source_char_start": actual_start,
            "source_char_end": actual_end,
        })

    token_counts = [
        chunk["token_count"]
        for chunk in chunks
    ]

    below_minimum = [
        chunk["chunk_id"]
        for chunk in chunks
        if chunk["token_count"] < MIN_CHUNK_SIZE
    ]

    result = {
        "document_id": document_id,
        "source_file": source_file,
        "strategy": "semantic",
        "parameters": {
            "embedding_model": EMBEDDING_MODEL,
            "breakpoint_method": "percentile",
            "breakpoint_percentile": BREAKPOINT_PERCENTILE,
            "breakpoint_threshold": threshold,
            "minimum_chunk_size": MIN_CHUNK_SIZE,
            "maximum_chunk_size": MAX_CHUNK_SIZE,
            "encoding": ENCODING_NAME,
            "overlap": "not fixed",
        },
        "total_sentences": len(sentences),
        "total_chunks": len(chunks),
        "chunks_below_minimum": below_minimum,
        "statistics": {
            "average_tokens": (
                round(statistics.mean(token_counts), 2)
                if token_counts else 0
            ),
            "standard_deviation": (
                round(statistics.stdev(token_counts), 2)
                if len(token_counts) > 1 else 0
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

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / f"{document_id}_semantic.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nSemantic Chunking selesai.")
    print("Model embedding:", EMBEDDING_MODEL)
    print("Jumlah kalimat:", len(sentences))
    print("Breakpoint P90:", threshold)
    print("Jumlah chunk:", len(chunks))
    print("Statistik:", result["statistics"])
    print("Chunk di bawah minimum:", len(below_minimum))
    print("Hasil JSON:", output_path)

    return result


def main():

    parser = argparse.ArgumentParser(
        description="Semantic Chunking untuk penelitian RAG."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="JSON hasil preprocessing.",
    )

    parser.add_argument(
        "--output-dir",
        default="data/chunks",
    )

    args = parser.parse_args()

    try:
        run_semantic_chunking(
            input_path=Path(args.input),
            output_dir=Path(args.output_dir),
        )

        return 0

    except Exception as error:
        print(
            f"\nERROR: {type(error).__name__}: {error}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())