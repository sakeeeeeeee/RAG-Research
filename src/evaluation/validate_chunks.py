import json
import csv
from pathlib import Path
from collections import Counter

# =========================================================
# KONFIGURASI
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks_full25"
REPORT_DIR = PROJECT_ROOT / "results" / "validation"

DOCUMENT_IDS = [f"DOC{i:02d}" for i in range(1, 26)]

STRATEGIES = [
    "fixed_size",
    "recursive_character",
    "semantic",
]

MAX_TOKENS = 1000

ROOT_REQUIRED_FIELDS = [
    "document_id",
    "source_file",
    "strategy",
    "total_chunks",
    "chunks",
]

CHUNK_REQUIRED_FIELDS = [
    "chunk_id",
    "chunk_index",
    "document_id",
    "source_file",
    "strategy",
    "text",
    "token_count",
    "page_numbers",
    "page_start",
    "page_end",
    "source_char_start",
    "source_char_end",
]


# =========================================================
# FUNGSI BANTUAN
# =========================================================

def add_issue(issues, file_name, document_id, strategy,
              chunk_index, field, message, severity="ERROR"):

    issues.append({
        "file": file_name,
        "document_id": document_id,
        "strategy": strategy,
        "chunk_index": chunk_index,
        "field": field,
        "severity": severity,
        "message": message,
    })


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_file(file_path, document_id, strategy, issues):

    initial_issue_count = len(issues)

    result = {
        "document_id": document_id,
        "strategy": strategy,
        "file": file_path.name,
        "total_chunks": 0,
        "empty_chunks": 0,
        "min_tokens": None,
        "max_tokens": None,
        "average_tokens": None,
        "status": "PASS",
        "issue_count": 0,
    }

    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))

    except Exception as error:
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "JSON", f"Gagal membaca JSON: {error}"
        )
        result["status"] = "ERROR"
        result["issue_count"] = len(issues) - initial_issue_count
        return result

    # -----------------------------------------------------
    # 1. VALIDASI STRUKTUR ROOT
    # -----------------------------------------------------

    if not isinstance(data, dict):
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "root", "Struktur JSON harus berupa object."
        )
        result["status"] = "ERROR"
        result["issue_count"] = len(issues) - initial_issue_count
        return result

    for field in ROOT_REQUIRED_FIELDS:
        if field not in data:
            add_issue(
                issues, file_path.name, document_id, strategy,
                "", field, f"Field root '{field}' tidak ditemukan."
            )

    if data.get("document_id") != document_id:
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "document_id",
            f"ID dokumen tidak sesuai: {data.get('document_id')}"
        )

    if data.get("strategy") != strategy:
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "strategy",
            f"Strategi tidak sesuai: {data.get('strategy')}"
        )

    source_file = data.get("source_file")

    if not isinstance(source_file, str) or not source_file.strip():
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "source_file", "Nama file sumber kosong atau tidak valid."
        )
    elif Path(source_file).name.lower() != f"{document_id.lower()}.pdf":
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "source_file",
            f"Nama file sumber tidak sesuai: {source_file}",
            severity="WARNING"
        )

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "chunks", "Field chunks harus berupa list."
        )
        result["status"] = "ERROR"
        result["issue_count"] = len(issues) - initial_issue_count
        return result

    result["total_chunks"] = len(chunks)

    declared_total = data.get("total_chunks")

    if not isinstance(declared_total, int) or isinstance(declared_total, bool):
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "total_chunks", "total_chunks bukan integer yang valid."
        )
    elif declared_total != len(chunks):
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "total_chunks",
            f"Metadata menyatakan {declared_total}, tetapi ditemukan {len(chunks)} chunks."
        )

    # -----------------------------------------------------
    # 2. VALIDASI SETIAP CHUNK
    # -----------------------------------------------------

    token_values = []
    chunk_ids = []

    for position, chunk in enumerate(chunks, start=1):

        if not isinstance(chunk, dict):
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "chunk", "Data chunk bukan object."
            )
            continue

        for field in CHUNK_REQUIRED_FIELDS:
            if field not in chunk:
                add_issue(
                    issues, file_path.name, document_id, strategy,
                    position, field, f"Field '{field}' tidak ditemukan."
                )

        # ID chunk
        chunk_id = chunk.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "chunk_id", "Chunk ID kosong atau tidak valid."
            )
        else:
            chunk_ids.append(chunk_id)

        # Indeks chunk
        chunk_index = chunk.get("chunk_index")

        if chunk_index != position:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "chunk_index",
                f"Indeks seharusnya {position}, ditemukan {chunk_index}."
            )

        # Konsistensi identitas
        if chunk.get("document_id") != document_id:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "document_id", "Document ID chunk tidak konsisten."
            )

        if chunk.get("strategy") != strategy:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "strategy", "Strategi chunk tidak konsisten."
            )

        # Teks chunk
        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            result["empty_chunks"] += 1
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "text", "Teks chunk kosong atau tidak valid."
            )

        # Jumlah token
        token_count = chunk.get("token_count")

        if not is_number(token_count):
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "token_count", "Token count tidak valid."
            )
        else:
            token_values.append(token_count)

            if token_count <= 0:
                add_issue(
                    issues, file_path.name, document_id, strategy,
                    position, "token_count", "Token count harus lebih dari 0."
                )

            if token_count > MAX_TOKENS:
                add_issue(
                    issues, file_path.name, document_id, strategy,
                    position, "token_count",
                    f"Chunk melebihi batas {MAX_TOKENS} token: {token_count}."
                )

        # Nomor halaman
        page_numbers = chunk.get("page_numbers")

        if not isinstance(page_numbers, list) or not page_numbers:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "page_numbers",
                "Informasi halaman kosong atau tidak valid.",
                severity="WARNING"
            )

        # Rentang halaman
        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")

        if not is_number(page_start) or not is_number(page_end):
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "page_range",
                "Rentang halaman tidak valid.",
                severity="WARNING"
            )
        elif page_start < 1 or page_end < page_start:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "page_range",
                f"Rentang halaman tidak logis: {page_start}-{page_end}.",
                severity="WARNING"
            )

        # Posisi karakter sumber
        char_start = chunk.get("source_char_start")
        char_end = chunk.get("source_char_end")

        if not is_number(char_start) or not is_number(char_end):
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "source_char_range",
                "Posisi karakter sumber tidak valid.",
                severity="WARNING"
            )
        elif char_start < 0 or char_end < char_start:
            add_issue(
                issues, file_path.name, document_id, strategy,
                position, "source_char_range",
                "Rentang karakter sumber tidak logis.",
                severity="WARNING"
            )

    # -----------------------------------------------------
    # 3. VALIDASI DUPLIKASI CHUNK ID
    # -----------------------------------------------------

    duplicates = [
        chunk_id
        for chunk_id, count in Counter(chunk_ids).items()
        if count > 1
    ]

    for duplicate in duplicates:
        add_issue(
            issues, file_path.name, document_id, strategy,
            "", "chunk_id", f"Chunk ID duplikat: {duplicate}"
        )

    # -----------------------------------------------------
    # 4. STATISTIK TOKEN
    # -----------------------------------------------------

    if token_values:
        result["min_tokens"] = min(token_values)
        result["max_tokens"] = max(token_values)
        result["average_tokens"] = round(
            sum(token_values) / len(token_values), 2
        )

    # -----------------------------------------------------
    # 5. STATUS FILE
    # -----------------------------------------------------

    file_issues = issues[initial_issue_count:]

    result["issue_count"] = len(file_issues)

    if any(item["severity"] == "ERROR" for item in file_issues):
        result["status"] = "ERROR"
    elif file_issues:
        result["status"] = "WARNING"

    return result


# =========================================================
# PROGRAM UTAMA
# =========================================================

def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_issues = []

    expected_files = set()

    print("=" * 65)
    print("VALIDASI DATA CHUNK RAG - FULL CORPUS 25 DOKUMEN")
    print("=" * 65)

    for document_id in DOCUMENT_IDS:

        for strategy in STRATEGIES:

            filename = f"{document_id}_{strategy}.json"
            file_path = CHUNKS_DIR / filename

            expected_files.add(filename)

            if not file_path.exists():

                add_issue(
                    all_issues, filename, document_id, strategy,
                    "", "file", "File chunk tidak ditemukan."
                )

                all_results.append({
                    "document_id": document_id,
                    "strategy": strategy,
                    "file": filename,
                    "total_chunks": 0,
                    "empty_chunks": 0,
                    "min_tokens": None,
                    "max_tokens": None,
                    "average_tokens": None,
                    "status": "MISSING",
                    "issue_count": 1,
                })

                continue

            result = validate_file(
                file_path,
                document_id,
                strategy,
                all_issues
            )

            all_results.append(result)

            print(
                f"[{result['status']}] "
                f"{document_id} | {strategy} | "
                f"{result['total_chunks']} chunks"
            )

    # -----------------------------------------------------
    # 6. DETEKSI FILE TAMBAHAN
    # -----------------------------------------------------

    actual_files = {
        path.name for path in CHUNKS_DIR.glob("DOC*_*.json")
    }

    extra_files = actual_files - expected_files

    for filename in sorted(extra_files):
        add_issue(
            all_issues, filename, "", "",
            "", "file",
            "File tidak termasuk dalam 75 file yang diharapkan.",
            severity="WARNING"
        )

    # -----------------------------------------------------
    # 7. SIMPAN LAPORAN CSV
    # -----------------------------------------------------

    summary_path = REPORT_DIR / "chunk_validation_summary.csv"
    issues_path = REPORT_DIR / "chunk_validation_issues.csv"

    summary_fields = [
        "document_id",
        "strategy",
        "file",
        "total_chunks",
        "empty_chunks",
        "min_tokens",
        "max_tokens",
        "average_tokens",
        "status",
        "issue_count",
    ]

    issue_fields = [
        "file",
        "document_id",
        "strategy",
        "chunk_index",
        "field",
        "severity",
        "message",
    ]

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(all_results)

    with open(issues_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=issue_fields)
        writer.writeheader()
        writer.writerows(all_issues)

    # -----------------------------------------------------
    # 8. RINGKASAN AKHIR
    # -----------------------------------------------------

    status_counts = Counter(row["status"] for row in all_results)
    severity_counts = Counter(
        issue["severity"] for issue in all_issues
    )

    total_chunks = sum(
        row["total_chunks"] for row in all_results
    )

    print("\n" + "=" * 65)
    print("RINGKASAN VALIDASI")
    print("=" * 65)

    print(f"Total file yang diharapkan : {len(expected_files)}")
    print(f"Total file ditemukan       : {len(actual_files)}")
    print(f"Total file diperiksa       : {len(all_results)}")
    print(f"Total chunks               : {total_chunks}")

    print("\nStatus file:")
    print(f"PASS    : {status_counts['PASS']}")
    print(f"WARNING : {status_counts['WARNING']}")
    print(f"ERROR   : {status_counts['ERROR']}")
    print(f"MISSING : {status_counts['MISSING']}")

    print("\nTemuan:")
    print(f"ERROR   : {severity_counts['ERROR']}")
    print(f"WARNING : {severity_counts['WARNING']}")

    print("\nLaporan tersimpan:")
    print(summary_path)
    print(issues_path)

    if (
        status_counts["ERROR"] == 0
        and status_counts["MISSING"] == 0
    ):
        print("\nVALIDASI STRUKTUR SELESAI TANPA ERROR.")
    else:
        print("\nDITEMUKAN MASALAH. PERIKSA LAPORAN ISSUES.")


if __name__ == "__main__":
    main()