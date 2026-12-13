"""Manifest, provider identity, and safe local-store validation helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit


SCHEMA_VERSION = "1.0"
CORPUS_ID = "full25"
EXPECTED_DOCUMENT_IDS = tuple(f"DOC{i:02d}" for i in range(1, 26))
STRATEGIES = ("fixed_size", "recursive_character", "semantic")
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_DIMENSION = 1536
DEFAULT_ENDPOINT = "https://api.openai.com/v1"


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def fingerprint(payload: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sanitize_endpoint(value: str | None) -> str:
    """Return a stable URL identity without credentials or query secrets."""
    if not value:
        return DEFAULT_ENDPOINT
    parsed = urlsplit(value.strip())
    if not parsed.scheme or not parsed.hostname:
        raise ValueError("Embedding endpoint harus berupa URL lengkap.")
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    path = re.sub(r"/{2,}", "/", parsed.path or "/").rstrip("/")
    return urlunsplit((parsed.scheme.lower(), netloc, path, "", ""))


def embedding_identity(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    values = os.environ if env is None else env
    raw_endpoint = (
        values.get("OPENAI_BASE_URL")
        or values.get("OPENAI_API_BASE")
        or DEFAULT_ENDPOINT
    )
    endpoint = sanitize_endpoint(raw_endpoint)
    provider = (values.get("OPENAI_PROVIDER") or "").strip()
    if not provider:
        provider = "openai" if endpoint == DEFAULT_ENDPOINT else "openai-compatible"
    return {
        "provider": provider,
        "endpoint": endpoint,
        "model": DEFAULT_EMBEDDING_MODEL,
        "dimensions": DEFAULT_EMBEDDING_DIMENSION,
    }


def file_sha256(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace an owned manifest/checkpoint atomically on the same volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Manifest harus berupa objek JSON: {path}")
    return value


def validate_root_manifest(root: Path) -> dict[str, Any]:
    """Require a complete, internally consistent three-strategy manifest."""
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest full25 tidak ditemukan: {manifest_path}")
    root_manifest = read_json(manifest_path)
    if root_manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Versi skema manifest root tidak didukung.")
    if root_manifest.get("corpus_id") != CORPUS_ID:
        raise ValueError("Manifest tidak mengidentifikasi corpus full25.")
    if root_manifest.get("status") != "COMPLETE":
        raise ValueError("Vectorstore full25 belum COMPLETE; pipeline menolak memakainya.")
    if root_manifest.get("document_ids") != list(EXPECTED_DOCUMENT_IDS):
        raise ValueError("Manifest root tidak mencantumkan tepat DOC01–DOC25.")

    strategy_entries = root_manifest.get("strategies")
    if not isinstance(strategy_entries, dict) or set(strategy_entries) != set(STRATEGIES):
        raise ValueError("Manifest root harus memuat tepat tiga strategi penelitian.")

    for strategy in STRATEGIES:
        entry = strategy_entries[strategy]
        if entry.get("status") != "COMPLETE":
            raise ValueError(f"Strategi {strategy} belum COMPLETE.")
        strategy_manifest_path = root / strategy / "manifest.json"
        if not strategy_manifest_path.is_file():
            raise FileNotFoundError(f"Manifest strategi tidak ditemukan: {strategy_manifest_path}")
        strategy_manifest = read_json(strategy_manifest_path)
        if strategy_manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Versi skema manifest {strategy} tidak didukung.")
        if strategy_manifest.get("corpus_id") != CORPUS_ID:
            raise ValueError(f"Manifest {strategy} bukan milik corpus full25.")
        if strategy_manifest.get("strategy") != strategy:
            raise ValueError(f"Strategi pada manifest {strategy} tidak konsisten.")
        if strategy_manifest.get("status") != "COMPLETE":
            raise ValueError(f"Manifest strategi {strategy} belum COMPLETE.")
        if strategy_manifest.get("fingerprint") != entry.get("fingerprint"):
            raise ValueError(f"Fingerprint root/strategi tidak cocok untuk {strategy}.")
        if strategy_manifest.get("provider") != root_manifest.get("provider"):
            raise ValueError(f"Provider root/strategi tidak cocok untuk {strategy}.")
        if strategy_manifest.get("endpoint") != root_manifest.get("endpoint"):
            raise ValueError(f"Endpoint root/strategi tidak cocok untuk {strategy}.")
        if strategy_manifest.get("model") != root_manifest.get("model"):
            raise ValueError(f"Model root/strategi tidak cocok untuk {strategy}.")
        if strategy_manifest.get("dimensions") != root_manifest.get("dimensions"):
            raise ValueError(f"Dimensi root/strategi tidak cocok untuk {strategy}.")
        if strategy_manifest.get("document_ids") != list(EXPECTED_DOCUMENT_IDS):
            raise ValueError(f"Manifest {strategy} tidak memuat tepat DOC01–DOC25.")
        chunk_ids = strategy_manifest.get("chunk_ids")
        if not isinstance(chunk_ids, list) or len(chunk_ids) != entry.get("chunk_count"):
            raise ValueError(f"Daftar ID chunk pada manifest {strategy} tidak konsisten.")
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(f"Manifest {strategy} memiliki ID chunk duplikat.")
        if fingerprint(chunk_ids) != entry.get("chunk_ids_sha256"):
            raise ValueError(f"Hash ID chunk root/strategi tidak cocok untuk {strategy}.")
        if len(chunk_ids) != entry.get("chunk_count"):
            raise ValueError(f"Jumlah chunk root/strategi tidak cocok untuk {strategy}.")
        recorded_manifest_hash = entry.get("manifest_sha256")
        if root_manifest.get("status") == "COMPLETE" and not recorded_manifest_hash:
            raise ValueError(f"Hash manifest belum dicatat di root untuk {strategy}.")
        if recorded_manifest_hash:
            actual_manifest_hash = hashlib.sha256(strategy_manifest_path.read_bytes()).hexdigest()
            if actual_manifest_hash != recorded_manifest_hash:
                raise ValueError(f"Hash manifest strategi tidak cocok untuk {strategy}.")

    if root_manifest.get("fingerprint") != fingerprint({
        strategy: strategy_entries[strategy]["fingerprint"]
        for strategy in STRATEGIES
    }):
        raise ValueError("Fingerprint gabungan root tidak cocok dengan ketiga strategi.")
    return root_manifest


def parse_page_numbers(value: Any) -> list[int]:
    """Restore page_numbers from JSON-encoded or legacy comma-separated metadata."""
    if isinstance(value, list):
        pages = value
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list):
            pages = decoded
        else:
            pages = [part.strip() for part in value.split(",") if part.strip()]
    else:
        raise ValueError("Metadata page_numbers tidak valid.")

    result = []
    for page in pages:
        if isinstance(page, bool):
            raise ValueError("Nomor halaman harus integer positif.")
        try:
            number = int(page)
        except (TypeError, ValueError) as error:
            raise ValueError("Nomor halaman harus integer positif.") from error
        if number < 1 or str(page).strip() not in {str(number), f"{number}.0"}:
            raise ValueError("Nomor halaman harus integer positif.")
        result.append(number)
    if not result or result != sorted(set(result)):
        raise ValueError("page_numbers harus berupa list integer positif yang unik dan berurutan.")
    return result
