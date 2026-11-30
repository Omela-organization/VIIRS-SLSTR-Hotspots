"""JSONL-манифест загрузок M00."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from .models import DownloadRecord


def build_manifest(records: list[DownloadRecord], output_path: Path) -> dict[str, str]:
    """Обновляет JSONL-манифест только при содержательном изменении."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    previous: dict[str, dict[str, object]] = {}
    if output_path.is_file():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            granule_id = entry.get("granule_id")
            if isinstance(granule_id, str):
                previous[granule_id] = entry

    entries: list[dict[str, object]] = []

    for record in records:
        granule = record.granule
        old_entry = previous.get(granule.cmr_granule_id)
        downloaded_at = (
            old_entry.get("downloaded_at")
            if old_entry is not None
            else datetime.now(UTC).isoformat()
        )
        entries.append(
            {
                "granule_id": granule.cmr_granule_id,
                "filename": granule.filename,
                "product": granule.product_short_name,
                "platform": granule.platform,
                "resolution": granule.resolution,
                "collection_version": granule.collection_version,
                "acquisition_time": granule.acquisition_time.isoformat()
                if granule.acquisition_time
                else None,
                "processing_time": granule.processing_time.isoformat()
                if granule.processing_time
                else None,
                "file_size": record.file_size,
                "checksum_algorithm": record.checksum_algorithm,
                "checksum": record.checksum,
                "remote_checksum": record.remote_checksum,
                "downloaded_at": downloaded_at,
                "source_url": granule.source_url,
                "local_path": str(record.local_path),
                "download_status": record.download_status,
                "validation_status": record.validation_status,
            }
        )

    entries.sort(key=lambda item: str(item["granule_id"]))
    serialized = "".join(
        json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n"
        for entry in entries
    )
    old_content = output_path.read_text(encoding="utf-8") if output_path.is_file() else None
    if serialized != old_content:
        output_path.write_text(serialized, encoding="utf-8")
    return {"manifest_path": str(output_path)}
