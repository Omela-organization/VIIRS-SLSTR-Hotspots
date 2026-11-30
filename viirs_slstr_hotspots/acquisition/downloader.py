"""Безопасная загрузка гранул через Earthaccess."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from .models import DownloadRecord, GranuleRecord
from .search import AcquisitionError
from .validation import validate_downloaded_file


def earthaccess_login() -> Any:
    """Авторизует Earthdata только через Earthaccess и не хранит учётные данные."""
    try:
        import earthaccess
    except ImportError as exc:
        raise AcquisitionError(
            "AUTHENTICATION_FAILED",
            "Пакет earthaccess не установлен.",
        ) from exc

    try:
        earthaccess.login()
    except Exception as exc:
        raise AcquisitionError(
            "AUTHENTICATION_FAILED",
            f"Не удалось авторизоваться в Earthdata: {exc}",
        ) from exc
    return earthaccess


def download_granules(
    records: list[GranuleRecord],
    destination_root: Path,
    *,
    retries: int = 3,
    timeout_seconds: float = 30.0,
) -> list[DownloadRecord]:
    """Скачивает недостающие файлы и пропускает уже проверенные копии."""
    earthaccess = earthaccess_login()
    downloaded: list[DownloadRecord] = []

    for record in records:
        platform_directory = destination_root / record.platform
        resolution_directory = platform_directory / record.resolution
        product_directory = resolution_directory / (
            "GEO" if record.product_type == "GEO" else "L1B"
        )
        product_directory.mkdir(parents=True, exist_ok=True)

        filename = record.filename or f"{record.cmr_granule_id}.h5"
        final_path = product_directory / Path(filename).name
        expected_size = record.file_size

        if final_path.is_file():
            try:
                checksum = validate_downloaded_file(
                    final_path,
                    expected_size=expected_size,
                )
            except AcquisitionError:
                final_path.unlink(missing_ok=True)
            else:
                downloaded.append(
                    DownloadRecord(
                        granule=record,
                        local_path=final_path,
                        file_size=final_path.stat().st_size,
                        checksum=checksum,
                        remote_checksum=None,
                        download_status="already_valid",
                        validation_status="valid",
                    )
                )
                continue

        temporary_path: Path | None = None
        last_error: Exception | None = None
        for attempt in range(retries):
            temporary_path = product_directory / (
                f".{final_path.name}.{attempt}.part"
            )
            temporary_path.unlink(missing_ok=True)
            try:
                temporary_path.touch()
                returned = earthaccess.download(
                    [record.earthaccess_result],
                    str(product_directory),
                    force=False,
                    show_progress=False,
                )
                candidates = [
                    Path(value)
                    for value in returned
                    if Path(value).is_file()
                ]
                if candidates:
                    source_path = candidates[0]
                    if source_path != temporary_path and source_path != final_path:
                        shutil.move(str(source_path), str(temporary_path))
                checksum = validate_downloaded_file(
                    temporary_path,
                    expected_size=expected_size,
                )
                os.replace(temporary_path, final_path)
                temporary_path = None
                downloaded.append(
                    DownloadRecord(
                        granule=record,
                        local_path=final_path,
                        file_size=final_path.stat().st_size,
                        checksum=checksum,
                        download_status="downloaded",
                        validation_status="valid",
                    )
                )
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                time.sleep(timeout_seconds * (attempt + 1))

        if last_error is not None:
            raise AcquisitionError(
                "DOWNLOAD_FAILED",
                f"Не удалось загрузить гранулу {record.cmr_granule_id}: {last_error}",
            )

    return downloaded
