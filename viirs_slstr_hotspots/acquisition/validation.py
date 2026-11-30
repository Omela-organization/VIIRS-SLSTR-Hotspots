"""Проверка целостности скачанных файлов M00."""

from __future__ import annotations

import hashlib
from pathlib import Path

from .search import AcquisitionError


def sha256_file(path: Path) -> str:
    """Возвращает SHA-256 для файла без загрузки всего файла в память."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_downloaded_file(
    path: Path,
    *,
    expected_size: int | None = None,
    remote_checksum: str | None = None,
) -> str:
    """Проверяет размер и контрольные суммы скачанного файла."""
    if not path.is_file():
        raise AcquisitionError("DOWNLOAD_INCOMPLETE", f"Файл не найден: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise AcquisitionError("DOWNLOAD_INCOMPLETE", f"Файл пуст: {path}")
    if expected_size is not None and file_size != expected_size:
        raise AcquisitionError(
            "DOWNLOAD_INCOMPLETE",
            f"Размер файла {path} отличается от ожидаемого.",
        )

    checksum = sha256_file(path)
    if remote_checksum:
        normalized = remote_checksum.lower().removeprefix("sha256:")
        if checksum.lower() != normalized:
            raise AcquisitionError(
                "CHECKSUM_MISMATCH",
                f"SHA-256 файла {path} не совпадает с контрольной суммой источника.",
            )
    return checksum
