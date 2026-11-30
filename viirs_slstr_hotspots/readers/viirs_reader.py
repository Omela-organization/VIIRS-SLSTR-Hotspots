"""Чтение VIIRS через Satpy reader viirs_l1b."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


class ViirsReaderError(RuntimeError):
    """Ошибка чтения или подготовки гранулы VIIRS через Satpy."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def load_viirs_scene(
    radiometry_path: Path,
    geolocation_path: Path,
    channels: Iterable[str],
) -> dict[str, object]:
    """Создаёт Scene, загружает каналы и возвращает lazy xarray-массивы."""
    try:
        from satpy import Scene
    except ImportError as exc:
        raise ViirsReaderError(
            "SATPY_READER_FAILED",
            "Пакет satpy не установлен.",
        ) from exc

    filenames = [str(radiometry_path), str(geolocation_path)]
    try:
        scene = Scene(filenames=filenames, reader="viirs_l1b")
        available = set(scene.available_dataset_names())
        requested = list(channels)
        missing = [name for name in requested if name not in available]
        if missing:
            raise ViirsReaderError(
 "CHANNEL_NOT_AVAILABLE",
                f"Недоступны каналы Satpy: {', '.join(missing)}",
            )
        scene.load(requested)
    except ViirsReaderError:
        raise
    except Exception as exc:
        raise ViirsReaderError(
            "SATPY_READER_FAILED",
            f"Satpy не смог прочитать гранулу: {exc}",
        ) from exc

    arrays: dict[str, object] = {}
    for name in requested:
        try:
            arrays[name] = scene[name]
        except Exception as exc:
            raise ViirsReaderError(
                "CHANNEL_NOT_AVAILABLE",
                f"Не удалось получить канал {name}: {exc}",
            ) from exc

    latitude = None
    longitude = None
    for name in ("latitude", "longitude"):
        if name not in scene.available_dataset_names():
            continue
        scene.load([name])
        value = scene[name]
        if name == "latitude":
            latitude = value
        else:
            longitude = value

    if latitude is None or longitude is None:
        raise ViirsReaderError(
            "GEOLOCATION_MISSING",
            "Satpy не предоставил latitude и longitude для гранулы.",
        )
    return {
        "channels": arrays,
        "latitude": latitude,
        "longitude": longitude,
    }
