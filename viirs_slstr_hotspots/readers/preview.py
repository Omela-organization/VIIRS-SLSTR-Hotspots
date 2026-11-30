"""Экспорт превью и метаданных M00."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _materialize(value: Any) -> np.ndarray:
    if hasattr(value, "compute"):
        value = value.compute()
    if hasattr(value, "values"):
        value = value.values
    return np.asarray(value)


def _normalize_band(
    band: np.ndarray,
    *,
    percentiles: tuple[float, float] = (2.0, 98.0),
) -> np.ndarray:
    values = np.asarray(band, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros(values.shape, dtype=np.float32)
    low, high = np.percentile(values[finite], percentiles)
    if high <= low:
        high = low + np.finfo(np.float32).eps
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    normalized[~finite] = 0.0
    return np.asarray(normalized, dtype=np.float32)


def export_preview(
    channel_arrays: dict[str, Any],
    *,
    channel_order: Iterable[str],
    output_path: Path,
    metadata_path: Path,
    metadata: dict[str, object],
    percentiles: tuple[float, float] = (2.0, 98.0),
    valid_mask: np.ndarray | None = None,
) -> dict[str, str]:
    """Сохраняет RGB PNG и JSON метаданные PNG-превью."""
    names = list(channel_order)
    if len(names) != 3:
        raise ValueError("Для RGB-превью требуется ровно три канала.")
    missing = [name for name in names if name not in channel_arrays]
    if missing:
        raise ValueError(
            f"Недоступны каналы для превью: {', '.join(missing)}"
        )

    bands = [
        _normalize_band(_materialize(channel_arrays[name]), percentiles=percentiles)
        for name in names
    ]
    rgb = np.stack(bands, axis=-1)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != rgb.shape[:2]:
            raise ValueError("Форма valid_mask не соответствует RGB-массиву.")
        rgb[~mask] = 0.0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8)).save(output_path)

    complete_metadata = {
        **metadata,
        "channels": names,
        "normalization": {
            "method": "percentile",
            "percentiles": list(percentiles),
        },
        "preview_format": "PNG",
        "georeferenced": False,
    }
    metadata_path.write_text(
        json.dumps(complete_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "preview_path": str(output_path),
        "preview_metadata_path": str(metadata_path),
    }
