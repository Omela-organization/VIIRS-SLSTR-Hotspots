"""Определение пространственного окна и маскирование полосы по полигону."""

from __future__ import annotations

from typing import Any

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon


def get_spatial_row_window(
    latitude: np.ndarray,
    longitude: np.ndarray,
    polygon: Polygon,
    *,
    row_margin: int = 32,
) -> tuple[slice, np.ndarray | None]:
    """Возвращает строки гранулы и необязательную точную маску участка."""
    finite = np.isfinite(latitude) & np.isfinite(longitude)
    match = finite & contains_xy(polygon, longitude, latitude)
    rows = np.flatnonzero(match.any(axis=1))

    if rows.size == 0:
        bbox = polygon.bounds
        lon_match = finite & (longitude >= bbox[0]) & (longitude <= bbox[2])
        lat_match = finite & (latitude >= bbox[1]) & (latitude <= bbox[3])
        rows = np.flatnonzero((lon_match & lat_match).any(axis=1))

    if rows.size == 0:
        return slice(0, 0), np.asarray(match, dtype=bool)

    # np.flatnonzero возвращает отсортированные индексы,
    # поэтому rows[0] — минимум, а rows[-1] — максимум.
    first = max(0, int(rows[0]) - row_margin)
    last = min(latitude.shape[0], int(rows[-1]) + row_margin + 1)

    return slice(first, last), np.asarray(match[first:last, :], dtype=bool)


def crop_scene_to_polygon(
    channel_arrays: dict[str, Any],
    latitude: np.ndarray,
    longitude: np.ndarray,
    polygon: Polygon,
    *,
    row_margin: int = 32,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Ограничивает каналовые массивы строками территории и маскирует его Polygon."""
    row_window, exact_mask = get_spatial_row_window(
        latitude,
        longitude,
        polygon,
        row_margin=row_margin,
    )
    cropped: dict[str, Any] = {}
    for name, array in channel_arrays.items():
        if hasattr(array, "isel"):
            data = array.isel(y=slice(row_window.start or 0, row_window.stop or 0))
        else:
            data = array[row_window, ...]
        cropped[name] = data
    cropped_latitude = latitude[row_window, ...]
    cropped_longitude = longitude[row_window, ...]

    if exact_mask is None:
        exact_mask = np.asarray(
            contains_xy(
                polygon,
                cropped_longitude,
                cropped_latitude,
            ),
            dtype=bool,
        )

    return cropped, cropped_latitude, cropped_longitude, exact_mask
