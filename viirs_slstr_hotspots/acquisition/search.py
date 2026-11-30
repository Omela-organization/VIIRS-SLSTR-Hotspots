"""Поиск гранул VIIRS через Earthaccess."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime

from shapely.geometry import Polygon
from shapely.validation import explain_validity

from .catalog import PLATFORM_PRODUCTS, normalize_granules
from .models import GranuleRecord, Platform, Resolution


class AcquisitionError(ValueError):
    """Ошибка поиска или входных данных M00."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


def validate_inputs(
    polygon: Polygon,
    start_time: datetime,
    end_time: datetime,
    platforms: Iterable[Platform],
    resolutions: Iterable[Resolution],
) -> tuple[datetime, datetime]:
    """Проверяет полигон, UTC-диапазон и списки платформ/разрешений."""
    if polygon.geom_type != "Polygon":
        raise AcquisitionError("INVALID_POLYGON", "polygon должен быть объектом Polygon.")
    if not polygon.is_valid:
        raise AcquisitionError(
            "INVALID_POLYGON",
            f"polygon некорректен: {explain_validity(polygon)}",
        )
    if start_time.tzinfo is None or end_time.tzinfo is None:
        raise AcquisitionError("INVALID_TIME_RANGE", "Начало и конец должны быть в UTC.")
    start = start_time.astimezone(UTC)
    end = end_time.astimezone(UTC)
    if start >= end:
        raise AcquisitionError("INVALID_TIME_RANGE", "start_time должен быть раньше end_time.")
    if not list(platforms):
        raise AcquisitionError("INVALID_INPUT", "Не выбрана ни одна платформа.")
    if not list(resolutions):
        raise AcquisitionError("INVALID_INPUT", "Не выбрано ни одно разрешение.")
    return start, end


def search_granules(
    polygon: Polygon,
    start_time: datetime,
    end_time: datetime,
    platforms: Iterable[Platform],
    resolutions: Iterable[Resolution],
) -> list[GranuleRecord]:
    """Ищет радиометрические и геолокационные гранулы по всем заданным комбинациям."""
    start, end = validate_inputs(polygon, start_time, end_time, platforms, resolutions)

    try:
        import earthaccess
    except ImportError as exc:
        raise AcquisitionError(
            "SEARCH_FAILED",
            "Пакет earthaccess не установлен.",
        ) from exc

    records: list[GranuleRecord] = []
    for platform in platforms:
        for resolution in resolutions:
            for product_type in ("L1B", "GEO"):
                short_name = PLATFORM_PRODUCTS[platform][resolution][product_type]
                try:
                    results = earthaccess.search_data(
                        short_name=short_name,
                        temporal=(start.isoformat(), end.isoformat()),
                        polygon=[list(coordinate) for coordinate in polygon.exterior.coords],
                        count=-1,
                    )
                except Exception as exc:
                    raise AcquisitionError(
                        "SEARCH_FAILED",
                        f"Earthaccess не смог выполнить поиск {short_name}: {exc}",
                    ) from exc

                normalized = normalize_granules(
                    results,
                    platform=platform,
                    resolution=resolution,
                )
                if product_type == "GEO":
                    for record in normalized:
                        record.product_type = "GEO"
                        record.product_short_name = short_name
                else:
                    for record in normalized:
                        record.product_type = "L1B"
                        record.product_short_name = short_name
                records.extend(normalized)

    unique: dict[tuple[str, str], GranuleRecord] = {}
    for record in records:
        record.acquisition_time = record.start_time or record.acquisition_time
        unique[(record.cmr_granule_id, record.product_short_name)] = record
    return list(unique.values())
