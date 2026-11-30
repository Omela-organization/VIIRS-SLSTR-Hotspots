"""Конфигурация продуктов и нормализация метаданных гранул."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
from datetime import UTC, datetime

from .models import GranuleRecord, Platform, ProductType, Resolution

PLATFORM_PRODUCTS: dict[Platform, dict[Resolution, dict[ProductType, str]]] = {
    "SNPP": {
        "IMG": {"L1B": "VNP02IMG", "GEO": "VNP03IMG"},
        "MOD": {"L1B": "VNP02MOD", "GEO": "VNP03MOD"},
    },
    "NOAA20": {
        "IMG": {"L1B": "VJ102IMG", "GEO": "VJ103IMG"},
        "MOD": {"L1B": "VJ102MOD", "GEO": "VJ103MOD"},
    },
    "NOAA21": {
        "IMG": {"L1B": "VJ202IMG", "GEO": "VJ203IMG"},
        "MOD": {"L1B": "VJ202MOD", "GEO": "VJ203MOD"},
    },
}


def utc_datetime(value: object) -> datetime | None:
    """Преобразует строку CMR или объект datetime в timezone-aware UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _mapping(value: object) -> dict[str, object]:
    if hasattr(value, "items"):
        return dict(value.items())
    if hasattr(value, "__dict__"):
        return vars(value)
    return {}


def normalize_granules(
    results: Iterable[object],
    *,
    platform: Platform,
    resolution: Resolution,
) -> list[GranuleRecord]:
    """Нормализует объекты Earthaccess в стабильную модель CMR."""
    records: list[GranuleRecord] = []
    seen: set[str] = set()

    for result in results:
        metadata = _mapping(result)
        umm = metadata.get("umm") if isinstance(metadata.get("umm"), dict) else {}
        if not isinstance(umm, dict):
            umm = {}

        meta_value = metadata.get("meta")
        meta = meta_value if isinstance(meta_value, dict) else {}
        cmr_id = str(
            metadata.get("concept_id")
            or metadata.get("id")
            or meta.get("concept-id")
            or umm.get("GranuleUR")
            or ""
        )
        if not cmr_id:
            continue
        if cmr_id in seen:
            continue
        seen.add(cmr_id)

        granule_name = str(umm.get("GranuleUR") or metadata.get("title") or cmr_id)
        collection = umm.get("CollectionReference")
        short_name = str(
            (
                collection.get("ShortName")
                if isinstance(collection, dict)
                else metadata.get("short_name")
            )
            or ""
        )

        temporal_value = umm.get("TemporalExtent") or {}
        temporal = temporal_value if isinstance(temporal_value, dict) else {}
        range_date_value = temporal.get("RangeDateTime", {})
        range_date = range_date_value if isinstance(range_date_value, dict) else {}
        start = utc_datetime(range_date.get("BeginningDateTime"))
        end = utc_datetime(range_date.get("EndingDateTime"))

        links = metadata.get("links") or umm.get("RelatedUrls") or []
        source_url: str | None = None
        if hasattr(result, "data_links"):
            try:
                data_links = result.data_links()
                if data_links:
                    source_url = str(data_links[0])
            except Exception:
                pass
        if isinstance(links, list):
            for link in links:
                if source_url is None and isinstance(link, dict):
                    candidate = link.get("URL") or link.get("href")
                    if isinstance(candidate, str):
                        source_url = candidate
                        break

        file_size: int | None = None
        data_granule = umm.get("DataGranule")
        if isinstance(data_granule, dict):
            distributions = data_granule.get(
                "ArchiveAndDistributionInformation"
            ) or []
            for distribution in distributions:
                if not isinstance(distribution, dict):
                    continue
                size_bytes = distribution.get("SizeInBytes")
                if size_bytes is not None:
                    try:
                        file_size = int(float(size_bytes))
                        break
                    except (TypeError, ValueError):
                        pass

        if hasattr(result, "__geo_interface__"):
            with suppress(Exception):
                str(result.__geo_interface__)

        product_type: ProductType = "GEO" if "03" in short_name else "L1B"
        records.append(
            GranuleRecord(
                cmr_granule_id=cmr_id,
                platform=platform,
                resolution=resolution,
                product_type=product_type,
                product_short_name=short_name,
                collection_version=str(
                    umm.get("CollectionReference", {}).get("Version")
                    if isinstance(umm.get("CollectionReference"), dict)
                    else ""
                )
                or None,
                acquisition_time=start,
                processing_time=None,
                orbit_number=(
                    str(metadata.get("orbit_number") or umm.get("OrbitNumber") or "")
                    or None
                ),
                granule_id=cmr_id,
                filename=granule_name,
                start_time=start,
                end_time=end,
                file_size=file_size,
                source_url=source_url,
                source_metadata=metadata,
                earthaccess_result=result,
            )
        )
    return records
