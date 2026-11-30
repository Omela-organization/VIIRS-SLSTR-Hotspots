"""Сопоставление IMG/MOD и геолокационных гранул."""

from __future__ import annotations

from datetime import timedelta

from .models import GranulePair, GranuleRecord, PairStatus


def _closest_geolocation(
    radiometry: GranuleRecord,
    geo_records: list[GranuleRecord],
    resolution: str,
) -> GranuleRecord | None:
    """Выбирает геолокацию того же разрешения с минимальной разницей времени."""
    candidates: list[tuple[float, GranuleRecord]] = []
    radiometry_time = radiometry.start_time or radiometry.acquisition_time

    for geo in geo_records:
        if geo.resolution != resolution:
            continue
        geo_time = geo.start_time or geo.acquisition_time
        if radiometry_time is not None and geo_time is not None:
            delta = abs((geo_time - radiometry_time).total_seconds())
        else:
            delta = 0.0
        candidates.append((delta, geo))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1].cmr_granule_id))
    return candidates[0][1]


def pair_img_mod_granules(records: list[GranuleRecord]) -> list[GranulePair]:
    """Детерминированно сопоставляет IMG с наиболее близкой MOD-парой."""
    pairs: list[GranulePair] = []

    for platform in ("SNPP", "NOAA20", "NOAA21"):
        img_records = [
            item
            for item in records
            if item.platform == platform
            and item.resolution == "IMG"
            and item.product_type == "L1B"
        ]
        mod_records = [
            item
            for item in records
            if item.platform == platform
            and item.resolution == "MOD"
            and item.product_type == "L1B"
        ]
        geo_records = [
            item
            for item in records
            if item.platform == platform and item.product_type == "GEO"
        ]

        for img in sorted(img_records, key=lambda item: item.cmr_granule_id):
            img_geo = _closest_geolocation(img, geo_records, "IMG")
            candidates: list[tuple[float, GranuleRecord]] = []
            for mod in mod_records:
                if (
                    img.orbit_number
                    and mod.orbit_number
                    and img.orbit_number != mod.orbit_number
                ):
                    continue
                img_time = img.start_time or img.acquisition_time
                mod_time = mod.start_time or mod.acquisition_time
                if img_time is None or mod_time is None:
                    continue
                delta = abs((mod_time - img_time).total_seconds())
                candidates.append((delta, mod))

            if not candidates:
                pairs.append(
                    GranulePair(
                        img_granule_id=img.cmr_granule_id,
                        mod_granule_id=None,
                        img_geo_granule_id=img_geo.cmr_granule_id if img_geo else None,
                        pair_status="m_missing",
                        m_missing=True,
                        matching_reason="MOD-гранула отсутствует или несовместима",
                    )
                )
                continue

            candidates.sort(key=lambda item: (item[0], item[1].cmr_granule_id))
            closest_delta, mod = candidates[0]
            mod_geo = _closest_geolocation(mod, geo_records, "MOD")

            similar = [
                item
                for item in candidates
                if abs(item[0] - closest_delta) <= timedelta(seconds=1).total_seconds()
            ]
            status: PairStatus = "ambiguous" if len(similar) > 1 else "paired"
            if mod_geo is None:
                status = "geolocation_missing"
                m_missing = False
            else:
                m_missing = status == "m_missing"
            pairs.append(
                GranulePair(
                    img_granule_id=img.cmr_granule_id,
                    mod_granule_id=mod.cmr_granule_id,
                    img_geo_granule_id=img_geo.cmr_granule_id if img_geo else None,
                    mod_geo_granule_id=mod_geo.cmr_granule_id if mod_geo else None,
                    pair_status=status,
                    m_missing=m_missing,
                    matching_delta_seconds=closest_delta,
                    matching_reason=(
                        "выбрана MOD-гранула с минимальной разницей времени"
                        if status == "paired"
                        else "несколько MOD-гранул имеют одинаковое время"
                    ),
                )
            )
    return pairs
