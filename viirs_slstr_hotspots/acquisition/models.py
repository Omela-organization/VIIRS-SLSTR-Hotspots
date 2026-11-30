"""Типы данных подсистемы M00."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Platform = Literal["SNPP", "NOAA20", "NOAA21"]
Resolution = Literal["IMG", "MOD"]
ProductType = Literal["L1B", "GEO"]
PairStatus = Literal[
    "paired",
    "m_missing",
    "ambiguous",
    "pending",
    "geolocation_missing",
]


class GranuleRecord(BaseModel):
    """Нормализованная гранула, полученная из CMR/Earthaccess."""

    model_config = ConfigDict(extra="allow")

    cmr_granule_id: str
    platform: Platform
    resolution: Resolution
    product_type: ProductType
    product_short_name: str
    collection_version: str | None = None
    acquisition_time: datetime | None = None
    processing_time: datetime | None = None
    orbit_number: str | None = None
    granule_id: str
    filename: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    file_size: int | None = Field(default=None, ge=0)
    source_url: str | None = None
    spatial_coverage: str | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)
    earthaccess_result: object = Field(default=None, exclude=True, repr=False)


class DownloadRecord(BaseModel):
    """Физический файл и состояние его проверки."""

    granule: GranuleRecord
    local_path: Path
    file_size: int = Field(ge=0)
    checksum_algorithm: Literal["SHA-256"] = "SHA-256"
    checksum: str
    remote_checksum: str | None = None
    download_status: Literal["downloaded", "already_valid"] = "downloaded"
    validation_status: Literal["valid", "invalid"] = "valid"


class GranulePair(BaseModel):
    """Сопоставление IMG и MOD радиометрии и геолокации."""

    img_granule_id: str
    mod_granule_id: str | None = None
    img_geo_granule_id: str | None = None
    mod_geo_granule_id: str | None = None
    pair_status: PairStatus
    m_missing: bool
    matching_delta_seconds: float | None = None
    matching_reason: str
