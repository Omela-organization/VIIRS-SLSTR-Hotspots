"""Конфигурация подсистемы M00."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ProductConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    radiometry: str
    geolocation: str


class PlatformConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    products: dict[Literal["IMG", "MOD"], ProductConfig]


class PreviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normalization: Literal["percentile"] = "percentile"
    percentile: tuple[float, float] = (2.0, 98.0)
    invalid_fill: int = 0


class DownloadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retries: int = Field(default=3, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0)


class SpatialCropConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_margin: int = Field(default=32, ge=0)


class ViirsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    platforms: dict[Literal["SNPP", "NOAA20", "NOAA21"], PlatformConfig]
    channels: dict[Literal["IMG", "MOD"], list[str]]
    preview: PreviewConfig
    download: DownloadConfig
    spatial_crop: SpatialCropConfig


class M00Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    viirs: ViirsConfig


class M00ConfigError(ValueError):
    """Ошибка YAML-конфигурации M00."""


def load_m00_config(path: Path | None = None) -> M00Config:
    """Загружает и валидирует config/viirs_m00.yaml."""
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / "config" / "viirs_m00.yaml"
    try:
        with path.open("r", encoding="utf-8") as source:
            raw = yaml.safe_load(source)
        return M00Config.model_validate(raw)
    except ValidationError as exc:
        raise M00ConfigError(f"Ошибка конфигурации M00 в {path}: {exc}") from exc
    except OSError as exc:
        raise M00ConfigError(f"Не удалось прочитать конфигурацию M00 {path}") from exc
