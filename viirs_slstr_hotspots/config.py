"""Загрузка и валидация конфигурации (ФТ-20)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ModelConfig = ConfigDict(extra="forbid")


class TestSharesConfig(BaseModel):
    model_config = ModelConfig

    pixel: float
    cluster: float
    multi: float


class AlgorithmConfig(BaseModel):
    model_config = ModelConfig

    eps0: float = Field(gt=0, description="Порог значимости")
    test_shares: TestSharesConfig
    sigma_rel: float = Field(gt=0, lt=1)
    sieve_multiplier: float = Field(gt=0)
    min_tail_points: int = Field(gt=0)
    tail_confidence: float = Field(ge=0, le=1)
    twilight_bounds_deg: list[float] = Field(min_length=2, max_length=2)
    psf_energy_frac: float = Field(gt=0, lt=1)
    crowded_window_frac: float = Field(ge=0, le=1)
    ndsi_bimodal_ratio: float = Field(ge=0)
    max_window_viirs_i: int = Field(gt=0)
    max_window_slstr: int = Field(gt=0)
    max_window_viirs_m: int = Field(gt=0)


class HistoryConfig(BaseModel):
    model_config = ModelConfig

    n_bins: int = Field(gt=0)
    residual_range_k: float = Field(gt=0)
    n_months: int = Field(gt=0)
    n_max_per_cell: int = Field(gt=0)
    n_min_season: int = Field(gt=0)


class StorageConfig(BaseModel):
    model_config = ModelConfig

    l1b_retention_days: int
    tensor_x_retention_days: int
    tensor_d_retention_days: int
    passport_retention_days: int
    kriging_cache_gb: float


class ComputeConfig(BaseModel):
    model_config = ModelConfig

    n_processes: int | Literal["auto"]
    catalog_poll_minutes: int
    regression_subsample: int
    irls_tol: float
    irls_max_iter: int
    monte_carlo_trials: int = Field(gt=0)
    warmup_window_days: int
    kriging_tile: int
    zarr_block: list[int]


class OutputConfig(BaseModel):
    model_config = ModelConfig

    default_step: str
    on_missing: Literal["nan", "process"]
    planck_t_min: float
    planck_t_max: float
    planck_t_step: float
    working_grid_m: int
    reference_grid_m: int


class AcceptanceConfig(BaseModel):
    model_config = ModelConfig

    p2_qq_tolerance: float
    p5_new_confirmed_frac: float
    p6_detected_frac: float
    p7_burn_match_frac: float
    p8_flare_class_frac: float


class M02Config(BaseModel):
    model_config = ModelConfig

    folded_i4_k: float
    saturated_i4_k: float
    mixed_saturation_z11_threshold: float
    bowtie_scan_rows: int = Field(gt=0)


class DeploymentConfig(BaseModel):
    model_config = ModelConfig

    data_root: str | None = None
    reference_grid_file: str | None = None
    working_projection: str | None = None
    processing_aoi: Any | None = None
    platforms: list[str] | None = None


class Config(BaseModel):
    model_config = ModelConfig

    algorithm: AlgorithmConfig
    history: HistoryConfig
    storage: StorageConfig
    compute: ComputeConfig
    output: OutputConfig
    acceptance: AcceptanceConfig
    m02: M02Config
    deployment: DeploymentConfig


class ConfigError(ValueError):
    """Ошибка валидации конфигурации."""


def load_config(path: Path | None = None) -> Config:
    """Загружает YAML и валидирует через Pydantic; неизвестные поля запрещены."""
    if path is None:
        path = Path(__file__).parent.parent / "config" / "default.yaml"

    try:
        with path.open("r", encoding="utf-8") as source:
            raw_data = yaml.safe_load(source)
    except OSError as exc:
        raise ConfigError(f"Не удалось прочитать конфигурацию {path}") from exc

    try:
        return Config.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(f"Ошибка в конфигурации {path}:\n{exc}") from exc
