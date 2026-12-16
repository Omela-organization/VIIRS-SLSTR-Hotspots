"""Синтетические точечные очаги в локальных окнах яркостной температуры M01."""

from dataclasses import dataclass

import numpy as np

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.config import Config
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01
from viirs_slstr_hotspots.pipeline.psf import GaussianPSF


@dataclass(frozen=True)
class Fire:
    frp_mw: float
    temperature_k: float

    def __post_init__(self):
        if not C.FRP_MIN_MW <= self.frp_mw <= C.FRP_MAX_MW:
            raise ValueError("FRP вне диапазона")
        if not C.FLAME_T_MIN <= self.temperature_k <= C.FLAME_T_MAX:
            raise ValueError("Температура очага вне диапазона")

    @property
    def area_m2(self) -> float:
        """Полная мощность излучения чёрного тела по Стефану — Больцману."""
        return self.frp_mw * C.WATTS_PER_MW / (C.SIGMA * self.temperature_k**4)

    @classmethod
    def from_area(cls, area_m2: float, temperature_k: float):
        return cls(area_m2 * C.SIGMA * temperature_k**4 / C.WATTS_PER_MW, temperature_k)


@dataclass(frozen=True)
class ThermalBand:
    """Таблица M01 многократно используется для разных очагов и окон."""

    temperatures: np.ndarray
    radiances: np.ndarray

    @classmethod
    def from_rsr(cls, cfg: Config, wavelengths_um, response):
        out = cfg.output
        return cls(
            *m01.build_lut(
                wavelengths_um, response, out.planck_t_min, out.planck_t_max, out.planck_t_step
            )
        )

    @classmethod
    def viirs(cls, cfg: Config, band: str, platform=None):
        name = C.VIIRS_THERMAL_BANDS.get(band, band)
        if name not in C.VIIRS_THERMAL_BANDS.values():
            raise ValueError(f"Неизвестный тепловой канал {band}")
        return cls.from_rsr(cfg, *m01.load_rsr(name, platform))

    def mix(self, background_k, fire: Fire, pixel_area_m2, eta=1.0):
        """Смешивает яркости. Для контрольного случая весь сигнал в одном пикселе."""
        area = np.asarray(pixel_area_m2, dtype=float)
        eta = np.asarray(eta, dtype=float)
        if not np.all(np.isfinite(area) & (area > 0)):
            raise ValueError("Некорректная площадь пикселя")
        if not np.all((0 <= eta) & (eta <= 1)):
            raise ValueError("Некорректная доля энергии")
        fraction = eta * fire.area_m2 / area
        if np.any(fraction > 1):
            raise ValueError("Доля заполнения пикселя больше единицы")
        t, light = self.temperatures, self.radiances
        if not t[0] <= fire.temperature_k <= t[-1]:
            raise ValueError("Температура очага вне таблицы Планка")
        hot = np.interp(fire.temperature_k, t, light)
        bg = np.interp(background_k, t, light, left=np.nan, right=np.nan)
        mixed = bg + fraction * (hot - bg)
        return m01.brightness_temperature(mixed, t, light)

    def inject(self, background_k, fire: Fire, pixel_area_m2, psf: GaussianPSF, center):
        """Возвращает новое окно BT (K). Координаты центра (строка, столбец)."""
        weights = psf.weights(np.shape(background_k), center)
        return self.mix(background_k, fire, pixel_area_m2, weights)


class M01Injector:
    """Один экземпляр на платформу и сетку. Не изменяет исходные массивы."""

    def __init__(self, cfg: Config, view: str, *, platform=None, psf: GaussianPSF | None = None):
        if view not in C.M01_FIRE_FIELDS:
            raise ValueError(f"Нет полей M01 для {view}")
        self.psf = psf or GaussianPSF.for_view(view)
        self.radius = self.psf.guard_radius(cfg)
        self.area_key, names = C.M01_FIRE_FIELDS[view]
        self.bands = {f"{name}_bt": ThermalBand.viirs(cfg, name, platform) for name in names}

    def patch(self, data, fire: Fire, center):
        """Возвращает срезы и словарь обновлённых окон на родной сетке M01."""
        area = data[self.area_key]
        y, x = center
        height, width = area.shape
        if not (-0.5 <= y < height - 0.5 and -0.5 <= x < width - 0.5):
            raise ValueError("Очаг за пределами гранулы")
        i, j = int(y + 0.5), int(x + 0.5)
        r = self.radius
        rows = slice(max(0, i - r), min(height, i + r + 1))
        cols = slice(max(0, j - r), min(width, j + r + 1))
        window = (rows, cols)
        local_area = area[window]
        eta = self.psf.weights(local_area.shape, (y - rows.start, x - cols.start))
        # M01 дополняет края площади NaN. Там сохраняем исходный сигнал.
        valid = np.isfinite(local_area) & (local_area > 0)
        if not valid[i - rows.start, j - cols.start]:
            raise ValueError("Нет площади пикселя очага")
        updates = {}
        for key, band in self.bands.items():
            field = data[key]
            if field.shape != area.shape:
                raise ValueError(f"Сетка {key} не совпадает с {self.area_key}")
            bt = field[window].astype(float)
            bt[valid] = band.mix(bt[valid], fire, local_area[valid], eta[valid])
            updates[key] = bt
        return window, updates


def inject_m01(data, fire: Fire, center_i, *, injector_i: M01Injector, injector_m: M01Injector):
    """Копия гранулы с одним очагом на обеих сетках и обновлённой коллокацией."""
    if injector_i.area_key != "pixel_area_i" or injector_m.area_key != "pixel_area_m":
        raise ValueError("Ожидались инжекторы VIIRS_I и VIIRS_M")
    result = dict(data)
    scale = C.VIIRS_I_PER_M_AXIS
    if result["pixel_area_i"].shape != tuple(scale * n for n in result["pixel_area_m"].shape):
        raise ValueError("Размеры сеток I и M несовместимы")
    # Начало координат в центре первого пикселя, общая граница обеих сеток на -0.5.
    center_m = tuple((v + 0.5) / scale - 0.5 for v in center_i)
    for injector, center, suffix, collocate in (
        (injector_i, center_i, "_on_M", m01.collocate_i_to_m),
        (injector_m, center_m, "_on_I", m01.collocate_m_to_i),
    ):
        window, updates = injector.patch(result, fire, center)
        for key, patch in updates.items():
            field = result[key].copy()
            field[window] = patch
            result[key] = field
            result[key + suffix] = collocate(field).astype(np.float32, copy=False)
    return result
