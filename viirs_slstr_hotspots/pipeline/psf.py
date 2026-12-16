"""Интегралы гауссовой ФРТ по пикселям. Все координаты от центров пикселей."""

from dataclasses import dataclass
from math import log, sqrt

import numpy as np
from scipy.special import ndtr

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.config import Config


def _mass(distance, sigma):
    """Доля сигнала в единичном интервале, симметрично для обоих хвостов."""
    d = np.abs(distance)
    return ndtr((0.5 - d) / sigma) - ndtr((-0.5 - d) / sigma)


@dataclass(frozen=True)
class GaussianPSF:
    sigma_y: float
    sigma_x: float

    def __post_init__(self):
        for sigma in (self.sigma_y, self.sigma_x):
            if not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("Ширина ФРТ должна быть конечной и положительной")

    @classmethod
    def for_view(cls, view: str, *, pitch_m=None, fwhm_m=None):
        """Шаг сетки и ширина на полувысоте в метрах, порядок (y, x)."""
        if view not in C.PSF_FWHM_M:
            raise ValueError(f"Неизвестный вид обзора {view}")
        nominal = C.PSF_FWHM_M[view]
        dy, dx = nominal if pitch_m is None else pitch_m
        wy, wx = nominal if fwhm_m is None else fwhm_m
        if not all(np.isfinite(v) and v > 0 for v in (dy, dx, wy, wx)):
            raise ValueError("Некорректная геометрия обзора")
        factor = sqrt(8 * log(2))
        return cls(wy / dy / factor, wx / dx / factor)

    def weights(self, shape, center):
        """Интеграл на заданном окне без переноса потерянной энергии на край."""
        y, x = center
        height, width = shape
        if not (-0.5 <= y < height - 0.5 and -0.5 <= x < width - 0.5):
            raise ValueError("Очаг за пределами окна")
        rows = _mass(np.arange(height) - y, self.sigma_y)
        cols = _mass(np.arange(width) - x, self.sigma_x)
        return np.outer(rows, cols)

    def outside_fraction(self, radius: int) -> float:
        """Максимум за квадратом ±radius при источнике в углу пикселя."""
        if radius < 0:
            raise ValueError("Отрицательный радиус")
        sy, sx = self.sigma_y, self.sigma_x
        ty = ndtr(-radius / sy) + ndtr(-(radius + 1) / sy)
        tx = ndtr(-radius / sx) + ndtr(-(radius + 1) / sx)
        return float(ty + tx - ty * tx)

    def guard_radius(self, cfg: Config) -> int:
        """Минимальный целый радиус, при котором хвост строго ниже порога."""
        radius = 0
        while self.outside_fraction(radius) >= cfg.algorithm.psf_energy_frac:
            radius += 1
        return radius

    def sample_eta(self, cfg: Config, *, seed: int = C.PSF_SEED, one_dimensional=False):
        """Доля в содержащем очаг пикселе для равномерных субпиксельных смещений."""
        rng = np.random.default_rng(seed)
        n = cfg.compute.monte_carlo_trials
        eta = _mass(rng.uniform(-0.5, 0.5, n), self.sigma_x)
        if not one_dimensional:
            eta *= _mass(rng.uniform(-0.5, 0.5, n), self.sigma_y)
        return eta
