"""Проверки ФРТ, Монте-Карло и внедрения на сетках M01."""

import numpy as np
import pytest

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.config import load_config
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01
from viirs_slstr_hotspots.pipeline.psf import GaussianPSF
from viirs_slstr_hotspots.pipeline.synthetic_fires import Fire, M01Injector, ThermalBand, inject_m01


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def fire():
    return Fire.from_area(50, 800)


@pytest.fixture
def offline(monkeypatch):
    # Детерминированная прямоугольная СХК M01 без сетевых обращений pyspectral.
    def response(name, platform):
        return np.linspace(*m01._FALLBACK_BAND_RANGES_UM[name], 32), np.ones(32)

    monkeypatch.setattr(m01, "load_rsr", response)


@pytest.mark.parametrize("name, expected, tolerance", [("I04", 23, 0.3), ("I05", 0.4, 0.06)])
def test_full_signal(cfg, fire, offline, name, expected, tolerance):
    band = ThermalBand.viirs(cfg, name)
    assert fire.area_m2 == pytest.approx(50)
    assert band.mix(290, fire, cfg.output.working_grid_m**2) - 290 == pytest.approx(
        expected, abs=tolerance
    )


@pytest.mark.parametrize("view", C.PSF_FWHM_M)
def test_guard_is_minimal_even_at_corner(cfg, view):
    psf = GaussianPSF.for_view(view, pitch_m=(500, 375))
    r = psf.guard_radius(cfg)
    assert psf.outside_fraction(r) < 0.01 <= psf.outside_fraction(r - 1)
    weights = psf.weights((2 * r + 1, 2 * r + 1), (r - 0.5, r - 0.5))
    assert 1 - weights.sum() == pytest.approx(psf.outside_fraction(r))
    cfg.algorithm.psf_energy_frac = psf.outside_fraction(r)
    assert psf.guard_radius(cfg) == r + 1


def test_monte_carlo(cfg):
    psf = GaussianPSF.for_view("VIIRS_I")
    sample = psf.sample_eta(cfg, one_dimensional=True)
    assert sample.shape == (100_000,)
    assert sample.mean() == pytest.approx(0.67, abs=0.01)
    eta = psf.sample_eta(cfg)
    assert eta.mean() == pytest.approx(sample.mean() ** 2, abs=0.002)
    np.testing.assert_array_equal(eta, psf.sample_eta(cfg))
    assert not np.array_equal(eta, psf.sample_eta(cfg, seed=C.PSF_SEED + 1))
    cfg.compute.monte_carlo_trials = 17
    assert psf.sample_eta(cfg).size == 17


@pytest.mark.parametrize("power,temp", [(0.05, 650), (50, 1350), (50, 650), (0.05, 1350)])
def test_limits(power, temp):
    fire = Fire(power, temp)
    assert Fire.from_area(fire.area_m2, temp).frp_mw == pytest.approx(power)


@pytest.mark.parametrize(
    "power,temp", [(0.049, 800), (51, 800), (1, 649), (1, 1351), (np.nan, 800)]
)
def test_bad_fire(power, temp):
    with pytest.raises(ValueError):
        Fire(power, temp)


@pytest.mark.parametrize("view", C.M01_FIRE_FIELDS)
def test_patch_m01(cfg, offline, fire, view, tmp_path):
    injector = M01Injector(cfg, view)
    area_key, bands = C.M01_FIRE_FIELDS[view]
    area = np.full((9, 9), 375.0**2)
    area[0] = np.nan
    fields = {f"{b}_bt": np.full(area.shape, 290.0) for b in bands}
    path = tmp_path / "m01.npz"
    np.savez(path, **fields, **{area_key: area})
    with np.load(path) as data:
        window, patch = injector.patch(data, fire, (1, 0.25))
        assert patch.keys() == fields.keys()
        for key, bt in patch.items():
            assert bt.shape == area[window].shape
            np.testing.assert_array_equal(bt[0], 290)
            assert bt[1, 0] > bt[1, 1] > bt[1, 2] > 290
            np.testing.assert_array_equal(data[key], 290)
        with pytest.raises(ValueError):
            injector.patch(data, fire, (0, 0))


def test_injection_conserves_excess_radiance(cfg, fire, offline):
    band = ThermalBand.viirs(cfg, "I4")
    psf = GaussianPSF(0.6, 0.4)
    bg = np.full((13, 13), 290.0)
    area = np.linspace(1e5, 2e5, bg.size).reshape(bg.shape)
    result = band.inject(bg, fire, area, psf, (6.4, 5.8))

    def light(t):
        return np.interp(t, band.temperatures, band.radiances)

    assert ((light(result) - light(bg)) * area).sum() == pytest.approx(
        (light(800) - light(290)) * 50
    )
    assert psf.weights(bg.shape, (0, 0)).sum() < 1
    np.testing.assert_array_equal(bg, 290)


def test_full_granule(cfg, fire, offline):
    i = M01Injector(cfg, "VIIRS_I")
    m = M01Injector(cfg, "VIIRS_M")
    data = {}
    for injector, size, pitch in ((i, 16, 375), (m, 8, 750)):
        data[injector.area_key] = np.full((size, size), pitch**2)
        for key in injector.bands:
            data[key] = np.full((size, size), 290, dtype=np.float32)
    result = inject_m01(data, fire, (6.5, 8.5), injector_i=i, injector_m=m)
    for key in i.bands:
        np.testing.assert_array_equal(result[key + "_on_M"], m01.collocate_i_to_m(result[key]))
        assert result[key][6, 8] == result[key][7, 9] > 290
        assert data[key].max() == 290
    for key in m.bands:
        np.testing.assert_array_equal(result[key + "_on_I"], m01.collocate_m_to_i(result[key]))
        assert result[key][3, 4] == result[key].max() > 290
        assert result[key][3, 3] == result[key][3, 5]
        assert data[key].max() == 290
