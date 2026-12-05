"""Тесты для M1: радиометрия и геометрия (HS-05, ТЗ 5.2, П-1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from viirs_slstr_hotspots.pipeline import m01_radiometry as m01

# ---------- Фикстуры ----------

@pytest.fixture
def fake_cfg() -> Any:
    class _Output:
        planck_t_min = 150.0
        planck_t_max = 2500.0
        planck_t_step = 0.1

    class _Cfg:
        output = _Output

    return _Cfg


@pytest.fixture
def fake_journal() -> Any:
    class _Journal:
        def __init__(self) -> None:
            self.records: list[tuple] = []

        def record(self, step, *, entered, exited, reason=""):
            self.records.append((step, entered, exited, reason))

    return _Journal()


@pytest.fixture
def fake_quality() -> Any:
    class _Quality:
        def __init__(self) -> None:
            self.data: dict[str, Any] = {}

        def set(self, key, value):
            self.data[key] = value

    return _Quality()


@pytest.fixture
def i4_lut():
    # LUT I4: 150-2500 K, шаг 0.1 K (ТЗ)
    lam, rsr = m01.load_rsr("I4", "NOAA-20")
    t_lut, l_lut = m01.build_lut(lam, rsr, 150.0, 2500.0, 0.1)
    return lam, rsr, t_lut, l_lut

@pytest.fixture
def synthetic_granule(tmp_path):
    """Гранула в формате M0: .npz с массивами + m00.json."""
    h_i, w_i = 10, 12
    h_m, w_m = 5, 6
    lat0, lon0 = 43.0, 131.0
    dlat = 375.0 / 111320.0
    dlon = 375.0 / (111320.0 * np.cos(np.deg2rad(lat0)))

    ii, jj = np.meshgrid(np.arange(h_i), np.arange(w_i), indexing="ij")
    lat_i = (lat0 + ii * dlat).astype(np.float64)
    lon_i = (lon0 + jj * dlon).astype(np.float64)
    im, jm = np.meshgrid(np.arange(h_m), np.arange(w_m), indexing="ij")
    lat_m = (lat0 + im * 2 * dlat).astype(np.float64)
    lon_m = (lon0 + jm * 2 * dlon).astype(np.float64)

    def _f(shape, value):
        return np.full(shape, value, dtype=np.float32)

    data_path = tmp_path / "granule_001.npz"
    np.savez_compressed(
        data_path,
        I04_bt=_f((h_i, w_i), 290.0), I05_bt=_f((h_i, w_i), 275.0),
        M13_bt=_f((h_m, w_m), 290.0), M15_bt=_f((h_m, w_m), 275.0),
        M10_refl=_f((h_m, w_m), 0.1), M11_refl=_f((h_m, w_m), 0.05),
        lat_i=lat_i, lon_i=lon_i,
        sza_i=_f((h_i, w_i), 30.0), vza_i=_f((h_i, w_i), 20.0),
        vaa_i=_f((h_i, w_i), 100.0), saa_i=_f((h_i, w_i), 150.0),
        lat_m=lat_m, lon_m=lon_m,
        sza_m=_f((h_m, w_m), 30.0), vza_m=_f((h_m, w_m), 20.0),
        vaa_m=_f((h_m, w_m), 100.0), saa_m=_f((h_m, w_m), 150.0),
    )

    m00_path = tmp_path / "m00.json"
    m00_path.write_text(
        json.dumps({
            "status": "success",
            "granules": [{
                "platform": "NOAA20",
                "granule_id": "granule_001",
                "data_path": str(data_path),
            }],
        }),
        encoding="utf-8",
    )
    return m00_path, data_path

# ---------- Planck ----------

class TestPlanck:
    def test_shape(self):
        out = m01.planck(np.array([3.7, 4.0, 11.0]), np.array([280.0, 300.0]))
        assert out.shape == (2, 3)

    def test_positive_and_finite(self):
        out = m01.planck(np.array([3.7, 4.0, 11.0]), np.array([280.0, 300.0, 320.0]))
        assert np.all(out > 0)
        assert np.all(np.isfinite(out))

    def test_monotonic_in_temp(self):
        out = m01.planck(np.array([4.0]), np.array([270.0, 300.0, 330.0])).ravel()
        assert out[0] < out[1] < out[2]

    def test_wien_side_increases_with_lambda(self):
        # 4 мкм, 300 K: левее пика (~9.66 мкм), B растёт с lambda
        out = m01.planck(np.array([3.7, 3.9, 4.1]), np.array([300.0])).ravel()
        assert np.all(np.diff(out) > 0)

    def test_rj_side_decreases_with_lambda(self):
        # 11 мкм, 300 K: правее пика, B падает с lambda
        out = m01.planck(np.array([10.5, 11.0, 11.5]), np.array([300.0])).ravel()
        assert np.all(np.diff(out) < 0)

    def test_empty(self):
        assert m01.planck(np.array([]), np.array([300.0])).shape == (1, 0)
        assert m01.planck(np.array([4.0]), np.array([])).shape == (0, 1)

# ---------- band_radiance ----------

class TestBandRadiance:
    def test_flat_rsr_matches_trapezoid(self):
        lam = np.linspace(3.55, 3.93, 100)
        rsr = np.ones_like(lam)
        T = np.array([300.0])
        out = m01.band_radiance(lam, rsr, T)
        expected = np.trapezoid(m01.planck(lam, T).ravel(), lam) / (lam[-1] - lam[0])
        assert out[0] == pytest.approx(expected, rel=1e-6)

    def test_shape_mismatch(self):
        with pytest.raises(ValueError):
            m01.band_radiance(np.array([3.7, 4.0]), np.array([1.0]), np.array([300.0]))

    def test_empty(self):
        with pytest.raises(ValueError):
            m01.band_radiance(np.array([]), np.array([]), np.array([300.0]))

    def test_negative_rsr(self):
        with pytest.raises(ValueError):
            m01.band_radiance(
                np.array([3.7, 4.0]), np.array([1.0, -0.5]), np.array([300.0])
            )

# ---------- build_lut ----------

class TestBuildLut:
    def test_range_and_step(self, i4_lut):
        # ТЗ: 150-2500 K, шаг 0.1 K
        _, _, t_lut, l_lut = i4_lut
        assert t_lut[0] == pytest.approx(150.0)
        assert t_lut[-1] == pytest.approx(2500.0)
        assert t_lut.size == 23501
        assert l_lut.size == t_lut.size

    def test_monotonic_l(self, i4_lut):
        _, _, _, l_lut = i4_lut
        assert np.all(np.diff(l_lut) > 0)
        assert np.all(np.isfinite(l_lut))

    def test_invalid_range(self):
        lam, rsr = m01.load_rsr("I4", "NOAA-20")
        with pytest.raises(ValueError):
            m01.build_lut(lam, rsr, 300.0, 250.0, 0.1)

    def test_invalid_step(self):
        lam, rsr = m01.load_rsr("I4", "NOAA-20")
        with pytest.raises(ValueError):
            m01.build_lut(lam, rsr, 150.0, 2500.0, 0.0)


# ---------- brightness_temperature ----------

class TestBrightnessTemperature:
    def test_roundtrip_within_0_05k(self, i4_lut):
        # П-1: расхождение с L1B <= 0.05 K
        lam, rsr, t_lut, l_lut = i4_lut
        T_test = np.array([250.0, 280.0, 300.0, 320.0])
        L = m01.band_radiance(lam, rsr, T_test)
        T_back = m01.brightness_temperature(L, t_lut, l_lut)
        np.testing.assert_allclose(T_back, T_test, atol=0.05)

    def test_roundtrip_off_grid(self, i4_lut):
        # Промежуточные T между узлами сетки
        lam, rsr, t_lut, l_lut = i4_lut
        T_test = np.array([280.05, 305.55, 319.95])
        L = m01.band_radiance(lam, rsr, T_test)
        T_back = m01.brightness_temperature(L, t_lut, l_lut)
        np.testing.assert_allclose(T_back, T_test, atol=0.05)

    def test_out_of_range_returns_nan(self):
        t_lut = np.array([150.0, 200.0, 250.0])
        l_lut = np.array([1.0, 2.0, 3.0])
        T = m01.brightness_temperature(np.array([0.5, 1.5, 5.0]), t_lut, l_lut)
        assert np.isnan(T[0])
        assert T[1] == pytest.approx(175.0)
        assert np.isnan(T[2])

    def test_nan_input_returns_nan(self):
        t_lut = np.array([150.0, 250.0])
        l_lut = np.array([1.0, 3.0])
        T = m01.brightness_temperature(np.array([np.nan, 2.0]), t_lut, l_lut)
        assert np.isnan(T[0])
        assert T[1] == pytest.approx(200.0)

    def test_preserves_shape(self):
        t_lut = np.array([150.0, 250.0])
        l_lut = np.array([1.0, 3.0])
        T = m01.brightness_temperature(
            np.array([[1.5, 2.0], [2.5, 3.0]]), t_lut, l_lut
        )
        assert T.shape == (2, 2)

    def test_non_monotonic_lut_raises(self):
        t_lut = np.array([150.0, 200.0, 250.0])
        l_lut = np.array([1.0, 3.0, 2.0])
        with pytest.raises(ValueError):
            m01.brightness_temperature(np.array([2.0]), t_lut, l_lut)


# ---------- Числовые примеры ТЗ ----------

class TestTZExamples:
    def test_i4_300k_radiance(self):
        # ТЗ: I4 при 300 K -> L ~= 0.447 Вт/(м2 ср мкм)
        lam, rsr = m01.load_rsr("I4", "NOAA-20")
        L = m01.band_radiance(lam, rsr, np.array([300.0]))
        assert L[0] == pytest.approx(0.447, abs=0.1)

    def test_i4_derivative_at_300k(self):
        # ТЗ: dL/dT ~= 0.019 Вт/(м2 ср мкм K) при 300 K
        lam, rsr = m01.load_rsr("I4", "NOAA-20")
        L = m01.band_radiance(lam, rsr, np.array([299.0, 301.0]))
        dLdT = (L[1] - L[0]) / 2.0
        assert dLdT == pytest.approx(0.019, abs=0.005)

    def test_pixel_area_nadir_0_14_km2(self):
        # ТЗ: площадь I-пикселя ~= 0.14 км2 в надире
        step = 375.0
        n = 5
        x, y = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
        area_km2 = m01.pixel_area(x, y) / 1e6
        np.testing.assert_allclose(area_km2, 0.140625, rtol=1e-6)

    def test_pixel_area_edge_0_66_km2(self):
        # ТЗ: площадь I-пикселя ~= 0.66 км2 на краю полосы
        step_across, step_along = 375.0, 1760.0
        n = 5
        x, y = np.meshgrid(np.arange(n) * step_across, np.arange(n) * step_along)
        area_km2 = m01.pixel_area(x, y) / 1e6
        np.testing.assert_allclose(area_km2, 0.66, rtol=1e-6)


# ---------- reflectance ----------

class TestReflectance:
    def test_zero_sza(self):
        rho = m01.reflectance(np.array([0.5]), 1000.0, np.array([0.0]))
        assert rho[0] == pytest.approx(np.pi * 0.5 / 1000.0)

    def test_increases_with_sza(self):
        rho_low = m01.reflectance(np.array([0.5]), 1000.0, np.array([0.0]))
        rho_high = m01.reflectance(np.array([0.5]), 1000.0, np.array([60.0]))
        assert rho_high[0] > rho_low[0]

    def test_sun_distance_scaling(self):
        rho1 = m01.reflectance(np.array([0.5]), 1000.0, np.array([0.0]), d_au=1.0)
        rho2 = m01.reflectance(np.array([0.5]), 1000.0, np.array([0.0]), d_au=2.0)
        assert rho2[0] == pytest.approx(4.0 * rho1[0])


# ---------- pixel_area_latlon ----------

class TestPixelAreaLatLon:
    def test_nadir_size(self):
        # 375 x 375 м в lat/lon на 43N ~= 0.14 км2
        lat0, lon0 = 43.0, 131.0
        dlat = 375.0 / 111320.0
        dlon = 375.0 / (111320.0 * np.cos(np.deg2rad(lat0)))
        n = 5
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        area_km2 = m01.pixel_area_latlon(lat0 + i * dlat, lon0 + j * dlon) / 1e6
        np.testing.assert_allclose(area_km2, 0.14, atol=0.01)

    def test_shape_mismatch(self):
        with pytest.raises(ValueError):
            m01.pixel_area_latlon(np.zeros((5, 5)), np.zeros((5, 4)))

    def test_too_small(self):
        with pytest.raises(ValueError):
            m01.pixel_area_latlon(np.zeros((2, 5)), np.zeros((2, 5)))


# ---------- glint_angle ----------

class TestGlintAngle:
    def test_zero_when_aligned(self):
        angle = m01.glint_angle(np.array([0.0]), np.array([0.0]), np.array([0.0]))
        assert angle[0] == pytest.approx(0.0)

    def test_backscatter(self):
        # vza = sza = 30, raa = 180 -> glint = 60
        angle = m01.glint_angle(
            np.array([30.0]), np.array([30.0]), np.array([180.0])
        )
        assert angle[0] == pytest.approx(60.0, abs=0.1)

    def test_output_in_0_180(self):
        vza = np.linspace(0, 70, 20)
        sza = np.linspace(0, 70, 20)
        raa = np.linspace(0, 360, 20)
        angle = m01.glint_angle(vza, sza, raa)
        assert np.all(angle >= 0)
        assert np.all(angle <= 180)


# ---------- Коллокация I<->M ----------

class TestCollocation:
    def test_m_to_i_shape(self):
        out = m01.collocate_m_to_i(np.zeros((4, 5)))
        assert out.shape == (8, 10)

    def test_m_to_i_values(self):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        out = m01.collocate_m_to_i(arr)
        expected = np.array(
            [[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 4, 4], [3, 3, 4, 4]]
        )
        np.testing.assert_array_equal(out, expected)

    def test_i_to_m_shape(self):
        out = m01.collocate_i_to_m(np.zeros((4, 6)))
        assert out.shape == (2, 3)

    def test_i_to_m_odd_raises(self):
        with pytest.raises(ValueError):
            m01.collocate_i_to_m(np.zeros((3, 4)))

    def test_roundtrip_constant(self):
        arr = np.full((4, 4), 7.0)
        result = m01.collocate_i_to_m(m01.collocate_m_to_i(arr))
        np.testing.assert_allclose(result, arr)


# ---------- load_rsr и вспомогательные ----------

class TestLoadRsr:
    def test_returns_valid_tuple(self):
        lam, rsr = m01.load_rsr("I4", "NOAA-20")
        assert lam.ndim == 1 and rsr.ndim == 1
        assert lam.shape == rsr.shape
        assert lam.size >= 2
        assert np.all(np.isfinite(lam))
        assert np.all(np.isfinite(rsr))
        assert np.all(rsr >= 0)

    def test_normalise_platform(self):
        assert m01._normalise_platform("NOAA20") == "NOAA-20"
        assert m01._normalise_platform("NOAA-20") == "NOAA-20"
        assert m01._normalise_platform("NOAA21") == "NOAA-21"
        assert m01._normalise_platform("NOAA-21") == "NOAA-21"
        assert m01._normalise_platform("SNPP") == "Suomi-NPP"
        assert m01._normalise_platform("Suomi NPP") == "Suomi-NPP"
        assert m01._normalise_platform(None) == "NOAA-20"
        assert m01._normalise_platform("") == "NOAA-20"

    def test_fallback_ranges_match_tz(self):
        assert m01._FALLBACK_BAND_RANGES_UM["I4"] == (3.55, 3.93)
        assert m01._FALLBACK_BAND_RANGES_UM["I5"] == (10.2, 12.7)
        for lo, hi in m01._FALLBACK_BAND_RANGES_UM.values():
            assert lo < hi

    def test_ensure_wavelength_um_from_meters(self):
        lam_um = m01._ensure_wavelength_um(np.array([3.7e-6, 4.0e-6, 4.2e-6]))
        np.testing.assert_allclose(lam_um, [3.7, 4.0, 4.2])

    def test_ensure_wavelength_um_keeps_um(self):
        lam_um = m01._ensure_wavelength_um(np.array([3.7, 4.0, 4.2]))
        np.testing.assert_allclose(lam_um, [3.7, 4.0, 4.2])


# ---------- run() ----------

# ---------- run() ----------

class TestRun:
    def test_full_pipeline(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        m00_path, _ = synthetic_granule
        outputs = {"m01": tmp_path / "m01.json"}

        result = m01.run(fake_cfg, {"m00": m00_path}, outputs, fake_journal, fake_quality)

        assert result["ok"] is True
        meta = json.loads(outputs["m01"].read_text(encoding="utf-8"))
        assert meta["status"] == "ok"
        assert meta["granules_processed"] == 1
        assert meta["granules_succeeded"] == 1
        assert meta["tables_built"] == len(m01.VIIRS_BANDS) == 6
        assert len(meta["granules"]) == 1
        assert meta["granules"][0]["granule_id"] == "granule_001"

        lut_dir = tmp_path / "m01_lut"
        for band in m01.VIIRS_BANDS:
            assert (lut_dir / f"NOAA-20_{band}.npz").is_file()

        npz_path = Path(meta["granules"][0]["output_path"])
        assert npz_path.is_file()
        data = np.load(npz_path)
        expected = {
            "I04_bt", "I05_bt", "M13_bt", "M15_bt",
            "M10_refl", "M11_refl",
            "lat_i", "lon_i", "sza_i", "vza_i", "vaa_i", "saa_i",
            "pixel_area_i", "glint_i",
            "lat_m", "lon_m", "sza_m", "vza_m", "vaa_m", "saa_m",
            "pixel_area_m", "glint_m",
            "I04_bt_on_M", "I05_bt_on_M", "M13_bt_on_I", "M15_bt_on_I",
        }
        assert expected.issubset(data.files)

    def test_lut_files_are_valid(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        m00_path, _ = synthetic_granule
        m01.run(
            fake_cfg,
            {"m00": m00_path},
            {"m01": tmp_path / "m01.json"},
            fake_journal,
            fake_quality,
        )
        for band in m01.VIIRS_BANDS:
            npz = np.load(tmp_path / "m01_lut" / f"NOAA-20_{band}.npz")
            assert {"t_lut", "l_lut", "lam_um", "rsr"}.issubset(npz.files)
            assert np.all(np.diff(npz["t_lut"]) > 0)
            assert np.all(np.diff(npz["l_lut"]) > 0)

    def test_p1_metrics_in_quality(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        # П-1: без radiance идёт roundtrip, ошибка должна быть < 0.05 K
        m00_path, _ = synthetic_granule
        m01.run(
            fake_cfg,
            {"m00": m00_path},
            {"m01": tmp_path / "m01.json"},
            fake_journal,
            fake_quality,
        )
        q = fake_quality.data["m01"]
        assert q["ok"] is True
        assert q["p1_max_error_k"] < 0.05
        assert q["p1_n_beyond_0_05k"] == 0

    def test_deduplicates_platform_band(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        # LUT строится один раз на пару (платформа, канал)
        m00_path, data_path = synthetic_granule
        m00_data = json.loads(m00_path.read_text(encoding="utf-8"))
        m00_data["granules"] = [
            {"platform": "NOAA20", "granule_id": "g1", "data_path": str(data_path)},
            {"platform": "NOAA20", "granule_id": "g2", "data_path": str(data_path)},
            {"platform": "NOAA-20", "granule_id": "g3", "data_path": str(data_path)},
        ]
        m00_path.write_text(json.dumps(m00_data), encoding="utf-8")

        result = m01.run(
            fake_cfg,
            {"m00": m00_path},
            {"m01": tmp_path / "m01.json"},
            fake_journal,
            fake_quality,
        )
        # три одинаковые платформы -> 6 уникальных пар, а не 18
        assert result["result"]["tables_built"] == 6
        assert result["result"]["granules_processed"] == 3

    def test_raises_on_m00_failure(
        self, tmp_path, fake_cfg, fake_journal, fake_quality
    ):
        m00_path = tmp_path / "m00.json"
        m00_path.write_text(
            json.dumps({"status": "error", "error_code": "NO_GRANULES_FOUND"}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="M0"):
            m01.run(
                fake_cfg,
                {"m00": m00_path},
                {"m01": tmp_path / "m01.json"},
                fake_journal,
                fake_quality,
            )

    def test_raises_on_empty_granules(
        self, tmp_path, fake_cfg, fake_journal, fake_quality
    ):
        m00_path = tmp_path / "m00.json"
        m00_path.write_text(
            json.dumps({"status": "success", "granules": []}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            m01.run(
                fake_cfg,
                {"m00": m00_path},
                {"m01": tmp_path / "m01.json"},
                fake_journal,
                fake_quality,
            )

    def test_raises_when_all_granules_without_data_path(
        self, tmp_path, fake_cfg, fake_journal, fake_quality
    ):
        # M0 отметил все гранулы как m_missing -> M1 не может считать
        m00_path = tmp_path / "m00.json"
        m00_path.write_text(
            json.dumps({
                "status": "success",
                "granules": [
                    {"platform": "NOAA20", "granule_id": "g1", "data_path": None},
                ],
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="пригодной"):
            m01.run(
                fake_cfg,
                {"m00": m00_path},
                {"m01": tmp_path / "m01.json"},
                fake_journal,
                fake_quality,
            )

    def test_partial_missing_data_path_is_skipped(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        # Одна гранула с data_path, одна без -> шаг проходит, вторая пропущена
        m00_path, data_path = synthetic_granule
        m00_data = json.loads(m00_path.read_text(encoding="utf-8"))
        m00_data["granules"].append(
            {"platform": "NOAA20", "granule_id": "g_bad", "data_path": None}
        )
        m00_path.write_text(json.dumps(m00_data), encoding="utf-8")

        result = m01.run(
            fake_cfg,
            {"m00": m00_path},
            {"m01": tmp_path / "m01.json"},
            fake_journal,
            fake_quality,
        )
        assert result["ok"] is True
        assert result["result"]["granules_succeeded"] == 1
        assert result["result"]["granules_skipped"][0]["granule_id"] == "g_bad"

    def test_journal_untouched_and_quality_updated(
        self, tmp_path, fake_cfg, fake_journal, fake_quality, synthetic_granule
    ):
        # НФТ-04: M1 не пишет в PixelJournal
        m00_path, _ = synthetic_granule
        m01.run(
            fake_cfg,
            {"m00": m00_path},
            {"m01": tmp_path / "m01.json"},
            fake_journal,
            fake_quality,
        )
        assert fake_journal.records == []
        assert "m01" in fake_quality.data
        assert fake_quality.data["m01"]["ok"] is True
