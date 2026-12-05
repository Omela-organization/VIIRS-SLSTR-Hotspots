"""Тесты читателя L1B через satpy (HS-04)."""
from __future__ import annotations

import numpy as np
import pytest

from viirs_slstr_hotspots.acquisition import reader


class _FakeScene:
    """Двойник satpy.Scene: массивы предзагружены, load — no-op."""

    def __init__(self, calibrated, plain=None):
        self._calibrated = calibrated  # {(name, calibration): array}
        self._plain = plain or {}      # {name: array}

    def available_dataset_names(self):
        names = {n for (n, _) in self._calibrated} | set(self._plain)
        return list(names)

    def load(self, names, calibration=None):
        pass

    def crop(self, bbox=None, ll_bbox=None):
        return self

    def __getitem__(self, key):
        if isinstance(key, tuple):
            name, cal = key
            arr = self._calibrated.get((name, cal))
            if arr is None:
                arr = self._plain.get(name)
        else:
            name = key
            # plain-поля (lat/lon/углы) в приоритете
            arr = self._plain.get(name)
            if arr is None:
                # явный детерминированный порядок, без зависимости от dict
                for cal in ("brightness_temperature", "reflectance", "radiance"):
                    arr = self._calibrated.get((name, cal))
                    if arr is not None:
                        break
        if arr is None:
            raise KeyError(f"{key} not found")

        class _W:
            pass
        w = _W()
        w.values = arr
        return w


def _is_mod_paths(paths) -> bool:
    """MOD-гранулы: VJ102MOD, VJ103MOD, VNP02MOD и т.п.

    Важно: НЕ проверять подстроку "VJ10" — она есть и у IMG, и у MOD.
    """
    return any("MOD" in str(p).upper() for p in paths)


def _install_fake_scene(monkeypatch, i_arrays, m_arrays):
    """i_arrays/m_arrays: (calibrated_dict, plain_dict)."""

    def _fake_open(paths, bbox):
        cal, plain = m_arrays if _is_mod_paths(paths) else i_arrays
        return _FakeScene(cal, plain)

    monkeypatch.setattr(reader, "_open_cropped", _fake_open)


def _build_arrays(h_i=6, w_i=8):
    h_m, w_m = h_i // 2, w_i // 2

    i_cal = {
        ("I04", "brightness_temperature"): np.full((h_i, w_i), 290.0),
        ("I05", "brightness_temperature"): np.full((h_i, w_i), 275.0),
        ("I04", "radiance"): np.full((h_i, w_i), 0.5),
        ("I05", "radiance"): np.full((h_i, w_i), 8.0),
    }
    i_plain = {
        "latitude": np.full((h_i, w_i), 43.0),
        "longitude": np.full((h_i, w_i), 131.0),
        "solar_zenith_angle": np.full((h_i, w_i), 30.0),
        "satellite_zenith_angle": np.full((h_i, w_i), 20.0),
        "satellite_azimuth_angle": np.full((h_i, w_i), 100.0),
        "solar_azimuth_angle": np.full((h_i, w_i), 150.0),
    }
    m_cal = {
        ("M13", "brightness_temperature"): np.full((h_m, w_m), 290.0),
        ("M15", "brightness_temperature"): np.full((h_m, w_m), 275.0),
        ("M13", "radiance"): np.full((h_m, w_m), 0.5),
        ("M15", "radiance"): np.full((h_m, w_m), 8.0),
        ("M10", "reflectance"): np.full((h_m, w_m), 0.1),
        ("M11", "reflectance"): np.full((h_m, w_m), 0.05),
    }
    m_plain = {
        "latitude": np.full((h_m, w_m), 43.0),
        "longitude": np.full((h_m, w_m), 131.0),
        "solar_zenith_angle": np.full((h_m, w_m), 30.0),
        "satellite_zenith_angle": np.full((h_m, w_m), 20.0),
        "satellite_azimuth_angle": np.full((h_m, w_m), 100.0),
        "solar_azimuth_angle": np.full((h_m, w_m), 150.0),
    }
    return (i_cal, i_plain), (m_cal, m_plain)


def test_trim_to_2x_exact():
    i_arr = np.zeros((10, 12))
    m_arr = np.zeros((5, 6))
    i_out, m_out = reader._trim_to_2x(i_arr, m_arr)
    assert i_out.shape == (10, 12)
    assert m_out.shape == (5, 6)


def test_trim_to_2x_crops_odd_shapes():
    i_arr = np.zeros((11, 13))
    m_arr = np.zeros((6, 7))
    i_out, m_out = reader._trim_to_2x(i_arr, m_arr)
    assert i_out.shape == (10, 12)
    assert m_out.shape == (5, 6)


def test_trim_to_2x_when_m_larger():
    i_arr = np.zeros((8, 10))
    m_arr = np.zeros((5, 6))
    i_out, m_out = reader._trim_to_2x(i_arr, m_arr)
    assert i_out.shape == (8, 10)
    assert m_out.shape == (4, 5)


def test_read_pair_idempotent(tmp_path, monkeypatch):
    _install_fake_scene(monkeypatch, *_build_arrays())
    out = tmp_path / "pair.npz"

    first = reader.read_pair_to_npz(
        i_paths=[tmp_path / "VJ102IMG.nc"],
        m_paths=[tmp_path / "VJ102MOD.nc"],
        bbox=(129.0, 41.0, 141.0, 51.0),
        out_path=out,
    )
    assert first.is_file()
    mtime = out.stat().st_mtime_ns

    second = reader.read_pair_to_npz(
        i_paths=[tmp_path / "VJ102IMG.nc"],
        m_paths=[tmp_path / "VJ102MOD.nc"],
        bbox=(129.0, 41.0, 141.0, 51.0),
        out_path=out,
    )
    assert second == first
    assert out.stat().st_mtime_ns == mtime


def test_read_pair_has_expected_fields(tmp_path, monkeypatch):
    _install_fake_scene(monkeypatch, *_build_arrays())
    out = tmp_path / "pair.npz"
    reader.read_pair_to_npz(
        i_paths=[tmp_path / "VJ102IMG.nc"],
        m_paths=[tmp_path / "VJ102MOD.nc"],
        bbox=(129.0, 41.0, 141.0, 51.0),
        out_path=out,
    )
    data = np.load(out)
    expected = {
        "I04_bt", "I05_bt", "M13_bt", "M15_bt",
        "I04_radiance", "I05_radiance", "M13_radiance", "M15_radiance",
        "M10_refl", "M11_refl",
        "lat_i", "lon_i", "sza_i", "vza_i", "vaa_i", "saa_i",
        "lat_m", "lon_m", "sza_m", "vza_m", "vaa_m", "saa_m",
    }
    assert expected.issubset(data.files)
    assert data["I04_bt"].dtype == np.float32
    assert data["I04_bt"].shape == (6, 8)
    assert data["M13_bt"].shape == (3, 4)


def test_read_pair_raises_on_missing_i(tmp_path):
    with pytest.raises(FileNotFoundError):
        reader.read_pair_to_npz(
            i_paths=[],
            m_paths=[tmp_path / "VJ102MOD.nc"],
            bbox=(129.0, 41.0, 141.0, 51.0),
            out_path=tmp_path / "p.npz",
        )


def test_read_pair_raises_on_missing_m(tmp_path, monkeypatch):
    _install_fake_scene(monkeypatch, *_build_arrays())
    with pytest.raises(FileNotFoundError, match="M-файлов"):
        reader.read_pair_to_npz(
            i_paths=[tmp_path / "VJ102IMG.nc"],
            m_paths=[],
            bbox=(129.0, 41.0, 141.0, 51.0),
            out_path=tmp_path / "p.npz",
        )
