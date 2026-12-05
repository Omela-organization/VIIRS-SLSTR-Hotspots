"""Интеграционный тест: reader -> npz -> M01 (частичный цикл M00 -> M01)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from viirs_slstr_hotspots.acquisition import reader
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01


class _FakeScene:
    """Двойник satpy.Scene: массивы предзагружены, load - no-op."""

    def __init__(self, calibrated, plain):
        self._calibrated = calibrated
        self._plain = plain

    def available_dataset_names(self):
        return list({n for n, _ in self._calibrated} | set(self._plain))

    def load(self, names, calibration=None):
        pass

    def crop(self, bbox=None, ll_bbox=None):
        return self

    def __getitem__(self, key):
        # ВАЖНО: не использовать "or" с массивами - bool(ndarray) падает
        if isinstance(key, tuple):
            name, cal = key
            arr = self._calibrated.get((name, cal))
            if arr is None:
                arr = self._plain.get(name)
        else:
            arr = self._plain.get(key)
            if arr is None:
                arr = next(
                    (v for (n, _), v in self._calibrated.items() if n == key),
                    None,
                )
        if arr is None:
            raise KeyError(key)

        class _W:
            pass
        w = _W()
        w.values = arr
        return w


def _consistent_arrays(h_i=8, w_i=12, plat="NOAA-20"):
    """BT и radiance согласованы через СХК M01 -> radiance_vs_bt даёт 0 ошибок."""
    h_m, w_m = h_i // 2, w_i // 2
    i_cal: dict = {}
    m_cal: dict = {}

    def _fill(target_cal, target_shape, band_pairs):
        for satpy_name, m0_name in band_pairs:
            lam, rsr = m01.load_rsr(satpy_name, plat)
            bt = 290.0
            rad = float(m01.band_radiance(lam, rsr, [bt])[0])
            target_cal[(m0_name, "brightness_temperature")] = np.full(
                target_shape, bt, dtype=np.float64
            )
            target_cal[(m0_name, "radiance")] = np.full(
                target_shape, rad, dtype=np.float64
            )

    _fill(i_cal, (h_i, w_i), [("I4", "I04"), ("I5", "I05")])
    _fill(m_cal, (h_m, w_m), [("M13", "M13"), ("M15", "M15")])

    m_cal[("M10", "reflectance")] = np.full((h_m, w_m), 0.1, dtype=np.float64)
    m_cal[("M11", "reflectance")] = np.full((h_m, w_m), 0.05, dtype=np.float64)

    def _geo(shape):
        return {
            "latitude": np.full(shape, 43.0, dtype=np.float64),
            "longitude": np.full(shape, 131.0, dtype=np.float64),
            "solar_zenith_angle": np.full(shape, 30.0, dtype=np.float64),
            "satellite_zenith_angle": np.full(shape, 20.0, dtype=np.float64),
            "satellite_azimuth_angle": np.full(shape, 100.0, dtype=np.float64),
            "solar_azimuth_angle": np.full(shape, 150.0, dtype=np.float64),
        }

    return (i_cal, _geo((h_i, w_i))), (m_cal, _geo((h_m, w_m)))


class _Journal:
    def __init__(self):
        self.records = []

    def record(self, *a, **kw):
        self.records.append((a, kw))


class _Quality:
    def __init__(self):
        self.data = {}

    def set(self, k, v):
        self.data[k] = v


class _Cfg:
    class output:
        planck_t_min = 150.0
        planck_t_max = 2500.0
        planck_t_step = 0.1


def test_reader_output_feeds_m01(tmp_path, monkeypatch):
    i_set, m_set = _consistent_arrays()

    def _fake_open(paths, bbox):
        # VIIRS-продукты заканчиваются на IMG или MOD
        name = str(paths[0])
        if "MOD" in name:
            cal, plain = m_set
        elif "IMG" in name:
            cal, plain = i_set
        else:
            raise ValueError(f"Неизвестная гранула: {name}")
        return _FakeScene(cal, plain)

    monkeypatch.setattr(reader, "_open_cropped", _fake_open)

    npz_path = reader.read_pair_to_npz(
        i_paths=[tmp_path / "VJ102IMG.nc", tmp_path / "VJ103IMG.nc"],
        m_paths=[tmp_path / "VJ102MOD.nc", tmp_path / "VJ103MOD.nc"],
        bbox=(129.0, 41.0, 141.0, 51.0),
        out_path=tmp_path / "granule.npz",
    )

    m00_json = tmp_path / "m00.json"
    m00_json.write_text(
        json.dumps({
            "status": "success",
            "granules": [{
                "platform": "NOAA20",
                "granule_id": "granule_001",
                "data_path": str(npz_path),
            }],
        }),
        encoding="utf-8",
    )

    quality = _Quality()
    result = m01.run(
        _Cfg(),
        {"m00": m00_json},
        {"m01": tmp_path / "m01.json"},
        _Journal(),
        quality,
    )

    assert result["ok"] is True
    q = quality.data["m01"]
    assert q["granules_succeeded"] == 1
    assert q["tables"] == 6
    assert q["p1_n_beyond_0_05k"] == 0
    assert q["p1_max_error_k"] <= 0.05

    meta = json.loads((tmp_path / "m01.json").read_text(encoding="utf-8"))
    assert meta["granules"][0]["p1_roundtrip"]["I04"]["mode"] == "radiance_vs_bt"
    assert meta["granules"][0]["p1_roundtrip"]["M13"]["mode"] == "radiance_vs_bt"

    out_npz = Path(meta["granules"][0]["output_path"])
    assert out_npz.is_file()
    data = np.load(out_npz)
    assert "pixel_area_i" in data.files
    assert "glint_i" in data.files
    assert "I04_bt_on_M" in data.files
