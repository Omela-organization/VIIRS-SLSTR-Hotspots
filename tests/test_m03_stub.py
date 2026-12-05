"""M2 -> заглушка M3 -> второй проход M2 (раздел 4.1)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from viirs_slstr_hotspots.pipeline import m02_masks, m03_surface


class _Journal:
    def __init__(self) -> None:
        self.records: list[tuple] = []

    def record(self, step, *, entered, exited, reason=""):
        self.records.append((step, entered, exited, reason))


class _Quality:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def set(self, key, value):
        self.data[key] = value


class _M02:
    folded_i4_k = 208.0
    saturated_i4_k = 367.0
    mixed_saturation_z11_threshold = 0.0
    bowtie_scan_rows = 32


class _Cfg:
    m02 = _M02


def _bowtie_geometry(n_scans: int = 4, scan_rows: int = 32, n_cols: int = 20):
    rows = np.arange(n_scans * scan_rows)
    k = rows // scan_rows
    j = rows % scan_rows
    cols = np.arange(n_cols)
    centre = (n_cols - 1) / 2.0
    e = np.abs(cols - centre) / centre
    step = np.round(scan_rows * (1.0 - 0.6 * e)).astype(int)
    lat = 35.0 + 0.001 * (k[:, None] * step[None, :] + j[:, None])
    lon = np.tile(0.001 * cols, (rows.size, 1))
    vza = np.tile(20.0 * e, (rows.size, 1))
    return lat, lon, vza


def _write_m01(path: Path, i4: np.ndarray, t11: np.ndarray, lat: np.ndarray,
               lon: np.ndarray, vza: np.ndarray) -> None:
    np.savez_compressed(path, I04_bt=i4, I05_bt=t11, lat_i=lat, lon_i=lon, vza_i=vza)


def test_m02_m03_stub_runs_second_pass_and_records_journal(tmp_path: Path):
    lat, lon, vza = _bowtie_geometry()
    i4 = np.full(lat.shape, 290.0, dtype=np.float32)
    t11 = np.full(lat.shape, 295.0, dtype=np.float32)
    m01_path = tmp_path / "m01_g1.npz"
    _write_m01(m01_path, i4, t11, lat, lon, vza)
    m01_meta = tmp_path / "m01.json"
    m01_meta.write_text(json.dumps({"status": "ok", "granules": [{
        "granule_id": "g1", "platform": "NOAA-20", "output_path": str(m01_path),
    }]}), encoding="utf-8")

    journal = _Journal()
    quality = _Quality()
    m02_out = tmp_path / "m02.json"
    m02_masks.run(_Cfg(), {"m01": m01_meta}, {"m02": m02_out}, journal, quality)

    m03_out = tmp_path / "m03.json"
    result = m03_surface.run(
        _Cfg(), {"m02": m02_out}, {"m03": m03_out}, journal, quality,
    )

    assert result["ok"] is True
    assert (tmp_path / "m03" / "m03_g1.npz").is_file()
    with np.load(tmp_path / "m03" / "m03_g1.npz") as data:
        assert np.isnan(data["z11"]).all()

    steps = [record[0] for record in journal.records]
    assert steps.index("m02_mixed_saturation") > steps.index("m02_saturated")
    assert steps.index("m02_bowtie_duplicate") > steps.index("m02_mixed_saturation")
    mixed = [r for r in journal.records if r[0] == "m02_mixed_saturation"]
    assert len(mixed) == 1
    assert mixed[0][1] > 0 and mixed[0][2] == 0

    with np.load(tmp_path / "m02" / "m02_g1.npz") as data:
        assert not data["mixed_saturation"].any()
        assert data["bowtie_duplicate"].any()
        assert not (data["suitability"] & data["bowtie_duplicate"]).any()

    assert "m02" in quality.data and "m02_pass2" in quality.data
    assert quality.data["m03"]["status"] == "stub"
