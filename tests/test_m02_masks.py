"""Тесты M2: маски качества VIIRS (раздел 5.3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from viirs_slstr_hotspots.pipeline import m02_masks as m02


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


def _write_m01(tmp_path: Path, gid: str, i4: np.ndarray, t11: np.ndarray | None = None,
               lat: np.ndarray | None = None, lon: np.ndarray | None = None,
               vza: np.ndarray | None = None, **extra: np.ndarray) -> Path:
    path = tmp_path / f"m01_{gid}.npz"
    if t11 is None:
        t11 = np.full(i4.shape, 290.0, dtype=np.float32)
    if lat is None:
        lat = np.zeros(i4.shape, dtype=np.float64)
    if lon is None:
        lon = np.zeros(i4.shape, dtype=np.float64)
    if vza is None:
        vza = np.zeros(i4.shape, dtype=np.float32)
    np.savez_compressed(path, I04_bt=i4, I05_bt=t11, lat_i=lat, lon_i=lon,
                        vza_i=vza, **extra)
    return path


def _run_pass1(tmp_path: Path, granule_path: Path, gid: str = "g1"):
    meta_path = tmp_path / "m01.json"
    meta_path.write_text(json.dumps({
        "status": "ok",
        "granules": [{
            "granule_id": gid,
            "platform": "NOAA-20",
            "output_path": str(granule_path),
        }],
    }), encoding="utf-8")
    journal = _Journal()
    quality = _Quality()
    result = m02.run(
        _Cfg(),
        {"m01": meta_path},
        {"m02": tmp_path / "m02.json"},
        journal,
        quality,
    )
    mask_path = granule_path.parent / "m02" / f"m02_{gid}.npz"
    return result, journal, mask_path


def _bowtie_geometry(n_scans: int = 4, scan_rows: int = 32, n_cols: int = 20,
                     base_lat: float = 35.0):
    """Геометрия с bow-tie: строка j скана k стоит в позиции k·s(c) + j.

    Шаг скана s(c) = round(scan_rows·(1 − 0.6·e(c))), e(c) – расстояние от центра
    скана (0 в центре, 1 у края). У краёв s(c) меньше длины скана, поэтому строки
    скана k перекрывают строки скана k + 1. Целочисленный шаг даёт точных двойников.
    Возвращает lat, lon, зенитный угол визирования vza по краю скана и шаг s(c).
    """
    rows = np.arange(n_scans * scan_rows)
    k = rows // scan_rows
    j = rows % scan_rows
    cols = np.arange(n_cols)
    centre = (n_cols - 1) / 2.0
    e = np.abs(cols - centre) / centre
    step = np.round(scan_rows * (1.0 - 0.6 * e)).astype(int)
    along = k[:, None] * step[None, :] + j[:, None]
    lat = base_lat + 0.001 * along
    lon = np.tile(0.001 * cols, (rows.size, 1))
    edge_vza = 20.0 * e
    return lat, lon, np.tile(edge_vza, (rows.size, 1)), step


def test_fill_is_not_suitable(tmp_path):
    i4 = np.array([[290.0, np.nan], [280.0, 270.0]], dtype=np.float32)
    path = _write_m01(tmp_path, "fill", i4)
    _, journal, mask_path = _run_pass1(tmp_path, path)
    with np.load(mask_path) as data:
        fill = data["fill_mask"]
        valid = data["suitability"]
    assert fill[0, 1]
    assert not valid[0, 1]
    assert ("m02_fill", 4, 1, "fill") in journal.records


def test_bad_quality_is_not_suitable(tmp_path):
    i4 = np.full((2, 2), 290.0, dtype=np.float32)
    bad = np.array([[False, True], [False, False]])
    path = _write_m01(tmp_path, "bad", i4, I04_flags=bad)
    _, journal, mask_path = _run_pass1(tmp_path, path)
    with np.load(mask_path) as data:
        valid = data["suitability"]
    assert not valid[0, 1]
    assert ("m02_bad", 4, 1, "bad") in journal.records


def test_bad_quality_helper_accepts_explicit_bad_flag():
    bad = np.array([[False, True], [False, False]])
    result = m02.detect_bad_quality({"I04_bad": bad}, "I04")
    np.testing.assert_array_equal(result, bad)


def test_folded_208_and_saturated_367_flags():
    i4 = np.array([[208.0, 367.0], [209.0, 366.0]], dtype=np.float32)
    folded = m02.detect_folded(i4, 208.0)
    saturated = m02.detect_saturated(i4, 367.0)
    np.testing.assert_array_equal(folded, [[True, False], [False, False]])
    np.testing.assert_array_equal(saturated, [[False, True], [False, False]])


def test_folded_and_saturated_leave_background_but_stay_candidates(tmp_path):
    i4 = np.array([[208.0, 367.0], [290.0, 290.0]], dtype=np.float32)
    path = _write_m01(tmp_path, "fs", i4)
    _, journal, mask_path = _run_pass1(tmp_path, path)
    with np.load(mask_path) as data:
        candidates = data["suitability"]
        background = data["background"]
        flags = data["flags"]
    np.testing.assert_array_equal(candidates, [[True, True], [True, True]])
    np.testing.assert_array_equal(background, [[False, False], [True, True]])
    assert flags[0, 0] == m02.FOLDED
    assert flags[0, 1] == m02.SATURATED
    assert ("m02_folded", 4, 1, "folded") in journal.records
    assert ("m02_saturated", 3, 1, "saturated") in journal.records


def test_mixed_saturation_formula_t4_below_t11_with_positive_z11():
    t4 = np.full((2, 2), 290.0, dtype=np.float32)
    t11 = np.array([[285.0, 295.0], [295.0, 295.0]], dtype=np.float32)
    z11 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    mixed = m02.detect_mixed_saturation(t4, t11, z11)
    np.testing.assert_array_equal(mixed, [[False, True], [True, False]])


def test_second_pass_mixed_saturation_and_journal(tmp_path):
    i4 = np.full((2, 2), 290.0, dtype=np.float32)
    t11 = np.array([[285.0, 295.0], [295.0, 295.0]], dtype=np.float32)
    z11 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    path = _write_m01(tmp_path, "mixed", i4, t11=t11)
    _, _, mask_path = _run_pass1(tmp_path, path)
    journal = _Journal()
    m02.run_second_pass(
        _Cfg(),
        [{"mask_path": mask_path, "m01_path": path, "z11": z11, "platform": "NOAA-20"}],
        journal,
        _Quality(),
    )
    with np.load(mask_path) as data:
        mixed = data["mixed_saturation"]
        flags = data["flags"]
        background = data["background"]
    np.testing.assert_array_equal(mixed, [[False, True], [True, False]])
    assert flags[0, 1] == m02.MIXED_SATURATION
    np.testing.assert_array_equal(background, [[True, False], [False, True]])
    assert ("m02_mixed_saturation", 4, 2, "mixed_saturation") in journal.records


def test_every_flag_has_journal_counts_in_order(tmp_path):
    i4 = np.array([[np.nan, 208.0], [367.0, 290.0]], dtype=np.float32)
    t11 = np.array([[290.0, 290.0], [290.0, 300.0]], dtype=np.float32)
    z11 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    path = _write_m01(tmp_path, "all", i4, t11=t11)
    _, journal, mask_path = _run_pass1(tmp_path, path)
    m02.run_second_pass(
        _Cfg(),
        [{"mask_path": mask_path, "m01_path": path, "z11": z11, "platform": "NOAA-20"}],
        journal,
        _Quality(),
    )
    steps = [record[0] for record in journal.records]
    assert steps == [
        "m02_fill", "m02_bad", "m02_folded", "m02_saturated",
        "m02_mixed_saturation", "m02_bowtie_duplicate",
    ]
    assert ("m02_fill", 4, 1, "fill") in journal.records
    assert ("m02_folded", 3, 1, "folded") in journal.records
    assert ("m02_saturated", 2, 1, "saturated") in journal.records
    assert ("m02_mixed_saturation", 1, 1, "mixed_saturation") in journal.records


def test_zone_boundaries_from_constants():
    assert m02.zone_for_latitude(np.array([31.0])) == "south"
    assert m02.zone_for_latitude(np.array([40.0])) == "middle"
    assert m02.zone_for_latitude(np.array([45.0])) == "north"


def test_bowtie_duplicates_only_in_overlap_and_no_first_scan():
    lat, lon, vza, _ = _bowtie_geometry()
    mask = m02.build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=32)
    assert mask.any()
    assert not mask[3 * 32 + 19:].any()
    assert not mask[:32].any()
    centre_rows = np.nonzero(mask[:, 9:11].any(axis=1))[0]
    assert np.all(centre_rows % 32 == 0)


def test_bowtie_each_matched_pair_keeps_exactly_one_pixel():
    lat, lon, vza, step = _bowtie_geometry()
    mask = m02.build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=32)
    for k in range(3):
        for c in range(lat.shape[1]):
            for j in range(step[c], 32):
                row_a = k * 32 + j
                row_b = (k + 1) * 32 + (j - step[c])
                if _row_is_searched(step, j):
                    assert mask[row_a, c] != mask[row_b, c], (k, j, c)


def _row_is_searched(step: np.ndarray, j: int) -> bool:
    overlapped = j >= step
    return overlapped.mean() > 0.5


def test_bowtie_tie_keeps_pixel_of_earlier_scan():
    lat, lon, vza, step = _bowtie_geometry()
    mask = m02.build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=32)
    assert not mask[:32].any()
    assert mask[32:64].any()


def test_bowtie_keeps_pixel_with_smaller_vza():
    lat, lon, vza, step = _bowtie_geometry()
    scan_index = np.arange(lat.shape[0]) // 32
    later_has_bigger_vza = vza - 10.0 * scan_index[:, None]
    mask = m02.build_bowtie_duplicate_mask(lat, lon, later_has_bigger_vza, scan_rows=32)
    assert mask[:32].any()
    for k in range(3):
        for c in range(lat.shape[1]):
            for j in range(step[c], 32):
                if _row_is_searched(step, j):
                    row_a = k * 32 + j
                    row_b = (k + 1) * 32 + (j - step[c])
                    assert mask[row_a, c] and not mask[row_b, c]


def test_bowtie_mask_is_deterministic():
    lat, lon, vza, _ = _bowtie_geometry()
    first = m02.build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=32)
    second = m02.build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=32)
    np.testing.assert_array_equal(first, second)


def test_bowtie_mask_identical_for_two_granules_of_one_zone(tmp_path):
    lat_a, lon_a, vza_a, _ = _bowtie_geometry(base_lat=35.0)
    lat_b, lon_b, vza_b, _ = _bowtie_geometry(base_lat=35.5)
    i4 = np.full(lat_a.shape, 290.0, dtype=np.float32)
    path_a = _write_m01(tmp_path, "a", i4, lat=lat_a, lon=lon_a, vza=vza_a)
    path_b = _write_m01(tmp_path, "b", i4, lat=lat_b, lon=lon_b, vza=vza_b)
    z11 = np.full(lat_a.shape, -1.0, dtype=np.float32)
    meta_path = tmp_path / "m01.json"
    meta_path.write_text(json.dumps({
        "status": "ok",
        "granules": [
            {"granule_id": "a", "platform": "NOAA-20", "output_path": str(path_a)},
            {"granule_id": "b", "platform": "NOAA-20", "output_path": str(path_b)},
        ],
    }), encoding="utf-8")
    m02.run(_Cfg(), {"m01": meta_path}, {"m02": tmp_path / "m02.json"},
            _Journal(), _Quality())
    granules = [
        {"mask_path": tmp_path / "m02" / f"m02_{gid}.npz", "m01_path": path, "z11": z11,
         "platform": "NOAA-20"}
        for gid, path in (("a", path_a), ("b", path_b))
    ]
    quality = _Quality()
    m02.run_second_pass(_Cfg(), granules, _Journal(), quality)
    with np.load(granules[0]["mask_path"]) as a, np.load(granules[1]["mask_path"]) as b:
        np.testing.assert_array_equal(a["bowtie_duplicate"], b["bowtie_duplicate"])
        assert a["bowtie_duplicate"].any()
    assert quality.data["m02_pass2"]["bowtie_zones_cached"] == 1


def test_bowtie_removes_duplicates_from_candidates_and_background(tmp_path):
    lat, lon, vza, _ = _bowtie_geometry()
    i4 = np.full(lat.shape, 290.0, dtype=np.float32)
    z11 = np.full(lat.shape, -1.0, dtype=np.float32)
    path = _write_m01(tmp_path, "bow", i4, lat=lat, lon=lon, vza=vza)
    _, _, mask_path = _run_pass1(tmp_path, path)
    m02.run_second_pass(
        _Cfg(),
        [{"mask_path": mask_path, "m01_path": path, "z11": z11, "platform": "NOAA-20"}],
        _Journal(),
        _Quality(),
    )
    with np.load(mask_path) as data:
        bowtie = data["bowtie_duplicate"]
        assert bowtie.any()
        assert np.array_equal(data["flags"] & m02.BOWTIE_DUPLICATE != 0, bowtie)
        assert not (data["suitability"] & bowtie).any()
        assert not (data["background"] & bowtie).any()
