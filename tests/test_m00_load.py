"""Тесты оркестрации M0 (search -> download -> pair -> read -> m00.json)."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from viirs_slstr_hotspots.pipeline import m00_load


def _polygon_file(tmp_path: Path) -> Path:
    path = tmp_path / "polygon.json"
    path.write_text(
        json.dumps({
            "polygon": {"type": "Polygon", "coordinates": [[
                [130.0, 42.0], [131.0, 42.0], [131.0, 43.0], [130.0, 43.0], [130.0, 42.0],
            ]]},
            "start_time": "2024-06-16T00:00:00Z",
            "end_time": "2024-06-17T00:00:00Z",
            "platforms": ["NOAA20"],
            "resolutions": ["IMG", "MOD"],
        }),
        encoding="utf-8",
    )
    return path


class _FakeCfg:
    class deployment:
        data_root = None


def _make_record(cmr_id, filename, platform="NOAA20", resolution="IMG",
                 product_type="L1B", short_name="VJ102IMG"):
    from viirs_slstr_hotspots.acquisition.models import GranuleRecord
    now = datetime(2024, 6, 16, tzinfo=UTC)
    return GranuleRecord(
        cmr_granule_id=cmr_id,
        platform=platform,
        resolution=resolution,
        product_type=product_type,
        product_short_name=short_name,
        acquisition_time=now,
        start_time=now,
        end_time=now,
        orbit_number="123",
        granule_id=cmr_id,
        filename=filename,
    )


def _make_download(tmp_path: Path, record):
    from viirs_slstr_hotspots.acquisition.models import DownloadRecord
    path = tmp_path / record.filename
    path.write_bytes(b"fake-nc")
    return DownloadRecord(
        granule=record, local_path=path,
        file_size=path.stat().st_size, checksum="0" * 64,
    )


def test_invalid_polygon_returns_error(tmp_path, monkeypatch):
    outputs = {"m00": tmp_path / "m00.json"}
    result = m00_load.run(
        _FakeCfg(), {"polygon": tmp_path / "missing.json"}, outputs,
        journal=None, quality=_FakeQuality(),
    )
    assert result["ok"] is False
    assert result["result"]["error_code"] == "INVALID_POLYGON"


def test_no_granules_returns_error(tmp_path, monkeypatch):
    monkeypatch.setattr(m00_load, "search_granules", lambda *a, **kw: [])
    outputs = {"m00": tmp_path / "m00.json"}
    result = m00_load.run(
        _FakeCfg(), {"polygon": _polygon_file(tmp_path)}, outputs,
        journal=None, quality=_FakeQuality(),
    )
    assert result["ok"] is False
    assert result["result"]["error_code"] == "NO_GRANULES_FOUND"


def test_download_failure_returns_error(tmp_path, monkeypatch):
    records = [_make_record("img1", "VJ102IMG.001.nc")]
    monkeypatch.setattr(m00_load, "search_granules", lambda *a, **kw: records)
    monkeypatch.setattr(m00_load, "load_m00_config", lambda: _fake_m00_config())
    monkeypatch.setattr(m00_load, "download_granules",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("net")))
    outputs = {"m00": tmp_path / "m00.json"}
    result = m00_load.run(_FakeCfg(), {"polygon": _polygon_file(tmp_path)}, outputs,
                          journal=None, quality=_FakeQuality())
    assert result["ok"] is False
    assert result["result"]["error_code"] == "DOWNLOAD_FAILED"


def test_missing_m_marks_granule(tmp_path, monkeypatch):
    img = _make_record("img1", "VJ102IMG.001.nc")
    img_geo = _make_record("img_geo1", "VJ103IMG.001.nc", product_type="GEO",
                           short_name="VJ103IMG")
    records = [img, img_geo]
    downloads = [_make_download(tmp_path, img), _make_download(tmp_path, img_geo)]
    monkeypatch.setattr(m00_load, "search_granules", lambda *a, **kw: records)
    monkeypatch.setattr(m00_load, "load_m00_config", lambda: _fake_m00_config())
    monkeypatch.setattr(m00_load, "download_granules", lambda *a, **kw: downloads)
    monkeypatch.setattr(m00_load, "build_manifest", lambda *a, **kw: {"manifest_path": ""})

    outputs = {"m00": tmp_path / "m00.json"}
    result = m00_load.run(_FakeCfg(), {"polygon": _polygon_file(tmp_path)}, outputs,
                          journal=None, quality=_FakeQuality())
    # Нет MOD - все гранулы m_missing, общий статус error
    meta = json.loads(outputs["m00"].read_text(encoding="utf-8"))
    assert result["ok"] is False
    assert all(g["data_path"] is None for g in meta["granules"])
    assert all(g["m_missing"] is True for g in meta["granules"])


def test_success_writes_data_path(tmp_path, monkeypatch):
    img = _make_record("img1", "VJ102IMG.001.nc")
    mod = _make_record("mod1", "VJ102MOD.001.nc", resolution="MOD",
                       short_name="VJ102MOD")
    img_geo = _make_record("img_geo1", "VJ103IMG.001.nc", product_type="GEO",
                           short_name="VJ103IMG")
    mod_geo = _make_record("mod_geo1", "VJ103MOD.001.nc", resolution="MOD",
                           product_type="GEO", short_name="VJ103MOD")
    records = [img, mod, img_geo, mod_geo]
    downloads = [_make_download(tmp_path, r) for r in records]
    monkeypatch.setattr(m00_load, "search_granules", lambda *a, **kw: records)
    monkeypatch.setattr(m00_load, "load_m00_config", lambda: _fake_m00_config())
    monkeypatch.setattr(m00_load, "download_granules", lambda *a, **kw: downloads)
    monkeypatch.setattr(m00_load, "build_manifest", lambda *a, **kw: {"manifest_path": ""})

    def fake_read(i_paths, m_paths, bbox, out_path, force=False):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-npz")
        return out_path
    monkeypatch.setattr(m00_load, "read_pair_to_npz", fake_read)

    outputs = {"m00": tmp_path / "m00.json"}
    result = m00_load.run(_FakeCfg(), {"polygon": _polygon_file(tmp_path)}, outputs,
                          journal=None, quality=_FakeQuality())
    meta = json.loads(outputs["m00"].read_text(encoding="utf-8"))
    assert result["ok"] is True
    assert meta["status"] == "success"
    assert len(meta["granules"]) == 1
    g = meta["granules"][0]
    assert g["data_path"] is not None
    assert g["m_missing"] is False
    assert g["pair_status"] == "paired"


class _FakeQuality:
    def __init__(self):
        self.data = {}
    def set(self, k, v):
        self.data[k] = v


def _fake_m00_config():
    class _C:
        class viirs:
            class download:
                retries = 3
                timeout_seconds = 30.0
    return _C()
