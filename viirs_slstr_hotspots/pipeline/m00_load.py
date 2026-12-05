"""M0: загрузка и чтение VIIRS L1B (HS-04)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon

from ..acquisition.config import load_m00_config
from ..acquisition.database import AcquisitionDatabase
from ..acquisition.downloader import download_granules
from ..acquisition.manifest import build_manifest
from ..acquisition.pairing import pair_img_mod_granules
from ..acquisition.reader import read_pair_to_npz
from ..acquisition.search import search_granules


def _write_error(outputs: dict[str, Path], quality: Any, result: dict[str, Any]) -> dict[str, Any]:
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    quality.set("m00", result)
    return {"ok": False, "result": result}


def run(
    cfg: Any,
    inputs: dict[str, Path],
    outputs: dict[str, Path],
    journal: Any,
    quality: Any,
) -> dict[str, Any]:
    """M0: поиск -> скачивание -> пары -> чтение satpy -> npz -> m00.json."""
    del journal

    polygon_data = inputs.get("polygon")
    if polygon_data is None or not polygon_data.is_file():
        return _write_error(outputs, quality, {"status": "error", "error_code": "INVALID_POLYGON"})

    try:
        request = json.loads(polygon_data.read_text(encoding="utf-8"))
        coords = request["polygon"]["coordinates"][0]
        polygon = Polygon([(float(lon), float(lat)) for lon, lat in coords])
        start_time = datetime.fromisoformat(request["start_time"].replace("Z", "+00:00"))
        end_time = datetime.fromisoformat(request["end_time"].replace("Z", "+00:00"))
        platforms = request.get("platforms", ["NOAA20"])
        resolutions = request.get("resolutions", ["IMG", "MOD"])
        records = search_granules(polygon, start_time, end_time, platforms, resolutions)
    except Exception as exc:
        return _write_error(outputs, quality, {
            "status": "error", "error_code": "SEARCH_FAILED", "message": str(exc),
        })

    if not records:
        return _write_error(outputs, quality, {
            "status": "error", "error_code": "NO_GRANULES_FOUND", "granules": [],
        })

    m00_cfg = load_m00_config()
    output_path = next(iter(outputs.values()))
    base_dir = output_path.parent
    data_root_attr = getattr(cfg.deployment, "data_root", None)
    data_root = (
        Path(data_root_attr) if data_root_attr else base_dir / "m00_l1b"
    )
    npz_dir = base_dir / "m00_npz"
    db_path = base_dir / "m00_acquisition.sqlite"
    manifest_path = base_dir / "m00_manifest.jsonl"

    try:
        downloads = download_granules(
            records,
            data_root,
            retries=m00_cfg.viirs.download.retries,
            timeout_seconds=m00_cfg.viirs.download.timeout_seconds,
        )
    except Exception as exc:
        return _write_error(outputs, quality, {
            "status": "error", "error_code": "DOWNLOAD_FAILED", "message": str(exc),
        })

    try:
        build_manifest(downloads, manifest_path)
    except Exception as exc:
        return _write_error(outputs, quality, {
            "status": "error", "error_code": "MANIFEST_FAILED", "message": str(exc),
        })

    pairs = pair_img_mod_granules(records)
    downloads_by_cmr = {d.granule.cmr_granule_id: d for d in downloads}

    # SQLite: регистрируем всё, что нашли и скачали
    db = AcquisitionDatabase(db_path)
    try:
        for d in downloads:
            db.register_download(d)
        for pair in pairs:
            db.register_pair(pair)
    finally:
        db.close()

    minx, miny, maxx, maxy = polygon.bounds
    pad = 0.1  # ~11 км запаса
    bbox = (minx - pad, miny - pad, maxx + pad, maxy + pad)

    granules_out: list[dict[str, Any]] = []
    for pair in pairs:
        img = downloads_by_cmr.get(pair.img_granule_id)
        mod = downloads_by_cmr.get(pair.mod_granule_id) if pair.mod_granule_id else None
        img_geo = downloads_by_cmr.get(pair.img_geo_granule_id) if pair.img_geo_granule_id else None
        mod_geo = downloads_by_cmr.get(pair.mod_geo_granule_id) if pair.mod_geo_granule_id else None

        if img and img.granule.filename:
            granule_id = img.granule.filename.replace(".nc", "")
        else:
            granule_id = pair.img_granule_id

        base_entry = {
            "granule_id": granule_id,
            "platform": img.granule.platform if img else None,
            "img_cmr_id": pair.img_granule_id,
            "mod_cmr_id": pair.mod_granule_id,
            "pair_status": pair.pair_status,
        }

        if pair.m_missing or img is None or mod is None or img_geo is None or mod_geo is None:
            granules_out.append({**base_entry, "data_path": None, "m_missing": True,
                                 "error_code": "M_OR_GEO_MISSING"})
            continue

        npz_path = npz_dir / f"{base_entry['granule_id']}.npz"
        try:
            read_pair_to_npz(
                i_paths=[img.local_path, img_geo.local_path],
                m_paths=[mod.local_path, mod_geo.local_path],
                bbox=bbox,
                out_path=npz_path,
            )
        except Exception as exc:
            granules_out.append({**base_entry, "data_path": None, "m_missing": False,
                                 "error_code": "READ_FAILED", "message": str(exc)})
            continue

        granules_out.append({**base_entry, "data_path": str(npz_path),
                             "m_missing": False, "error_code": None})

    ok = any(g["data_path"] for g in granules_out)
    result = {
        "status": "success" if ok else "error",
        "error_code": None if ok else "NO_GRANULES_READ",
        "aoi_bbox": list(bbox),
        "granules": granules_out,
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    quality.set("m00", result)
    return {"ok": ok, "result": result}
