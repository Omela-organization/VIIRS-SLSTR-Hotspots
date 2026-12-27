"""M2: маски качества VIIRS (HS-06, раздел 5.3).

Первый проход (до M3): заполнители и брак, folded, saturated.
Второй проход (нужен z11 из M3): mixed_saturation, затем маска дублей bow-tie.

NEW: detect_fill расширен — ловит fill-коды VIIRS L1B (0, -999, 999.9,
физически невозможные T < -100 или T > 500).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from viirs_slstr_hotspots import constants as C

SATURATED = 1 << 0
FOLDED = 1 << 1
MIXED_SATURATION = 1 << 2
BOWTIE_DUPLICATE = 1 << 15

_FOLDED_QUALITY_KEYS = ("I04_out_of_range", "I04_radiation_out_of_range", "I04_folded")


def _nested(cfg: Any, *names: str, default: Any = None) -> Any:
    value = cfg
    for name in names:
        if isinstance(value, dict):
            value = value.get(name)
        else:
            value = getattr(value, name, None)
        if value is None:
            return default
    return value


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _resolve_path(raw: str | Path | None, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    cand = base_dir / p
    if cand.exists():
        return cand
    cand_parent = base_dir.parent / p
    if cand_parent.exists():
        return cand_parent
    return cand


def _read_m01_meta(inputs: dict[str, Path]) -> dict[str, Any]:
    path = inputs.get("m01")
    if path is None:
        return {}
    if getattr(path, "suffix", "").lower() == ".npz" and path.is_file():
        return {
            "status": "ok",
            "granules": [{
                "granule_id": path.stem,
                "platform": "UNKNOWN",
                "output_path": str(path),
                "view": "I",
            }],
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _record(journal: Any, step: str, entered: int, exited: int, reason: str) -> None:
    if journal is not None:
        journal.record(step, entered=entered, exited=exited, reason=reason)


def _apply_step(journal: Any, step: str, chain: np.ndarray, flagged: np.ndarray,
                bit: int, flags: np.ndarray, reason: str) -> np.ndarray:
    hit = flagged & chain
    flags[hit] |= bit
    _record(journal, step, int(np.count_nonzero(chain)), int(np.count_nonzero(hit)), reason)
    return chain & ~hit


def detect_fill(values: np.ndarray) -> np.ndarray:
    """Fill-детектор: NaN/Inf + типовые fill-коды VIIRS L1B.

    Ловит:
    - NaN / Inf
    - точный 0 (fill для BT каналов)
    - -999, -999.9, 999.9 (стандартные fill-коды)
    - физически невозможные значения: T < -100 K или T > 500 K
      (реальные BT в [150, 400] K, всё за пределами — fill или порча)
    """
    arr = np.asarray(values, dtype=np.float64)
    out = ~np.isfinite(arr)
    out |= np.isclose(arr, 0.0, atol=1e-6)
    out |= np.isclose(arr, -999.0, atol=1e-3)
    out |= np.isclose(arr, -999.9, atol=1e-3)
    out |= np.isclose(arr, 999.9, atol=1e-3)
    out |= arr < -100.0
    out |= arr > 500.0
    return out


def detect_bad_quality(data: dict[str, np.ndarray], band: str,
                       shape: tuple[int, ...] | None = None) -> np.ndarray:
    prefixes = (
        f"{band}_quality", f"{band}_bad", f"{band}_flags",
        f"{band.lower()}_quality", f"{band.lower()}_bad", f"{band.lower()}_flags",
    )
    result: np.ndarray | None = None
    for key in prefixes:
        if key in data:
            arr = np.asarray(data[key], dtype=bool)
            result = arr.copy() if result is None else result | arr
    if result is None:
        return np.zeros(shape if shape is not None else (0,), dtype=bool)
    return result


def detect_folded(i4: np.ndarray, threshold_k: float,
                  quality: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(i4, dtype=np.float32)
    result = np.isfinite(arr) & (arr <= float(threshold_k))
    if quality is not None:
        result |= np.asarray(quality, dtype=bool)
    return result


def detect_saturated(i4: np.ndarray, threshold_k: float,
                     quality: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(i4, dtype=np.float32)
    result = np.isfinite(arr) & (arr >= float(threshold_k))
    if quality is not None:
        result |= np.asarray(quality, dtype=bool)
    return result


def detect_mixed_saturation(t4: np.ndarray, t11: np.ndarray, z11: np.ndarray,
                            z11_threshold: float = 0.0) -> np.ndarray:
    t4_arr = np.asarray(t4, dtype=np.float32)
    t11_arr = np.asarray(t11, dtype=np.float32)
    z = np.asarray(z11, dtype=np.float32)
    return (np.isfinite(t4_arr) & np.isfinite(t11_arr) & np.isfinite(z)
            & (z > float(z11_threshold)) & (t4_arr < t11_arr))


def zone_for_latitude(lat: np.ndarray) -> str:
    median = float(np.nanmedian(np.asarray(lat, dtype=np.float64)))
    if median < C.VIIRS_AGGREGATION_BOUNDARY_1:
        return "south"
    if median >= C.VIIRS_AGGREGATION_BOUNDARY_2:
        return "north"
    return "middle"


def build_bowtie_duplicate_mask(
    lat: np.ndarray,
    lon: np.ndarray,
    vza: np.ndarray,
    scan_rows: int = C.VIIRS_I_ROWS_PER_SCAN,
) -> np.ndarray:
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    vza_arr = np.asarray(vza, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape or lat_arr.shape != vza_arr.shape:
        raise ValueError("lat/lon/vza должны совпадать по форме")
    if lat_arr.ndim != 2:
        raise ValueError("lat/lon должны быть двумерными массивами")
    if scan_rows <= 0:
        raise ValueError("scan_rows должен быть положительным")

    n_rows, n_cols = lat_arr.shape
    mask = np.zeros(lat_arr.shape, dtype=bool)
    n_scans = n_rows // scan_rows
    if n_scans < 2:
        return mask

    mean_lat = np.nanmean(lat_arr)
    delta = np.nanmean(lat_arr[scan_rows:2 * scan_rows] - lat_arr[:scan_rows])
    if not np.isfinite(mean_lat) or not np.isfinite(delta):
        return mask

    direction = 1.0 if delta >= 0 else -1.0
    x_scale = np.cos(np.deg2rad(mean_lat))
    x_all = lon_arr * x_scale

    for k in range(n_scans - 1):
        cur = slice(k * scan_rows, (k + 1) * scan_rows)
        nxt = slice((k + 1) * scan_rows, (k + 2) * scan_rows)
        cur_track = direction * lat_arr[cur]
        nxt_start = np.min(direction * lat_arr[nxt], axis=0)
        overlapped = cur_track >= nxt_start[None, :]
        rows = overlapped.mean(axis=1) > C.BOWTIE_OVERLAP_FRACTION
        search = overlapped & rows[:, None]
        if not np.any(search):
            continue

        a_rows, a_cols = np.nonzero(search)
        a_pts = np.column_stack([x_all[cur][a_rows, a_cols], lat_arr[cur][a_rows, a_cols]])
        b_pts = np.column_stack([x_all[nxt].ravel(), lat_arr[nxt].ravel()])
        dist, b_flat = cKDTree(b_pts).query(a_pts, k=1)
        matched = dist <= C.BOWTIE_MATCH_RADIUS_DEG
        if not np.any(matched):
            continue

        a_rows, a_cols = a_rows[matched], a_cols[matched]
        b_rows, b_cols = np.unravel_index(b_flat[matched], (scan_rows, n_cols))
        a_vza = vza_arr[cur][a_rows, a_cols]
        b_vza = vza_arr[nxt][b_rows, b_cols]
        a_loses = a_vza > b_vza

        cur_block = mask[cur]
        cur_block[a_rows[a_loses], a_cols[a_loses]] = True
        nxt_block = mask[nxt]
        nxt_block[b_rows[~a_loses], b_cols[~a_loses]] = True

    return mask


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def run(cfg, inputs, outputs, journal, quality):
    """Первый проход M2: заполнители, брак, folded, saturated."""
    m01_meta = _read_m01_meta(inputs)
    granules = m01_meta.get("granules", [])
    if not granules:
        raise ValueError("M1 не передал ни одной гранулы")

    output_json = next(iter(outputs.values()))
    run_dir = output_json.parent
    m02_dir = run_dir / "m02_granules"
    m02_dir.mkdir(parents=True, exist_ok=True)

    folded_k = float(_nested(cfg, "m02", "folded_i4_k", default=C.I4_FOLDED_K))
    saturated_k = float(_nested(cfg, "m02", "saturated_i4_k", default=C.I4_SATURATION_K))

    granule_records: list[dict[str, Any]] = []
    for granule in granules:
        gid = granule.get("granule_id") or granule.get("id")
        platform = str(granule.get("platform") or "UNKNOWN")
        view = str(granule.get("view") or "I").upper()
        output_path = _resolve_path(granule.get("output_path"), run_dir)
        if not gid:
            continue
        if output_path is None or not output_path.is_file():
            granule_records.append({
                "granule_id": gid,
                "platform": platform,
                "view": view,
                "error_code": "M01_NPZ_MISSING",
                "message": f"Не найден файл M1: {output_path}",
            })
            continue

        with np.load(output_path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files}

        i4 = arrays.get("I04_bt")
        if i4 is None:
            granule_records.append({
                "granule_id": gid,
                "platform": platform,
                "view": view,
                "error_code": "MISSING_I04_BT",
                "message": f"гранула {gid}: M1 не содержит I04_bt",
            })
            continue

        fill_mask = detect_fill(i4)
        _record(journal, "m02_fill", int(i4.size), int(np.count_nonzero(fill_mask)), "fill")
        candidates = ~fill_mask

        bad_mask = detect_bad_quality(arrays, "I04", shape=i4.shape) & candidates
        _record(journal, "m02_bad", int(np.count_nonzero(candidates)),
                int(np.count_nonzero(bad_mask)), "bad")
        candidates &= ~bad_mask

        flags = np.zeros(i4.shape, dtype=np.uint32)
        background = candidates.copy()

        folded_quality = next((arrays[k] for k in _FOLDED_QUALITY_KEYS if k in arrays), None)
        folded = detect_folded(i4, folded_k, folded_quality)
        background = _apply_step(journal, "m02_folded", background, folded,
                                 FOLDED, flags, "folded")

        saturated = detect_saturated(i4, saturated_k, arrays.get("I04_saturated"))
        background = _apply_step(journal, "m02_saturated", background, saturated,
                                 SATURATED, flags, "saturated")

        mask_path = m02_dir / f"m02_{gid}.npz"
        _save_npz(mask_path, {
            "suitability": candidates,
            "background": background,
            "flags": flags,
            "fill_mask": fill_mask,
            "bad_mask": bad_mask,
            "folded": folded,
            "saturated": saturated,
        })
        granule_records.append({
            "granule_id": gid,
            "platform": platform,
            "view": view,
            "output_path": str(mask_path),
            "m01_path": str(output_path),
            "n_pixels": int(i4.size),
            "n_fill": int(np.count_nonzero(fill_mask)),
            "n_bad": int(np.count_nonzero(bad_mask)),
            "n_folded": int(np.count_nonzero(folded)),
            "n_saturated": int(np.count_nonzero(saturated)),
            "n_candidates": int(np.count_nonzero(candidates)),
            "n_background": int(np.count_nonzero(background)),
        })

    n_ok = sum(1 for g in granule_records if not g.get("error_code"))
    if n_ok == 0:
        raise ValueError("M2: ни одна гранула не прошла первый проход")

    meta = _sanitize_json({
        "status": "ok",
        "pass": 1,
        "granules_processed": len(granules),
        "granules_succeeded": n_ok,
        "granules": granule_records,
    })
    for out in outputs.values():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    quality.set("m02", _sanitize_json({"ok": True, "pass": 1, "granules": n_ok}))
    return {"ok": True, "result": meta}


def apply_second_pass(
    mask_path: Path,
    m01_path: Path,
    z11: np.ndarray,
    journal: Any,
    *,
    platform: str,
    scan_rows: int,
    z11_threshold: float,
    bowtie_cache: dict[tuple[str, str, tuple[int, ...]], np.ndarray],
) -> None:
    with np.load(mask_path, allow_pickle=False) as data:
        masks = {key: np.asarray(data[key]) for key in data.files}
    with np.load(m01_path, allow_pickle=False) as data:
        t4 = np.asarray(data["I04_bt"])
        t11 = np.asarray(data["I05_bt"])
        lat = np.asarray(data["lat_i"])
        lon = np.asarray(data["lon_i"])
        vza = np.asarray(data["vza_i"])

    z11_arr = np.asarray(z11, dtype=np.float32)
    if z11_arr.shape != t4.shape:
        raise ValueError("z11 не совпадает по форме с I-сеткой")

    candidates = masks["suitability"].astype(bool)
    background = masks["background"].astype(bool)
    flags = masks["flags"].astype(np.uint32)

    mixed = detect_mixed_saturation(t4, t11, z11_arr, z11_threshold)
    background = _apply_step(journal, "m02_mixed_saturation", background, mixed,
                             MIXED_SATURATION, flags, "mixed_saturation")

    zone = zone_for_latitude(lat)
    key = (platform, zone, t4.shape)
    if key not in bowtie_cache:
        bowtie_cache[key] = build_bowtie_duplicate_mask(lat, lon, vza, scan_rows=scan_rows)
    bowtie = bowtie_cache[key]
    bowtie_hit = bowtie & candidates
    flags[bowtie_hit] |= BOWTIE_DUPLICATE
    _record(journal, "m02_bowtie_duplicate", int(np.count_nonzero(candidates)),
            int(np.count_nonzero(bowtie_hit)), "bowtie_duplicate")
    candidates &= ~bowtie
    background &= ~bowtie

    out = dict(masks)
    out.update({
        "suitability": candidates,
        "background": background,
        "flags": flags,
        "mixed_saturation": mixed,
        "bowtie_duplicate": bowtie,
    })
    _save_npz(mask_path, out)


def run_second_pass(cfg, granules: list[dict[str, Any]], journal, quality) -> dict[str, Any]:
    scan_rows = int(_nested(cfg, "m02", "bowtie_scan_rows",
                            default=C.VIIRS_I_ROWS_PER_SCAN))
    z11_threshold = float(_nested(cfg, "m02", "mixed_saturation_z11_threshold", default=0.0))
    bowtie_cache: dict[tuple[str, str, tuple[int, ...]], np.ndarray] = {}
    for granule in granules:
        apply_second_pass(
            Path(granule["mask_path"]),
            Path(granule["m01_path"]),
            granule["z11"],
            journal,
            platform=str(granule.get("platform") or "UNKNOWN"),
            scan_rows=scan_rows,
            z11_threshold=z11_threshold,
            bowtie_cache=bowtie_cache,
        )
    quality.set("m02_pass2", _sanitize_json({
        "ok": True,
        "pass": 2,
        "granules": len(granules),
        "bowtie_zones_cached": len(bowtie_cache),
    }))
    return {"ok": True, "granules": len(granules), "bowtie_zones_cached": len(bowtie_cache)}