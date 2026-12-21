"""M3, этап 1: маски поверхности из готовых продуктов (HS-07).

Изменения:
- CLDMSK находится автоматически из l1b_cache (по платформе и времени);
- при отсутствии CLDMSK — warning в лог и пометка в отчёте (не тихие нули);
- выход обогащён маской `background_clear = background & ~cloud`;
- z11 считается по cloud-маске;
- _otsu_threshold возвращает середину между классами (стандартный Otsu);
- _is_bimodal: 3-точечное сглаживание + два значимых пика + глубокая впадина.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

try:
    import structlog
    logger = structlog.get_logger(__name__)
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)


_BIMODALITY_RATIO_DEFAULT = 0.5
_NDSI_MIN_THRESHOLD = 0.1

_PLATFORM_TOKENS = {
    "NOAA20": ("NOAA20", "NOAA-20", "J1", "VJ1"),
    "NOAA21": ("NOAA21", "NOAA-21", "J2", "VJ2"),
    "SNPP": ("SNPP", "NPP", "VNP"),
}


# ---------- Утилиты ----------
def _nested(cfg: Any, *names: str, default: Any = None) -> Any:
    cur = cfg
    for name in names:
        if cur is None:
            return default
        cur = cur.get(name) if isinstance(cur, dict) else getattr(cur, name, None)
        if cur is None:
            return default
    return cur


def _resolve_path(raw: str | Path | None, base_dir: Path) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    cand_base = base_dir / p
    if cand_base.exists():
        return cand_base
    cand_parent = base_dir.parent / p
    if cand_parent.exists():
        return cand_parent
    return cand_base


def _load_npz_dict(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as ds:
        return {k: np.asarray(ds[k]) for k in ds.files}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _log_warning(event: str, **kwargs: Any) -> None:
    try:
        logger.warning(event, **kwargs)
    except TypeError:
        logger.warning("%s %s", event, kwargs)


# ---------- Поиск CLDMSK ----------
def _find_cldmsk_for_granule(
    granule_id: str, platform: str, l1b_root: Path | None
) -> Path | None:
    if l1b_root is None or not l1b_root.exists():
        return None
    m = re.search(r"\.A(\d{4})(\d{3})\.(\d{4})\.", granule_id)
    if not m:
        return None
    year, doy, hhmm = m.groups()

    tokens = _PLATFORM_TOKENS.get(platform.upper(), (platform.upper(),))

    seen: set[Path] = set()
    for pattern in (
        f"*CLDMSK*.A{year}{doy}.{hhmm}*.nc",
        f"*CLDM*.A{year}{doy}.{hhmm}*.nc",
        f"*CLD*.A{year}{doy}.{hhmm}*.nc",
    ):
        for cand in l1b_root.rglob(pattern):
            if cand in seen:
                continue
            seen.add(cand)
            name_upper = cand.name.upper()
            if "CLDM" not in name_upper:
                continue
            if any(tok in name_upper for tok in tokens):
                return cand
    return None


# ---------- Морфология ----------
def _dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if radius < 1 or mask.size == 0:
        return mask.copy()
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            ys_src = slice(max(0, -dy), h + min(0, -dy))
            xs_src = slice(max(0, -dx), w + min(0, -dx))
            shifted = np.zeros_like(mask)
            shifted[ys, xs] = mask[ys_src, xs_src]
            out |= shifted
    return out


def _erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if radius < 1 or mask.size == 0:
        return mask.copy()
    return ~_dilate(~mask, radius)


def _ring(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return _dilate(mask, radius) & ~_erode(mask, radius)


def _resample_750_to_375(mask_750: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    m = np.repeat(np.repeat(np.asarray(mask_750, dtype=bool), 2, axis=0), 2, axis=1)
    out = np.zeros(target_shape, dtype=bool)
    h = min(target_shape[0], m.shape[0])
    w = min(target_shape[1], m.shape[1])
    out[:h, :w] = m[:h, :w]
    return out


def _collocate_m_to_i(arr_m: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(arr_m, dtype=np.float32)
    m = np.repeat(np.repeat(arr, 2, axis=0), 2, axis=1)
    out = np.full(target_shape, np.nan, dtype=np.float32)
    h = min(target_shape[0], m.shape[0])
    w = min(target_shape[1], m.shape[1])
    out[:h, :w] = m[:h, :w]
    return out


# ---------- Otsu + бимодальность ----------
def _otsu_threshold(values: np.ndarray) -> float | None:
    """Классический Otsu: порог = 0.5*(mean_bg + mean_fg) в точке max variance."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return None
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin:
        return None
    counts, edges = np.histogram(v, bins=256, range=(vmin, vmax))
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = int(counts.sum())
    if total == 0:
        return None
    sum_all = float((counts * centers).sum())
    sum_bg = 0.0
    w_bg = 0
    max_var = -1.0
    best = float(centers[0])
    for i in range(len(counts)):
        w_bg += int(counts[i])
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += float(counts[i]) * float(centers[i])
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_all - sum_bg) / w_fg
        var = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var > max_var:
            max_var = var
            best = 0.5 * (mean_bg + mean_fg)
    return best


def _is_bimodal(values: np.ndarray, ratio_threshold: float = 0.5) -> bool:
    """Двугорбость: два значимых пика, разделённых глубокой впадиной.

    1. 3-точечное сглаживание гистограммы (подавляет шумовые микро-пики).
    2. Каждый пик ≥5% от total.
    3. Отношение высот пиков ≥ ratio_threshold.
    4. Впадина между ними ≤ (1 - ratio_threshold)·min_peak.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 16:
        return False
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin:
        return False
    counts, _ = np.histogram(v, bins=32, range=(vmin, vmax))
    total = int(counts.sum())
    if total == 0:
        return False

    n = len(counts)
    c = counts.astype(np.float64)
    if n >= 3:
        smoothed = c.copy()
        smoothed[1:-1] = (c[:-2] + c[1:-1] + c[2:]) / 3.0
    else:
        smoothed = c

    peaks: list[tuple[int, float]] = []
    for i in range(1, n - 1):
        if smoothed[i] > smoothed[i - 1] and smoothed[i] >= smoothed[i + 1]:
            peaks.append((i, float(smoothed[i])))
    if smoothed[0] > smoothed[1]:
        peaks.append((0, float(smoothed[0])))
    if smoothed[-1] > smoothed[-2]:
        peaks.append((n - 1, float(smoothed[-1])))

    if len(peaks) < 2:
        return False

    min_peak_count = max(3.0, 0.05 * total)
    valley_frac = 1.0 - ratio_threshold

    for i, (p1_idx, p1) in enumerate(peaks):
        for p2_idx, p2 in peaks[i + 1:]:
            if abs(p2_idx - p1_idx) < 5:
                continue
            if p1 < min_peak_count or p2 < min_peak_count:
                continue
            min_peak = min(p1, p2)
            max_peak = max(p1, p2)
            if min_peak / max_peak < ratio_threshold:
                continue
            lo, hi = min(p1_idx, p2_idx), max(p1_idx, p2_idx)
            valley = float(np.min(smoothed[lo:hi + 1]))
            if valley <= valley_frac * min_peak:
                return True
    return False


# ---------- Загрузка CLDMSK ----------
def _load_cldmsk(path: Path, target_shape: tuple[int, int]) -> tuple[np.ndarray, str]:
    try:
        import xarray as xr
    except ImportError:
        _log_warning("cldmsk_xarray_missing", path=str(path))
        return np.zeros(target_shape, dtype=bool), "no_xarray"

    try:
        with xr.open_dataset(path) as ds:
            var_found = None
            for var in ("Cloud_Mask", "cloud_mask", "CloudMask", "cloudmask", "CLOUD_MASK"):
                if var in ds:
                    var_found = var
                    break
            if var_found is None:
                _log_warning("cldmsk_no_cloud_mask", path=str(path),
                             available=list(ds.data_vars)[:20])
                return np.zeros(target_shape, dtype=bool), "no_var"
            cloud_byte = np.asarray(ds[var_found].values, dtype=np.uint8)
    except Exception as exc:
        _log_warning("cldmsk_open_failed", path=str(path), error=str(exc))
        return np.zeros(target_shape, dtype=bool), "open_error"

    bits = (cloud_byte >> 1) & 0b11
    cloud_750 = bits >= 2
    return _resample_750_to_375(cloud_750, target_shape), "ok"


# ---------- NDSI, снег, лес, z11 ----------
def _compute_ndsi(i02_refl, m10_refl, target_shape):
    i02 = np.asarray(i02_refl, dtype=np.float32)
    m10_i = _collocate_m_to_i(m10_refl, target_shape)
    i02_aligned = np.full(target_shape, np.nan, dtype=np.float32)
    h = min(target_shape[0], i02.shape[0])
    w = min(target_shape[1], i02.shape[1])
    i02_aligned[:h, :w] = i02[:h, :w]
    denom = i02_aligned + m10_i
    with np.errstate(invalid="ignore", divide="ignore"):
        ndsi = np.where(np.isfinite(denom) & (denom > 0.0),
                        (i02_aligned - m10_i) / denom, np.nan)
    return ndsi.astype(np.float32)


def _compute_snow(ndsi, bimodality_ratio):
    bimodal = _is_bimodal(ndsi, bimodality_ratio)
    if not bimodal:
        return np.zeros_like(ndsi, dtype=bool), {"bimodal": False}
    thr = _otsu_threshold(ndsi)
    if thr is None or thr < _NDSI_MIN_THRESHOLD:
        return np.zeros_like(ndsi, dtype=bool), {"bimodal": True, "otsu": thr}
    return np.isfinite(ndsi) & (ndsi > thr), {"bimodal": True, "otsu": float(thr)}


def _load_forest(forest_path, lat_i, lon_i):
    if forest_path is None or not forest_path.is_file():
        return None
    try:
        import rasterio
        with rasterio.open(str(forest_path)) as src:
            data = src.read(1)
            rows, cols = rasterio.transform.rowcol(
                src.transform, lon_i.ravel(), lat_i.ravel()
            )
            rows_arr = np.asarray(rows).reshape(lat_i.shape)
            cols_arr = np.asarray(cols).reshape(lat_i.shape)
            valid = (np.isfinite(rows_arr) & np.isfinite(cols_arr)
                     & (rows_arr >= 0) & (rows_arr < data.shape[0])
                     & (cols_arr >= 0) & (cols_arr < data.shape[1]))
            forest = np.zeros(lat_i.shape, dtype=bool)
            if valid.any():
                r_idx = rows_arr[valid].astype(np.intp)
                c_idx = cols_arr[valid].astype(np.intp)
                vals = data[r_idx, c_idx]
                forest[valid] = np.isfinite(vals) & (vals > 0)
            return forest
    except Exception as exc:
        _log_warning("forest_load_failed", path=str(forest_path), error=str(exc))
        return None


def _compute_z11(m1_data, clear_mask, target_shape):
    for key in ("z11", "z11_i"):
        arr = m1_data.get(key)
        if arr is not None and arr.ndim == 2 and arr.shape == target_shape:
            return np.asarray(arr, dtype=np.float32), False

    t11 = None
    for key in ("I05_bt", "M15_bt_on_I", "M15_bt"):
        arr = m1_data.get(key)
        if arr is not None and arr.ndim == 2:
            t11 = arr if arr.shape == target_shape else _collocate_m_to_i(arr, target_shape)
            break
    if t11 is None:
        return np.full(target_shape, np.nan, dtype=np.float32), True

    t11_f = np.asarray(t11, dtype=np.float32)
    if clear_mask is not None and clear_mask.shape == target_shape:
        sample = t11_f[clear_mask & np.isfinite(t11_f)]
    else:
        sample = t11_f[np.isfinite(t11_f)]
    if sample.size < 16:
        return np.full(target_shape, np.nan, dtype=np.float32), True

    med = float(np.median(sample))
    mad = float(1.4826 * np.median(np.abs(sample - med)))
    scale = mad if math.isfinite(mad) and mad > 1e-3 else max(float(np.std(sample)), 1e-3)
    z11 = np.where(np.isfinite(t11_f), (t11_f - med) / scale, np.nan).astype(np.float32)
    return z11, True


# ---------- Обработка гранулы ----------
def _process_granule(
    granule_m2: dict[str, Any],
    base_dir: Path,
    forest_path: Path | None,
    bimodality_ratio: float,
    l1b_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gid = str(granule_m2.get("granule_id") or granule_m2.get("id") or "?")
    platform = str(granule_m2.get("platform") or "NOAA20")
    view = str(granule_m2.get("view") or "I").upper()

    m01_path = _resolve_path(granule_m2.get("m01_path"), base_dir)
    mask_path = _resolve_path(granule_m2.get("output_path") or granule_m2.get("mask_path"), base_dir)
    if m01_path is None or not m01_path.is_file():
        raise FileNotFoundError(f"{gid}: нет m01_path ({m01_path})")
    if mask_path is None or not mask_path.is_file():
        raise FileNotFoundError(f"{gid}: нет mask_path ({mask_path})")

    m1_data = _load_npz_dict(m01_path)
    m2_data = _load_npz_dict(mask_path)

    lat_i = m1_data.get("lat_i")
    lon_i = m1_data.get("lon_i")
    if lat_i is None or lon_i is None:
        raise ValueError(f"{gid}: M1 .npz не содержит lat_i/lon_i")
    shape = (int(lat_i.shape[0]), int(lat_i.shape[1]))

    # --- CLDMSK ---
    cldmsk_path = _resolve_path(granule_m2.get("cldmsk_path"), base_dir)
    cloud_source = "granule_record"
    if cldmsk_path is None or not cldmsk_path.is_file():
        cldmsk_path = _find_cldmsk_for_granule(gid, platform, l1b_root)
        cloud_source = "auto_discovery" if cldmsk_path else "missing"

    if cldmsk_path is not None and cldmsk_path.is_file():
        cloud, cld_status = _load_cldmsk(cldmsk_path, shape)
        cloud_source = f"{cloud_source}:{cld_status}"
    else:
        cloud = np.zeros(shape, dtype=bool)
        _log_warning("cldmsk_not_found", granule_id=gid, platform=platform,
                     l1b_root=str(l1b_root))

    cloud_edge = _ring(cloud, radius=1)

    # --- background_clear ---
    bg_m2 = m2_data.get("background")
    if bg_m2 is None or bg_m2.shape != shape:
        bg_m2 = np.ones(shape, dtype=bool)
    background_clear = (bg_m2 & ~cloud).astype(bool)

    # --- Вода ---
    lw = m1_data.get("land_water_i")
    if lw is None:
        lw = m2_data.get("land_water_i")
    if lw is not None and lw.ndim == 2:
        lw_i = lw if lw.shape == shape else _collocate_m_to_i(lw, shape)
        water = np.isfinite(lw_i) & (lw_i == 0)
        water_adjacent = _ring(water, radius=1) & ~water
    else:
        water = np.zeros(shape, dtype=bool)
        water_adjacent = np.zeros(shape, dtype=bool)

    # --- Снег ---
    snow = np.zeros(shape, dtype=bool)
    snow_meta: dict[str, Any] = {"bimodal": False, "ndsi_computed": False}
    if "I02_refl" in m1_data and "M10_refl" in m1_data:
        ndsi = _compute_ndsi(m1_data["I02_refl"], m1_data["M10_refl"], shape)
        snow, snow_meta = _compute_snow(ndsi, bimodality_ratio)
        snow_meta["ndsi_computed"] = True

    # --- Лес ---
    forest = _load_forest(forest_path,
                          np.asarray(lat_i, dtype=np.float64),
                          np.asarray(lon_i, dtype=np.float64))
    forest_unknown = forest is None
    forest_arr = np.zeros(shape, dtype=bool) if forest_unknown else forest

    # --- z11 на чистом фоне ---
    z11, z11_is_proxy = _compute_z11(m1_data, background_clear, shape)

    masks = {
        "cloud": cloud.astype(bool),
        "cloud_edge": cloud_edge.astype(bool),
        "water": water.astype(bool),
        "water_adjacent": water_adjacent.astype(bool),
        "snow": snow.astype(bool),
        "forest": forest_arr.astype(bool),
        "forest_unknown": np.asarray(bool(forest_unknown)),
        "z11": z11.astype(np.float32),
        "background_clear": background_clear,
    }

    counters = {
        "granule_id": gid,
        "platform": platform,
        "view": view,
        "m01_path": str(m01_path),
        "mask_path": str(mask_path),
        "shape": list(shape),
        "cloud": int(cloud.sum()),
        "cloud_edge": int(cloud_edge.sum()),
        "cloud_source": cloud_source,
        "cldmsk_path": str(cldmsk_path) if cldmsk_path else None,
        "background_clear": int(background_clear.sum()),
        "water": int(water.sum()),
        "water_adjacent": int(water_adjacent.sum()),
        "snow": int(snow.sum()),
        "forest": int(forest_arr.sum()),
        "forest_unknown": bool(forest_unknown),
        "z11_is_proxy": bool(z11_is_proxy),
        "snow_meta": snow_meta,
    }
    return masks, counters


def run(cfg, inputs, outputs, journal, quality):
    del journal
    output_path = next(iter(outputs.values()))
    run_dir = output_path.parent
    run_dir.mkdir(parents=True, exist_ok=True)

    m02_path = inputs.get("m02")
    if m02_path is None or not Path(m02_path).is_file():
        raise ValueError("M3: отсутствует вход m02.json")
    m02_meta = json.loads(Path(m02_path).read_text(encoding="utf-8"))
    granules_m2 = m02_meta.get("granules", [])
    if not granules_m2:
        raise ValueError("M3: m02.json не содержит гранул")

    forest_raw = _nested(cfg, "deployment", "forest_mask_file", default=None)
    forest_path = _resolve_path(forest_raw, run_dir)
    bimodality_ratio = float(
        _nested(cfg, "algorithm", "surface", "bimodality_ratio", default=None)
        or _nested(cfg, "algorithm", "ndsi_bimodal_ratio", default=_BIMODALITY_RATIO_DEFAULT)
    )

    data_root = _nested(cfg, "deployment", "data_root", default=None)
    l1b_root = Path(data_root) if data_root else None
    if l1b_root is not None and not l1b_root.exists():
        l1b_root = None

    granules_dir = run_dir / "m03_granules"
    granules_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for g2 in granules_m2:
        if g2.get("error_code"):
            continue
        masks, counters = _process_granule(
            g2, run_dir, forest_path, bimodality_ratio, l1b_root=l1b_root,
        )
        out_npz = granules_dir / f"m03_{counters['granule_id']}.npz"
        np.savez_compressed(out_npz, **masks)
        counters["output_path"] = str(out_npz)
        records.append(counters)

    if not records:
        raise ValueError("M3: ни одна гранула не обработана")

    cloud_sources = [r["cloud_source"] for r in records]
    n_cloud_ok = sum(1 for s in cloud_sources if "ok" in s)
    n_cloud_missing = sum(1 for s in cloud_sources if s == "missing")

    meta = {
        "status": "ok",
        "granules_processed": len(records),
        "granules": records,
        "safety_rule_pending_hs11": True,
        "cloud_summary": {
            "total": len(records),
            "ok": n_cloud_ok,
            "missing": n_cloud_missing,
        },
    }
    safe_meta = _sanitize_json(meta)
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(safe_meta, ensure_ascii=False, indent=2, allow_nan=False),
                        encoding="utf-8")

    agg = {k: sum(int(g[k]) for g in records)
           for k in ("cloud", "cloud_edge", "water", "water_adjacent", "snow",
                     "forest", "background_clear")}
    quality.set("m03", _sanitize_json({
        "ok": True,
        "granules": len(records),
        "counters": agg,
        "cloud_ok": n_cloud_ok,
        "cloud_missing": n_cloud_missing,
        "any_z11_proxy": any(g["z11_is_proxy"] for g in records),
        "safety_rule_pending_hs11": True,
    }))
    return {"ok": True, "result": safe_meta}