"""M3, этап 1: маски поверхности из готовых продуктов (HS-07).

Маски: cloud (CLDMSK), cloud_edge, water (land_water_mask из VJ103),
water_adjacent, snow (NDSI + Otsu + бимодальность), forest (внешний слой).

Правило безопасности (значимый в СИК пиксель не удаляется как облако)
отложено до HS-11; в отчёте ставим safety_rule_pending_hs11=True.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


_BIMODALITY_RATIO_DEFAULT = 0.5
_NDSI_MIN_THRESHOLD = 0.1


# ---------- Базовые операции ----------

def _dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius < 1:
        return mask.copy()
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.zeros_like(mask)
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            ys_src = slice(max(0, -dy), h + min(0, -dy))
            xs_src = slice(max(0, -dx), w + min(0, -dx))
            shifted[ys, xs] = mask[ys_src, xs_src]
            out |= shifted
    return out


def _erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius < 1:
        return mask.copy()
    return ~_dilate(~mask, radius)


def _ring(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Кольцо = dilation - erosion."""
    return _dilate(mask, radius) & ~_erode(mask, radius)


def _resample_750_to_375(mask_750: np.ndarray, target_shape) -> np.ndarray:
    m = np.repeat(np.repeat(mask_750, 2, axis=0), 2, axis=1)
    return m[: target_shape[0], : target_shape[1]]


def _collocate_m_to_i(arr_m: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(arr_m, 2, axis=0), 2, axis=1)


# ---------- Otsu + бимодальность ----------

def _otsu_threshold(values: np.ndarray) -> float | None:
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return None
    counts, edges = np.histogram(v, bins=256)
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = counts.sum()
    if total == 0:
        return None
    sum_all = float((counts * centers).sum())
    sum_bg = 0.0
    w_bg = 0
    max_var = 0.0
    best = float(centers[0])
    for i in range(len(counts)):
        w_bg += int(counts[i])
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += counts[i] * centers[i]
        mean_bg = sum_bg / w_bg
        mean_fg = (sum_all - sum_bg) / w_fg
        var = w_bg * w_fg * (mean_bg - mean_fg) ** 2
        if var > max_var:
            max_var = var
            best = float(centers[i])
    return best


def _is_bimodal(values: np.ndarray, ratio_threshold: float = 0.5) -> bool:
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    if v.size < 16:
        return False
    counts, _ = np.histogram(v, bins=32)
    if counts.sum() == 0:
        return False
    sorted_idx = np.argsort(counts)[::-1]
    peak1 = int(sorted_idx[0])
    peak2 = None
    for idx in sorted_idx[1:]:
        if abs(int(idx) - peak1) >= 5:
            peak2 = int(idx)
            break
    if peak2 is None:
        return False
    h1 = float(counts[peak1])
    h2 = float(counts[peak2])
    return min(h1, h2) / max(h1, h2) >= ratio_threshold


# ---------- Маски ----------

def _load_cldmsk(path: Path, target_shape) -> np.ndarray:
    """CLDMSK -> битовая маска облаков на I-пикселях (375 м)."""
    import xarray as xr
    with xr.open_dataset(path) as ds:
        if "Cloud_Mask" not in ds:
            logger.warning("cldmsk_no_cloud_mask", path=str(path))
            return np.zeros(target_shape, dtype=bool)
        cloud_byte = ds["Cloud_Mask"].values.astype(np.uint8)
    # Биты 1-2: 00 conf clear, 01 prob clear, 10 prob cloudy, 11 conf cloudy
    bits = (cloud_byte >> 1) & 0b11
    cloud_750 = bits >= 2
    return _resample_750_to_375(cloud_750, target_shape)


def _compute_ndsi(I02_refl: np.ndarray, M10_refl: np.ndarray) -> np.ndarray:
    """NDSI = (I02 - M10) / (I02 + M10) на I-сетке."""
    M10_i = _collocate_m_to_i(M10_refl)
    M10_i = M10_i[: I02_refl.shape[0], : I02_refl.shape[1]]
    denom = I02_refl + M10_i
    with np.errstate(invalid="ignore", divide="ignore"):
        ndsi = (I02_refl - M10_i) / np.where(denom > 0, denom, np.nan)
    return ndsi.astype(np.float32)


def _compute_snow(ndsi: np.ndarray, bimodality_ratio: float) -> tuple[np.ndarray, dict]:
    bimodal = _is_bimodal(ndsi, bimodality_ratio)
    if not bimodal:
        return np.zeros_like(ndsi, dtype=bool), {"bimodal": False}
    thr = _otsu_threshold(ndsi)
    if thr is None or thr < _NDSI_MIN_THRESHOLD:
        return np.zeros_like(ndsi, dtype=bool), {"bimodal": True, "otsu": thr}
    return ndsi > thr, {"bimodal": True, "otsu": float(thr)}


def _load_forest(forest_path, lat_i, lon_i) -> np.ndarray | None:
    if not forest_path or not Path(forest_path).is_file():
        return None
    try:
        import rasterio
        with rasterio.open(str(forest_path)) as src:
            data = src.read(1)
            rows, cols = rasterio.transform.rowcol(
                src.transform, lon_i.ravel(), lat_i.ravel()
            )
            rows = np.asarray(rows).reshape(lat_i.shape)
            cols = np.asarray(cols).reshape(lat_i.shape)
            valid = (
                (rows >= 0) & (rows < data.shape[0])
                & (cols >= 0) & (cols < data.shape[1])
            )
            forest = np.zeros(lat_i.shape, dtype=bool)
            forest[valid] = data[rows[valid], cols[valid]] > 0
            return forest
    except Exception as exc:
        logger.warning("forest_load_failed", path=str(forest_path), error=str(exc))
        return None


# ---------- Обработка гранулы ----------

def _process_granule(granule, m0_npz, forest_path, cfg):
    gid = granule.get("granule_id", "?")
    platform = granule.get("platform", "NOAA20")

    data = np.load(m0_npz, allow_pickle=False)
    shape = tuple(data["lat_i"].shape)

    # Облака
    cldmsk_path = granule.get("cldmsk_path")
    if cldmsk_path:
        p = Path(cldmsk_path)
        if not p.is_absolute():
            p = m0_npz.parent / p
        cloud = _load_cldmsk(p, shape) if p.is_file() else np.zeros(shape, dtype=bool)
    else:
        cloud = np.zeros(shape, dtype=bool)
    cloud_edge = _ring(cloud, radius=1)

    # Вода
    if "land_water_i" in data.files:
        lw = data["land_water_i"]
        water = (lw == 0)
        water_adjacent = _ring(water, radius=1) & ~water
    else:
        water = np.zeros(shape, dtype=bool)
        water_adjacent = np.zeros(shape, dtype=bool)

    # Снег
    snow = np.zeros(shape, dtype=bool)
    snow_meta = {"bimodal": False}
    if "I02_refl" in data.files and "M10_refl" in data.files:
        ndsi = _compute_ndsi(data["I02_refl"], data["M10_refl"])
        snow, snow_meta = _compute_snow(
            ndsi, cfg.get("bimodality_ratio", _BIMODALITY_RATIO_DEFAULT)
        )

    # Лес
    forest = _load_forest(forest_path, data["lat_i"], data["lon_i"])
    forest_unknown = forest is None
    forest_arr = np.zeros(shape, dtype=bool) if forest_unknown else forest

    counters = {
        "granule_id": gid,
        "platform": platform,
        "shape": list(shape),
        "cloud": int(cloud.sum()),
        "cloud_edge": int(cloud_edge.sum()),
        "water": int(water.sum()),
        "water_adjacent": int(water_adjacent.sum()),
        "snow": int(snow.sum()),
        "forest": int(forest_arr.sum()),
        "forest_unknown": bool(forest_unknown),
        "snow_meta": snow_meta,
    }

    return {
        "cloud": cloud,
        "cloud_edge": cloud_edge,
        "water": water,
        "water_adjacent": water_adjacent,
        "snow": snow,
        "forest": forest_arr,
        "forest_unknown": forest_unknown,
    }, counters


def run(cfg, inputs, outputs, journal, quality):
    """M3: маски поверхности (облака, вода, снег, лес)."""
    del journal  # НФТ-04: счётчики идут в quality_report, не в PixelJournal

    # Ищем m00.json: приоритет m02 (если M2 заполнил), иначе fallback на m00
    run_dir = next(iter(outputs.values())).parent
    candidates = [inputs.get("m02"), run_dir / "m00.json"]
    m00_path = None
    for cand in candidates:
        if cand and Path(cand).is_file():
            m00_path = Path(cand)
            break
    if m00_path is None:
        raise ValueError("M3: m00.json не найден ни в m02, ни рядом")

    m00_data = json.loads(m00_path.read_text(encoding="utf-8"))
    if m00_data.get("status") != "success":
        raise ValueError(f"M0 не вернул успех: {m00_data.get('status')}")

    granules_dir = run_dir / "m03_granules"
    granules_dir.mkdir(parents=True, exist_ok=True)

    forest_path = None
    surface_cfg: dict[str, Any] = {}
    if cfg is not None:
        forest_path = getattr(getattr(cfg, "deployment", None), "forest_mask_file", None)
        surface_cfg = getattr(getattr(cfg, "algorithm", None), "surface", {}) or {}

    granule_records = []
    for g in m00_data.get("granules", []):
        if not g.get("data_path"):
            continue
        m0_npz = Path(g["data_path"])
        if not m0_npz.is_absolute():
            m0_npz = run_dir / m0_npz
        if not m0_npz.is_file():
            logger.warning("m0_npz_missing", path=str(m0_npz))
            continue

        masks, counters = _process_granule(g, m0_npz, forest_path, surface_cfg)

        out_npz = granules_dir / f"m03_{counters['granule_id']}.npz"
        np.savez_compressed(
            out_npz,
            cloud=masks["cloud"],
            cloud_edge=masks["cloud_edge"],
            water=masks["water"],
            water_adjacent=masks["water_adjacent"],
            snow=masks["snow"],
            forest=masks["forest"],
            forest_unknown=masks["forest_unknown"],
        )
        counters["output_path"] = str(out_npz)
        granule_records.append(counters)

    if not granule_records:
        raise ValueError("M3: ни одна гранула не обработана (нет data_path)")

    meta = {
        "status": "ok",
        "granules_processed": len(granule_records),
        "granules": granule_records,
        "safety_rule_pending_hs11": True,
    }
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    aggregate = {
        k: sum(g[k] for g in granule_records)
        for k in ("cloud", "cloud_edge", "water", "water_adjacent", "snow", "forest")
    }
    quality.set("m03", {
        "ok": True,
        "granules": len(granule_records),
        "counters": aggregate,
        "safety_rule_pending_hs11": True,
    })
    return {"ok": True, "result": meta}
