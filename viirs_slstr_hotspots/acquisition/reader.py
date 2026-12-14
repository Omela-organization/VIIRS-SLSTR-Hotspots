"""Чтение L1B VIIRS через satpy с обрезкой по территории (HS-04).

Читает VJ102IMG / VJ103IMG / VJ102MOD / VJ103MOD (или VNP*) через satpy
viirs_l1b, обрезает по bbox, сохраняет .npz с полями для M1 и M3.

Поля .npz:
    I04_bt, I05_bt, M13_bt, M15_bt           - яркостные температуры (K)
    I04_radiance, ...                        - радиансы (если satpy отдаёт)
    I01_refl, I02_refl, I03_refl             - отражения I-каналов
    M10_refl, M11_refl                       - отражения M-каналов
    land_water_i                             - маска суша/вода (VJ103IMG)
    lat_i, lon_i, sza_i, vza_i, vaa_i, saa_i - геометрия I
    lat_m, lon_m, sza_m, vza_m, vaa_m, saa_m - геометрия M
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


# ---------- Наборы каналов ----------

_I_BT_BANDS = ("I04", "I05")
_I_REFL_BANDS = ("I01", "I02", "I03")
_M_BT_BANDS = ("M13", "M15")
_M_REFL_BANDS = ("M10", "M11")

# Дополнительные наборы (флаги, маски): (satpy-имя, имя в .npz)
_I_EXTRA = (("land_water_mask", "land_water_i"),)
_M_EXTRA: tuple[tuple[str, str], ...] = ()

# Углы: (satpy-имя, имя в .npz)
_I_ANGLES = (
    ("solar_zenith_angle", "sza_i"),
    ("satellite_zenith_angle", "vza_i"),
    ("satellite_azimuth_angle", "vaa_i"),
    ("solar_azimuth_angle", "saa_i"),
)
_M_ANGLES = (
    ("solar_zenith_angle", "sza_m"),
    ("satellite_zenith_angle", "vza_m"),
    ("satellite_azimuth_angle", "vaa_m"),
    ("solar_azimuth_angle", "saa_m"),
)


# ---------- Вспомогательные ----------

def _to_float32(values):
    arr = np.asarray(values)
    if hasattr(arr, "filled"):
        arr = arr.filled(np.nan)
    return arr.astype(np.float32, copy=False)


def _get_dataset(scn, name, calibration=None):
    """Достаёт DataArray, поддерживая разные версии satpy."""
    try:
        if calibration is not None:
            return scn[name, calibration]
        return scn[name]
    except (KeyError, TypeError):
        return scn[name]


def _extract_lat_lon(ref_da):
    """Достаёт 2D массивы lat/lon из SwathDefinition (area) или coords."""
    area = ref_da.attrs.get("area")
    if area is not None and hasattr(area, "get_lonlats"):
        lons, lats = area.get_lonlats()
        return _to_float32(lats), _to_float32(lons)
    if "latitude" in ref_da.coords and "longitude" in ref_da.coords:
        return (
            _to_float32(ref_da.coords["latitude"].values),
            _to_float32(ref_da.coords["longitude"].values),
        )
    raise KeyError("Не удалось извлечь latitude/longitude из area/coords DataArray")


def _bbox_slices_m(lat_m: np.ndarray, lon_m: np.ndarray, bbox):
    """Возвращает (r0, r1, c0, c1) на M-сетке для bbox=(lon_min, lat_min, lon_max, lat_max)."""
    hm, wm = lat_m.shape
    if bbox is None:
        return 0, hm, 0, wm
    lon_min, lat_min, lon_max, lat_max = bbox
    inside = (
        np.isfinite(lat_m)
        & np.isfinite(lon_m)
        & (lon_m >= lon_min)
        & (lon_m <= lon_max)
        & (lat_m >= lat_min)
        & (lat_m <= lat_max)
    )
    rows, cols = np.nonzero(inside)
    if rows.size == 0:
        raise ValueError(f"Гранула не пересекается с bbox={bbox}")
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def _load_scene_sliced(
    paths,
    bt_bands,
    refl_bands,
    angle_mapping,
    lat_key,
    lon_key,
    row_slice,
    col_slice,
    extra_datasets=(),
):
    """Открывает Scene, загружает каналы, углы и extra-наборы, режет по срезам."""
    from satpy import Scene

    scn = Scene(filenames=[str(p) for p in paths], reader="viirs_l1b")
    scn.load(list(bt_bands), calibration="brightness_temperature")

    has_radiance = False
    try:
        scn.load(list(bt_bands), calibration="radiance")
        has_radiance = True
    except Exception as exc:
        logger.warning("radiance_load_failed", error=str(exc))

    if refl_bands:
        scn.load(list(refl_bands), calibration="reflectance")

    scn.load([src for src, _ in angle_mapping])

    # Extra-наборы (флаги, маски) - каждый отдельно, чтобы отсутствие
    # одного не роняло весь шаг
    loaded_extra: list[tuple[str, str]] = []
    for src, dst in extra_datasets:
        try:
            scn.load([src])
            loaded_extra.append((src, dst))
        except Exception as exc:
            logger.warning("extra_dataset_unavailable", name=src, error=str(exc))

    ref_da = _get_dataset(scn, bt_bands[0], "brightness_temperature")
    lat_full, lon_full = _extract_lat_lon(ref_da)

    out = {
        lat_key: lat_full[row_slice, col_slice],
        lon_key: lon_full[row_slice, col_slice],
    }

    for b in bt_bands:
        out[f"{b}_bt"] = _to_float32(
            _get_dataset(scn, b, "brightness_temperature")[row_slice, col_slice].values
        )

    if has_radiance:
        for b in bt_bands:
            try:
                out[f"{b}_radiance"] = _to_float32(
                    _get_dataset(scn, b, "radiance")[row_slice, col_slice].values
                )
            except Exception as exc:
                logger.warning("radiance_extract_failed", band=b, error=str(exc))

    if refl_bands:
        for b in refl_bands:
            out[f"{b}_refl"] = _to_float32(
                _get_dataset(scn, b, "reflectance")[row_slice, col_slice].values
            )

    for src, dst in angle_mapping:
        out[dst] = _to_float32(
            _get_dataset(scn, src)[row_slice, col_slice].values
        )

    for src, dst in loaded_extra:
        try:
            out[dst] = _to_float32(
                _get_dataset(scn, src)[row_slice, col_slice].values
            )
        except Exception as exc:
            logger.warning("extra_dataset_extract_failed", name=src, error=str(exc))

    return out


def _trim_to_2x(i_arr, m_arr):
    """Подрезает I и M так, чтобы I был ровно 2x M по обеим осям."""
    hi, wi = i_arr.shape
    hm, wm = m_arr.shape
    hm2 = min(hm, hi // 2)
    wm2 = min(wm, wi // 2)
    return i_arr[: 2 * hm2, : 2 * wm2], m_arr[:hm2, :wm2]


# ---------- Публичный API ----------

def read_pair_to_npz(
    i_paths: list[Path],
    m_paths: list[Path],
    bbox: tuple[float, float, float, float] | None,
    out_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Читает I и M, обрезает по bbox, сохраняет .npz для M1 и M3."""
    if out_path.is_file() and not force:
        return out_path
    if not i_paths:
        raise FileNotFoundError("Нет I-файлов для пары")
    if not m_paths:
        raise FileNotFoundError("Нет M-файлов для пары (m_missing)")

    # Сначала находим срез на M-сетке по lat_m/lon_m и пересчитываем в 2x на I-сетку
    from satpy import Scene

    m_probe = Scene(filenames=[str(p) for p in m_paths], reader="viirs_l1b")
    m_probe.load([_M_BT_BANDS[0]], calibration="brightness_temperature")
    lat_m_full, lon_m_full = _extract_lat_lon(
        _get_dataset(m_probe, _M_BT_BANDS[0], "brightness_temperature")
    )
    r0_m, r1_m, c0_m, c1_m = _bbox_slices_m(lat_m_full, lon_m_full, bbox)

    sl_m = (slice(r0_m, r1_m), slice(c0_m, c1_m))
    sl_i = (slice(2 * r0_m, 2 * r1_m), slice(2 * c0_m, 2 * c1_m))

    i_data = _load_scene_sliced(
        i_paths,
        _I_BT_BANDS,
        _I_REFL_BANDS,
        _I_ANGLES,
        "lat_i", "lon_i",
        sl_i[0], sl_i[1],
        extra_datasets=_I_EXTRA,
    )
    m_data = _load_scene_sliced(
        m_paths,
        _M_BT_BANDS,
        _M_REFL_BANDS,
        _M_ANGLES,
        "lat_m", "lon_m",
        sl_m[0], sl_m[1],
        extra_datasets=_M_EXTRA,
    )

    i_ref = i_data[f"{_I_BT_BANDS[0]}_bt"]
    m_ref = m_data[f"{_M_BT_BANDS[0]}_bt"]
    i_ref_trim, m_ref_trim = _trim_to_2x(i_ref, m_ref)
    hi, wi = i_ref_trim.shape
    hm, wm = m_ref_trim.shape

    # I-поля режем до (hi, wi), M-поля - до (hm, wm)
    merged: dict[str, np.ndarray] = {}
    for k, v in i_data.items():
        arr = np.asarray(v)
        if arr.ndim == 2 and arr.shape[0] >= hi and arr.shape[1] >= wi:
            merged[k] = arr[:hi, :wi]
        else:
            merged[k] = arr
    for k, v in m_data.items():
        arr = np.asarray(v)
        if arr.ndim == 2 and arr.shape[0] >= hm and arr.shape[1] >= wm:
            merged[k] = arr[:hm, :wm]
        else:
            merged[k] = arr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **merged)
    logger.info(
        "read_pair",
        out_path=str(out_path),
        i_shape=[hi, wi],
        m_shape=[hm, wm],
        n_fields=len(merged),
        has_radiance=any(k.endswith("_radiance") for k in merged),
        has_i_refl=any(k.startswith("I0") and k.endswith("_refl") for k in merged),
        has_land_water="land_water_i" in merged,
    )
    return out_path
