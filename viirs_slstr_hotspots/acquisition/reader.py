"""Чтение L1B VIIRS через satpy с обрезкой по территории (HS-04).

Читает VJ102IMG / VJ103IMG / VJ102MOD / VJ103MOD (или VNP*) через satpy
viirs_l1b, обрезает по bbox, сохраняет .npz с полями для M1.
Сохраняет и BT, и radiance - M1 использует это для строгого режима П-1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


_I_BT_BANDS = ("I04", "I05")
_M_BT_BANDS = ("M13", "M15")
_M_REFL_BANDS = ("M10", "M11")

_I_GEO = (
    ("latitude", "lat_i"),
    ("longitude", "lon_i"),
    ("solar_zenith_angle", "sza_i"),
    ("satellite_zenith_angle", "vza_i"),
    ("satellite_azimuth_angle", "vaa_i"),
    ("solar_azimuth_angle", "saa_i"),
)
_M_GEO = (
    ("latitude", "lat_m"),
    ("longitude", "lon_m"),
    ("solar_zenith_angle", "sza_m"),
    ("satellite_zenith_angle", "vza_m"),
    ("satellite_azimuth_angle", "vaa_m"),
    ("solar_azimuth_angle", "saa_m"),
)


def _to_float32(values):
    arr = np.asarray(values)
    if hasattr(arr, "filled"):
        arr = arr.filled(np.nan)
    return arr.astype(np.float32, copy=False)


def _open_cropped(paths, bbox):
    from satpy import Scene

    scn = Scene(filenames=[str(p) for p in paths], reader="viirs_l1b")
    if bbox is not None:
        try:
            scn = scn.crop(bbox=bbox)
        except TypeError:
            scn = scn.crop(ll_bbox=bbox)
    return scn


def _get_array(scn, name, calibration=None):
    """Достаёт массив, поддерживая разные версии satpy."""
    try:
        if calibration is not None:
            return scn[name, calibration].values
        return scn[name].values
    except (KeyError, TypeError):
        return scn[name].values


def _load_bt_radiance(scn, bands):
    """BT и radiance для тепловых каналов. Radiance - best-effort."""
    scn.load(list(bands), calibration="brightness_temperature")
    out = {
        f"{b}_bt": _to_float32(_get_array(scn, b, "brightness_temperature"))
        for b in bands
    }

    try:
        scn.load(list(bands), calibration="radiance")
        rad = {
            f"{b}_radiance": _to_float32(_get_array(scn, b, "radiance"))
            for b in bands
        }
        out.update(rad)
    except Exception as exc:
        # Радиансы нужны только для строгого режима П-1
        logger.warning("radiance_load_failed", error=str(exc))

    return out


def _load_refl(scn, bands):
    scn.load(list(bands), calibration="reflectance")
    return {
        f"{b}_refl": _to_float32(_get_array(scn, b, "reflectance"))
        for b in bands
    }


def _load_geo(scn, mapping):
    names = [src for src, _ in mapping]
    scn.load(names)
    return {dst: _to_float32(scn[src].values) for src, dst in mapping}


def _trim_to_2x(i_arr, m_arr):
    """Подрезает I и M так, чтобы I был ровно 2x M по обеим осям."""
    hi, wi = i_arr.shape
    hm, wm = m_arr.shape
    hm2 = min(hm, hi // 2)
    wm2 = min(wm, wi // 2)
    return i_arr[: 2 * hm2, : 2 * wm2], m_arr[:hm2, :wm2]


def read_pair_to_npz(
    i_paths: list[Path],
    m_paths: list[Path],
    bbox: tuple[float, float, float, float] | None,
    out_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Читает I и M, обрезает по bbox, сохраняет .npz для M1."""
    if out_path.is_file() and not force:
        return out_path
    if not i_paths:
        raise FileNotFoundError("Нет I-файлов для пары")
    if not m_paths:
        raise FileNotFoundError("Нет M-файлов для пары (m_missing)")

    i_scn = _open_cropped(i_paths, bbox)
    m_scn = _open_cropped(m_paths, bbox)

    i_bt_rad = _load_bt_radiance(i_scn, _I_BT_BANDS)
    i_geo = _load_geo(i_scn, _I_GEO)

    m_bt_rad = _load_bt_radiance(m_scn, _M_BT_BANDS)
    m_refl = _load_refl(m_scn, _M_REFL_BANDS)
    m_geo = _load_geo(m_scn, _M_GEO)

    # Единые формы I и M
    i_ref = next(iter(i_bt_rad.values()))
    m_ref = next(iter(m_bt_rad.values()))
    i_ref_trim, m_ref_trim = _trim_to_2x(i_ref, m_ref)
    hi, wi = i_ref_trim.shape
    hm, wm = m_ref_trim.shape

    def trim_i(arr):
        return arr[:hi, :wi]

    def trim_m(arr):
        return arr[:hm, :wm]

    merged = {
        **{k: trim_i(v) for k, v in i_bt_rad.items()},
        **{k: trim_i(v) for k, v in i_geo.items()},
        **{k: trim_m(v) for k, v in m_bt_rad.items()},
        **{k: trim_m(v) for k, v in m_refl.items()},
        **{k: trim_m(v) for k, v in m_geo.items()},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **merged)
    logger.info(
        "read_pair",
        out_path=str(out_path),
        i_shape=[hi, wi],
        m_shape=[hm, wm],
        n_fields=len(merged),
        has_radiance=any(k.endswith("_radiance") for k in merged),
    )
    return out_path
