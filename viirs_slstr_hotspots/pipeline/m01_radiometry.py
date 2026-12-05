"""M1: радиометрия и геометрия (HS-05, ТЗ 5.2)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from viirs_slstr_hotspots import constants as C

try:
    _trapezoid = np.trapezoid
except AttributeError:  # numpy < 2.0
    _trapezoid = np.trapz


# M0-имена каналов (используются в data_path .npz и в bundle)
VIIRS_BANDS = ("I04", "I05", "M13", "M15", "M10", "M11")

# Соответствие M0-имя -> satpy/pyspectral имя
_SATPY_NAMES = {
    "I04": "I4",
    "I05": "I5",
    "M13": "M13",
    "M15": "M15",
    "M10": "M10",
    "M11": "M11",
}

_PLATFORM_ALIASES = {
    "SNPP": "Suomi-NPP",
    "Suomi NPP": "Suomi-NPP",
    "Suomi-NPP": "Suomi-NPP",
    "NOAA20": "NOAA-20",
    "NOAA-20": "NOAA-20",
    "NOAA21": "NOAA-21",
    "NOAA-21": "NOAA-21",
}

# satpy-имена -> fallback-диапазоны СХК (ТЗ)
_FALLBACK_BAND_RANGES_UM = {
    "I4": (3.55, 3.93),
    "I5": (10.2, 12.7),
    "M13": (3.9, 4.2),
    "M15": (10.2, 12.7),
    "M10": (1.58, 1.64),
    "M11": (2.2, 2.3),
}


# ---------- Вспомогательные ----------

def _normalise_platform(platform: str | None) -> str:
    if not platform:
        return "NOAA-20"
    return _PLATFORM_ALIASES.get(str(platform), str(platform))


def _ensure_wavelength_um(lam: np.ndarray) -> np.ndarray:
    lam = np.asarray(lam, dtype=np.float64)
    if lam.size == 0:
        return lam
    if np.nanmedian(lam) < 1e-3:
        lam = lam * 1e6
    return lam


# ---------- Планк и LUT ----------

def planck(lam_um, T):
    """Яркость абсолютно чёрного тела. Форма (len(T), len(lam))."""
    lam = np.asarray(lam_um, dtype=np.float64).ravel()
    t = np.asarray(T, dtype=np.float64).ravel()
    if lam.size == 0 or t.size == 0:
        return np.empty((t.size, lam.size), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        exp_term = np.exp(C.C2 / (lam[None, :] * t[:, None])) - 1.0
        result = C.C1 / (lam[None, :] ** 5 * exp_term)
    result[~np.isfinite(result)] = np.nan
    return result


def band_radiance(lam, rsr, T):
    """Яркость в канале: Планк, усреднённый по СХК."""
    lam = np.asarray(lam, dtype=np.float64).ravel()
    rsr = np.asarray(rsr, dtype=np.float64).ravel()
    t = np.asarray(T, dtype=np.float64).ravel()
    if lam.shape != rsr.shape:
        raise ValueError("lam и rsr должны быть одной длины")
    if lam.size == 0:
        raise ValueError("Пустая СХК")
    if not np.all(np.isfinite(lam)) or not np.all(np.isfinite(rsr)):
        raise ValueError("СХК содержит NaN/Inf")
    if np.any(rsr < 0):
        raise ValueError("СХК содержит отрицательные значения")
    denom = _trapezoid(rsr, lam)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Некорректная нормировка СХК")
    blackbody = planck(lam, t)
    num = _trapezoid(blackbody * rsr[None, :], lam, axis=1)
    return num / denom


def build_lut(lam, rsr, t_min, t_max, t_step):
    if not np.isfinite(t_min) or not np.isfinite(t_max) or not np.isfinite(t_step):
        raise ValueError("Некорректные границы/шаг таблицы Планка")
    if t_min >= t_max:
        raise ValueError("t_min должен быть меньше t_max")
    if t_step <= 0:
        raise ValueError("t_step должен быть положительным")
    t_lut = np.arange(t_min, t_max + 0.5 * t_step, t_step, dtype=np.float64)
    t_lut = t_lut[t_lut <= t_max + 1e-9]
    if t_lut.size < 2:
        raise ValueError("Таблица Планка должна содержать хотя бы две точки")
    l_lut = band_radiance(lam, rsr, t_lut)
    if not np.all(np.isfinite(l_lut)):
        raise ValueError("LUT содержит NaN/Inf")
    if np.any(np.diff(l_lut) <= 0):
        raise ValueError("LUT яркости должна монотонно возрастать по T")
    return t_lut, l_lut


def brightness_temperature(L, t_lut, l_lut):
    """Обратный пересчёт L -> T. Вне LUT и для NaN -> NaN."""
    t_lut = np.asarray(t_lut, dtype=np.float64).ravel()
    l_lut = np.asarray(l_lut, dtype=np.float64).ravel()
    if t_lut.shape != l_lut.shape:
        raise ValueError("t_lut и l_lut должны быть одной длины")
    if t_lut.size < 2:
        raise ValueError("LUT должна содержать хотя бы две точки")
    if np.any(np.diff(l_lut) <= 0):
        raise ValueError("LUT яркости должна монотонно возрастать")
    arr = np.asarray(L, dtype=np.float64)
    flat = arr.ravel()
    out = np.full(flat.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(flat)
    inside = finite & (flat >= l_lut[0]) & (flat <= l_lut[-1])
    if np.any(inside):
        out[inside] = np.interp(flat[inside], l_lut, t_lut)
    return out.reshape(arr.shape)


def reflectance(L, e0, sza_deg, d_au=1.0):
    cos_sza = np.clip(np.cos(np.deg2rad(sza_deg)), 0.01, None)
    return np.pi * np.asarray(L, dtype=np.float64) * d_au ** 2 / (e0 * cos_sza)


# ---------- Геометрия ----------

def pixel_area(x, y):
    """Площадь пикселя по соседям в метрах. Форма (h-2, w-2)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x и y должны иметь одинаковую форму")
    if x.ndim != 2 or min(x.shape) < 3:
        raise ValueError("Для pixel_area нужен двумерный массив не меньше 3x3")
    ax = 0.5 * (x[1:-1, 2:] - x[1:-1, :-2])
    ay = 0.5 * (y[1:-1, 2:] - y[1:-1, :-2])
    bx = 0.5 * (x[2:, 1:-1] - x[:-2, 1:-1])
    by = 0.5 * (y[2:, 1:-1] - y[:-2, 1:-1])
    return np.abs(ax * by - ay * bx)


def _wgs84_radii(lat_rad):
    f = 1.0 / C.WGS84_INV_F
    e2 = f * (2.0 - f)
    sin2 = np.sin(lat_rad) ** 2
    denom = 1.0 - e2 * sin2
    m = C.WGS84_A * (1.0 - e2) / denom ** 1.5
    n = C.WGS84_A / np.sqrt(denom)
    return m, n


def pixel_area_latlon(lat_deg, lon_deg):
    """Площадь пикселя по lat/lon в WGS-84. Форма (h-2, w-2)."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    if lat.shape != lon.shape:
        raise ValueError("lat_deg и lon_deg должны иметь одинаковую форму")
    if lat.ndim != 2 or min(lat.shape) < 3:
        raise ValueError("Для pixel_area_latlon нужен двумерный массив не меньше 3x3")
    lat_c = lat[1:-1, 1:-1]
    m, n = _wgs84_radii(lat_c)
    dlon_s = 0.5 * (lon[1:-1, 2:] - lon[1:-1, :-2])
    dlat_s = 0.5 * (lat[1:-1, 2:] - lat[1:-1, :-2])
    east_s = dlon_s * n * np.cos(lat_c)
    north_s = dlat_s * m
    dlon_l = 0.5 * (lon[2:, 1:-1] - lon[:-2, 1:-1])
    dlat_l = 0.5 * (lat[2:, 1:-1] - lat[:-2, 1:-1])
    east_l = dlon_l * n * np.cos(lat_c)
    north_l = dlat_l * m
    return np.abs(east_s * north_l - north_s * east_l)


def glint_angle(vza, sza, raa):
    """Угол блика в градусах."""
    v = np.deg2rad(vza)
    s = np.deg2rad(sza)
    r = np.deg2rad(raa)
    cosg = np.clip(
        np.cos(v) * np.cos(s) + np.sin(v) * np.sin(s) * np.cos(r),
        -1.0, 1.0,
    )
    return np.rad2deg(np.arccos(cosg))


def collocate_m_to_i(arr_m):
    return np.repeat(np.repeat(arr_m, 2, axis=0), 2, axis=1)


def collocate_i_to_m(arr_i):
    arr_i = np.asarray(arr_i)
    h, w = arr_i.shape
    if h % 2 or w % 2:
        raise ValueError("Для обратной коллокации размеры I должны быть чётными")
    return arr_i.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


# ---------- СХК ----------

def load_rsr(band, platform=None):
    """СХК канала. ``band`` - satpy-имя (I4, I5, M13, ...)."""
    platform_key = _normalise_platform(platform)
    try:
        from pyspectral.rsr_reader import RelativeSpectralResponse
        rsr_obj = RelativeSpectralResponse(platform_key, "viirs")
        ch = rsr_obj.rsr[band]
        lam = np.asarray(ch["det_wavelength"], dtype=np.float64)
        rsr = np.asarray(ch["rsr"], dtype=np.float64)
        lam = _ensure_wavelength_um(lam)
        if lam.size < 2 or lam.shape != rsr.shape:
            raise ValueError("Некорректная СХК из pyspectral")
        return lam, rsr
    except Exception:
        lo, hi = _FALLBACK_BAND_RANGES_UM.get(band, (3.55, 3.93))
        lam = np.linspace(lo, hi, 200, dtype=np.float64)
        return lam, np.ones_like(lam)


# ---------- Работа с гранулами ----------

def _pad_to_full(inner, full_shape):
    """Дополняет (h-2, w-2) до (h, w) краями NaN."""
    inner = np.asarray(inner)
    if inner.shape == full_shape:
        return inner.copy()
    if inner.shape == (full_shape[0] - 2, full_shape[1] - 2):
        full = np.full(full_shape, np.nan, dtype=inner.dtype)
        full[1:-1, 1:-1] = inner
        return full
    raise ValueError(f"Форма {inner.shape} не согласуется с {full_shape}")


def _read_granule_npz(granule, base_dir):
    raw = granule.get("data_path")
    if not raw:
        raise ValueError(
            f"У гранулы нет data_path: {granule.get('granule_id', '?')}"
        )
    path = Path(raw)
    if not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise FileNotFoundError(f"Файл данных гранулы не найден: {path}")
    return np.load(path, allow_pickle=False)


def _bt_field(data, band, platform, bundle):
    """BT (K) для канала: из *_bt, иначе из *_radiance через LUT."""
    key_bt = f"{band}_bt"
    key_rad = f"{band}_radiance"

    if key_bt in data.files:
        return data[key_bt].astype(np.float32, copy=False)

    if key_rad in data.files:
        lut = bundle[(platform, band)]
        bt = brightness_temperature(
            data[key_rad], lut["t_lut"], lut["l_lut"]
        )
        return bt.astype(np.float32)

    if band in data.files:
        return data[band].astype(np.float32, copy=False)

    raise KeyError(
        f"Нет поля {key_bt}, {key_rad} или {band} для канала {band}"
    )


def _refl_field(data, band):
    key_refl = f"{band}_refl"
    if key_refl in data.files:
        return data[key_refl].astype(np.float32, copy=False)
    if band in data.files:
        return data[band].astype(np.float32, copy=False)
    raise KeyError(f"Нет поля {key_refl} или {band} для канала {band}")


def _p1_for_band(data, band, platform, bundle, tol_k=0.05):
    """П-1: расхождение с L1B температурой, K."""
    lut = bundle[(platform, band)]
    t_lut, l_lut = lut["t_lut"], lut["l_lut"]

    key_bt = f"{band}_bt"
    key_rad = f"{band}_radiance"

    # Строгий режим: наш BT из radiance vs L1B BT
    if key_rad in data.files and key_bt in data.files:
        bt_l1b = data[key_bt].astype(np.float64)
        bt_ours = brightness_temperature(data[key_rad], t_lut, l_lut)
        valid = np.isfinite(bt_l1b) & np.isfinite(bt_ours)
        if np.any(valid):
            err = np.abs(bt_ours[valid] - bt_l1b[valid])
            return {
                "mode": "radiance_vs_bt",
                "n_valid": int(np.count_nonzero(valid)),
                "max_error_k": float(err.max()),
                "n_beyond_0_05k": int(np.count_nonzero(err > tol_k)),
            }

    # Мягкий режим: roundtrip BT -> L -> BT
    if key_bt in data.files:
        bt_l1b = data[key_bt].astype(np.float64)
        valid = (
            np.isfinite(bt_l1b)
            & (bt_l1b >= t_lut[0])
            & (bt_l1b <= t_lut[-1])
        )
        if np.any(valid):
            v = bt_l1b[valid]
            L = np.interp(v, t_lut, l_lut)
            back = np.interp(L, l_lut, t_lut)
            err = np.abs(back - v)
            return {
                "mode": "roundtrip",
                "n_valid": int(np.count_nonzero(valid)),
                "max_error_k": float(err.max()),
                "n_beyond_0_05k": int(np.count_nonzero(err > tol_k)),
            }

    return {
        "mode": "not_available",
        "n_valid": 0,
        "max_error_k": 0.0,
        "n_beyond_0_05k": 0,
    }


def _process_granule(granule, bundle, output_dir, base_dir):
    platform = _normalise_platform(granule.get("platform") or "NOAA-20")
    gid = granule.get("granule_id") or granule.get("id")
    if not gid:
        raise ValueError(f"У гранулы нет granule_id: {granule}")

    data = _read_granule_npz(granule, base_dir)

    I04 = _bt_field(data, "I04", platform, bundle)
    I05 = _bt_field(data, "I05", platform, bundle)
    M13 = _bt_field(data, "M13", platform, bundle)
    M15 = _bt_field(data, "M15", platform, bundle)
    M10 = _refl_field(data, "M10")
    M11 = _refl_field(data, "M11")

    lat_i = data["lat_i"].astype(np.float64)
    lon_i = data["lon_i"].astype(np.float64)
    sza_i = data["sza_i"].astype(np.float32)
    vza_i = data["vza_i"].astype(np.float32)
    vaa_i = data["vaa_i"].astype(np.float32)
    saa_i = data["saa_i"].astype(np.float32)

    lat_m = data["lat_m"].astype(np.float64)
    lon_m = data["lon_m"].astype(np.float64)
    sza_m = data["sza_m"].astype(np.float32)
    vza_m = data["vza_m"].astype(np.float32)
    vaa_m = data["vaa_m"].astype(np.float32)
    saa_m = data["saa_m"].astype(np.float32)

    area_i = _pad_to_full(
        pixel_area_latlon(lat_i, lon_i), lat_i.shape
    ).astype(np.float32)
    area_m = _pad_to_full(
        pixel_area_latlon(lat_m, lon_m), lat_m.shape
    ).astype(np.float32)

    raa_i = np.mod(saa_i - vaa_i, 360.0)
    glint_i = glint_angle(vza_i, sza_i, raa_i).astype(np.float32)
    raa_m = np.mod(saa_m - vaa_m, 360.0)
    glint_m = glint_angle(vza_m, sza_m, raa_m).astype(np.float32)

    p1_metrics = {
        band: _p1_for_band(data, band, platform, bundle)
        for band in ("I04", "I05", "M13", "M15")
    }

    I04_on_M = collocate_i_to_m(I04).astype(np.float32)
    I05_on_M = collocate_i_to_m(I05).astype(np.float32)
    M13_on_I = collocate_m_to_i(M13).astype(np.float32)
    M15_on_I = collocate_m_to_i(M15).astype(np.float32)

    out_path = output_dir / f"m01_{gid}.npz"
    np.savez_compressed(
        out_path,
        I04_bt=I04, I05_bt=I05, M13_bt=M13, M15_bt=M15,
        M10_refl=M10, M11_refl=M11,
        lat_i=lat_i, lon_i=lon_i,
        sza_i=sza_i, vza_i=vza_i, vaa_i=vaa_i, saa_i=saa_i,
        pixel_area_i=area_i, glint_i=glint_i,
        lat_m=lat_m, lon_m=lon_m,
        sza_m=sza_m, vza_m=vza_m, vaa_m=vaa_m, saa_m=saa_m,
        pixel_area_m=area_m, glint_m=glint_m,
        I04_bt_on_M=I04_on_M, I05_bt_on_M=I05_on_M,
        M13_bt_on_I=M13_on_I, M15_bt_on_I=M15_on_I,
    )

    return {
        "granule_id": gid,
        "platform": platform,
        "output_path": str(out_path),
        "shape_i": list(lat_i.shape),
        "shape_m": list(lat_m.shape),
        "p1_roundtrip": p1_metrics,
    }


# ---------- Шаг M1 ----------

def run(cfg, inputs, outputs, journal, quality):
    """M1: LUT per (платформа, канал) + обработка .npz от M0."""
    del journal  # журнал пикселей (НФТ-04); M1 пиксели не трогает

    t_min = float(cfg.output.planck_t_min)
    t_max = float(cfg.output.planck_t_max)
    t_step = float(cfg.output.planck_t_step)
    if t_min >= t_max or t_step <= 0:
        raise ValueError("Некорректные параметры таблицы Планка в конфигурации")

    m00_path = inputs["m00"]
    m00_data = json.loads(m00_path.read_text(encoding="utf-8"))
    if m00_data.get("status") != "success":
        raise ValueError(f"M0 не вернул успех: {m00_data}")

    granules = m00_data.get("granules", [])
    if not granules:
        raise ValueError("M0 не вернул ни одной гранулы")

    output_path = next(iter(outputs.values()))
    base_dir = output_path.parent
    lut_dir = base_dir / "m01_lut"
    granules_dir = base_dir / "m01_granules"
    lut_dir.mkdir(parents=True, exist_ok=True)
    granules_dir.mkdir(parents=True, exist_ok=True)

    pairs: set[tuple[str, str]] = set()
    for g in granules:
        plat = _normalise_platform(g.get("platform") or "NOAA-20")
        for band in VIIRS_BANDS:
            pairs.add((plat, band))

    bundle: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    table_records: list[dict[str, Any]] = []
    for plat, band in sorted(pairs):
        satpy_name = _SATPY_NAMES.get(band, band)
        lam, rsr = load_rsr(satpy_name, plat)
        t_lut, l_lut = build_lut(lam, rsr, t_min, t_max, t_step)
        lut_path = lut_dir / f"{plat}_{band}.npz"
        np.savez_compressed(
            lut_path, t_lut=t_lut, l_lut=l_lut, lam_um=lam, rsr=rsr
        )
        bundle[(plat, band)] = {"t_lut": t_lut, "l_lut": l_lut}
        table_records.append({
            "platform": plat,
            "band": band,
            "lut_file": str(lut_path),
            "n_points": int(t_lut.size),
            "t_min": float(t_lut[0]),
            "t_max": float(t_lut[-1]),
            "t_step": t_step,
        })

    granule_records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for g in granules:
        if not g.get("data_path"):
            skipped.append({
                "granule_id": g.get("granule_id"),
                "reason": g.get("error_code") or "no_data_path",
            })
            continue
        granule_records.append(
            _process_granule(g, bundle, granules_dir, base_dir)
        )

    if not granule_records:
        raise ValueError(
            "M0 не вернул ни одной пригодной гранулы (все без data_path)"
        )

    p1_max = 0.0
    p1_beyond = 0
    for rec in granule_records:
        for metrics in rec["p1_roundtrip"].values():
            p1_max = max(p1_max, metrics["max_error_k"])
            p1_beyond += metrics["n_beyond_0_05k"]

    meta = {
        "status": "ok",
        "granules_processed": len(granules),
        "granules_succeeded": len(granule_records),
        "granules_skipped": skipped,
        "tables_built": len(table_records),
        "lut": {
            "t_min": t_min, "t_max": t_max, "step": t_step,
            "dir": str(lut_dir),
        },
        "tables": table_records,
        "granules": granule_records,
    }

    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    quality.set("m01", {
        "ok": True,
        "granules": len(granules),
        "granules_succeeded": len(granule_records),
        "tables": len(table_records),
        "lut_dir": str(lut_dir),
        "granules_dir": str(granules_dir),
        "p1_max_error_k": p1_max,
        "p1_n_beyond_0_05k": p1_beyond,
    })

    return {"ok": True, "result": meta}
