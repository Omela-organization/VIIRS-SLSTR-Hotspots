"""M7. Отбраковка кандидатов одного пролёта (§5.8, таблица §5.9)."""

import json
from pathlib import Path

import numpy as np

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01
from viirs_slstr_hotspots.pipeline import m02_masks as masks
from viirs_slstr_hotspots.pipeline.m07_sources import source_layer
from viirs_slstr_hotspots.pipeline.synthetic_fires import ThermalBand


def reflection_limit(rho16, rho225, s_rho, e0, sza_deg, d_au):
    """Верхняя граница в Вт/(м² ср мкм). Запись без деления на нулевое ρ."""
    rho = np.maximum(rho16, rho225)
    upper = rho + C.M7_NOISE_MARGIN * np.asarray(s_rho)
    if (
        np.any(np.asarray(d_au) <= 0)
        or np.any(np.asarray(e0) <= 0)
        or np.any(np.asarray(s_rho) < 0)
    ):
        raise ValueError("Некорректные d, E0 или шум отражения")
    return upper * e0 * np.maximum(np.cos(np.deg2rad(sza_deg)), 0) / (np.pi * np.square(d_au))


def radiance(band, temperature):
    """Прямое преобразование по той же таблице M01, без экстраполяции."""
    return np.interp(temperature, band.temperatures, band.radiances, left=np.nan, right=np.nan)


def flame_ratio(primary, secondary):
    """Границы L₂/L₁ по сетке LUT и обеим точным границам диапазона пламени."""
    grid = np.union1d(primary.temperatures, secondary.temperatures)
    t = np.r_[C.FLAME_T_MIN, grid[(grid > C.FLAME_T_MIN) & (grid < C.FLAME_T_MAX)], C.FLAME_T_MAX]
    ratio = radiance(secondary, t) / radiance(primary, t)
    if not np.all(np.isfinite(ratio) & (ratio > 0)):
        raise ValueError("LUT не покрывает диапазон температур пламени")
    return float(ratio.min()), float(ratio.max())


def block_statistics(values, rows, cols, size, eligible):
    """Медиана и MAD только в блоках с кандидатами, без самих кандидатов."""
    if size <= 0 or int(size) != size:
        raise ValueError("Размер блока должен быть положительным целым")
    size = int(size)
    origins = np.column_stack((rows // size, cols // size))
    blocks, index = np.unique(origins, axis=0, return_inverse=True)
    center = np.full(len(blocks), np.nan)
    mad = center.copy()
    for k, (y, x) in enumerate(blocks):
        block = np.s_[y * size : (y + 1) * size, x * size : (x + 1) * size]
        sample = values[block][eligible[block] & np.isfinite(values[block])]
        if sample.size:
            median = np.median(sample)
            center[k] = median
            mad[k] = np.median(np.abs(sample - median))
    return center[index.ravel()], mad[index.ravel()]


def decide(*, pixel_hit, cloud_edge, bright, fault, incomplete, source_class):
    """На входе только кандидаты, прошедшие хотя бы один тест M6."""
    recurrent = np.isin(source_class, C.M7_SOURCE_CLASSES)
    decision = np.full(pixel_hit.shape, "confirmed", dtype=C.M7_DECISION_DTYPE)
    decision[(~pixel_hit & ~recurrent) | cloud_edge | incomplete] = "needs_confirmation"
    decision[bright | fault] = "rejected"
    return decision


def evaluate(cfg, data, *, view="VIIRS_I", platform=None, bands=None):
    """Массивы одной гранулы. Результат — столбцы по кандидатам в порядке строк."""
    viirs = view == "VIIRS_I"
    if not viirs and view not in C.M7_SLSTR_VIEWS:
        raise ValueError(f"Нет пары каналов M7 для {view}")
    if bands is None:
        if not viirs:
            raise ValueError("Для SLSTR нужны таблицы S7 и F1 или их СХК")
        bands = tuple(ThermalBand.viirs(cfg, b, platform) for b in ("I4", "M13"))
    primary, secondary = bands
    scale = C.VIIRS_I_PER_M_AXIS if viirs else 1
    t1, t2 = ("I04_bt", "M13_bt") if viirs else ("S7_bt", "F1_bt")
    refl1, refl2 = ("M10_refl", "M11_refl") if viirs else ("S5_refl", "S6_refl")
    shape = data[t1].shape
    coarse = data[t2].shape
    if len(shape) != 2 or shape != tuple(n * scale for n in coarse):
        raise ValueError("Несовместимые сетки каналов")
    if "pixel_hit" in data or "cluster_hit" in data:
        pixel = np.asarray(data["pixel_hit"])
        cluster = np.asarray(data["cluster_hit"])
    else:
        epsilon = float(data["epsilon"])
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Недопустимый бюджет M6")
        shares = cfg.algorithm.test_shares
        pixel = data["nfa_pixel"] <= epsilon * shares.pixel
        cluster = data["nfa_cluster"] <= epsilon * shares.cluster
    for hit in (pixel, cluster):
        if hit.shape != shape or hit.dtype != np.bool_:
            raise ValueError("Нужны булевы карты срабатываний M6 на основной сетке")
    y, x = np.nonzero(pixel | cluster)
    my, mx = y // scale, x // scale

    def fine(name, default):
        return np.broadcast_to(data.get(name, default), shape)[y, x]

    def native(name, default):
        return np.broadcast_to(data.get(name, default), coarse)[my, mx]

    flags_grid = np.broadcast_to(np.asarray(data.get("flags", 0), dtype=np.uint32), shape)
    flags = flags_grid[y, x].copy()
    cloud = fine("cloud_edge", False).astype(bool) | ((flags & C.M7_CLOUD_EDGE) != 0)
    water = fine("water_adjacent", False).astype(bool) | ((flags & C.M7_WATER_ADJACENT) != 0)
    flags[cloud] |= C.M7_CLOUD_EDGE
    flags[water] |= C.M7_WATER_ADJACENT
    flags[~pixel[y, x]] |= C.M7_CLUSTER_ONLY
    overshoot = fine("f1_overshoot", False).astype(bool) | ((flags & C.M7_F1_OVERSHOOT) != 0)
    if not viirs:
        flags[overshoot] |= C.M7_F1_OVERSHOOT
    invalid_bits = masks.FOLDED | masks.SATURATED | masks.MIXED_SATURATION
    backup = (flags & invalid_bits) != 0
    secondary_sat = native("secondary_saturated", False).astype(bool)
    # Суммируем энергию в следе второго канала и делим на площадь этого следа.
    offsets = np.arange(scale)
    iy = my[:, None, None] * scale + offsets[None, :, None]
    ix = mx[:, None, None] * scale + offsets[None, None, :]
    group = (iy, ix)
    bg = data["background_window"]
    if bg.shape != shape:
        raise ValueError("Фон M4 должен быть на основной сетке")
    delta = radiance(primary, data[t1][group]) - radiance(primary, bg[group])
    excess = delta[np.arange(y.size), y % scale, x % scale]
    if viirs and "pixel_area_i" in data and "pixel_area_m" in data:
        areas = data["pixel_area_i"][group]
        total = data["pixel_area_m"][my, mx]
        with np.errstate(divide="ignore", invalid="ignore"):
            signal = np.sum(delta * areas, axis=(1, 2)) / total
        signal[(total <= 0) | np.any(areas <= 0, axis=(1, 2))] = np.nan
    else:
        signal = delta.mean(axis=(1, 2))
    skip = np.any((flags_grid[group] & invalid_bits) != 0, axis=(1, 2)) | secondary_sat
    if not viirs:
        skip |= overshoot
    low, high = flame_ratio(primary, secondary)
    lower = np.minimum(signal * low, signal * high)
    upper = np.maximum(signal * low, signal * high)
    eligible = np.broadcast_to(data.get("background", True), shape).astype(bool, copy=False)
    if "background_clear" in data:
        eligible = eligible & data["background_clear"]
    valid = eligible.reshape(coarse[0], scale, coarse[1], scale).all(axis=(1, 3))
    valid[my, mx] = False
    block_size = data.get("block_size", None)
    observed = radiance(secondary, data[t2][my, mx])
    if not y.size:
        secondary_delta = noise = np.empty(0)
    elif "secondary_background_bt" in data and "secondary_mad" in data:
        secondary_delta = observed - radiance(secondary, native("secondary_background_bt", np.nan))
        noise = native("secondary_mad", np.nan)
    else:
        if block_size is None:
            raise ValueError("Для расчёта фона второго канала нужен block_size")
        light = radiance(secondary, data[t2])
        if "secondary_background_bt" in data:
            residual = light - radiance(secondary, data["secondary_background_bt"])
            secondary_delta = residual[my, mx]
            _, noise = block_statistics(residual, my, mx, block_size, valid)
        else:
            median, noise = block_statistics(light, my, mx, block_size, valid)
            secondary_delta = observed - median
    if np.any(noise < 0):
        raise ValueError("Отрицательный MAD")
    checked = (~skip) & np.isfinite(secondary_delta) & np.isfinite(lower) & np.isfinite(noise)
    fault = checked & (secondary_delta < lower - C.M7_NOISE_MARGIN * noise)
    sza = fine("sza_i", np.nan)
    day = (sza < cfg.algorithm.twilight_bounds_deg[0]) & ~backup
    limit = np.full(y.size, np.nan)
    glint = np.zeros(y.size, bool)
    if day.any():
        rho1 = native(refl1, np.nan)
        rho2 = native(refl2, np.nan)
        if "s_rho" in data:
            scatter = native("s_rho", np.nan)
        else:
            if block_size is None:
                raise ValueError("Для MAD отражения нужен block_size или s_rho")
            if refl1 not in data or refl2 not in data:
                scatter = np.full(y.size, np.nan)
            else:
                _, scatter = block_statistics(
                    np.maximum(data[refl1], data[refl2]), my, mx, block_size, valid
                )
        limit[day] = reflection_limit(
            rho1[day],
            rho2[day],
            scatter[day],
            fine("e0", np.nan)[day],
            sza[day],
            fine("d_au", np.nan)[day],
        )
        limit[(rho1 < 0) | (rho2 < 0)] = np.nan
    bright = day & np.isfinite(limit) & np.isfinite(excess) & (excess < limit)
    flags[bright] |= C.M7_BRIGHT_SURFACE
    if np.any(bright & water) and "glint_i" in data:
        angles = data["glint_i"]
        median_angle = data.get("pass_glint_median")
        if median_angle is None and np.isfinite(angles).any():
            median_angle = np.median(angles[np.isfinite(angles)])
        if median_angle is not None:
            glint = bright & water & (angles[y, x] < median_angle)
            flags[glint] |= C.M7_GLINT
    incomplete = (~skip & ~checked) | (day & ~np.isfinite(limit)) | ~np.isfinite(sza)
    incomplete |= ~backup & ~np.isfinite(excess)
    incomplete |= backup & ~np.isfinite(secondary_delta) & ~secondary_sat
    if not viirs:
        incomplete |= overshoot & backup
    if "ma" in data or "product_type" in data:
        layer = source_layer(
            fine("ma", False), fine("product_type", 0), fine("source_class", "unknown")
        )
        source = layer["source_class"]
    else:
        layer = {}
        source = fine("source_class", "unknown")
    if not np.isin(source, (*C.M7_SOURCE_CLASSES, "vegetation_fire", "unknown")).all():
        raise ValueError("Неизвестный класс источника")
    recurring = np.isin(source, C.M7_SOURCE_CLASSES)
    seasonal = source == "recurrent_seasonal"
    flags[recurring & ~seasonal] |= C.M7_PERSISTENT
    flags[seasonal] |= C.M7_SEASONAL
    decision = decide(
        pixel_hit=pixel[y, x],
        cloud_edge=cloud,
        bright=bright,
        fault=fault,
        incomplete=incomplete,
        source_class=source,
    )
    channel = np.where(backup, "M13" if viirs else "F1", "I4" if viirs else "S7")
    result = dict(
        line=y,
        sample=x,
        decision=decision,
        flags=flags,
        source_class=source,
        pixel_hit=pixel[y, x],
        cluster_hit=cluster[y, x],
        bright_surface=bright,
        glint=glint,
        secondary_saturated=secondary_sat,
        cloud_edge=cloud,
        cluster_only=~pixel[y, x],
        sensor_fault=fault,
        channel_checked=checked,
        incomplete=incomplete,
        mir_channel=channel,
        frp_lower_bound=backup & secondary_sat,
        delta_primary=excess,
        reflection_limit=limit,
        delta_secondary=secondary_delta,
        expected_min=lower,
        expected_max=upper,
        secondary_mad=noise,
        exclude_forest=recurring,
    )
    for name in ("from_ma", "from_type", "from_archive", "nfa_pixel", "nfa_cluster"):
        if name in data:
            result[name] = fine(name, False)
    result.update(layer)
    return result


def viirs_tables(cfg, directory, platform):
    """Повторно используем LUT прогона M01, включая точную СХК платформы."""
    tables = []
    for name in ("I04", "M13"):
        path = directory / f"{m01._normalise_platform(platform)}_{name}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as table:
                tables.append(ThermalBand(table["t_lut"], table["l_lut"]))
        else:
            tables.append(ThermalBand.viirs(cfg, name, platform))
    return tuple(tables)


def pass_medians(directory, meta):
    """Медиана всех конечных углов пролёта, без усреднения медиан гранул."""
    if "pass_glint_median" in meta:
        return {}
    groups = {}
    for record in meta["granules"]:
        if "pass_glint_median" not in record:
            groups.setdefault(record.get("pass_id"), []).append(record)
    medians = {}
    for pass_id, records in groups.items():
        if len(records) < 2:
            continue
        chunks = []
        for record in records:
            with np.load(directory / (record.get("m01_path") or record["output_path"])) as data:
                if "glint_i" in data.files:
                    angles = data["glint_i"]
                    chunks.append(angles[np.isfinite(angles)])
        if any(c.size for c in chunks):
            medians[pass_id] = float(np.median(np.concatenate(chunks), overwrite_input=True))
    return medians


def run(cfg, inputs, outputs, journal, quality):
    """Адаптер Runner. Протокол файлов описан в docs/m07.md."""
    manifest = Path(inputs["m06"])
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta.get("status") == "stub" or "granules" not in meta:
        raise ValueError("M7 нужны кандидаты M6. Получена заглушка или нет granules")
    out = Path(outputs["m07"])
    folder = out.parent / "m07"
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    tables = {}
    medians = pass_medians(manifest.parent, meta)
    for i, record in enumerate(meta["granules"]):
        data = {}
        for key in (
            "m01_path",
            "mask_path",
            "surface_path",
            "m04_path",
            "source_path",
            "output_path",
        ):
            if key in record:
                with np.load(manifest.parent / record[key], allow_pickle=False) as arrays:
                    for name in C.M7_INPUT_FIELDS.get(key, arrays.files):
                        if name not in arrays.files:
                            continue
                        if name == "flags" and name in data:
                            data[name] = data[name] | arrays[name]
                        else:
                            data[name] = arrays[name]
        for name in ("block_size", "e0", "d_au", "epsilon", "pass_glint_median"):
            if name in record:
                data[name] = record[name]
        pass_id = record.get("pass_id")
        if "pass_glint_median" in meta:
            data.setdefault("pass_glint_median", meta["pass_glint_median"])
        elif pass_id in medians:
            data.setdefault("pass_glint_median", medians[pass_id])
        view = record.get("view", "VIIRS_I")
        if view == "I":
            view = "VIIRS_I"
        bands = None
        if view in C.M7_SLSTR_VIEWS:
            bands = tuple(
                ThermalBand.from_rsr(cfg, data[b + "_um"], data[b + "_rsr"]) for b in ("S7", "F1")
            )
        elif view == "VIIRS_I":
            platform = record.get("platform")
            if platform not in tables:
                tables[platform] = viirs_tables(cfg, manifest.parent / "m01_lut", platform)
            bands = tables[platform]
        result = evaluate(cfg, data, view=view, bands=bands)
        path = folder / f"candidates_{i}.npz"
        np.savez_compressed(path, **result)
        decision = result["decision"]
        counts = {
            key: int(np.sum(decision == key))
            for key in ("confirmed", "needs_confirmation", "rejected")
        }
        journal.record(
            "m07",
            entered=decision.size,
            exited=decision.size - counts["rejected"],
            reason="physical_checks",
        )
        records.append(
            dict(
                granule_id=record["granule_id"],
                view=view,
                output_path=str(path.resolve()),
                incomplete=int(result["incomplete"].sum()),
                **counts,
            )
        )
    summary = {"status": "ok", "granules": records}
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    quality.set("m07", summary)
    return {"ok": True, "result": summary}
