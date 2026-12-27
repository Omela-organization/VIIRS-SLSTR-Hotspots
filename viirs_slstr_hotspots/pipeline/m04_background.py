"""M4: робастная оценка локального температурного фона.

HS-09: MM-оценка блочной регрессии, сито кандидатов.
HS-10: оконный фон (N_min, h, s_i, флаги), коррекция T11 (§5.5.3),
       края гранулы (§5.13).

NEW: scan-level robust filter — исключает строки с систематическим
     смещением (per-scan calibration drift, bow-tie residual), которые
     дают полосы и тысячи ложных кандидатов.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        del kwargs
        if args and callable(args[0]):
            return args[0]
        return lambda function: function

try:
    from scipy.stats import norm as _norm
except ImportError:
    class _NormApprox:
        @staticmethod
        def isf(p: float) -> float:
            p = min(max(float(p), 1e-300), 0.5)
            t = math.sqrt(-2.0 * math.log(p))
            return t - (math.log(t) + math.log(2.0 * math.pi)) / (2.0 * t)
    _norm = _NormApprox()


_C2 = 1.4387769e-2
_LAMBDA_MIR = 4.0e-6
_LAMBDA_TIR = 11.0e-6
_R_MID = 10.5

_EPS = 1e-10
_TUKEY_C = 4.685
_DEFAULT_N_MIN = 32
_DEFAULT_EPS0 = 1.0
_DEFAULT_SIEVE_MULT = 100.0
_DEFAULT_PIXEL_SHARE = 1.0 / 3.0
_DEFAULT_CROWDED_FRAC = 0.25
_DEFAULT_MAX_WINDOW = 31
_DEFAULT_REGRESSION_SUBSAMPLE = 64

# Scan-level filter defaults
_DEFAULT_SCAN_ROWS = 32            # VIIRS I-band: 32 строки на скан
_DEFAULT_SCAN_THRESHOLD_Z = 2.5    # 2.5 · MAD медиан
_DEFAULT_SCAN_MIN_ABS = 0.5        # абсолютный минимум (K)
_DEFAULT_SCAN_MIN_VALID_FRAC = 0.1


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


@njit(cache=True)
def _irls(x, y, scale, initial, max_iter, tol):
    """Tukey bisquare IRLS с фиксированным масштабом MAD."""
    beta = initial.copy()
    n, p = x.shape
    weights = np.ones(n, dtype=np.float64)
    if not np.isfinite(scale) or scale <= _EPS:
        scale = _EPS
    for _ in range(max_iter):
        for i in range(n):
            residual = y[i]
            for j in range(p):
                residual -= x[i, j] * beta[j]
            u = residual / (_TUKEY_C * scale)
            weights[i] = (1.0 - u * u) ** 2 if abs(u) < 1.0 else 0.0
        lhs = np.zeros((p, p), dtype=np.float64)
        rhs = np.zeros(p, dtype=np.float64)
        for i in range(n):
            wi = weights[i]
            if wi == 0.0:
                continue
            for a in range(p):
                rhs[a] += wi * x[i, a] * y[i]
                for b in range(p):
                    lhs[a, b] += wi * x[i, a] * x[i, b]
        for j in range(p):
            lhs[j, j] += 1e-10
        try:
            new_beta = np.linalg.solve(lhs, rhs)
        except Exception:
            break
        change = 0.0
        for j in range(p):
            change = max(change, abs(new_beta[j] - beta[j]))
        beta = new_beta
        if change <= tol:
            break
    return beta, weights


def _theil_sen(x, y, subsample):
    n = len(y)
    if subsample > 0 and n > subsample:
        idx = np.linspace(0, n - 1, subsample).astype(np.int64)
        x, y = x[idx], y[idx]
        n = len(y)
    slopes = []
    for i in range(n - 1):
        dx = x[i + 1:] - x[i]
        valid = np.abs(dx) > 1e-12
        if valid.any():
            slopes.extend(((y[i + 1:][valid] - y[i]) / dx[valid]).tolist())
    slope = float(np.median(slopes)) if slopes else 0.0
    intercept = float(np.median(y - slope * x))
    return np.array([intercept, slope], dtype=np.float64)


def _fit(x, y, max_iter, tol, subsample):
    good = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x = np.asarray(x[good], np.float64)
    y = np.asarray(y[good], np.float64)
    p = x.shape[1]
    if len(y) < max(8, 3 * p):
        return np.full(p, np.nan), np.zeros(len(y)), np.nan
    if p == 2:
        beta0 = _theil_sen(x[:, 1], y, subsample)
    elif p == 3:
        beta0 = np.linalg.lstsq(x, y, rcond=None)[0]
        scale0 = max(float(np.median(np.abs(y - np.median(y)))), 1e-4)
        for _ in range(12):
            residual = y - x @ beta0
            w = 1.0 / np.maximum(np.abs(residual), scale0 * 1e-3)
            lhs = x.T @ (w[:, None] * x)
            rhs = x.T @ (w * y)
            beta0 = np.linalg.solve(lhs + np.eye(p) * 1e-10, rhs)
    else:
        beta0 = np.linalg.lstsq(x, y, rcond=None)[0]
    initial_residual = y - x @ beta0
    scale = 1.4826 * np.median(np.abs(initial_residual - np.median(initial_residual)))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = max(float(np.std(initial_residual)) * 1e-3, 1e-4)
    beta, weights = _irls(x, y, scale, beta0, max_iter, tol)
    return beta, weights, float(scale)


def _block_estimate(t4, predictors, eligible, block, max_iter, tol, subsample):
    rows, cols = t4.shape
    bg = np.full(t4.shape, np.nan, np.float32)
    sigma = np.full(t4.shape, np.nan, np.float32)
    z = np.full(t4.shape, np.nan, np.float32)
    wmap = np.zeros(t4.shape, np.float32)
    beta_records = []
    for r0 in range(0, rows, block):
        for c0 in range(0, cols, block):
            rs = slice(r0, min(rows, r0 + block))
            cs = slice(c0, min(cols, c0 + block))
            yy = t4[rs, cs]
            xx = predictors[:, rs, cs]
            mask = eligible[rs, cs]
            valid = mask & np.isfinite(yy) & np.all(np.isfinite(xx), axis=0)
            n_valid = int(valid.sum())
            if n_valid < 12:
                continue
            coords = np.column_stack((np.ones(n_valid), xx[:, valid].T))
            beta, weights, scale = _fit(coords, yy[valid], max_iter, tol, subsample)
            if not np.all(np.isfinite(beta)) or not np.isfinite(scale):
                continue
            fit = beta[0] + np.sum(beta[1:, None, None] * xx, axis=0)
            bg[rs, cs] = fit
            sigma[rs, cs] = scale
            residual = yy - fit
            z[rs, cs] = residual / scale if scale > _EPS else np.nan
            local = wmap[rs, cs]
            local[valid] = weights
            wmap[rs, cs] = local
            beta_records.append([float(r0), float(c0), *map(float, beta), float(scale)])
    return bg, sigma, z, wmap, beta_records


def _detect_bad_scans(
    r_block: np.ndarray,
    eligible: np.ndarray,
    scan_rows: int = _DEFAULT_SCAN_ROWS,
    threshold_z: float = _DEFAULT_SCAN_THRESHOLD_Z,
    min_abs_threshold: float = _DEFAULT_SCAN_MIN_ABS,
    min_valid_fraction: float = _DEFAULT_SCAN_MIN_VALID_FRAC,
) -> np.ndarray:
    """Находит строки с систематическим смещением остатка (per-scan drift).

    Разбивает изображение на сканы по scan_rows строк (VIIRS I: 32).
    Для каждого скана считает median(r_block) по eligible-пикселям.
    Скан помечается «плохим», если |median − global_median| > max(
        threshold_z · global_MAD, min_abs_threshold).

    Возвращает 1-D bool-массив формы (rows,): True = строка исключается.
    При слишком малом числе валидных сканов (<3) возвращает all-False.
    """
    rows, cols = r_block.shape
    n_scans = int(math.ceil(rows / scan_rows))

    scan_medians = np.full(n_scans, np.nan, dtype=np.float64)
    for i in range(n_scans):
        r0 = i * scan_rows
        r1 = min((i + 1) * scan_rows, rows)
        block = r_block[r0:r1, :]
        elig_block = eligible[r0:r1, :]
        valid = block[np.isfinite(block) & elig_block]
        if valid.size == 0:
            continue
        if valid.size < min_valid_fraction * block.size:
            continue
        scan_medians[i] = float(np.median(valid))

    valid_medians = scan_medians[np.isfinite(scan_medians)]
    if valid_medians.size < 3:
        return np.zeros(rows, dtype=bool)

    global_med = float(np.median(valid_medians))
    global_mad = float(1.4826 * np.median(np.abs(valid_medians - global_med)))
    threshold = max(threshold_z * global_mad, min_abs_threshold)

    bad_scans = np.zeros(n_scans, dtype=bool)
    for i in range(n_scans):
        if not np.isfinite(scan_medians[i]):
            bad_scans[i] = True
            continue
        if abs(scan_medians[i] - global_med) > threshold:
            bad_scans[i] = True

    bad_rows = np.zeros(rows, dtype=bool)
    for i in range(n_scans):
        if bad_scans[i]:
            r0 = i * scan_rows
            r1 = min((i + 1) * scan_rows, rows)
            bad_rows[r0:r1] = True

    return bad_rows


def _nfa_thresholds(n_eligible, eps0, pixel_share, sieve_multiplier):
    if n_eligible <= 0:
        return 3.0, 4.97
    nfa_final = float(eps0) * float(pixel_share)
    nfa_sieve = nfa_final * float(sieve_multiplier)
    p_sieve = min(nfa_sieve / float(n_eligible), 0.5)
    p_final = min(nfa_final / float(n_eligible), 0.5)
    return float(_norm.isf(p_sieve)), float(_norm.isf(p_final))


def _candidate_sieve(t4, predictors, eligible, z_block, z_sieve):
    finite = (
        eligible & np.isfinite(t4)
        & np.all(np.isfinite(predictors), axis=0)
        & np.isfinite(z_block)
    )
    return finite & (z_block >= float(z_sieve))


def _planck_deriv_ratio(T_bg: float) -> float:
    lam4, lam11 = _LAMBDA_MIR, _LAMBDA_TIR
    x4 = _C2 / (lam4 * T_bg)
    x11 = _C2 / (lam11 * T_bg)
    if x4 > 50.0:
        term4 = math.exp(-x4)
    else:
        e4m1 = math.expm1(x4)
        term4 = (e4m1 + 1.0) / (e4m1 * e4m1)
    if x11 > 50.0:
        term11 = math.exp(min(x11, 700.0))
    else:
        e11m1 = math.expm1(x11)
        term11 = (e11m1 * e11m1) / (e11m1 + 1.0)
    return (lam11 / lam4) ** 6 * term4 * term11


def _gain_at_background(T_bg: float, r_mid: float = _R_MID) -> float:
    return _planck_deriv_ratio(T_bg) / r_mid


def _window_fit_for_candidate(
    t4, predictors, eligible, candidate, row, col,
    *, n_min, max_radius, max_iter, tol, subsample, crowded_fraction,
):
    rows, cols = t4.shape
    p = predictors.shape[0] + 1
    x_c = np.concatenate(([1.0], predictors[:, row, col].astype(np.float64)))
    if not np.all(np.isfinite(x_c)):
        return {"ok": False, "crowded": False, "reason": "bad_candidate_predictor"}

    last_cand_fraction = 0.0
    for radius in range(1, max_radius + 1):
        r0 = max(0, row - radius)
        r1 = min(rows, row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(cols, col + radius + 1)
        yy = t4[r0:r1, c0:c1]
        xx = predictors[:, r0:r1, c0:c1]
        mask = eligible[r0:r1, c0:c1]
        cand_local = candidate[r0:r1, c0:c1]
        valid = mask & np.isfinite(yy) & np.all(np.isfinite(xx), axis=0)
        n_valid = int(valid.sum())
        last_cand_fraction = (
            float((cand_local & valid).sum()) / n_valid if n_valid > 0 else 0.0
        )
        if n_valid < n_min:
            continue
        coords = np.column_stack((np.ones(n_valid), xx[:, valid].T))
        beta, weights, scale = _fit(coords, yy[valid], max_iter, tol, subsample)
        if not np.all(np.isfinite(beta)) or not np.isfinite(scale):
            return {"ok": False, "crowded": last_cand_fraction > crowded_fraction,
                    "reason": "fit_failed"}
        bg = float(x_c @ beta)
        r_value = float(t4[row, col] - bg)
        lhs = (coords.T * weights) @ coords + np.eye(p) * 1e-10
        try:
            inv_lhs = np.linalg.inv(lhs)
            h = float(x_c @ inv_lhs @ x_c)
        except Exception:
            h = float("nan")
            inv_lhs = None
        h = max(0.0, h) if np.isfinite(h) else 0.0
        s_i = float(scale * math.sqrt(1.0 + h))
        z_value = r_value / s_i if s_i > _EPS else float("inf")
        return {
            "ok": True, "bg": bg, "r": r_value, "h": h, "s_i": s_i,
            "z": z_value, "scale": float(scale), "radius": int(radius),
            "n_valid": n_valid, "crowded": last_cand_fraction > crowded_fraction,
            "beta": beta, "inv_lhs": inv_lhs,
        }
    return {"ok": False, "crowded": last_cand_fraction > crowded_fraction,
            "reason": "not_enough_valid_pixels"}


def _correct_t11_two_iterations(
    t4_val, t11_obs, x_c_base, t11_pred_idx,
    beta, inv_lhs, scale, r_initial, r_mid=_R_MID,
):
    t11_c = float(t11_obs)
    r_c = float(r_initial)
    bg_c = float("nan")
    h_c = float("nan")
    s_i_c = float("nan")
    z_c = float("nan")

    if t11_pred_idx < 0:
        gain = _gain_at_background(t11_c, r_mid)
        t11_c -= gain * max(r_c, 0.0)
        return (t11_c, float("nan"), float("nan"),
                float("nan"), float("nan"), float("nan"))

    for _ in range(2):
        if r_c <= 0.0:
            break
        gain = _gain_at_background(t11_c, r_mid)
        t11_c -= gain * r_c
        x_c_mod = x_c_base.copy()
        x_c_mod[t11_pred_idx + 1] = t11_c
        bg_c = float(x_c_mod @ beta)
        r_c = float(t4_val - bg_c)
        if inv_lhs is not None:
            h_c = float(x_c_mod @ inv_lhs @ x_c_mod)
            h_c = max(0.0, h_c) if math.isfinite(h_c) else 0.0
        else:
            h_c = 0.0
        s_i_c = float(scale * math.sqrt(1.0 + h_c))
        z_c = float(r_c / s_i_c) if s_i_c > _EPS else float("inf")

    return t11_c, bg_c, r_c, h_c, s_i_c, z_c


def _apply_window_background(
    t4, predictors, eligible, candidate,
    background_block, r_block, z_block,
    *, n_min, max_window, max_iter, tol, subsample, crowded_fraction,
    t11, t11_pred_idx, z_significant, r_mid,
):
    bg_window = background_block.copy()
    r_window = r_block.copy()
    z_window = z_block.copy()

    h_map = np.full(t4.shape, np.nan, np.float32)
    s_i_map = np.full(t4.shape, np.nan, np.float32)
    bg_undefined = np.zeros(t4.shape, dtype=bool)
    crowded_window = np.zeros(t4.shape, dtype=bool)
    t11_corrected_mask = np.zeros(t4.shape, dtype=bool)
    t11_corrected = np.asarray(t11, dtype=np.float32).copy() if t11 is not None else None

    max_radius = max(1, int(max_window) // 2)
    for row, col in np.argwhere(candidate):
        row_i, col_i = int(row), int(col)
        fit = _window_fit_for_candidate(
            t4=t4, predictors=predictors, eligible=eligible, candidate=candidate,
            row=row_i, col=col_i,
            n_min=n_min, max_radius=max_radius,
            max_iter=max_iter, tol=tol,
            subsample=subsample, crowded_fraction=crowded_fraction,
        )
        if not fit.get("ok"):
            bg_undefined[row_i, col_i] = True
            crowded_window[row_i, col_i] = bool(fit.get("crowded", False))
            r_window[row_i, col_i] = np.nan
            z_window[row_i, col_i] = np.nan
            h_map[row_i, col_i] = np.nan
            s_i_map[row_i, col_i] = np.nan
            continue

        bg_window[row_i, col_i] = np.float32(fit["bg"])
        r_window[row_i, col_i] = np.float32(fit["r"])
        z_window[row_i, col_i] = np.float32(fit["z"])
        h_map[row_i, col_i] = np.float32(fit["h"])
        s_i_map[row_i, col_i] = np.float32(fit["s_i"])
        crowded_window[row_i, col_i] = bool(fit.get("crowded", False))

        if (
            t11 is not None
            and t11_corrected is not None
            and np.isfinite(t11[row_i, col_i])
            and np.isfinite(fit["z"])
            and fit["z"] >= float(z_significant)
        ):
            x_c_base = np.concatenate(
                ([1.0], predictors[:, row_i, col_i].astype(np.float64))
            )
            t11_c, bg_c, r_c, h_c, s_i_c, z_c = _correct_t11_two_iterations(
                t4_val=float(t4[row_i, col_i]),
                t11_obs=float(t11[row_i, col_i]),
                x_c_base=x_c_base,
                t11_pred_idx=t11_pred_idx,
                beta=fit["beta"],
                inv_lhs=fit["inv_lhs"],
                scale=fit["scale"],
                r_initial=fit["r"],
                r_mid=r_mid,
            )
            t11_corrected[row_i, col_i] = np.float32(t11_c)
            t11_corrected_mask[row_i, col_i] = True

            if t11_pred_idx >= 0 and math.isfinite(bg_c):
                bg_window[row_i, col_i] = np.float32(bg_c)
                r_window[row_i, col_i] = np.float32(r_c)
                z_window[row_i, col_i] = np.float32(z_c)
                h_map[row_i, col_i] = np.float32(h_c)
                s_i_map[row_i, col_i] = np.float32(s_i_c)

    return {
        "background_window": bg_window.astype(np.float32),
        "r_win": r_window.astype(np.float32),
        "z_window": z_window.astype(np.float32),
        "h": h_map.astype(np.float32),
        "s_i": s_i_map.astype(np.float32),
        "bg_undefined": bg_undefined,
        "crowded_window": crowded_window,
        "t11_corrected": t11_corrected,
        "t11_corrected_mask": t11_corrected_mask,
    }


def estimate_background(
    t4, predictors, eligible,
    *, block_size=None, max_iter=10, tol=0.01,
    subsample=_DEFAULT_REGRESSION_SUBSAMPLE,
    n_min=_DEFAULT_N_MIN, max_window=_DEFAULT_MAX_WINDOW,
    eps0=_DEFAULT_EPS0, pixel_share=_DEFAULT_PIXEL_SHARE,
    sieve_multiplier=_DEFAULT_SIEVE_MULT,
    crowded_fraction=_DEFAULT_CROWDED_FRAC,
    t11=None, t11_pred_idx=-1, r_mid=_R_MID,
    z_significant_override=None,
    scan_filter: bool = True,
    scan_rows: int = _DEFAULT_SCAN_ROWS,
    scan_threshold_z: float = _DEFAULT_SCAN_THRESHOLD_Z,
    scan_min_abs: float = _DEFAULT_SCAN_MIN_ABS,
):
    t4 = np.asarray(t4, dtype=np.float32)
    predictors = np.asarray(predictors, dtype=np.float32)
    if predictors.ndim == 2:
        predictors = predictors[None, ...]
    eligible = np.asarray(eligible, dtype=bool)
    if t4.ndim != 2 or predictors.shape[1:] != t4.shape or eligible.shape != t4.shape:
        raise ValueError("T4, признаки и маска должны иметь одинаковую 2-D форму")
    if t11 is not None:
        t11 = np.asarray(t11, dtype=np.float32)
        if t11.shape != t4.shape:
            raise ValueError("T11 должен иметь ту же форму, что и T4")
    if block_size is None:
        block_size = int(np.clip(round(math.sqrt(t4.size / 256)), 32, 256))
    block_size = max(8, int(block_size))
    n_min = max(8, int(n_min))
    max_window = max(3, int(max_window))

    n_eligible = int(eligible.sum())
    z_sieve, z_significant = _nfa_thresholds(n_eligible, eps0, pixel_share, sieve_multiplier)
    if z_significant_override is not None:
        z_significant = float(z_significant_override)

    bg_block, sigma, z_block, weights, betas = _block_estimate(
        t4, predictors, eligible, block_size, max_iter, tol, subsample
    )
    r_block = np.where(eligible & np.isfinite(bg_block), t4 - bg_block, np.nan)

    # === NEW: Scan-level robust filter ===
    bad_scan_rows = np.zeros(t4.shape[0], dtype=bool)
    if scan_filter:
        bad_scan_rows = _detect_bad_scans(
            r_block=r_block,
            eligible=eligible,
            scan_rows=scan_rows,
            threshold_z=scan_threshold_z,
            min_abs_threshold=scan_min_abs,
        )
        if bad_scan_rows.any():
            eligible = eligible & ~bad_scan_rows[:, None]
            r_block = np.where(eligible & np.isfinite(bg_block), t4 - bg_block, np.nan)
            z_block = np.where(
                eligible & np.isfinite(sigma) & (sigma > _EPS),
                r_block / sigma, np.nan,
            )
            weights = weights.copy()
            weights[bad_scan_rows, :] = 0.0
            # Recompute NFA with reduced eligible
            n_eligible = int(eligible.sum())
            z_sieve, z_significant = _nfa_thresholds(
                n_eligible, eps0, pixel_share, sieve_multiplier
            )
            if z_significant_override is not None:
                z_significant = float(z_significant_override)

    candidate = _candidate_sieve(t4, predictors, eligible, z_block, z_sieve)

    window = _apply_window_background(
        t4=t4, predictors=predictors, eligible=eligible, candidate=candidate,
        background_block=bg_block, r_block=r_block.astype(np.float32),
        z_block=z_block,
        n_min=n_min, max_window=max_window, max_iter=max_iter, tol=tol,
        subsample=subsample, crowded_fraction=crowded_fraction,
        t11=t11, t11_pred_idx=t11_pred_idx,
        z_significant=z_significant, r_mid=r_mid,
    )

    return {
        "background": bg_block.astype(np.float32),
        "background_window": window["background_window"],
        "r_block": r_block.astype(np.float32),
        "r_win": window["r_win"],
        "sigma": sigma.astype(np.float32),
        "z": z_block.astype(np.float32),
        "z_window": window["z_window"],
        "weights": weights.astype(np.float32),
        "h": window["h"],
        "s_i": window["s_i"],
        "bg_undefined": window["bg_undefined"],
        "crowded_window": window["crowded_window"],
        "candidate": candidate,
        "betas": betas,
        "t11_corrected": window["t11_corrected"],
        "t11_corrected_mask": window["t11_corrected_mask"],
        "z_sieve": z_sieve,
        "z_significant": z_significant,
        "bad_scan_rows": bad_scan_rows,
    }


def _load_npz(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except Exception:
        return None
    return result if math.isfinite(result) else None


def run(cfg, inputs, outputs, journal, quality):
    start = time.perf_counter()
    m03_path = inputs.get("m03")
    if m03_path is None or not m03_path.is_file():
        raise ValueError("M4 не получил метаданные M3")
    m03_meta = json.loads(m03_path.read_text(encoding="utf-8"))
    m3 = {str(g["granule_id"]): g for g in m03_meta.get("granules", []) if "granule_id" in g}

    out_json = next(iter(outputs.values()))
    run_dir = out_json.parent
    out_dir = run_dir / "m04"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_compute = getattr(cfg, "compute", None)
    cfg_algorithm = getattr(cfg, "algorithm", None)

    max_iter = int(getattr(cfg_compute, "irls_max_iter", 10))
    tol = float(getattr(cfg_compute, "irls_tol", 0.01))
    subsample = int(getattr(cfg_compute, "regression_subsample", _DEFAULT_REGRESSION_SUBSAMPLE))

    eps0 = float(getattr(cfg_algorithm, "eps0", _DEFAULT_EPS0))
    sieve_multiplier = float(getattr(cfg_algorithm, "sieve_multiplier", _DEFAULT_SIEVE_MULT))
    crowded_fraction = float(getattr(cfg_algorithm, "crowded_window_frac", _DEFAULT_CROWDED_FRAC))
    test_shares = getattr(cfg_algorithm, "test_shares", None)
    pixel_share = float(getattr(test_shares, "pixel", _DEFAULT_PIXEL_SHARE))

    # NEW: scan filter params from config, with defaults
    scan_rows = int(getattr(cfg_algorithm, "scan_rows", _DEFAULT_SCAN_ROWS))
    scan_threshold_z = float(getattr(cfg_algorithm, "scan_threshold_z", _DEFAULT_SCAN_THRESHOLD_Z))
    scan_min_abs = float(getattr(cfg_algorithm, "scan_min_abs", _DEFAULT_SCAN_MIN_ABS))
    scan_filter_enabled = bool(getattr(cfg_algorithm, "scan_filter", True))

    records: list[dict[str, Any]] = []
    total_candidates = total_bg_undef = total_crowded = total_t11_corr = 0
    total_bad_scan_rows = 0
    total_rows = 0

    for gid, granule in m3.items():
        if granule.get("error_code"):
            records.append({"granule_id": gid, "error_code": granule["error_code"]})
            continue

        m01_path = _resolve_path(granule.get("m01_path"), run_dir)
        mask_path = _resolve_path(granule.get("mask_path"), run_dir)
        surf_path = _resolve_path(granule.get("output_path"), run_dir)

        source = _load_npz(m01_path)
        masks = _load_npz(mask_path)
        surf = _load_npz(surf_path)
        view = str(granule.get("view", "I")).upper()

        if not source or not masks:
            records.append({
                "granule_id": gid,
                "error_code": "MISSING_INPUT_NPZ",
                "message": f"m01={m01_path}, mask={mask_path}",
            })
            continue

        if view == "M":
            t4 = source.get("I04_bt_on_M")
            m13 = source.get("M13_bt")
            m15 = source.get("M15_bt")
            t11 = m15
            t11_pred_idx = 1
            predictors_list = [m13, m15]
            eligible_fresh = np.asarray(masks.get("background_m", masks["background"]), bool)
            if t4 is None or m13 is None or m15 is None:
                records.append({
                    "granule_id": gid,
                    "error_code": "MISSING_M_BANDS",
                    "message": "M-сетка не содержит I04_bt_on_M / M13_bt / M15_bt",
                })
                continue
        else:
            t4 = source.get("I04_bt")
            i05 = source.get("I05_bt")
            m13_on_i = source.get("M13_bt_on_I")
            t11 = i05
            if m13_on_i is not None:
                predictors_list = [m13_on_i]
                t11_pred_idx = -1
            else:
                predictors_list = [i05]
                t11_pred_idx = 0
            eligible_fresh = np.asarray(masks["background"], bool)

        if t4 is None or any(p is None for p in predictors_list):
            records.append({
                "granule_id": gid,
                "error_code": "MISSING_I_BANDS",
                "message": "отсутствуют T4 или признак для фона",
            })
            continue

        # NEW: eligible = fresh M2.background ∩ M3.background_clear (NOT override)
        bg_clear = surf.get("background_clear")
        if bg_clear is not None and bg_clear.shape == eligible_fresh.shape:
            eligible = eligible_fresh & np.asarray(bg_clear, dtype=bool)
        else:
            eligible = eligible_fresh

        predictors = np.stack(predictors_list) if len(predictors_list) > 1 else predictors_list[0]
        max_window = int(getattr(
            cfg_algorithm,
            "max_window_viirs_m" if view == "M" else "max_window_viirs_i",
            _DEFAULT_MAX_WINDOW,
        ))

        result = estimate_background(
            t4=t4, predictors=predictors, eligible=eligible,
            block_size=None, max_iter=max_iter, tol=tol,
            subsample=subsample, n_min=_DEFAULT_N_MIN, max_window=max_window,
            eps0=eps0, pixel_share=pixel_share,
            sieve_multiplier=sieve_multiplier,
            crowded_fraction=crowded_fraction,
            t11=t11, t11_pred_idx=t11_pred_idx, r_mid=_R_MID,
            scan_filter=scan_filter_enabled,
            scan_rows=scan_rows,
            scan_threshold_z=scan_threshold_z,
            scan_min_abs=scan_min_abs,
        )

        path = out_dir / f"m04_{gid}.npz"
        arrays = {
            "background_block": result["background"],
            "background_window": result["background_window"],
            "r_block": result["r_block"],
            "r_win": result["r_win"],
            "sigma": result["sigma"],
            "z": result["z"],
            "z_window": result["z_window"],
            "weights": result["weights"],
            "h": result["h"],
            "s_i": result["s_i"],
            "bg_undefined": result["bg_undefined"],
            "crowded_window": result["crowded_window"],
            "candidate": result["candidate"],
            "t11_corrected_mask": result["t11_corrected_mask"],
            "T4": t4.astype(np.float32),
            "bad_scan_rows": result["bad_scan_rows"],
        }
        if result["t11_corrected"] is not None:
            arrays["t11_corrected"] = result["t11_corrected"]
        np.savez_compressed(path, **arrays)

        cand = result["candidate"]
        valid = cand & np.isfinite(result["r_win"])
        n_candidates = int(cand.sum())
        n_background = int(valid.sum())
        n_bg_undef = int((cand & result["bg_undefined"]).sum())
        n_crowded = int((cand & result["crowded_window"]).sum())
        n_t11_corr = int((cand & result["t11_corrected_mask"]).sum())
        n_bad_scan = int(result["bad_scan_rows"].sum())
        n_rows = int(t4.shape[0])

        total_candidates += n_candidates
        total_bg_undef += n_bg_undef
        total_crowded += n_crowded
        total_t11_corr += n_t11_corr
        total_bad_scan_rows += n_bad_scan
        total_rows += n_rows

        mad_res = None
        if valid.any():
            rv = result["r_win"][valid]
            mad_res = float(1.4826 * np.median(np.abs(rv - np.median(rv))))
        mad_t4 = None
        if eligible.any():
            tv = t4[eligible]
            mad_t4 = float(1.4826 * np.median(np.abs(tv - np.median(tv))))

        z11_arr = surf.get("z11")
        z11_avail = bool(z11_arr is not None and np.isfinite(z11_arr).any())

        records.append({
            "granule_id": gid,
            "output_path": str(path),
            "view": view,
            "n_candidates": n_candidates,
            "n_background": n_background,
            "bg_undefined_fraction": n_bg_undef / n_candidates if n_candidates else 0.0,
            "crowded_window_fraction": n_crowded / n_candidates if n_candidates else 0.0,
            "n_t11_corrected": n_t11_corr,
            "n_bad_scan_rows": n_bad_scan,
            "bad_scan_fraction": n_bad_scan / n_rows if n_rows else 0.0,
            "z_sieve": _safe_float(result["z_sieve"]),
            "z_significant": _safe_float(result["z_significant"]),
            "r_mid": _R_MID,
            "blocks": result["betas"],
            "mad_residual_to_t4": (
                mad_res / mad_t4 if mad_res is not None and mad_t4 and mad_t4 > 0 else None
            ),
            "z11_available": z11_avail,
        })

        if hasattr(journal, "record"):
            journal.record("m04", entered=int(eligible.sum()),
                           exited=int(valid.sum()), reason="background")

    n_ok = sum(1 for r in records if not r.get("error_code"))
    if n_ok == 0:
        raise ValueError("M4: ни одна гранула не обработана")

    elapsed = time.perf_counter() - start
    meta = _sanitize_json({
        "status": "ok",
        "granules_succeeded": n_ok,
        "granules": records,
        "elapsed_seconds": elapsed,
        "bg_undefined_fraction": _safe_float(
            total_bg_undef / total_candidates if total_candidates else 0.0
        ),
        "crowded_window_fraction": _safe_float(
            total_crowded / total_candidates if total_candidates else 0.0
        ),
        "t11_corrected_fraction": _safe_float(
            total_t11_corr / total_candidates if total_candidates else 0.0
        ),
        "bad_scan_rows_fraction": _safe_float(
            total_bad_scan_rows / total_rows if total_rows else 0.0
        ),
    })
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    quality.set("m04", _sanitize_json({"ok": True, "granules": n_ok, "elapsed_seconds": elapsed}))
    return {"ok": True, "result": meta}