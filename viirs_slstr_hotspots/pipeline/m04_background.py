"""M4: робастная оценка локального температурного фона."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
try:
    from numba import njit
except ImportError:  # Keep the module usable in lightweight installs.
    def njit(*args, **kwargs):
        del kwargs
        if args and callable(args[0]):
            return args[0]
        return lambda function: function


@njit(cache=True)
def _irls(x: np.ndarray, y: np.ndarray, scale: float, initial: np.ndarray,
          max_iter: int, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Tukey bisquare IRLS with fixed MAD scale."""
    beta = initial.copy()
    n, p = x.shape
    weights = np.ones(n, dtype=np.float64)
    c = 4.685
    for _ in range(max_iter):
        for i in range(n):
            residual = y[i]
            for j in range(p):
                residual -= x[i, j] * beta[j]
            u = residual / (c * scale)
            weights[i] = (1.0 - u * u) ** 2 if abs(u) < 1.0 else 0.0
        lhs = np.zeros((p, p), dtype=np.float64)
        rhs = np.zeros(p, dtype=np.float64)
        for i in range(n):
            for a in range(p):
                rhs[a] += weights[i] * x[i, a] * y[i]
                for b in range(p):
                    lhs[a, b] += weights[i] * x[i, a] * x[i, b]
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


def _theil_sen(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic subsampled Theil-Sen initial estimate for one predictor."""
    n = len(y)
    if n > 256:
        idx = np.linspace(0, n - 1, 256).astype(np.int64)
        x, y = x[idx], y[idx]
        n = len(y)
    slopes = []
    for i in range(n - 1):
        dx = x[i + 1:] - x[i]
        valid = np.abs(dx) > 1e-12
        if valid.any():
            slopes.extend(((y[i + 1:][valid] - y[i]) / dx[valid]).tolist())
    slope = float(np.median(slopes)) if slopes else 0.0
    return np.array([float(np.median(y - slope * x)), slope], dtype=np.float64)


def _fit(x: np.ndarray, y: np.ndarray, max_iter: int, tol: float):
    good = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x, y = np.asarray(x[good], np.float64), np.asarray(y[good], np.float64)
    p = x.shape[1]
    if len(y) < max(8, 3 * p):
        return np.full(p, np.nan), np.zeros(len(y)), np.nan
    if p == 2:
        beta0 = _theil_sen(x[:, 1], y)
    elif p == 3:
        # L1-IRLS start: iteratively reweighted least squares with 1/|r| weights.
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
    return beta, weights, scale


def _block_estimate(t4: np.ndarray, predictors: np.ndarray, eligible: np.ndarray,
                    block: int, max_iter: int, tol: float):
    rows, cols = t4.shape
    bg = np.full(t4.shape, np.nan, np.float32)
    sigma = np.full(t4.shape, np.nan, np.float32)
    z = np.full(t4.shape, np.nan, np.float32)
    wmap = np.zeros(t4.shape, np.float32)
    beta_records = []
    for r0 in range(0, rows, block):
        for c0 in range(0, cols, block):
            rs, cs = slice(r0, min(rows, r0 + block)), slice(c0, min(cols, c0 + block))
            yy, xx, mask = t4[rs, cs], predictors[:, rs, cs], eligible[rs, cs]
            valid = mask & np.isfinite(yy) & np.all(np.isfinite(xx), axis=0)
            if valid.sum() < 12:
                continue
            coords = np.column_stack((np.ones(valid.sum()), xx[:, valid].T))
            beta, weights, scale = _fit(coords, yy[valid], max_iter, tol)
            if not np.all(np.isfinite(beta)):
                continue
            fit = beta[0] + np.sum(beta[1:, None, None] * xx, axis=0)
            bg[rs, cs] = fit
            sigma[rs, cs] = scale
            residual = yy - fit
            z[rs, cs] = residual / scale
            local = wmap[rs, cs]
            local[valid] = weights
            wmap[rs, cs] = local
            beta_records.append([r0, c0, *map(float, beta), float(scale)])
    return bg, sigma, z, wmap, beta_records


def estimate_background(t4: np.ndarray, predictors: np.ndarray, eligible: np.ndarray,
                        *, block_size: int | None = None, max_iter: int = 10,
                        tol: float = 0.01):
    """Estimate block background and robust residual products for a 2-D grid."""
    t4 = np.asarray(t4, dtype=np.float32)
    predictors = np.asarray(predictors, dtype=np.float32)
    if predictors.ndim == 2:
        predictors = predictors[None, ...]
    eligible = np.asarray(eligible, dtype=bool)
    if t4.ndim != 2 or predictors.shape[1:] != t4.shape or eligible.shape != t4.shape:
        raise ValueError("T4, признаки и маска должны иметь одинаковую 2-D форму")
    if block_size is None:
        # Robust block-size selection from scene dimensions and available sample count.
        block_size = int(np.clip(round(np.sqrt(t4.size / 256)), 32, 256))
    block_size = max(8, int(block_size))
    bg, sigma, z, weights, betas = _block_estimate(
        t4, predictors, eligible, block_size, max_iter, tol
    )
    residual = np.where(eligible & np.isfinite(bg), t4 - bg, np.nan)
    return {"background": bg, "r_block": residual.astype(np.float32),
            "sigma": sigma, "z": z, "weights": weights,
            "betas": betas}


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def run(cfg, inputs, outputs, journal, quality):
    start = time.perf_counter()
    m03_path = inputs.get("m03")
    if m03_path is None or not m03_path.is_file():
        raise ValueError("M4 не получил метаданные M3")
    m03_meta = json.loads(m03_path.read_text(encoding="utf-8"))
    m3 = {str(g["granule_id"]): g for g in m03_meta.get("granules", [])}
    out_json = next(iter(outputs.values()))
    out_dir = out_json.parent / "m04"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    cfg_compute = getattr(cfg, "compute", None)
    cfg_algorithm = getattr(cfg, "algorithm", None)
    max_iter = int(getattr(cfg_compute, "irls_max_iter", 10))
    tol = float(getattr(cfg_compute, "irls_tol", .01))
    block = None
    for gid, granule in m3.items():
        source = _load_npz(Path(granule["m01_path"]))
        masks = _load_npz(Path(granule["mask_path"]))
        surf = _load_npz(Path(granule["output_path"]))
        view = str(granule.get("view", "I")).upper()
        if view == "M":
            t4 = source.get("I04_bt_on_M")
            predictor = source.get("M13_bt")
            predictor2 = source.get("M15_bt")
            candidate = np.asarray(masks.get("background_m", masks["background"]), bool)
            if t4 is None or predictor is None:
                raise ValueError(f"{gid}: M-сетка не содержит нужных полей M1")
        else:
            t4 = source["I04_bt"]
            predictor = source.get("M13_bt_on_I", source.get("I05_bt"))
            predictor2 = None
            candidate = np.asarray(masks["background"], bool)
        predictors = np.stack((predictor, predictor2)) if predictor2 is not None else predictor
        result = estimate_background(t4, predictors, candidate, block_size=block,
                                     max_iter=max_iter, tol=tol)
        # Local window background is a robust median of block residuals, preserving the block model.
        win = int(getattr(cfg_algorithm,
                          "max_window_viirs_m" if view == "M" else "max_window_viirs_i", 21 if view == "M" else 31))
        from scipy.ndimage import median_filter
        local = median_filter(result["r_block"], size=win, mode="nearest")
        r_win = result["r_block"] - local
        path = out_dir / f"m04_{gid}.npz"
        np.savez_compressed(path, background_block=result["background"],
            background_window=(result["background"] + local).astype(np.float32),
            r_block=result["r_block"], r_win=r_win.astype(np.float32),
            sigma=result["sigma"], h=result["weights"], z=result["z"],
            T4=t4.astype(np.float32), candidate=candidate)
        valid = candidate & np.isfinite(result["r_block"])
        mad_res = float(1.4826 * np.median(np.abs(result["r_block"][valid] - np.median(result["r_block"][valid])))) if valid.any() else None
        mad_t4 = float(1.4826 * np.median(np.abs(t4[candidate] - np.median(t4[candidate])))) if candidate.any() else None
        records.append({"granule_id": gid, "output_path": str(path),
            "n_background": int(valid.sum()), "blocks": result["betas"],
            "mad_residual_to_t4": (mad_res / mad_t4 if mad_res is not None and mad_t4 and mad_t4 > 0 else None),
            "z11_available": bool(np.isfinite(surf.get("z11", np.array([np.nan]))).any())})
        if hasattr(journal, "record"):
            journal.record("m04", entered=int(candidate.sum()), exited=int(valid.sum()), reason="background")
    elapsed = time.perf_counter() - start
    meta = {"status": "ok", "granules": records, "elapsed_seconds": elapsed}
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    quality.set("m04", {"ok": True, "granules": len(records), "elapsed_seconds": elapsed})
    return {"ok": True, "result": meta}
