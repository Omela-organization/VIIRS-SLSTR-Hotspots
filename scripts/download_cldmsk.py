"""Скачать CLDMSK L2 для всех уже имеющихся L1B гранул в data/l1b_cache.

Ищет CLDMSK_L2_VIIRS_NOAA20 / NOAA21 / SNPP по дате, времени и платформе
уже скачанных IMG-гранул. Складывает в data/l1b_cache/CLDMSK/.

Запуск:
    python scripts/download_cldmsk.py
    python scripts/download_cldmsk.py --l1b-dir data/l1b_cache --bbox 130 42 140 49
"""
from __future__ import annotations

import argparse
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

import earthaccess


# Short names для NASA Earthdata — по платформам
# (первый — основной, дальше — legacy/альтернативы)
CLDMSK_SHORT_NAMES: dict[str, list[str]] = {
    "NOAA20": ["CLDMSK_L2_VIIRS_NOAA20", "VJ102CLDM"],
    "NOAA21": ["CLDMSK_L2_VIIRS_NOAA21", "VJ202CLDM"],
    "SNPP":   ["CLDMSK_L2_VIIRS_SNPP",   "VNP02CLDM"],
}


def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logging.getLogger("earthaccess").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    return logging.getLogger("download_cldmsk")


def parse_granule(granule_id: str) -> tuple[str | None, datetime | None]:
    """VJ102IMG.A2024183.0212.021.xxx → (NOAA20, 2024-07-01 02:12 UTC)."""
    m = re.search(r"\.A(\d{4})(\d{3})\.(\d{4})\.", granule_id)
    if not m:
        return None, None
    year = int(m.group(1))
    doy = int(m.group(2))
    hhmm = int(m.group(3))
    base = datetime(year, 1, 1) + timedelta(days=doy - 1)
    t = base.replace(hour=hhmm // 100, minute=hhmm % 100)

    prefix = granule_id.split(".")[0].upper()
    if prefix.startswith("VJ1") or prefix.startswith("VNP0") and "J1" in prefix:
        platform = "NOAA20"
    elif prefix.startswith("VJ2"):
        platform = "NOAA21"
    elif prefix.startswith("VNP"):
        platform = "SNPP"
    else:
        platform = None
    return platform, t


def find_existing_l1b(l1b_dir: Path) -> list[str]:
    """Найти уже скачанные IMG-гранулы (anchor для CLDMSK)."""
    granules: set[str] = set()
    for pattern in ("V*02IMG*.nc", "*02IMG*.nc"):
        for p in l1b_dir.rglob(pattern):
            granules.add(p.stem)
    return sorted(granules)


def search_cldmsk(
    platform: str,
    t: datetime,
    bbox: tuple[float, float, float, float],
    log: logging.Logger,
):
    """Пробует short_names по очереди; возвращает (short_name, results)."""
    # ±15 мин — CLDMSK может начинаться чуть раньше/позже L1B
    t0 = (t - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (t + timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")

    for short_name in CLDMSK_SHORT_NAMES.get(platform, []):
        try:
            res = earthaccess.search_data(
                short_name=short_name,
                bounding_box=bbox,
                temporal=(t0, t1),
            )
            if res:
                log.info("  short_name=%s → %d файл(ов)", short_name, len(res))
                return short_name, res
            log.debug("  short_name=%s → 0", short_name)
        except Exception as exc:
            log.debug("  short_name=%s error: %s", short_name, exc)
    return None, []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1b-dir", default="data/l1b_cache",
                    help="Корень кэша L1B (по умолчанию data/l1b_cache)")
    ap.add_argument("--bbox", nargs=4, type=float,
                    default=[130.0, 42.0, 140.0, 49.0],
                    metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
                    help="AOI (Приморский край по умолчанию)")
    args = ap.parse_args()

    log = setup_logging()
    l1b_dir = Path(args.l1b_dir)
    if not l1b_dir.exists():
        raise FileNotFoundError(f"l1b_dir не существует: {l1b_dir}")

    bbox = tuple(args.bbox)

    # Логин (netrc / env / интерактивный)
    try:
        earthaccess.login(strategy="netrc")
        log.info("Earthdata login: netrc")
    except Exception:
        try:
            earthaccess.login(strategy="environment")
            log.info("Earthdata login: environment")
        except Exception:
            log.info("Earthdata login: интерактивный (введите логин/пароль)")
            earthaccess.login()

    granules = find_existing_l1b(l1b_dir)
    log.info("Найдено IMG-гранул в %s: %d", l1b_dir, len(granules))

    if not granules:
        log.warning("Нет IMG-гранул — нечего скачивать. Сначала M0.")
        return

    pairs: set[tuple[str, datetime]] = set()
    for gid in granules:
        platform, t = parse_granule(gid)
        if platform and t:
            pairs.add((platform, t))

    log.info("Уникальных (platform, time): %d", len(pairs))
    for platform, t in sorted(pairs)[:5]:
        log.info("  %s %s", platform, t.isoformat())
    if len(pairs) > 5:
        log.info("  ... и ещё %d", len(pairs) - 5)

    out_dir = l1b_dir / "CLDMSK"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0
    no_results = 0
    for platform, t in sorted(pairs):
        log.info("Ищу CLDMSK: %s %s", platform, t.isoformat())
        short_name, results = search_cldmsk(platform, t, bbox, log)
        if not results:
            log.warning("  CLDMSK не найдено для %s %s", platform, t.isoformat())
            no_results += 1
            continue
        try:
            downloaded = earthaccess.download(results, str(out_dir))
            n = len(downloaded or [])
            total_downloaded += n
            log.info("  скачано: %d файл(ов) → %s", n, out_dir)
        except Exception as exc:
            log.exception("  ошибка скачивания: %s", exc)

    log.info("=" * 60)
    log.info("Итого:")
    log.info("  скачано: %d", total_downloaded)
    log.info("  не найдено: %d", no_results)
    log.info("  папка: %s", out_dir)
    log.info("=" * 60)

    files = sorted(out_dir.glob("*.nc"))
    log.info("Файлов в %s: %d", out_dir, len(files))
    for p in files[:10]:
        log.info("  %s (%.1f MB)", p.name, p.stat().st_size / 1e6)
    if len(files) > 10:
        log.info("  ... и ещё %d", len(files) - 10)


if __name__ == "__main__":
    main()