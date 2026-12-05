"""Скачивает ОДНУ пару L1B (IMG+MOD+GEO) для демо/теста HS-05.

Результат: data/test_sets/l1b_single/ (~1.5–2 ГБ, 4 файла).
Пропускает, если все 4 продукта уже на месте.

Запуск:
    python scripts/download_l1b_fixture.py
    python scripts/download_l1b_fixture.py --aoi 130.2 42.3 131.8 43.2 \
        --start 2024-06-16T00:00:00Z --end 2024-06-17T00:00:00Z
"""
from __future__ import annotations

import argparse
from pathlib import Path

import earthaccess

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "test_sets" / "l1b_single"
PRODUCTS = ("VJ102IMG", "VJ103IMG", "VJ102MOD", "VJ103MOD")


def already_downloaded() -> bool:
    return all(list(OUT_DIR.glob(f"{p}*.h5")) for p in PRODUCTS)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--aoi", nargs=4, type=float,
                   default=[130.2, 42.3, 131.8, 43.2])
    p.add_argument("--start", default="2024-06-16T00:00:00Z")
    p.add_argument("--end",   default="2024-06-17T00:00:00Z")
    p.add_argument("--force", action="store_true",
                   help="перекачать даже если файлы есть")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if already_downloaded() and not args.force:
        print(f"[skip] {OUT_DIR} уже содержит 4 продукта. Ничего не делаю.")
        return 0

    earthaccess.login(strategy="interactive")
    aoi = tuple(args.aoi)
    print(f"[fixture] AOI={aoi}, окно={args.start}..{args.end}")

    for short_name in PRODUCTS:
        print(f"\n[{short_name}] поиск...")
        found = earthaccess.search_data(
            short_name=short_name,
            bounding_box=aoi,
            temporal=(args.start, args.end),
            count=1,
        )
        if not found:
            print("  ничего не найдено. Расширьте окно/AOI.")
            continue
        print(f"  скачиваю: {found[0].data_links()[0].split('/')[-1]}")
        earthaccess.download(found, str(OUT_DIR))

    print("\n=== Итог ===")
    for f in sorted(OUT_DIR.glob("*.h5")):
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
    return 0 if already_downloaded() else 1


if __name__ == "__main__":
    raise SystemExit(main())
