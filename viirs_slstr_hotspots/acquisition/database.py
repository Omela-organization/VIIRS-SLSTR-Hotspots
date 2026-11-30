"""SQLite-реестр M00."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .models import DownloadRecord, GranulePair, GranuleRecord


class AcquisitionDatabase:
    """Хранит метаданные гранул, файлов и связей M00."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(path))
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS granules (
                id INTEGER PRIMARY KEY,
                cmr_granule_id TEXT NOT NULL UNIQUE,
                platform TEXT NOT NULL,
                product_short_name TEXT NOT NULL,
                resolution TEXT NOT NULL,
                collection_version TEXT,
                acquisition_time TEXT,
                processing_time TEXT,
                orbit_number TEXT,
                start_time TEXT,
                end_time TEXT,
                spatial_coverage TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY,
                granule_id INTEGER NOT NULL REFERENCES granules(id),
                filename TEXT NOT NULL,
                local_path TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                checksum_algorithm TEXT NOT NULL,
                checksum TEXT NOT NULL,
                remote_checksum TEXT,
                download_status TEXT NOT NULL,
                validation_status TEXT NOT NULL,
                downloaded_at TEXT,
                last_verified_at TEXT,
                UNIQUE(granule_id, local_path)
            );
            CREATE TABLE IF NOT EXISTS granule_pairs (
                id INTEGER PRIMARY KEY,
                img_granule_id INTEGER REFERENCES granules(id),
                mod_granule_id INTEGER REFERENCES granules(id),
                img_geo_granule_id INTEGER REFERENCES granules(id),
                mod_geo_granule_id INTEGER REFERENCES granules(id),
                pair_status TEXT NOT NULL,
                m_missing INTEGER NOT NULL,
                matching_delta_seconds REAL,
                matching_reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS search_runs (
                id INTEGER PRIMARY KEY,
                polygon TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                platforms TEXT NOT NULL,
                resolutions TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                result_count INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS processing_runs (
                id INTEGER PRIMARY KEY,
                search_run_id INTEGER REFERENCES search_runs(id),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                status TEXT NOT NULL,
                output_path TEXT,
                config_hash TEXT,
                manifest_hash TEXT,
                error_message TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_granules_platform ON granules(platform);
            CREATE INDEX IF NOT EXISTS idx_granules_acquisition ON granules(acquisition_time);
            CREATE INDEX IF NOT EXISTS idx_granules_resolution ON granules(resolution);
            CREATE INDEX IF NOT EXISTS idx_files_granule ON files(granule_id);
            """
        )
        self.connection.commit()

    def register_granule(self, record: GranuleRecord) -> int:
        """Добавляет гранулу, сохраняя уникальный CMR-ID."""
        payload = record.model_dump(mode="json", exclude={"earthaccess_result"})
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO granules (
                    cmr_granule_id, platform, product_short_name, resolution,
                    collection_version, acquisition_time, processing_time,
                    orbit_number, start_time, end_time, spatial_coverage
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cmr_granule_id) DO UPDATE SET
                    collection_version=excluded.collection_version,
                    acquisition_time=excluded.acquisition_time,
                    processing_time=excluded.processing_time,
                    orbit_number=excluded.orbit_number,
                    start_time=excluded.start_time,
                    end_time=excluded.end_time,
                    spatial_coverage=excluded.spatial_coverage
                """,
                (
                    payload["cmr_granule_id"],
                    payload["platform"],
                    payload["product_short_name"],
                    payload["resolution"],
                    payload["collection_version"],
                    payload["acquisition_time"],
                    payload["processing_time"],
                    payload["orbit_number"],
                    payload["start_time"],
                    payload["end_time"],
                    payload["spatial_coverage"],
                ),
            )
        row = self.connection.execute(
            "SELECT id FROM granules WHERE cmr_granule_id = ?",
            (payload["cmr_granule_id"],),
        ).fetchone()
        return int(row[0])

    def register_download(self, download: DownloadRecord) -> int:
        """Регистрирует физический файл для уже существующей гранулы."""
        granule = download.granule
        granule_id = self.register_granule(granule)
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO files (
                    granule_id, filename, local_path, file_size,
                    checksum_algorithm, checksum, remote_checksum,
                    download_status, validation_status, downloaded_at,
                    last_verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(granule_id, local_path) DO UPDATE SET
                    file_size=excluded.file_size,
                    checksum_algorithm=excluded.checksum_algorithm,
                    checksum=excluded.checksum,
                    remote_checksum=excluded.remote_checksum,
                    download_status=excluded.download_status,
                    validation_status=excluded.validation_status,
                    last_verified_at=CURRENT_TIMESTAMP
                """,
                (
                    granule_id,
                    granule.filename,
                    str(download.local_path),
                    download.file_size,
                    download.checksum_algorithm,
                    download.checksum,
                    download.remote_checksum,
                    download.download_status,
                    download.validation_status,
                ),
            )
        row = self.connection.execute(
            "SELECT id FROM files WHERE granule_id = ? AND local_path = ?",
            (granule_id, str(download.local_path)),
        ).fetchone()
        return int(row[0])

    def register_pair(self, pair: GranulePair) -> int:
        """Транзакционно сохраняет связь IMG/MOD и геолокационных гранул."""
        with self.connection:
            def granule_id(cmr_id: str | None) -> int | None:
                if cmr_id is None:
                    return None
                row = self.connection.execute(
                    "SELECT id FROM granules WHERE cmr_granule_id = ?",
                    (cmr_id,),
                ).fetchone()
                return int(row[0]) if row else None

            cursor = self.connection.execute(
                """
                INSERT INTO granule_pairs (
                    img_granule_id, mod_granule_id,
                    img_geo_granule_id, mod_geo_granule_id,
                    pair_status, m_missing,
                    matching_delta_seconds, matching_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    granule_id(pair.img_granule_id),
                    granule_id(pair.mod_granule_id),
                    granule_id(pair.img_geo_granule_id),
                    granule_id(pair.mod_geo_granule_id),
                    pair.pair_status,
                    int(pair.m_missing),
                    pair.matching_delta_seconds,
                    pair.matching_reason,
                ),
            )
        return int(cursor.lastrowid or 0)

    def close(self) -> None:
        self.connection.close()
