"""Локальные unit-тесты подсистемы M00 без сетевых загрузок."""

from datetime import UTC, datetime

import pytest
from shapely.geometry import Polygon

from viirs_slstr_hotspots.acquisition.catalog import normalize_granules
from viirs_slstr_hotspots.acquisition.config import M00ConfigError, load_m00_config
from viirs_slstr_hotspots.acquisition.database import AcquisitionDatabase
from viirs_slstr_hotspots.acquisition.manifest import build_manifest
from viirs_slstr_hotspots.acquisition.models import (
    DownloadRecord,
    GranuleRecord,
)
from viirs_slstr_hotspots.acquisition.pairing import pair_img_mod_granules
from viirs_slstr_hotspots.acquisition.search import (
    AcquisitionError,
    validate_inputs,
)
from viirs_slstr_hotspots.acquisition.validation import (
    sha256_file,
    validate_downloaded_file,
)
from viirs_slstr_hotspots.readers.preview import export_preview
from viirs_slstr_hotspots.readers.spatial_crop import get_spatial_row_window


def polygon() -> Polygon:
    return Polygon(
        [
            (37.0, 55.0),
            (38.0, 55.0),
            (38.0, 56.0),
            (37.0, 56.0),
            (37.0, 55.0),
        ]
    )


def granule(
    cmr_id: str,
    *,
    platform: str = "NOAA20",
    resolution: str = "IMG",
    product_type: str = "L1B",
    short_name: str = "VJ102IMG",
    orbit: str | None = "123",
    acquisition_time: datetime | None = None,
) -> GranuleRecord:
    time = acquisition_time or datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    return GranuleRecord(
        cmr_granule_id=cmr_id,
        platform=platform,
        resolution=resolution,
        product_type=product_type,
        product_short_name=short_name,
        acquisition_time=time,
        start_time=time,
        end_time=time,
        orbit_number=orbit,
        granule_id=cmr_id,
        filename=f"{cmr_id}.nc",
    )


def test_validate_inputs_accepts_valid_polygon_and_utc_range():
    start = datetime(2026, 7, 1, tzinfo=UTC)
    end = datetime(2026, 7, 2, tzinfo=UTC)

    validated = validate_inputs(
        polygon(),
        start,
        end,
        ["NOAA20"],
        ["IMG"],
    )

    assert validated == (start, end)


def test_normalize_granule_supports_earthaccess_data_granule_shape():
    result = {
        "meta": {"concept-id": "cmr-123"},
        "umm": {
            "GranuleUR": "VJ102IMG.A2026183.1200.021.20261831200.nc",
            "CollectionReference": {
                "ShortName": "VJ102IMG",
                "Version": "021",
            },
            "TemporalExtent": {
                "RangeDateTime": {
                    "BeginningDateTime": "2026-07-02T12:00:00Z",
                    "EndingDateTime": "2026-07-02T12:06:00Z",
                }
            },
            "SpatialExtent": {"HorizontalSpatialDomain": {"Geometry": {}}},
            "DataGranule": {
                "ArchiveAndDistributionInformation": [
                    {"SizeInBytes": "123456"}
                ]
            },
            "RelatedUrls": [
                {"URL": "https://example.test/granule.nc", "Type": "GET DATA"}
            ],
        },
    }

    records = normalize_granules([result], platform="NOAA20", resolution="IMG")

    assert len(records) == 1
    assert records[0].cmr_granule_id == "cmr-123"
    assert records[0].product_short_name == "VJ102IMG"
    assert records[0].collection_version == "021"
    assert records[0].file_size == 123456
    assert records[0].source_url == "https://example.test/granule.nc"


def test_validate_inputs_rejects_invalid_polygon_and_range():
    start = datetime(2026, 7, 2, tzinfo=UTC)
    end = datetime(2026, 7, 1, tzinfo=UTC)

    with pytest.raises(AcquisitionError) as exc:
        validate_inputs(polygon(), start, end, ["NOAA20"], ["IMG"])
    assert exc.value.code == "INVALID_TIME_RANGE"

    bowtie = Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])
    with pytest.raises(AcquisitionError, match="INVALID_POLYGON"):
        validate_inputs(
            bowtie,
            datetime(2026, 7, 1, tzinfo=UTC),
            datetime(2026, 7, 2, tzinfo=UTC),
            ["NOAA20"],
            ["IMG"],
        )


def test_m00_config_loads_and_rejects_unknown_fields():
    config = load_m00_config()

    assert config.viirs.platforms["NOAA20"].products["IMG"].radiometry == "VJ102IMG"
    assert config.viirs.channels["IMG"] == ["I1", "I2", "I3"]

    from pathlib import Path

    bad_path = Path(__file__).with_name("bad_m00_config.yaml")
    bad_path.write_text("viirs:\n  unknown: true\n", encoding="utf-8")
    try:
        with pytest.raises(M00ConfigError):
            load_m00_config(bad_path)
    finally:
        bad_path.unlink()


def test_download_validation_checks_size_checksum_and_corruption(tmp_path):
    source = tmp_path / "source.nc"
    source.write_bytes(b"viirs")

    checksum = validate_downloaded_file(source, expected_size=5)

    assert checksum == sha256_file(source)
    with pytest.raises(AcquisitionError) as exc:
        validate_downloaded_file(source, remote_checksum="0" * 64)
    assert exc.value.code == "CHECKSUM_MISMATCH"
    with pytest.raises(AcquisitionError, match="DOWNLOAD_INCOMPLETE"):
        validate_downloaded_file(source, expected_size=4)


def test_manifest_is_unchanged_on_repeated_run(tmp_path):
    record = granule("granule-1")
    source = tmp_path / "granule-1.nc"
    source.write_bytes(b"data")
    download = DownloadRecord(
        granule=record,
        local_path=source,
        file_size=source.stat().st_size,
        checksum=sha256_file(source),
    )
    manifest = tmp_path / "downloads.jsonl"

    build_manifest([download], manifest)
    first = manifest.read_bytes()
    build_manifest([download], manifest)

    assert manifest.read_bytes() == first
    lines = manifest.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_database_schema_and_granule_registration(tmp_path):
    database = AcquisitionDatabase(tmp_path / "downloads.sqlite")
    record = granule("granule-db")

    try:
        first_id = database.register_granule(record)
        second_id = database.register_granule(record)
        assert first_id == second_id
        tables = {
            row[0]
            for row in database.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {
            "granules",
            "files",
            "granule_pairs",
            "search_runs",
            "processing_runs",
        } <= tables
    finally:
        database.close()


def test_pairing_pairs_img_mod_and_marks_missing_mod():
    img = granule("img-1")
    mod = granule(
        "mod-1",
        resolution="MOD",
        product_type="L1B",
        short_name="VJ102MOD",
    )
    geo = granule(
        "img-geo",
        resolution="IMG",
        product_type="GEO",
        short_name="VJ103IMG",
    )
    mod_geo = granule(
        "mod-geo",
        resolution="MOD",
        product_type="GEO",
        short_name="VJ103MOD",
    )

    pairs = pair_img_mod_granules([img, mod, geo, mod_geo])
    assert pairs[0].pair_status == "paired"
    assert not pairs[0].m_missing

    missing = pair_img_mod_granules([img])
    assert missing[0].pair_status == "m_missing"
    assert missing[0].m_missing


def test_pairing_marks_missing_geolocation():
    img = granule("img-geo-missing")
    mod = granule(
        "mod-geo-missing",
        resolution="MOD",
        product_type="L1B",
        short_name="VJ102MOD",
    )

    pairs = pair_img_mod_granules([img, mod])

    assert pairs[0].pair_status == "geolocation_missing"
    assert not pairs[0].m_missing


def test_spatial_window_prefers_intersecting_rows():
    import numpy as np

    latitudes = np.array(
        [
            [55.0, 55.0],
            [55.5, 55.5],
            [56.0, 56.0],
            [56.5, 56.5],
        ]
    )
    longitudes = np.array(
        [
            [37.0, 37.5],
            [37.0, 37.5],
            [37.0, 37.5],
            [37.0, 37.5],
        ]
    )

    window, mask = get_spatial_row_window(
        latitudes,
        longitudes,
        polygon(),
        row_margin=1,
    )

    assert window.start == 0
    assert window.stop == 3
    assert mask is not None
    assert mask.any()


def test_export_preview_exports_rgb_png_and_metadata(tmp_path):
    import numpy as np

    channels = {
        "I1": np.ones((2, 2)),
        "I2": np.ones((2, 2)) * 2,
        "I3": np.ones((2, 2)) * 3,
    }

    result = export_preview(
        channels,
        channel_order=("I1", "I2", "I3"),
        output_path=tmp_path / "preview.png",
        metadata_path=tmp_path / "preview.json",
        metadata={"platform": "NOAA20", "resolution": "IMG"},
    )

    assert (tmp_path / "preview.png").is_file()
    assert (tmp_path / "preview.json").is_file()
    assert result["preview_path"].endswith("preview.png")
