"""HS-12, ФТ-11 и НФТ-03. Примеры §5.8, §5.8.1 и таблицы §5.9."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from viirs_slstr_hotspots import constants as C
from viirs_slstr_hotspots.config import load_config
from viirs_slstr_hotspots.pipeline import m01_radiometry as m01
from viirs_slstr_hotspots.pipeline import m02_masks as m02
from viirs_slstr_hotspots.pipeline import m07_rejection as m7
from viirs_slstr_hotspots.pipeline import m07_sources as sources
from viirs_slstr_hotspots.pipeline.synthetic_fires import Fire, ThermalBand


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def bands(cfg):
    return tuple(
        ThermalBand.from_rsr(cfg, np.linspace(*m01._FALLBACK_BAND_RANGES_UM[b], 32), np.ones(32))
        for b in ("I4", "M13")
    )


@pytest.fixture
def scene(bands):
    fire = Fire(1, 800)
    y, x = (2, 3)
    i = np.full((8, 8), 290.0)
    m = np.full((4, 4), 290.0)
    i[y, x] = bands[0].mix(290, fire, 375**2, eta=0.61)
    m[1, 1] = bands[1].mix(290, fire, 750**2, eta=0.61)
    return dict(
        I04_bt=i,
        M13_bt=m,
        background_window=np.full_like(i, 290),
        pixel_area_i=np.full_like(i, 375**2),
        pixel_area_m=np.full_like(m, 750**2),
        pixel_hit=i > 290,
        cluster_hit=i < 290,
        flags=np.zeros_like(i, dtype=np.uint32),
        glint_i=np.full_like(i, 60),
        sza_i=30.0,
        e0=10.0,
        d_au=1.0,
        block_size=4,
        M10_refl=np.full_like(m, 0.03),
        M11_refl=np.full_like(m, 0.05),
    )


def test_reflection_limit():
    assert m7.reflection_limit(0.1, 0.2, 0.01, np.pi, 60, 1) == pytest.approx(0.115)
    assert m7.reflection_limit(0, 0, 0, 1, 0, 1) == 0
    assert m7.reflection_limit(0.2, 0.1, 0, np.pi, 0, 2) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        m7.reflection_limit(0.1, 0.2, 0, 1, 0, 0)


def test_lut_and_interval(bands):
    assert np.isnan(m7.radiance(bands[0], 0))
    assert m7.radiance(bands[0], 800) == pytest.approx(1336, rel=0.001)
    lo, hi = m7.flame_ratio(*bands)
    expected = [m7.radiance(bands[1], t) / m7.radiance(bands[0], t) for t in (650, 1350)]
    assert (lo, hi) == pytest.approx(sorted(expected))
    with pytest.raises(ValueError):
        m7.flame_ratio(bands[0], ThermalBand(np.array([700, 800]), np.ones(2)))


def test_mad_and_empty_block():
    a = np.array([[1.0, 2.0, np.nan], [5.0, 999.0, np.nan]])
    center, noise = m7.block_statistics(a, np.array([0, 1]), np.array([0, 2]), 2, a != 999)
    assert (center[0], noise[0]) == (2, 1)
    assert np.isnan(center[1]) and np.isnan(noise[1])


def test_one_mw_at_nadir(cfg, scene, bands):
    out = m7.evaluate(cfg, scene, bands=bands)
    assert out["delta_primary"][0] == pytest.approx(0.25, abs=0.002)
    assert out["delta_primary"][0] > out["reflection_limit"][0]
    assert out["decision"].tolist() == ["confirmed"]
    assert out["expected_min"][0] < out["delta_secondary"][0] < out["expected_max"][0]
    assert out["line"][0] == 2 and out["sample"][0] == 3
    assert out["channel_checked"][0] and not out["bright_surface"][0]


def test_cosmic_ray(cfg, scene, bands):
    scene["M13_bt"][:] = 290
    result = m7.evaluate(cfg, scene, bands=bands)
    assert result["sensor_fault"][0] and result["decision"][0] == "rejected"
    scene.update(secondary_background_bt=290, secondary_mad=result["expected_min"][0] / 3 + 1e-8)
    assert not m7.evaluate(cfg, scene, bands=bands)["sensor_fault"][0]


def test_whole_footprint(cfg, scene, bands):
    # Остальные точки блока не являются кандидатами, но дают вклад в сумму.
    scene["I04_bt"][2:4, 2:4] = scene["I04_bt"][2, 3]
    assert m7.evaluate(cfg, scene, bands=bands)["sensor_fault"][0]


@pytest.mark.parametrize(
    "sza,water,angle,bright,glint",
    [
        (20, True, 10, True, True),
        (20, False, 10, True, False),
        (20, True, 60, True, False),
        (84, True, 10, False, False),
        (110, True, 10, False, False),
    ],
)
def test_day_only(cfg, scene, bands, sza, water, angle, bright, glint):
    scene.update(water_adjacent=water, sza_i=sza, cloud_edge=True)
    scene["M10_refl"][:] = 1
    scene["glint_i"][2, 3] = angle
    scene["flags"][2, 3] = 1 << 25
    out = m7.evaluate(cfg, scene, bands=bands)
    flags = out["flags"][0]
    assert bool(flags & C.M7_GLINT) == glint
    assert bool(flags & C.M7_BRIGHT_SURFACE) == bright
    assert flags & (1 << 25) and flags & C.M7_CLOUD_EDGE
    assert out["decision"][0] == ("rejected" if bright else "needs_confirmation")
    assert scene["flags"][2, 3] == 1 << 25


@pytest.mark.parametrize("flag", [m02.SATURATED, m02.FOLDED, m02.MIXED_SATURATION])
def test_backup(cfg, scene, bands, flag):
    scene["flags"][2, 3] = flag
    scene["I04_bt"][2, 3] = 208
    scene["M13_bt"][:] = 290
    scene["secondary_saturated"] = flag == m02.FOLDED
    out = m7.evaluate(cfg, scene, bands=bands)
    assert not out["channel_checked"][0]
    assert out["decision"][0] == "confirmed" and out["mir_channel"][0] == "M13"
    assert out["frp_lower_bound"][0] == (flag == m02.FOLDED)


@pytest.mark.parametrize("view", C.M7_SLSTR_VIEWS)
def test_slstr(cfg, scene, bands, view):
    scene.update(S7_bt=scene["I04_bt"], F1_bt=scene["background_window"], sza_i=100, block_size=8)
    assert m7.evaluate(cfg, scene, view=view, bands=bands)["sensor_fault"][0]
    scene["f1_overshoot"] = True
    out = m7.evaluate(cfg, scene, view=view, bands=bands)
    assert out["flags"][0] & C.M7_F1_OVERSHOOT and not out["channel_checked"][0]
    scene["flags"][2, 3] = m02.SATURATED
    out = m7.evaluate(cfg, scene, view=view, bands=bands)
    assert out["decision"][0] == "needs_confirmation"


def test_decision_priority():
    out = m7.decide(
        pixel_hit=np.array([1, 0, 1, 1, 0], bool),
        cloud_edge=np.array([0, 0, 1, 1, 0], bool),
        bright=np.array([0, 0, 0, 1, 0], bool),
        fault=False,
        incomplete=False,
        source_class=np.array(["unknown"] * 4 + ["persistent_industrial"]),
    )
    assert out.tolist() == [
        "confirmed",
        "needs_confirmation",
        "needs_confirmation",
        "rejected",
        "confirmed",
    ]


def test_nfa_and_recurrence(cfg, scene, bands):
    scene.pop("pixel_hit")
    scene.pop("cluster_hit")
    nf = np.full((8, 8), 16.0)
    nf[2, 3] = 0.16
    scene.update(nfa_pixel=np.full_like(nf, 0.39), nfa_cluster=nf, epsilon=1)
    out = m7.evaluate(cfg, scene, bands=bands)
    assert out["decision"].tolist() == ["needs_confirmation"]
    assert out["flags"][0] & C.M7_CLUSTER_ONLY
    scene.update(source_class="recurrent_seasonal")
    out = m7.evaluate(cfg, scene, bands=bands)
    assert out["exclude_forest"][0] and out["flags"][0] & C.M7_SEASONAL
    assert out["decision"][0] == "confirmed"
    nf[:] = 16
    assert not m7.evaluate(cfg, scene, bands=bands)["decision"].size


def test_missing_solar_metadata(cfg, scene, bands):
    del scene["e0"]
    result = m7.evaluate(cfg, scene, bands=bands)
    assert result["incomplete"][0] and result["decision"][0] == "needs_confirmation"


def test_binomial_examples():
    assert not sources.significant_tail(5, 10, 0.03, 10**6)
    assert sources.significant_tail(6, 10, 0.03, 10**6)
    assert not sources.significant_tail(4, 4, 0.05, 10**6)


def test_archive_and_catalogues():
    hist = np.zeros((100, 12), int)
    hist[:3, 0] = 20
    hist[3, 6] = 1000
    hist[4:34, 6] = 1
    seen = np.zeros(100, int)
    seen[:4] = 8
    seen[4:34] = 1
    classes = sources.archive_classes(
        years_seen=seen,
        years=10,
        surface=np.zeros(100),
        monthly=hist,
        forest=np.arange(100) == 1,
        wetland=False,
        snow=False,
        volcano=np.arange(100) == 2,
        frp_mad_ratio=0.1,
        forest_median_ratio=0.2,
    )
    assert classes[:5].tolist() == [
        "persistent_industrial",
        "persistent_natural_candidate",
        "volcano_candidate",
        "recurrent_seasonal",
        "unknown",
    ]
    layer = sources.source_layer([1, 0, 0, 0], [1, 0, 0, 2], classes[:4])
    assert layer["source_class"][0] == "volcano_candidate"
    assert all(layer[k][0] for k in ("from_ma", "from_type", "from_archive"))
    cold = sources.source_layer([True, False, False], [0, 2, 0])
    assert cold["source_class"].tolist() == [
        "persistent_industrial",
        "persistent_natural_candidate",
        "unknown",
    ]


def test_runner_adapter(cfg, tmp_path, scene, bands, monkeypatch):
    manifest = tmp_path / "m06.json"
    target = tmp_path / "m07.json"
    manifest.write_text('{"status":"stub"}')
    journal, quality = Mock(), Mock()
    with pytest.raises(ValueError, match="M6"):
        m7.run(cfg, {"m06": manifest}, {"m07": target}, journal, quality)
    assert not target.exists()
    monkeypatch.setattr(ThermalBand, "viirs", lambda cfg, b, p: bands[int(b == "M13")])
    np.savez(tmp_path / "data.npz", **scene)
    manifest.write_text(
        json.dumps({"granules": [{"granule_id": "demo", "output_path": "data.npz"}]})
    )
    m7.run(cfg, {"m06": manifest}, {"m07": target}, journal, quality)
    record = json.loads(target.read_text())["granules"][0]
    assert record["confirmed"] == 1
    with np.load(record["output_path"]) as out:
        assert out["decision"][0] == "confirmed"
    journal.record.assert_called_once()
    quality.set.assert_called_once()


def test_real_injection(cfg, scene, bands, monkeypatch):
    from viirs_slstr_hotspots.pipeline.synthetic_fires import M01Injector, inject_m01

    monkeypatch.setattr(ThermalBand, "viirs", lambda cfg, b, p: bands[int(b.startswith("M"))])
    scene["I04_bt"][:] = 290
    scene["M13_bt"][:] = 290
    scene.update(I05_bt=scene["I04_bt"].copy(), M15_bt=scene["M13_bt"].copy())
    injected = inject_m01(
        scene,
        Fire(1, 800),
        (2, 3),
        injector_i=M01Injector(cfg, "VIIRS_I"),
        injector_m=M01Injector(cfg, "VIIRS_M"),
    )
    out = m7.evaluate(cfg, injected, bands=bands)
    assert out["delta_primary"][0] == pytest.approx(0.25, abs=0.02)
    assert not out["bright_surface"][0]
    # Разные ФРТ на идеально ровном фоне дают расхождение больше трёх MAD.
    assert out["sensor_fault"][0]
    injected.update(secondary_background_bt=290, secondary_mad=C.M13_NOISE)
    assert m7.evaluate(cfg, injected, bands=bands)["decision"].tolist() == ["confirmed"]


def test_catalogue_and_pass_median(cfg, scene, bands):
    scene.update(ma=True, water_adjacent=True, pass_glint_median=70)
    scene["M10_refl"][:] = 0.8
    out = m7.evaluate(cfg, scene, bands=bands)
    assert out["source_class"][0] == "persistent_industrial"
    assert out["glint"][0] and out["from_ma"][0] and out["exclude_forest"][0]
    assert out["decision"][0] == "rejected"


def test_reuse_m01_tables(tmp_path, bands, cfg):
    for name, band in zip(("I04", "M13"), bands, strict=True):
        np.savez(tmp_path / f"NOAA-20_{name}.npz", t_lut=band.temperatures, l_lut=band.radiances)
    loaded = m7.viirs_tables(cfg, tmp_path, "NOAA20")
    assert m7.flame_ratio(*loaded) == m7.flame_ratio(*bands)


def test_pass_medians(tmp_path):
    np.savez(tmp_path / "a.npz", glint_i=[1.0, 2.0, 3.0, np.nan])
    np.savez(tmp_path / "b.npz", glint_i=[90.0])
    records = [dict(m01_path=name, pass_id="p") for name in ("a.npz", "b.npz")]
    assert m7.pass_medians(tmp_path, {"granules": records}) == {"p": 2.5}


def test_m01_m04_files(tmp_path, scene, cfg, bands):
    d = tmp_path / "m01_lut"
    d.mkdir()
    for name, b in zip(("I04", "M13"), bands, strict=True):
        np.savez(d / f"NOAA-20_{name}.npz", t_lut=b.temperatures, l_lut=b.radiances)
    record = {"granule_id": "test", "view": "I", "platform": "NOAA-20", "block_size": 4}
    for path, fields in C.M7_INPUT_FIELDS.items():
        record[path] = path + ".npz"
        np.savez(tmp_path / record[path], **{k: scene[k] for k in fields if k in scene})
    np.savez(tmp_path / "hits.npz", pixel_hit=scene["pixel_hit"], cluster_hit=scene["cluster_hit"])
    record["output_path"] = "hits.npz"
    manifest = tmp_path / "m06.json"
    manifest.write_text(json.dumps({"granules": [record]}))
    result = m7.run(cfg, {"m06": manifest}, {"m07": tmp_path / "m07.json"}, Mock(), Mock())
    assert result["result"]["granules"][0]["confirmed"] == 1
