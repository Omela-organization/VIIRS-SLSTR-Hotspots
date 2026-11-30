"""Тесты оркестратора M0-M11 и строгой схемы конфигурации."""

from __future__ import annotations

from pathlib import Path

import pytest

from viirs_slstr_hotspots.config import ConfigError, load_config
from viirs_slstr_hotspots.pipeline import m00_load
from viirs_slstr_hotspots.quality_report import QualityReport
from viirs_slstr_hotspots.runner import PIPELINE_STEP_NAMES, Runner

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_default_config_keeps_algorithm_parameters() -> None:
    cfg = load_config()

    assert cfg.algorithm.eps0 == 1.0
    assert cfg.algorithm.test_shares.pixel == 0.333
    assert cfg.algorithm.sieve_multiplier == 100
    assert cfg.algorithm.twilight_bounds_deg == [84.0, 96.0]
    assert cfg.output.on_missing == "nan"
    assert cfg.acceptance.p8_flare_class_frac == 0.9


def test_load_config_rejects_unknown_yaml_fields(tmp_path: Path) -> None:
    original = (PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(original + "\nunknown_key: true\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_config(bad)


def test_register_pipeline_registers_m00_m11(tmp_path: Path) -> None:
    runner = Runner(load_config(), tmp_path / "run")
    runner.register_pipeline()

    assert [step.name for step in runner.steps] == PIPELINE_STEP_NAMES
    assert len(runner.steps) == 12
    assert runner.steps[0].inputs == ["polygon"]
    assert runner.steps[0].outputs == ["m00"]
    assert runner.steps[1].inputs == ["m00"]
    assert runner.steps[1].outputs == ["m01"]
    assert runner.steps[-1].inputs == ["m10"]
    assert runner.steps[-1].outputs == ["m11"]
    runner.journal.close()


def test_runner_run_step_restarts_only_selected_step(tmp_path: Path) -> None:
    runner = Runner(load_config(), tmp_path / "run")

    def ok_step(cfg, inputs, outputs, journal, quality) -> dict[str, bool]:
        for path in outputs.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        return {"ok": True}

    runner.register("m01", ok_step, inputs=["m00"], outputs=["m01"])
    stale = tmp_path / "run" / "m01.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("STALE", encoding="utf-8")

    runner.run_step("m01")

    assert stale.read_text(encoding="utf-8") == "{}"
    assert (tmp_path / "run" / "quality_report.json").is_file()


def test_runner_fails_on_not_ok_and_still_flushes(tmp_path: Path) -> None:
    runner = Runner(load_config(), tmp_path / "run")

    def bad_step(cfg, inputs, outputs, journal, quality) -> dict[str, bool]:
        return {"ok": False}

    runner.register("m01", bad_step, inputs=["m00"], outputs=["m01"])

    with pytest.raises(RuntimeError):
        runner.run_step("m01")

    assert (tmp_path / "run" / "quality_report.json").is_file()


def test_m00_ok_false_when_no_granules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    polygon = tmp_path / "polygon.json"
    polygon.write_text(
        '{"polygon":{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,1],[0,0]]]},'
        '"start_time":"2024-01-01T00:00:00Z","end_time":"2024-01-02T00:00:00Z"}',
        encoding="utf-8",
    )
    output = tmp_path / "m00.json"
    monkeypatch.setattr(m00_load, "load_m00_config", lambda: object())
    monkeypatch.setattr(m00_load, "search_granules", lambda *args, **kwargs: [])

    result = m00_load.run(
        cfg=None,
        inputs={"polygon": polygon},
        outputs={"m00": output},
        journal=None,
        quality=QualityReport(tmp_path / "quality.json"),
    )

    assert result["ok"] is False
    assert result["result"]["error_code"] == "NO_GRANULES_FOUND"
