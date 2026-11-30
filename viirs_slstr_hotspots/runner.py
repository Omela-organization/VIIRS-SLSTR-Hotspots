"""Оркестратор шагов M0-M11 с входами/выходами на диске."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .pixel_journal import PixelJournal
from .quality_report import QualityReport

StepFunc = Callable[..., dict[str, Any]]


@dataclass
class Step:
    """Один шаг конвейера."""

    name: str
    func: StepFunc
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)


PIPELINE_STEP_NAMES = [f"m{index:02d}" for index in range(12)]

PIPELINE_MODULES = [
    "m00_load",
    "m01_radiometry",
    "m02_masks",
    "m03_surface",
    "m04_background",
    "m05_history",
    "m06_statistics",
    "m07_rejection",
    "m08_confirmation",
    "m09_characteristics",
    "m10_grid",
    "m11_events",
]


class Runner:
    """Последовательно выполняет зарегистрированные шаги."""

    def __init__(self, cfg: object, run_dir: Path):
        self.cfg = cfg
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.steps: list[Step] = []
        self.journal = PixelJournal(run_dir / "pixel_journal.sqlite")
        self.quality = QualityReport(run_dir / "quality_report.json")

    def register(
        self,
        name: str,
        func: StepFunc,
        inputs: list[str],
        outputs: list[str],
    ) -> None:
        self.steps.append(Step(name=name, func=func, inputs=inputs, outputs=outputs))

    def register_pipeline(self) -> None:
        """Регистрирует M0-M11; M1-M11 пока могут быть заглушками."""
        from importlib import import_module

        for name, module_name in zip(PIPELINE_STEP_NAMES, PIPELINE_MODULES, strict=True):
            module = import_module(f".pipeline.{module_name}", package=__package__)
            func = module.run
            inputs = ["polygon"] if name == "m00" else [PIPELINE_STEP_NAMES[int(name[1:]) - 1]]
            self.register(name, func, inputs=inputs, outputs=[name])

    def _path(self, name: str) -> Path:
        return self.run_dir / f"{name}.json"

    def _is_built(self, outputs: list[str]) -> bool:
        return all(self._path(name).is_file() for name in outputs)

    def _execute(self, step: Step) -> None:
        inputs = {name: self._path(name) for name in step.inputs}
        outputs = {name: self._path(name) for name in step.outputs}

        try:
            result = step.func(
                cfg=self.cfg,
                inputs=inputs,
                outputs=outputs,
                journal=self.journal,
                quality=self.quality,
            )
        except Exception as exc:
            self.journal.record(step.name, entered=0, exited=0, reason=f"error:{exc}")
            raise

        if not isinstance(result, dict) or not result.get("ok"):
            self.journal.record(step.name, entered=0, exited=0, reason="not-ok")
            raise RuntimeError(f"Шаг {step.name} вернул ok=False")

        self.quality.set(step.name, result)
        self.journal.record(step.name, entered=0, exited=0, reason="ok")

    def _flush_and_close(self) -> None:
        try:
            self.quality.flush()
        finally:
            self.journal.close()

    def run(self, force: bool = False) -> None:
        """Выполняет все шаги.

        Если ``force=False`` и все outputs шага уже есть, шаг пропускается.
        Если ``force=True``, шаги выполняются заново.
        """
        try:
            for step in self.steps:
                if not force and self._is_built(step.outputs):
                    continue
                self._execute(step)
        finally:
            self._flush_and_close()

    def run_step(self, step_name: str) -> None:
        """Перезапускает один шаг по имени, удаляя его outputs."""
        step = next((item for item in self.steps if item.name == step_name), None)
        if step is None:
            raise ValueError(f"Шаг {step_name} отсутствует")

        try:
            for output_name in step.outputs:
                self._path(output_name).unlink(missing_ok=True)
            self._execute(step)
        finally:
            self._flush_and_close()
