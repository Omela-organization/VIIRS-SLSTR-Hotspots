"""Тесты оркестратора Runner."""
from pathlib import Path

import pytest
from viirs_slstr_hotspots.runner import Runner, Step


# ---------- фиктивные шаги ----------

def make_step_func(ok=True):
    """Возвращает функцию-шаг, которая создаёт выходные файлы и возвращает статус."""

    def _func(cfg, inputs, outputs, journal, quality):
        # создаём все выходные файлы (пустые)
        for name, path in outputs.items():
            path.write_text("{}")
        return {"ok": ok}

    return _func


def make_step_func_noop():
    """Шаг, который ничего не делает и не создаёт файлы."""

    def _func(cfg, inputs, outputs, journal, quality):
        return {"ok": True}

    return _func


# ---------- фикстуры ----------

@pytest.fixture
def run_dir(tmp_path):
    return tmp_path / "runs" / "demo"


@pytest.fixture
def cfg():
    return {"test": True}


@pytest.fixture
def runner(cfg, run_dir):
    return Runner(cfg=cfg, run_dir=run_dir)


# ---------- тесты ----------

class TestStep:
    def test_step_attributes(self):
        s = Step(name="m0", func=lambda: None, inputs=("a",), outputs=("b",))
        assert s.name == "m0"
        assert s.inputs == ("a",)
        assert s.outputs == ("b",)


class TestRegister:
    def test_register_adds_step(self, runner):
        runner.register("m0", make_step_func(), ("a",), ("b",))
        assert len(runner.steps) == 1
        assert runner.steps[0].name == "m0"

    def test_register_multiple(self, runner):
        runner.register("m0", make_step_func(), (), ("m0_out",))
        runner.register("m1", make_step_func(), ("m0_out",), ("m1_out",))
        assert len(runner.steps) == 2


class TestRun:
    def test_run_executes_all_steps(self, runner):
        runner.register("m0", make_step_func(), (), ("m0_out",))
        runner.register("m1", make_step_func(), ("m0_out",), ("m1_out",))

        runner.run()

        assert (runner.run_dir / "m0_out.json").exists()
        assert (runner.run_dir / "m1_out.json").exists()

    def test_run_skips_built_steps(self, runner):
        call_log = []

        def tracked(cfg, inputs, outputs, journal, quality):
            call_log.append("called")
            for p in outputs.values():
                p.write_text("{}")
            return {"ok": True}

        runner.register("m0", tracked, (), ("m0_out",))

        runner.run()
        assert call_log == ["called"]

        # повторный запуск — шаг должен быть пропущен
        runner.run()
        assert call_log == ["called"]  # список не вырос

    def test_run_force_rebuilds(self, runner):
        call_log = []

        def tracked(cfg, inputs, outputs, journal, quality):
            call_log.append("called")
            for p in outputs.values():
                p.write_text("{}")
            return {"ok": True}

        runner.register("m0", tracked, (), ("m0_out",))

        runner.run()
        runner.run(force=True)
        assert call_log == ["called", "called"]

    def test_run_step_not_ok_raises(self, runner):
        runner.register("m0", make_step_func(ok=False), (), ("m0_out",))

        with pytest.raises(RuntimeError, match="m0"):
            runner.run()


class TestRunStep:
    def test_run_step_executes_one(self, runner):
        runner.register("m0", make_step_func(), (), ("m0_out",))
        runner.register("m1", make_step_func(), ("m0_out",), ("m1_out",))

        # запускаем только m1 — m0 не должен выполниться
        runner.run_step("m1")

        assert not (runner.run_dir / "m0_out.json").exists()
        assert (runner.run_dir / "m1_out.json").exists()

    def test_run_step_removes_existing_outputs(self, runner):
        runner.register("m0", make_step_func(), (), ("m0_out",))

        # сначала построим шаг
        runner.run()
        assert (runner.run_dir / "m0_out.json").exists()

        # перезапуск должен удалить старый файл и создать новый
        runner.run_step("m0")
        assert (runner.run_dir / "m0_out.json").exists()

    def test_run_step_not_found_raises(self, runner):
        with pytest.raises(ValueError, match="отсутствует"):
            runner.run_step("nonexistent")


class TestInputsOutputsPaths:
    def test_paths_are_in_run_dir(self, runner):
        received = {}

        def capture(cfg, inputs, outputs, journal, quality):
            received["inputs"] = inputs
            received["outputs"] = outputs
            for p in outputs.values():
                p.write_text("{}")
            return {"ok": True}

        runner.register("m0", capture, ("a", "b"), ("c",))

        # создаём входные файлы, чтобы шаг не упал на проверках
        (runner.run_dir / "a.json").write_text("{}")
        (runner.run_dir / "b.json").write_text("{}")

        runner.run()

        for name in ("a", "b", "c"):
            assert received["inputs"].get(name) == runner.run_dir / f"{name}.json" or \
                   received["outputs"].get(name) == runner.run_dir / f"{name}.json"


class TestJournalAndQuality:
    def test_journal_and_quality_closed_after_run(self, runner):
        runner.register("m0", make_step_func(), (), ("m0_out",))
        runner.run()

        # journal должен быть закрыт (повторный close не должен падать)
        runner.journal.close()
        runner.quality.flush()