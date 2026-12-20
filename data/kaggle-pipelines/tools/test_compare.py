"""Run with the masters scripts env:
uv run --project ~/my/masters/scripts pytest ~/my/kaggle-pipelines/tools
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ces_runner.adapter import RunResult

spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare.py"))
assert spec is not None and spec.loader is not None
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def fake_adapter(calls: list[int]) -> SimpleNamespace:
    def run(pipeline: object, frame: object, seed: int, split_seed: int) -> RunResult:
        calls.append(seed)
        return RunResult(metric=float(seed), ids=np.arange(3), predictions=np.full(3, seed / 10))

    return SimpleNamespace(build_pipeline=lambda: None, run=run, SPLIT_SEED=7)


def test_without_saved_dir_every_seed_runs() -> None:
    calls: list[int] = []
    runs = compare.adapter_runs(fake_adapter(calls), None, [0, 1, 2, 42], None)
    assert sorted(calls) == [0, 1, 2, 42]
    assert runs[42].metric == 42.0


def test_saved_runs_are_reused_and_new_ones_saved(tmp_path: Path) -> None:
    stored = RunResult(metric=0.5, ids=np.arange(3), predictions=np.array([1.0, 2.0, 3.0]))
    compare.save_run(tmp_path, 42, stored)
    calls: list[int] = []
    runs = compare.adapter_runs(fake_adapter(calls), None, [0, 1, 2, 42], tmp_path)
    assert sorted(calls) == [0, 1, 2]
    assert runs[42].metric == 0.5
    np.testing.assert_array_equal(runs[42].predictions, [1.0, 2.0, 3.0])
    again: list[int] = []
    compare.adapter_runs(fake_adapter(again), None, [0, 1, 2, 42], tmp_path)
    assert again == []
