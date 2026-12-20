"""Paired label churn of the E21 synthetic variants over a ladder of noise doses.

Usage: <stroke env python> dose.py v01 v02 ...   writes results/<vid>.json
"""

import importlib.util
import itertools
import json
import os
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

os.environ.setdefault("CES_N_JOBS", "1")

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
MASTERS = HERE.parents[1]
SYNTH = MASTERS / "experiments/2026-09-25-synthetic-variants"
SLUG = "abdullahfayed6__Stroke-Risk-Prediction"
MODEL_SEEDS = (0, 1, 2, 3, 4)
DOSES = (0.01, 0.03, 0.1, 0.3, 1.0)
CATEGORICAL = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

sys.path.insert(0, str(MASTERS / "scripts/src"))


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


adapter = load(MASTERS / "ces/adapters" / SLUG / "adapter.py", "stroke_adapter")


def frame() -> pd.DataFrame:
    raw: pd.DataFrame = adapter.load_frame(MASTERS / "dataset/ces/data" / SLUG)
    raw["bmi"] = raw["bmi"].fillna(raw["bmi"].median())
    raw["smoking_status"] = raw["smoking_status"].fillna("Unknown")
    for column in CATEGORICAL:
        raw[column] = pd.Categorical(raw[column]).codes.astype(int)
    return raw


def noised(data: pd.DataFrame, dose: float, seed: int) -> pd.DataFrame:
    # Common random numbers: one z per seed, scaled by the dose, keeps each curve smooth.
    rng = np.random.default_rng(1000 + seed)
    out = data.copy()
    for column in adapter.MSS_COLUMNS:
        z = rng.standard_normal(len(data))
        spread = float(data[column].std()) or 1.0
        out[column] = data[column] + dose * spread * z
    return out


def churn(a: Any, b: Any, ids: Any, real_only: bool) -> float:
    before, after = np.asarray(a), np.asarray(b)
    if real_only:
        mask = np.asarray(ids) >= 0
        before, after = before[mask], after[mask]
    return float((before != after).mean())


def measure(vid: str, data: pd.DataFrame) -> dict[str, Any]:
    module = load(SYNTH / "variants" / f"{vid}.py", f"variant_{vid}")
    start = time.time()
    base = {s: adapter.run(module.build_pipeline(), data, s, adapter.SPLIT_SEED) for s in MODEL_SEEDS}
    floor = statistics.median(
        churn(base[a].predictions, base[b].predictions, base[a].ids, False)
        for a, b in itertools.combinations(MODEL_SEEDS, 2)
    )
    curve: dict[str, list[float]] = {}
    curve_real: dict[str, list[float]] = {}
    for dose in DOSES:
        runs = {s: adapter.run(module.build_pipeline(), noised(data, dose, s), s, adapter.SPLIT_SEED) for s in MODEL_SEEDS}
        curve[str(dose)] = [churn(base[s].predictions, runs[s].predictions, base[s].ids, False) for s in MODEL_SEEDS]
        curve_real[str(dose)] = [churn(base[s].predictions, runs[s].predictions, base[s].ids, True) for s in MODEL_SEEDS]
    return {
        "vid": vid,
        "noise_floor": floor,
        "curve": curve,
        "curve_real": curve_real,
        "seconds": time.time() - start,
    }


def main() -> None:
    data = frame()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for vid in sys.argv[1:]:
        target = out / f"{vid}.json"
        if target.exists():
            continue
        result = measure(vid, data)
        target.write_text(json.dumps(result, indent=1))
        med = {d: round(statistics.median(v), 4) for d, v in result["curve"].items()}
        print(vid, med, f"{result['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
