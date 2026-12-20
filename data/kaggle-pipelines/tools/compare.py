"""E71: divergence adapter vs original against the seed noise of both.

Usage: compare.py SLUG MODEL_SEED WORKDIR PREDICTION_COLUMN [SAVED_DIR]
       compare.py run SLUG SEED SAVED_DIR
With SAVED_DIR, an adapter run already stored there (adapter_seed<N>.npz, written by the `run`
form or by an earlier compare.py) is reused instead of run again, and every new run is stored;
the measure is the same either way.
WORKDIR holds test_truth.csv, train_part.csv, seed_a/<submission>.csv and seed_b/<submission>.csv
(tools/parts.py writes the first two). A submission lists the holdout rows in the order of
test_part.csv; an adapter that scores a subset of them (heads of household) is compared on
that subset.

Threshold (20.10/6, 20.10/10): the larger of the original's noise (seed_a vs seed_b) and the
adapter's (largest over its seed pairs 0-1, 0-2, 1-2).
"""

import sys
from collections.abc import Callable, Iterable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ces_runner import adapter as adapters
from ces_runner import kaggle
from sklearn import metrics

ROOT = Path.home() / "my/masters"
SOLUTIONS = Path(__file__).resolve().parents[1] / "solutions"
ADAPTER_SEEDS = (0, 1, 2)


def _rmsle(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(metrics.mean_squared_log_error(y, np.clip(p, 0, None))))


def _gini(y: np.ndarray, p: np.ndarray) -> float:
    rows = np.asarray(np.c_[y, p, np.arange(len(y))], dtype=float)
    rows = rows[np.lexsort((rows[:, 2], -rows[:, 1]))]
    return float((rows[:, 0].cumsum().sum() / rows[:, 0].sum() - (len(y) + 1) / 2) / len(y))


def _normalized_gini(y: np.ndarray, p: np.ndarray) -> float:
    return _gini(y, p) / _gini(y, y)


QUALITY: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "normalized_gini": _normalized_gini,
    "roc_auc": metrics.roc_auc_score,
    "rmsle": _rmsle,
    "rmse": lambda y, p: float(np.sqrt(metrics.mean_squared_error(y, p))),
    "mae": metrics.mean_absolute_error,
    "r2": metrics.r2_score,
    "accuracy": metrics.accuracy_score,
    "macro_f1": lambda y, p: metrics.f1_score(y, p, average="macro"),
    "quadratic_kappa": lambda y, p: metrics.cohen_kappa_score(y, p, weights="quadratic"),
}


def comparable(p: np.ndarray, task: str, share: float | None) -> np.ndarray:
    """What two runs are compared on: a binary score becomes a label at the class share."""
    if task == "binary":
        return kaggle.labels_at_share(p, share)
    return p


def disagreement(a: np.ndarray, b: np.ndarray, task: str) -> float:
    if task == "regression":
        return float(np.median(np.abs(a - b) / np.abs(b)))
    return float((a != b).mean())


def subset(original: np.ndarray, truth_rows: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The original's predictions on the adapter's rows, in the adapter's order."""
    if len(original) != len(truth_rows):
        raise SystemExit(f"submission has {len(original)} rows, holdout {len(truth_rows)}")
    missing = ~np.isin(ids, truth_rows)
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} adapter rows are not in the holdout")
    position = pd.Series(np.arange(len(truth_rows)), index=truth_rows)
    return original[position.loc[ids].to_numpy()]


def save_run(saved: Path, seed: int, result: adapters.RunResult) -> None:
    saved.mkdir(parents=True, exist_ok=True)
    np.savez(
        saved / f"adapter_seed{seed}.npz",
        metric=result.metric,
        ids=np.asarray(result.ids),
        predictions=np.asarray(result.predictions),
    )


def adapter_runs(
    module: Any, frame: Any, seeds: Iterable[int], saved: Path | None
) -> dict[int, adapters.RunResult]:
    """Adapter runs by seed; with `saved`, a run stored there is reused, a new one stored."""
    runs = {}
    for seed in sorted(set(seeds)):
        path = saved / f"adapter_seed{seed}.npz" if saved else None
        if path and path.exists():
            with np.load(path) as stored:
                runs[seed] = adapters.RunResult(
                    float(stored["metric"]), stored["ids"], stored["predictions"]
                )
            print(f"adapter seed {seed}: reused {path}")
            continue
        runs[seed] = module.run(module.build_pipeline(), frame, seed, module.SPLIT_SEED)
        if saved:
            save_run(saved, seed, runs[seed])
    return runs


def run_only(slug: str, seed: int, saved: Path) -> None:
    """One adapter run stored for compare.py to reuse (the base run and its repeat)."""
    module = adapters.load(SOLUTIONS, slug)
    frame = module.load_frame(ROOT / "dataset/ces/data" / slug)
    result = module.run(module.build_pipeline(), frame, seed, module.SPLIT_SEED)
    save_run(saved, seed, result)
    print(f"adapter seed {seed}: {module.METRIC} {result.metric:.5f}, saved to {saved}")


def main(slug: str, model_seed: int, work: Path, column: str, saved: Path | None = None) -> None:
    module = adapters.load(SOLUTIONS, slug)
    task, name = module.TASK, module.METRIC
    if name not in QUALITY:
        raise SystemExit(f"metric {name} has no single-column comparison here; compare by hand")
    quality = QUALITY[name]
    frame = module.load_frame(ROOT / "dataset/ces/data" / slug)
    truth = pd.read_csv(work / "test_truth.csv")
    share = None
    if task == "binary":
        target = pd.read_csv(work / "train_part.csv", usecols=[module.TARGET])[module.TARGET]
        share = float(target.mean())

    runs = adapter_runs(module, frame, [model_seed, *ADAPTER_SEEDS], saved)
    ids = runs[model_seed].ids
    for seed, result in runs.items():
        if not np.array_equal(result.ids, ids):
            raise SystemExit(f"adapter rows at seed {seed} differ from seed {model_seed}")
    y = truth.set_index("row").loc[ids, module.TARGET].to_numpy()

    dirs = sorted(p for p in work.iterdir() if p.is_dir() and p.name.startswith("seed"))
    if len(dirs) < 2:
        raise SystemExit("need two original runs, seed_a and seed_b")
    originals = {
        d.name: subset(
            pd.read_csv(next(d.glob("*.csv")))[column].to_numpy(), truth["row"].to_numpy(), ids
        )
        for d in dirs
    }

    def cmp(p: np.ndarray) -> np.ndarray:
        return comparable(p, task, share)

    for d, p in originals.items():
        print(f"original {d}: {name} {quality(y, p):.5f}")
    # A binary adapter returns labels, so its own AUC comes from run(), not from its predictions.
    for seed, result in runs.items():
        print(f"adapter seed {seed}: {name} {result.metric:.5f}")
    first, second = (cmp(originals[d.name]) for d in dirs[:2])
    noise_original = disagreement(first, second, task)
    noise_adapter = {
        f"{a}-{b}": disagreement(cmp(runs[a].predictions), cmp(runs[b].predictions), task)
        for a, b in combinations(ADAPTER_SEEDS, 2)
    }
    threshold = max(noise_original, *noise_adapter.values())
    divergence = disagreement(cmp(runs[model_seed].predictions), first, task)
    print(f"rows compared: {len(ids)} of {len(truth)}")
    print(f"noise   original {dirs[0].name} vs {dirs[1].name}: {noise_original:.4f}")
    for pair, value in noise_adapter.items():
        print(f"noise   adapter {pair}: {value:.4f}")
    print(f"threshold: {threshold:.4f}")
    print(f"diverge adapter seed {model_seed} vs original {dirs[0].name}: {divergence:.4f}")
    print("equivalent" if divergence <= threshold else "not_equivalent")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_only(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
    else:
        saved_dir = Path(sys.argv[5]) if len(sys.argv) > 5 else None
        main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], saved_dir)
