"""E73: the preregistered screening of candidate CES disturbances (hypothesis.md).

Usage: uv run --project ~/my/masters/scripts python screening.py [OUT.txt] [--check-e72]

Net churn of a disturbance at model seed s, as in E72 (g_study.py, E47): churn of the
disturbed run against the baseline of the other seed, less f, the churn between the two
baselines. An instance (type × column) is inert when its paired churn is 0 at both seeds,
skipped when it cannot be made, failed when a run raises; failures stay out of c and
count for K4 only. --check-e72 runs the duplicate test on E72's own types alone, a check
of the code against a result already known (mean_imputation = zero_fill, E72).
"""

import ast
import itertools
import sqlite3
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mpfi import ces
from scipy.stats import spearmanr

MASTERS = Path(__file__).resolve().parents[2]
SCREENING = MASTERS / "dataset/ces/screening/queue.db"
E72 = MASTERS / "dataset/ces/g-study/queue.db"
SOLUTIONS = MASTERS / "data/kaggle-pipelines/solutions"
DATA = MASTERS / "dataset/ces/data"
SEEDS = (0, 1)

K1_THRESHOLD = 0.037
K2_RHO = 0.9
K2_MATCH_SHARE = 0.5
K2_MATCH_TOLERANCE = 1e-4
K2_MIN_CELLS = 5
K3_PIPELINES = 10
K4_FAILED_SHARE = 0.2
PROBE = "monotone_scale"
NUMERIC_ONLY = ("partial_missing_mnar", "outliers", "unit_error", "slice_offset",
                "precision_loss", "monotone_scale")
E72_TYPES = ("mean_imputation", "zero_fill", "drop_feature", "gaussian_noise@0.1")


def constants(slug: str) -> dict[str, str]:
    tree = ast.parse((SOLUTIONS / slug / "adapter.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("TASK", "TARGET"):
                    out[target.id] = node.value.value
    return out


def type_and_column(perturbation: str) -> tuple[str, str] | None:
    """The type and the column it disturbs, or None for what the screening ignores."""
    if perturbation.startswith("drop_feature:"):
        return "drop_feature", perturbation.partition(":")[2]
    if "(" not in perturbation:
        return None
    name, _, rest = perturbation.partition("(")
    if name.startswith("gaussian_noise") and name != "gaussian_noise@0.1":
        return None
    return name, rest[:-1]


def tasks(queue: Path) -> pd.DataFrame:
    with sqlite3.connect(queue) as conn:
        return pd.read_sql(
            "select repo, level, perturbation, seed, status, error, predictions from tasks",
            conn,
        )


def predictions(queue: Path, path: str) -> pd.Series:
    stored = np.load(queue.parent / "results" / path, allow_pickle=False)
    ids, values = stored["ids"], stored["values"]
    keep = ids >= 0
    return pd.Series(values[keep], index=ids[keep])


def churn_fn(slug: str):
    info = constants(slug)
    if info["TASK"] == "regression":
        frame = pd.read_parquet(DATA / slug / "frame.parquet", columns=[info["TARGET"]])
        scale = float(frame[info["TARGET"]].std())
        return lambda a, b: ces.regression_churn(a, b, scale)
    return ces.label_churn


def paired(fn, a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    return fn(a.loc[common].to_numpy(), b.loc[common].to_numpy())


def instances(queue: Path, slug: str, rows: pd.DataFrame, keep) -> list[dict]:
    """One record per type × column: status, net churn by seed, the rejection reason."""
    fn = churn_fn(slug)
    rows = rows[rows.seed.isin(SEEDS)]
    base = {int(r.seed): predictions(queue, r.predictions)
            for r in rows[(rows.level == "baseline") & (rows.status == "done")].itertuples()}
    if set(base) != set(SEEDS):
        return []
    floor = paired(fn, base[SEEDS[0]], base[SEEDS[1]])
    out = []
    disturbed = rows[rows.level.isin(["mss", "pps"])]
    for perturbation, group in disturbed.groupby("perturbation"):
        named = type_and_column(perturbation)
        if named is None or not keep(named[0]):
            continue
        record = {"slug": slug, "type": named[0], "column": named[1],
                  "runs_done": int((group.status == "done").sum()),
                  "runs_failed": int((group.status == "failed").sum()),
                  "reason": "; ".join(sorted(set(group.error.dropna())))[:200]}
        unfinished = group.status.isin(["pending", "running"]).any()
        if (group.status == "skipped").any() or unfinished:
            record["status"] = "skipped" if (group.status == "skipped").any() else "pending"
        elif (group.status == "failed").any():
            record["status"] = "failed"
        else:
            runs = {int(r.seed): predictions(queue, r.predictions) for r in group.itertuples()}
            same = [paired(fn, runs[s], base[s]) for s in SEEDS]
            if all(v == 0 for v in same):
                record["status"] = "inert"
            else:
                record["status"] = "done"
                other = {SEEDS[0]: SEEDS[1], SEEDS[1]: SEEDS[0]}
                record["c"] = statistics.fmean(
                    paired(fn, runs[s], base[other[s]]) - floor for s in SEEDS
                )
        out.append(record)
    return out


def collect(queue: Path, keep, slugs: list[str] | None = None) -> pd.DataFrame:
    rows = tasks(queue)
    found = []
    for slug, group in rows.groupby("repo"):
        if slugs is not None and slug not in slugs:
            continue
        found += instances(queue, str(slug), group, keep)
    return pd.DataFrame(found)


def summary(records: pd.DataFrame, types: list[str]) -> pd.DataFrame:
    lines = []
    for kind in types:
        own = records[records.type == kind]
        done = own[own.status == "done"]
        per_pipeline = done.groupby("slug").c.mean()
        runs = own.runs_done.sum() + own.runs_failed.sum()
        lines.append({
            "type": kind,
            "pipelines": int(per_pipeline.size),
            "mu_star": float(per_pipeline.abs().mean()) if per_pipeline.size else float("nan"),
            "failed_share": float(own.runs_failed.sum() / runs) if runs else float("nan"),
            "instances": {s: int((own.status == s).sum())
                          for s in ("done", "inert", "skipped", "failed", "pending")},
        })
    return pd.DataFrame(lines).set_index("type")


def duplicate(records: pd.DataFrame, a: str, b: str) -> dict:
    cells = records[records.status == "done"].pivot_table(
        index=["slug", "column"], columns="type", values="c")
    if a not in cells or b not in cells:
        return {"cells": 0, "rho": float("nan"), "match": float("nan"), "duplicate": False}
    both = cells[[a, b]].dropna()
    match = float((np.abs(both[a] - both[b]) <= K2_MATCH_TOLERANCE).mean()) if len(both) else float("nan")
    rho = float(spearmanr(both[a], both[b]).statistic) if len(both) >= K2_MIN_CELLS else float("nan")
    dup = (not np.isnan(rho) and rho >= K2_RHO) or (not np.isnan(match) and match > K2_MATCH_SHARE)
    return {"cells": len(both), "rho": rho, "match": match, "duplicate": dup}


def check_e72(out) -> None:
    records = collect(E72, lambda t: t in E72_TYPES)
    print("Проверка кода на типах E72 (seed 0 и 1), не засчитывается:", file=out)
    print(summary(records, list(E72_TYPES)).to_string(), file=out)
    for a, b in itertools.combinations(E72_TYPES, 2):
        print(f"  {a} ~ {b}: {duplicate(records, a, b)}", file=out)


def screen(out) -> None:
    candidates = [p.__name__ for p in ces.CANDIDATES]
    screened = collect(SCREENING, lambda t: t in candidates)
    slugs = sorted(screened.slug.unique())
    old = collect(E72, lambda t: t in E72_TYPES, slugs)
    records = pd.concat([screened, old], ignore_index=True)

    pending = int((screened.status == "pending").sum())
    print(f"Пайплайнов с обеими базами: {len(slugs)}; экземпляров pending: {pending}", file=out)
    table = summary(records, candidates + list(E72_TYPES))
    print(table.to_string(), file=out)

    verdict: dict[str, list[str]] = {}
    for kind in candidates:
        if kind == PROBE:
            continue
        row = table.loc[kind]
        fails = []
        if not row.mu_star >= K1_THRESHOLD:
            fails.append(f"К1 μ*={row.mu_star:.4f}")
        if row.pipelines < K3_PIPELINES:
            fails.append(f"К3 пайплайнов {row.pipelines}")
        if not row.failed_share <= K4_FAILED_SHARE:
            fails.append(f"К4 падений {row.failed_share:.2f}")
        verdict[kind] = fails

    print("\nК2, пары (ячейки, ρ, доля совпадений):", file=out)
    survivors = [k for k, f in verdict.items() if not f]
    for kind in survivors:
        for old_type in E72_TYPES:
            d = duplicate(records, kind, old_type)
            print(f"  {kind} ~ {old_type}: {d}", file=out)
            if d["duplicate"]:
                verdict[kind].append(f"К2 дубль {old_type}")
    for a, b in itertools.combinations(candidates, 2):
        if PROBE in (a, b):
            continue
        d = duplicate(records, a, b)
        print(f"  {a} ~ {b}: {d}", file=out)
        if d["duplicate"] and a in survivors and b in survivors and not verdict[a]:
            verdict[b].append(f"К2 дубль {a}")

    print("\nВердикт:", file=out)
    for kind, fails in verdict.items():
        print(f"  {kind}: {'проходит' if not fails else 'снят — ' + ', '.join(fails)}", file=out)
    passed = [k for k, f in verdict.items() if not f]

    categorical = screened[(screened.type.isin(NUMERIC_ONLY))
                           & screened.reason.str.contains("is not numeric", na=False)]
    n_categorical = categorical[["slug", "column"]].drop_duplicates().shape[0]
    n_columns = screened[["slug", "column"]].drop_duplicates().shape[0]
    print("\nОжидания:", file=out)
    print(f"  О1 прошли ≥ 4: {len(passed)} — {passed}", file=out)
    for label, a, b, want in (("О2", "partial_missing", "sentinel", False),
                              ("О3", "outliers", "unit_error", True)):
        d = duplicate(records, a, b)
        print(f"  {label} {a} ~ {b} дубль = {want}: {d}", file=out)
    for kind in ("partial_missing", "partial_missing_mnar", "sentinel"):
        for old_type in ("mean_imputation", "zero_fill"):
            print(f"  О4 {kind} ~ {old_type}: {duplicate(records, kind, old_type)}", file=out)
    print(f"  О5 категориальных колонок MSS: {n_categorical} из {n_columns}; "
          f"category_typo: {verdict['category_typo'] or 'проходит'}", file=out)

    probe = screened[screened.type == PROBE]
    print("\nЗонд monotone_scale (🔎): статусы по пайплайнам", file=out)
    for slug, group in probe.groupby("slug"):
        states = dict(group.status.value_counts())
        values = [f"{c:.4f}" for c in group.c.dropna()] if "c" in group else []
        print(f"  {slug}: {states} c={values}", file=out)


def main() -> None:
    args = sys.argv[1:]
    target = next((a for a in args if not a.startswith("--")), None)
    out = open(target, "w") if target else sys.stdout
    if "--check-e72" in args:
        check_e72(out)
    else:
        screen(out)


if __name__ == "__main__":
    main()
