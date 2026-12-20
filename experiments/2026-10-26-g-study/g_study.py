"""G-study of CES on the finished pipelines of the G-study queue (hypothesis.md).

Usage: uv run --project ~/my/masters/scripts python g_study.py [OUT.txt] [--drop TYPE ...]

--drop leaves the named types out of CES: a variant chosen after seeing the data, so its
output says it is not counted against the criteria of hypothesis.md.

Churn of a disturbance j at model seed s (protocol v2, «Мера CES», E47):
u_j(s) = mean over s' != s of churn(disturbed_s, baseline_s') - f, where f is the mean
churn between baselines of different seeds; a failed run gives 1 (03.10/8), a skipped
one is left out, an inert one (paired churn 0 at every seed) is left out and counted.
Noise is one instance per column, its value the mean over the doses (AUC, E57). A type's
value is the mean over its instances; CES is the mean over types of value / reference,
the reference being the type's median over pipelines of the same task (03.10/5, mFR).
Variants that disturb the evaluation procedure stay out (03.10/7).

Variance components by REML (statsmodels MixedLM: competition the group, pipeline a
variance component inside it, seeds the residual), and by ANOVA as a check.
"""

import ast
import itertools
import sqlite3
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from mpfi import ces

MASTERS = Path(__file__).resolve().parents[2]
QUEUE = MASTERS / "dataset/ces/g-study/queue.db"
RESULTS = QUEUE.parent / "results"
SOLUTIONS = MASTERS / "data/kaggle-pipelines/solutions"
DATA = MASTERS / "dataset/ces/data"
SEEDS_D = (1, 2, 5, 10)
BOOT = 500


def constants(slug: str) -> dict[str, str]:
    tree = ast.parse((SOLUTIONS / slug / "adapter.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("COMPETITION", "TASK", "TARGET"):
                    out[target.id] = node.value.value
    return out


def type_of(perturbation: str) -> tuple[str, str]:
    """(type, instance) of a disturbance name."""
    if perturbation.startswith("gaussian_noise"):
        return "noise", perturbation.partition("(")[2][:-1]
    for name in ("mean_imputation", "zero_fill"):
        if perturbation.startswith(name + "("):
            return name, perturbation[len(name) + 1 : -1]
    if perturbation.startswith(("drop_half:", "drop_all")):
        return "drop_steps", perturbation
    if perturbation.startswith("swap:"):
        return "swap", perturbation
    if perturbation.startswith("drop_feature:"):
        return "drop_feature", perturbation
    if perturbation.startswith(("replace_scaler:", "replace_encoder:")):
        return "replace", perturbation
    if perturbation.startswith("model."):
        return "model", perturbation
    raise ValueError(perturbation)


def load(path: str) -> pd.Series:
    stored = np.load(RESULTS / path, allow_pickle=False)
    ids, values = stored["ids"], stored["values"]
    keep = ids >= 0  # rows an oversampler made exist in one run only
    return pd.Series(values[keep], index=ids[keep])


def churn_fn(task: str, scale: float):
    if task == "regression":
        return lambda a, b: ces.regression_churn(a, b, scale)
    return ces.label_churn


def paired(fn, a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    return fn(a.loc[common].to_numpy(), b.loc[common].to_numpy())


def pipeline_cells(slug: str, rows: pd.DataFrame, info: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """One row per (type, instance, seed) with the net churn; and counts for the report."""
    scale = 1.0
    if info["TASK"] == "regression":
        frame = pd.read_parquet(DATA / slug / "frame.parquet", columns=[info["TARGET"]])
        scale = float(frame[info["TARGET"]].std())
    fn = churn_fn(info["TASK"], scale)
    base_rows = rows[rows.level == "baseline"].set_index("seed")
    base = {s: load(p) for s, p in base_rows.predictions.items()}
    seeds = sorted(base)
    floor = statistics.fmean(paired(fn, base[a], base[b]) for a, b in itertools.combinations(seeds, 2))

    raw: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    inert_check: dict[tuple[str, str], list[float]] = defaultdict(list)
    counts = defaultdict(lambda: defaultdict(int))
    for (level, perturbation, kind), group in rows[rows.level.isin(["mss", "pps"])].groupby(
        ["level", "perturbation", "kind"]
    ):
        kind_type, instance = type_of(perturbation)
        if kind == "evaluation":
            counts[kind_type]["evaluation"] += 1
            continue
        states = set(group.status)
        if "skipped" in states:
            counts[kind_type]["skipped"] += 1
            continue
        failed = "failed" in states
        counts[kind_type]["failed" if failed else "done"] += 1
        for row in group.itertuples():
            if failed:
                raw[(kind_type, instance)][row.seed].append(1.0)
                inert_check[(kind_type, instance)].append(1.0)
                continue
            run = load(row.predictions)
            others = [paired(fn, run, base[s]) for s in seeds if s != row.seed]
            raw[(kind_type, instance)][row.seed].append(statistics.fmean(others) - floor)
            inert_check[(kind_type, instance)].append(paired(fn, run, base[row.seed]))

    cells = []
    for key, by_seed in raw.items():
        if all(v == 0 for v in inert_check[key]):
            counts[key[0]]["inert"] += 1
            continue
        for seed, values in by_seed.items():  # several doses of one column average here
            cells.append({"type": key[0], "instance": key[1], "seed": seed,
                          "churn": statistics.fmean(values),
                          "failed": all(v == 1.0 for v in values) and key[0] != "noise"})
    return pd.DataFrame(cells), {"floor": floor, "counts": counts, "task": info["TASK"]}


def components(y: pd.DataFrame, value: str) -> dict[str, float]:
    """REML σ² of competition, pipeline within competition and seed within pipeline."""
    n_s = y.groupby("pipeline").size().min()
    twins = int((y.groupby("competition").pipeline.nunique() == 2).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(f"{value} ~ 1", y, groups="competition", re_formula="1",
                          vc_formula={"pipeline": "0 + C(pipeline)"}).fit(reml=True)
    return {"competition": float(fit.cov_re.iloc[0, 0]), "pipeline:competition": float(fit.vcomp[0]),
            "seed:pipeline": float(fit.scale), "n_seeds": n_s, "pairs": twins,
            "converged": bool(fit.converged)}


def components_anova(y: pd.DataFrame, value: str) -> dict[str, float]:
    """The same by the method of moments; within-competition spread from the pairs only."""
    n_s = y.groupby("pipeline").size().min()
    by_p = y.groupby(["competition", "pipeline"])[value]
    e = float(by_p.var(ddof=1).mean())
    means = by_p.mean().reset_index()
    twins = means.groupby("competition").filter(lambda g: len(g) == 2)
    if twins.empty:
        pc = float("nan")
    else:
        ms = float((twins.groupby("competition")[value].var(ddof=1) * n_s).mean())
        pc = max(0.0, (ms - e) / n_s)
    total = float(means[value].var(ddof=1))
    c = max(0.0, total - (pc if pc == pc else 0.0) - e / n_s)
    return {"competition": c, "pipeline:competition": pc, "seed:pipeline": e, "n_seeds": n_s,
            "pairs": int(twins.competition.nunique())}


def rho(comp: dict[str, float], n_s: float, within: bool = True) -> float:
    true = comp["pipeline:competition"] if within else comp["pipeline:competition"] + comp["competition"]
    return true / (true + comp["seed:pipeline"] / n_s) if true + comp["seed:pipeline"] > 0 else float("nan")


def bootstrap(y: pd.DataFrame, value: str, n_s: int, rng: np.random.Generator) -> tuple[float, float]:
    comps = y.competition.unique()
    draws = []
    for _ in range(BOOT):
        pick = rng.choice(comps, len(comps), replace=True)
        parts = [y[y.competition == c].assign(competition=f"{c}#{k}",
                                              pipeline=lambda d, k=k: d.pipeline + f"#{k}")
                 for k, c in enumerate(pick)]
        sample = pd.concat(parts, ignore_index=True)  # a competition drawn twice repeats its rows
        if not (sample.groupby("competition").pipeline.nunique() == 2).any():
            continue  # no pair, no within-competition spread to estimate
        try:
            draws.append(rho(components(sample, value), n_s))
        except np.linalg.LinAlgError:
            continue  # REML degenerate on this draw; the share is reported below
    print(f"bootstrap: {len(draws)} of {BOOT} draws estimated", file=sys.stderr)
    draws = [d for d in draws if d == d]
    return (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))) if draws else (float("nan"),) * 2


def main() -> None:
    args = sys.argv[1:]
    drop = set(args[args.index("--drop") + 1 :]) if "--drop" in args else set()
    args = args[: args.index("--drop")] if "--drop" in args else args
    out = Path(args[0]) if args else Path(__file__).with_name("interim.txt")
    conn = sqlite3.connect(QUEUE)
    tasks = pd.read_sql("select repo, level, perturbation, kind, seed, status, predictions from tasks", conn)
    open_repos = set(tasks[tasks.status.isin(["pending", "running"])].repo)
    finished = sorted(set(tasks.repo) - open_repos)
    lines = [f"Промежуточный расчёт: {len(finished)} законченных пайплайнов из {tasks.repo.nunique()}; "
             f"не готовы: {', '.join(sorted(open_repos))}", ""]
    if drop:
        lines[1:1] = [f"БЕЗ ТИПОВ {', '.join(sorted(drop))} — разбор после просмотра данных, "
                      "в критерии hypothesis.md не засчитывается"]

    all_cells, meta = [], {}
    for slug in finished:
        info = constants(slug)
        cells, m = pipeline_cells(slug, tasks[tasks.repo == slug], info)
        cells["pipeline"], cells["competition"], cells["task"] = slug, info["COMPETITION"], info["TASK"]
        all_cells.append(cells)
        meta[slug] = m
    cells = pd.concat(all_cells, ignore_index=True)
    cells = cells[~cells.type.isin(drop)]

    # Type value per pipeline and seed; references per task (mFR, 03.10/5).
    for rule in ("count_as_one", "exclude"):
        use = cells if rule == "count_as_one" else cells[~cells.failed]
        typed = use.groupby(["competition", "pipeline", "task", "type", "seed"]).churn.mean().reset_index()
        ref = typed.groupby(["pipeline", "task", "type"]).churn.mean().groupby(["task", "type"]).median()
        typed["ref"] = [ref.get((t, k), np.nan) for t, k in zip(typed.task, typed.type)]
        bad = typed.ref <= 0
        typed["norm"] = typed.churn / typed.ref.where(~bad)
        y = typed.dropna(subset=["norm"]).groupby(["competition", "pipeline", "seed"]).norm.mean().reset_index()
        comp = components(y, "norm")
        check = components_anova(y, "norm")
        low, high = bootstrap(y, "norm", 5, np.random.default_rng(20261026))
        lines += [f"== CES (mFR), падения: {rule}",
                  f"σ² соревнование {comp['competition']:.4f}; пайплайн внутри соревнования "
                  f"{comp['pipeline:competition']:.4f} (пар {comp['pairs']}); seed внутри пайплайна "
                  f"{comp['seed:pipeline']:.4f} (REML, сошлось: {comp['converged']})",
                  f"  ANOVA: соревнование {check['competition']:.4f}; пайплайн внутри соревнования "
                  f"{check['pipeline:competition']:.4f}; seed {check['seed:pipeline']:.4f}",
                  "Eρ² внутри соревнования при n_s = " + ", ".join(
                      f"{n}: {rho(comp, n):.3f}" for n in SEEDS_D)
                  + f"; при 5 seed 95 % бутстрэп по соревнованиям [{low:.3f}; {high:.3f}]",
                  "Eρ² без учёта соревнований при n_s = " + ", ".join(
                      f"{n}: {rho(comp, n, within=False):.3f}" for n in SEEDS_D),
                  f"типы с опорным уровнем ≤ 0 (вне CES): "
                  + (", ".join(sorted({f'{t}/{k}' for t, k in ref.index if ref[(t, k)] <= 0})) or "нет"),
                  ""]
        if rule == "count_as_one":
            lines += ["Опорные уровни (медиана среднего churn типа по пайплайнам, внутри типа задачи):"]
            lines += [f"  {t:11} {k:16} {v:.4f}" for (t, k), v in ref.items()]
            lines += [""]
            per_pipe = y.groupby(["competition", "pipeline"]).norm.agg(["mean", "std"]).reset_index()
            lines += ["CES по пайплайнам (среднее по 5 seed ± sd):"]
            lines += [f"  {r.competition[:28]:28} {r.pipeline[:40]:40} {r['mean']:.3f} ± {r['std']:.3f}"
                      for _, r in per_pipe.iterrows()]
            lines += [""]

    # Per type: seeds and instances as error; μ* table (E55).
    lines += ["По типам (сырой net churn, падения = 1): пайплайнов, μ* = среднее |c|, σ между пайплайнами, "
              "σ² seed:пайплайн, σ² экземпляр:пайплайн, доли done/failed/inert/skipped/evaluation"]
    for kind_type, group in cells.groupby("type"):
        per_inst = group.groupby(["pipeline", "instance"]).churn.mean()
        inst_var = float(per_inst.groupby("pipeline").var(ddof=1).mean()) if per_inst.groupby("pipeline").size().max() > 1 else float("nan")
        seed_var = float(group.groupby(["pipeline", "instance"]).churn.var(ddof=1).mean())
        per_pipe = group.groupby("pipeline").churn.mean()
        counts = defaultdict(int)
        for m in meta.values():
            for k, v in m["counts"].get(kind_type, {}).items():
                counts[k] += v
        total = sum(counts.values()) or 1
        shares = "/".join(f"{counts[k] / total:.2f}" for k in ("done", "failed", "inert", "skipped", "evaluation"))
        lines.append(f"  {kind_type:16} n={per_pipe.size:2} μ*={group.churn.abs().mean():.4f} "
                     f"σ={per_pipe.std(ddof=1):.4f} seed={seed_var:.5f} inst={inst_var:.5f} доли {shares}")
    lines += ["", "Тип без пайплайнов в списке не применим нигде. Порядок долей: done/failed/inert/skipped/evaluation."]

    mi = cells[cells.type == "mean_imputation"].groupby(["pipeline", "instance", "seed"]).churn.mean()
    zf = cells[cells.type == "zero_fill"].groupby(["pipeline", "instance", "seed"]).churn.mean()
    both = pd.concat([mi.rename("mi"), zf.rename("zf")], axis=1).dropna()
    if len(both) > 2:
        lines += [f"Дубли E55: ρ Спирмена(mean_imputation, zero_fill) по ячейкам = "
                  f"{both.mi.corr(both.zf, method='spearman'):.3f}, доля совпадающих до 1e-4 = "
                  f"{float((abs(both.mi - both.zf) < 1e-4).mean()):.2f}"]
    lines += ["", "Фон f по пайплайнам: " + ", ".join(f"{s.split('__')[0]} {m['floor']:.4f}" for s, m in meta.items())]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
