"""E75: criteria Л1–Л3 and expectations О1–О4 of hypothesis.md over the ladder queue.

Usage: uv run --project ~/my/masters/scripts python analyse.py [OUT.txt]

Net churn, inertness and failures are computed by E73's code (screening.instances), so the
two experiments share one definition of c. The bootstrap interval of ρ in Л2 is not in the
preregistration and is reported unscored: with about 20 pipelines a point ρ alone says
little about how close it is to 0.9 (Wasserman, All of Statistics, с. 113: ρ = 0.78 at
n = 15 has a percentile interval of .46–.96).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-10-29-catalog-screening"))
import screening  # noqa: E402

LADDER = screening.MASTERS / "dataset/ces/ladder/queue.db"
TYPES = ("sentinel", "column_swap")
DOSES = ("0.01", "0.1", "0.3", "0.5")
L1_SHARE = 0.8
L2_RHO = 0.9
BOOT = 2000


def split_dose(records: pd.DataFrame) -> pd.DataFrame:
    named = records.type.str.partition("@")
    return records.assign(type=named[0], dose=named[2])


def ladder() -> pd.DataFrame:
    keep = lambda t: t.partition("@")[0] in TYPES  # noqa: E731
    return split_dose(screening.collect(LADDER, keep))


def by_pipeline(records: pd.DataFrame, kind: str) -> pd.DataFrame:
    """c of the type per pipeline (mean over columns), one column per dose."""
    done = records[(records.type == kind) & (records.status == "done")]
    return done.pivot_table(index="slug", columns="dose", values="c", aggfunc="mean")


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def boot_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    n = len(x)
    draws = [rho(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def l1(table: pd.DataFrame) -> tuple[bool, str]:
    both = table[["0.01", "0.5"]].dropna()
    share = float((both["0.5"] > both["0.01"]).mean())
    return share >= L1_SHARE, f"{share:.2f} ({len(both)} пайплайнов с обеими долями)"


def l2(table: pd.DataFrame) -> tuple[bool, str]:
    full = table[list(DOSES)].dropna()
    area = full.mean(axis=1)
    x, y = full["0.1"].to_numpy(), area.to_numpy()
    value = rho(x, y)
    low, high = boot_ci(x, y)
    return value >= L2_RHO, (f"ρ(c(0,1), A) = {value:.3f} ({len(full)} пайплайнов); "
                             f"бутстреп 95 % {low:.3f}–{high:.3f} (не засчитывается)")


def l3(records: pd.DataFrame, kind: str) -> tuple[bool, str]:
    per_pipeline = by_pipeline(records, kind)["0.1"].dropna()
    mu = float(per_pipeline.abs().mean())
    return mu >= screening.K1_THRESHOLD, f"μ* = {mu:.4f} ({per_pipeline.size} пайплайнов)"


def doses(records: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Per dose: instance statuses, failed share of runs, inert share, О2's share."""
    lines = []
    for dose in DOSES:
        own = records[(records.type == kind) & (records.dose == dose)]
        settled = own[own.status.isin(["done", "inert"])]
        weak = (settled.status == "inert") | (settled.c.fillna(0) <= 0)
        runs = own.runs_done.sum() + own.runs_failed.sum()
        lines.append({
            "dose": dose,
            "instances": {s: int((own.status == s).sum())
                          for s in ("done", "inert", "skipped", "failed", "pending")},
            "failed_runs": float(own.runs_failed.sum() / runs) if runs else float("nan"),
            "inert": float((own.status == "inert").sum() / len(own)) if len(own) else float("nan"),
            "inert_or_c<=0": float(weak.mean()) if len(settled) else float("nan"),
        })
    return pd.DataFrame(lines).set_index("dose")


def against_e73(records: pd.DataFrame, kind: str) -> str:
    old = screening.collect(screening.SCREENING, lambda t: t == kind)
    old = old[old.status == "done"].set_index(["slug", "column"]).c
    new = records[(records.type == kind) & (records.dose == "0.1") & (records.status == "done")]
    new = new.set_index(["slug", "column"]).c
    both = pd.concat([old.rename("e73"), new.rename("e75")], axis=1).dropna()
    return f"ρ = {rho(both.e73.to_numpy(), both.e75.to_numpy()):.3f} ({len(both)} ячеек)"


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else None
    out = open(target, "w") if target else sys.stdout
    records = ladder()
    slugs = sorted(records.slug.unique())
    e72 = screening.collect(screening.E72, lambda t: t == "mean_imputation", slugs)
    pending = int((records.status == "pending").sum())
    print(f"Пайплайнов с обеими базами: {len(slugs)}; экземпляров pending: {pending}", file=out)

    verdict: dict[str, dict[str, bool]] = {}
    for kind in TYPES:
        table = by_pipeline(records, kind)
        print(f"\n== {kind}", file=out)
        print("медиана c по пайплайнам: " + ", ".join(
            f"{d}: {table[d].median():.4f}" for d in DOSES if d in table), file=out)
        print(doses(records, kind).to_string(), file=out)
        verdict[kind] = {}
        for label, (ok, text) in (("Л1", l1(table)), ("Л2", l2(table)), ("Л3", l3(records, kind))):
            verdict[kind][label] = ok
            print(f"{label} {'выполнен' if ok else 'не выполнен'}: {text}", file=out)
        print(f"📏 c при 0,1 против E73 по ячейкам: {against_e73(records, kind)}", file=out)

    print("\nКритерии по обоим типам:", file=out)
    for label in ("Л1", "Л2", "Л3"):
        ok = all(verdict[k][label] for k in TYPES)
        print(f"  {label}: {'выполнен' if ok else 'не выполнен'} — "
              + ", ".join(f"{k} {verdict[k][label]}" for k in TYPES), file=out)
    one_dose = all(verdict[k]["Л2"] for k in TYPES)
    print(f"  Решение: {'одна доля 0,1' if one_dose else 'лестница из четырёх долей и A'}",
          file=out)

    print("\nОжидания:", file=out)
    print(f"  О1 Л1 у обоих типов: {all(verdict[k]['Л1'] for k in TYPES)}", file=out)
    for kind in TYPES:
        share = doses(records, kind).loc["0.01", "inert_or_c<=0"]
        print(f"  О2 {kind}: при 0,01 инертны или c ≤ 0 {share:.2f} экземпляров "
              f"(ожидалось > 0,5: {share > 0.5})", file=out)
    print(f"  О3 Л2 не выполнится: {not one_dose}", file=out)
    both = pd.concat([records.assign(type=records.type + "@" + records.dose), e72],
                     ignore_index=True)
    for dose in DOSES:
        d = screening.duplicate(both, f"sentinel@{dose}", "mean_imputation")
        mark = "О4" if dose == "0.5" else "  "
        print(f"  {mark} sentinel@{dose} ~ mean_imputation: {d}", file=out)


if __name__ == "__main__":
    main()
