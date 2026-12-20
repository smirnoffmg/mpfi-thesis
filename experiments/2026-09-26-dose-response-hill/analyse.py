"""Criteria D1–D4 of hypothesis.md over results/*.json."""

import json
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).parent
SYNTH = HERE.parents[0] / "2026-09-25-synthetic-variants"
DOSES = ("0.01", "0.03", "0.1", "0.3", "1.0")
BOOT = 2000


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def boot_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    n = len(x)
    draws = [rho(x[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(BOOT))]
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(low), float(high)


def table(key: str) -> pd.DataFrame:
    rows = []
    for path in sorted((HERE / "results").glob("v*.json")):
        r = json.loads(path.read_text())
        row: dict[str, float | str] = {"vid": r["vid"], "floor": r["noise_floor"]}
        for d in DOSES:
            row[d] = statistics.median(r[key][d])
        rows.append(row)
    return pd.DataFrame(rows).set_index("vid")


def report(key: str, summary: pd.DataFrame) -> list[str]:
    t = table(key).join(summary)
    t["auc"] = t[list(DOSES)].mean(axis=1)
    t["auc_net"] = t["auc"] - t["floor"]
    lines = [f"== {key} (n = {len(t)})", "median churn by dose: "
             + ", ".join(f"{d}: {t[d].median():.4f}" for d in DOSES)
             + f"; floor {t['floor'].median():.4f}"]
    x, y = t["0.1"].to_numpy(), t["1.0"].to_numpy()
    lines.append(f"D1 rho(churn 0.1, churn 1.0) = {rho(x, y):.3f} CI {boot_ci(x, y)}")
    for a, b in (("0.01", "0.1"), ("0.01", "1.0"), ("0.03", "0.3")):
        lines.append(f"   rho({a}, {b}) = {rho(t[a].to_numpy(), t[b].to_numpy()):.3f}")
    for pred in ("length", "pdd", "pdd_spec", "wpdd", "n_ld"):
        for out in ("auc", "auc_net", "0.1", "1.0"):
            p, o = t[pred].to_numpy(dtype=float), t[out].to_numpy()
            lines.append(f"D2 rho({pred}, {out}) = {rho(p, o):.3f} CI "
                         + "({:.3f}, {:.3f})".format(*boot_ci(p, o)))
    jump = (t["0.01"] >= 0.5 * t["1.0"]).mean()
    net_jump = ((t["0.01"] - t["floor"]) >= 0.5 * (t["1.0"] - t["floor"])).mean()
    diffs = np.diff(t[list(DOSES)].to_numpy(), axis=1)
    nonmono = (diffs < -t["floor"].to_numpy()[:, None]).any(axis=1).mean()
    lines.append(f"D3 share churn(0.01) >= 0.5 churn(1.0): {jump:.3f}; "
                 f"net of floor: {net_jump:.3f}; non-monotone (drop > floor): {nonmono:.3f}")
    lines.append(f"   median churn(0.01)/floor = {(t['0.01'] / t['floor']).median():.3f}")
    m, e = t["0.1"].to_numpy(), t["mss_churn"].to_numpy()
    lines.append(f"D4 rho(churn 0.1 here, mss_churn E21) = {rho(m, e):.3f}")
    t.to_csv(HERE / f"table_{key}.csv")
    return lines


def main() -> None:
    summary = pd.read_csv(SYNTH / "summary.csv").set_index("vid")
    summary = summary[["length", "pdd", "pdd_spec", "wpdd", "n_ld", "mss_churn", "churn_median"]]
    lines = report("curve", summary) + [""] + report("curve_real", summary)
    text = "\n".join(lines)
    (HERE / "analysis.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
