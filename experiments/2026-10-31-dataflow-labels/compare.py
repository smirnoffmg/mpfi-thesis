"""Manual depth labels against mpfi.dataflow col_pdd (criteria R1-R3 in protocol.md)."""

import json
from pathlib import Path

import pandas as pd
from scipy import stats

from mpfi.dataflow import flow_components

HERE = Path(__file__).parent
SOURCES = HERE.parents[1] / "dataset/kaggle_solutions/_mpfi"

labels = [json.loads(line) for line in (HERE / "labels.jsonl").read_text().splitlines()]
rows = []
for label in labels:
    source = (SOURCES / label["ref"].replace("/", "__") / "main.py").read_text(
        errors="replace"
    )
    tool = flow_components(source)
    rows.append(
        {
            "ref": label["ref"],
            "manual": label["pdd"] if label["pdd"] is not None else 0,
            "col_pdd": tool.col_pdd,
            "op_pdd": tool.op_pdd,
            "fit_manual": label["fit_line"],
            "fit_tool": tool.sink_line,
            "confidence": label["confidence"],
        }
    )
df = pd.DataFrame(rows)
df["fit_match"] = [
    (pd.isna(a) and pd.isna(b)) or a == b for a, b in zip(df.fit_manual, df.fit_tool)
]
df["zero_match"] = (df.manual == 0) == (df.col_pdd == 0)
r1 = stats.spearmanr(df.manual, df.col_pdd).statistic
r1_op = stats.spearmanr(df.manual, df.op_pdd).statistic
print(df.to_string(index=False))
print()
print(f"R1 rho(manual, col_pdd) = {r1:.2f}  (criterion >= 0.7)  | op_pdd: {r1_op:.2f}")
print(f"R2 zero/non-zero agree  = {df.zero_match.sum()}/20  (criterion >= 18)")
print(f"R3 final fit line agree = {df.fit_match.sum()}/20  (criterion >= 18)")
(HERE / "results.csv").write_text(df.to_csv(index=False))
