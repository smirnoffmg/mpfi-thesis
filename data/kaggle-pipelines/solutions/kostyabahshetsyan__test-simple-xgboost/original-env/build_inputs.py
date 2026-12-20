"""E71: the author's six input files from parts.py's train_part.csv and test_part.csv.

Usage: build_inputs.py WORKDIR
Columns go to train_/test_ numeric, date and categorical as in the Kaggle files' headers
(each with Id); the rows are those of the shared parts, in their order.
"""

import sys
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/bosch-production-line-performance/data"
work = Path(sys.argv[1])
for part, prefix in (("train_part", "train"), ("test_part", "test")):
    table = pd.read_csv(work / f"{part}.csv", dtype=str, keep_default_na=False)
    for kind in ("numeric", "date", "categorical"):
        header = pd.read_csv(KAGGLE / f"train_{kind}.csv.zip", nrows=0).columns
        columns = [c for c in header if c in table.columns]
        table[columns].to_csv(work / f"{prefix}_{kind}.csv", index=False)
        print(prefix, kind, len(table), len(columns))
