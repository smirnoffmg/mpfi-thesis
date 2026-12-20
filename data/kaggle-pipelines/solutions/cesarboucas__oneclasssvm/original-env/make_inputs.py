"""E71: the author's four input files from tools/parts.py's train_part.csv and test_part.csv.

Usage: make_inputs.py WORKDIR — writes WORKDIR/input/{train,test}_{date,numeric}.csv. Date
columns (the 18 the adapter joins from train_date) go to *_date.csv with Id, every other
column to *_numeric.csv; rows and columns keep the order of the parts, which is the
order of the Kaggle files. Values are written as parts.py wrote them (float64 shortest repr).
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
(work / "input").mkdir(parents=True, exist_ok=True)
for part, name in (("train_part", "train"), ("test_part", "test")):
    frame = pd.read_csv(work / f"{part}.csv", dtype=str, keep_default_na=False)
    dates = [c for c in frame.columns if "_D" in c]
    frame[["Id", *dates]].to_csv(work / "input" / f"{name}_date.csv", index=False)
    frame.drop(columns=dates).to_csv(work / "input" / f"{name}_numeric.csv", index=False)
    print(name, frame.shape, len(dates))
