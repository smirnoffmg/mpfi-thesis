"""E71: the author's six input files for the shared training part and holdout.

Usage: make_inputs.py WORKDIR [KAGGLE_DATA]
Reads WORKDIR/train_part.csv and test_part.csv (tools/parts.py) and writes WORKDIR/input/
{train,test}_{numeric,date,categorical}.csv: the numeric file is the part's own columns of
train_numeric (with Response for training only), the date and categorical files are the
rows of the competition's train_date and train_categorical for the part's Ids, every
column, in Id order as on Kaggle.
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
kaggle = Path(sys.argv[2]) if len(sys.argv) > 2 else (
    Path.home() / "my/masters/dataset/kaggle_data/bosch-production-line-performance/data")
out = work / "input"
out.mkdir(parents=True, exist_ok=True)
numeric_columns = pd.read_csv(kaggle / "train_numeric.csv.zip", nrows=0).columns.tolist()
for part, name in (("train_part.csv", "train"), ("test_part.csv", "test")):
    frame = pd.read_csv(work / part, low_memory=False)
    columns = [c for c in numeric_columns if c in frame.columns]
    frame = frame.sort_values("Id")
    frame[columns].to_csv(out / f"{name}_numeric.csv", index=False)
    ids = set(frame["Id"])
    for table in ("date", "categorical"):
        chunks = pd.read_csv(kaggle / f"train_{table}.csv.zip", chunksize=50000, dtype=str)
        rows = pd.concat(chunk[chunk["Id"].astype(int).isin(ids)] for chunk in chunks)
        rows.to_csv(out / f"{name}_{table}.csv", index=False)
    print(name, len(frame), len(columns))
