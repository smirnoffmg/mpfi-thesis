"""E71: the author's input files from the shared parts (tools/parts.py).

Usage: build_inputs.py PARTS_DIR OUT_DIR [KAGGLE_DATA_DIR]
train_part.csv / test_part.csv hold the frame of the adapter: train_numeric columns and the
date columns of train_date for the same Ids. They are split back into the author's
train_numeric, train_date, test_numeric, test_date (.csv.zip, as the notebook reads them);
train_categorical, read by the notebook only for a display, gets the training rows of the
Kaggle file.
"""

import re
import sys
from pathlib import Path

import pandas as pd

DATE = re.compile(r"L\d+_S\d+_D\d+$")
parts, out = Path(sys.argv[1]), Path(sys.argv[2])
kaggle = Path(sys.argv[3]) if len(sys.argv) > 3 else (
    Path.home() / "my/masters/dataset/kaggle_data/bosch-production-line-performance/data")
out.mkdir(parents=True, exist_ok=True)
ids = None
for part, prefix in (("train_part.csv", "train"), ("test_part.csv", "test")):
    table = pd.read_csv(parts / part, low_memory=False)
    dates = [c for c in table.columns if DATE.match(c)]
    numeric = [c for c in table.columns if c not in dates]
    table[numeric].to_csv(out / f"{prefix}_numeric.csv.zip", index=False)
    table[["Id", *dates]].to_csv(out / f"{prefix}_date.csv.zip", index=False)
    if prefix == "train":
        ids = set(table["Id"])
chunks = [c[c["Id"].isin(ids)] for c in pd.read_csv(
    kaggle / "train_categorical.csv.zip", chunksize=50000, low_memory=False)]
pd.concat(chunks).to_csv(out / "train_categorical.csv.zip", index=False)
print(out)
