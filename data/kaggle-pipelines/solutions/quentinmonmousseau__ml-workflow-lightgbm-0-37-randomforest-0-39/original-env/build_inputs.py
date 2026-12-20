"""E71: the author's train.csv for the training part — dropoff_datetime put back.

Usage: build_inputs.py WORKDIR
The shared frame drops dropoff_datetime (a column of the training table only, 12.10/12);
cell 34 drops it by name, so the original needs it to run. It is taken by id from the
competition's train.zip and put after pickup_datetime, where Kaggle's train.csv has it.
Writes WORKDIR/train_author.csv; the model never sees the column.
"""

import sys
from pathlib import Path

import pandas as pd

RAW = Path.home() / "my/masters/dataset/kaggle_data/nyc-taxi-trip-duration/data/train.zip"

work = Path(sys.argv[1])
part = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
raw = pd.read_csv(RAW, usecols=["id", "dropoff_datetime"], dtype=str)
dropoff = part["id"].map(raw.set_index("id")["dropoff_datetime"])
assert dropoff.notna().all()
part.insert(part.columns.get_loc("pickup_datetime") + 1, "dropoff_datetime", dropoff)
part.to_csv(work / "train_author.csv", index=False)
print(work / "train_author.csv", len(part))
