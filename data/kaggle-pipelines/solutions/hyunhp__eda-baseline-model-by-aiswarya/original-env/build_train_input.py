"""E71 input for the original: the training part with dropoff_datetime restored.

The competition frame drops dropoff_datetime, a column of Kaggle's train only (12.10/12);
the author's cells 4 and 12 parse it and build dropoff features that cell 78 drops before
any model. Kaggle defines trip_duration as dropoff minus pickup in seconds, so the column
is rebuilt as pickup_datetime + trip_duration, in Kaggle's format. Column order as in
Kaggle's train.csv.

Usage: build_train_input.py WORKDIR   (reads train_part.csv, writes train_input.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
pickup = pd.to_datetime(train["pickup_datetime"], format="%Y-%m-%d %H:%M:%S")
dropoff = pickup + pd.to_timedelta(train["trip_duration"].astype(int), unit="s")
train.insert(3, "dropoff_datetime", dropoff.dt.strftime("%Y-%m-%d %H:%M:%S"))
train.to_csv(work / "train_input.csv", index=False)
print(work / "train_input.csv", train.shape)
