"""Rebuild dropoff_datetime, a training-only column the script parses (line 96) but never uses.

The competition frame drops it (12.10/12); in the Kaggle data it is pickup_datetime plus
trip_duration seconds. Usage: build_train.py WORKDIR (reads train_part.csv, writes train.csv).
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
pickup = pd.to_datetime(train["pickup_datetime"], format="%Y-%m-%d %H:%M:%S")
dropoff = pickup + pd.to_timedelta(train["trip_duration"].astype(int), unit="s")
train.insert(train.columns.get_loc("pickup_datetime") + 1, "dropoff_datetime",
             dropoff.dt.strftime("%Y-%m-%d %H:%M:%S"))
train.to_csv(work / "train.csv", index=False)
print(work / "train.csv", len(train))
