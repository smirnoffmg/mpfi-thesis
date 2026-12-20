"""Adds dropoff_datetime back to the training part for the original (E71).

The competition frame leaves out dropoff_datetime, a column only the Kaggle train has
(12.10/12); the author's cell 6 drops it before anything else, so the original needs it
to exist. It is rebuilt as pickup_datetime + trip_duration seconds.

Usage: build_inputs.py WORKDIR  (reads WORKDIR/train_part.csv, writes WORKDIR/train_author.csv)
"""

import sys
from pathlib import Path

import pandas as pd

work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv")
pickup = pd.to_datetime(train["pickup_datetime"])
dropoff = (pickup + pd.to_timedelta(train["trip_duration"], unit="s")).dt.strftime("%Y-%m-%d %H:%M:%S")
train.insert(train.columns.get_loc("pickup_datetime") + 1, "dropoff_datetime", dropoff)
train.to_csv(work / "train_author.csv", index=False)
print(work / "train_author.csv", len(train))
