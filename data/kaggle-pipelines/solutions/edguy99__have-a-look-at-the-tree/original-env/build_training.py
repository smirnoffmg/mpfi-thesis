"""E71: the author's ../input/training.csv for our training part.

Usage: build_training.py WORKDIR
Kaggle's training.csv carries three columns the test lacks (production, mass, min_ANNmuon);
the competition frame drops them (12.10/12), but line 13 of the script picks its features
by position, `training.columns[1:-5]`. The columns are taken back by `id` from the Kaggle
file for the rows of train_part.csv and put in Kaggle's column order. The model never
uses them.
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data/training.csv.zip"
work = Path(sys.argv[1])
with zipfile.ZipFile(KAGGLE) as z:
    kaggle = pd.read_csv(z.open("training.csv"), usecols=["id", "production", "mass", "min_ANNmuon"])
part = pd.read_csv(work / "train_part.csv")
order = list(pd.read_csv(KAGGLE, nrows=0).columns)
training = part.merge(kaggle, on="id", how="left", validate="one_to_one")[order]
assert training[["production", "mass", "min_ANNmuon"]].notna().all().all()
training.to_csv(work / "training.csv", index=False)
print(work / "training.csv", training.shape)
