"""E71 input files for the original: the author reads training.csv with mass, production and
min_ANNmuon (cells 4-5), and check_agreement/check_correlation (cells 0, 8-11).

Usage: build_inputs.py WORKDIR [TRAIN_ROWS]
WORKDIR holds train_part.csv and test_part.csv of tools/parts.py (train_part already carries
min_ANNmuon, which the adapter's frame joins back). Writes train_full.csv (plus mass and
production from the competition's training.csv by id), test_full.csv (holdout without the
training-only min_ANNmuon, as Kaggle's test.csv has none) and links to the two check files.
TRAIN_ROWS: a random slice (seed 0) of the training part for a smoke run.
Floats are read round-trip so the written values are the parquet frame's.
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv", float_precision="round_trip")
if len(sys.argv) > 2:
    train = train.sample(int(sys.argv[2]), random_state=0)
extra = pd.read_csv(DATA / "training.csv.zip", usecols=["id", "mass", "production"],
                    float_precision="round_trip")
train = train.merge(extra, on="id", how="left", validate="one_to_one")
assert train["mass"].notna().all()
train.to_csv(work / "train_full.csv", index=False)
test = pd.read_csv(work / "test_part.csv", float_precision="round_trip")
test.drop(columns=["min_ANNmuon"]).to_csv(work / "test_full.csv", index=False)
for name in ("check_agreement.csv.zip", "check_correlation.csv.zip"):
    link = work / name
    if not link.exists():
        link.symlink_to(DATA / name)
print(work, len(train), len(test))
