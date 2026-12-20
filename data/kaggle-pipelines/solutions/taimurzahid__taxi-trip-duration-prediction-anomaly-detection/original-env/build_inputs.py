"""E71 input files of the original that tools/parts.py does not write.

Usage: build_inputs.py WORKDIR
- train_part_author.csv: train_part.csv as text, with Kaggle's dropoff_datetime (a
  training-only column, 12.10/12, absent from the frame) put back after pickup_datetime by
  id; the notebook converts it to datetime (cell 28) and drops it before the model.
- sample_submission.zip: Kaggle's file, copied; the notebook only prints its info.
"""

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/nyc-taxi-trip-duration/data"
work = Path(sys.argv[1])
part = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
with zipfile.ZipFile(KAGGLE / "train.zip") as zf:
    kaggle = pd.read_csv(zf.open("train.csv"), dtype=str, usecols=["id", "dropoff_datetime"])
dropoff = part["id"].map(kaggle.set_index("id")["dropoff_datetime"])
if dropoff.isna().any():
    raise SystemExit(f"{int(dropoff.isna().sum())} ids not in Kaggle's train")
part.insert(part.columns.get_loc("pickup_datetime") + 1, "dropoff_datetime", dropoff)
part.to_csv(work / "train_part_author.csv", index=False)
shutil.copy(KAGGLE / "sample_submission.zip", work / "sample_submission.zip")
print(work, len(part))
