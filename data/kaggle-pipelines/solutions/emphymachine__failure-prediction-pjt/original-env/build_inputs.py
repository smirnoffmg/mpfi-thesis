"""E71: the author's input files from the shared parts (tools/parts.py) of bosch-production-line-performance.

Usage: build_inputs.py WORKDIR
WORKDIR holds train_part.csv and test_part.csv. Writes there train_numeric.csv and test_numeric.csv
(the parts without the date columns the adapter's frame joins), train_date.csv and test_date.csv
(every column of Kaggle's train_date for the same Ids, in the same order) and sample_submission.csv
(the holdout's Ids, Response 0).
"""

import sys
from pathlib import Path

import pandas as pd

DATE = Path.home() / "my/masters/dataset/kaggle_data/bosch-production-line-performance/data/train_date.csv.zip"
work = Path(sys.argv[1])
train = pd.read_csv(work / "train_part.csv")
test = pd.read_csv(work / "test_part.csv")
numeric = [c for c in train.columns if "_D" not in c]
train[numeric].to_csv(work / "train_numeric.csv", index=False)
test[[c for c in numeric if c != "Response"]].to_csv(work / "test_numeric.csv", index=False)
wanted = set(train["Id"]) | set(test["Id"])
dates = pd.concat(chunk[chunk["Id"].isin(wanted)] for chunk in pd.read_csv(DATE, chunksize=100000))
dates = dates.set_index("Id", drop=False)
dates.loc[train["Id"].to_numpy()].to_csv(work / "train_date.csv", index=False)
dates.loc[test["Id"].to_numpy()].to_csv(work / "test_date.csv", index=False)
pd.DataFrame({"Id": test["Id"], "Response": 0}).to_csv(work / "sample_submission.csv", index=False)
print(work, len(train), len(test), dates.shape)
