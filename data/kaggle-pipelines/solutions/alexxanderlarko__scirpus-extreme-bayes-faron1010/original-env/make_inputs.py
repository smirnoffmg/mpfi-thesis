"""E71: the author's six input files from tools/parts.py's output.

Usage: make_inputs.py WORKDIR
WORKDIR holds train_part.csv and test_part.csv (tools/parts.py). Writes there, in the
row order of the parts: train_/test_numeric.csv (every numeric column of the parts, Response
only in train), train_/test_categorical.csv (Id and the author's 7 listed columns) and
train_/test_date.csv (Id, the author's 5 listed columns and every "useful" date column the
script's get_date_features keeps, in the order of Kaggle's train_date header, so that it
keeps the same ones). Values come from the competition's own train files for the parts' Ids:
both parts are rows of Kaggle's train.
"""

import sys
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/bosch-production-line-performance/data"
CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
               'L3_S32_F3851', 'L3_S32_F3854']
DATE = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']


def useful(columns: list[str]) -> list[str]:
    seen: set[int] = set()
    rv = []
    for f in columns:
        if f == 'Id' or 'S24' in f or 'S25' in f:
            rv.append(f)
            continue
        station = int(f.split('_')[1][1:])
        if station not in seen:
            seen.add(station)
            rv.append(f)
    return rv


def read(name: str, columns: list[str], ids: set[int]) -> pd.DataFrame:
    parts = [c[c['Id'].isin(ids)] for c in pd.read_csv(DATA / name, usecols=columns, chunksize=50000,
                                                        low_memory=False)]
    return pd.concat(parts).set_index('Id')


work = Path(sys.argv[1])
numeric_header = list(pd.read_csv(DATA / "train_numeric.csv.zip", nrows=0).columns)
date_header = list(pd.read_csv(DATA / "train_date.csv.zip", nrows=0).columns)
date_columns = [c for c in date_header if c in set(useful(date_header)) | set(DATE) | {'Id'}]
cat_columns = [c for c in pd.read_csv(DATA / "train_categorical.csv.zip", nrows=0).columns
               if c in set(CATEGORICAL) | {'Id'}]
parts = {p: pd.read_csv(work / f"{p}_part.csv", low_memory=False) for p in ("train", "test")}
ids = set(parts["train"]['Id']) | set(parts["test"]['Id'])
categorical = read("train_categorical.csv.zip", cat_columns, ids)
dates = read("train_date.csv.zip", date_columns, ids)
for p, frame in parts.items():
    order = frame['Id'].to_numpy()
    frame[[c for c in numeric_header if c in frame.columns]].to_csv(work / f"{p}_numeric.csv", index=False)
    categorical.loc[order].reset_index()[cat_columns].to_csv(work / f"{p}_categorical.csv", index=False)
    dates.loc[order].reset_index()[date_columns].to_csv(work / f"{p}_date.csv", index=False)
    print(p, len(order))
