"""E71: the author's six input files for the Ids of the shared training part and holdout.

Usage: build_inputs.py RAW_DIR WORK_DIR
RAW_DIR holds the competition's train_{categorical,date,numeric}.csv.zip; WORK_DIR holds
train_part.csv and test_part.csv (tools/parts.py). Writes WORK_DIR/{train,test}_{categorical,
date,numeric}.csv with the rows of the parts in their order. train_date keeps every column (the
author derives the date columns he uses from its header); categorical and numeric keep Id and
the columns the author reads with usecols (and Response for train), which changes nothing he reads.
"""

import sys
from pathlib import Path

import pandas as pd

CATEGORICAL = ['L1_S24_F1559', 'L3_S32_F3851', 'L1_S24_F1827', 'L1_S24_F1582', 'L3_S32_F3854',
               'L1_S24_F1510', 'L1_S24_F1525']
NUMERIC = ['L1_S24_F1846', 'L3_S32_F3850', 'L1_S24_F1695', 'L1_S24_F1632', 'L3_S33_F3855',
           'L1_S24_F1604', 'L3_S29_F3407', 'L3_S33_F3865', 'L3_S38_F3952', 'L1_S24_F1723',
           'L3_S38_F3960', 'L3_S38_F3956', 'L3_S33_F3871', 'L1_S24_F1498', 'L1_S24_F1609',
           'L1_S24_F867', 'L2_S26_F3117', 'L3_S30_F3609']

raw, work = Path(sys.argv[1]), Path(sys.argv[2])
parts = {
    "train": pd.read_csv(work / "train_part.csv", usecols=["Id"])["Id"],
    "test": pd.read_csv(work / "test_part.csv", usecols=["Id"])["Id"],
}
wanted = set(parts["train"]) | set(parts["test"])
files = {
    "categorical": ["Id", *CATEGORICAL],
    "date": None,
    "numeric": ["Id", *NUMERIC, "Response"],
}
for name, usecols in files.items():
    chunks = pd.read_csv(raw / f"train_{name}.csv.zip", usecols=usecols, chunksize=50000,
                         low_memory=False, dtype=str)
    table = pd.concat(chunk[chunk["Id"].astype(int).isin(wanted)] for chunk in chunks)
    table.index = table["Id"].astype(int).to_numpy()
    for part, ids in parts.items():
        rows = table.loc[ids.to_numpy()]
        if part == "test" and "Response" in rows.columns:
            rows = rows.drop(columns=["Response"])
        rows.to_csv(work / f"{part}_{name}.csv", index=False)
        print(part, name, rows.shape)
