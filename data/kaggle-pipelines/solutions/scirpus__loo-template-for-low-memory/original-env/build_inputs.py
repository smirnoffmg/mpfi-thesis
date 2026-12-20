"""E71: the author's six input files from tools/parts.py's train_part.csv and test_part.csv.

Usage: build_inputs.py WORKDIR
Writes WORKDIR/input/{train,test}_{categorical,date,numeric}.csv: Id plus the frame's
columns of that Bosch file, in file order (the frame keeps it), Response last in
train_numeric as in Kaggle's file. Values are written as pandas writes floats (repr), so
they read back bit for bit.
"""

import sys
from pathlib import Path

import pandas as pd

CATEGORICAL = ['L1_S24_F1510', 'L1_S24_F1525', 'L1_S24_F1559', 'L1_S24_F1582', 'L1_S24_F1827',
               'L3_S32_F3851', 'L3_S32_F3854']
DATE = ['L3_S30_D3496', 'L3_S30_D3501', 'L3_S30_D3506', 'L3_S30_D3511', 'L3_S30_D3516']

work = Path(sys.argv[1])
out = work / "input"
out.mkdir(parents=True, exist_ok=True)
for part in ("train", "test"):
    frame = pd.read_csv(work / f"{part}_part.csv", low_memory=False)
    numeric = [c for c in frame.columns if c not in CATEGORICAL + DATE]
    frame[['Id', *CATEGORICAL]].to_csv(out / f"{part}_categorical.csv", index=False)
    frame[['Id', *DATE]].to_csv(out / f"{part}_date.csv", index=False)
    frame[numeric].to_csv(out / f"{part}_numeric.csv", index=False)
    print(part, len(frame), len(numeric))
