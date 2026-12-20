"""Author input files for the E71 runs of oysiyl/good-fun-with-ligthgbm.

Usage: make_inputs.py WORKDIR
WORKDIR holds train_part.csv and test_part.csv from tools/parts.py. Their side-aggregate
columns ("<table>|<column>", the adapter's frame) are dropped, leaving the application
table the script reads as application_train.csv / application_test.csv. The six side
tables the script reads are linked from the full Kaggle download, as the author read them.
"""

import sys
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/home-credit-default-risk/data"
SIDE = ("previous_application", "bureau", "bureau_balance", "credit_card_balance",
        "POS_CASH_balance", "installments_payments", "sample_submission")

work = Path(sys.argv[1])
for part, name in (("train_part", "application_train"), ("test_part", "application_test")):
    frame = pd.read_csv(work / f"{part}.csv", float_precision="round_trip", low_memory=False)
    frame = frame[[c for c in frame.columns if "|" not in c]]
    frame.to_csv(work / f"{name}.csv", index=False)
    print(name, frame.shape)
for stem in SIDE:
    link = work / f"{stem}.csv"
    if not link.exists():
        link.symlink_to(KAGGLE / f"{stem}.csv")
