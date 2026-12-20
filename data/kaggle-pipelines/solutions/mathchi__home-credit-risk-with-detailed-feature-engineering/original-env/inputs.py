"""E71 input files of the original: the author's application_train/test from the shared parts.

Usage: inputs.py WORKDIR
tools/parts.py writes train_part.csv and test_part.csv with the adapter's frame, which also
carries the side-table aggregates (PREV_, CCB_, BB_); the author computes those himself, so
his application files get only the application's own columns, copied as text. The side
tables are the whole Kaggle tables, as the author reads them, linked into WORKDIR.
"""

import sys
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/home-credit-default-risk/data"
SIDE = ("bureau_balance.csv", "bureau.csv", "installments_payments.csv", "POS_CASH_balance.csv",
        "credit_card_balance.csv", "previous_application.csv")

work = Path(sys.argv[1])
columns = list(pd.read_csv(KAGGLE / "application_train.csv", nrows=0).columns)
for part, name in (("train_part.csv", "application_train.csv"), ("test_part.csv", "application_test.csv")):
    text = pd.read_csv(work / part, dtype=str, keep_default_na=False, na_filter=False)
    text[[c for c in columns if c in text.columns]].to_csv(work / name, index=False)
for name in SIDE:
    link = work / name
    if not link.exists():
        link.symlink_to(KAGGLE / name)
print(work)
