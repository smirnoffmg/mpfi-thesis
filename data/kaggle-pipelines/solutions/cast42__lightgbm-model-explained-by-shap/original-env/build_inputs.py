"""E71 input files of cast42/lightgbm-model-explained-by-shap, built from tools/parts.py output.

Usage: build_inputs.py WORKDIR
WORKDIR holds train_part.csv and test_part.csv. Writes the author's input files there:
application_train.csv and application_test.csv (the application columns of the two parts,
without the side-table means the adapter's frame carries), sample_submission.csv (the
holdout's SK_ID_CURR in test_part order) and the five side tables plus bureau_balance,
restricted to the clients of the two parts (bureau_balance to their bureau rows), as the
adapter reads them.
"""

import sys
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/home-credit-default-risk/data"
KEY = "SK_ID_CURR"


def read_for(path: Path, key: str, ids: set[int]) -> pd.DataFrame:
    parts = [c[c[key].isin(ids)] for c in pd.read_csv(path, chunksize=1_000_000, low_memory=False)]
    return pd.concat(parts, ignore_index=True)


work = Path(sys.argv[1])
app_columns = list(pd.read_csv(KAGGLE / "application_train.csv", nrows=0).columns)
train = pd.read_csv(work / "train_part.csv", low_memory=False)
test = pd.read_csv(work / "test_part.csv", low_memory=False)
# The frame's application columns come first; merging the side means renamed the ones the
# side tables share (AMT_CREDIT -> AMT_CREDIT_x), so they are taken by position.
head = list(train.columns[: len(app_columns)])
assert all(h in (a, a + "_x") for h, a in zip(head, app_columns)), head
train = train.iloc[:, : len(app_columns)].set_axis(app_columns, axis=1)
test = test.iloc[:, : len(app_columns) - 1].set_axis([c for c in app_columns if c != "TARGET"], axis=1)
train.to_csv(work / "application_train.csv", index=False)
test.to_csv(work / "application_test.csv", index=False)
test[[KEY]].assign(TARGET=0.5).to_csv(work / "sample_submission.csv", index=False)
clients = set(train[KEY]) | set(test[KEY])
bureau = read_for(KAGGLE / "bureau.csv", KEY, clients)
bureau.to_csv(work / "bureau.csv", index=False)
read_for(KAGGLE / "bureau_balance.csv", "SK_ID_BUREAU", set(bureau["SK_ID_BUREAU"])).to_csv(
    work / "bureau_balance.csv", index=False
)
for stem in ("previous_application", "POS_CASH_balance", "credit_card_balance",
             "installments_payments"):
    read_for(KAGGLE / f"{stem}.csv", KEY, clients).to_csv(work / f"{stem}.csv", index=False)
print(work, len(train), len(test), len(clients))
