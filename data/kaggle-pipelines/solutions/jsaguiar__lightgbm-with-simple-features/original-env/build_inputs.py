"""E71: the author's input files from the shared parts, for the original run.

Usage: build_inputs.py KAGGLE_DATA_DIR WORK_DIR
WORK_DIR holds train_part.csv and test_part.csv (tools/parts.py). Writes there
application_train.csv and application_test.csv (the competition's own application columns
of the two parts; the adapter's frame also carries the side-table aggregates) and the five
side tables, keeping only the rows of the parts' clients (bureau_balance: the rows of
their bureau credits), as the adapter's load_frame does. Text is copied as read (dtype
str), so every number reaches the author's read_csv unchanged.
"""

import sys
from pathlib import Path

import pandas as pd

KEY = "SK_ID_CURR"
SIDE = ("bureau", "previous_application", "POS_CASH_balance", "installments_payments",
        "credit_card_balance")


def filtered(path: Path, column: str, keep: set[str]) -> pd.DataFrame:
    chunks = pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=1_000_000)
    return pd.concat([chunk[chunk[column].isin(keep)] for chunk in chunks], ignore_index=True)


def main(data: Path, work: Path) -> None:
    columns = list(pd.read_csv(data / "application_train.csv", nrows=0).columns)
    train = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False, usecols=columns)
    test_columns = [c for c in columns if c != "TARGET"]
    test = pd.read_csv(work / "test_part.csv", dtype=str, keep_default_na=False, usecols=test_columns)
    train[columns].to_csv(work / "application_train.csv", index=False)
    test[test_columns].to_csv(work / "application_test.csv", index=False)
    clients = set(train[KEY]) | set(test[KEY])
    bureaus: set[str] = set()
    for stem in SIDE:
        table = filtered(data / f"{stem}.csv", KEY, clients)
        if stem == "bureau":
            bureaus = set(table["SK_ID_BUREAU"])
        table.to_csv(work / f"{stem}.csv", index=False)
        print(stem, len(table))
    balance = filtered(data / "bureau_balance.csv", "SK_ID_BUREAU", bureaus)
    balance.to_csv(work / "bureau_balance.csv", index=False)
    print("bureau_balance", len(balance))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
