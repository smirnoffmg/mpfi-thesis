"""E71: the author's ../input files from the shared parts (tools/parts.py).

Usage: build_inputs.py PARTS_DIR OUT_DIR [N_TRAIN N_TEST]
application_train.csv / application_test.csv are train_part.csv / test_part.csv with the
competition's own application columns; the six side tables keep, byte for byte, the rows of
the clients in those two files (bureau_balance: the rows of their bureau credits), in the
order of the Kaggle files, as the adapter's load_frame reads them. N_TRAIN and N_TEST draw
a random slice (seed 0) for timing runs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/home-credit-default-risk/data"
KEY = "SK_ID_CURR"
SIDE = ("bureau", "previous_application", "POS_CASH_balance", "installments_payments",
        "credit_card_balance")


def filter_lines(src: Path, dst: Path, column: str, keep: set[int]) -> None:
    keys = pd.concat(
        chunk[column] for chunk in pd.read_csv(src, usecols=[column], chunksize=2_000_000)
    ).to_numpy()
    mask = np.isin(keys, list(keep))
    with src.open() as fin, dst.open("w") as fout:
        fout.write(fin.readline())
        n = 0
        for i, line in enumerate(fin):
            if mask[i]:
                fout.write(line)
            n += 1
    if n != len(keys):
        raise SystemExit(f"{src.name}: {n} lines, {len(keys)} records")
    return None


def main(parts: Path, out: Path, n_train: int | None, n_test: int | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for part, kaggle_name, n in (("train_part", "application_train", n_train),
                                 ("test_part", "application_test", n_test)):
        columns = pd.read_csv(KAGGLE / f"{kaggle_name}.csv", nrows=0).columns
        table = pd.read_csv(parts / f"{part}.csv", low_memory=False)
        if n is not None:
            table = table.sample(n, random_state=0).sort_index()
        table[[c for c in columns if c in table.columns]].to_csv(out / f"{kaggle_name}.csv", index=False)
    clients = set(pd.read_csv(out / "application_train.csv", usecols=[KEY])[KEY]) | set(
        pd.read_csv(out / "application_test.csv", usecols=[KEY])[KEY]
    )
    for stem in SIDE:
        filter_lines(KAGGLE / f"{stem}.csv", out / f"{stem}.csv", KEY, clients)
    bureaus = set(pd.read_csv(out / "bureau.csv", usecols=["SK_ID_BUREAU"])["SK_ID_BUREAU"])
    filter_lines(KAGGLE / "bureau_balance.csv", out / "bureau_balance.csv", "SK_ID_BUREAU", bureaus)
    print(out, len(clients))


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[3:5]] or [None, None]
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sizes)
