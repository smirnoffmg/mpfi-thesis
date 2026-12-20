"""E71: the author's six input files for the shared training part and the holdout.

Usage: build_inputs.py WORKDIR KAGGLE_DATA_DIR
WORKDIR holds train_part.csv and test_part.csv (tools/parts.py). The lines of the
competition's train_numeric, train_date and train_categorical whose Id is in a part are
copied unchanged into WORKDIR/{train,test}_{numeric,date,categorical}.csv, in file order;
the holdout's numeric lines lose their last field, Response, as Kaggle's test files do.
"""

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

work, data = Path(sys.argv[1]), Path(sys.argv[2])
train_ids = pd.read_csv(work / "train_part.csv", usecols=["Id"])["Id"]
test_ids = pd.read_csv(work / "test_part.csv", usecols=["Id"])["Id"]
# The parts keep the order of the Kaggle files (ascending Id); file order is then part order.
assert train_ids.is_monotonic_increasing and test_ids.is_monotonic_increasing
train_set, test_set = set(train_ids), set(test_ids)


def strip_last(line: str) -> str:
    return line[: line.rstrip("\n").rindex(",")] + "\n"


for kind in ("numeric", "date", "categorical"):
    counts = {"train": 0, "test": 0}
    with zipfile.ZipFile(data / f"train_{kind}.csv.zip") as zf, \
            zf.open(f"train_{kind}.csv") as raw, \
            open(work / f"train_{kind}.csv", "w") as tr, \
            open(work / f"test_{kind}.csv", "w") as te:
        lines = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        header = next(lines)
        tr.write(header)
        te.write(strip_last(header) if kind == "numeric" else header)
        for line in lines:
            key = int(line[: line.index(",")])
            if key in train_set:
                tr.write(line)
                counts["train"] += 1
            elif key in test_set:
                te.write(strip_last(line) if kind == "numeric" else line)
                counts["test"] += 1
    assert counts == {"train": len(train_set), "test": len(test_set)}, (kind, counts)
    print(kind, counts)
