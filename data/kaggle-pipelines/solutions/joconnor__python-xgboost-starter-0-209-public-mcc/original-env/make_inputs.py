"""E71: the author's input files from tools/parts.py's train_part.csv and test_part.csv.

Usage: make_inputs.py DIR   (DIR holds train_part.csv and test_part.csv; the files are written there)

The notebook reads train_date.csv and train_numeric.csv (Id, 968 numeric columns, Response),
test_date.csv, test_numeric.csv and sample_submission.csv. Values are copied as text, so the
author's float32 parse sees the same strings.
"""

import re
import sys
from pathlib import Path

import pandas as pd

DATE = re.compile(r"L\d+_S\d+_D\d+")
NUMERIC = re.compile(r"L\d+_S\d+_F\d+")

folder = Path(sys.argv[1])
for part, stem in (("train_part.csv", "train"), ("test_part.csv", "test")):
    table = pd.read_csv(folder / part, dtype=str, keep_default_na=False)
    dates = [c for c in table.columns if DATE.fullmatch(c)]
    numbers = [c for c in table.columns if NUMERIC.fullmatch(c)]
    target = ["Response"] if "Response" in table.columns else []
    table[["Id", *numbers, *target]].to_csv(folder / f"{stem}_numeric.csv", index=False)
    table[["Id", *dates]].to_csv(folder / f"{stem}_date.csv", index=False)
    if stem == "test":
        table[["Id"]].assign(Response=0).to_csv(folder / "sample_submission.csv", index=False)
    print(stem, len(table), len(numbers), len(dates))
