"""E71 input files of the original, in the layout of the Kaggle competition.

Usage: build_inputs.py WORKDIR KAGGLE_DATA_DIR
WORKDIR holds train_part.csv and test_part.csv (tools/parts.py). Writes WORKDIR/train.csv.gz
with the training-only column OutcomeSubtype put back from the Kaggle train by AnimalID
(the frame drops it, the notebook reads and drops it), WORKDIR/test.csv.gz with AnimalID
named ID as in the Kaggle test, and a copy of the Kaggle sample_submission.csv.gz.
Values are copied as text, unchanged.
"""

import csv
import gzip
import shutil
import sys
from pathlib import Path

work, data = Path(sys.argv[1]), Path(sys.argv[2])
with gzip.open(data / "train.csv.gz", "rt", newline="") as f:
    subtype = {row["AnimalID"]: row["OutcomeSubtype"] for row in csv.DictReader(f)}

with open(work / "train_part.csv", newline="") as f, gzip.open(work / "train.csv.gz", "wt", newline="") as out:
    reader = csv.reader(f)
    header = next(reader)
    at = header.index("OutcomeType") + 1
    writer = csv.writer(out)
    writer.writerow(header[:at] + ["OutcomeSubtype"] + header[at:])
    for row in reader:
        writer.writerow(row[:at] + [subtype[row[0]]] + row[at:])

with open(work / "test_part.csv", newline="") as f, gzip.open(work / "test.csv.gz", "wt", newline="") as out:
    reader = csv.reader(f)
    header = next(reader)
    writer = csv.writer(out)
    writer.writerow(["ID" if h == "AnimalID" else h for h in header])
    writer.writerows(reader)

shutil.copy(data / "sample_submission.csv.gz", work / "sample_submission.csv.gz")
print(work)
