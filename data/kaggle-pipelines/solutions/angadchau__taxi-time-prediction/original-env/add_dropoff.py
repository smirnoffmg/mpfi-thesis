"""Put the training-only column dropoff_datetime back into WORK/train_part.csv.

The shared frame drops it (12.10/12), but cell 4 of the notebook drops it by name and
fails without it; the model never reads it. Values come from the competition's
train.zip by id; every other field of train_part.csv is copied as text, unchanged.

Usage: add_dropoff.py TRAIN_ZIP WORK
train.zip used: ~/my/masters/dataset/kaggle_data/nyc-taxi-trip-duration/data/train.zip
"""

import csv
import io
import sys
import zipfile
from pathlib import Path

train_zip, work = Path(sys.argv[1]), Path(sys.argv[2])
with zipfile.ZipFile(train_zip) as archive, archive.open("train.csv") as raw:
    reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
    dropoff = {row["id"]: row["dropoff_datetime"] for row in reader}

part = work / "train_part.csv"
with part.open(newline="") as f:
    rows = list(csv.reader(f))
header = rows[0]
at = header.index("pickup_datetime") + 1
out = [header[:at] + ["dropoff_datetime"] + header[at:]]
key = header.index("id")
out += [row[:at] + [dropoff[row[key]]] + row[at:] for row in rows[1:]]
with part.open("w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows(out)
print(part, len(out) - 1)
