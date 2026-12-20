"""E71: the author's input files in WORKDIR from tools/parts.py's train_part.csv and test_part.csv.

Usage: build_inputs.py WORKDIR [N_TRAIN_ROWS]

training.csv — the training part with the training-only columns `production` and
`min_ANNmuon` taken back from the competition's training.csv by id (the original reads
min_ANNmuon for its printed AUC only), in the column order of the competition's file;
test.csv — the holdout without `mass`, as Kaggle's test table has none;
check_agreement.csv, check_correlation.csv — the competition's files, unzipped (prints only);
evaluation.py — Kaggle's input module of the competition (sha256 82fa5310…f50f, from
github.com/yandexdataschool/flavours-of-physics-start, master), copied next to them.
N_TRAIN_ROWS (smoke and timing runs only): a random sample of the training part, seed 7.
"""

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
work = Path(sys.argv[1])
raw = pd.read_csv(DATA / "training.csv.zip", float_precision="round_trip")
train = pd.read_csv(work / "train_part.csv", float_precision="round_trip")
if len(sys.argv) > 2:
    train = train.sample(int(sys.argv[2]), random_state=7)
extra = [c for c in raw.columns if c not in train.columns]
train = train.merge(raw[["id", *extra]], on="id", how="left", validate="one_to_one")[list(raw.columns)]
train.to_csv(work / "training.csv", index=False, float_format="%.17g")
test = pd.read_csv(work / "test_part.csv", float_precision="round_trip").drop(columns=["mass"])
test.to_csv(work / "test.csv", index=False, float_format="%.17g")
for name in ("check_agreement.csv", "check_correlation.csv"):
    if not (work / name).exists():
        with zipfile.ZipFile(DATA / f"{name}.zip") as archive:
            archive.extract(name, work)
shutil.copy(Path(__file__).with_name("evaluation.py"), work / "evaluation.py")
print(work, train.shape, test.shape, extra)
