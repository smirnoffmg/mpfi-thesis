"""E71: the author's ../input files from the shared parts written by tools/parts.py.

Usage: build_inputs.py WORK_DIR
  training.csv — train_part.csv with production, mass and min_ANNmuon (training-only,
                 12.10/12, dropped from the CES frame) restored by id from the
                 competition's training.csv, in its column order: line 209 of the script
                 takes `columns[1:-5]` as the feature list, which on the shared part
                 without them would cut three real features. The model never reads them.
  test.csv     — test_part.csv as it is.
  check_agreement.csv, check_correlation.csv — the competition's files, read only by the
                 printed evaluation loop (lines 256–281).
  evaluation.py — copied from original-env (yandexdataschool/flavours-of-physics-start,
                 master, fetched 05.11.2026); line 279 prints its compute_cvm.
"""

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
work = Path(sys.argv[1])
raw = pd.read_csv(DATA / "training.csv.zip")
part = pd.read_csv(work / "train_part.csv")
restored = part.merge(raw[["id", "production", "mass", "min_ANNmuon"]], on="id", how="left",
                      validate="one_to_one")
assert len(restored) == len(part) and restored[["production", "mass", "min_ANNmuon"]].notna().all().all()
restored[list(raw.columns)].to_csv(work / "training.csv", index=False)
shutil.copy(work / "test_part.csv", work / "test.csv")
for name in ("check_agreement.csv", "check_correlation.csv"):
    with zipfile.ZipFile(DATA / f"{name}.zip") as z:
        z.extract(name, work)
shutil.copy(Path(__file__).with_name("evaluation.py"), work / "evaluation.py")
print(work, len(restored), list(raw.columns)[-6:])
