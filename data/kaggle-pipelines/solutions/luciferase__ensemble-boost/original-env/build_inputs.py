"""E71: the author's extra input files in WORK, next to tools/parts.py's train_part.csv.

Usage: build_inputs.py WORK

- train_full.csv: train_part.csv with the Kaggle training table's production, mass and
  min_ANNmuon put back by id (the frame drops them, 12.10/12); the original needs mass for
  its UGradientBoostingClassifier and min_ANNmuon for its printed AUC, neither for the XGBoost
  submission. Values are joined as text, so train_part.csv's numbers pass unchanged.
- check_agreement.csv, check_correlation.csv: unpacked from the competition's archives.
- evaluation.py: the competition's metric module (../input/evaluation.py on Kaggle), from the
  organisers' starter kit at its only commit, with auc's removed reorder argument dropped.
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
TRAIN_ONLY = ["production", "mass", "min_ANNmuon"]
EVALUATION = ("https://raw.githubusercontent.com/yandexdataschool/flavours-of-physics-start/"
              "b38eec2c2c8130717345ef4355f81c586176e628/evaluation.py")
EVALUATION_SHA256 = "82fa53103b54856f572490a0a3a91368462e9e9c08c709f24ec3be814307f50f"

work = Path(sys.argv[1])
part = pd.read_csv(work / "train_part.csv", dtype=str, keep_default_na=False)
with zipfile.ZipFile(DATA / "training.csv.zip") as z, z.open("training.csv") as fh:
    raw = pd.read_csv(fh, dtype=str, keep_default_na=False, usecols=["id", *TRAIN_ONLY])
assert raw["id"].is_unique
full = part.merge(raw, on="id", how="left", validate="one_to_one")
assert len(full) == len(part) and (full[TRAIN_ONLY] != "").all().all()
full.to_csv(work / "train_full.csv", index=False)

for name in ("check_agreement.csv", "check_correlation.csv"):
    with zipfile.ZipFile(DATA / f"{name}.zip") as z:
        z.extract(name, work)

source = urllib.request.urlopen(EVALUATION).read()
assert hashlib.sha256(source).hexdigest() == EVALUATION_SHA256
# scikit-learn 0.22 removed auc(..., reorder=True) (20.10/7); roc_curve's fpr is already sorted.
assert source.count(b", reorder=True)") == 2
(work / "evaluation.py").write_bytes(source.replace(b", reorder=True)", b")"))
print(work, len(full))
