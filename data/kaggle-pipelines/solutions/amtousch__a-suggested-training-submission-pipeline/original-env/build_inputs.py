"""E71: the author's ../input/ folder for our split, written into WORKDIR.

Usage: build_inputs.py WORKDIR   (after tools/parts.py WORKDIR)

  training.csv          train_part.csv with min_ANNmuon put back from the competition's
                        training.csv by id (the frame drops it as training-only, 12.10/12;
                        the author reads it only for his printed validation AUC, line 81)
  test.csv              test_part.csv as it is
  check_agreement.csv,
  check_correlation.csv the competition's own files, unzipped
  evaluation.py         original-env/evaluation.py (the competition's starter-kit script) with
                        auc(..., reorder=True) -> auc(...): scikit-learn 0.22 removed reorder;
                        roc_curve returns fpr sorted, so the area is the same
"""

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

DATA = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
HERE = Path(__file__).resolve().parent

work = Path(sys.argv[1])
with zipfile.ZipFile(DATA / "training.csv.zip") as z:
    with z.open("training.csv") as fh:
        muon = pd.read_csv(fh, usecols=["id", "min_ANNmuon"])
train = pd.read_csv(work / "train_part.csv")
merged = train.merge(muon, on="id", how="left", validate="one_to_one")
assert len(merged) == len(train) and merged["min_ANNmuon"].notna().all()
merged.to_csv(work / "training.csv", index=False)
shutil.copyfile(work / "test_part.csv", work / "test.csv")
for name in ("check_agreement.csv", "check_correlation.csv"):
    with zipfile.ZipFile(DATA / f"{name}.zip") as z:
        with z.open(name) as src, open(work / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
source = (HERE / "evaluation.py").read_text()
assert source.count(", reorder=True)") == 2
(work / "evaluation.py").write_text(source.replace(", reorder=True)", ")"))
print(work, len(merged))
