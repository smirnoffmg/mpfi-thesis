"""E71: the author's input files in WORKDIR, built from tools/parts.py output.

Usage: build_inputs.py WORKDIR [N_ROWS]
training.csv — train_part.csv with the training-only columns production, mass and
min_ANNmuon (12.10/12) put back from Kaggle's training.csv by id, in Kaggle's column order:
the author takes the features as train.columns[1:-5] (line 30) and min_ANNmuon for the
printed AUC (line 27). check_agreement.csv and check_correlation.csv are Kaggle's, whole;
evaluation.py (the competition's, github.com/yandexdataschool/flavours-of-physics-start)
sits next to this script. N_ROWS takes a random sample of the training part (timing runs).
"""

import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

KAGGLE = Path.home() / "my/masters/dataset/kaggle_data/flavours-of-physics/data"
work = Path(sys.argv[1])
kaggle_train = pd.read_csv(KAGGLE / "training.csv.zip")
part = pd.read_csv(work / "train_part.csv")
if len(sys.argv) > 2:
    part = part.sample(int(sys.argv[2]), random_state=0)
extra = kaggle_train[["id", "production", "mass", "min_ANNmuon"]]
training = part.merge(extra, on="id", how="left", validate="one_to_one")
assert training[["production", "mass", "min_ANNmuon"]].notna().all().all()
training[kaggle_train.columns].to_csv(work / "training.csv", index=False, float_format="%.17g")
for name in ("check_agreement", "check_correlation"):
    with zipfile.ZipFile(KAGGLE / f"{name}.csv.zip") as z, open(work / f"{name}.csv", "wb") as out:
        shutil.copyfileobj(z.open(f"{name}.csv"), out)
shutil.copy(Path(__file__).with_name("evaluation.py"), work / "evaluation.py")
print(work, len(training), list(training.columns[1:-5])[-1])
