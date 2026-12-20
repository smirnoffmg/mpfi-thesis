import sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from ces_runner import adapter as adapters, kaggle

slug = "anokas__sparse-xgboost-starter-2-26857"
root = Path(__file__).resolve().parents[3]
m = adapters.load(root / "ces/adapters", slug)
frame = m.load_frame(root / "dataset/ces/data" / slug)
test = kaggle.holdout(frame, "group", "multiclass", m.SPLIT_SEED)
y = LabelEncoder().fit(frame.group).transform(frame.group[~test]); train = frame.loc[~test]
fit, stop = next(StratifiedKFold(10, shuffle=True, random_state=4242).split(train, y))
p = m.build_pipeline(); prep, model = p[:-1], p.steps[-1][1]
Xf = prep.fit_transform(train.iloc[fit], y[fit]); Xs = prep.transform(train.iloc[stop])
alpha, lam, eta = map(float, sys.argv[1:4])
model.set_params(reg_alpha=alpha, reg_lambda=lam, learning_rate=eta)
model.fit(Xf, y[fit], eval_set=[(Xs, y[stop])], verbose=False)
ev = model.evals_result()["validation_0"]["mlogloss"]
print(f"alpha {alpha} lambda {lam} eta {eta}: rounds {len(ev)} best {model.best_iteration} min {min(ev):.4f}")
