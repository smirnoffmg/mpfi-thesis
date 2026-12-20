"""E71: write the shared training part and the holdout (without target) as the author's train/test files."""

import sys
from pathlib import Path

from ces_runner import adapter as adapters
from ces_runner import kaggle

ROOT = Path.home() / "my/masters"
SOLUTIONS = Path(__file__).resolve().parents[1] / "solutions"
slug, out = sys.argv[1], Path(sys.argv[2])
module = adapters.load(SOLUTIONS, slug)
frame = module.load_frame(ROOT / "dataset/ces/data" / slug)
test = kaggle.holdout(
    frame, module.TARGET, module.TASK, module.SPLIT_SEED, group=getattr(module, "GROUP", None)
)
out.mkdir(parents=True, exist_ok=True)
frame.loc[~test].to_csv(out / "train_part.csv", index=False)
frame.loc[test].drop(columns=[module.TARGET]).to_csv(out / "test_part.csv", index=False)
frame.loc[test, [module.TARGET]].assign(row=frame.index[test]).to_csv(out / "test_truth.csv", index=False)
print(out, int((~test).sum()), int(test.sum()))
