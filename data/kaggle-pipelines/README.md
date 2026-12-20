# kaggle-pipelines

Kaggle solutions of the thesis sample (MPFI/CES, MIPT), each kept three ways: the
notebook as downloaded, the same notebook runnable in the environment of its time,
and its re-expression as a scikit-learn Pipeline (the adapter) that the CES runner
disturbs. Evidence that the last two behave alike sits next to them.

## Layout

```
solutions/<owner>__<kernel>/
  original/        notebook and kernel-metadata.json, untouched
  original-env/    what had to change to run the original on our data: input and
                   output paths only (patches.json, read by tools/to_script.py; patches.md)
  adapter.py       load_frame, build_pipeline, run — the contract of ces_runner.adapter
  requirements.txt pinned environment of the adapter
  check.json       transfer criterion (E70) and differential check (E71)
envs/              Dockerfiles and requirement sets for the originals' environments
tools/             parts.py, to_script.py, compare.py — the E71 check
```

Folders are flat because the runner finds an adapter at
`$CES_ADAPTERS/<slug>/adapter.py`; the competition is in `check.json`.

## The differential check (E71)

1. `tools/parts.py <slug> <dir>` writes the competition's training part and its
   holdout without the target — the shared split of decision 20.10/2, held out by
   whole groups when the adapter sets `GROUP` (20.10/9).
2. `tools/to_script.py <notebook> <dir>/original.py <patches.json>` turns the notebook
   into a script with only input and output changed.
3. Run it twice in the environment from `envs/`, with the author's seed and with
   another one; the second run measures the original's own noise.
4. `tools/compare.py <slug> <seed> <dir> <column>` compares the adapter with the
   original: the adapter passes if it differs from the original no more than the
   larger of two seed noises — the original's (one pair of seeds) and the adapter's (the
   largest over seed pairs 0–1, 0–2, 1–2; decisions 20.10/6 and 20.10/10;
   in old library versions a seed may change almost nothing, so the original's
   noise alone can be near zero). It runs the adapter at the author's seed and at
   0, 1, 2, computes both noises and the threshold, and prints the verdict. Binary
   scores are compared as labels at the class share, multiclass and ordinal as labels,
   regression by median relative difference; an adapter that scores a subset of the
   holdout (heads of household) is compared on that subset. Metrics: roc_auc, rmsle,
   rmse, mae, r2, accuracy, macro_f1, quadratic_kappa, normalized_gini; any other (mlogloss) is
   compared by hand and noted in `check.json`. With a fifth argument `SAVED_DIR` it reuses
   the adapter runs stored there instead of running them again and stores the new ones;
   `tools/compare.py run <slug> <seed> <SAVED_DIR>` stores one run (the base run), so a heavy
   adapter is not run twice at the same seed. The measure is the same either way.
   Tests: `uv run --project ~/my/masters/scripts pytest ~/my/kaggle-pipelines/tools`.

Shared data, holdout and MSS columns come from `ces_runner.kaggle` in
`masters/scripts`; the data itself is not kept here.

## Running with the CES runner

```sh
CES_ADAPTERS=~/my/kaggle-pipelines/solutions uv run ces push <slug> --host <host>
```

The notebooks are other people's code from public Kaggle kernels. This repository is
private until their licences are checked.
