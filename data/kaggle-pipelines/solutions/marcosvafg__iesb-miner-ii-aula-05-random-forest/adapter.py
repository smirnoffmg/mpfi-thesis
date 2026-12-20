"""CES adapter: Kaggle kernel marcosvafg/iesb-miner-ii-aula-05-random-forest (E70, 04.11.2026).

costa-rican-household-poverty-prediction: the poverty level of a household, scored on
heads of household. The notebook's last submission re-expressed as a scikit-learn
Pipeline; the notebook is not executed. Cell numbers are those of the .ipynb.

  features — the author's cleaning over train and test together (cell 3 appends test to
             train): edjefa, edjefe and dependency with 'yes' → 1, 'no' → 0 (cells 18, 20),
             gaps of v2a1, meaneduc, SQBmeaned, rez_esc filled with -1 and of v18q1 with 0
             (cells 27, 28, 33), idhogar turned into its category code over every row
             (cell 44), every column but Id and Target as a feature (cell 45). Like the
             author's concatenation it runs on the training part and the holdout at once,
             training part first: the codes of idhogar are the sorted household ids of
             both parts.
  model    — RandomForestClassifier, 200 trees, random_state 42 in the notebook (cells 47–49),
             fitted on every person of the training part and predicting every person of
             the holdout.

The notebook writes two submissions to the same file (cells 41 and 51); the second, the
forest rf2 with idhogar among the features, overwrites the first and is what is carried
over (21.10/1). Not carried over: the first forest rf (cells 34–42, its submission is
overwritten), EDA and printing (cells 1, 4–17, 19, 21–26, 29–32, 39–40, 50), the feature
importance plot (cell 42), the submission file (cell 51).

Behaviour on today's libraries (20.10/7), the same as the E71 check gives the original:
the gaps are filled by assignment, since `df_all['v2a1'].fillna(-1, inplace=True)` no
longer writes through to the frame under pandas 3 copy-on-write (the original then
keeps 17610 NaN cells in the training features, which the forest takes as they are).

Evaluation: the competition's holdout is a fifth of the households, whole (20.10/9);
macro F1 and predictions on its heads of household, as the competition scores them.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from ces_runner import kaggle
from ces_runner.adapter import RunResult

NAME = "marcosvafg/iesb-miner-ii-aula-05-random-forest"
COMPETITION = "costa-rican-household-poverty-prediction"
TASK = "ordinal"
TARGET = "Target"
GROUP = "idhogar"
METRIC = "macro_f1"
MSS_COLUMNS = ("meaneduc", "SQBmeaned", "SQBdependency")  # 20.10/4, group key excluded
SPLIT_SEED = kaggle.SPLIT_SEED

N_JOBS = int(os.environ.get("CES_N_JOBS", "1"))
YES_NO = {'yes': 1, 'no': 0}
FILL = {'v2a1': -1, 'v18q1': 0, 'SQBmeaned': -1, 'meaneduc': -1, 'rez_esc': -1}


class AuthorFeatures(BaseEstimator, TransformerMixin):
    """Cells 18–45 over every row it is given."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AuthorFeatures":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df['edjefa'] = df['edjefa'].replace(YES_NO).astype(int)
        df['edjefe'] = df['edjefe'].replace(YES_NO).astype(int)
        df['dependency'] = df['dependency'].replace(YES_NO).astype(float)
        for column, value in FILL.items():
            df[column] = df[column].fillna(value)
        df['idhogar'] = df['idhogar'].astype('category').cat.codes
        return df.drop(columns=['Id'])


def load_frame(data_dir: Path) -> pd.DataFrame:
    cache = Path(data_dir) / "frame.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frame, _ = kaggle.competition_frame(COMPETITION)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", AuthorFeatures()),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=N_JOBS)),
    ])


def run(pipeline: Pipeline, frame: pd.DataFrame, model_seed: int, split_seed: int) -> RunResult:
    test = kaggle.holdout(frame, TARGET, TASK, split_seed, group=GROUP)
    train, held = frame.loc[~test], frame.loc[test]
    seeded = {k: model_seed for k in pipeline.get_params() if k.endswith("random_state")}
    pipeline = pipeline.set_params(**seeded)
    prepare, model = pipeline[:-1], pipeline.steps[-1][1]
    features = prepare.fit_transform(pd.concat([train, held]).drop(columns=[TARGET]))
    fit_rows, held_rows = features.iloc[:len(train)], features.iloc[len(train):]
    model.fit(fit_rows, train[TARGET].to_numpy())
    heads = (held['parentesco1'] == 1).to_numpy()
    predicted = model.predict(held_rows[heads])
    metric = f1_score(held[TARGET].to_numpy()[heads], predicted, average='macro')
    return RunResult(float(metric), held.index[heads].to_numpy(), predicted)
