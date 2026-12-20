# Правки ноутбука bminixhofer/a-different-validation-technique для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — прогон с seed автора (100), `patches-noise.json` — шумовой прогон (101); оба полные, пути через
`/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения; порядок колонок `ID, target, ...` тот же, на нём держатся `iloc[:, 2:]` и
  `iloc[:, 1:]` автора); `weights.npy` и `submission.csv` → `/work/seed_a/` (шумовой прогон — `/work/seed_b/`).
- Сняты только графики и индикатор хода: импорты matplotlib, seaborn, psutil, xgboost (нигде не используются),
  `tqdm._tqdm_notebook` и `tqdm.pandas()`, `sns.set(...)`; `progress_apply` → `apply` (то же применение функции
  к строкам); в ячейке 12 снят вызов `sns.jointplot`, строки, задающие `predictions`, оставлены — на них держится
  ячейка 15.
- Совместимость: `row.iloc[row.nonzero()]` → `row.iloc[np.flatnonzero(row.to_numpy())]` (`Series.nonzero` удалён
  в pandas 1.0; старый возвращал `nonzero()` значений — те же позиции); в обоих `lgb.train` (ячейки 10 и 28)
  `early_stopping_rounds`, `verbose_eval`, `evals_result` → callbacks `lgb.early_stopping(100)`,
  `lgb.log_evaluation(2000)`, `lgb.record_evaluation(evals_result)` (LightGBM 4).
- Seed (решение 01.11 a): у регрессора LightGBM seed не задан, при `colsample_bytree` 0,5 выбор колонок случаен;
  в `lgb_params` ячейки 24 добавлен `'seed': 100` — тот же seed, что автор ставит SVD и ICA (ячейка 21). Адаптер
  передаёт seed прогона во все три.
- Шумовой прогон: `random_state=100` у `TruncatedSVD` и `FastICA` → 101, `'seed': 101`. Состязательная проверка
  (ячейка 10, `KFold(random_state=100)`) не меняется: её оценки идут только в печатаемую взвешенную RMSLE.
- Потоки: оригинал и адаптер запускаются с `OMP_NUM_THREADS=4` (адаптер ещё с `CES_N_JOBS=4`); `num_threads: -1`
  автора в LightGBM означает число потоков OpenMP по умолчанию. Код не меняется.
