# Правки скрипта tilii7/bias-correction-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2). Скрипт
  пишет три посылки; сверяется последняя, `submission_full-CV-xgb` (21.10/1), она пишется в `/work/out/submission.csv`,
  две первые — в `/work/other/` (не сверяются). Префикс `/work/` при запуске заменяется на рабочий каталог сверки.
- Совместимость: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2016 года
  (иначе `dtypes != "object"` относит колонки cat* к числовым и `skew` падает на строках);
  `sklearn.cross_validation.KFold(n, n_folds)` → `sklearn.model_selection.KFold(n_splits).split`;
  `ntree_limit=best_ntree_limit` → `iteration_range=(0, best_iteration + 1)`. `reg:linear` и `silent` xgboost 3.4.1
  принимает (первый как squared error, второй игнорирует), `random_state` в параметрах `xgb.train` — синоним `seed`.
- Потоки: оригинал и адаптер запускаются в два потока (`OMP_NUM_THREADS=2` и `CES_N_JOBS=2`), код не меняется.
- Шум: `params['random_state']` 1001 → 1002 для второго прогона (зерно автора задано, ничего досеивать не нужно).
