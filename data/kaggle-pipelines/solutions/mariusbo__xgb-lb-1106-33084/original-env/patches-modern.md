# Правки скрипта mariusbo/xgb-lb-1106-33084 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1).

- Ввод и вывод: `../input/` и `input/test.csv` → обучающая и отложенная части общего разбиения (20.10/2); посылка в
  `/work/out/submission.csv`. Префикс `/work/` при запуске заменяется на рабочий каталог сверки, посылка прогона —
  в `seed_a/` или `seed_b/`.
- Совместимость: `sklearn.cross_validation.KFold(n, n_folds)` → `sklearn.model_selection.KFold(n_splits).split`;
  `feval` → `custom_metric`; `ntree_limit=best_ntree_limit` → `iteration_range=(0, best_iteration + 1)`;
  в `train_test[column].apply(lambda x: filter_cat(x), 1)` снята позиционная `1` — в pandas 2016 года это
  `convert_dtype` (по умолчанию и так `True`), pandas 3 передаёт её в `args` и падает. `select_dtypes(include=['object'])`
  в pandas 3 по-прежнему выбирает строковые колонки, правка не нужна. `reg:linear` и `silent` xgboost 3.4.1 принимает.
- Потоки: оригинал и адаптер запускаются в два потока (`OMP_NUM_THREADS=2` и `CES_N_JOBS=2`), код не меняется.
- Шум: `seed` в параметрах xgboost 0 → 1 для второго прогона (зерно автора задано, фолды без перемешивания,
  досеивать нечего).
