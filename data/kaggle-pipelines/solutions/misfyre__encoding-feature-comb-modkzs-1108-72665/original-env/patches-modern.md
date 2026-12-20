# Правки скрипта misfyre/encoding-feature-comb-modkzs-1108-72665 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1).

- Ввод и вывод: `../input/` и `input/test.csv` → обучающая и отложенная части; посылка в `/work/out/submission.csv`.
- Совместимость: `sklearn.cross_validation.KFold(n, n_folds)` → `sklearn.model_selection.KFold(n_splits).split`;
  `feval` → `custom_metric`; `ntree_limit=best_ntree_limit` → `iteration_range=(0, best_iteration + 1)`.
- Шум: `seed` в параметрах xgboost 0 → 1 для второго прогона.
