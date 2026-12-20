# Правки скрипта cast42/gridsearchcv-with-feature-in-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/training.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  вывод: посылка в `/work/out/`.
- Снято: `exec` файла `../input/evaluation.py`, чтение `check_agreement.csv` и `check_correlation.csv` и строка
  `train_eval` (по `min_ANNmuon`, которой нет в таблице соревнования, 12.10/12); блок проверок KS/CvM/AUC отключён
  (`test_agreement_ = False`). Это диагностика на контрольных таблицах организаторов, в модель ничего не идёт.
- Совместимость, логика та же: `sklearn.cross_validation` и `sklearn.grid_search` → `sklearn.model_selection`;
  `StratifiedKFold(y, n_folds=5, shuffle=True)` → `StratifiedKFold(n_splits=5, shuffle=True)` (без seed, как у автора);
  `max(clf.grid_scores_, ...)` → `clf.best_params_, clf.best_score_` (печать). `silent` xgboost 3 игнорирует с
  предупреждением — оставлен.
- Шумовой запуск: `'seed': [1337]` → `[1338]`; фолды в обоих запусках без seed, как у автора.
