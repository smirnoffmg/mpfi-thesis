# Правки скрипта scirpus/lexical-encoding-with-xgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1).
Два файла правок: `patches.json` — запуск с seed автора, `patches-noise.json` — тот же набор плюс смена seed.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части, `tools/parts.py`); посылка `xgbsubmission.csv` → `/work/out/xgbsubmission.csv`.
- Вспомогательный файл: `sample_submission.csv` (l. 158) строит `make_sample_submission.py WORKDIR` из `test_part.csv`:
  `id` в порядке отложенной части, `loss = 0` — как в файле Kaggle (`id,loss` / `4,0`).
- Ограничение потоков (разрешённая правка совместимости): `'nthread': 4` в `xgb_params`. Проверка вложенных пулов:
  user/real 4,31/3,86 на пробном прогоне 10000 строк, 14,07/9,38 на полном — меньше 4.
- Совместимость, каждая — после ошибки в прогоне (журналы пробных прогонов на 10000 строк):
  - `from sklearn.cross_validation import KFold` → `sklearn.model_selection` —
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`. Ветка k-fold (l. 112–138) при `kfolds = 1`
    не исполняется, её вызов `KFold(n, n_folds)` не тронут.
  - `feval=xg_eval_mae` → `custom_metric=xg_eval_mae` в исполняемом `xgb.train` (l. 145–148) —
    `TypeError: train() got an unexpected keyword argument 'feval'`.
  - `predict(dtest, ntree_limit=gbdt.best_ntree_limit)` → `iteration_range=(0, gbdt.best_iteration + 1)` (l. 149–150) —
    `AttributeError: 'Booster' object has no attribute 'best_ntree_limit'`.
  - перед `submission.iloc[:, 1] = ...` (l. 167) колонка посылки приводится к float64 —
    `TypeError: Invalid value '[3620.2957 1099.2306 1290.5934 ... 2595.596  1340.2231 2334.4365]' for dtype 'int64'`
    (pandas 3 не повышает тип целой колонки при записи дробных; старый pandas повышал — не проверено запуском).
- Предупреждения без правки: `reg:linear` устарел (xgboost сам берёт `reg:squarederror`, при своей целевой функции
  автора роли не играет), параметр `silent` не используется.
- Ничего не пропущено: печать асимметрии и потерь, `allpredictions.head()` оставлены.
- Шумовой запуск (`patches-noise.json`): `'seed': 0` → `'seed': 1` в `xgb_params`.
