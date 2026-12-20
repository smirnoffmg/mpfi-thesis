# Правки скрипта vecxoz/vecstack-demo для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Номера строк — по `original/vecstack-demo.py`.

Повтор: `tools/parts.py vecxoz__vecstack-demo $W`, затем `make_sample_submission.py $W` (пишет
`sample_submission.csv` для отложенной части: `id` и `loss` 0, как файл Kaggle), затем
`tools/to_script.py original/vecstack-demo.py original.py patches.json` (и `patches-noise.json` для шумового
прогона), `sed "s#/work/#$W/#g"`, запуск; посылка — `$W/out/s.csv`.

- Ввод и вывод: `dir_path = '../input/'` → `/work/`; `train.csv`, `test.csv` → обучающая и отложенная части общего
  разбиения (`train_part.csv`, `test_part.csv`); `sample_submission.csv` строит `make_sample_submission.py`;
  посылка `s.csv` → `/work/out/s.csv` с `float_format='%.17g'`.
- Потоки (разрешённая правка совместимости, не по ошибке): `nthread = -1` у XGBoost первого уровня (л. 155) → 4,
  `n_jobs = -1` у ExtraTrees и RandomForest (л. 157, 159) → 4, у XGBoost второго уровня (л. 196, потоки не заданы)
  добавлен `nthread = 4`. Проверка user/real на полном прогоне: 112,0 с / 38,7 с = 2,9, вложенных пулов нет.
- Совместимость (20.10/7), каждая — после ошибки прогона оригинала на срезе 10000 строк:
  1. `from sklearn.cross_validation import KFold, StratifiedKFold` (л. 9–10) → `sklearn.model_selection`;
     `KFold(len(y_train), n_folds, shuffle, random_state)` (л. 50) → `KFold(n_folds, shuffle, random_state)`,
     `len(kf)` (л. 62) → `kf.get_n_splits()`, `enumerate(kf)` (л. 65) → `enumerate(kf.split(X_train))`. Ошибка:
     `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (smoke1.log, строка 9 скрипта). Вызов
     `StratifiedKFold` в ветке `stratified` (л. 48) не исполняется (`stratified=False`) и оставлен как есть.
     Совпадают ли фолды старого `cross_validation.KFold` с нынешними при `random_state=0` — не проверено.
  2. `OneHotEncoder(sparse = True)` (л. 141) → `sparse_output = True`. Ошибка: `TypeError: OneHotEncoder.__init__()
     got an unexpected keyword argument 'sparse'` (smoke2.log).
  3. `pd.set_option('future.infer_string', False)` после `import pandas as pd` (л. 101): pandas 3 читает строки как
     `str`, `train_df.dtypes == 'object'` (л. 120) их не находит, коды не строятся. Ошибка: `X_train_sparse.shape:
     (10000, 0)` и `ValueError: could not convert string to float: 'B'` в XGBoost (smoke3.log). Та же правка, что
     в принятом skooch/xgboost.
  4. `subm_df.iloc[:, 1] = np.exp(...)` (л. 199) → `subm_df[subm_df.columns[1]] = np.exp(...)`: в образце Kaggle
     `loss` целый, pandas 3 не кладёт дробные значения в целую колонку. Ошибка: `TypeError: Invalid value
     '[3712.0244 4613.3623 1686.4175 ... ]' for dtype 'int64'` (smoke4.log). Старый pandas заменял колонку целиком.
- `inplace=True` в скрипте нет.
- Шумовой прогон (`patches-noise.json`): те же правки, seed 0 → 1 у всех шести моделей с seed автора
  (XGBoost `seed` л. 155 и 196, `random_state` у ExtraTrees, RandomForest, SGDRegressor, LinearSVR, л. 157, 159,
  173, 184). `random_state=0` разбиения на фолды (умолчание функции `stacking`, л. 29) — seed автора на фолдах,
  остаётся 0 в обоих прогонах.
