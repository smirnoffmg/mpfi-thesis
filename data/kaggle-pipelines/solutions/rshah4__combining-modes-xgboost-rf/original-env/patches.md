# Правки скрипта rshah4/combining-modes-xgboost-rf для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Скрипт без ячеек: `tools/to_script.py` только применяет замены.

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`); посылка в `/work/out/`.
- Совместимость: `sklearn.grid_search` → `sklearn.model_selection` (модуль удалён в scikit-learn 0.20). GridSearchCV
  нынешнего scikit-learn по умолчанию делит на пять фолдов (у автора было три); как и у адаптера, остаётся значение
  по умолчанию. Остальное xgboost 3.4.1 принимает как написано: список параметров, `reg:linear` (предупреждение,
  это `reg:squarederror`), `silent` (неиспользуемый параметр), позиционный `watchlist` и `early_stopping_rounds`.
- Seed (решение 01.11/a): лес автора без `random_state`. Прогон с seed автора (`patches.json`):
  `RandomForestRegressor()` → `RandomForestRegressor(random_state=0)`, бустеры — seed xgboost по умолчанию 0, как у
  автора. Шумовой прогон (`patches-noise.json`): `random_state=1` у леса и `params["seed"] = 1` у бустеров.
- Потоки: оригинал запускается с `OMP_NUM_THREADS=4`, адаптер с `CES_N_JOBS=4`; код не меняется.
