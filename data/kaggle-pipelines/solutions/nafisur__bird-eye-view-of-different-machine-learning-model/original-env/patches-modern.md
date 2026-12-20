# Правки ноутбука nafisur/bird-eye-view-of-different-machine-learning-model для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1, CatBoost 1.2.10), `MPLBACKEND=Agg` (гистограммы ячеек 23 и 25 рисуются без показа). `/work/` —
рабочий каталог сверки, при запуске заменяется на путь к нему, `/work/out/` — на каталог прогона (`seed_a`, `seed_b`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части с колонкой `target` (как в образце посылки: ячейка 61
  пишет `sub.target = ...` атрибутом, и без готовой колонки pandas её не создаёт).
- Вывод: посылка `sub1.csv` (единственная, среднее четырёх моделей) → `/work/out/`.
- Пропущены ячейки 4–7 (head, info) и 11–12 (таблицы пропусков): только печать.
- Совместимость, без изменения логики: `early_stopping_rounds`, `verbose_eval` у `lightgbm.train` → callbacks
  LightGBM 4; `Model_Summary.append(...)` (удалён в pandas 2) → `pd.concat` с печатью таблицы (ячейки 37, 43, 49, 55;
  таблица только печатается).
- Seed (решение 01.11 (a)): лес автора без seed — `RandomForestRegressor(n_estimators=100)` → `random_state=0`.
  Остальное как у автора: CatBoost `random_seed = 42`, LightGBM без seed (свои значения по умолчанию
  `data_random_seed` 1, `feature_fraction_seed` 2, `bagging_seed` 3), XGBoost без seed (0 по умолчанию).
- Потоки как у автора (`nthread` 5 у LightGBM, все ядра у CatBoost и XGBoost, один у леса).
- Шумовой запуск (`patches-noise.json`): те же правки плюс `random_state=1` у леса, `random_seed = 43` у CatBoost,
  в `params` LightGBM `data_random_seed` 2, `feature_fraction_seed` 3, `bagging_seed` 4, `random_state=1` у XGBoost.
  Это тот же сдвиг, что делает адаптер при seed модели 1; разбиение 80/20 (`random_state=0`) не меняется.
