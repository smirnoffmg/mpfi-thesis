# Правки ноутбука mdismielhossenabir/new-york-city-taxi-fare-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон.

- Ввод и вывод: `/kaggle/input/new-york-city-taxi-fare-prediction/train.csv`, `test.csv` → обучающая и отложенная
  части общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); посылка `sub.csv` → `/work/out/sub.csv`.
- Пропущена ячейка 3: `sample_submission.csv` читается только для показа `sub.head()`, в посылку не идёт.
- Потоки: `XGBRegressor()` → `XGBRegressor(n_jobs=4)` (разрешённая правка, адаптер идёт с `CES_N_JOBS=4`).
- Совместимость: правок не потребовалось; `select_dtypes(exclude=['object'])` в pandas 3 по-прежнему оставляет
  колонку str `pickup_datetime` за бортом (прогон прошёл без ошибки, в модель идут те же пять колонок).
- Шум: `XGBRegressor(n_jobs=4)` → `XGBRegressor(n_jobs=4, random_state=1)` (у автора seed не задан, по умолчанию
  у xgboost 0). `random_state=42` разбиения автора (ячейка 9) не меняется.
