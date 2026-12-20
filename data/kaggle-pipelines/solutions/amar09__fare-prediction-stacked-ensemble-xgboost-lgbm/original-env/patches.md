# Правки ноутбука amar09/fare-prediction-stacked-ensemble-xgboost-lgbm для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0). Запуск автора — `patches.json`, шумовой — `patches-noise.json`; оба полные, пути через `/work/`.

- Ввод: `../input/train.csv` (с `nrows=2_000_000`, больше строк обучающей части нет) и `../input/test.csv` →
  `/work/train_part.csv` и `/work/test_part.csv`; `os.listdir("../input")` → `/work/`. `sample_submission.csv`
  (ячейки 95–96 берут из него только рамку посылки) строит `make_sample_submission.py WORKDIR` из ключей
  `test_part.csv` в их порядке, `fare_amount` 11.35, как у Kaggle.
- Вывод: `ensembled_submission.csv` (последняя посылка, 21.10/1; в ней предсказания LightGBM — ячейка 98 не
  записывает смесь в `submission`) → `/work/seed_a/` (шумовой запуск — `/work/seed_b/`); `xgb_submission.csv` и
  `lgbm_submission.csv` → `/work/seed_a_…csv` (`seed_b_…`), вне папок сверки.
- Пропущены ячейки 3, 57, 59, 61, 66, 69, 87 (графики seaborn/matplotlib) и 97 (только комментарии); снят импорт
  matplotlib и seaborn и `sns.distplot` в ячейке 73 (`log1p` цели оставлен).
- Совместимость (каждая — по ошибке прогона): в ячейке 38 снят пробел в начале строки (IPython его терпит, скрипт —
  `IndentationError`; ячейка только считает строки); `infer_datetime_format=True` убран из `pd.to_datetime`
  (pandas 3: `TypeError`; разбор формата по первому значению — поведение по умолчанию с pandas 2);
  `between(..., inclusive=False)` → `inclusive="neither"` (pandas 3 принимает только строку; старое `False` —
  строгие границы).
- Потоки (разрешённая правка): `RandomForestRegressor(n_jobs=4)`, `XGBRegressor(n_jobs=4)`,
  `LGBMRegressor(num_threads=4)`.
- Seed (01.11 a): несидированные `train_test_split` (ячейка 76) и `RandomForestRegressor` (ячейка 78) получают
  `random_state=0` в запуске автора и `random_state=1` в шумовом; в шумовом LightGBM ещё `random_state=1`
  (в запуске автора — сиды LightGBM по умолчанию). XGBoost и лес в посылку не входят.
