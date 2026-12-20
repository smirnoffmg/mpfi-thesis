# Правки скрипта tmjiang/vanilla-xgboost для E71 (только проверка базового прогона)

Оригинал запускался в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, psutil 7.2.2;
`requirements.txt` этой папки) на обучающей части общего разбиения springleaf (`kaggle.holdout`, seed 20261020; 80 000 строк,
отложено 20 000), смоук-прогон — на первых 2000 строках обучающей части.

- Ввод и вывод: `../input/train.csv`, `../input/test.csv` в значениях по умолчанию четырёх функций чтения → `/work/train_part.csv`,
  `/work/test_part.csv`; посылка → `/work/out/`.
- Совместимость (20.10/7), каждая — по ошибке прогона: `sklearn.cross_validation` → `sklearn.model_selection`;
  `read_csv(date_parser=lambda t: pd.to_datetime(t, format=...))` → `date_format=...` (pandas 3 убрал `date_parser`);
  `psutil.Process.get_memory_info()` → `memory_info()` (psutil 7).
- После этих правок прогон падает в `feature_encoder.fit_transform` (строка 731): ветка `number` (строки 663–670) отдаёт
  матрицу float32, а `FeatureHasher(input_type='string')` (строка 711) принимает только строки —
  `TypeError: feature names must be strings`. Остальные три ветки (`semi-number`, `datetime`, `object`) приводят значения
  к `str` и хэшируются. Та же проверка типа есть в `_hashing.pyx` scikit-learn 0.16.1 и 0.17.1 (исходники прочитаны,
  не запускались), то есть ошибка не от новой версии библиотеки; правки нет, она не выбирается однозначно. Решение — `check.json`.
