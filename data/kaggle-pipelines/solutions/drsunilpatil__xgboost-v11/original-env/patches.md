# Правки ноутбука drsunilpatil/xgboost-v11 для E70/E71 (20.10/7)

Оригинал запущен в окружении адаптерного вида (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1,
scipy 1.18.1, xgboost 3.4.1; набор версий skooch__xgboost) на общей обучающей и отложенной части
(`tools/parts.py`, 59716 и 14929 устройств; из этих файлов ноутбук читает только `device_id` и `group`).
Решение исключено по 01.11 (b), поэтому шумового запуска и `patches-noise.json` нет.

- Ввод: `datadir` → `/work/data` (в ней ссылки на zip-файлы соревнования из
  `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/`: phone_brand_device_model, events,
  app_events, app_labels, label_categories); `gender_age_train.csv` / `gender_age_test.csv` → `/work/train_part.csv`
  / `/work/test_part.csv`; остальные имена — с расширением `.csv.zip`.
- Вывод (ячейка 23): посылка в `/work/out/sparse_xgb_v11.csv` с `float_format='%.17g'` и колонкой `pred_group`
  (argmax группы) для сравнения.
- Потоки: `params['nthread'] = 4` (разрешённая правка, общие 12 ядер). user/real полного прогона 125.9/76.7 = 1.6.
- Совместимость, каждая после ошибки прогона на срезе 10000 строк (логи `sm10000/run<N>.log`):
  - `import seaborn` — run1.log:4 `ModuleNotFoundError: No module named 'seaborn'`; снят вместе с
    `import matplotlib.pyplot` (тоже не установлен, проверено импортом в том же окружении). Ни одна ячейка
    их не использует.
  - `sklearn.cross_validation` → `sklearn.model_selection` — run2.log:4 `No module named 'sklearn.cross_validation'`.
  - `clip_lower`/`clip_upper` → `clip(lower=)`/`clip(upper=)` — run3.log:10 `'Series' object has no attribute 'clip_lower'`.
  - `np.NaN` → `np.nan` — run4.log:9 `np.NaN was removed in the NumPy 2.0 release`.
  - `.ix` → `.loc` — run5.log:24 `'DataFrame' object has no attribute 'ix'`.
  - `StratifiedKFold(y, n_folds=10, ...)` → `StratifiedKFold(n_splits=10, ...).split(...)`, первый фолд, seed автора
    4242 — run6.log:49 `unexpected keyword argument 'n_folds'`. Совпадение фолдов со старым
    `cross_validation` не проверялось.
  - Ячейка 14: `shape=(n, len(modelencoder.classes_))` у `Xtr_model`/`Xte_model` (02.11 e / 05.11 t) — run7.log:1064
    `Check failed: num_feature >= num_col_ (21193 vs. 21194)`: без `shape` ширина блока — наибольший код в своей
    части, на срезе тест шире обучения. На полных частях ширины совпадают (131/131 марок, 1345/1345 моделей),
    правка там ничего не меняет.
- Поведение текущего pandas без ошибки (05.11 s): `groupby('device_id')['latitude'].transform(lambda x: x.mode())`
  (ячейка 5) выравнивает результат `mode()` (индекс 0, 1, …) по `event_id`, поэтому `latitude2`/`longitude2` —
  пропуски у всех устройств: регионы широты и долготы — 0 у всех, сдвиг времени `timeadj` — 0. Что давал pandas
  2016 года, не проверено.
