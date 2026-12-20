# Правки скрипта jsaguiar/lightgbm-with-simple-features для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск автора, `patches-noise.json` — шумовой запуск (те же правки плюс одна строка seed).
Номера строк — `original/lightgbm-with-simple-features.py`.

## Ввод и вывод

- `../input/*.csv` → `/work/*.csv`. Входные файлы собирает `build_inputs.py KAGGLE_DATA_DIR WORK_DIR` из
  `train_part.csv` и `test_part.csv` (`tools/parts.py`): `application_train.csv` и `application_test.csv` —
  собственные колонки заявок обеих частей общего разбиения (кадр адаптера несёт ещё агрегаты побочных таблиц);
  пять побочных таблиц и `bureau_balance` — только строки клиентов этих частей (bureau_balance — строки их кредитов
  бюро), как читает их `load_frame` адаптера. Текст копируется как прочитан (dtype str), числа доходят до
  `read_csv` автора без изменений. Агрегаты автора берутся по строкам одного клиента, поэтому от отбора строк не
  меняются; меняется только набор one-hot колонок (категории, которых нет у клиентов наших частей, не появляются),
  одинаково в адаптере и оригинале.
- Посылка: `submission_file_name` → `/work/out/submission_kernel02.csv`.

## Пропущено

- `import matplotlib.pyplot as plt`, `import seaborn as sns` (строки 26–27) и вызов `display_importances(...)`
  (строка 305): только график важности признаков, после записи посылки, в посылку ничего не идёт. Таблица
  важности `feature_importance_df` по-прежнему считается.

## Совместимость (каждая правка — после ошибки или предупреждения в прогоне оригинала на срезе 2000 строк)

1. `df = df.append(test_df).reset_index()` → `pd.concat([df, test_df]).reset_index()` (строка 51).
   Лог: `AttributeError: 'DataFrame' object has no attribute 'append'` (`run.py`, line 49, in application_train_test).
2. `pd.set_option('future.infer_string', False)` после `import pandas as pd` — строки читаются как `object`, как их
   читал pandas 2018 года. Лог: `KeyError: 'CREDIT_ACTIVE_Active'` (line 114, in bureau_and_balance): pandas 3
   читает текст как `str`, проверка автора `df[col].dtype == 'object'` не находит ни одной текстовой колонки, и
   one-hot не строится.
3. `clf.fit(..., verbose= 200, early_stopping_rounds= 200)` → `callbacks=[early_stopping(200), log_evaluation(200)]`,
   импорт `early_stopping, log_evaluation` из lightgbm (строки 23, 285–286). Лог: `TypeError: LGBMClassifier.fit()
   got an unexpected keyword argument 'verbose'` (line 284, in kfold_lightgbm).
4. `X['col'].replace(365243, np.nan, inplace= True)` → `X['col'] = X['col'].replace(365243, np.nan)` для
   `DAYS_EMPLOYED` (строка 62) и пяти колонок `prev` (строки 136–140). Ошибки нет, но тот же лог печатает шесть раз
   `ChainedAssignmentError: A value is being set on a copy of a DataFrame or Series through chained assignment using
   an inplace method` (run.py:61, :135–:139): под Copy-on-Write pandas 3 такая замена ничего не меняет (документация
   pandas, Copy-on-Write: «chained assignment … will never work»). Матрицы признаков сверены: после правки максимум
   `DAYS_EMPLOYED` на обучающей части −3 и в оригинале, и в адаптере (без правки остался бы 365243 у 17,9 % строк
   кадра); матрицы адаптера и оригинала совпадают побитово (79998 × 789 и 20000 × 789).
5. `pd.get_dummies(..., dummy_na= nan_as_category)` → `..., dtype= np.uint8)` (строка 41): uint8 — значение по
   умолчанию pandas до 2.0 (документация pandas 0.19 и 0.23: «The default remains uint8»), pandas 3 даёт bool. Лог:
   `ValueError: pandas dtypes must be int, float or bool. Fields with bad pandas dtypes:
   CC_NAME_CONTRACT_STATUS_Active_MIN: object, ...`: min/max булевых колонок credit_card_balance после левого
   соединения с клиентами без карт становятся `object`. Значения 0/1 те же.
6. В `clf.fit` и оба `predict_proba` подаётся `.to_numpy(dtype=float)` вместо DataFrame (строки 285, 288, 289);
   обучающая матрица — один объект `train_x_np` и в `fit`, и в `eval_set`, как у автора один `train_x`. Лог:
   `lightgbm.basic.LightGBMError: Do not support special JSON characters in feature name.` (one-hot колонки несут
   запятые и пробелы). Колонки и их порядок те же.

## Потоки и seed

- Потоки: автор сам ставит `nthread=4` (строка 271), правка не нужна; на срезе 10000 строк user/real = 3,5.
- `KFold(..., shuffle=True, random_state=1001)` — seed автора, остаётся.
- LightGBM у автора без seed: в запуске автора остаются seed библиотеки по умолчанию (05.11 m;
  feature_fraction_seed 2, bagging_seed 3, data_random_seed 1). Шумовой запуск (`patches-noise.json`): в
  `LGBMClassifier` добавлен `random_state=1`.
