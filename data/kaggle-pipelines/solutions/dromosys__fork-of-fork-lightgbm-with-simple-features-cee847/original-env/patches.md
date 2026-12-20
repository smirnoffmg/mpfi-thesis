# Правки скрипта dromosys/fork-of-fork-lightgbm-with-simple-features-cee847 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск автора (seed LightGBM по умолчанию), `patches-noise.json` — тот же файл плюс шумовой seed.
Номера строк — файла `original/fork-of-fork-lightgbm-with-simple-features-cee847.py`.

## Ввод и вывод

- `../input/<таблица>.csv` → `/work/<таблица>.csv` для всех восьми таблиц (строки 31, 32, 83, 84, 141, 187, 208, 241).
  Файлы собирает `build_inputs.py` (хранится здесь же) из частей `tools/parts.py`: `application_train.csv` и
  `application_test.csv` — обучающая и отложенная части с колонками таблицы заявок соревнования; шесть побочных
  таблиц — строки клиентов этих двух файлов, байт в байт и в порядке файлов Kaggle (`bureau_balance` — строки их
  кредитов бюро). Так же их читает `load_frame` адаптера; агрегаты по клиенту от этого не меняются.
  Запуск: `build_inputs.py <каталог частей> /work`.
- Посылка: `submission_file_name` → `/work/out/submission_kernel02.csv` (строка 367).

## Пропущено (только графики)

- Импорты `matplotlib.pyplot`, `seaborn` (строки 9–10) и вызов `display_importances(feature_importance_df)`
  (строка 316, после записи посылки): функция только рисует и сохраняет PNG важности признаков, в посылку ничего не
  идёт. Таблица важности по фолдам (строки 302–306) считается, как у автора.

## Совместимость (каждая правка — после ошибки в прогоне на срезе 10000/2500 строк)

1. `df.append(test_df)` → `pd.concat([df, test_df])` (строка 34). Ошибка: `AttributeError: 'DataFrame' object has
   no attribute 'append'` (pandas 2 удалил `append`).
2. `df[live].sum(axis=1)` → `sum(axis=1, numeric_only=True)` (строка 49). Ошибка: `TypeError: can only concatenate
   str (not "int") to str` — в `live` попадают `FLAG_OWN_CAR` и `FLAG_OWN_REALTY` ('Y'/'N'). Старый pandas
   (`numeric_only=None`) отбрасывал нечисловые колонки сам (не проверено запуском старой версии) — это пример из 20.10/7.
3. `if df[col].dtype == 'object']` → `... or pd.api.types.is_string_dtype(df[col])]` в `one_hot_encoder` (строка 23).
   Ошибка: `KeyError: 'CREDIT_ACTIVE_Active'` (строка 124): pandas 3 читает текст как `str`, а не `object`, и
   one-hot не делался ни для одной таблицы. Та же правка, что в принятом shivamb.
4. `early_stopping_rounds= 200`, `verbose= 1000` в `fit` → `callbacks=[early_stopping(200), log_evaluation(1000)]`,
   импорт `early_stopping, log_evaluation` (строки 6, 297). Ошибка: `TypeError: LGBMClassifier.fit() got an
   unexpected keyword argument 'verbose'` (LightGBM 4).
5. Матрица фолда и теста подаётся в LightGBM как `to_numpy(dtype=float)` (после строки 275; строка 300). Ошибка:
   `ValueError: pandas dtypes must be int, float or bool. Fields with bad pandas dtypes:
   CC_NAME_CONTRACT_STATUS_Active_MAX: object, ...` — `get_dummies` pandas 2+ даёт `bool`, максимум по клиенту
   остаётся `bool`, а после левого соединения с пропусками становится `object`. Значения те же (1.0/0.0/NaN); имена
   признаков LightGBM нужны только для печати. Обучающая матрица передаётся в `eval_set` тем же объектом, так что
   LightGBM по-прежнему узнаёт в ней обучающие данные.

## Молчаливое изменение без ошибки (20.10/7)

6. `df['DAYS_EMPLOYED'].replace(365243, np.nan, inplace= True)` (строка 42) и пять таких же замен в
   `previous_applications` (строки 144–148) → присваивание `df[c] = df[c].replace(365243, np.nan)`. Под
   Copy-on-Write pandas 3 цепочечный `inplace` на выбранной колонке ничего не меняет (руководство по миграции pandas,
   раздел Copy-on-Write: «Calling `replace(..., inplace=True)` on `df["foo"]` is a form of chained assignment and will
   not modify `df` under CoW»); прогон печатает `ChainedAssignmentError: ... Such inplace method never works to
   update the original DataFrame` на строках 42 и 144–148. Без правки 365243 остаётся в `DAYS_EMPLOYED` у 14279 строк
   обучающей части и 3613 строк отложенной. Адаптер делает ту же замену; матрицы признаков адаптера и оригинала
   совпадают (прогон адаптера с seed LightGBM по умолчанию даёт посылку оригинала до последнего бита).

## Потоки

- LightGBM у автора уже ограничен `nthread=4` (строка 279); других пулов в скрипте нет (joblib не используется).

## Seed

- Запуск автора (`patches.json`): seed LightGBM не задан, действуют seed библиотеки по умолчанию (05.11 m);
  фолды — `KFold(..., random_state=47)` автора.
- Шумовой запуск (`patches-noise.json`): в `LGBMClassifier` добавлен `random_state=1`; фолды прежние.
