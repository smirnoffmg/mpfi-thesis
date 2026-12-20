# Правки скрипта hulkbulk/low-ram-bag-of-apps-python-2-7 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Скрипт написан для Python 2.7, но его синтаксис (print со скобками) Python 3 принимает без правок.
Два файла правок: `patches.json` — запуск автора, `patches-noise.json` — шумовой запуск; различаются только seed.
Заглушки путей: `/work/` — каталог частей (`tools/parts.py`), `/work/out/` — каталог посылки, `/data/` — папка
скачанного соревнования (`dataset/kaggle_data/talkingdata-mobile-user-demographics/data`); подставляются один раз
в выход `tools/to_script.py`.

## Ввод и вывод

- `../input/app_labels.csv`, `app_events.csv`, `events.csv`, `phone_brand_device_model.csv` → те же таблицы
  из `/data/*.csv.zip` (pandas читает zip сам).
- `../input/gender_age_train.csv` → `/work/train_part.csv` с `usecols=['device_id', 'group']`,
  `../input/gender_age_test.csv` → `/work/test_part.csv` с `usecols=['device_id']`: в частях `parts.py` уже есть
  марка, модель, `n_events` и `app_lab` из рамки адаптера, а скрипт строит их сам из исходных таблиц (строки 22–72);
  без `usecols` слияние с `pbd` дало бы `phone_brand_x/_y`. Колонок `gender` и `age` автор не читает.
- Посылка `test_Result.csv` → `/work/out/test_Result.csv`.

## Seed и потоки (без ошибки, по правилам переноса)

- `train_test_split(train, Y, train_size=.80)` без seed (строка 115) → `random_state=0` в запуске автора,
  `random_state=1` в шумовом (01.11 a). В адаптере — seed прогона.
- В `params` добавлен `"nthread": 4` (ограничение потоков, разрешённая правка); в шумовом запуске ещё `"seed": 1`
  вместо библиотечного seed 0 (05.11 m). Строк, деревьев или колонок xgboost не сэмплирует (subsample и colsample
  по умолчанию 1), поэтому его seed на результат не влияет: шум даёт только разбиение 80/20.

## Совместимость (каждая — после ошибки прогона)

Логи прогонов на срезе 8000/2000 строк, по порядку:

1. `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection`.
   Ошибка: `ModuleNotFoundError: No module named 'sklearn.cross_validation'` (smoke 1, строка 10).
2. `np.str` (шесть мест) → после `import numpy as np` добавлено `np.str = str` (псевдоним удалён в numpy 1.24).
   Ошибка: `AttributeError: module 'numpy' has no attribute 'str'` (smoke 2, строка 23).
3. `pd.merge(train|test, pbd, how='left', on='device_id', left_index=True)` → без `left_index=True`.
   Ошибка: `pandas.errors.MergeError: Can only pass argument "on" OR "left_index" and "right_index", not a
   combination of both.` (smoke 3, строка 66). Допущение, не проверено запуском: старый pandas при `on` и
   `left_index` без `right_index` соединял по колонке `device_id` и давал индекс 0..n−1, как обычное `merge`;
   индекс дальше не используется (`concat(..., ignore_index=True)`), порядок строк левой таблицы сохраняется.
4. `df[[...]].astype(np.str).apply(...)` → `df[[...]].map(str).apply(...)` (строки 99–100).
   Ошибка: `TypeError: sequence item 2: expected str instance, float found` (smoke 4, строка 101).
   В pandas 3 `astype(str)` сохраняет пропуск, а pandas < 3 превращал его в строку `"nan"`; руководство по
   миграции pandas 3.0.6 (migration-3-strings, «astype(str) preserving missing values») советует `map(str)`, чтобы
   сохранить старое поведение. У 51336 из 74645 устройств рамки нет событий, их документ содержит токен `nan`;
   адаптер ставит ту же строку (`AuthorText`).
5. `gbm.predict(xgb.DMatrix(test), ntree_limit=gbm.best_iteration)` → `gbm.predict(xgb.DMatrix(test))`.
   Ошибка: `AttributeError: \`best_iteration\` is only defined when early stopping is used.` (smoke 5, строка 137).
   Ранней остановки у автора нет. В xgboost 0.60 (`python-package/xgboost/training.py`, тег v0.60, строки 108–113,
   прочитано, не запускалось) без ранней остановки `best_iteration = nboost - 1 = 64`, и `ntree_limit=64`
   предсказывал по 64 раундам из 65; в xgboost 3 нет ни `ntree_limit`, ни `best_iteration` без ранней остановки.
   По 05.11 (s) и 20.10/7 оставлено сегодняшнее поведение — все 65 раундов, так же в адаптере; старое поведение не
   имитируется. Какой xgboost стоял у автора, не записано.

Предупреждение xgboost 3 `Parameters: { "silent" } are not used.` — не ошибка; параметр оставлен.

Ячеек с графиками в скрипте нет, ничего не пропущено; закомментированные строки автора (77–78, 84–90) не тронуты.
