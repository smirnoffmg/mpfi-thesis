# Правки скрипта omarito/gridsearchcv-xgbregressor-0-556-lb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
datacleaner 0.1.5). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные,
пути через `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения). Вывод: `mercedes.csv` → `/work/seed_a/mercedes.csv` (шум: `/work/seed_b/`),
  `float_format='%.17g'`.
- Совместимость (каждая после ошибки в прогоне оригинала на срезе 1000 строк обучающей части):
  - `data = train_df.append(test_df)` → `pd.concat([train_df, test_df])`: smoke1.log, строка 28 —
    `AttributeError: 'DataFrame' object has no attribute 'append'` (метод удалён в pandas 2). Индекс так же
    не сбрасывается, как у `append` по умолчанию.
  - `pd.set_option('future.infer_string', False)` после `import pandas as pd`: smoke2.log —
    `ValueError: DataFrame.dtypes for data must be int, float, bool or category ... Invalid columns:X0: str, ...`
    (pandas 3 читает текст как `str`, и `autoclean` проверяет `dtype == 'object'`, поэтому текстовые колонки
    не кодировались). Строки снова `object`, как их читал pandas 2017 года.
- Потоки (разрешённая правка совместимости, до первого прогона): `XGBRegressor(nthread=-1)` → `nthread=4`.
  `GridSearchCV` автора идёт последовательно (`n_jobs` не задан), вложенных пулов нет: user/real 1,26 на
  полном прогоне оригинала (422 / 334 с), 1,18 у адаптера (391 / 330 с).
- Seed (01.11 a, до первого прогона): `train_test_split(X, Y)` без seed → `random_state=0` (шум: 1). XGBoost
  автора идёт с seed библиотеки по умолчанию (0) и в запуске автора так и остаётся (05.11 m); в шумовом
  запуске `XGBRegressor(nthread=4, random_state=1)`.
- Без изменений, но с другим поведением в pandas 3 (без ошибки): `fillna(..., inplace=True)` на выбранной
  колонке внутри `autoclean` ничего не делает под Copy-on-Write (`ChainedAssignmentError` в smoke2.log, строка 77
  `datacleaner.py`). В признаках соревнования пропусков нет, у отложенных строк остаётся `NaN` в `y`, который
  сразу отбрасывается; матрица признаков от этого не меняется, правка не нужна. Адаптер вызывает тот же
  `autoclean` и ведёт себя так же.
- Не тронут запрос версии datacleaner к PyPI (`update_check`), он данных не меняет; адаптер его выключает
  (`ignore_update_check=True`).
- Запуск: `python -I -W ignore run.py` — `-W ignore` только убирает предупреждения из журнала.
