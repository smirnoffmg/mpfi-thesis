# Правки ноутбука fedewole/simple-tutorial-of-tmdb-box-office-competition для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0, CatBoost 1.2.10). `patches.json` — запуск автора, `patches-noise.json` — шумовой запуск;
оба файла полные, путь `/work/` подставляется один раз (`sed "s#/work/#$W/#g"`), рабочая папка — каталог
запуска, туда CatBoost пишет `catboost_info/`.

- Ввод: `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая
  часть 2400 строк и отложенная 600 строк без цели, 20.10/2).
- Вывод: посылка ячейки 91 → `/work/out/my_submission.csv` с `float_format='%.17g'`. Колонка `id` осталась
  авторской (`arange + 3001`), сверка идёт по порядку строк `test_part.csv`.
- Пропущены ячейки только с графиками: 11 (функции графиков), 12, 16, 56, 86, 87; с ними сняты импорты
  `matplotlib.pyplot` и `seaborn` (больше нигде не используются). Печать (ячейки 5, 39, 47, 54, 64, 66) и
  оценки на обучающей части (80–85) оставлены.
- Потоки: `n_jobs=4` у XGBRegressor и LGBMRegressor, `thread_count=4` у CatBoostRegressor (разрешённая правка,
  на Mac работают три агента). Проверка вложенных пулов: user/real 48,70/27,91 = 1,75 (запуск автора),
  48,51/28,55 = 1,70 (шумовой) — меньше 4, вложенных пулов нет.
- Совместимость (20.10/7), каждая после ошибки:
  - `pd.set_option('future.infer_string', False)` после импорта pandas — строки как `object`, как их читал
    pandas автора. Ошибка: `smoke1.log`, ячейка 20 (`df.loc[df[feature].notnull(),feature]=...`):
    `TypeError: Invalid value for dtype 'str'. Value should be a string or missing value (or array of those).`
  - Ячейка 28: `df["homepage"].fillna(0)` → `.fillna(0).infer_objects()`. pandas до 3.0 при `fillna` колонки
    `object` сам приводил её к числу (в 3.0 опция `future.no_silent_downcasting` объявлена ненужной, GH 59502,
    whatsnew v3.0.0); без этого `homepage` остаётся `object`. Ошибка: `smoke2.log`, ячейка 89
    (`lgb_pred=model_lgb.predict(test)`): `ValueError: pandas dtypes must be int, float or bool. Fields with bad
    pandas dtypes: homepage: object`. То, что pandas автора давал здесь int64, не проверено запуском старой
    версии.
  - Ячейка 89: `model_cat.predict(test)` → `model_cat.predict(test.values)`: модель обучена на `train.values`,
    порядок колонок тот же. Ошибка: `smoke3.log`, `_catboost.CatBoostError: ...features_layout.cpp:124: All
    feature names should be different, but 'Clint Eastwood' used more than once.` (ячейка 63 даёт одинаковые
    имена фиктивных колонок актёра и режиссёра). Что CatBoost времени автора принимал повторяющиеся имена, не
    проверено (посылка автора на Kaggle этим путём прошла).
- Без правки: `objective='reg:linear'` в xgboost 3.4.1 только предупреждает (`reg:linear is now deprecated in
  favor of reg:squarederror`); `release_date` (m/d/yy) pandas разбирает через dateutil (`Could not infer format`),
  двузначные годы ложатся в окно ±50 лет от года запуска: в 2026 году '69'–'75' — 2069–2075 (проверено:
  `dateutil.parser.parse('6/30/72')` → 2072-06-30, '6/30/76' → 1976), в 2019 году автора это были 1969–1975
  (не проверено запуском).
- Seed: автор не задаёт seed ни одной модели. Запуск автора оставляет значения библиотек по умолчанию (05.11 m):
  xgboost и CatBoost — seed 0, LightGBM — свои seed по умолчанию. Шумовой запуск (`patches-noise.json`):
  `random_state=1` у XGBRegressor и LGBMRegressor, `random_seed=1` у CatBoostRegressor.
