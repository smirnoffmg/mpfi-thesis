# Правки ноутбука jiegeng94/simple-tmdb-prediction-with-gradient-boosting для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, mlxtend 0.25.0, xgboost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой; оба полные, пути через `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`.
- Вывод: последняя посылка (ячейка 89) → `/work/seed_a/submission.csv` (`seed_b` в шумовом запуске) с `float_format='%.17g'`; первая посылка (ячейка 77) → `/work/first_submission.csv`, вне папок сверки.
- Шумовой запуск: `random_state=1` → `2` в модели ячейки 89 (seed, который автор вписал сам).
- Потоки: `n_jobs=4` у `RandomForestRegressor` (ячейка 55) и `ExtraTreesRegressor` (ячейка 61), `n_jobs=-1` → `4` в `cross_validate` (ячейка 73). `GridSearchCV(n_jobs=-1)` и бустинги в `select_model` (ячейка 71) не тронуты: функция не вызывается (её вызов закомментирован автором). На полных прогонах user/real 2,09 и 2,13, вложенных пулов нет.
- Только графики: пропущены ячейки 36, 37, 39, 40, 43, 45, 47, 49; убраны импорты matplotlib и seaborn с настройками стиля (ячейка 2), `plot.barh`/`plt.title` в ячейках 53 и 55, импорт `plot_sfs` и строки рисунка в ячейке 88. Вычисления этих ячеек сохранены.

Совместимость, по одной правке на ошибку из журнала запуска:

| Правка | Ячейка | Ошибка | Журнал |
| --- | --- | --- | --- |
| `iteritems()` → `items()` | 26 | `AttributeError: 'Series' object has no attribute 'iteritems'` (строка 151 скрипта) | smoke1.log |
| `criterion='mse'` → `'squared_error'` | 73 | `InvalidParameterError: The 'criterion' parameter of GradientBoostingRegressor must be a str among {'squared_error'}. Got 'mse' instead.` | smoke2.log, строка 374 скрипта |
| то же | 76 | та же ошибка | dbg76.log, строка 398 |
| то же | 88 | та же ошибка | dbg88.log, строка 502 |
| `sfs.fit(X, y, custom_feature_names=candidates)` → `sfs.fit(X, y)` | 88 | `TypeError: BaseGradientBoosting.fit() got an unexpected keyword argument 'custom_feature_names'` | dbg2.log |

Журналы лежали в рабочей папке и удалены вместе с ней. dbg76, dbg88 и dbg2 — отладочные копии скрипта с одним проходом цикла RFECV вместо десяти (`range(1)`, `importance==1`), чтобы дойти до следующей ошибки за минуту; результаты сверки получены только из полных запусков по сохранённым файлам правок. Убранное имя в `custom_feature_names` только подписывало колонки: `X` — таблица, имена mlxtend берёт из неё.

Не правится (05.11 s, 05.11 p):

- `criterion='friedman_mse'` в ячейке 89 оставлен: scikit-learn 1.9.1 принимает его с `FutureWarning` ("It has no effect", `ensemble/_gb.py`, строка 666), деревья строятся с `squared_error` (строка 482). У автора критерий был другим; как это меняло его результат, не проверено.
- `dt.month`, `dt.dayofweek`, `dt.quarter` в pandas 3 дают `int32` (проверено на `dt.month`, `dt.dayofweek`), поэтому `select_dtypes` в ячейках 53, 65, 74, 88 их не берёт (индексы SFS в журнале: `release_year` — 9, следующий за ним уже жанр). На посылку не влияет: её список набран руками. Что было в версии автора, не проверено.
- Случайные шаги без seed, не доходящие до посылки ячейки 89, оставлены без seed и выполняются: леса в RFECV (55), `ExtraTreesRegressor` (61), модели ячеек 73, 76, 88, `sample` в ячейках 3 и 26. Порядок `list(set(...))` в ячейке 63 зависит от хэша строк и тоже не доходит до посылки.
