# Правки скрипта hakeem/stacked-then-averaged-models-0-5697 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; каждый полный.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения); вывод — `/work/out/stacked-models.csv`.
- Потоки: в `xgb_params` добавлен `'nthread': 4` (иначе `xgb.train` берёт все ядра). У оценщиков scikit-learn
  в скрипте `n_jobs` нет (у LassoLarsCV по умолчанию один поток). После пробного прогона user/real = 7,26/5,43 с,
  вложенные пулы не протекают, `threadpool_limits` не понадобился.
- 01.11 (a), порядок колонок: `usable_columns = list(set(train.columns) - set(['y']))` (с. 86) — порядок множества
  строк зависит от hash seed процесса, а от порядка колонок зависят `max_features=0.55` у GradientBoostingRegressor
  и путь LARS. Заменено на `[c for c in train.columns if c != 'y']` — порядок таблицы, тот же, что в адаптере;
  в обоих файлах правок.
- 01.11 (a), seed: GradientBoostingRegressor (с. 141) у автора без seed (subsample 0,7, max_features 0,55);
  в запуске автора `random_state=420`, в шумовом 421.
- 05.11 (m): xgboost у автора на seed библиотеки по умолчанию (0) — в запуске автора не тронут; разложения
  (с. 60–80) у автора с `random_state=420` — не тронуты. Шумовой запуск: разложения 421, `'seed': 421` в
  `xgb_params`, GradientBoostingRegressor 421.
- Совместимость (pandas 3): `if train[c].dtype == 'object':` → `... or pd.api.types.is_string_dtype(train[c])`
  (с. 49). Ошибка: `smoke1.log:26: ValueError: could not convert string to float: 'k'` в `tsvd.fit_transform`
  (строки pandas 3 читаются типом `str`, а не `object`, кодирование не срабатывало).
- Совместимость (scikit-learn 1.4 удалил `normalize` у семейства Lars): `LassoLarsCV(normalize=True)` →
  `make_pipeline(StandardScaler(with_mean=False), LassoLarsCV())` (с. 140), замена из документации scikit-learn
  1.0 (whats_new v1.0: «can be reproduced with … make_pipeline(StandardScaler(with_mean=False), LinearModel())»).
  Ошибка: `smoke2.log:251: TypeError: LassoLarsCV.__init__() got an unexpected keyword argument 'normalize'`.
  Точное совпадение со старым `normalize=True` внутри фолдов CV не проверялось (непроверено): старая версия
  делила на норму колонки в каждом фолде, замена — на стандартное отклонение всей обучающей части.
- Без правки: `reg:linear` в xgboost 3.4.1 работает с предупреждением о замене на `reg:squarederror`;
  `n_trees` и `silent` xgboost не использует (предупреждение «Parameters: { "n_trees", "silent" } are not used»).
- Ничего не пропущено: печать R² на обучающей части (с. 152–153) выполняется.
