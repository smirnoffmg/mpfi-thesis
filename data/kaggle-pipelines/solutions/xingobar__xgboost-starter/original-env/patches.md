# Правки скрипта xingobar/xgboost-starter для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; оба полные, пути — плейсхолдер `/work/`.

- Ввод: `build_inputs.py WORKDIR` пишет из частей `tools/parts.py` файлы в формате Kaggle:
  `gender_age_train.csv` (device_id, gender, age, group) — строки обучающей части в её порядке; gender и age —
  столбцы только обучающей таблицы, автор их сразу удаляет (строка 41), но без них `drop` падает, поэтому они
  взяты из `gender_age_train.csv` Kaggle; `gender_age_test.csv` (device_id) — отложенная часть; ссылки на
  `events.csv.zip` и `phone_brand_device_model.csv.zip` Kaggle, которые автор читает целиком (как на Kaggle).
  В скрипте `../input/*.csv` → `/work/...`, листинг `ls ../input` (строка 15) → `ls /work/`.
- Вывод: `output.csv` → `/work/out/output.csv`.
- Потоки: в `params` добавлено `'nthread':4` (разрешённая правка до первого прогона: машина общая).
- Совместимость, каждая — после ошибки прогона оригинала (логи в рабочей папке, `logs/smokeN.log`):
  - `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (smoke1:
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`). Разбиение то же: ShuffleSplit с
    random_state 42.
  - в четырёх `pd.merge(..., on='device_id', left_index=True)` (строки 43, 44, 51, 52) снято `left_index=True`
    (smoke2: `pandas.errors.MergeError: Can only pass argument "on" OR "left_index" and "right_index", not a
    combination of both.`). Ключ слияния — столбец device_id; правые таблицы по одной строке на устройство
    (строки 21–22, 35), поэтому строки и их порядок те же; `left_index` влиял только на индекс результата,
    который дальше не используется (поведение старого pandas с обоими аргументами не проверено запуском).
  - `gbm.predict(..., ntree_limit = gbm.best_iteration)` (строки 102, 107) →
    `iteration_range = (0, gbm.best_iteration)` (smoke3: `TypeError: Booster.predict() got an unexpected keyword
    argument 'ntree_limit'`). `ntree_limit` у мультикласса считал раунды; берутся те же первые best_iteration
    раундов, на один меньше лучшего, как у автора.
- Без правки: `'silent':1` xgboost 3 не знает и пишет `Parameters: { "silent" } are not used.` — параметр только
  глушил журнал. `'random_state':42` xgboost 3.4.1 принимает как seed (в предупреждении его нет).
- Сид (01.11 (a) не нужен: у автора всё засеяно): разбиение `train_test_split(..., random_state=42)` (строка 89)
  остаётся в обоих прогонах; шумовой прогон меняет только seed бустера `'random_state':42` → `1`.
- Пропущенных ячеек нет: скрипт ничего не рисует.
