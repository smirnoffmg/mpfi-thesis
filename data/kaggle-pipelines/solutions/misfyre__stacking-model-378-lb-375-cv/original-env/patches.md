# Правки скрипта misfyre/stacking-model-378-lb-375-cv для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0, CatBoost 1.2.10). Номера строк — строки `original/stacking-model-378-lb-375-cv.py`.

## Ввод и вывод

- `../input/train.csv` → `/work/train.csv`, `../input/test.csv` → `/work/test_part.csv` (общая обучающая и
  отложенная части, 20.10/2); `Data/*.npy` (строки 282–284, 289–291) → `/work/*.npy`; посылка → `/work/out/`.
- `/work/train.csv` собирает `build_train.py` из `train_part.csv`: в рамке соревнования нет колонки
  `dropoff_datetime` (только в обучающей таблице, 12.10/12), а скрипт её разбирает (строка 96) и затем
  выбрасывает из признаков (строка 197). Колонка восстановлена как `pickup_datetime + trip_duration` секунд, как
  она устроена в данных Kaggle; в модель она не попадает. Остальные колонки копируются как текст, без изменения.

## Потоки (разрешённая правка совместимости)

`thread_count=16` у CatBoost → 4 (строка 58); `num_threads = 4` у LightGBM, `nthread = 4` у обоих xgboost.
После дымового прогона user/real = 55,1 / 20,9 = 2,6, вложенных пулов нет.

## Совместимость (каждая — после ошибки в прогоне оригинала)

- `from sklearn.cross_validation import KFold` → `sklearn.model_selection` (smoke1.log, строка 4:
  `ModuleNotFoundError: No module named 'sklearn.cross_validation'`).
- `from sklearn.cross_validation import train_test_split` → `sklearn.model_selection` (smoke2.log, строка 4, та же
  ошибка; функция в скрипте не вызывается).
- `KFold(ntrain, n_folds=5, shuffle=True, random_state=2017)` → `list(KFold(n_splits=5, shuffle=True,
  random_state=2017).split(train))` (smoke3.log, строка 26: `TypeError: KFold.__init__() got an unexpected keyword
  argument 'n_folds'`). Новый KFold — генератор разбиений, а `get_oof` обходит folds трижды, поэтому список; те же
  перемешанные блоки, что у старого (`check_random_state(2017).shuffle` индексов) — не проверено на старом
  scikit-learn.
- `lgb.train(self.param, ...)` получает параметры без `early_stopping_round` (smoke4.log, строка 44:
  `ValueError: For early stopping, at least one dataset and eval metric is required for evaluation`). Автор не
  передаёт LightGBM валидационного набора (строка 44), ядро на Kaggle в 2017 году отработало и дало посылку, значит
  его LightGBM ранней остановки не делал и строил все 400 деревьев (вывод, на старом LightGBM не проверено).

Предупреждения без ошибки: `reg:linear` устарел в пользу `reg:squarederror` (та же цель), параметр `silent` не
используется — оставлены как есть.

## Шумовой запуск (patches-noise.json)

Те же правки, плюс seed моделей 2017 → 2018: `CtbWrapper(seed=2018)`, `XgbWrapper(seed=2018, ...)`,
`LgbWrapper(seed=2018, ...)`, `xgb_params['seed'] = 2018` второго уровня. Seed разбиений (KFold 2017, строка 243;
`xgb.cv(seed=2017)`, строка 306) не меняется, как и в адаптере.

## Не пропущено ничего

Графиков в скрипте нет; печать CV (строки 275–277, 313–314) и запись `.npy` выполняются как у автора.
