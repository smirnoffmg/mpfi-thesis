# Правки ноутбука belkacemmamou/nyc-taxi-duration-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, xgboost 3.4.1).

- Ввод: `../input/nyc-taxi-trip-duration/train.zip`, `test.zip` → `/work/train_author.csv` и `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения). В таблице соревнования нет `dropoff_datetime` — столбца только
  обучающей таблицы Kaggle (12.10/12), а ячейка 6 автора первым делом его удаляет и без него падает (`KeyError`).
  `build_inputs.py` восстанавливает его как `pickup_datetime + trip_duration` секунд и пишет `train_author.csv`
  (запуск: `build_inputs.py /work`, перед обоими прогонами). На модель столбец не влияет: автор его удаляет.
- Вывод: посылка в `/work/out/submission.csv`.
- Пропущены ячейки 13, 15, 29–31, 33 (графики); из ячейки 2 сняты импорты matplotlib и seaborn; из ячейки 17 сняты
  два вызова `visualize_outliers` (только графики, фильтры и признак скорости оставлены).
- Потоки: `'nthread': 3` → `'nthread': 4` (адаптер и сверка идут с `CES_N_JOBS=4`).
- Шумовой прогон (`patches-noise.json`): в `params` добавлен `'seed': 1`; у автора seed не задан, у xgboost по
  умолчанию 0. Других отличий от `patches.json` нет.
