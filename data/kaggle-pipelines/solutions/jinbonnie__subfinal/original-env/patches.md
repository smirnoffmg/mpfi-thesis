# Правки ноутбука jinbonnie/subfinal для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/nyc-taxi-trip-duration/train.zip`, `test.zip` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`); пропущены ячейки 3–4 (распаковка zip). В таблице `check-data` нет `dropoff_datetime`
  (12.10/12), поэтому его удаление в ячейке 7 идёт с `errors='ignore'`.
- Вывод: посылка ячейки 23 пишется в `work/seed_a/submission.csv` (`seed_b` в шумовом запуске) в рабочем каталоге проверки.
- Пропущены ячейки 11 и 14 (boxplot).
- Совместимость: сняты импорты matplotlib, IPython, imblearn и seaborn (ничем не используются, в окружении их нет);
  `dt.week` → `dt.isocalendar().week` (pandas 2 удалил `dt.week`; та же неделя ISO). `reg:linear` оставлен:
  xgboost 3.4.1 принимает его с предупреждением как `reg:squarederror`.
- Шумовой запуск (`patches-noise.json`): `random_state=1` → `2` в обоих `train_test_split` (ячейка 18), в `parms`
  добавлен `'seed': 1` (у автора xgboost без seed, то есть 0). Это адаптер при seed модели 1.
