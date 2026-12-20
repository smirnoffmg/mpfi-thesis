# Правки ноутбука gunbl4d3/xgboost-ing-taxi-fares для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv` (`nrows = 6_000_000` оставлен, часть короче) и `test.csv` → обучающая и отложенная
  части общего разбиения (20.10/2); `os.listdir("../input")` → `/work/`.
- Вывод: посылка в `/work/out/taxi_fare_submission.csv`.
- Пропущена ячейка 9 (диаграммы рассеяния и `describe()`): только просмотр, на модель не влияет.
- Ограничение потоков: в `params` добавлен `'nthread': 4` (без него xgb.train занимает все ядра).
- Совместимость: `ntree_limit = model.best_ntree_limit` → `iteration_range = (0, model.best_iteration + 1)` —
  xgboost 2+ убрал `best_ntree_limit` (прогон упал с `AttributeError`); замена из документации xgboost
  («Predict with best_iteration»). `'objective': 'reg:linear'` xgboost 3.4.1 принимает с предупреждением, `'silent'`
  игнорирует с предупреждением — не правились.
- Сид: автор его не задаёт, у xgboost сид по умолчанию 0 — прогон автора (`patches.json`) идёт с ним; шумовой
  прогон (`patches-noise.json`) — тот же файл правок плюс `'seed': 1` в `params`. Разбиение 1 % для ранней остановки
  (`random_state=0`) автор зафиксировал, оно не меняется.
