# Правки ноутбука priyanka13/nyc-using-xgboost-0-41 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, haversine 2.9.0).

- Ввод: `../input/nyc-taxi-trip-duration/train.zip`, `test.zip` → обучающая и отложенная части общего разбиения
  (`tools/parts.py`). Чтение внешних таблиц ячейки 1 (`NYC_2016Holidays.csv`, `KNYC_Metars.csv`, погода Central Park)
  снято, пропущены ячейки 13–14, где чистится только METAR-погода: ни одна колонка этих таблиц не входит в
  `feature_cols` (ячейка 23), их слияние (ячейки 3, 20) закомментировано автором.
- Вывод: посылка ячейки 29 пишется в `work/out/submission_xgb_best.csv` в рабочем каталоге проверки.
- Совместимость: сняты импорты matplotlib и tensorflow (не используются); `early_stopping_rounds=10` передан
  конструктору `XGBRegressor`, а не `fit`, и снят `ntree_limit=best_ntree_limit` в `predict` (ячейки 25, 27):
  xgboost 3 не принимает ни того, ни другого, а при ранней остановке на модели сам предсказывает по лучшей итерации.
- Шумовой запуск: `random_state=420` → `421` в обоих `train_test_split` (ячейка 24) — единственный seed автора.
  Перестановка и MiniBatchKMeans (ячейка 9) в оригинале без seed, поэтому оба запуска различаются и в них.
