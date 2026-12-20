# Правки ноутбука donniedarko/darktaxi-tripdurationprediction-lb-0-385 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Каталог частей и каталог посылки задаются переменными `E71_WORK` и `E71_OUT`.

- Ввод: ячейка 2 читает `../input/train.csv` дважды (`pd.concat((train.csv, train.csv))`) — у опубликованного
  ноутбука нет тестовых строк, `X_test` пуст, посылка пустая; оценка LB 0,385 в заголовке получена при чтении
  `test.csv` вторым файлом. Первое чтение → `train_part.csv`, второе → `test_part.csv` (отложенная часть без цели).
  Вопрос на просмотр: так ли переносится ноутбук, который автор сломал.
- Ввод: в ячейке 3 снята строка `dropoff_datetime`: этой колонки нет в таблице соревнования, которую видит перенос
  (её нет в test, 12.10/12); ни один признак её не использует.
- Вывод: `df_sub.to_csv('subs/sub001.csv')` → `$E71_OUT/sub001.csv`.
- Пропущены ячейки 10 и 29 (графики) и 33 (тепловая карта корреляций); `np.random.permutation` в 10 и 29 нужна только
  графикам.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn, добавлен `import os`;
  `.dt.weekofyear` → `.dt.isocalendar().week` (удалено в pandas 2); `pd.TimeGrouper(group_freq)` →
  `pd.Grouper(freq=group_freq)` (удалено в pandas 1); снят `.drop('dropoff_cluster', axis=1)` после
  `groupby('dropoff_cluster').rolling('240min').mean()` — новый pandas не возвращает колонку группировки, старый
  возвращал её среднее (саму её), и автор её сразу отбрасывал; `early_stopping_rounds=10` перенесён из `fit` в
  конструктор `XGBRegressor` (xgboost 2+); `ntree_limit=xgb.best_ntree_limit` → `iteration_range=(0, xgb.best_iteration + 1)`.
- Шумовой запуск: `KFold(..., random_state=1989)` → 1990, в `XGBRegressor` добавлен `random_state=1`.
  `MiniBatchKMeans` (ячейка 28) у автора без seed в обоих запусках.
- Диагностика (не часть сверки): с `np.random.seed(0)` перед `MiniBatchKMeans` оригинал совпадает с адаптером при
  seed 0 — медиана относительной разницы 0,0, максимум 2,2e-16 (округление при записи CSV).
