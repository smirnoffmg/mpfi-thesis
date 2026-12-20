# Правки ноутбука sandeepkumar121995/eda-data-cleaning-xg-boost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора (seed xgboost не задан, по умолчанию 0), `patches-noise.json` — шумовой
запуск; файлы полные, пути через `/work/`.

- Ввод: `../input/train.csv` (`nrows = 5_000_000` оставлен, читаются все 80 000 строк) → `/work/train_part.csv`;
  оба чтения `../input/test.csv` (ячейки 30 и 77) → `/work/test_part.csv`.
- Вывод: посылка ячейки 77 → `/work/out/xgb_4m_utc_with_cleaning.csv`.
- Пропущены ячейки только с графиками: 10, 12, 16, 18, 21, 25, 78 (важность признаков после посылки). Остальные
  ячейки-выводы (describe, head, shape) оставлены, в скрипте они ничего не делают.
- Совместимость: сняты импорты matplotlib и seaborn и `plt.style.use('seaborn-whitegrid')` (только графики;
  `% matplotlib inline` убирает сам to_script.py); `drop(columns=..., axis= 1)` → `drop(columns=...)` в ячейке 69
  (pandas 3 падает с `ValueError: Cannot specify both 'axis' and 'index'/'columns'`; `columns=` и `axis=1` — одна и
  та же ось); `ntree_limit = model.best_ntree_limit` → `iteration_range = (0, model.best_iteration + 1)` в ячейке 76
  (xgboost 2.0 удалил `ntree_limit`, NEWS #8345; замена — по документации xgboost, «Predict with best iteration»).
  `'objective': 'reg:linear'` и `'silent'` оставлены: xgboost 3.4.1 принимает первое как устаревший синоним
  `reg:squarederror`, второе игнорирует (предупреждения подавляет `warnings.filterwarnings('ignore')` автора).
- Потоки: в `params` добавлен `'nthread': 4` (в обоих файлах) — общий Mac.
- Шумовой запуск: в `params` добавлен `'seed': 1`. Seed разбиения `random_state = 42` (ячейка 71) не меняется.
