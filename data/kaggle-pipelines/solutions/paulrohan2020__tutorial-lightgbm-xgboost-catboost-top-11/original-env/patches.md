# Правки ноутбука paulrohan2020/tutorial-lightgbm-xgboost-catboost-top-11 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1, CatBoost 1.2.10). `/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему,
`/work/out/` — на каталог прогона (`seed_a`, `seed_b`).

- Ввод: `../input/santander-value-prediction-challenge/train.csv`, `test.csv` → обучающая и отложенная части общего
  разбиения (20.10/2); `sample_submission.csv` в ячейке 47 → колонка `ID` отложенной части (иначе посылка
  выравнивается по 49 342 строкам теста Kaggle, и строки сверх отложенной части получают NaN).
- Вывод: посылка `submission_combined_lgb_xgb_catboost.csv` (единственная, ячейка 49) → `/work/out/`.
- Пропущены ячейки 2 (`nvidia-smi`), 4, 5, 7, 11, 17 (head, info, размеры, пропуски), 8 (график цели), 19–26 (замеры
  памяти, `get_dummies` и разреженные таблицы — результат дальше не используется; ячейка 26 только определяет
  функцию), 36 (печать важности признаков), 45 (`sub` нигде не записывается), 48 (head посылки).
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn (только графики) и `IPython.display`
  (`display` нигде не вызывается); `early_stopping_rounds`, `verbose_eval`, `evals_result` у `lgb.train` → callbacks
  LightGBM 4; `watchlist` передан в `xgb.train` по имени `evals` (в xgboost 2+ аргументы после `num_boost_round`
  только именованные); `ntree_limit=best_ntree_limit` → `iteration_range=(0, best_iteration + 1)` (параметр удалён
  в xgboost 2); `'tree_method':'gpu_hist'` → `'hist'`: xgboost 3.4.1 отвергает `gpu_hist`
  (`Invalid Input: 'gpu_hist', valid values are: {'approx', 'auto', 'exact', 'hist'}`), а GPU на Mac нет —
  тот же гистограммный алгоритм на CPU. `bagging_frequency` оставлен: LightGBM такого параметра не знает и
  пропускает его с предупреждением — как и LightGBM автора.
- Шумовой запуск (`patches-noise.json`): `seed` и `bagging_seed` LightGBM 42 → 43, `random_state` XGBoost 42 → 43,
  `random_seed` CatBoost 42 → 43; разбиение для ранней остановки (`random_state=42`) не меняется. Это тот же сдвиг,
  что делает адаптер при seed модели 1.
