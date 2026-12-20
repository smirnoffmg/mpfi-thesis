# Правки ноутбука ashishpatel26/preprocessing-lightgbm-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). `/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части (иначе посылка выравнивается по 49 342 строкам теста Kaggle).
- Вывод: итоговая посылка `sub_lgb_xgb.csv` (последняя, 21.10/1) → `/work/out/`; посылки отдельных моделей
  `sub_lgb.csv`, `sub_xgb.csv` → `/work/side/`, чтобы в каталоге прогона была одна посылка.
- Пропущены ячейки 3–4, 7–8, 12 (head, info, печать пропусков) и 34–35 (печать объяснённой дисперсии).
- Совместимость, без изменения логики: сняты импорты seaborn (только графики) и catboost (не используется, в окружении
  нет); `early_stopping_rounds`, `verbose_eval`, `evals_result` у `lgb.train` → callbacks LightGBM 4 (в режиме dart
  LightGBM 4 раннюю остановку отключает с предупреждением — так же и в адаптере); `watchlist` передан в
  `xgb.train` по имени `evals` (в xgboost 2+ аргументы после `num_boost_round` только именованные);
  `ntree_limit=best_ntree_limit` → `iteration_range=(0, best_iteration + 1)` (параметр удалён в xgboost 2).
  `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает первое как старое имя `reg:squarederror`, второе
  игнорирует с предупреждением.
- Шумовой запуск (`patches-noise.json`): у пяти разложений `random_state=17` → 18, у XGBoost `random_state` 5 → 6,
  в параметры LightGBM дописаны его seed по умолчанию плюс 1 (`data_random_seed` 2, `feature_fraction_seed` 3,
  `bagging_seed` 4, `drop_seed` 5, `objective_seed` 6, `extra_seed` 7). Это тот же сдвиг, что делает адаптер при
  seed модели 1.
