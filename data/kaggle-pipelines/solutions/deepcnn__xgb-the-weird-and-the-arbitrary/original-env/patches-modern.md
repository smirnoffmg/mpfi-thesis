# Правки скрипта deepcnn/xgb-the-weird-and-the-arbitrary для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2); вывод —
  `/work/out/xgboost_benchmark_kk.csv`. `/work/` при запуске заменяется рабочим каталогом сверки, `out/` —
  `seed_a/` и `seed_b/` (каталоги, которые читает `tools/compare.py`).
- Совместимость, без изменения логики: в обоих вызовах `xgb.train` список наблюдения передан по имени
  `evals` (в xgboost 2+ аргументы после `num_boost_round` только именованные); `ntree_limit=model.best_iteration`
  → `iteration_range=(0, model.best_iteration)` (параметр удалён в xgboost 2; то же число деревьев).
  `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает первое как старое имя `reg:squarederror`, второе
  пропускает с предупреждением.
- Потоки не заданы, как у автора: xgboost берёт все ядра.
- Шумовой запуск (`patches-noise.json`): те же правки и `params["seed"] = 1` (у автора seed не задан, xgboost
  берёт 0).
