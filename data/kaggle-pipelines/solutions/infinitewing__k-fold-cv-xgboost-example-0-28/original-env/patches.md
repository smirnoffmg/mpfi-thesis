# Правки ноутбука infinitewing/k-fold-cv-xgboost-example-0-28 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1,
xgboost 3.4.1), `OMP_NUM_THREADS=2`, как адаптер с `CES_N_JOBS=2`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`),
  абсолютные пути рабочего каталога сверки в `/private/tmp`.
- Вывод: `5-foldCV_avg_sub.csv` пишется, как у автора, в каталог запуска (`seed_a/`, `seed_b/`).
- Ячейки не пропускаются.
- Совместимость, без изменения логики: `np.float` → `float` (удалён в numpy 1.24); xgboost 3: список наблюдения
  передан как `evals=` (после `num_boost_round` аргументы только именованные), `feval` → `custom_metric`.
  `'silent': True` оставлен: xgboost 3 его игнорирует с предупреждением, он влиял только на печать.
- Сиды: KFold автора (`random_state=3228`, `shuffle=True`) и сид xgboost 99 заданы автором и не меняются (`patches.json`).
- Шумовой запуск: `'seed': 99` → `'seed': 1` (`patches-noise.json`); разбиение на фолды то же.
