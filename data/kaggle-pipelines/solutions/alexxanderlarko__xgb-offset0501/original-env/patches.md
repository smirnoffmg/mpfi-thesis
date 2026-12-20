# Правки скрипта alexxanderlarko/xgb-offset0501 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scipy 1.18.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`train_part.csv`,
  `test_part.csv` в рабочем каталоге). Вывод — `out/xgb_offset_submission0501.csv`.
- Совместимость, без изменения логики:
  - `from ml_metrics import quadratic_weighted_kappa` → текст модуля `ml_metrics/quadratic_weighted_kappa.py`
    из ml_metrics 0.1.4 (функции `confusion_matrix`, `histogram`, `quadratic_weighted_kappa` как написаны):
    пакет не ставится на Python 3.12 (`use_2to3` в setup).
  - `train.append(test)` → `pd.concat([train, test])` (в pandas 2 `append` удалён).
  - `predict(..., ntree_limit=model.best_iteration)` → `iteration_range=(0, model.num_boosted_rounds() - 1)`:
    в xgboost 2+ нет `ntree_limit`, а `best_iteration` без ранней остановки не определён. В xgboost 0.47 и 0.60
    (`training.py`) без ранней остановки `best_iteration = nboost - 1`, то есть автор предсказывал 499 деревьями
    из 500; это и сохранено.
  - `offsets[j] = fmin_powell(...)` → `np.asarray(fmin_powell(...)).item()`: fmin_powell возвращает массив
    из одного числа, numpy 2.5 не кладёт его в ячейку массива.
  - `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает `reg:linear` как псевдоним `reg:squarederror`,
    `silent` пропускает с предупреждением.
- Шумовой запуск (`patches-noise.json`): те же правки и `params["seed"] = 1` (у автора seed xgboost по умолчанию 0).
  Колонка `Split` (`np.random.randint(5)`, строка 57) берётся из незасеянного генератора numpy, поэтому оба
  запуска оригинала различаются и в ней.
