# Правки ноутбука sudosudoohio/stratified-kfold-xgboost-eda-tutorial-0-281 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1),
`OMP_NUM_THREADS=2`, как адаптер с `CES_N_JOBS=2`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`),
  `na_values=-1` оставлено.
- Вывод: `StratifiedKFold.csv` пишется в каталог запуска (`seed_a/`, `seed_b/`), формат чисел автора (полная точность).
- Пропущены ячейки 11 и 14 (графики seaborn); снят импорт seaborn и matplotlib (только графики), строка
  `%matplotlib inline` снимается `to_script.py`.
- Совместимость, без изменения логики: `np.float` → `float` (удалён в numpy 1.24);
  `StratifiedKFold(n_splits=kfold, random_state=42)` без `shuffle` → без `random_state` (scikit-learn теперь
  отвергает, в 2017 году он ни на что не влиял); xgboost: список наблюдения передан как `evals=`, `feval` →
  `custom_metric`, `ntree_limit=mdl.best_ntree_limit` → `iteration_range=(0, mdl.best_iteration+1)`
  (`best_ntree_limit` при одном дереве на раунд равен `best_iteration + 1`; в xgboost 2+ его нет).
- Сид: автор его не задаёт; запуск автора — с неявным сидом xgboost 0 (`patches.json`).
- Шумовой запуск: в `params` добавлен `'seed': 1` (`patches-noise.json`).
