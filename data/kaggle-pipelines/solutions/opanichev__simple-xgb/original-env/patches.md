# Правки скрипта opanichev/simple-xgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `data_path + 'train.csv'`, `'test.csv'` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения); вывод — `/work/seed_a/submission.csv` (patches.json) и
  `/work/seed_b/submission.csv` (patches-noise.json).
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` после импорта pandas — строки
  как `object`, как их читал pandas 2017 года (иначе проверка `dtype == 'object'` не находит текстовые колонки и PCA
  падает на строках); в обоих вызовах `xgb.train` список оценки передан как `evals=watchlist` (в xgboost 3 он только
  именованный), `feval` → `custom_metric` (`feval` удалён). `n_trees` и `silent` xgboost по-прежнему игнорирует.
- Шумовой запуск (patches-noise.json): `random_seed = 0` → `1` (ShuffleSplit, PCA, FastICA, `random`, numpy) и
  `params['seed'] = random_seed` (у автора seed xgboost не задан, по умолчанию 0; 01.11 (a)). Остальные правки те же.
