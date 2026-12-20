# Правки скрипта insaff/xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка в `/work/out/`. При запуске на Mac префикс `/work/`
  в готовом скрипте заменён на рабочий каталог (как монтирование).
- Совместимость: `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2016 года
  (иначе проверка автора `dtype == 'object'` не находит текстовых колонок и `astype(float)` падает);
  `sklearn.cross_validation` → `sklearn.model_selection`; `train.append(test)` → `pd.concat([train, test])`
  (pandas 2+); `early_stopping_rounds` и `eval_metric` переданы модели, а не `fit` (xgboost 2+);
  `ntree_limit=clf.best_ntree_limit` → `iteration_range=(0, clf.best_iteration + 1)` (xgboost 2+).
- Шумовой запуск (`patches-modern-noise.json`): `seed=2100` → `2101`.
