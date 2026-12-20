# Правки скрипта cast42/xgboost-with-early-stopping для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` (`index_col=0`) → обучающая и отложенная части; ID в них первой колонкой.
- Вывод: посылка `submission.csv` (ID, TARGET) пишется в `/work/out/`. Важность признаков и график (строки 160–168)
  сняты вместе с импортом matplotlib: только показ, а `clf.booster()` в xgboost 3 нет.
- Совместимость, без изменения логики: `from sklearn import cross_validation` → `model_selection as cross_validation`
  (тот же `train_test_split`); `early_stopping_rounds=50` и `eval_metric="auc"` перенесены из `fit` в конструктор
  XGBClassifier (xgboost 2+); `seed=1301` → `random_state=1301`; `ntree_limit=clf.best_iteration` →
  `iteration_range=(0, clf.best_iteration)` (то же число деревьев).
- Потоки: `nthread=4` → `n_jobs=1`, как у адаптера (общий Mac).
- Шумовой запуск (`patches-noise.json`): seed модели 1301 → 1302; разбиение автора 60/40 (`random_state=1301`)
  не тронуто, как и в адаптере, где seed прогона доходит только до модели.
