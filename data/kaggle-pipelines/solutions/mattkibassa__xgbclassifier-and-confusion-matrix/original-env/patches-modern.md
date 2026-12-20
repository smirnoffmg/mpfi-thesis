# Правки ноутбука mattkibassa/xgbclassifier-and-confusion-matrix для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → обучающая и отложенная части. Ячейка 6
  автора сама заменяет `test` копией обучающей таблицы (`test = train.loc[...]`); это не тронуто, его eval_set и AUC
  по-прежнему считаются на обучающих строках.
- Вывод: у автора посылки нет — запись закомментирована, а `m2_xgb.predict_proba(X_test)` в ячейке 31 подаёт все
  колонки модели, обученной на отобранных, и падает. Строка заменена предсказанием на отложенной части через тот же
  отбор автора (`sfm.transform(holdout[X_train.columns])`) с записью `/work/out/submission.csv` (ID, TARGET) —
  как закомментированная посылка автора.
- Пропущены: доли классов (4; `value_counts` в pandas 2+ называет колонку `count`, `df['TARGET']` падает), матрица
  ошибок (25), дерево (27), кривая точность — полнота (29): только показ. Сняты импорты seaborn, matplotlib,
  `plot_tree`, `rcParams` и `sns.set`.
- Совместимость: `eval_metric="auc"` перенесён из `fit` в конструктор XGBClassifier (xgboost 3 не принимает его в
  `fit`); на модель не влияет — ранней остановки нет.
- Потоки: `n_jobs=-1` у леса и `nthread=-1` у xgboost → 2 (общий Mac); на результат деревьев не влияет.
- Шумовой запуск: `RandomForestClassifier(random_state=0)` → 1, `seed=1729` → 1730.
