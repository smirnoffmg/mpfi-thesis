# Правки ноутбука ar89dsl/genetic-algo-feature-selection-hyperparameters для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
numpy 2.5.3). `patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (1); оба
файла полные, отличаются только seed.

Ввод и вывод:
- `../input/santander-customer-satisfaction/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части, `index_col="ID"` как у автора).
- Посылка (ячейка 52): вместо `sample_submission.csv` — ID из `/work/test_part.csv` и вероятность класса 1
  в `/work/out/submission.csv`, `float_format='%.17g'`.

Пропущено (только показ, в посылку не идёт):
- ячейка 8 (`display` типов и `describe`), строка `display(...)` ячейки 10 (замена var3 в ней оставлена);
- ячейки 40, 42, 44, 46 — графики; сняты импорты matplotlib, MaxNLocator, seaborn (ячейка 4).

Потоки: `n_jobs=4` у обоих XGBClassifier (ячейки 38 и 48); у автора не задано. ElasticNet однопоточен,
`cross_val_score` без `n_jobs`. Смоук-прогон (10 000 строк): real 402 с, user 608 с — вложенных пулов нет.

Seed (01.11 a, 05.11 m, 05.11 p):
- Генетический поиск автора не засеян (ячейка 35: «I have not built a seed into the optimisation model»);
  перед поиском XGBoost (ячейка 38) вставлен `np.random.seed(0)` (шумовой запуск: 1), как в адаптере
  (seed модели прогона). Поиск ElasticNet (ячейка 36) оставлен незасеянным: его результат идёт только в
  печать валидации (ячейки 48–49), а засев перед ячейкой 38 отсекает его влияние на глобальное состояние
  numpy (05.11 p).
- XGBClassifier без seed: у xgboost seed по умолчанию 0, в запуске автора не тронут (05.11 m); шумовой
  запуск — `random_state=1` у обоих XGBClassifier.
- `train_test_split(random_state=1989)` и `cross_val_score(cv=5)` (StratifiedKFold без перемешивания)
  не тронуты.

Совместимость (каждая — после ошибки в смоук-прогоне на 10 000 строк, логи smoke1–smoke8):
1. `from sklearn.utils.testing import ignore_warnings` → `sklearn.utils._testing`
   (smoke1: `ModuleNotFoundError: No module named 'sklearn.utils.testing'`).
2. `drop(axis=1,columns=...)` → `drop(columns=...)` в ячейке 14, четыре места
   (smoke2: `ValueError: Cannot specify both 'axis' and 'index'/'columns'`, pandas 3).
3. `np.int(rnd.randint(..., size=1))` → `int(rnd.randint(..., size=1)[0])` (ячейка 19;
   smoke3: `AttributeError: module 'numpy' has no attribute 'int'`; smoke4 с `int(...)`:
   `TypeError: only 0-dimensional arrays can be converted to Python scalars`).
4. Поиск ElasticNet (ячейка 36): `eval_metric='roc_auc'` → `metrics.make_scorer(metrics.roc_auc_score)`
   (smoke3–5: `AttributeError: ElasticNet has none of the following attributes: decision_function,
   predict_proba` на каждом фолде, все оценки 0, затем `ValueError: probabilities contain NaN` в
   `np.random.choice`). Новая оценка считает AUC по `predict` регрессора; что старый scikit-learn
   (`_ThresholdScorer`) делал для регрессора то же — не проверено запуском. В посылку не идёт.
5. `df_pop.append(df_temp, ignore_index=True)` (ячейка 23) и `df_output.append(df_pop_cur, ignore_index=True)`
   (ячейка 33) → `pd.concat([...], ignore_index=True)` (smoke6 и smoke7: `AttributeError: 'DataFrame'
   object has no attribute 'append'`). Ветка `initalise` с третьим `append` не выполняется и не тронута.

`inplace=True` в ноутбуке нет.
