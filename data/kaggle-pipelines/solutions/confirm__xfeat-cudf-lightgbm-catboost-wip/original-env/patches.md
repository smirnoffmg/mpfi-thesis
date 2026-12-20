# Правки ноутбука confirm/xfeat-cudf-lightgbm-catboost-wip для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
CatBoost 1.2.10) и xfeat с ветки master (github.com/pfnet-research/xfeat, коммит b199c3c, версия 0.1.1) —
тот же код, что ставит ячейка 2 автора.

- Ввод и вывод: пути автора не тронуты. Скрипт запускается из `run/` рядом с `input/` и `working/`, как на
  Kaggle: `../input/bnp-paribas-cardif-claims-management/train.csv.zip` и `test.csv.zip` — обучающая и
  отложенная части общего разбиения (20.10/2) в zip, `sample_submission.csv.zip` — ID отложенной части с
  PredictedProb 0,5 (только заготовка посылки). Сверяется `../working/solution_blend.csv` — последняя
  посылка, смесь 0,6 · CatBoost + 0,4 · LightGBM (21.10/1).
- Пропущены ячейки 0 (распаковка RAPIDS), 2 (pip install xfeat), 5, 7, 9, 11, 13 (`head()`), 15 (`ls`).
- Совместимость:
  - xfeat не ставится pip-ом под Python 3.12 (зависимость ml_metrics не собирается: `use_2to3`), поэтому
    исходники master подключаются через `sys.path`; для импорта xfeat в окружении есть optuna.
  - cuDF нет (нет GPU): снят `import cudf`, в `target_encoding` кадры передаются кодировщику как pandas
    (`cudf.from_pandas(...)` → кадр, `.to_pandas()` → кадр). Автор шёл по ветке cuDF целевого кодирования
    xfeat (`_CuPy_MeanEncoder`: среднее цели по категории через groupby); ветка pandas
    (`_MeanEncoder.fit`) считает те же средние отдельной маской на каждую категорию и на сочетаниях из
    11 колонок (почти по категории на строку) не заканчивается. `_MeanEncoder.fit` заменён тем же расчётом
    через `pd.Series(y).groupby(X).mean()`; классы, таблица соответствия и 0 для невиданных — как у xfeat.
  - LightGBM 4: `verbose_eval` → `callbacks=[lgb.log_evaluation(30)]`.
- Шумовой запуск: все три seed автора на единицу больше — `KFold(..., random_state=112)`, CatBoost
  `random_seed` 432014, LightGBM `seed` 2 (`patches-noise.json`).
