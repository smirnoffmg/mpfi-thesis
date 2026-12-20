# Правки скрипта happycube/ordinal-xgb-ii-lb-45787-cv-es для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора (xgboost по умолчанию, 0), `patches-noise.json` — шумовой запуск;
файлы отличаются одной строкой `params["seed"] = 1`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2); обе посылки — в `/work/out/`. Для compare.py посылка
  `simplexgbtest.csv` каждого запуска кладётся в `seed_a/` или `seed_b/` рабочей папки, обучающий файл
  `simplexgbtrain.csv` остаётся в `out/` (подстановка пути при запуске, не правка логики).
- Ограничение потоков: `params["nthread"] = 4` (общие 12 ядер); у автора не задано. После пробного запуска
  user/real = 2,20/3,51 с — вложенных пулов нет.
- Совместимость, каждая — после ошибки пробного запуска (2000 случайных строк обучающей части, 2000 отложенной):
  - `from sklearn.cross_validation import StratifiedKFold` → `sklearn.model_selection`; вызов
    `StratifiedKFold(y, n_folds=splits, shuffle=False, random_state=42)` → `StratifiedKFold(n_splits=splits,
    shuffle=False).split(gptrain, y)`. Ошибки: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`
    (run1.log), затем `ValueError: Setting a random_state has no effect since shuffle is False` (run5.log):
    без перемешивания `random_state` ничего не меняет. Разбиение на фолды — по алгоритму нынешнего
    scikit-learn (20.10/7).
  - `pd.set_option('future.infer_string', False)` после `import pandas as pd`: строки как `object`, как их читал
    pandas автора (как в принятом skooch/xgboost). Ошибка: `TypeError: Invalid value '-1' for dtype 'str'` в
    `train.fillna(-1, inplace=True)` (run2.log, строка 96) — при типе `str` условие `dtype == 'object'` (л. 34)
    ложно, текстовые колонки не кодируются.
  - `train[col].fillna('Missing', inplace=True)` и то же для `test` → присваивание (pandas 3, copy-on-write,
    как в принятом khaledfayed/xgb-quick-hack1). Лог: `ChainedAssignmentError: ... Such inplace method never works
    to update the original DataFrame or Series` (run3.log, строки 1 и 8).
  - `train[col].value_counts().reset_index()` → `train[col].value_counts().rename(col).rename_axis('index')
    .reset_index()`: колонки `index` и `<col>`, как их называл pandas до 2.0 (по примечаниям к выпуску pandas
    2.0.0: серия `value_counts` теперь называется `count`, а индекс — по исходной колонке; старое поведение не
    запускалось). Ошибка: `KeyError: 'v22'` в `g = g[g[col].isin(traincounts[col])]` (run3.log, строка 58).
  - `ntree_limit = clf.best_ntree_limit` → `iteration_range=(0, clf.best_iteration + 1)` в трёх `predict`,
    печать `clf.best_ntree_limit` → `clf.best_iteration + 1` (xgboost 2 убрал атрибут и параметр). Ошибка:
    `AttributeError: 'Booster' object has no attribute 'best_ntree_limit'` (run5.log). При `num_rounds = 1`
    обученное дерево одно, лучшая итерация — она же.
- Не правилось: `silent` в `DMatrix` xgboost 3.4.1 принимает без ошибки; `params["silent"]` даёт только
  предупреждение `Parameters: { "silent" } are not used.`
- Шумовой запуск: в параметры xgboost добавлен `seed` = 1 (у автора не задан, библиотечный seed по умолчанию 0
  заменён seed запуска).
- Ничего не пропущено: графиков и вывода в скрипте нет; неиспользуемый `StandardScaler` (л. 81) оставлен.
