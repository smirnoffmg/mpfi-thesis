# Правки ноутбука choithuthoi/my-solution для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `directory = '../input/'` (ячейки 1, 6, 7, 19) → `/work/input/`, папка с четырьмя файлами автора, собранными из
  общей обучающей части и отложенной (`tools/parts.py`): `train_date.csv`, `train_numeric.csv` (с `Response`),
  `test_date.csv`, `test_numeric.csv` для тех же Id, колонки в порядке файлов соревнования. Колонки дат — все
  1156 колонок `train_date` для Id таблицы, как в `load_frame` адаптера.
- Вывод: вероятности по отложенной части `/work/out/proba.csv` (Id, proba) для сверки по AUC; посылка автора
  (порог 0,4) — в `/work/`, вне папки прогона. `/work` при запуске заменяется на рабочую папку.
- Пропущены ячейки 40 (печать MCC на обучении: `dvisibletrain.Response` — у DMatrix нет такого атрибута ни в
  старом xgboost, ни в новом, ячейка падает с AttributeError; на модель и посылку не влияет, её `y_pred`
  перезаписывает ячейка 43) и 44 (график важности).
- Совместимость, без изменения логики:
  - `idxmin`/`idxmax(axis = 1)` в ячейке 7 → на строках, где есть хоть одна дата, с `reindex` по куску: pandas 3
    падает на строке без дат (ValueError: Encountered all NA values), pandas автора возвращал NaN, и код автора
    ставит станцию -1. Таких строк в общей таблице 49.
  - `pd.merge(..., on=columnName, left_index=True)` в `LeaveOneOut` (ячейка 35) → без `left_index`: pandas 3
    отвергает `on` вместе с `left_index`; в pandas автора ключи брались из `on`, а `left_index` менял только
    индекс результата, от которого `.values` и `fillna(x.mean())` не зависят.
  - `silent=True` снят из `xgb.DMatrix` (параметр удалён); `feval=` → `custom_metric=` и
    `ntree_limit=limit` → `iteration_range=(0, limit)` (xgboost 2+). Метрика автора (лучший MCC по порогам)
    зависит только от порядка вероятностей, поэтому от того, что xgboost передаёт ей, не зависит.
- Шумовой запуск: `params['seed'] = i` → `i + 1` (ячейка 39).
