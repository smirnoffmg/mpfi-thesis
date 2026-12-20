# Правки скрипта chridam/road-2-0-4-fork для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `directory = '../input/'` (три функции) → папка с шестью файлами автора: `train_numeric` и
  `test_numeric` — общая обучающая часть и отложенная (`tools/parts.py`, только колонки train_numeric),
  `train_categorical`, `test_categorical`, `train_date`, `test_date` — строки Kaggle-файла train_* для тех же Id
  в том же порядке, все колонки, текст как в файле. Тестовые файлы автора — отложенная часть.
- Вывод: `rawxgbsubmission1.csv` (вероятности на тесте, по ним сверка) → `/work/out/`; две другие посылки
  (`rawtrainxgbsubmission1.csv`, `xgbsubmission1.csv`) → `/work/side/`, чтобы в папке сверки лежал один файл.
  `/work/` при локальном запуске подставляется путём к рабочей папке; `xgb.fmap` пишется в текущую папку.
- Совместимость, без изменения логики:
  - `sklearn.cross_validation` → `sklearn.model_selection` (импорт не используется);
  - `pd.merge(..., on=columnName, left_index=True)` в LeaveOneOut: pandas 2+ запрещает `on` вместе с
    `left_index`; `left_index` снят. Результат берётся по позиции (`.values`), индекс на него не влияет;
  - `blindtraindata.loc[:, col] = ...` и `testdata.loc[:, col] = ...` → `blindtraindata[col] = ...`:
    pandas 3 не пишет числа в строковую колонку на месте (TypeError); старый pandas заменял колонку
    числовой — иначе DMatrix автора не принял бы таблицу;
  - `feval=` → `custom_metric=` (xgboost 2+), `ntree_limit=limit` → `iteration_range=(0, limit)` (удалён в xgboost 2);
  - `eval_mcc(train.Response, ...)` → `train.Response.values` (две печати MCC на обучении): у
    `blindtraindata` индекс нечётных строк, и `y_true[idx]` по меткам в pandas 1+ падает с KeyError
    (старый pandas давал NaN). На модель и посылку не влияет.
- Шум: `params['seed'] = i` → `i + 1` для второго прогона.
