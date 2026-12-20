# Правки скрипта happycube/scirpus-extreme-bayes-faron-36312 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (`params['seed'] = i`, i = 0); `patches-noise.json` — те же правки и
`params['seed'] = i + 1` для шумового прогона.

- Ввод: `directory = '../input/'` (три функции) → `/work/`, где лежат шесть файлов автора, собранные из общей
  обучающей и отложенной части (20.10/2): `train_numeric`/`test_numeric` — колонки `train_numeric` из
  `train_part.csv`/`test_part.csv` (`tools/parts.py`), `train_categorical`/`test_categorical` и
  `train_date`/`test_date` — все колонки этих файлов Kaggle для тех же Id в том же порядке строк.
- Вывод: файл вероятностей `rawxgbsubmission1.csv` → `/work/out/`; две другие посылки (по обучению и с порогом
  0,08) и `xgb.fmap` остаются в рабочей папке запуска.
- Совместимость, без изменения логики:
  - снят импорт `sklearn.cross_validation.StratifiedKFold` (модуля нет; класс не используется);
  - `pd.merge(..., on=columnName, left_index=True)` → без `left_index`: новый pandas запрещает `on` вместе с
    `left_index`; старый брал ключи из колонки `on`, а `left_index` влиял только на индекс результата, который
    автор отбрасывает (`.values`, `fillna` по среднему);
  - `blindtraindata.loc[:, col] = ...`, `testdata.loc[:, col] = ...` → `df[col] = ...`: старый pandas при записи
    целой колонки через `loc` ставил новый массив (float), новый пишет на место и оставляет строковый тип, который
    `DMatrix` не принимает;
  - `feval` → `custom_metric`, `ntree_limit=limit` → `iteration_range=(0, limit)` (xgboost 2+/3);
  - `eval_mcc(train.Response, ...)` → `train.Response.values` в двух печатях MCC по обучению: старый pandas
    индексировал Series с нечётными метками позициями `argsort` как метками (отсутствующие давали NaN), новый
    падает с KeyError; на посылку не влияет.
- Потоки xgboost ограничены `OMP_NUM_THREADS=4` (окружение запуска, не правка кода).
