# Правки скрипта alexxanderlarko/scirpus-extreme-bayes-faron1010 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (`params['seed'] = i`, i = 0), `patches-noise.json` — те же правки и
`params['seed'] = i + 1` для шумового прогона.

- Ввод: `directory = '../input/'` (три функции) → `/work/`. Шесть файлов автора собирает
  `make_inputs.py WORKDIR` из вывода `tools/parts.py`: `train_numeric`/`test_numeric` — числовые колонки
  обучающей и отложенной частей (Response только в обучающей), `train_/test_categorical` — Id и 7 колонок автора,
  `train_/test_date` — Id, 5 колонок автора и все «полезные» колонки дат в порядке заголовка Kaggle (по ним
  `get_date_features` выбирает те же 672 колонки, что на полном файле). Значения — из train-файлов Kaggle по Id
  частей, строки в порядке частей (от порядка зависит деление на чётные и нечётные строки, l. 251–252).
- Вывод: `xgb.fmap` и три посылки → `/work/out/`; для сверки берётся `rawxgbsubmission1.csv` (вероятности).
- Совместимость, без изменения логики:
  - `sklearn.cross_validation` → `sklearn.model_selection` (импорт `StratifiedKFold`, не используется).
  - `pd.merge(..., on=columnName, left_index=True)` → без `left_index` (l. 167–171): новый pandas запрещает
    `on` вместе с `left_index` (MergeError). Старый pandas при `on` соединял по колонке, а `left_index` влиял только
    на индекс результата; значения берутся `.values` по позиции, так что они те же (по исходному коду pandas 0.18–0.20,
    не проверено запуском).
  - `blindtraindata.loc[:, col] = ...`, `testdata.loc[:, col] = ...` → `blindtraindata[col] = ...`,
    `testdata[col] = ...` (l. 257, 260): до pandas 1.3 присваивание всей колонке через `.loc` заменяло колонку
    с новым типом; с 2.0 значения пишутся на место со старым типом (whatsnew 1.3.0 и 2.0.0, GH 45333), и в
    строковую колонку категорий число не записывается (TypeError).
  - `feval=` → `custom_metric=` (xgboost 3 убрал `feval`); `ntree_limit=limit` → `iteration_range=(0, limit)`.
  - `eval_mcc`: `y_true[idx]` → `np.asarray(y_true)[idx]`. Строки 315 и 334 передают `train.Response` с
    индексом нечётных строк, а `argsort` даёт позиции; новый pandas ищет их как метки и падает (KeyError) после
    обучения, до записи посылки (решение 02.11 e). Старый pandas, по-видимому, возвращал NaN для отсутствующих меток
    (не проверено); это влияет только на печать MCC на обучении, в адаптер не переносится.
  - `params['nthread'] = 4`: число потоков, на результат hist-деревьев не влияет; адаптер берёт `CES_N_JOBS=4`.
