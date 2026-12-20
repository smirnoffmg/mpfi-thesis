# Правки скрипта datasailor/loo-template-for-low-memory для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Номера строк — `original/loo-template-for-low-memory.py`.

- Ввод: `../input/` (стр. 92) → `/work/`. Шесть файлов автора собирает `build_inputs.py RAW_DIR /work/` из выхода
  `tools/parts.py`: `train_/test_numeric.csv` — обучающая и отложенная части без колонок, которые добавляет адаптер
  (семь категориальных, DateCount, DateMedian); `train_/test_categorical.csv` и `train_/test_date.csv` — строки
  обучающих файлов Kaggle для Id частей, байт в байт, с заголовком (отложенная часть взята из train Kaggle).
  Порядок строк — порядок частей (Id по возрастанию): от него зависят половины `[::2]` и `[1::2]` (стр. 202–203).
- Вывод: вероятности `rawxgbsubmission1.csv` (стр. 318) → `/work/out/`, по ним идёт сверка; файл предсказаний на
  обучающих строках (стр. 313), метки при пороге 0,08 (стр. 323) и карта признаков `xgb.fmap` (стр. 59, 67) →
  `/work/`.
- Совместимость, без изменения логики:
  - `sklearn.cross_validation` → `sklearn.model_selection` (стр. 5; импорт не используется).
  - `pd.merge(..., on=columnName, left_index=True)` (стр. 80–84): pandas 3 запрещает `on` вместе с `left_index`;
    `left_index=True` снят. Левое соединение сохраняет порядок левой таблицы, результат берётся через `.values`;
    что старый pandas принимал оба аргумента и соединял по колонке — не проверено запуском.
  - `blindtraindata.loc[:, col] = ...`, `testdata.loc[:, col] = ...` (стр. 227, 230) → `df[col] = ...`: pandas до 1.3
    при записи целой колонки через `loc` ставил новый массив и тип float (whatsnew 1.3.0, «Try operating inplace when
    setting values with loc and iloc»); pandas 3 пишет на месте и отказывается класть числа в строковую колонку.
  - `feval=` → `custom_metric=` (стр. 275, xgboost 2+); `ntree_limit=limit` → `iteration_range=(0, limit)`
    (стр. 281, 294, xgboost 2+). Ранняя остановка, как у автора, — по последней метрике последнего набора
    (`val-MCC`); xgboost 3 печатает рядом logloss, на остановку она не влияет.
  - `eval_mcc(train.Response, ...)` → `train.Response.values` (стр. 283, 302): pandas 3 ищет по меткам индекса
    половины (1, 3, 5, …) и падает с KeyError; старый pandas (не проверено) подставил бы NaN. Только печать MCC
    на обучающих строках, на модель и посылку не влияет.
- Сиды: у автора `params['seed'] = i`, i = 0 (один фолд, стр. 266–269). Запуск автора — `patches.json`; шумовой
  запуск — `patches-noise.json`, тот же набор правок и `params['seed'] = i + 1`.
- `nthread` не задан, как у автора (все ядра); адаптер работает на `CES_N_JOBS`. Предсказания совпали побитово.
