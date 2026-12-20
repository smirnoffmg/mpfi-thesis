# Правки ноутбука cashfeg/lightgbm-zero-sample для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; файлы отличаются только seed разбиения.

- Ввод и вывод: `../input/.../train.csv.zip`, `test.csv.zip` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка в `/work/out/sample_lgb.csv`. Снято чтение
  `sample_submission.csv.zip`: таблица только выводится на экран (ячейка 4).
- Пропущены ячейки 2, 3, 4, 7, 9, 11 — только вывод таблиц на экран, в посылку ничего не дают.
- Потоки: в `params` добавлено `"num_threads": 4` (общие 12 ядер; разрешённая правка совместимости).
- Seed (01.11 a): разбиение `train_test_split` (ячейка 13) у автора без seed; `random_state=0` в запуске автора,
  `random_state=1` в шумовом. Seed LightGBM не задан — у библиотеки свои seed по умолчанию; при настройках по умолчанию
  (без bagging и feature_fraction) они на модель не влияют: адаптер с seed 0 совпал с оригиналом побитово.
- Совместимость:
  - `categorical_feature` перенесён из `lgb.train` в `lgb.Dataset` обучающей части (LightGBM 4 убрал аргумент из
    `train`; валидационная часть берёт категории из обучающей через `set_reference`, как и раньше). Ошибка первого
    пробного запуска (срез 5000 обучающих и 2000 отложенных строк, строка 46 скрипта):
    `TypeError: train() got an unexpected keyword argument 'categorical_feature'`.
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора; иначе проверка
    `dtype == 'O'` (ячейка 8) не находит текстовых колонок, LabelEncoder их не кодирует, и LightGBM падает. Ошибка
    второго пробного запуска на том же срезе: `ValueError: pandas dtypes must be int, float or bool.
    Fields with bad pandas dtypes: v3: str, v22: str, ...`.
- `inplace=True` в ноутбуке нет.
