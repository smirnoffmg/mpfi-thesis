# Правки ноутбука maheshdadhich/i-will-sell-everything-for-free-0-55 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; файлы различаются только seed.

- Ввод: `pd.read_csv('../input/train.tsv', sep='\t')` и `test.tsv` → обучающая часть и отложенная часть без цели
  (`/work/train_part.csv`, `/work/test_part.csv`, CSV из `tools/parts.py`); в отложенной части `train_id`
  переименован в `test_id`, как в тестовом файле соревнования (признаком не служит).
- Вывод: посылка ячейки 38 пишется в `/work/out/`.
- Пропущены ячейки 5, 7, 9, 37 — только графики (seaborn/matplotlib), в посылку ничего не дают; сняты импорты
  seaborn и matplotlib.
- Совместимость (каждая — после ошибки в прогоне): сняты неиспользуемые импорты `haversine` и `nltk`
  (`ModuleNotFoundError`, в окружении их нет); `pd.set_option('future.infer_string', False)` — строки как `object`,
  как их читал pandas 2017 года (pandas 3 падает в ячейке 32: `fillna(0)` пишет целое 0 в строковую колонку).
- Потоки: `'nthread': -1` → `4` (xgboost делит 12 ядер с другими прогонами).
- 01.11 (a): `list(set(keys))` в ячейке 13 (три словаря уровней категорий) → `list(dict.fromkeys(keys))` — те же
  ключи в порядке первого появления; порядок множества строк зависит от хеш-seed процесса, а от порядка
  зависят коды уровней. Тот же порядок — в адаптере.
- 01.11 (a): `TruncatedSVD(..., algorithm='arpack')` в ячейках 25 и 29 берёт начальный вектор из глобального
  генератора numpy без seed: задан `random_state=0` (запуск автора) и `random_state=1` (шумовой запуск).
- seed xgboost: у автора не задан, по умолчанию в xgboost 0; в `xgb_par` явно `'seed': 0` (запуск автора) и
  `'seed': 1` (шумовой запуск). Разбиение `train_test_split(..., random_state=1987)` автора не меняется.
- Остальное без изменений: `'reg:linear'` и `'silent'` xgboost 3.4.1 принимает с предупреждением.
