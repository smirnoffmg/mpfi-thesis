# Правки скрипта kueipo/base-on-froza-pascal-single-xgb-lb-0-284 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, xgboost 3.4.1) на macOS.
Скрипт (не ноутбук) переводится в `original.py` через `tools/to_script.py`; `/work/` — каталог с частями
`tools/parts.py`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения, 20.10/2); посылка `Froza_and_Pascal.csv` → `/work/seed_a/` (запуск с seed
  автора, `patches.json`) или `/work/seed_b/` (шумовой запуск, `patches-noise.json`).
- Совместимость, без изменения логики (каждая правка добавлена после ошибки или проверенного расхождения на
  малом прогоне):
  - `set_start_method('fork')` после `from multiprocessing import *`: на macOS Python 3.12 по умолчанию `spawn`,
    процессы пула заново исполняют верх скрипта и пул не запускается (зависание); на Kaggle (Linux) был `fork`.
  - `np.array_split(df, cpu_count())` → `[df.iloc[i] for i in np.array_split(np.arange(len(df)), cpu_count())]`:
    pandas 3 убрал `DataFrame.swapaxes`, и numpy режет таблицу как массив без имён колонок
    (`KeyError: 'ps_car_13'`); правка даёт те же куски строк таблицы, что старый pandas.
  - `.astype(np.int)` → `.astype(int)` (три места): `np.int` удалён в numpy 1.24, был псевдонимом `int`.
  - `train['ps_reg_A'].replace(19,-1, inplace=True)` и три такие же строки → присваивание
    `train['ps_reg_A'] = train['ps_reg_A'].replace(19,-1)`: в pandas 3 (copy on write) замена на месте в колонке,
    взятой из таблицы, таблицу не меняет (проверено: `ChainedAssignmentError`, предупреждение скрыто
    `warnings.filterwarnings("ignore")` автора); старый pandas менял таблицу.
  - `xgb.train(..., 5000, watchlist, feval=gini_xgb, ...)` → `evals=watchlist, custom_metric=gini_xgb`: в xgboost 3
    нет `feval` (`TypeError`), `evals` только по имени. Журнал оценки по-прежнему кончается на `valid-gini`, ранняя
    остановка идёт по Gini автора, как в старом xgboost; Gini считается по рангу, поэтому преобразованная
    вероятность вместо счёта его не меняет.
  - `ntree_limit=model.best_ntree_limit` → `iteration_range=(0, model.best_iteration + 1)` (обе строки предсказания):
    в xgboost 2+ нет `best_ntree_limit` (`AttributeError`).
  - В `params` добавлен `'nthread': 4`: число потоков, как `n_jobs=4` у оценщиков scikit-learn; адаптер работает с
    `CES_N_JOBS=4`. Без правки xgboost занял бы все ядра машины, на которой рядом идут другие прогоны.
- `'silent': True` оставлен: xgboost 3 его не использует и пишет предупреждение, адаптер передаёт его так же.
- Шумовой запуск (`patches-noise.json`): `'seed': 99` → `'seed': 1`. Разбиение `train_test_split(...,
  random_state=99)` автор зафиксировал, оно остаётся в обоих запусках, как в адаптере.
