# Правки ноутбука judesen/fare-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод и вывод: `../input/train.csv` (с `nrows=10_000_000`, оставлено) и `test.csv` → обучающая и отложенная части
  общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); посылка `sub_fare.csv` → `/work/out/`.
- Пропущена ячейка 9 (тепловая карта корреляций; `train.corr()` на колонках дат и строк в pandas 3 падает, на модель не
  влияет); из ячейки 0 сняты импорты seaborn и matplotlib (только графики; `%matplotlib inline` снимает to_script.py).
  Ячейка 3 — markdown с `sns.pairplot`, в скрипт не попадает.
- Совместимость, без изменения логики: `dt.week` и `dt.weekofyear` → `dt.isocalendar().week` (удалены в pandas 2;
  колонки недели до модели не доходят, ячейка 10 оставляет только `haversine`); `drop(..., 1, inplace=True)` →
  `axis=1` (позиционный `axis` удалён в pandas 2); `ntree_limit = model.best_ntree_limit` →
  `iteration_range=(0, model.best_iteration + 1)` (xgboost 2+ убрал `ntree_limit` и `best_ntree_limit`; при одном дереве
  на раунд это то же число деревьев). `reg:linear` xgboost 3.4.1 принимает (устаревший синоним `reg:squarederror`,
  предупреждение), не менялся.
- Seed (01.11 a): `RandomForestRegressor()` у автора без seed → `random_state=123` (seed автора — 123 его
  `train_test_split`, он остаётся). `xgb.train` у автора без seed (0 по умолчанию) — оставлен; без подвыборки seed
  xgboost ничего не меняет (адаптер с seed 123 совпал с оригиналом побитово).
- Потоки: оригинал запускается с `OMP_NUM_THREADS=4`, адаптер с `CES_N_JOBS=4`; код не меняется.
  Лес оригинала идёт в один поток (`n_jobs` по умолчанию), результат от этого не зависит.
- Шумовой запуск (`patches-noise.json`): те же правки, `RandomForestRegressor(random_state=1)` и `'seed':1` в `params`
  xgboost.
- По умолчанию scikit-learn 1.9 у `RandomForestRegressor()` 100 деревьев; в образе Kaggle 2018 года, вероятно, было 10
  (умолчание сменилось в 0.22; версия образа не проверялась) — дрейф версий (20.10/7), одинаковый в адаптере и оригинале.
