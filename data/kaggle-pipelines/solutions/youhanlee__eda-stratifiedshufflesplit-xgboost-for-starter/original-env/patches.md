# Правки ноутбука youhanlee/eda-stratifiedshufflesplit-xgboost-for-starter для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1),
`OMP_NUM_THREADS=2`, как адаптер с `CES_N_JOBS=2`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`).
- Вывод: строка посылки автора (ячейка 58, закомментирована автором) раскомментирована —
  `stratifiedShuffleSplit_xgboost.csv` пишется в каталог запуска (`seed_a/`, `seed_b/`).
- Пропущены ячейки 12, 27–29, 32, 40–41 (графики); сняты импорты matplotlib, seaborn, missingno и `sns.set`,
  вызовы `msno.matrix` в ячейках 18–19 (только графики); строка `%matplotlib inline` снимается `to_script.py`.
- Совместимость, без изменения логики: `np.NaN` → `np.nan` и `np.float` → `float` (удалены в numpy 2.0 и 1.24);
  в ячейках 36–37 `train_null[feature].fillna(..., inplace=True)` → `train_null[feature] = train_null[feature].fillna(...)`
  (pandas 3 с copy-on-write такую цепочку молча не применяет, и в данные ушли бы пропуски; pandas автора заполнял
  колонку на месте); xgboost: список наблюдения передан как `evals=`, `feval` → `custom_metric` (в xgboost 3 `feval`
  нет). `pd.get_dummies` в pandas 3 даёт bool-колонки, а `.values` — object-матрицу; xgboost читает её как те же 0/1,
  правка не нужна и не внесена (в адаптере так же).
- Ошибка автора: `StratifiedShuffleSplit` в ячейке 49 используется без импорта — как записан, ноутбук падает с
  NameError до обучения на любой версии. Добавлено `from sklearn.model_selection import StratifiedShuffleSplit`
  (класс, на документацию которого ссылается ячейка 48; другого класса с этим именем нет). Логика не меняется.
- Сид: разбиение — `random_state=1989` автора; xgb.train автор сид не задаёт, запуск автора — с неявным сидом
  xgboost 0 (`patches.json`).
- Шумовой запуск: в `params` добавлен `'seed': 1` (`patches-noise.json`).
