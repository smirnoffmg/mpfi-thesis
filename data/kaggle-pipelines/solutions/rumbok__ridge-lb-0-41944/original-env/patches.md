# Правки скрипта rumbok/ridge-lb-0-41944 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1).
`patches.json` — запуск автора, `patches-noise.json` — шумовой запуск; оба полные, пути через `/work/`.

- Ввод: `pd.read_table(os.path.join(INPUT_PATH, 'train.tsv'), ...)` и `'test.tsv'` → `pd.read_csv('/work/train_part.csv', ...)`
  и `'/work/test_part.csv'` (части `tools/parts.py` записаны в CSV); `engine='c'` и `dtype` категорий автора сохранены.
  В отложенной части `train_id` переименован в `test_id`, как в тестовом файле соревнования (скрипт берёт из него
  `submission` и удаляет его).
- Вывод: `submission_ridge.csv` пишется в `/work/out/`.
- Пропущенных шагов нет: скрипт целиком, печати сохранены.
- Совместимость, каждая — после ошибки прогона оригинала на срезе 5000/2000 строк:
  - `stopwords = frozenset([...])` → тот же список `['the', 'a', 'an', 'is', 'it', 'this', ]`. Ошибка:
    `sklearn.utils._param_validation.InvalidParameterError: The 'stop_words' parameter of HashingVectorizer must be a str
    among {'english'}, an instance of 'list' or None. Got frozenset({'the', 'it', 'is', 'an', 'a', 'this'}) instead.`
    scikit-learn сам делает из списка frozenset, порядок слов ни на что не влияет.
  - `ItemSelector`: `dataframe[self.field].cat.codes[:, None]` → `.cat.codes.to_numpy()[:, None]`. Ошибка:
    `ValueError: Multi-dimensional indexing (e.g. `obj[:, None]`) is no longer supported. Convert to a numpy array before
    indexing instead.` Ветка числовых колонок (`dataframe[self.field][:, None]`) не исполняется — обе колонки one-hot
    категориальные — и не тронута.
  - `Ridge(..., normalize=False, ...)` → без `normalize` (у автора значение по умолчанию). Ошибка:
    `TypeError: Ridge.__init__() got an unexpected keyword argument 'normalize'`.
- Совместимость без ошибки (20.10/7, тихое изменение): в `preprocess_regex` четыре вызова `str.replace(<regex>, <repl>)`
  дополнены `regex=True`. В pandas 2.0 умолчание `regex` сменилось с True на False (в установленном pandas 3.0.6
  сигнатура `StringMethods.replace(..., regex: bool = False)`); без правки правила карат и единиц — замена литеральной
  строки, которой в тексте нет. Замер на обучающей и отложенной частях вместе (100 000 строк): при умолчании меняется 0
  названий и 0 описаний, с `regex=True` — 751 название и 5156 описаний. То же в адаптере.
- `is_categorical_dtype` оставлен (в pandas 3.0.6 только предупреждение `Pandas4Warning`).
- Потоки: бустеров нет, `FeatureUnion(n_jobs=1)`; автор сам задаёт `MKL_NUM_THREADS`/`OMP_NUM_THREADS` = 4 — оставлено.
  user/real пробного прогона 3,89/5,19 с.
- Шумовой запуск: у `Ridge` задан `random_state=1` (у автора не задан), больше ничего. Решатель `auto` на разреженной
  матрице со свободным членом — `sparse_cg`, случайного выбора в нём нет: seed не действует (05.11 m).
