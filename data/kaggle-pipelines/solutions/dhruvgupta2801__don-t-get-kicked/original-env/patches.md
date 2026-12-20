# Правки ноутбука dhruvgupta2801/don-t-get-kicked для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).
Два файла правок, каждый полный: `patches.json` — прогон автора, `patches-noise.json` — шумовой прогон.
Пути записаны через заполнитель `/work/`.

- Ввод и вывод: `/kaggle/input/DontGetKicked/training.csv`, `test.csv` → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части, `tools/parts.py`); посылка автора (метки `KNN.predict`,
  ячейка 80) пишется в `/work/out_a/Submission.csv` (`out_b` в шумовом прогоне); рядом в `/work/seed_a/proba.csv`
  (`seed_b`) — вероятности `KNN.predict_proba` той же модели, `float_format='%.17g'`, для сверки по AUC: автор
  посылает метки в соревнование с метрикой по счёту, адаптер возвращает вероятности.
- Ограничение потоков (разрешённая правка): в первой ячейке `import sklearn.neighbors` и
  `threadpool_limits(4)`. Импорт стоит до ограничения, потому что OpenMP scikit-learn загружается только с ним:
  в первом полном прогоне ограничение стояло без импорта, `user/real` = 13.30/3.04 = 4.4, `threadpool_info()`
  показал `openmp 12 …/sklearn/.dylibs/libomp.dylib`; после переноса — `openmp 4`, `user/real` 9.68/3.83.
  На результат не влияет: соседи KNN не зависят от числа потоков (оба прогона и адаптер совпали до бита).
- Совместимость (20.10/7), каждая после ошибки в прогоне только с правками ввода и вывода (`smoke/run0.log`):
  - `pd.set_option('future.infer_string', False)` — строки читаются как `object`, как в pandas автора. Ошибка:
    `TypeError: operation 'truediv' not supported for dtype 'str' with object of type <class 'str'>` в ячейке 53
    (`run0.py`, строка 207, `train_data[i]=train_data[i]/maximum`): при строковом типе pandas 3 ячейка 52 относит
    строковые колонки к `not_categorical`.
  - `df[col].fillna(..., inplace=True)` и `df[col].replace(..., inplace=True)` на колонке (ячейки 17, 22, 24, 29,
    33, 36, 39, 42, 43, 44; 19 строк) → присваивание `df[col] = df[col].fillna(...)`. Без ошибки, но молча: pandas 3
    печатает `ChainedAssignmentError: … Such inplace method never works to update the original DataFrame or
    Series … (due to Copy-on-Write)` (строки 1, 8, 15, 22, … `run0.log`, на каждую из 19 строк), и ячейка 18
    печатает `Number of null values in Color column 1` для теста — пропуск не заполнен. У автора pandas до 3
    заполнял колонку на месте; без правки пропуски в категориальных колонках дают в `get_dummies` нулевую строку
    вместо колонки `*_unk`.
- Пропущенных ячеек нет: ячейки осмотра (`head`, `info`, `value_counts`, `shape`) выполняются как есть.
- Случайность: в решении её нет. `train_test_split(random_state=42)` — seed автора, остаётся (правило Seeds);
  KNN ничего не тянет. Поэтому `patches-noise.json` отличается от `patches.json` только каталогами вывода
  (`seed_b`, `out_b`): менять нечего, шум оригинала — 0 (измерено: вероятности двух прогонов совпали до бита).
