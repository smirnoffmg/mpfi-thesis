# Правки ноутбука waready/trabajoencargado1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). В ноутбуке одна
ячейка кода; номера строк — строки этой ячейки. `patches.json` — запуск автора (seed леса 0, как у автора),
`patches-noise.json` — шумовой запуск, отличается только `random_state=1` у `RandomForestClassifier` (строка 99).

- Ввод: `/kaggle/input/shelter-animal-outcomes/train.csv.gz`, `test.csv.gz` → `/work/train_part.csv`,
  `/work/test_part.csv` (общее разбиение 20.10/2, `tools/parts.py`). Чтение `sample_submission.csv.gz`
  (строка 14) снято: файл нужен только для посылки.
- Вывод: строки 130–131 (присваивание предсказаний закомментировано автором, пишется нетронутый
  `sample_submission`) заменены записью `predictions` (строка 127) в колонку `OutcomeType` и вероятностей
  `clf.predict_proba` по классам в `/work/out/submission.csv` с `float_format='%.17g'`. Вероятности — только
  вывод: метрика соревнования — log loss, лес детерминирован.
- Графики (строки 83–92) и импорты matplotlib и seaborn сняты: ячейка только рисует, в посылку ничего не идёт.
  PCA и t-SNE (строки 77–81), чьи результаты идут только в эти графики, и KMeans (строки 70–71) оставлены.
- SpectralClustering (строки 73–74) снят, и из `drop` в строке 96 убрано имя его колонки. Ошибки нет: снято
  по памяти. Плотная матрица сходства n×n: на срезе 10000 строк обучающей части пиковая память запуска 3,87 ГБ
  (`/usr/bin/time -l`, smoke-прогон с правками ввода, вывода и потоков, ещё без правки fillna), без
  SpectralClustering 0,49 ГБ (16 с против 31 с); при 21383 строках по n² — около 16 ГБ, больше памяти Mac (16 ГБ, рядом другие
  агенты). Колонка `SpectralCluster` отбрасывается до разбиения (строка 96), у кластеризации свой
  `random_state=42`, глобальный генератор она не трогает; на том же срезе посылки с ней и без неё совпали
  побитово (`cmp`). Это REVIEW (см. check.json).
- Ограничение потоков: в начало вставлено `threadpool_limits(4)` (threadpoolctl): KMeans и t-SNE иначе
  занимают все ядра (машину делят три агента). Лес автора без `n_jobs` — один поток, не менялся.
  user/real полного запуска 3,85 и 4,53 (seed 0 и 1) при пределе 4 потоков OpenMP/BLAS: вложенных пулов нет
  (лес однопоточный, joblib не используется), избыток над 4, предположительно (не проверено), — главный поток Python поверх четырёх потоков
  OpenMP, ожидающих в активном цикле (sys 97 и 84 с).
- 20.10/7, молчаливое изменение pandas 3 (Copy-on-Write): `X['SexuponOutcome'].fillna('Unknown', inplace=True)`
  и ещё три такие строки (31, 32, 110, 111) ничего не меняют. Smoke-прогон без правки печатает
  `ChainedAssignmentError: A value is being set on a copy of a DataFrame or Series through chained assignment
  using an inplace method` на каждой из четырёх строк (smoke_run.py:31, :32, :100, :101); документация
  pandas 3.0.6 (Copy-on-Write, «Migrating to Copy-on-Write»: «Updating a column selected from a DataFrame with an
  inplace method will also not work anymore»). На обучающей части без правки `LabelEncoder` пола получает
  шестой класс `nan` (1 строка с пропуском пола; её код и шкалирование всей колонки другие), пропуски возраста
  (14 строк) дают 0 и без правки. Правка: `X[col] = X[col].fillna('Unknown')`, так же в адаптере.
