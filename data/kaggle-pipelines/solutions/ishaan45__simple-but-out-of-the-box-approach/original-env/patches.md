# Правки ноутбука ishaan45/simple-but-out-of-the-box-approach для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1); файлы отличаются только этим seed.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная части
  общего разбиения, 20.10/2); `os.listdir("../input")` → `/work/`. `sample_submission.csv` (ячейка 38 берёт из него только
  колонку `ID`) заменён таблицей из `ID` отложенной части в её порядке: файла с такими ID у Kaggle нет.
- Вывод: посылка в `/work/out/sub_las.csv`.
- Пропущены ячейки только показа и графиков, в посылку ничего не передающие: 4, 5 (`head`), 9 (круговая диаграмма plotly),
  10, 12 (`info`), 14 (`describe`), 17, 18 (`missing_data(...).head()`), 21 (`distplot`). Сняты импорты plotly,
  `init_notebook_mode`, matplotlib и seaborn — нужны только этим ячейкам.
- Seed (01.11 a): `mutual_info_regression` у автора без `random_state` (в ячейке 32 передана как функция в `SelectKBest`);
  она добавляет к признакам и цели малый шум перед оценкой по ближайшим соседям, отбор 200 колонок от него зависит.
  В ячейку 32 подставлено `partial(mutual_info_regression, random_state=0)` (шумовой запуск — `random_state=1`); в
  адаптере — seed модели. Lasso детерминирован (`selection='cyclic'`), потоков ни у одной модели нет — ограничивать нечего.
- Правок совместимости не понадобилось: оригинал прошёл без ошибок; `inplace=True` и обхода множеств в коде нет.
