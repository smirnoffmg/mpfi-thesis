# Правки ноутбука kyuhwanjung2/shelteranimal-2022-abl для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные, пути — заглушка `/work/`.

- Ввод: `/kaggle/input/shelter-animal-outcomes/{train,test,sample_submission}.csv.gz` → `/work/train.csv`, `test.csv`,
  `sample_submission.csv`. Их собирает `build_inputs.py WORKDIR <Kaggle train.csv.gz>` из вывода `tools/parts.py`:
  в обучающую часть возвращается колонка только обучающей таблицы `OutcomeSubtype` (по `AnimalID` из train.csv.gz
  Kaggle; ячейка 20 удаляет её и без неё падает с KeyError, модель её не видит), в отложенной части `AnimalID`
  назван `ID`, как в тесте Kaggle (ячейка 20 удаляет и его), `sample_submission.csv` — ID отложенных строк по порядку
  и пять колонок классов. Текст копируется как есть.
- Вывод: `base.csv` → `/work/out/base.csv`.
- Пропущены ячейки 12 (печать строки 38183 матрицы TF-IDF: в наших данных 26 729 строк, ячейка падает с IndexError;
  только печать) и 13 (показ плотной матрицы TF-IDF, только показ).
- Совместимость, без изменения логики, каждая — после ошибки в прогоне:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2022 года: иначе
    ячейка 21 (`dtypes == object`) не находит текстовых колонок и LightGBM падает
    («pandas dtypes must be int, float or bool … AnimalType: str …»);
  - ячейка 29: колонки классов посылки приводятся к float перед `sub.iloc[:,1:] = result` — pandas 3 не пишет
    дробные вероятности в целочисленные колонки (TypeError «Invalid value … for dtype 'int64'»); с файлом Kaggle
    (колонки 1/0) то же самое; затрагивает только вывод.
- Потоки: `n_jobs = 4` у `LGBMClassifier` (три агента делят 12 ядер); в адаптере `n_jobs` = `CES_N_JOBS` (4).
- Seed (01.11 a): `TruncatedSVD` в ячейке 14 без seed (рандомизированный решатель) — запуск автора
  `random_state = 0`, шумовой `random_state = 1`. LightGBM засеян по умолчанию; в запуске автора не тронут, в шумовом
  `random_state = 1`. Без бэггинга и выборки признаков seed LightGBM на модель не влияет: шумовой запуск оригинала
  дал ту же метрику, что адаптер с seed 1 (1,30666).
