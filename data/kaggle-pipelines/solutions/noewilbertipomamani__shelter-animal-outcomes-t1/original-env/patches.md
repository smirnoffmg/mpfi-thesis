# Правки ноутбука noewilbertipomamani/shelter-animal-outcomes-t1 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Ноутбук — одна ячейка
(ячейка 0); номера строк — строки её исходника в `original/`.

Файлы: `patches.json` — запуск с seed автора (посылка в `/work/seed_a/`), `patches-noise.json` — шумовой запуск
(`/work/seed_b/`). Оба полные; различаются только каталогами вывода и seed бустинга.

- Ввод: `train.csv.gz`, `test.csv.gz` → `/work/train_part.csv`, `/work/test_part.csv` (общее разбиение 20.10/2);
  `sample_submission.csv.gz` → `/work/sample_submission.csv`. Его строит `build_sample_submission.py WORKDIR`
  по `test_part.csv` в формате файла Kaggle: `ID` с 1 и пять исходов целыми числами, Adoption 1, остальные 0.
- Вывод: `mysubmission.csv` (лес) → `/work/rf_seed_a_mysubmission.csv` (`rf_seed_b_…` в шумовом), `mysubmission_gbc.csv`
  (последняя посылка, переносится по 21.10/1) → `/work/seed_a/mysubmission_gbc.csv` (`seed_b`), каталог создаётся
  `os.makedirs`; обе записи с `float_format='%.17g'`.
- Пропущено только рисование: строки 93–97 и 103 (`plt.figure`, `plt.subplot`, `plt.scatter`, `plt.title`,
  `plt.show`) и импорты matplotlib и seaborn (строки 10–11), которые нужны только им. KMeans, PCA, лес, его посылка
  и печать точностей выполняются как у автора.
- Ограничение потоков на общей машине: на месте снятых импортов `threadpool_limits(4)` (threadpoolctl) — для KMeans;
  бустинг и лес у автора однопоточные (`n_jobs` не задан). Ответа не меняет: KMeans в посылку не попадает.
- Совместимость (20.10/7), каждая после ошибки прогона:
  - `pd.set_option('future.infer_string', False)` после `import pandas as pd` — строки как `object`, как их читал
    pandas автора. Ошибка первого пробного прогона (smoke, 10 000 строк), строка 56 (`transformX`):
    `df.loc[:, 'AnimalType'] = le_animaltype.fit_transform(df['AnimalType'])` →
    `TypeError: Invalid value '[0 1 0 ... 1 0 1]' for dtype 'str'` (pandas 3 не кладёт целые в строковую колонку).
    С правкой колонка `object` хранит коды, как в pandas 2; значения признаков те же, что у адаптера (наибольшая разница
    вероятностей адаптера и оригинала при seed 42 — 0, см. check.json).
  - перед `df_submission.iloc[:, 1:] = y_test_predic_proba` колонки исходов `df_submission` приводятся к `float`.
    Ошибка второго пробного прогона, строка 130: `TypeError: Invalid value '[0.25940476 0.678 ...]' for
    dtype 'int64'` (pandas 3 не кладёт дроби в целые колонки; pandas 2 автора повышал тип с предупреждением —
    не проверено запуском).
- Seed: `random_state=42` бустинга — seed запуска (в шумовом 43). Разбиение `train_test_split(..., random_state=42)`
  (строка 71) — фиксированный seed автора, в обоих запусках 42. `random_state=0` леса и `random_state=42` KMeans не
  меняются: их результат в переносимую посылку не попадает.
