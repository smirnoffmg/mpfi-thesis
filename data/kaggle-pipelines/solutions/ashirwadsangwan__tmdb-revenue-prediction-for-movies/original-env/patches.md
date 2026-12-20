# Правки ноутбука ashirwadsangwan/tmdb-revenue-prediction-for-movies для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой (1); оба полные, пути через `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`tools/parts.py`);
  `../input/sample_submission.csv` (три чтения, ячейки 14–16) → `/work/sample_submission.csv`, его строит
  `make_sample_submission.py WORKDIR` из колонки `id` файла `test_part.csv` (порядок строк отложенной части;
  значение `revenue` автор перезаписывает). `os.listdir("../input")` → `/work/`.
- Вывод: посылка леса (ячейка 16) → `/work/seed_a/rf_model_sub.csv` (шумовой запуск — `/work/seed_b/`);
  посылки линейной модели и k-NN (ячейки 14, 15) → `/work/other/`: их считает и пишет оригинал, но переносится
  последняя посылка (21.10/1), а `compare.py` читает единственный csv папки seed.
- Пропущены ячейки 4–7, 9, 10 (корреляции, графики, scatter matrix, 3D): на модель не влияют; из ячейки 1 сняты
  импорты seaborn и matplotlib (`%matplotlib inline` снимает `to_script.py`).
- Совместимость, каждая — по ошибке прогона оригинала:
  - `fillna(method='ffill')` → `ffill()` (ячейки 8 и 14; pandas 3: `TypeError: NDFrame.fillna() got an unexpected
    keyword argument 'method'`);
  - `train.status = pd.get_dummies(train.status)` → `.iloc[:, 0]` (ячейка 11; pandas 3: `ValueError: Columns must be
    same length as key` — в обучающей части два значения status, Released и Rumored). Допущение, не проверенное
    запуском: старый pandas брал первую колонку (Released), как и в принятом skooch/xgboost. В отложенной части
    только Released, таблица из одной колонки присваивается без ошибки (ячейка 14 не правится);
  - `X_test = test[['runtime','popularity','budget','status']]` → `.to_numpy(dtype=float)` (ячейка 14;
    scikit-learn 1.9: `ValueError: ... Feature names must be in the same order as they were in fit`). Обучение шло
    на порядке runtime, budget, popularity, status; scikit-learn автора (до 1.0 имена признаков не проверялись)
    сопоставлял колонки по позиции, то есть budget и popularity на предсказании меняются местами — матрица без имён
    сохраняет это поведение. Правка общая для трёх моделей.
- Seed (01.11 a): `RandomForestRegressor()` у автора без seed → `random_state=0` (запуск автора) и `random_state=1`
  (шумовой); `n_jobs=4` — ограничение потоков. Разбиение `train_test_split(..., random_state=1)` автор зафиксировал,
  оно не меняется.
- Дрейф (20.10/7), без правки: `RandomForestRegressor()` сейчас строит 100 деревьев; в scikit-learn 2019 года
  по умолчанию было 10 (версия образа Kaggle не записана; не проверено запуском).
