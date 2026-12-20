# Правки скрипта heaviside9/sklearn-linear-regression-benchmark для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1).
`patches.json` — запуск с seed автора (`np.random.seed(11)`, строка 15), `patches-noise.json` — тот же файл
с `np.random.seed(12)`; остальные правки в обоих одинаковы.

- Ввод: `../input/train.csv`, `../input/test.csv` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`, `index_col='Id'` как у автора); вывод —
  `/work/out/submission_file.csv`.
- Снят блок после посылки (строки 154–174): гистограмма через matplotlib и кросс-валидация конвейера без
  калибровки, которая только печатается и в посылку не входит.
- Совместимость (каждая — по ошибке запуска оригинала):
  - `from sklearn.cross_validation import cross_val_score` → `sklearn.model_selection`
    (`ModuleNotFoundError: No module named 'sklearn.cross_validation'`);
  - в `Calibrator` добавлен `__sklearn_is_fitted__`, возвращающий `hasattr(self, 'params')`: scikit-learn 1.9
    проверяет последний шаг конвейера на обученные атрибуты с `_` на конце, атрибута `params` он не видит, и
    `p.predict` падал с `NotFittedError` (на любых данных; в кросс-валидации это давало `nan`). Та же правка
    в адаптере.
- Потоки: `n_jobs=-1` → `n_jobs=4` в кросс-валидации (строка 134), чтобы не занимать все ядра.
- Шум: seed автора 11 → 12. Посылки двух запусков совпадают побайтно: PCA(256) на матрице 47 504 × 895
  scikit-learn 1.9 считает решателем `covariance_eigh` (не меньше 10 строк на признак, признаков ≤ 1000),
  без случайности; в остальном конвейере случайных шагов нет.
