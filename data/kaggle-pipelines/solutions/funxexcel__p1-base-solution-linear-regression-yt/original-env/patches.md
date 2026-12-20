# Правки ноутбука funxexcel/p1-base-solution-linear-regression-yt для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1).

- Ввод: `/kaggle/input/mercedes-benz-greener-manufacturing/train.csv.zip`, `test.csv.zip` → обучающая и отложенная
  части общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); вывод — `/work/out/Submission_LR_F30.csv`.
- Пропущена ячейка 9 (`train['y'].plot.box()`, только график; в окружении нет matplotlib, прогон падал с ImportError).
- Совместимость, без изменения логики (каждая — после падения прогона):
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора (в pandas 3
  `columns.values` строкового индекса — ArrowStringArray, и `X_train[categorical_features] = ...` падает с
  `unhashable type`); `np.NaN` → `np.nan` (удалено в NumPy 2.0).
- Seed (01.11 a): `mutual_info_regression` у автора без `random_state` (шум непрерывных признаков из свежего
  генератора); в запуске автора — `random_state=42` (seed разбиения автора, ячейка 18), в шумовом —
  `random_state=1` (`patches-noise.json`). Разбиение 80/20 с `random_state = 42` автор зафиксировал сам, оно не меняется.
- Потоки: моделей с многопоточностью нет (LinearRegression, mutual_info_regression без n_jobs); ограничение не нужно.
