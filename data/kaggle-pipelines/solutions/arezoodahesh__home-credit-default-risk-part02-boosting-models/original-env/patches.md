# Правки ноутбука arezoodahesh/home-credit-default-risk-part02-boosting-models для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — прогон с seed автора (100), `patches-noise.json` — шумовой прогон, полный набор тех же правок плюс seed.

- Ввод и вывод: `application_train.csv` → `/work/train_part.csv`, `application_test.csv` → `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, `tools/parts.py`); посылка → `/work/out/my_submission.csv`.
- Пропущены ячейки, которые не влияют на посылку: 11, 33, 57, 87 (графики), 79–84 и 86 (XGBoost и AdaBoost:
  перекрёстная проверка и обучение для графика ROC, не посылаются; `AdaBoostClassifier(algorithm='SAMME.R')`
  в scikit-learn 1.9 не существует), 80 и 83 (закомментированный подбор). В ячейке 77 снята печать
  `cross_validation` (оценивает копии модели, обученная модель — ячейка 89).
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn, statsmodels, xgboost (только графики
  и неперенесённые модели); `pd.set_option('future.infer_string', False)` — строки читаются как `object`, как
  в pandas автора, иначе `dtypes != object` в ячейках 23 и 52 считает текстовые колонки числовыми;
  `train_new.quantile(...)` → `quantile(..., numeric_only=True)` (pandas 1.x по умолчанию отбрасывал строковые
  колонки, pandas 2+ падает на них).
- Ресурсы: `'n_jobs': -1` → `4` у LGBMClassifier (sklearn-интерфейс LightGBM; столько же потоков у адаптера,
  CES_N_JOBS=4).
- Шумовой запуск: `'random_state':100` → `101`. Посылки двух прогонов совпали побайтно: без бэггинга и выборки
  признаков (subsample и colsample_bytree по умолчанию 1) seed LightGBM ни на что не влияет.
