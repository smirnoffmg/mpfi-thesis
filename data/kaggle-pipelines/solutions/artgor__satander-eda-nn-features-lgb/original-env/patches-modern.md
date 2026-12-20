# Правки ноутбука artgor/satander-eda-nn-features-lgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части (иначе посылка выравнивается по 49 342 строкам теста Kaggle).
- Вывод: посылка `lgb.csv` → `/work/out/`.
- Пропущены ячейки 4–5, 7–8, 11–14, 16–17, 19 (размеры, head, гистограммы, печать числа уникальных значений и нулей),
  28 (печать кросс-валидации Ridge), 30–38 (пробные LightGBM на 20 % строк: печатают RMSLE и ни во что не идут —
  `params` и `X_train` ячейка 45 и цикл ячейки 49 задают заново) и 48 (выражение `1`). Ячейка 45 оставлена: её
  `params` использует цикл ячейки 49.
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn и `plt.style.use` (только графики; в
  окружении их нет); `NearestNeighbors(5, ...)` → `NearestNeighbors(n_neighbors=5, ...)` (в scikit-learn 1.x
  аргументы только именованные); `verbose_eval`, `early_stopping_rounds` у `lgb.train` → callbacks LightGBM 4.
- Шумовой запуск (`patches-noise.json`): в `params` ячейки 45 дописаны seed LightGBM по умолчанию плюс 1
  (`data_random_seed` 2, `feature_fraction_seed` 3, `bagging_seed` 4, `drop_seed` 5, `objective_seed` 6,
  `extra_seed` 7). Это тот же сдвиг, что делает адаптер при seed модели 1.
