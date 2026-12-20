# Правки скрипта xiaozhouwang/2nd-place-lightgbm-solution для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
`OMP_NUM_THREADS=4`, как адаптер с `CES_N_JOBS=4`.

- Ввод: `path = "../input/"` → рабочий каталог сверки, `train.csv`, `test.csv` → обучающая и отложенная части
  общего разбиения (`tools/parts.py`).
- Вывод: `../model/lgbm3_pred_avg.csv` → `out/lgbm3_pred_avg.csv` (посылка, по ней сверка), `../model/lgbm3_cv_avg.csv`
  → `cv/lgbm3_cv_avg.csv` (внефолдовые прогнозы обучающей части, в сверке не участвуют) — в каталоге запуска.
- Строки не пропущены.
- Совместимость, без изменения логики: скрипт написан на Python 2 — `xrange` → `range`, операторы `print score`,
  `print Gini(...)`, `print "current score:", ...` → вызовы `print(...)`; LightGBM 4: `verbose_eval=100`,
  `early_stopping_rounds=100` → callbacks `log_evaluation(100)`, `early_stopping(100)`.
- Шумовой запуск (`patches-noise.json`): `StratifiedKFold(..., random_state=218)` → 219, `params['seed'] = s` → `s + 1`
  — то же, что адаптер при seed 1.
