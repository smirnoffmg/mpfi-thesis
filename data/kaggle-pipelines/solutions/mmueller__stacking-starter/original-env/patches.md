# Правки скрипта mmueller/stacking-starter для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1),
`OMP_NUM_THREADS=4 LOKY_MAX_CPU_COUNT=4` (адаптер — `CES_N_JOBS=4`); код от этого не меняется.

- Ввод: `DATA_DIR = "../input"` → `/work/`, `train.csv`, `test.csv` → обучающая и отложенная части (`train_part.csv`,
  `test_part.csv`). `sample_submission.csv` для отложенной части строит `make_inputs.py` (id в порядке
  `test_part.csv`, loss 0.0 — дробное, чтобы pandas 3 принял в колонку дробные предсказания).
- Вывод: посылка в `/work/out/xgstacker_starter_v2.sub.csv`.
- Совместимость, без изменения логики: `sklearn.cross_validation.KFold(ntrain, n_folds=...)` →
  `list(model_selection.KFold(n_splits=...).split(np.arange(ntrain)))` (та же перестановка индексов тем же
  `random_state`; список — потому что `kf` обходится трижды, как старый объект); `train[TARGET].ravel()` →
  `.to_numpy().ravel()` (в pandas 3 у Series нет `ravel`); `xgb.cv(..., feval=...)` → `custom_metric=...` (xgboost 3
  убрал `feval`; функция получает те же предсказания и DMatrix). `silent` xgboost 3.4.1 игнорирует, `reg:linear` —
  устаревший синоним `reg:squarederror`.
- Шумовой прогон (`patches-noise.json`, полный набор правок): `SEED = 0` → `SEED = 1` и `'seed': 0` → `'seed': 1` в
  параметрах второго уровня (там seed записан числом).

Порядок: `tools/parts.py` → `make_inputs.py WORKDIR` → `tools/to_script.py` с `patches.json` и с `patches-noise.json`
→ замена `/work/` на рабочий каталог → два прогона, посылки в `seed_a/` и `seed_b/`.
