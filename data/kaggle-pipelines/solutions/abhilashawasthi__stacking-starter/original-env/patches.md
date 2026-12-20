# Правки скрипта abhilashawasthi/stacking-starter для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `DATA_DIR = "../input"` → рабочая папка сверки (путь в `patches.json` — папка, куда `tools/parts.py`
  записал части; при повторе подставить свою), `train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` —
  обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: `sample_submission.csv` в частях нет; посылка собирается из `id` отложенной части с колонкой `loss`
  (`pd.read_csv(TEST_FILE, usecols=[ID]).assign(loss=0.0)`), дальше скрипт сам пишет в неё предсказания
  (`iloc[:, 1]`) и сохраняет `xgstacker_starter.sub.csv` в текущую папку (запуск из `seed_a/`, `seed_b/`).
- Совместимость, без изменения логики: `sklearn.cross_validation.KFold(ntrain, n_folds=NFOLDS, shuffle=True,
  random_state=SEED)` → `sklearn.model_selection.KFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)` и
  `enumerate(kf)` → `enumerate(kf.split(x_train))` (те же фолды: перестановка `arange(n)` генератором с тем же
  seed, первые `n % k` фолдов на строку длиннее); `train[TARGET].ravel()` → `train[TARGET].to_numpy().ravel()`
  (в pandas 3 у Series нет `ravel`). `'reg:linear'` и `'silent'` оставлены: xgboost 3.4.1 принимает первое как
  устаревшее имя `reg:squarederror`, второе игнорирует с предупреждением.
- Потоки: оригинал и адаптер запускаются в четыре потока (`OMP_NUM_THREADS=4` и `CES_N_JOBS=4`); `n_jobs: 16`
  лесов автора не меняется (на результат лесов число потоков не влияет).
- Шумовой запуск: `SEED = 17` → `SEED = 18` (фолды стекинга, лес, extra trees, xgboost первого уровня и фолды
  `xgb.cv`); seed 0 бустера второго уровня — константа автора, не меняется ни в оригинале, ни в адаптере.
