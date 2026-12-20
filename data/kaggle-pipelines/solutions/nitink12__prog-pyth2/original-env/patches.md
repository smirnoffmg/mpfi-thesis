# Правки скрипта nitink12/prog-pyth2 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; каждый файл полный.

- Ввод и вывод: `TRAIN_FILE`, `TEST_FILE` (`../input/train.csv`, `test.csv`) → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения); посылка `xgb_test.csv` → `/work/out/xgb_test.csv`.
- Совместимость (ошибки прогона оригинала): `from sklearn.cross_validation import KFold` → `sklearn.model_selection`
  (`ModuleNotFoundError`); `KFold(ntrain, n_folds=NFOLDS, shuffle=True, random_state=SEED)` →
  `list(KFold(n_splits=NFOLDS, shuffle=True, random_state=SEED).split(np.zeros(ntrain)))` — список пар индексов, как
  у старого итерируемого KFold; `np.log(train[TARGET]).ravel()` → `.to_numpy().ravel()` (`Series.ravel` удалён в pandas 3,
  `AttributeError`). `reg:linear` в xgboost 3.4.1 работает с предупреждением (синоним `reg:squarederror`), не правится.
- Потоки: в `xgb_params` добавлен `'nthread': 4` (у автора не задан); адаптер — `nthread=CES_N_JOBS`, прогоны с
  `CES_N_JOBS=4`.
- Ничего не пропущено: печать формы, параметров и CV оставлены.
- Seed: seed фолдов (`SEED = 1`) автор задал сам, он остаётся 1 в обоих прогонах. Шумовой прогон:
  `XgbWrapper(seed=SEED, ...)` → `XgbWrapper(seed=2, ...)` (seed xgboost 1 → 2). Печать `xgb_params` до создания
  обёртки по-прежнему показывает `'seed': 1`: обёртка заменяет его после печати.
