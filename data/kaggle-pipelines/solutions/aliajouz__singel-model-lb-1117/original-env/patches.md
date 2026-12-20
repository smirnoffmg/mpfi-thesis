# Правки скрипта aliajouz/singel-model-lb-1117 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора (1), `patches-noise.json` — шумовой прогон; оба полные.

- Ввод и вывод: `"{0}/train.csv".format(DATA_DIR)`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка `xgb2_test.csv` → `/work/out/xgb2_test.csv`.
- Потоки: в `xgb2_params` добавлен `'nthread': 4` (у автора не задан, xgboost берёт все ядра); адаптер
  запускается с `CES_N_JOBS=4`.
- Совместимость (каждая правка — после ошибки в прогоне оригинала):
  - `sklearn.cross_validation.KFold(ntrain, n_folds, shuffle, random_state)` → `sklearn.model_selection.KFold(n_splits,
    shuffle, random_state)`, обход `enumerate(kf)` → `enumerate(kf.split(x_train))` (модуль `cross_validation` удалён);
  - `np.log(train[TARGET]+shift).ravel()` → `.to_numpy().ravel()` (`Series.ravel` удалён в pandas 3);
  - `xgb.train(..., feval=...)` → `custom_metric=...` (`feval` удалён в xgboost 3); набора для оценки нет, метрика не
    вызывается ни у автора, ни здесь;
  - `cont13 = log(minmax_scale(cont13))` даёт `-inf` в строках с минимумом колонки (на любых данных: минимум после
    min-max всегда 0; у нас 125 из 100 000 строк, 28 в отложенной части), а xgboost 3.4.1 отвергает вход с `inf`
    («Input data contains `inf` or a value too large, while `missing` is not set to `inf`»). Проверка добавлена в
    xgboost PR #6742 (влит 04.03.2021; версия выпуска — 1.4, не проверено). Правка выбрана здесь: `-inf` →
    `np.finfo(np.float32).min`, значение ниже всех остальных, порядок значений колонки сохраняется (следующее по
    величине −2,59). Как xgboost 2016 года обращался с `-inf` при поиске разбиений, не проверено (запустить его под
    Python 3.12 нельзя). Та же правка — в адаптере. Вопрос записан как REVIEW в `check.json`.
- Seed: фолды автора (`random_state=SEED`, 1) в обоих прогонах не меняются; шумовой прогон меняет только seed
  xgboost: `XgbWrapper(seed=SEED, ...)` → `XgbWrapper(seed=2, ...)`.
- Запуск: `to_script.py`, затем одна подстановка `/work/out/` → `<W>/seed_a/` (или `seed_b/`) и `/work/` → `<W>/`.
