# Правки скрипта qwang88/testtest2 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, xgboost 3.4.1), 4 потока
(`OMP_NUM_THREADS=4`, адаптер — `CES_N_JOBS=4`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`train_part.csv`,
  `test_part.csv` в рабочем каталоге).
- Вывод: `out/xgb_offset_submission.csv`; к посылке автора (колонка `Response`, обрезанный выход регрессии)
  добавлена колонка `Class` = `np.clip(np.round(test_preds), 1, 8)` — правило самого скрипта для оценки выхода
  регрессии (`eval_wrapper`, строки 7–12: округление и обрезка по диапазону классов 1..8). Каппе нужны классы,
  автор посылает непрерывные значения; сверка идёт по `Class`.
- Совместимость, без изменения логики:
  - снят `from ml_metrics import quadratic_weighted_kappa`: ml_metrics 0.1.4 не ставится на Python 3.12
    (`use_2to3` в setup), а функция нужна только `eval_wrapper`, который в скрипте не вызывается;
  - `train.append(test)` → `pd.concat([train, test])` (в pandas 2 `append` удалён);
  - `xgb.train(..., learning_rates=eta_list)` → без `learning_rates`: в xgboost 3 параметра нет, а xgboost
    автора его не применял. Последний запуск ядра — 29.01.2016 (`kaggle kernels list`); в теге 0.47
    (14.01.2016) `train()` без ранней остановки (ветка `if not early_stopping_rounds:`, строки 119–152
    `python-package/xgboost/training.py`) только вызывает `bst.update`, `learning_rates` читается лишь в ветке
    ранней остановки (строки 189–197); до коммита 4a16b729fc (28.02.2016) `train()` не менялся (15.02 — только
    `cv`). Все 700 раундов шли с eta 0,05, как и здесь;
  - `predict(..., ntree_limit=model.best_iteration)` → `iteration_range=(0, model.num_boosted_rounds() - 1)`:
    в xgboost 3 нет `ntree_limit`; в 0.47 без ранней остановки `best_iteration = nboost - 1` (строка 150),
    то есть автор предсказывал 699 деревьями из 700;
  - `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает `reg:linear` как псевдоним
    `reg:squarederror`, `silent` пропускает с предупреждением.
- Шумовой запуск (`patches-noise.json`): те же правки и `params["seed"] = 1` (у автора seed xgboost не задан,
  по умолчанию 0).
