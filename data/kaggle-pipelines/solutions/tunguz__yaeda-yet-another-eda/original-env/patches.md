# Правки ноутбука tunguz/yaeda-yet-another-eda для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). `/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему, `/work/out/` — на
каталог прогона (`seed_a`, `seed_b`), `/work/extra/` — на каталог прочих посылок прогона.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части с колонкой `target` (иначе посылка выравнивается по 49 342
  строкам теста Kaggle, а `sample_submission.target = ...` без колонки `target` в pandas записывает атрибут, не
  колонку).
- Вывод: последняя посылка `blended_submission_4.csv` (ячейка 89, переносится по 21.10/1) → `/work/out/`;
  `simple_lgbm_1.csv`, `blended_submission_2.csv`, `blended_submission_3.csv` → `/work/extra/` (compare.py берёт
  из каталога прогона один CSV).
- Пропущены ячейки разведки, статистик и графиков: 3, 6–8, 11–13, 15, 17, 19, 21, 23, 25, 28, 32, 34, 36, 38,
  40–42, 44–46, 48, 49, 51, 52, 54–59, 62 и пустая 87. Ячейки 63–66 (одна LightGBM на всех строках и её посылка)
  оставлены: в ячейке 64 заданы `params`, в 66 читается `sample_submission`, нужные дальше.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn (только графики); `verbose_eval=True`
  у `lgb.train` снят (в LightGBM 4 параметра нет; без валидационных наборов он ничего не печатал); `watchlist`
  передан в `xgb.train` по имени `evals` (в xgboost 2+ аргументы после `num_boost_round` только именованные);
  `ntree_limit=clf.best_ntree_limit` → `iteration_range=(0, clf.best_iteration + 1)` (удалено в xgboost 2).
  `reg:linear` и `silent` оставлены: xgboost 3.4.1 принимает первое как старое имя `reg:squarederror`, второе
  игнорирует с предупреждением. `bagging_fraction` без `bagging_freq` оставлен: мешков нет, как и у автора.
- Seed: случайные шаги автора уже с seed (KFold 1054, XGBoost 42) или берут умолчания LightGBM (data 1,
  feature_fraction 2, bagging 3, drop 4, objective 5, extra 6); правок по 01.11 (a) не нужно.
- Шумовой запуск (`patches-noise.json`): в `params` LightGBM добавлены seed умолчаний + 1 (data 2,
  feature_fraction 3, bagging 4, drop 5, objective 6, extra 7; присваивания `max_depth` в ячейках 69–74 их
  сохраняют), `random_state` KFold 1054 → 1055, `random_state` XGBoost 42 → 43 в ячейках 79 и 88. Это тот же
  запуск, что адаптер при seed модели 1; seed 0 адаптера совпадает с запуском автора.
