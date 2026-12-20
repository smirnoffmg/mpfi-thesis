# Правки ноутбука samratp/lightgbm-xgboost-catboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1, CatBoost 1.2.10). `/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему,
`/work/out/` — на каталог прогона (`seed_a`, `seed_b`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части (иначе посылка выравнивается по 49 342 строкам теста Kaggle
  и строки сверх отложенной части получают NaN).
- Вывод: посылка `sub_lgb_xgb_cat.csv` (единственная) → `/work/out/`.
- Пропущены ячейки 5, 7 (head), 9, 11 (info), 14, 15 (печать пропусков) и 31 (печать важности признаков).
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2018 года (иначе в ячейке 19 `groupby(frame.dtypes)` не может упорядочить типы `str` колонки `ID` и
  числовые: `TypeError: '<' not supported between ... Float64DType and StringDtype`); сняты импорты matplotlib, seaborn (только графики) и `IPython.display`
  (в окружении нет, `display` нигде не вызывается); `early_stopping_rounds`, `verbose_eval`, `evals_result` у
  `lgb.train` → callbacks LightGBM 4; `watchlist` передан в `xgb.train` по имени `evals` (в xgboost 2+ аргументы
  после `num_boost_round` только именованные); `ntree_limit=best_ntree_limit` →
  `iteration_range=(0, best_iteration + 1)` (параметр удалён в xgboost 2). `reg:linear` и `silent` оставлены:
  xgboost 3.4.1 принимает первое как старое имя `reg:squarederror`, второе игнорирует с предупреждением.
  `bagging_frequency` оставлен: LightGBM такого параметра не знает и пропускает его с предупреждением — как и
  LightGBM автора.
- Шумовой запуск (`patches-noise.json`): `seed` и `bagging_seed` LightGBM 42 → 43, `random_state` XGBoost 42 → 43,
  `random_seed` CatBoost 42 → 43; разбиение для ранней остановки (`random_state = 42`) не меняется. Это тот же сдвиг,
  что делает адаптер при seed модели 1.
