# Правки ноутбука sarthakbatra/box-office-revenue-random-forest-tutorial для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0, tqdm 4.70.1). `patches.json` — запуск с seed автора (42), `patches-noise.json` — шумовой
запуск (43); оба полные, пути через заглушку `/work/`.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `id` из `test_part.csv` (у отложенной части своей посылки-образца нет);
  `os.listdir("../input")` → `/work/`.
- Вывод: последняя посылка (ансамбль, ячейка 126) → `/work/out/submission_ensemble.csv`; посылки линейной
  регрессии (ячейка 37) и леса (ячейка 112) пишутся в `/work/`, вне `out/`, чтобы `compare.py` взял ансамбль.
- Пропущены ячейки, которые только рисуют или показывают и ничего не дают посылке: 25 (графики EDA),
  86 (экспорт дерева в graphviz и показ картинки), 95 (печать предсказаний деревьев для одной строки),
  99 и 121 (графики), 128 (`FileLinks`). Учебные леса ячеек 81–108 и цикл ячейки 98 оставлены.
  Сняты импорты matplotlib, mpl_toolkits и seaborn (только графики).
- Потоки: `n_jobs = -1` у всех `RandomForestRegressor` → 4; XGBRegressor получил `n_jobs = 4`, LightGBM —
  `'num_threads': 4` (три агента делят 12 ядер).
- Seed: у XGBRegressor (по умолчанию seed 0) добавлен `random_state = 42`, в параметры LightGBM (по умолчанию
  feature_fraction_seed 2, bagging_seed 3, data_random_seed 1) — `'seed': 42`: seed библиотеки по умолчанию
  заменён seed запуска, как в адаптере. Шумовой запуск: 43 у леса ячейки 110, у XGBoost и LightGBM.
  `random_state=42` разбиения (ячейка 77) не меняется ни в одном запуске.
- Совместимость:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2019 года
    (pandas 3 не даёт записать число 0 в строковую колонку `homepage`, ячейка 53: TypeError).
  - После ячейки 53 `homepage` приводится к `int`: с pandas 1.3 присваивание через `loc` всем строкам
    записывает значения на место и оставляет тип `object` (whatsnew 1.3.0, «Try operating inplace when setting
    values with loc and iloc»: в старом поведении колонка заменялась и тип становился int64); LightGBM 4
    отказывается от колонки `object` (ValueError). Что старый pandas делал именно с булевой маской на все
    строки — по этой заметке, не проверено запуском.
  - `df[col].dt.week` → `df[col].dt.isocalendar().week` (удалено в pandas 2: AttributeError).
  - `from tqdm import tqdm_notebook` → `tqdm as tqdm_notebook` (вне Jupyter нет ipywidgets: ImportError;
    полоса только показывает ход цикла).
  - XGBoost: `eval_metric='rmse'` и `early_stopping_rounds=500` перенесены из `fit` в конструктор
    (xgboost 2+: TypeError).
  - LightGBM: `early_stopping_rounds=500, verbose_eval=1000` → `callbacks=[lgb.early_stopping(500),
    lgb.log_evaluation(1000)]` (LightGBM 4: TypeError).
