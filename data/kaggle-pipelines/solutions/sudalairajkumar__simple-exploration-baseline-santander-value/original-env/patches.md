# Правки ноутбука sudalairajkumar/simple-exploration-baseline-santander-value для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему, `/work/out/` — на каталог прогона
(`seed_a`, `seed_b`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: посылка `baseline_lgb.csv` (единственная) → `/work/out/`.
- Пропущены ячейки 3 (`ls ../input`), 7–25 кроме 19 (head, графики цели, пропуски, типы, список констант, корреляции
  и тепловая карта), 28 (ExtraTreesRegressor только для графика важности, ничего не предсказывает) и 36 (график
  важности LightGBM). Оставлены 1, 5, 19, 27, 30, 32, 34.
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn, plotly, `sns.color_palette()` и
  `init_notebook_mode` (только графики; `%matplotlib inline` снимает to_script.py); `early_stopping_rounds`,
  `verbose_eval`, `evals_result` у `lgb.train` → callbacks LightGBM 4 (`early_stopping`, `log_evaluation`,
  `record_evaluation`).
- `"bagging_frequency"` не имя параметра LightGBM (`bagging_freq`): LightGBM 4.7 пишет `Unknown parameter` и строит
  модель с `bagging_freq: 0` — бэггинга нет, `bagging_fraction` и `bagging_seed` не действуют. Оставлено как у автора.
- Шумовой запуск (`patches-noise.json`): `KFold(..., random_state=2017)` → 2018, `"bagging_seed" : 2018` → 2019 и
  добавлен `"seed" : 1` (мастер-seed LightGBM; у автора не задан, `feature_fraction_seed` по умолчанию 2). Это тот же
  запуск, что адаптер при seed модели 1; seed 0 адаптера — запуск автора.
- Оригинал запускался с `OMP_NUM_THREADS=4` (Mac делят другие процессы), адаптер — в один поток.
