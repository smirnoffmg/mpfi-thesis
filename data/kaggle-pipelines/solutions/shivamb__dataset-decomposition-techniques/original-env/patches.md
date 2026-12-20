# Правки ноутбука shivamb/dataset-decomposition-techniques для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
из рабочей папки с частями `tools/parts.py`.

- Ввод: `path = "../input/"` → `"./"`; `train.csv`, `test.csv` → `train_part.csv`, `test_part.csv`
  (общее разбиение 20.10/2).
- Вывод: посылка в `out/submission.csv`.
- Пропущены ячейки разведки и графиков: 7, 9, 11, 12, 14 (статистики колонок и их графики), 16 (собственные
  векторы ковариации, только график), 20 (функции графиков), 31 (NMF, только график), 37 (t-SNE, только график);
  вызовы `plot_3_components`/`plot_2_components` в ячейках 22–35 сняты. Ни одна из них не меняет ни признаков,
  ни модели. Модели `model1` и `model2` (ячейки 43, 45) оставлены как есть: их предсказания не используются.
- Совместимость: сняты импорты plotly и matplotlib и `init_notebook_mode` (только графики, в окружении их нет);
  `verbose_eval`, `early_stopping_rounds` в `lgb.train` → callbacks LightGBM 4 (ячейки 43, 45, 49).
- Seed (решение 01.11 (a)): у PCA (при этом размере решатель randomized), TruncatedSVD, FastICA,
  GaussianRandomProjection и SparseRandomProjection автора seed нет; добавлен `random_state=0`, в шумовом
  запуске `1` (адаптер даёт им `random_state` = seed модели). FactorAnalysis автора и так берёт умолчание
  `random_state=0`, не тронут. Разбиение для ранней остановки (`random_state=2018`) не тронуто.
- Шумовой запуск (`patches-noise.json`): сверх этого `'seed'` LightGBM 2018 → 2019, лес `random_state` 2018 → 2019 —
  то же, что seed 1 адаптера.
