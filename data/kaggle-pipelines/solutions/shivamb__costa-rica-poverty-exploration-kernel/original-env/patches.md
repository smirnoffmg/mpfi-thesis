# Правки ноутбука shivamb/costa-rica-poverty-exploration-kernel для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `../input/train.csv`, `test.csv` (ячейка 46) → обучающая и отложенная части по домохозяйствам
  (20.10/9), `/work/train_part.csv` и `/work/test_part.csv`; посылка `submission.csv` (ячейка 54) → `/work/out/`.
- Пропущены ячейки 3–44 (часть A: разведка и графики; они дописывают колонки в `train`, который ячейка 46 читает
  заново); оставлены 1, 46, 48, 50, 52, 54.
- Совместимость, без изменения логики: сняты импорты plotly (`plotly.plotly` в plotly 4+ нет), seaborn,
  matplotlib и `init_notebook_mode` (только графики); `early_stopping_rounds=2000, verbose_eval=100` в
  `lgb.train` → callbacks `lgb.early_stopping(2000)`, `lgb.log_evaluation(100)` (LightGBM 4 убрал эти аргументы);
  `'num_threads': -1` → `4`, как у адаптера при `CES_N_JOBS=4` (число потоков логику не меняет, а порядок
  суммирования гистограмм от него может зависеть).
- LightGBM 4 не берёт обучающую выборку в раннюю остановку, `best_iteration` — лучший раунд на валидации; ранняя
  остановка за 100 раундов не срабатывает, лучший раунд в обоих запусках 100 (лог прогона). Что брал LightGBM
  2018 года — не проверено запуском.
- Seed: автор seed не задаёт, LightGBM берёт свои по умолчанию (`bagging_seed` 3, `feature_fraction_seed` 2);
  разбиение на валидацию — `random_state=1` автора, не меняется. Запуск автора — `patches.json`. Шумовой запуск —
  `patches-noise.json`: в `params` добавлены `'bagging_seed': 4, 'feature_fraction_seed': 3` (это seed 1 адаптера).
