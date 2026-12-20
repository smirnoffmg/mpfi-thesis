# Правки ноутбука ybabakhin/errored-kaggledays-china-tabular для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `../input/costa-rican-household-poverty-prediction/train.csv`, `test.csv` → обучающая и отложенная части
  по домохозяйствам (20.10/9, `/work/train_part.csv`, `/work/test_part.csv`).
- Вывод: `submission.csv` → `/work/out/submission.csv` (все строки отложенной части; сверка идёт по главам
  домохозяйств, как оценивает соревнование).
- Пропущены ячейки 11, 13 (`train.head()`), 19, 20 (важность признаков и её график), 23–25 (печать посылки и
  частот классов): на модель не влияют.
- Совместимость: сняты импорты matplotlib и seaborn (только график ячейки 20; seaborn в окружении нет);
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора (иначе проверка
  `dtype == "object"` ячейки 18 не находит текстовые колонки и они не кодируются); `verbose=100,
  early_stopping_rounds=200` в `fit` → `callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)]` (LightGBM 4).
- Потоки: в `params` добавлено `"n_jobs": 4` (общая машина) — в обоих файлах правок.
- Seed: автор не задаёт seed LightGBM, работают его seed по умолчанию (параметр seed не задан: feature_fraction_seed 2,
  bagging_seed 3, data_random_seed 1); запуск автора (`patches.json`) оставляет их. Шумовой запуск
  (`patches-noise.json`): в `params` добавлено `"random_state": 1` — seed LightGBM по умолчанию заменён seed 1.
  Seed фолдов (StratifiedKFold и KFold кодировщика, random_state 1) автор зафиксировал, они не меняются.
