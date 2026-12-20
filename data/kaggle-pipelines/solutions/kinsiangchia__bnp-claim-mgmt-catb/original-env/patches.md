# Правки ноутбука kinsiangchia/bnp-claim-mgmt-catb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, CatBoost 1.2.10). `patches.json` — запуск
с seed автора (432013), `patches-noise.json` — шумовой запуск; оба файла полные, `/work/` — рабочая папка сверки.

- Ввод: `train.csv.zip`, `test.csv.zip` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, 20.10/2). Вместо `sample_submission.csv.zip` читается колонка `ID` отложенной части —
  посылка идёт в порядке её строк.
- Вывод: посылка в `/work/out/submission.csv`.
- Пропущена ячейка 43 (важность признаков, только печать).
- Совместимость: `pd.set_option('future.infer_string', False)` — строки и имена колонок как `object`, как их читал
  pandas автора; в pandas 3 `columns.values` (ячейки 15, 33) отдаёт Arrow-массив, который CatBoost не принимает как
  `cat_features`.
- Ресурсы: в параметры CatBoost добавлен `thread_count: 4` (у автора не задан, по умолчанию все ядра) — машину делят
  три агента; адаптер берёт то же число из `CES_N_JOBS`. Логику модели не меняет.
- Шумовой запуск (`patches-noise.json`): `random_seed` 432013 → 1.
