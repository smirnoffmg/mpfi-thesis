# Правки скрипта seiya1998/lgbm-with-random-projection-and-aggregate-lb-1-41 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора (42), `patches-noise.json` — шумовой
запуск (43). Пути записаны через `/work/`; `/work/out/` — каталог посылки.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2),
  `/work/train_part.csv`, `/work/test_part.csv`. `../input/sample_submission.csv` → столбец `ID` из
  `/work/test_part.csv` (у отложенной части своей посылки-образца нет; строки в том же порядке).
- Вывод: `sub.to_csv` → `/work/out/rp100_fe_lgbCV1.33.csv`, `float_format='%.17g'` (числа без потерь в тексте).
- Seed (01.11 a): `SparseRandomProjection` у автора без seed (строка 102) — `random_state = 42` в
  `patches.json`, `43` в `patches-noise.json`. Шумовой запуск меняет также `seed` и `bagging_seed` LightGBM
  42 → 43 (seed, набранные автором, заменяются seed прогона). Разбиение `train_test_split(..., random_state = 42)`
  (строка 123) — seed автора на разбиении, остаётся 42 в обоих файлах.
- Потоки: в `params` добавлен `"num_threads": 4` (разрешённая правка; иначе LightGBM занимает все ядра).
  Других пулов в скрипте нет: user/real полного прогона 188,58 / 182,85 с.
- Совместимость (20.10/7), после ошибки: `early_stopping_rounds=100, verbose_eval=50, evals_result=evals_result`
  → `callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50), lgb.record_evaluation(evals_result)]`.
  Ошибка первого пробного прогона: `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'`
  (LightGBM 4 убрал эти аргументы `lgb.train`).
- Ничего не пропущено: у скрипта нет ячеек графиков.
