# Правки скрипта ankitccuser/uboost-gradientboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, hep_ml 0.8.0).

- Ввод и вывод: `../input/training.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения 20.10/2); посылка → `/work/out/UBoost_classifier.csv`
  с `float_format='%.17g'`, чтобы запись в текст не теряла знаков.
- 01.11 (a): перестановка строк обучения (строка 14, `np.random.permutation`) у автора без seed; перед ней
  `np.random.seed(3)` в `patches.json`, `np.random.seed(4)` в `patches-noise.json`. Адаптер берёт
  `np.random.RandomState(seed).permutation` — та же последовательность.
- Шумовой запуск (`patches-noise.json`): кроме seed перестановки, `random_state=3` → `4` у обоих бустеров.
- Совместимость: правок не понадобилось — скрипт прошёл без ошибок на срезе 10 000 строк и на полной части.
- Ограничение потоков не нужно: оба бустера однопоточные, user/real ≈ 1 (смоук 8,76/9,12 с, полный запуск
  49,16/49,89 с).
- Ничего не пропущено: в скрипте нет графиков.
