# Правки скрипта alphalep/neural-net-classifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).

- Ввод: `../input/train.csv`, `../input/test.csv` → обучающая и отложенная части общего разбиения
  (`/work/train_part.csv`, `/work/test_part.csv`).
- Вывод: `submission.csv` → `/work/out/submission.csv` (ID, TARGET — вероятность положительного класса).
- Совместимость: правок не понадобилось — скрипт отработал в текущих версиях без ошибок.
- Потоки: у MLPClassifier нет `n_jobs`; оба запуска оригинала и все прогоны адаптера шли с
  `OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4` (общий Mac), скрипт не менялся.
- Шумовой запуск (`patches-noise.json`): те же правки и `random_state = 1235` → `1236`.
