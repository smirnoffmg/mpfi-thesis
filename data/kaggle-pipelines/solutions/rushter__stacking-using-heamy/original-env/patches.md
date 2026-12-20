# Правки скрипта rushter/stacking-using-heamy для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, heamy 0.0.7 —
последняя версия на PyPI, ставится в окружение адаптера только ради оригинала).

- Ввод и вывод: `DATA_DIR = "../input"` → `".."`, `train.csv`, `test.csv` → обучающая и отложенная части
  (`tools/parts.py`); скрипт запускается из папки прогона (`seed_a/`, `seed_b/`), посылка `xgstacker_starter.sub.csv`
  пишется туда же. `sample_submission.csv` — `id` отложенной части и `loss` 0: скрипт берёт из неё только колонку id и
  порядок строк.
- Совместимость: `inspect.getargspec` удалён в Python 3.11, heamy импортирует его в `heamy.estimator` и читает только
  `.args` — перед импортом heamy подставлен `inspect.getfullargspec`; `Series.ravel()` удалён в pandas 3 →
  `.to_numpy().ravel()`. `reg:linear`, `silent` и неизвестный ключ `num_estimators` xgboost 3.4.1 принимает (два
  последних с предупреждением «not used»), как и старый.
- Seed (решение пользователя 01.11 (a)): у автора ExtraTrees обоих слоёв и случайный лес без seed — в прогоне автора
  им задан `random_state` 0, как у адаптера при seed модели 0; seed xgboost (1111, 3333) и фолдов (111) авторские.
- Шумовой запуск (`patches-noise.json`): всё на единицу больше — леса 1, xgboost 1112 и 3334, фолды 112 (это seed
  модели 1 адаптера).
- Потоки: оригинал и адаптер запускаются с `OMP_NUM_THREADS=2` (адаптер ещё с `CES_N_JOBS=2`); у автора леса
  `n_jobs=-1`, код не меняется — от числа потоков их результат не зависит.
