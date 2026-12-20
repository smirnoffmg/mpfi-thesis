# Правки скрипта rajighawi/simple-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`).
- Вывод: `submission.csv` → `/work/out/submission.csv` (ID, TARGET — вероятность класса 1, как у автора).
- Совместимость: `from sklearn import cross_validation` → `from sklearn import model_selection as cross_validation`
  (модуля `sklearn.cross_validation` в scikit-learn 1.9.1 нет, первый пробный запуск упал на `ImportError`);
  `cross_val_score` с теми же аргументами. Перекрёстная проверка автора (строки 15–16) оставлена: она только
  печатает AUC и обучает копии, модель `clf` не трогает.
- Потоки: у `RandomForestClassifier` добавлен `n_jobs=4` (общий Mac); на деревья не влияет.
- Шумовой запуск (`patches-noise.json`): `random_state=1` → 2; остальное как в `patches.json`.
