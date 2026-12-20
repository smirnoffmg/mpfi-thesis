# Правки ноутбука jurk06/box-office-prediction-using-linear-regression для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/tmdb-box-office-prediction/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2).
- Вывод: `submission.csv` → `/work/out/submission.csv`.
- Пропущены ячейка 9 (тепловая карта корреляций, только график) и ячейки 23–29 (вторая посылка `submission1.csv`:
  LogisticRegression на выручке как метках класса); переносится линейная регрессия, названная в заголовке ноутбука
  (21.10/1).
- Совместимость: снят импорт matplotlib и seaborn (только графики; в окружении их нет, запуск падал
  `ModuleNotFoundError`); `train.mean()` и `test.mean()` в ячейках 5 и 8 → `mean(numeric_only=True)` (pandas 3 падает
  `TypeError: Cannot perform reduction 'mean' with string dtype`; старый pandas сам отбрасывал строковые колонки).
- Seed (01.11 a): `train_test_split(X, y, test_size=0.35)` в ячейке 12 у автора без seed; запуск автора —
  `random_state=0` (`patches.json`), шумовой запуск — `random_state=1` (`patches-noise.json`). Других случайных
  шагов нет: LinearRegression детерминирована.
