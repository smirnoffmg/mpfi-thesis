# Правки скрипта hmicha01/itsme для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2); посылка в `/work/out/submission.csv`.
- Совместимость, по ошибкам запуска: сняты импорты `matplotlib.pyplot` (ошибка импорта) и `pylab` (модуль того же matplotlib) (`import scipy, pylab` →
  `import scipy`; в окружении нет matplotlib, графиков скрипт не строит); `sklearn.preprocessing.Imputer` (удалён в
  scikit-learn 0.22) → `sklearn.impute.SimpleImputer`; `missing_values='NaN'` → `np.nan` (строку `'NaN'` новый
  класс за пропуск не считает, старый `Imputer` понимал её как NaN), параметр `axis=0` снят (у SimpleImputer его
  нет, он всегда считает по колонкам, как `axis=0`). Порядок `imp.fit(train)`, `imp.fit(test)` не тронут: оба
  набора заполняются средними отложенной части, как у автора.
- Seed (01.11 a): автор не задаёт seed ни LinearSVC (двойственный решатель перемешивает строки), ни лесу. Запуск
  автора — `random_state=0` у обоих (`patches.json`), шумовой — `random_state=1` у обоих (`patches-noise.json`).
- Потоки: лесу добавлен `n_jobs=4` (разрешённая правка; результат леса от числа потоков не зависит).
