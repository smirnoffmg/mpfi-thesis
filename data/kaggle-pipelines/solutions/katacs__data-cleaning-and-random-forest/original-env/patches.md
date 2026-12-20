# Правки ноутбука katacs/data-cleaning-and-random-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1); правок совместимости
не понадобилось.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части по домохозяйствам (20.10/9),
  `/work/train_part.csv`, `/work/test_part.csv`; печать `os.listdir("../input")` в ячейке 0 снята (каталога нет).
- Вывод: посылка `submit.csv` → `/work/out/submit.csv`.
- Пропущены ячейки 78, 79, 81: импорт matplotlib/seaborn и две гистограммы `Target` (только графики).
- Seed (решение 01.11 a): автор не задаёт seed ни прореживанию класса 4 (ячейка 80, `sample(frac=.75)`), ни
  разбиению 80/20 (ячейка 84, `train_test_split`), ни лесу (ячейка 88, `RandomForestClassifier()`). Прогон
  автора — `patches.json`, всем трём `random_state=0`; шумовой прогон — `patches-noise.json`, всем трём
  `random_state=1`. Адаптер отдаёт всем трём seed модели, поэтому seed 0 сравнивается с прогоном автора.
