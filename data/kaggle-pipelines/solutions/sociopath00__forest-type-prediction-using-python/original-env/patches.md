# Правки ноутбука sociopath00/forest-type-prediction-using-python для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части; листинг `ls ../input` (ячейка 1)
  смотрит в `/work/`; посылка `output.csv` в `/work/out/`.
- Пропущены ячейки только с графиками (8 — `countplot`, 10 и 12 — `boxplot`), из ячейки 1 сняты импорты matplotlib и
  seaborn (больше нигде не используются); `%matplotlib inline` снимает сам `to_script.py`. Ячейки 3, 5, 6 (список
  колонок, `describe`, пропуски) и проверочное разбиение с подгонкой и печатью точности (16–20) выполняются как есть.
- Совместимость: `train.drop(['Id','Cover_Type'],1)` и `test.drop(['Id'],1)` (ячейка 14) → `axis=1`. Ошибка первого
  пробного прогона: `TypeError: DataFrame.drop() takes from 1 to 2 positional arguments but 3 were given`
  (`run.py`, строка 32; pandas 2+ принимает `axis` только по имени).
- Потоки: у автора `n_jobs=2` в лесу (ячейка 17), это в пределах 4 ядер — не менялось; бустингов и вложенных пулов нет
  (user/real 1,6 на полном прогоне).
- Шумовой запуск (`patches-noise.json`): `random_state=42` леса (ячейка 17) → 43. Сид проверочного разбиения
  `train_test_split(..., random_state=42)` (ячейка 16) автор задал сам, он не меняется ни в одном запуске.
