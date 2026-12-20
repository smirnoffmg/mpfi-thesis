# Правки ноутбука ashwiniprakash/life-insurance-assesment для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск автора, `patches-noise.json` — шумовой запуск; файлы отличаются только seed и папкой вывода.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`); `os.listdir("../input")` (ячейка 0) → `/work/`. Вывод: `/Users/adityaprakash/Downloads/predictions.csv`
  (ячейка 43) → `/work/seed_a/predictions.csv` и `/work/seed_b/predictions.csv`.
- Пропущены ячейки разведки, печати и графиков (3–5, 8, 10–11, 13–14, 16–18, 20, 22, 26, 28, 30–31, 33, 35, 38) и сеточный
  поиск по лесу (41): автор его не отправляет («For now i'll use Decison tree for summission», ячейка 42).
- Совместимость: снят импорт matplotlib и seaborn (только графики); строки `data_x['c'].fillna(v, inplace=True)`
  (ячейки 15, 19, 21, 23, 27) → `data_x['c'] = data_x['c'].fillna(v)`: в pandas 3 (Copy-on-Write) заполнение на месте
  через цепочку ничего не меняет в таблице — первый запуск выдал `ChainedAssignmentError` на каждой из десяти строк;
  pandas времени автора заполнял колонку на месте. `n_jobs=-1` → `n_jobs=4` в GridSearchCV (ячейка 40; общие 12 ядер).
- Seed (01.11 (a)): автор не задаёт seed ни разбиению `train_test_split` (ячейка 36), ни дереву (ячейка 40).
  Запуск автора: `random_state=0` у обоих; шумовой запуск: `random_state=1` у обоих. Адаптер даёт обоим seed прогона.
