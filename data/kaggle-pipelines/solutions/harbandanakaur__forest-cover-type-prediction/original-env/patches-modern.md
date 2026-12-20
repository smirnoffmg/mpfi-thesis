# Правки ноутбука harbandanakaur/forest-cover-type-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части;
  посылка в `/work/out/`. Запуск шёл на Mac без контейнера, `/work/` в полученном скрипте заменён на рабочий каталог.
- Совместимость: правок не понадобилось, ячейки не пропущены (ячейка 0 обходит `/kaggle/input`, которого нет, и
  ничего не печатает).
- Шумовой запуск (`patches-noise.json`): `RandomForestClassifier(..., random_state=42)` → 43. Разбиение 80/20
  (`random_state=42`, ячейка 4) не меняется, как и в адаптере, где seed прогона задаёт только лес.
