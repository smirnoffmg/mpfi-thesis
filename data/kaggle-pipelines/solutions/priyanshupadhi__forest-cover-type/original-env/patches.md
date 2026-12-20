# Правки ноутбука priyanshupadhi/forest-cover-type для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод (`patches.json`): `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и
  отложенная части (`/work/train_part.csv`, `/work/test_part.csv`); посылка в `/work/out/`.
- Ячейка 0 (обход `/kaggle/input`) оставлена: на нашей машине каталога нет, цикл ничего не печатает.
- Совместимость: правок не понадобилось.
- Шумовой запуск (`patches-noise.json`): те же правки и `RandomForestClassifier(..., random_state=42)` →
  `random_state=43`. Разбиение `train_test_split(..., random_state=42)` не меняется — адаптер тоже держит его на 42,
  а seed модели получает только лес.
