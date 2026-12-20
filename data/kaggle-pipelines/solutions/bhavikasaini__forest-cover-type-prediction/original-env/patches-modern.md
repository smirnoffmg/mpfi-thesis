# Правки ноутбука bhavikasaini/forest-cover-type-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части;
  посылка в `/work/out/`. Ячейка 0 (`os.walk('/kaggle/input')`) оставлена: каталога нет, она ничего не печатает.
- Совместимость: снят импорт matplotlib (в окружении его нет, графиков в ноутбуке нет).
- Колонка `Id` посылки (`test.index + 15121`) верна только для test.csv Kaggle; на отложенной части она неверна,
  но сверка идёт по порядку строк, поэтому не правится (ни в оригинале, ни в адаптере посылки нет).
- Seed (решение 01.11 (a)): автор не задаёт seed лесу; запуск автора — `RandomForestClassifier(n_estimators=90,
  random_state=0)`, шумовой запуск — `random_state=1` (та же замена в сгенерированном скрипте). Разбиение автора
  `train_test_split(..., random_state=42)` не трогается.
