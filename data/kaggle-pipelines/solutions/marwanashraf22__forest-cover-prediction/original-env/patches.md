# Правки ноутбука marwanashraf22/forest-cover-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). Правок совместимости
не понадобилось.

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); посылка в `/work/out/`.
- Пропущены ячейки 3–4: чтение и показ `sampleSubmission.csv` (файла в рабочей папке нет; на модель не влияет).
- Seed (решение 01.11 a): автор не задаёт seed лесу (ячейка 9), его запуски различаются. Запуск автора —
  `RandomForestClassifier(random_state=0)` (`patches.json`), шумовой запуск — `random_state=1`
  (`patches-noise.json`). Seed разбиения автора (`random_state = 10`, ячейка 8) не меняется.
