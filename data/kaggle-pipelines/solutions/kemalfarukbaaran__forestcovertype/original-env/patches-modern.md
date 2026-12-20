# Правки ноутбука kemalfarukbaaran/forestcovertype для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), рабочая папка —
папка частей `tools/parts.py`.

- Ввод и вывод: `../input/forest-cover-type-prediction/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv`
  (обучающая и отложенная части); посылка в `out/submission.csv`. Чтение `sampleSubmission.csv` (ячейка 1, только
  `head`) пропущено.
- Пропущена ячейка 7: сравнение девяти классификаторов по умолчанию, печатается таблица, посылка её не использует.
  Функция из ячейки 6 только определяется.
- Совместимость: из ячейки 5 снят импорт `XGBClassifier` — xgboost в окружении адаптера нет, в ноутбуке он не
  используется.
- Шум: автор не задаёт seed лесу. `seed_a` — `patches-modern-seed0.json` (те же правки и
  `RandomForestClassifier(n_estimators = 70, random_state=0)`), сравнивается с адаптером на seed 0; `seed_b` —
  `patches-modern.json`, лес без seed, как у автора.
