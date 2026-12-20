# Правки ноутбука shreeharjoshi/classifying-the-type-of-forest для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), рабочая папка —
папка частей `tools/parts.py`.

- Ввод: `../input/forest-cover-type-prediction/train.csv`, `test.csv` (ячейка 6, `index_col='Id'` как у автора) →
  `train_part.csv`, `test_part.csv` (обучающая и отложенная части).
- Вывод: ячейка 25 у автора пишет в `final answer.csv` предсказания на своей валидации (`y_predict`, 30 % train)
  под номерами test, начиная с 15121; test.csv он не предсказывает. Строка заменена на
  `write_to_submission_file(boostmodel.predict(test), 'out/submission.csv', init_index=0)` — предсказание той же
  модели ячейки 22 на отложенной части, в порядке `test_part.csv`.
- Пропущены ячейки 13–16 (логистическая регрессия): её предсказания только печатают точность, а параметр
  `multi_class` в scikit-learn 1.9 удалён.
- Совместимость: из ячейки 4 снят импорт matplotlib (`%matplotlib inline` снимает `tools/to_script.py`) — его нет
  в окружении адаптера, графиков в ноутбуке нет; `AdaBoostClassifier(base_estimator=...)` → `estimator=...`
  (в scikit-learn 1.9 параметра `base_estimator` нет). Параметра `algorithm` в 1.9 тоже нет, остаётся SAMME — дрейф
  (20.10/7); первый лес не ошибается на своих строках, и AdaBoost (SAMME) останавливается после него, на первом раунде из 400.
- Seed (решение пользователя 01.11 (а)): автор не задаёт seed AdaBoost, а AdaBoost сам раздаёт лесам
  `random_state` из своего генератора, так что `random_state=17` леса до обученного леса не доходит. Запуск автора
  `seed_a` — `patches-modern-seed0.json` (`random_state=0` у AdaBoost), сравнивается с адаптером на seed 0;
  шумовой запуск `seed_b` — `patches-modern-seed1.json` (`random_state=1`). Других отличий между файлами нет.
