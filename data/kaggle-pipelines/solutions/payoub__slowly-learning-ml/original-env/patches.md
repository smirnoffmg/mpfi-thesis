# Правки скрипта payoub/slowly-learning-ml для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).
`patches.json` — запуск с seed автора (0), `patches-noise.json` — шумовой запуск (seed 1); файлы отличаются
только seed двух лесов.

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения, 20.10/2). В общей таблице соревнования нет `OutcomeSubtype` (столбец только обучающей
  таблицы, 12.10/12), поэтому из `drop` строки 15 он убран; у отложенной части id называется `AnimalID`, а не `ID`
  тестовой таблицы Kaggle, — строка 74 удаляет его.
- Вывод: `predictions.csv` → `/work/out/predictions.csv`.
- Seed (01.11 a): автор не задаёт seed ни лесу подбора (строка 51), ни итоговому лесу (строка 83); в запуске автора
  `random_state=0`, в шумовом `random_state=1`, обоим.
- Потоки: `n_jobs=4` обоим лесам (разрешённая правка совместимости, три агента делят 12 ядер).
- Совместимость, по ошибкам запусков:
  - `from sklearn.grid_search import GridSearchCV` → `sklearn.model_selection` (smoke-прогон 1:
    `ModuleNotFoundError: No module named 'sklearn.grid_search'`; модуль удалён в scikit-learn 0.20).
  - Итоговый лес `max_features='auto'` → `'sqrt'` (smoke-прогон 2, строка 84: `InvalidParameterError: The
    'max_features' parameter of RandomForestClassifier must be ... a str among {'sqrt', 'log2'} or None. Got 'auto'
    instead.`). По заметкам к выпуску scikit-learn 1.1 `'auto'` у классификатора равно `'sqrt'` и даёт тот же лес;
    удалён в 1.3.
- Не правилось: в сетке подбора (строки 52–55) кандидаты с `'auto'` в scikit-learn 1.9 падают с
  `FitFailedWarning` и получают оценку nan (10 из 30 обучений); это предупреждение, а не ошибка, и лучшие параметры
  только печатаются (строка 80) — в посылку они не идут. Печать выбора: `{'max_features': 'sqrt', 'n_estimators':
  400}` в обоих запусках.
- Ничего не пропущено: графиков в скрипте нет.
