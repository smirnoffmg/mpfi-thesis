# Правки ноутбука hiro1005/shelter-animal-outcomes для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0, CatBoost 1.2.10). `patches.json` — запуск автора (seed 0), `patches-noise.json` — шумовой (seed 1);
оба полные, пути через `/work/`. Запуск — из рабочей папки (CatBoost пишет туда `catboost_info/`).

- Ввод: `build_inputs.py WORKDIR` строит из вывода `tools/parts.py` файлы автора: `train.csv.gz` — обучающая часть
  общего разбиения как есть (с колонкой только обучающей таблицы `OutcomeSubtype`, которую автор кодирует one-hot);
  `test.csv.gz` — отложенная часть в форме теста Kaggle: `ID` 1..n, без `AnimalID` и без `OutcomeSubtype`;
  `sample_submission.csv.gz` — колонки Kaggle. Пути `/kaggle/input/shelter-animal-outcomes/...` → `/work/...`.
  Второй аргумент (число строк) — только для пробных прогонов.
- Вывод: ноутбук не пишет посылку (единственная запись, для леса, закомментирована автором); после
  `vote_prediction = vote.predict(test_feature)` дописана запись меток голосования именами классов в
  `/work/seed_a/submission.csv` (`/work/seed_b/` у шумового). Голосование — последнее предсказание теста в
  ноутбуке (05.11 x, 21.10/1).
- Пропущенных ячеек нет: графиков в ноутбуке нет; импорты matplotlib и seaborn оставлены (не мешают).
- Совместимость (20.10/7): `.replace("Transfer",4)` → `.replace("Transfer",4).infer_objects()`. Ошибка первого
  пробного прогона (8000 строк): `run_a.py`, строка 113, `rf.fit(X_train, y_train)` →
  `ValueError: Unknown label type: unknown. Maybe you are trying to fit a classifier, which expects discrete classes
  on a regression target with continuous values.` (лог этого прогона перезаписан следующим, текст ошибки сохранён
  здесь). В pandas 3.0 введён в силу отказ от молчаливого понижения типа в `replace` (whatsnew 3.0.0: «Enforced
  silent-downcasting deprecation», GH 54710): колонка с целым 9 у теста и строками остаётся `object`, а старый pandas
  понижал её до int64; `infer_objects()` возвращает int64 — то, что делал pandas автора.
- Потоки (разрешённая правка): `XGBClassifier(n_jobs=4)`, `LGBMClassifier(n_jobs=4)`,
  `CatBoostClassifier(thread_count=4)`, `VotingClassifier(..., n_jobs=4)` — бустеры не идут в посылку, но
  вычисляются; голосование обучает свои семь клонов параллельно, результат тот же. Проверка user/real:
  пробный прогон 158,55 / 137,29 = 1,15, полный прогон автора 906,44 / 812,20 = 1,12 — вложенных пулов нет,
  threadpoolctl не нужен.
- Seed (01.11 a): лес, LinearSVC и SGDClassifier у автора без seed; в запуске автора им дан `random_state=0` — тот же
  seed, что автор сам поставил SVC, дереву и бустингу. Шумовой запуск: `random_state=1` у всех шести (лес, SVC,
  LinearSVC, дерево, SGD, бустинг); `train_test_split(..., random_state=0)` автора не меняется (Seeds: seed разбиения
  остаётся). XGBClassifier, LGBMClassifier и CatBoostClassifier в посылку не идут и оставлены с seed библиотек по
  умолчанию (05.11 p; xgboost seed 0, LightGBM seed по умолчанию, CatBoost random_seed 0).
- Не правка, а поведение автора, перенесённое как есть: регулярное выражение `\b[\\u\\l]+\b` в ячейке 8 почти ничего
  не заменяет, и колонка `Name` всё равно удаляется в ячейке 9; `if alldata['Name'] is not 0` даёт SyntaxWarning и
  ничего не меняет.
