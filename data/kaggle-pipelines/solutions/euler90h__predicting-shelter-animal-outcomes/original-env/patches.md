# Правки ноутбука euler90h/predicting-shelter-animal-outcomes для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `/kaggle/input/shelter-animal-outcomes/train.csv.gz`, `test.csv.gz` (ячейки 2 и 30) → обучающая
  и отложенная части общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`). В отложенной части
  ключ животного называется `AnimalID`, как в train; при чтении он переименован в `ID`, как в test.csv
  Kaggle (ячейка 31 его отбрасывает). Колонки `OutcomeSubtype` в рамке соревнования нет (только в train,
  12.10/12); при чтении обучающей части она добавлена пустой (NaN): ячейки 16 и 18 её кодируют, ячейка 19
  отбрасывает до модели, на предсказания она не влияет.
- Вывод: посылка в `/work/out/submission.csv`; к вероятностям добавлена колонка `OutcomeType` — класс с
  наибольшей вероятностью (`outcome_type_encoder.inverse_transform(test_y_hat.argmax(axis=1))`), по ней
  идёт сверка меток.
- Пропущены ячейки 4, 6, 8, 10, 12 (сводки и гистограмма) и 20, 22–24 (оценки кросс-валидацией пяти
  кандидатов, только печать); в ячейке 26 снята печать `cross_val_score` того же бустинга (клонирует
  модель, на `clf` не влияет).
- Seed (решение 01.11 a): автор не задаёт seed `GradientBoostingClassifier`; запуск автора —
  `random_state=0` (`patches.json`), шумовой — `random_state=1` (`patches-noise.json`).
- Совместимость: правок не потребовалось; `LabelEncoder` текущей версии принимает пропуски (`Name`,
  `AgeuponOutcome`, `SexuponOutcome`) как отдельный класс.
