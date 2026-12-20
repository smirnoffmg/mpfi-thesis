# Правки скрипта anastasia484/predicting-a-biological-response для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1); правок совместимости не
понадобилось.

- Ввод: `../input/bioresponse/train.csv`, `test.csv` → обучающая и отложенная части (`/work/` заменяется на рабочую
  папку при запуске).
- Вывод: посылка `test_predictions` в `/work/out/`; рядом пишется `proba.csv` с `predict_proba[:, 1]` — автор посылает
  `predict_proba[:, 0]`, вероятность Activity 0, а сверка идёт по вероятности Activity 1.
- `GridSearchCV(..., n_jobs=-1)` → `n_jobs=2` (на Mac рядом работают другие процессы); результат от этого не зависит:
  кросс-валидация одного кандидата только печатает `best_score_`.
- Шум: `RandomForestClassifier(..., random_state=1)` → `random_state=2` для второго прогона (seed разбиения 1 не тронут,
  как в адаптере). PCA автор не сидирует: решатель randomized берёт старт из глобального генератора numpy, так что и
  два запуска с seed автора различаются.
- Диагностика, не входит в сверку: третий запуск с `PCA(n_components=100, random_state=1)` совпал с адаптером на seed 1
  до 1.1e-16.
