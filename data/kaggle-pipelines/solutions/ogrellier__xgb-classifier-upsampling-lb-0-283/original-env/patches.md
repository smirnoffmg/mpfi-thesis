# Правки скрипта ogrellier/xgb-classifier-upsampling-lb-0-283 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), `index_col=0`
  автора оставлено (первая колонка частей — `id`); «-1» остаётся значением, как у автора.
- Вывод: `submission.csv` → `/work/out/submission.csv`; `/work/` в patches.json заменяется рабочей папкой при запуске,
  `/work/out/` — папкой `seed_a/` или `seed_b/`.
- Совместимость, без изменения логики: снят `from numba import jit` и декоратор `@jit` у `eval_gini` (numba нет в
  окружении; тот же цикл без компиляции); `eval_metric` и `early_stopping_rounds=None` переданы модели через
  `set_params`, а не `fit` (xgboost 2+); `gini_xgb(preds, dtrain)` автора обёрнут под сигнатуру `(y_true, y_pred)`
  с именем `gini` (имя метрики в `evals_result_`), метки отдаются через `get_label()`; `ntree_limit=best_round` →
  `iteration_range=(0, best_round)` (в xgboost 3 `(0, 0)` — вся модель, как `ntree_limit=0`).
- Шумовой запуск: `StratifiedKFold(..., random_state=15)` → 16, `np.random.seed(0)` → 1, в `XGBClassifier`
  добавлено `random_state=1` (у автора — значение по умолчанию). Это seed 1 адаптера.
