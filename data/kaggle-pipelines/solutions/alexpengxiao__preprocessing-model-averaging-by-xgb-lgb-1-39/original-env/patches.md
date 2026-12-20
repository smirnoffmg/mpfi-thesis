# Правки ноутбука alexpengxiao/preprocessing-model-averaging-by-xgb-lgb-1-39 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
LightGBM 4.7.0), из рабочей папки с частями `tools/parts.py`.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (общее разбиение 20.10/2);
  `os.listdir("../input")` → `os.listdir(".")`.
- Вывод: посылка в `out/submission.csv`.
- Снята печать трёх оценок 5-кратной кросс-валидации в ячейке 10 (`rmsle_cv` клонирует модели, на итоговую модель
  не влияет); строка `averaged_models = AveragingModels(...)` оставлена.
- Совместимость: из `XGBRegressor` убран `early_stopping_rounds = 14` — xgboost 2018 года принимал его в конструкторе
  как неиспользуемый параметр бустера (ранней остановки не было, 1000 деревьев), xgboost 3 без `eval_set` падает.
- Seed: у `SparseRandomProjection` автора seed нет; добавлен `random_state=0` (адаптер даёт ему `random_state` = seed
  модели). Иначе ни один прогон не повторяется. Вопрос на проверку — шаг без seed, которому seed дан.
- Шумовой запуск (`patches-noise.json`): разбиение 5 → 6, лес 7 → 8, xgboost 7 → 8, проекция 0 → 1, у LightGBM
  умолчания `data_random_seed` 1, `feature_fraction_seed` 2, `bagging_seed` 3 сдвинуты на 1 — то же, что seed 1 адаптера.
