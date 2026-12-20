# Правки ноутбука akumaldo/tmdb-prediction-eda-lgb-xgb-cat-plus-keras-nn для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
XGBoost 3.4.1, CatBoost 1.2.10). Скрипт: `tools/to_script.py original/<ноутбук> <dir>/original.py
original-env/patches.json`, запуск `python original.py <каталог посылки>`; шумовой запуск — с `patches-noise.json`.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части
  общего разбиения 20.10/2); `sample_submission.csv` → колонка `id` из `test_part.csv` (образца посылки для
  отложенной части нет; из него берутся только id).
- Вывод: `combined.csv` (последняя посылка, смесь трёх бустингов, ячейка 169) → `<OUT>/combined.csv` (`OUT` —
  первый аргумент скрипта); промежуточные посылки `lgb_model.csv`, `XGB_model.csv`, `cat_model.csv` не пишутся;
  `print(os.listdir("../input"))` снят.
- Пропущены ячейки 9, 11 (печать), графики и разведка 99, 104, 106–108, 111, 116, 120, 122–125, 128, 129, 134,
  137, 138 (`data.corr()` на строковых колонках новый pandas не считает; результат нигде не используется), графики
  RMSE 158, 162, 166, и сеть Keras 171–176 (обучается, но ничего не предсказывает и посылки не пишет). Из ячеек 101
  и 103 сняты только строки графиков, присваивания `revenue_log` и `budget_log` оставлены; из `train_model`
  (ячейка 149) снят график важности признаков, сама важность считается.
- Совместимость, без изменения логики: сняты импорты matplotlib, seaborn (только графики) и eli5 (импортирован, не
  используется); `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2019 года;
  `pd.get_dummies(..., dtype=np.uint8)` в ячейке 152 — старый pandas давал uint8, новый даёт bool, и `X.values`
  таблицы из bool и float становится матрицей object, которую XGBoost не принимает; LightGBM: `verbose=1000,
  early_stopping_rounds=200` в `fit` → `callbacks=[lgb.early_stopping(200), lgb.log_evaluation(1000)]` (LightGBM 4);
  XGBoost: `'reg:linear'` → `'reg:squarederror'` (тот же квадрат ошибки, старое имя удалено),
  `ntree_limit=model.best_ntree_limit` → `iteration_range=(0, model.best_iteration + 1)` (XGBoost 2+).
- Seed: автор задаёт 11 трём бустингам (`bagging_seed` LightGBM, `seed` XGBoost, `random_seed` CatBoost) и 42
  фолдам. Запуск автора (`seed_a`) — как написано; шумовой (`seed_b`) — 11 → 12 во всех трёх бустингах, фолды
  те же. В адаптере seed модели заменяет 11; авторский запуск — seed 11, шумовой — seed 12.
