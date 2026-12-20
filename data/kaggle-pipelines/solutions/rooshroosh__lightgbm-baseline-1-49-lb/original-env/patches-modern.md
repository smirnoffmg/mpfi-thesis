# Правки ноутбука rooshroosh/lightgbm-baseline-1-49-lb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему, `/work/out/` — на каталог прогона
(`seed_a`, `seed_b`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2);
  `sample_submission.csv` → колонка `ID` отложенной части (иначе посылка выравнивается по 49 342 строкам теста Kaggle).
- Вывод: посылка `sub_lgb_baseline.csv` (единственная) → `/work/out/`.
- Пропущены ячейки 2 (комментарий), 3, 5, 19 (пустые), 6–10 и 13 (head, dtypes, shape, describe).
- Совместимость, без изменения логики: `sklearn.cross_validation.KFold(n=..., n_folds=10, random_state=1)` →
  `sklearn.model_selection.KFold(n_splits=10).split(train)` (модуль удалён; без перемешивания `random_state` ничего не
  делал, а новая версия отвергает его при `shuffle=False`; блоки те же — подряд, первые `n % 10` на строку больше);
  `early_stopping_rounds`, `verbose_eval` у `lgb.train` → callbacks LightGBM 4.
- Шумовой запуск (`patches-noise.json`): в `lgbm_params` добавлен `'seed': 1` (у автора seed LightGBM не задан, действуют
  умолчания: `feature_fraction_seed` 2 и прочие). Это тот же запуск, что адаптер при seed модели 1; seed 0 адаптера
  seed не передаёт и совпадает с запуском автора. Блоки без перемешивания от seed не зависят.
