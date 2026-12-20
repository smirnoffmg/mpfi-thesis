# Правки скрипта prashantkikani/ensembling-has-always-been-the-answer для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1,
LightGBM 4.7.0, CatBoost 1.2.10). Номера строк — `original/ensembling-has-always-been-the-answer.py`.
Файлы: `patches.json` — запуск автора (seed_a), `patches-noise.json` — шумовой запуск (seed_b), оба полные;
`build_inputs.py WORKDIR` строит `sample_submission.csv` для отложенной части.

Воспроизведение: `tools/parts.py <slug> W`, `build_inputs.py W`,
`tools/to_script.py original/ensembling-has-always-been-the-answer.py original.py patches.json`, замена
`/work/` на `W/` один раз, запуск из любой папки; так же с `patches-noise.json`.

## Ввод и вывод

- `../input/train.csv` (строки 42 и 197) → `/work/train_part.csv`, `../input/test.csv` (45 и 198) →
  `/work/test_part.csv` — обучающая и отложенная части общего разбиения (20.10/2).
- `../input/sample_submission.csv` (199) → `/work/sample_submission.csv`: ID отложенной части в порядке
  `test_part.csv`, target 0 — так устроен образец посылки соревнования; строит `build_inputs.py`.
- Посылки: промежуточные `lgb.csv` и `CB_PCA_and_stuff.csv` → `/work/aux_a/` (`aux_b/` в шумовом запуске),
  последняя `lgb_cb.csv` (строка 310, она и переносится, 21.10/1) → `/work/seed_a/lgb_cb.csv`
  (`seed_b/`) с `float_format='%.17g'`; папки создаются `os.makedirs` перед записью.

## Ограничение потоков (до первого прогона, разрешено правилами запуска)

- `lgbm_params` (строки 71–87): добавлен `'num_threads': 4`; словарь тот же, что уходит в `lgb.cv` и `lgb.train`.
- `RandomForestRegressor(n_jobs = -1, ...)` (208) → `n_jobs = 4`.
- `CatBoostRegressor(...)` (295): добавлен `thread_count=4`.
- Проверка вложенных пулов: user/real 1,7 (1000 строк), 1,9 (2000 строк), на полных прогонах оригинала
  1,58 и 1,47, адаптера 1,82; sys меньше user везде — вложенных пулов нет.

## Совместимость (20.10/7), каждая после ошибки прогона

Ошибки — из дымовых прогонов 1–5 на случайных 1000 строках обучающей части (`train_part.csv`,
`sample(1000, random_state=1)`), строки — `run.py` после замен; шестой прогон прошёл до конца (67,8 с).

1. `TypeError: cv() got an unexpected keyword argument 'verbose_eval'` (smoke1.log, run.py строка 92):
   в обоих `lgb.cv` (строки 91–99 и 119–127) `verbose_eval=...` и `early_stopping_rounds=75` →
   `callbacks=[lgb.early_stopping(75), lgb.log_evaluation(...)]` (LightGBM 4). Второй вызов — тот же API и та
   же ошибка, правлен вместе с первым.
2. `KeyError: 'rmse-mean'` (smoke2.log, run.py строка 101): LightGBM 4 называет историю `lgb.cv`
   `'valid rmse-mean'`; после каждого `lgb.cv` ключи переименованы обратно (`removeprefix('valid ')`).
3. `AttributeError: 'DataFrame' object has no attribute 'append'` (smoke3.log, run.py строка 108):
   `results.append({...}, ignore_index=True)` (строки 107 и 135) → `pd.concat([results, pd.DataFrame([{...}])],
   ignore_index=True)`. Ячейка `Parameters` хранит ссылку на тот же словарь `lgbm_params`, как и в старом
   `append` (не проверено на старом pandas): цикл скоростей меняет его на месте, поэтому финальные модели
   берут последнюю скорость 0,016 при числе раундов лучшей строки — ошибка автора, сохранена в обоих.
4. `TypeError: train() got an unexpected keyword argument 'verbose_eval'` (smoke4.log, run.py строка 160):
   `verbose_eval=200` в `lgb.train` (строка 163) → `callbacks=[lgb.log_evaluation(200)]`.
5. `AttributeError: 'DataFrame' object has no attribute 'ix'` (smoke5.log, run.py строка 295):
   `train.ix[trn_idx]`, `train.ix[val_idx]` (строки 293–294) → `.loc`; индекс `train` — RangeIndex, `.ix`
   с целыми метками брал их как метки.

Ничего не пропущено: в скрипте нет ячеек только с графиками; печать оценок, важность признаков и
промежуточные посылки остаются в оригинале.

## Seed

Отображение со сдвигом (seed автора + s): шумовой запуск (`patches-noise.json`) прибавляет 1 к каждому
seed модели — LightGBM `all_seeds` [27, 22, 300, 401, 7] → [28, 23, 301, 402, 8]; лес `random_state` 7 → 8;
PCA, TruncatedSVD, FastICA, GaussianRandomProjection, SparseRandomProjection 17 → 18; CatBoost `random_seed`
17 → 18; в `lgb.cv`, где автор seed модели не задал (аргумент `seed = 23` задаёт только разбиение на фолды,
`lightgbm/engine.py`: «Seed used to generate the folds»), к параметрам вызова добавлены подseed LightGBM по
умолчанию + 1 (data 2, feature_fraction 3, bagging 4, drop 5, objective 6, extra 7) — копией словаря, чтобы они
не перекрыли `seed` финальных моделей. Без изменений: фолды `lgb.cv` (23), разбиение леса (`random_state=5`),
фолды CatBoost (`KFold(..., random_state=546789)`). `random.seed(2018)` ничего не задаёт: модуль `random` нигде
не используется.
