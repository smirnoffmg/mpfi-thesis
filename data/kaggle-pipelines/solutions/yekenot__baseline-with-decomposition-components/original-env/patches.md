# Правки скрипта yekenot/baseline-with-decomposition-components для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, CatBoost 1.2.10).
`patches.json` — прогон с seed автора (17), `patches-noise.json` — шумовой прогон; оба полные.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (`/work/train_part.csv`,
  `/work/test_part.csv`). `sample_submission.csv` для отложенной части нет: каркас посылки читается из колонки `ID`
  той же `test_part.csv` (строки 11 и 128 автора пишут в него только `target`).
- Вывод: `submission.csv` → `/work/out/submission.csv` с `float_format='%.17g'`.
- Ограничение потоков: `thread_count=4` в `CatBoostRegressor` (разрешённая правка совместимости; агенты делят 12 ядер).
  user/real полного прогона 3,1 (133,2 с / 42,7 с), вложенных пулов нет.
- Совместимость (после ошибки): `train.ix[trn_idx]`, `train.ix[val_idx]` (строки 99–100) → `.loc` — pandas 2+
  убрал `.ix`: `AttributeError: 'DataFrame' object has no attribute 'ix'` (smoke.log, строка 99 скрипта).
  Индекс `train` — RangeIndex после `read_csv`, `.ix` с целыми метками брал те же строки, что `.loc`.
- Ничего не пропущено: печать форм и out-of-fold RMSLE остаются в прогоне.
- Дрейф библиотек без правки (05.11 s): `FastICA` в scikit-learn 1.3 сменил `whiten` по умолчанию с `True`
  (arbitrary-variance) на `'unit-variance'` (заметки к выпуску 1.1); у автора в 2018 г. было прежнее значение,
  оригинал и адаптер одинаково считают по новому.
- Шумовой запуск (`patches-noise.json`): `random_state=17` → 18 у PCA, TruncatedSVD, FastICA, FactorAnalysis,
  GaussianRandomProjection, SparseRandomProjection и `random_seed=17` → 18 у CatBoost; seed фолдов 546789 не меняется.
