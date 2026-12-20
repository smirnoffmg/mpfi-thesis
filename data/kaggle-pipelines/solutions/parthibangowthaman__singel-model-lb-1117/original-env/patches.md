# Правки скрипта parthibangowthaman/singel-model-lb-1117 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — прогон автора (seed 1), `patches-noise.json` — шумовой прогон.

- Ввод и вывод: `TRAIN_FILE`, `TEST_FILE` (`../input/train.csv`, `test.csv`) → `/work/train_part.csv`,
  `/work/test_part.csv` (обучающая и отложенная части общего разбиения 20.10/2); посылка `xgb_test.csv` →
  `/work/out/xgb_test.csv` с `float_format='%.17g'`, чтобы запись текстом не давала разницы.
- Потоки: в `xgb_params` добавлен `'nthread': 4` (у автора xgboost берёт все ядра; машину делят три агента).
  Внесена до первого пробного прогона, как требует порядок переноса; адаптер в сверке тоже работает в 4 потока
  (`CES_N_JOBS=4`).
- Совместимость, каждая после ошибки прогона оригинала:
  - `from sklearn.cross_validation import KFold` → `from sklearn.model_selection import KFold`;
    `KFold(ntrain, n_folds=NFOLDS, shuffle=True, random_state=SEED)` → `KFold(n_splits=NFOLDS, shuffle=True,
    random_state=SEED).split(x_train)`. Ошибка первого пробного прогона (smoke1.log, строка 4):
    `ModuleNotFoundError: No module named 'sklearn.cross_validation'`. Что старый `cross_validation.KFold` давал те же
    фолды (перемешивание `np.arange` одним `RandomState(1)`, размеры фолдов n//k, первые n%k на один больше), —
    по памяти о его коде, не проверено запуском старой версии.
  - `np.log(train[TARGET]).ravel()` → `np.log(train[TARGET]).to_numpy().ravel()`. Ошибка второго пробного
    прогона (smoke2.log, строка 8): `AttributeError: 'Series' object has no attribute 'ravel'` (pandas 3 убрал
    `Series.ravel`; старый возвращал массив значений).
- `objective: 'reg:linear'` оставлен: xgboost 3.4.1 принимает его с предупреждением «reg:linear is now deprecated in
  favor of reg:squarederror» (run_a.log, строка 1), без ошибки; в адаптере то же.
- Ничего не пропущено: печать формы, параметров и XGB-CV (MAE на лог-шкале по out-of-fold предсказаниям) оставлена.
- Seed: у автора `SEED = 1` задаёт и фолды (`KFold(..., random_state=SEED)`), и бустер (`XgbWrapper(seed=SEED)`).
  Фолды — seed автора, остаются 1 в обоих прогонах (как фиксированные seed разбиения у принятых адаптеров);
  шумовой прогон (`patches-noise.json`) меняет только seed бустера: `XgbWrapper(seed=SEED, ...)` →
  `XgbWrapper(seed=2, ...)`. Неуправляемых случайных шагов у автора нет (01.11 a не применялось).
