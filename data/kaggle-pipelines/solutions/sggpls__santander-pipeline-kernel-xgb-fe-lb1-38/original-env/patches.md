# Правки скрипта sggpls/santander-pipeline-kernel-xgb-fe-lb1-38 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
joblib 1.6.0). Два файла правок: `patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон;
каждый полный, пути через `/work/`.

- Ввод и вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения 20.10/2, `tools/parts.py`); посылка → `/work/seed_a/` (`/work/seed_b/` в шумовом
  прогоне) с `float_format='%.17g'`, чтобы float32 не терял знаки при записи текстом.
- Потоки (разрешённая правка совместимости, до первого прогона): `n_jobs=-1` → `4` у RandomForestClassifier
  (`get_rfc`) и у XGBRegressor (`xgb_params`), `StatsTransformer(..., n_jobs=4)` (у автора по умолчанию −1, все
  ядра). BinningTransformer автор вызывает с `n_jobs=1`. Проверка вложенных пулов: user/real 3,4 на пробе 1000 строк
  (53 с), 3,7 на 2000 строк (135 с); полные прогоны: 1308/345 и 1271/334 с (3,8).
- Seed (01.11 a, до первого прогона): `PCA(n_components=100)` без seed; для этой формы (3567 × 4661 после VarianceThreshold и UniqueTransformer) scikit-learn
  1.9.1 выбирает решатель `randomized` (`_pca.py`, ветка `1 <= n_components < 0.8 * min(X.shape)`), значит, результат
  зависит от глобального генератора. В прогоне автора `random_state=0`, в шумовом `1`.
- Шумовой прогон: `random_state=123` лесов → `124`, `random_state` XGBoost `456` → `457`, PCA `1` — то же, что адаптер
  при seed 1 (лес 123 + s, бустер 456 + s, PCA s).

Правки совместимости, каждая после ошибки в пробном прогоне оригинала (1000 строк обучающей части):

1. `from sklearn.externals.joblib import Parallel, delayed` → `from joblib import Parallel, delayed`;
   ошибка: `ModuleNotFoundError: No module named 'sklearn.externals.joblib'` (строка 14 скрипта).
2. `check_array(..., force_all_finite=True, ...)` → `ensure_all_finite=True` в `BinningTransformer.fit` и `.transform`
   (параметр переименован в scikit-learn 1.6, старое имя убрано); ошибка:
   `TypeError: check_array() got an unexpected keyword argument 'force_all_finite'` (строка 60, `fit`).
3. `XGBRegressorCV.fit`: `early_stopping_rounds` и `eval_metric` переданы конструктору `XGBRegressor`, `verbose` —
   `fit` (xgboost 2+ не принимает первые два в `fit`); ошибка:
   `TypeError: XGBModel.fit() got an unexpected keyword argument 'early_stopping_rounds'` (строка 272).

Не правилось: `objective 'reg:linear'` в xgboost 3.4.1 работает как устаревший синоним `reg:squarederror`
(предупреждение `reg:linear is now deprecated in favor of reg:squarederror`, без ошибки); `collections.Iterable`
(строка 31) не вычисляется — `bins` всегда int или str. Бустер предсказывает по лучшей итерации ранней остановки
(поведение нынешнего xgboost; у автора, вероятно, xgboost 0.7x, где `predict` sklearn-обёртки брал все деревья, —
не проверено, library drift 05.11 s). Ячеек графиков нет, ничего не пропущено; печать CV-оценок оставлена.
