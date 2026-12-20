# Правки ноутбука willkoehrsen/start-here-a-gentle-introduction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с seed автора (LightGBM `random_state = 50`), `patches-noise.json` — шумовой запуск,
отличается одной строкой: `random_state = 51` у LightGBM в `model()` (ячейка 113). Пути записаны как `/work/`.

## Ввод и вывод

- `../input/application_train.csv`, `application_test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, `tools/parts.py`).
- Посылки: последняя (`baseline_lgb_domain_features.csv`, ячейка 121; 21.10/1) → `/work/out/`,
  с `float_format='%.17g'`; пять прежних посылок (логистическая регрессия, три леса, LightGBM без доменных
  признаков) → `/work/out/extra/`, чтобы в каталоге запуска лежала одна посылка; каталог создаётся
  `os.makedirs` в ячейке 2 (вместо импорта графических библиотек).

## Пропущенные ячейки (только печать и графики, в посылку ничего не идёт)

4, 11, 12, 16, 19, 21, 31, 33, 35, 37, 43, 48, 50, 52, 53, 54, 57, 58, 60, 63, 70, 79, 106, 107, 109, 115, 119;
в ячейке 39 сняты две строки гистограммы; импорт matplotlib и seaborn снят вместе с ними. Все вычисления
моделей сохранены: логистическая регрессия, три случайных леса, полиномиальные признаки, LightGBM ячейки 114
(их посылки идут в `extra/`).

## Ограничение потоков

`n_jobs = -1` → `n_jobs = 4` у трёх `RandomForestClassifier` (ячейки 93, 98, 102) и у `LGBMClassifier`
(ячейка 113): общие 12 ядер. Проверка: полный прогон user 149,5 с при real 66,6 с (отношение 2,2),
вложенных пулов нет.

## Совместимость (20.10/7)

- `pd.set_option('future.infer_string', False)` после импорта pandas: тихое изменение pandas 3 (строки читаются
  как `str`, и `dtype == 'object'` в ячейке 25 ложно; документация pandas, migration guide «Checking the dtype»).
  Строка лога первого прогона (`smoke/log1.txt`): `0 columns were label encoded.` — после правки
  `3 columns were label encoded.` (NAME_CONTRACT_TYPE, FLAG_OWN_CAR, FLAG_OWN_REALTY), как задумано автором.
- `from sklearn.preprocessing import Imputer` → `from sklearn.impute import SimpleImputer as Imputer`
  (ячейки 67 и 82). Ошибка (`smoke/log1.txt`): `ImportError: cannot import name 'Imputer' from
  'sklearn.preprocessing'`. Медиана по столбцам, как у `Imputer(axis=0)`; эти импьютеры кормят только
  логистическую регрессию и леса, не последнюю посылку.
- `app_train['DAYS_EMPLOYED'].replace({365243: np.nan}, inplace = True)` (ячейка 39) и то же для `app_test`
  (ячейка 41) → присваивание результата `replace` столбцу: тихое изменение pandas 3 (Copy-on-Write, migration
  guide: «Calling replace(..., inplace=True) on df["foo"] ... will not modify df under CoW»). Замер
  (`smoke/log2.txt`, диагностическая печать только в черновом скрипте): `DIAG max DAYS_EMPLOYED train/test
  365243 365243` — без правки 365243 остаётся в признаках.
- `poly_transformer.get_feature_names(` → `get_feature_names_out(` (ячейки 72, 74). Ошибка (`smoke/log3.txt`):
  `AttributeError: 'PolynomialFeatures' object has no attribute 'get_feature_names'`.
- `early_stopping_rounds = 100, verbose = 200` → `callbacks = [lgb.early_stopping(100), lgb.log_evaluation(200)]`
  (ячейка 113). Ошибка (`smoke/log3.txt`): `TypeError: LGBMClassifier.fit() got an unexpected keyword argument
  'early_stopping_rounds'`. Предсказание с `num_iteration = best_iteration`, как у автора.

## Seed

Автор задал seed сам: LightGBM `random_state = 50`, `KFold(random_state = 50)`, леса `random_state = 50`.
Шумовой запуск меняет только seed LightGBM (50 → 51); разбиение на фолды остаётся, как в адаптере (fold_seed 50).
Леса и логистическая регрессия в последнюю посылку не идут, их seed не меняется.

Логи прогонов лежали во временном каталоге и не сохраняются; номера строк выше — из них.
