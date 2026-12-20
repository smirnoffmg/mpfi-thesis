# Правки скрипта rupeshwadibhasme/lb-0-578-upgraded-from-stack-lgblasgbdt-kernal для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
xgboost 3.4.1). Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` —
шумовой запуск. Пути записаны через `/work/`; перед запуском `/work/` заменяется на рабочий каталог.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части (`/work/train_part.csv`,
  `/work/test_part.csv`); `ls ../input` в строке 12 → `ls /work/`.
- Вывод: посылка в `/work/seed_a/` (запуск автора) или `/work/seed_b/` (шумовой запуск).
- Совместимость, без изменения логики:
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2017 года; без этого
    проверка `dtype == 'object'` (строка 62) не срабатывает, X0–X8 остаются строками и разложения падают
    (`ValueError: could not convert string to float: 'k'`, проверено на малом прогоне);
  - `df_column_uniquify` пишет имена колонок строками: дамми названы целыми кодами, а scikit-learn 1.2+ не
    принимает смешанные int/str имена (`TypeError: Feature names are only supported if all input features have
    string names`, проверено на малом прогоне);
  - `Final.append(X_test, ignore_index=True)` → `pd.concat([Final, X_test], ignore_index=True)` в
    `get_lgb_stack_data` и `get_sklearn_stack_data` (`DataFrame.append` удалён в pandas 2);
    `get_xgb_stack_data` не вызывается и не правится.
- Seed (решение 01.11 a): `GradientBoostingRegressor` автор не сидирует — в запуске автора `random_state=0`.
- Шумовой запуск (модельный seed 1, как у адаптера): `GradientBoostingRegressor` `random_state=1`; разложения
  (TruncatedSVD, PCA, FastICA, GaussianRandomProjection, SparseRandomProjection) 420 → 421; Lasso 42 → 43
  (при `selection='cyclic'` ни на что не влияет); LightGBM `bagging_seed` и `feature_fraction_seed` 42 → 43;
  xgboost `seed` 42 → 43. Перемешивание строк `train_.sample(frac=1, random_state=420)` (строка 286) — разбиение
  на фолды, оно остаётся 420 в обоих запусках.
- Потоки LightGBM и xgboost в оригинале не заданы (все ядра); адаптер задаёт `CES_N_JOBS`. Предсказания совпали
  с точностью 1,4e-14.
