# Правки ноутбука youhanlee/3250feats-532-feats-using-shap-lb-0-436 для E71 (20.10/7) — НЕ ЗАВЕРШЕНО

Статус: перенос остановлен на оценке времени (failed). Оригинал на полной обучающей части (7596 строк,
главы домохозяйств для обучения) прошёл 16 из 50 итераций отбора признаков по SHAP (ячейка 146) за ~9 мин
(~34 с на итерацию из 5 фолдов LGBM, 4 потока) — только эта стадия ~28 мин на прогон, а план E71 — 7 полных
прогонов. Стадии 2–4 (ячейки 153, 157, 158) не запускались, правки для них не проверены
(`lgb.cv(early_stopping_rounds=..., verbose_eval=...)` в LightGBM 4 ещё не дошёл до ошибки).

Окружение адаптера (Python 3.12, pandas 3.0.6, LightGBM 4.7.0, shap 0.54.1). `patches.json` — запуск с seed
автора, `patches-noise.json` — шумовой; оба собирает `build_patches.py`. Логи — в рабочем каталоге
`/private/tmp/ces-youhanlee__3250feats-532-feats-using-shap-lb-0-436/logs/`.

- Ввод/вывод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`; две посылки → `/work/out/`.
- Пропущены ячейки 29 и 154 (только графики); вместе с ними сняты импорт seaborn/matplotlib и `sns.set`/`plt.style` из ячейки 0.
- Потоки: `clf.set_params(n_jobs=4)` перед фолдами в обеих функциях (у автора `n_jobs=-1`), `params['num_threads'] = 4` в ячейке 157.
- 01.11 (a): `np.random.seed(1989)` (шум: 11989) — глобальный numpy автора (случайные гиперпараметры ячеек 146 и 157,
  `StratifiedKFold(shuffle=True)` без seed). Шумовой запуск: seed LGBM `SEED + 10000` в ячейке 146, `SEED=11989` в 153/158,
  `params['seed']=11989` в 157. LightGBM берёт `seed`, а не `random_state=1989` (лог run6, строка 384:
  «seed is set=0, random_state=1989 will be ignored»).
- `import featuretools as ft` снят: `ModuleNotFoundError: No module named 'featuretools'` (первый smoke-прогон); `ft` нигде не используется.
- `pd.set_option('future.infer_string', False)`: `TypeError: Invalid value for dtype 'str'` в ячейке 14 (logs/smoke2.log, строка 31).
- Ячейка 14: `np.max(df[['edjefa','edjefe']], axis=1)` → `.max(axis=1, numeric_only=True)`: `TypeError: '>=' not supported between
  instances of 'int' and 'str'` (logs/smoke3.log); столбец `edjef` перезаписывается в ячейке 46 до любого использования.
- `fit(early_stopping_rounds=500, verbose=500)` → `callbacks=[lgb.early_stopping(500), lgb.log_evaluation(500)]`:
  `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'` (logs/smoke4_full.log, строка 388).
- shap 0.54 возвращает `(строки, признаки, классы)`, а не список по классам: `ValueError: Length of values (4) does not match
  length of index (3210)` (logs/run5_full.log, строка 4114) → `np.moveaxis(..., -1, 0)`.
- Без ошибки (20.10/7, по документации): LightGBM 4 отдаёт пользовательской метрике `y_pred` формы `(n, классы)`
  (lightgbm/sklearn.py, строка 198), автор (ячейка 142, ссылка на issue #1483) ждёт одномерный массив по классам →
  `predictions.T.reshape(-1)`; без правки метрика ранней остановки считает мусорные метки.
  pandas 3 Copy-on-Write: `df[col].fillna(..., inplace=True)` и `.replace(..., inplace=True)` на столбце ничего не меняют —
  ячейки 16, 17, 19, 26, 30, 76, 78, 80, 83, 85, 87, 135 переписаны присваиванием. Сверка матриц признаков не делалась.
