# Правки ноутбука pnprabakaran/ny-city-taxi-fare-exploration-with-dask-and-dxgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, dask и distributed 2026.8.0, xgboost 3.4.1)
скриптом `tools/to_script.py` из каталога `seed_a/` (или `seed_b/`) рядом с файлами `tools/parts.py`.

- Ввод: `../input/train.csv` → `../train_part.csv`, обучающая часть общего разбиения (20.10/2); `../input/test.csv` →
  `../test_part.csv`, отложенная часть без цели; снят `print(os.listdir("../input"))`.
- Ввод, объём чтения: снят `df = df.sample(frac=0.04)` ячейки 9 — 4 % от 55 млн строк train.csv («loading 2 million
  rows»), без seed; таблицу соревнования заменяет кадр `check-data`, модель видит всю обучающую часть, как в адаптере.
  Вопрос, считать ли это вводом, вынесен на просмотр (REVIEW в `check.json`).
- Вывод: `submission.csv` пишется в текущий каталог (`seed_a/`), как у автора.
- Пропущены ячейки 3, 5 (подсчёт строк), 11–14, 19, 44–45, 60–61, 65–66 (показ таблиц и типов), 21, 23 (карты folium),
  26–42 (статистика тарифа и графики), 56–57 (важность признаков). Ячейка 54 (RMSE на 30 % автора) оставлена.
- Совместимость, без изменения логики: сняты импорты seaborn, matplotlib и folium (только графики и карты);
  `import dask_xgboost as dxgb` → прослойка `dxgb.train/predict` над `xgboost.dask.train(client, params,
  DaskDMatrix(client, X, y))['booster']` и `xgboost.dask.predict` (dask_xgboost держится на rabit xgboost 1.x и с
  xgboost 3 не ставится; `num_boost_round` прослойка, как и dask_xgboost, не передаёт — 10 раундов по умолчанию).
- Ресурсы: `Client()` → `Client(processes=False, n_workers=1, threads_per_worker=1)` — скрипт без `if __name__ ==
  "__main__"` не может запустить процессы-воркеры на macOS (spawn: «Nanny failed to start»), а один поток — как
  `CES_N_JOBS=1` у адаптера. Кадр читается одной партицией (`npartitions` 1), так что воркер обучает один.
- Шумовой запуск (`patches-noise.json`): `random_state=0` → `1` у обоих `random_split` ячейки 47 и оба `'seed': 0` → `1`
  в params ячейки 49.
