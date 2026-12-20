# Правки ноутбука tom111989/claim-severity-catboost-mae-1122 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, numpy 2.5.3, CatBoost 1.2.10).
`patches.json` — прогон с seed автора (101), `patches-noise.json` — шумовой прогон; файлы различаются только
`random_seed` в ячейке 60.

- Ввод и вывод: `../input/allstate-claims-severity/train.csv`, `test.csv` → обучающая и отложенная части общего
  разбиения (`/work/train_part.csv`, `/work/test_part.csv`); посылка в `/work/out/submission.csv`.
- Пропущены ячейки графиков (8, 10, 15, 25, 28, 52, 55, 65), две валидационные модели (22–23, 26, 30 и 50–51, 53:
  обучаются на случайных четырёх пятых, печатают MAE и выбрасываются; итоговая модель ячейки 61 от них не зависит,
  генератор `rng` нужен только их разбиениям) и сохранение файла модели (62). Из ячейки 0 сняты импорты seaborn,
  matplotlib и настройка палитры (только графики; `colours` читают лишь функции графиков, которые не вызываются).
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas автора (в pandas 3 `reduce_mem_usage` принял бы колонку str за числовую и упал на сравнении строки с
  float16); `read_csv(..., keep_date_col=True)` → без `keep_date_col` (параметр удалён в pandas 3; при
  `parse_dates=True` без `index_col` и без составных дат он ничего не делал); `np.NaN` → `np.nan` (удалён в numpy 2).
- Процессор: `task_type='GPU'` → `'CPU'` в итоговой модели (ячейка 60). Ядро автора — GPU-ноутбук Kaggle; у Mac и у
  ВМ CES нет GPU, адаптер тоже учится на CPU (умолчание CatBoost). По документации CatBoost (catboost.ai,
  training-parameters и FAQ «What are the differences between training on CPU and GPU?», проверено через Context7
  04.11.2026) при умолчаниях различаются: `border_count` 254 на CPU и 128 на GPU; `bootstrap_type` MVS с
  `subsample` 0.8 на CPU и Bayesian на GPU (для MAE и прочих «других» режимов); `model_size_reg` на CPU включён, на
  GPU выключен, а цена комбинации категориальных признаков на GPU считается по всем возможным значениям; типы CTR
  (на CPU Borders, Buckets, BinarizedTargetMeanValue, Counter; на GPU Borders, Buckets, FeatureFreq,
  FloatTargetMeanValue) и `TargetBorderCount`/`TargetBorderType` только на CPU. `depth` (6), `l2_leaf_reg`,
  `max_ctr_complexity` (4 для регрессии) и `learning_rate` (0.03 для MAE; автоматический подбор — только для Logloss,
  MultiClass и RMSE) совпадают. Поэтому модель адаптера и оригинала в E71 — CPU-вариант модели автора; насколько
  GPU-модель автора отличалась бы, здесь не измерено.
- Потоки: `thread_count=4` в итоговой модели (по умолчанию CatBoost берёт все ядра; ядра Mac делят три агента);
  у адаптера `CES_N_JOBS=4`.
- Шум: `random_seed=101` → `102` (`patches-noise.json`). Фиксированный автором `np.random.RandomState(0)` (ячейка 17)
  итоговую модель не затрагивает и не меняется.
- Проверено на 2000 строках обучения: ячейка 44 (замена категорий, встречающихся только в train или только в test,
  на `'null'`) выбирает колонки типа `object`, а `reduce_mem_usage` уже сделал их `category` — список пуст, ячейка
  ничего не меняет. Предсказание ячейки 63 подаёт таблицу с лишней колонкой `loss` (NaN) в конце; CatBoost 1.2.10
  принимает её (130 признаков идут первыми в том же порядке, что при обучении).

Итог E71: посылка оригинала с seed 101 совпала с адаптером (наибольшая абсолютная разница 3.6e-12, медиана
относительной 0); шум оригинала 101 против 102 — 0.0186.
