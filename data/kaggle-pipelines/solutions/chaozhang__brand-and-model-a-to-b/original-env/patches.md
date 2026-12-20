# Правки ноутбука chaozhang/brand-and-model-a-to-b для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: ячейка 2 делит `../input/gender_age_train.csv` на часть A (первые 37323 строки, на ней обучение) и часть B
  (остальные строки, для неё пишется посылка; метки B не читаются). Это разбиение автора; по 20.10/2 его заменяет
  общее: `gadata` читается из `/work/train_part.csv`, `train_A = gadata[:37323]` → `train_A = gadata`, `train_B`
  читается из `/work/test_part.csv` (вместо `DataFrame(gadata[37323:].get_values(), ...)` — `get_values` в pandas 3
  нет, а строки B заменены отложенной частью). `phone_brand_device_model.csv` — из архива соревнования (`/data/`).
- Вывод: посылка в `/work/out/pbm_subm.csv`. При запуске `/work/out/`, `/work/` и `/data/` заменяются путями
  рабочей папки, папки запуска (`seed_a`, `seed_b`) и `dataset/kaggle_data/talkingdata-mobile-user-demographics/data/`.
- Пропущены ячейки разведки, графиков, бенчмарков `GenderProb` и кривых `prior_weight`, CV смеси (тот же список, что
  у gouxute1/brand-and-model-based-benchmarks-9a468fec).
- Совместимость, без изменения логики: сняты импорты seaborn и matplotlib (только графики);
  `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён; KFold нужен только пропущенным ячейкам и
  нигде в оставшемся коде не вызывается).
- Шумовой запуск: в оставшемся коде нет seed (KFold с `random_state=0` — только в пропущенных ячейках), модель
  детерминирована; второй запуск — повтор.
