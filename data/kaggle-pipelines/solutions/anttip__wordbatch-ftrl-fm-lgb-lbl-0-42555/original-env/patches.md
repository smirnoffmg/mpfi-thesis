# Правки скрипта anttip/wordbatch-ftrl-fm-lgb-lbl-0-42555 для E71

- Ввод: `../input/train.tsv` и `../input/test.tsv` заменены на обучающую часть и отложенную часть без цели в TSV
  (`train_part.tsv`, `test_part.tsv` в рабочей папке запуска; CSV из `tools/parts.py` переписаны в TSV без изменения
  значений, сверено по всем колонкам); в отложенной части `train_id` переименован в `test_id`, как в тестовом файле
  соревнования.
- Вывод: файл посылки пишется в `out/` рабочей папки.
- Стоп-слова NLTK берутся из `<data_dir>/nltk_data` (переменная окружения `NLTK_DATA`, код не меняется).
- Запуск автора — без изменения seed: у `FM_FTRL` seed по умолчанию 0, у LightGBM `data_random_seed` 1 (строка 214),
  `feature_fraction_seed` и `bagging_seed` по умолчанию 2 и 3. Это адаптер с seed 0.
- Шумовой запуск (`patches-modern-noise.json`): у `FM_FTRL` задан `seed=1` в конструкторе и в `fit`, у LightGBM
  `data_random_seed` 1→2 и добавлены `feature_fraction_seed` 3, `bagging_seed` 4, — как у адаптера с seed 1; больше
  ничего. FTRL ничего не тянет из генератора.
