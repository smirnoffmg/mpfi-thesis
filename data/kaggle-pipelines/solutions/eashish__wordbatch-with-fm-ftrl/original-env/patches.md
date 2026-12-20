# Правки скрипта eashish/wordbatch-with-fm-ftrl для E71

- Ввод: `../input/mercari-price-suggestion-challenge/train.tsv` и `test.tsv` заменены на обучающую часть и отложенную
  часть без цели в TSV (`train_part.tsv`, `test_part.tsv` в рабочей папке запуска; CSV из `tools/parts.py` переписаны в
  TSV без изменения значений, сверено по всем колонкам); в отложенной части `train_id` переименован в `test_id`, как
  в тестовом файле соревнования.
- Вывод: файл посылки пишется в `out/` рабочей папки.
- Стоп-слова NLTK берутся из `<data_dir>/nltk_data` (переменная окружения `NLTK_DATA`, код не меняется).
- Шумовой запуск: у `FM_FTRL` задан `seed=1` в конструкторе и в `fit` (у автора 0 по умолчанию), у LightGBM
  `data_random_seed` 1→2 и добавлены `feature_fraction_seed` 3, `bagging_seed` 4 (у автора 2 и 3 по умолчанию), —
  как у адаптера с seed 1; больше ничего.
