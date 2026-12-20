# Правки ноутбука kwangminki/mercari-price-suggest-ridge-practice-lb-0-46 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `/kaggle/working/train.tsv` и `test_stg2.tsv` (распакованные в ячейке 5) → `/work/train_part.csv` и
  `/work/test_part.csv`; в отложенной части `train_id` переименован в `test_id`, как в тестовом файле соревнования.
  Строки `!apt-get`, `!p7zip`, `!unzip` и `%matplotlib` убирает `tools/to_script.py`.
- Вывод: посылка в `/work/out/submission.csv`.
- Срез по строкам (ячейка 38, решение пользователя 01.11 (e)): автор режет склеенные матрицы на числе 1 482 535 —
  числе строк полного train Kaggle; на наших частях все строки ушли бы в обучение, а тест остался бы пустым. Число
  заменено на `len(train_df)`; та же правка в адаптере.
- Пропущены ячейки 13–14 (гистограммы цены; `y_train_df` из них дальше не используется).
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn (только графики) и неиспользуемый
  `from lightgbm import LGBMRegressor` (lightgbm в окружении нет); `pd.set_option('future.infer_string', False)` —
  строки как `object`, как их читал pandas автора (иначе `.values.reshape(-1, 1)` в ячейке 34 не работает с
  массивом строк pandas 3); `drop(columns=[...], axis = 1)` → `drop(columns=[...])` (pandas 3 запрещает оба
  аргумента сразу).
- Шумовой запуск (`patches-noise.json`): у автора нет ни одного seed и ни одного случайного шага; единственный
  seed модели — `Ridge(random_state=1)`, решатель `lsqr` его не использует. Шум оригинала поэтому нулевой.
