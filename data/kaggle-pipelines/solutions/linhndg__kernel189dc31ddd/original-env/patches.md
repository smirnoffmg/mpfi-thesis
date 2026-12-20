# Правки ноутбука linhndg/kernel189dc31ddd для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск автора (seed LightGBM не задан, как у автора), `patches-noise.json` — шумовой запуск:
те же правки плюс `'seed': 1` в `params` (ячейка 41), как в принятом shivamb.

- Ввод: `../input` → `/work/` (ячейка 0, список файлов), `../input/train.csv` → `/work/train_part.csv` (ячейка 2,
  `nrows=2_000_000` больше обучающей части, читается вся), `../input/test.csv` → `/work/test_part.csv` (ячейка 13).
- Вывод: feather-копия обучающей таблицы (ячейки 3–4) и посылка (ячейка 46) пишутся в `/work/` и `/work/out/`.
- Пропущены ячейки 1, 10, 35: только графики (matplotlib, seaborn).
- Совместимость, без изменения логики:
  - `silent=False` убран из `lgbm.Dataset` (ячейка 42): параметра нет в LightGBM 4;
  - `early_stopping_rounds=1000, verbose_eval=500` → `callbacks=[lgbm.early_stopping(1000), lgbm.log_evaluation(500)]`;
  - `df_test.drop(columns=[...], axis=1, ...)` → без `axis=1` (ячейка 44): pandas 3 падает с
    «Cannot specify both 'axis' and 'index'/'columns'»; старый pandas принимал оба аргумента;
  - `predict_disable_shape_check=True` в `model.predict` (ячейка 45): автор считает `direction` (ячейка 32) в
    `train_df` — сырой таблице ячейки 2, которой дальше никто не пользуется, — и в `df_test`, так что модель
    учится на 11 признаках, а тест подаётся с 12-м последним столбцом. LightGBM 4.7 падает: «The number of
    features in data (12) is not the same as it was in training data (11)». В LightGBM 2.2 (окружение автора,
    конец 2018 г.) этой проверки, по сообщениям пользователей, не было, и лишний последний столбец не читался
    деревьями — не проверено запуском. Флаг воспроизводит это поведение; адаптер `direction` не строит.
- Обе ошибки показаны запуском без соответствующей правки на полной обучающей части.
