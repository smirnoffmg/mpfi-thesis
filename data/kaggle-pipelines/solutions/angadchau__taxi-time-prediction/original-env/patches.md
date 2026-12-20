# Правки ноутбука angadchau/taxi-time-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, LightGBM 4.7.0). Два файла правок:
`patches.json` — запуск с сидом автора, `patches-noise.json` — шумовой запуск; отличаются только строкой модели.

- Ввод: `../input/nyc-taxi-trip-duration/train.zip`, `test.zip` → `/work/train_part.csv` и `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, `tools/parts.py`).
- Столбец только обучающей таблицы `dropoff_datetime` (12.10/12) общая рамка убирает, а ячейка 4 удаляет его по имени:
  `KeyError: "['dropoff_datetime'] not found in axis"` (первый пробный запуск, строка
  `df_train.drop('dropoff_datetime',inplace=True,axis=1)`). Модель его не читает; `add_dropoff.py` возвращает его в
  `train_part.csv` по `id` из `train.zip` соревнования (sha256
  e645f1572b6541cfb0d87d729a44d2419230b22d8c0f8d3a45d92ee426f89456), остальные поля копируются как текст, без
  изменения. Запуск перед оригиналом: `add_dropoff.py <train.zip> /work`.
- Вывод: посылка строится из `df_test_id` вместо `sample_submission.zip` Kaggle (в нём 625134 строки теста Kaggle,
  а не отложенная часть) и пишется в `/work/out/submission.csv` с `float_format='%.17g'`.
- Пропущены ячейки 11–17: импорт seaborn и matplotlib и графики (countplot, scatterplot, distplot); в посылку из них
  ничего не идёт. Остальные ячейки вывода (`head`, `info`, `unique`) оставлены.
- Ограничение потоков: `LGBMRegressor(n_estimators=500)` → `n_jobs=4` (разрешённая правка: соседние агенты делят
  12 ядер). user/real пробного запуска 2,15/2,32 с, полного 3,07/3,03 с — вложенных пулов нет.
- Шумовой запуск: автор не задаёт сид LightGBM, работают подсиды библиотеки по умолчанию (data_random_seed 1,
  feature_fraction_seed 2, bagging_seed 3, drop_seed 4, objective_seed 5, extra_seed 6); в `patches-noise.json` каждый
  на 1 больше. Это не 01.11 (a): библиотека засеяна по умолчанию, сид запуска заменяет её сид.
- Других правок совместимости не потребовалось: ни одной ошибки или предупреждения в журналах запусков;
  `inplace=True` в ноутбуке только у `drop(..., axis=1)` целых таблиц, не у выбранного столбца.
