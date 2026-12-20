# Правки ноутбука hugedin/springleaf-marketing-response для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, xgboost 3.4.1). Два файла правок:
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; они различаются только seed.

- Ввод: `/kaggle/input/springleaf-marketing-response/train.csv.zip` и `test.csv.zip` → обучающая часть и отложенная
  часть без цели (`parts.py`, `/work/train_part.csv`, `/work/test_part.csv`).
- Вывод: `xgboost_submission.csv` → `/work/out/xgboost_submission.csv`.
- Пропущенных ячеек нет: ячейки показа (2, 4, 6–10, 12, 14, 16, 18) ничего не меняют и оставлены, ячейки 19–22 —
  строковые литералы.
- Совместимость: `df_train.drop(..., 1)` и `df_test.drop(..., 1)` (ячейка 5) → `axis=1`. Ошибка первого пробного
  запуска: `TypeError: DataFrame.drop() takes from 1 to 2 positional arguments but 3 were given` (строка
  `df_train = df_train.drop((missing_data[missing_data['Total'] > 1]).index,1)`); pandas 2 убрал позиционный `axis`.
- Потоки: в `param` для `xgb.train` добавлено `'nthread': 4` (разрешённая правка: машину делят три агента); на
  результат не влияет.
- Seed (01.11 a): выборка 20000 строк в ячейке 25 у автора без seed → `random_state=0` (запуск автора) и
  `random_state=1` (шумовой). xgboost в запуске автора остаётся со своим seed по умолчанию 0; в шумовом в `param`
  добавлено `'seed': 1`. Адаптер берёт seed прогона для обоих.
- Без ошибки, но замечено: pandas 3 предупреждает, что `select_dtypes(include=['O'])` в ячейке 16 включает `str`
  (Pandas4Warning) — ячейка только показывает сумму, строковых колонок к ней не остаётся.
