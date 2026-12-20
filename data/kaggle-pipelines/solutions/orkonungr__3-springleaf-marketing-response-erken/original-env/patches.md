# Правки ноутбука orkonungr/3-springleaf-marketing-response-erken для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, xgboost 3.4.1) из рабочей папки, где лежат
`train_part.csv`, `test_part.csv` (`tools/parts.py`) и `out/`.

- Ввод: `../input/train.csv.zip` → `train_part.csv`, `nrows=10000` оставлен (автор учит модель на первых 10000 строках);
  `../input/test.csv.zip` → `test_part.csv` без `nrows=10000`, чтобы предсказать всю отложенную часть.
- Вывод: посылка в `out/xgb_benchmark2.csv`.
- Ячейки 0–1 (закомментированный `!unzip`) to_script.py снимает как shell-строки; ничего не пропущено.
- Совместимость: правок не понадобилось; параметр `silent` xgboost 3 не знает и только предупреждает.
- Шумовой запуск: в `xgb_params` добавлен `"seed": 1` (у автора seed не задан — по умолчанию 0).
